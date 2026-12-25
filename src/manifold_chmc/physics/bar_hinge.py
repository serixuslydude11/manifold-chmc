"""JAX differentiable N4B5 bar-and-hinge elastic energy formulations."""

from __future__ import annotations

import jax.numpy as jnp
from manifold_chmc.geometry.mesh import BarHingeMesh


def bar_energy(
    q: jnp.ndarray,
    bars: jnp.ndarray,
    rest_lengths: jnp.ndarray,
    stiffness: jnp.ndarray,
) -> jnp.ndarray:
    """Axial stretching energy: 0.5 * sum k_e * (||q_j - q_i|| - L0_e)^2."""
    diff = q[bars[:, 1]] - q[bars[:, 0]]
    lengths = jnp.sqrt(jnp.sum(diff * diff, axis=-1) + 1e-18)
    strain = lengths - rest_lengths
    return 0.5 * jnp.sum(stiffness * strain * strain)


def dihedral_angles(q: jnp.ndarray, hinges: jnp.ndarray) -> jnp.ndarray:
    """Smooth signed dihedral angles in [-pi, pi] for hinge quads (i, j, k, l)."""
    qi = q[hinges[:, 0]]
    qj = q[hinges[:, 1]]
    qk = q[hinges[:, 2]]
    ql = q[hinges[:, 3]]

    b1 = qi - qj
    b2 = qk - qj
    b3 = ql - qj

    m = jnp.cross(b1, b2)
    n = jnp.cross(b2, b3)
    b2_norm = jnp.sqrt(jnp.sum(b2 * b2, axis=-1, keepdims=True) + 1e-18)
    b2_hat = b2 / b2_norm

    y = jnp.sum(jnp.cross(m, n) * b2_hat, axis=-1)
    x = jnp.sum(m * n, axis=-1)
    # Double-where guard prevents 0/0 NaN gradients in jax.grad(arctan2) for collapsed triangles.
    r_sq = x * x + y * y
    valid = r_sq > 1e-48
    safe_x = jnp.where(valid, x, 1.0)
    safe_y = jnp.where(valid, y, 0.0)
    return jnp.where(valid, jnp.arctan2(safe_y, safe_x), 0.0)


def _wrap_angle_diff(delta: jnp.ndarray) -> jnp.ndarray:
    """Wrap angle difference cleanly into (-pi, pi] without branch-cut discontinuities."""
    return jnp.arctan2(jnp.sin(delta), jnp.cos(delta))


def hinge_energy(
    q: jnp.ndarray,
    hinges: jnp.ndarray,
    rest_angles: jnp.ndarray,
    stiffness: jnp.ndarray,
) -> jnp.ndarray:
    """Rotational crease and facet-bending hinge energy."""
    phi = dihedral_angles(q, hinges)
    dphi = _wrap_angle_diff(phi - rest_angles)
    return 0.5 * jnp.sum(stiffness * dphi * dphi)


def total_elastic_energy(q: jnp.ndarray, mesh: BarHingeMesh) -> jnp.ndarray:
    """Total N4B5 elastic energy U_bar + U_crease + U_facet."""
    bars = jnp.asarray(mesh.bars)
    rest_l = jnp.asarray(mesh.bar_rest_lengths, dtype=q.dtype)
    k_bar = jnp.asarray(mesh.bar_stiffness, dtype=q.dtype)

    hinges = jnp.asarray(mesh.hinges)
    rest_a = jnp.asarray(mesh.hinge_rest_angles, dtype=q.dtype)
    k_hinge = jnp.asarray(mesh.hinge_stiffness, dtype=q.dtype)

    return bar_energy(q, bars, rest_l, k_bar) + hinge_energy(q, hinges, rest_a, k_hinge)

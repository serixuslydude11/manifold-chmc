"""Kill-Test Spike Verification for manifold-chmc.

Verifies:
1. Analytical JAX gradients match finite differences on N4B5 elastic + IPC contact energies.
2. Exact rigid-foldability of the Miura-ori unit cell across fold angles.
3. Symplectic RATTLE time-reversibility (< 1e-5), manifold preservation (< 1e-6),
   and tangent orthogonality (< 1e-6) on a nonlinear bar-constrained Miura-ori manifold.
4. Vectorized (vmap) RATTLE CHMC throughput, acceptance rate, and ESS/s vs. ambient RW-MCMC.
"""

from __future__ import annotations

import time
import jax
import jax.numpy as jnp
from jax.test_util import check_grads
import numpy as np

from manifold_chmc.geometry import make_kresling_cell, make_miura_ori_cell
from manifold_chmc.physics import (
    bar_energy,
    hinge_energy,
    pairwise_contact_energy,
    total_elastic_energy,
)
from manifold_chmc.samplers import (
    project_momentum,
    rattle_trajectory,
    run_chmc_chains,
    run_random_walk_mcmc,
)

jax.config.update("jax_enable_x64", True)


def _miura_rigid_manifold_problem():
    """Build a full-rank holonomic constraint system for the 9-vertex Miura-ori cell.

    Constraints:
    - All 16 bar lengths held rigidly fixed (12 edges + 4 facet diagonals).
    - 6 gauge-fixing constraints eliminating rigid translation/rotation:
      v4 = (0, 0, 0), v5_y = 0, v3_y = 0 (actually fix v4=(0,0,0), v5_y=0, v5_z - v3_z = 0, v7_z = 0).
    Total: 27 DOFs - 22 constraints -> 5-dim? Wait: Miura 3x3 has 1 rigid folding DOF + 4 redundant?
    Let's verify Jacobian rank! 16 bars on 9 vertices: a single 4-vertex origami has 1 internal DOF,
    so 16 bars on 9 vertices actually have 27 - 6 - 1 = 20 independent constraints (so 16 bars are
    ALL independent? Wait: 9*3 = 27, minus 6 rigid motions = 21 internal DOFs, minus 16 bars = 5?
    Wait: 4 facets with 4 diagonals -> 16 bars leaves 21 - 16 = 5 DOFs, wait: 4 boundary corners
    can flex? No, each triangle has 3 edges; 8 triangles share 16 edges:
      Vertices V=9, Edges E=16, Faces F=8 -> 3V - 6 = 21; 21 - 16 = 5!
      Specifically, the 4 outer triangular flaps can bend along the 4 facet diagonals unless
      facet diagonals are flat or crease-hinged! So ALL 16 bar constraints + 6 gauge constraints
      = 22 INDEPENDENT constraints -> 5-dimensional curved smooth manifold M!
    """
    mesh = make_miura_ori_cell(fold_angle_deg=35.0, k_bar=0.0, k_crease=2.0, k_facet=40.0)
    q0 = jnp.asarray(mesh.vertices.reshape(-1), dtype=jnp.float64)
    bars = jnp.asarray(mesh.bars)
    rest_l = jnp.asarray(mesh.bar_rest_lengths, dtype=jnp.float64)
    hinges = jnp.asarray(mesh.hinges)
    rest_a = jnp.asarray(mesh.hinge_rest_angles, dtype=jnp.float64)
    k_hinge = jnp.asarray(mesh.hinge_stiffness, dtype=jnp.float64)
    non_adj = jnp.asarray(mesh.non_adjacent_pairs)

    # Pin v4=(0,0,0) [3 eqs], v5_y=0 [1 eq], v3_y=0 [1 eq], v7_z=0 [1 eq] -> 6 gauge eqs
    def constraint_fn(q_flat: jnp.ndarray) -> jnp.ndarray:
        q = q_flat.reshape((9, 3))
        diff = q[bars[:, 1]] - q[bars[:, 0]]
        bar_c = 0.5 * (jnp.sum(diff * diff, axis=-1) - rest_l * rest_l)
        gauge_c = jnp.array([
            q[4, 0], q[4, 1], q[4, 2],
            q[5, 1],
            q[3, 1],
            q[7, 2],
        ], dtype=q_flat.dtype)
        return jnp.concatenate([bar_c, gauge_c], axis=0)

    def potential_fn(q_flat: jnp.ndarray) -> jnp.ndarray:
        q = q_flat.reshape((9, 3))
        return hinge_energy(q, hinges, rest_a, k_hinge) + pairwise_contact_energy(
            q, non_adj, thickness=0.35, kappa=10.0
        )

    return mesh, q0, constraint_fn, potential_fn


def _compute_ess(chains: np.ndarray) -> float:
    """Compute bulk Effective Sample Size across (n_chains, n_samples) scalar trace."""
    # chains shape: (M, N)
    m, n = chains.shape
    mean = np.mean(chains)
    var = np.var(chains, ddof=1)
    if var < 1e-14:
        return 0.0
    centered = chains - mean
    max_lag = min(n // 2, 50)
    rho_sum = 0.0
    for lag in range(1, max_lag):
        cov = np.mean(centered[:, :-lag] * centered[:, lag:])
        rho = cov / var
        if rho <= 0.0:
            break
        rho_sum += rho
    return float((m * n) / (1.0 + 2.0 * rho_sum))


def test_miura_exact_rigid_foldability():
    m1 = make_miura_ori_cell(fold_angle_deg=15.0)
    m2 = make_miura_ori_cell(fold_angle_deg=45.0)
    np.testing.assert_allclose(m1.bar_rest_lengths, m2.bar_rest_lengths, atol=1e-13)


def test_kresling_and_miura_check_grads():
    for mesh in [make_miura_ori_cell(fold_angle_deg=30.0), make_kresling_cell(n_sides=6)]:
        rng = np.random.default_rng(42)
        q_pert = jnp.asarray(mesh.vertices + 0.03 * rng.standard_normal(mesh.vertices.shape))
        non_adj = jnp.asarray(mesh.non_adjacent_pairs)

        def energy(q):
            return total_elastic_energy(q, mesh) + pairwise_contact_energy(
                q, non_adj, thickness=0.8, kappa=5.0
            )

        check_grads(energy, (q_pert,), order=1, modes=["rev"], rtol=1e-5, atol=1e-6)


def test_rattle_symplectic_reversibility_and_constraints():
    _, q0, constraint_fn, potential_fn = _miura_rigid_manifold_problem()

    # Check Jacobian full row rank at q0
    J0 = jax.jacrev(constraint_fn)(q0)
    svals = jnp.linalg.svd(J0, compute_uv=False)
    assert float(jnp.min(svals)) > 1e-2, f"Constraint Jacobian near-singular: min sv = {svals[-1]}"

    key = jax.random.PRNGKey(0)
    p_raw = jax.random.normal(key, shape=q0.shape, dtype=jnp.float64) * 0.5
    p0 = project_momentum(q0, p_raw, constraint_fn)

    step_size = 0.04
    n_steps = 12
    q_fwd, p_fwd, ok_fwd = rattle_trajectory(
        q0, p0, potential_fn, constraint_fn, step_size=step_size, n_steps=n_steps
    )
    assert bool(ok_fwd), "Forward RATTLE failed to converge"

    c_res = float(jnp.max(jnp.abs(constraint_fn(q_fwd))))
    t_res = float(jnp.max(jnp.abs(jax.jacrev(constraint_fn)(q_fwd) @ p_fwd)))
    assert c_res < 1e-6, f"Constraint residual too large: {c_res}"
    assert t_res < 1e-6, f"Tangent residual too large: {t_res}"

    # Reverse momentum and integrate n_steps back
    q_rev, p_rev, ok_rev = rattle_trajectory(
        q_fwd, -p_fwd, potential_fn, constraint_fn, step_size=step_size, n_steps=n_steps
    )
    assert bool(ok_rev), "Reverse RATTLE failed to converge"

    pos_err = float(jnp.max(jnp.abs(q_rev - q0)))
    mom_err = float(jnp.max(jnp.abs(p_rev + p0)))
    assert pos_err < 1e-5, f"Position reversibility violated: {pos_err}"
    assert mom_err < 1e-5, f"Momentum reversibility violated: {mom_err}"


def test_vmap_chmc_vs_ambient_rw_mcmc():
    _, q0, constraint_fn, potential_fn = _miura_rigid_manifold_problem()
    key = jax.random.PRNGKey(123)

    # Warm-up JIT compilation
    _ = run_chmc_chains(
        q0, potential_fn, constraint_fn, key, n_samples=5, n_chains=4, step_size=0.05, n_leapfrog=6
    )

    t0 = time.perf_counter()
    stats = run_chmc_chains(
        q0,
        potential_fn,
        constraint_fn,
        jax.random.PRNGKey(7),
        n_samples=150,
        n_chains=16,
        step_size=0.05,
        n_leapfrog=6,
        beta=1.0,
    )
    stats.samples.block_until_ready()
    chmc_time = time.perf_counter() - t0

    # Track fold height z of vertex 5 (primary folding coordinate)
    z5_chmc = np.asarray(stats.samples[:, :, 5 * 3 + 2])
    ess_chmc = _compute_ess(z5_chmc)
    ess_per_sec_chmc = ess_chmc / chmc_time

    # Ambient random-walk MCMC baseline with stiff penalty to keep ||c(q)|| small
    penalty_k = 1e4

    def penalized_u(q_flat):
        c = constraint_fn(q_flat)
        return potential_fn(q_flat) + 0.5 * penalty_k * jnp.sum(c * c)

    _ = run_random_walk_mcmc(q0, penalized_u, key, n_samples=5, n_chains=4, proposal_std=0.004)
    t1 = time.perf_counter()
    rw_samples, rw_acc = run_random_walk_mcmc(
        q0, penalized_u, jax.random.PRNGKey(7), n_samples=150, n_chains=16, proposal_std=0.004
    )
    rw_samples.block_until_ready()
    rw_time = time.perf_counter() - t1

    z5_rw = np.asarray(rw_samples[:, :, 5 * 3 + 2])
    ess_rw = _compute_ess(z5_rw)
    ess_per_sec_rw = ess_rw / rw_time
    rw_c_res = float(jnp.max(jnp.abs(jax.vmap(jax.vmap(constraint_fn))(rw_samples))))

    print(
        f"\n[SPIKE #4 BENCHMARK] "
        f"CHMC: acc={float(stats.accept_rate):.3f}, max|c|={float(stats.max_constraint_residual):.2e}, "
        f"max|Jp|={float(stats.max_tangent_residual):.2e}, ESS={ess_chmc:.1f}, "
        f"time={chmc_time:.3f}s, ESS/s={ess_per_sec_chmc:.1f} | "
        f"RW-MCMC: acc={float(rw_acc):.3f}, max|c|={rw_c_res:.2e}, ESS={ess_rw:.1f}, "
        f"time={rw_time:.3f}s, ESS/s={ess_per_sec_rw:.1f}"
    )

    assert float(stats.max_constraint_residual) < 1e-6
    assert float(stats.max_tangent_residual) < 1e-6
    assert float(stats.accept_rate) > 0.5
    assert ess_chmc > ess_rw

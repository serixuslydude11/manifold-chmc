"""Scaling (10 -> 200+ DOFs) and multi-stable branch-coverage benchmarks for manifold-chmc."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time
from typing import Callable, Dict, List, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from manifold_chmc.geometry import (
    BarHingeMesh,
    kresling_dual_state,
    make_kresling_tower,
    make_miura_ori_tessellation,
)
from manifold_chmc.geometry.mesh import _build_bar_hinge_mesh
from manifold_chmc.physics import (
    ContactPairs,
    bar_energy,
    build_contact_pairs,
    build_edge_face_pairs,
    count_panel_crossings,
    dihedral_angles,
    forbid_panel_crossings,
    hinge_energy,
    ipc_contact_energy,
    min_panel_distance,
)
from manifold_chmc.samplers import (
    count_round_trips,
    make_beta_ladder,
    run_adam_baseline,
    run_chmc_chains,
    run_lbfgs_baseline,
    run_parallel_tempering_chmc,
    run_parallel_tempering_rw_baseline,
    run_random_walk_baseline,
    run_verlet_chmc_chains,
    tune_random_walk_std,
)


@dataclass(frozen=True)
class BenchmarkProblem:
    """Self-contained constrained-manifold origami benchmark instance."""

    name: str
    mesh: BarHingeMesh
    contact_pairs: ContactPairs
    q0: jnp.ndarray
    potential_fn: Callable[[jnp.ndarray], jnp.ndarray]
    constraint_fn: Callable[[jnp.ndarray], jnp.ndarray]
    observable_fn: Callable[[np.ndarray], np.ndarray]
    n_dofs: int
    n_constraints: int
    thickness: float
    kappa: float
    default_chmc_dt: float


@dataclass(frozen=True)
class ScalingResult:
    """Single row of the DOF-scaling benchmark comparing RATTLE-CHMC vs. RW-MCMC."""

    problem_name: str
    method: str
    n_dofs: int
    n_constraints: int
    n_vf_pairs: int
    n_ee_pairs: int
    accept_rate: float
    ess: float
    ess_per_sec: float
    rhat: float
    wall_time_s: float
    compile_time_s: float
    max_constraint_residual: float
    max_tangent_residual: float | None
    min_panel_distance: float
    n_self_intersections: int
    step_param: float
    ess_ref: float | None = None
    ess_ref_per_sec: float | None = None
    obs_std: float = 0.0
    esjd: float = 0.0
    esjd_per_sec: float = 0.0
    rel_var: float = 1.0


@dataclass(frozen=True)
class BranchCoverageResult:
    """Single row of the multi-stable branch-discovery benchmark."""

    problem_name: str
    method: str
    n_dofs: int
    n_constraints: int
    n_branches_total: int
    n_branches_found: int
    coverage: float
    branch_counts: Dict[int, int]
    wall_time_s: float
    max_constraint_residual: float
    max_tangent_residual: float | None
    min_panel_distance: float
    n_self_intersections: int
    round_trips: int | None
    notes: str


@dataclass(frozen=True)
class PenaltySweepResult:
    """Single row of the penalty-matched RW-MCMC collapse vs. RATTLE-CHMC sweep."""

    problem_name: str
    method: str
    penalty_k: float | None
    step_param: float
    accept_rate: float
    ess: float
    ess_per_sec: float
    rhat: float
    obs_std: float
    wall_time_s: float
    max_constraint_residual: float
    max_tangent_residual: float | None
    min_panel_distance: float
    n_self_intersections: int
    ess_ref: float | None = None
    esjd: float = 0.0
    esjd_per_sec: float = 0.0
    rel_var: float = 1.0


# ---------------------------------------------------------------------------
# Statistical & geometric diagnostics
# ---------------------------------------------------------------------------


def compute_ess(chains: np.ndarray) -> float:
    """Compute multi-chain bulk ESS via Vehtari/Gelman pooled variance and Geyer IPS.

    Args:
        chains: Scalar trace of shape ``(n_chains, n_samples)`` or ``(n_samples,)``.
    """
    arr = np.asarray(chains, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2:
        raise ValueError(f"chains must have 1 or 2 dims, got shape {arr.shape}.")
    m, n = arr.shape
    if n < 4 or m < 1:
        return 0.0

    chain_means = np.mean(arr, axis=1, keepdims=True)
    centered = arr - chain_means
    w_var = float(np.mean(np.sum(centered * centered, axis=1) / (n - 1.0)))
    if m == 1:
        var_hat = w_var
    else:
        b_var = float(n * np.var(chain_means[:, 0], ddof=1))
        var_hat = ((n - 1.0) / n) * w_var + (1.0 / n) * b_var

    if not np.isfinite(var_hat) or var_hat < 1e-18:
        return 0.0

    # FFT biased autocovariance (positive semi-definite, matches Vehtari et al. 2021 Eq. 10)
    n_fft = 1 << int(np.ceil(np.log2(2 * n)))
    fft = np.fft.rfft(centered, n=n_fft, axis=1)
    acov = np.fft.irfft(fft * np.conj(fft), n=n_fft, axis=1)[:, :n] / float(n)
    mean_acov = np.mean(acov, axis=0)

    rho = 1.0 - (w_var - mean_acov) / var_hat
    rho[0] = 1.0

    # Geyer initial positive + monotone pair sequence
    tau = -1.0
    prev_pair = np.inf
    max_pairs = n // 2
    for k in range(max_pairs):
        pair = float(rho[2 * k] + rho[2 * k + 1])
        if pair <= 0.0:
            break
        pair = min(pair, prev_pair)
        prev_pair = pair
        tau += 2.0 * pair

    tau = max(tau, 1.0)
    return float(np.clip((m * n) / tau, 0.0, float(m * n)))


def compute_rhat(chains: np.ndarray) -> float:
    """Compute split Gelman-Rubin R-hat diagnostic for shape ``(n_chains, n_samples)``."""
    arr = np.asarray(chains, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2:
        raise ValueError(f"chains must have 1 or 2 dims, got shape {arr.shape}.")
    m, n = arr.shape
    half = n // 2
    if half < 2:
        return float("nan")
    split = np.concatenate([arr[:, :half], arr[:, half : 2 * half]], axis=0)
    w_var = float(np.mean(np.var(split, axis=1, ddof=1)))
    b_var = float(half * np.var(np.mean(split, axis=1), ddof=1))
    if w_var < 1e-18:
        return float("nan") if b_var < 1e-18 else float("inf")
    var_hat = ((half - 1.0) / half) * w_var + (1.0 / half) * b_var
    return float(np.sqrt(max(var_hat / w_var, 0.0)))


def _moment_errors(chain: np.ndarray, ref: np.ndarray) -> Tuple[float, float]:
    """Squared errors of a chain's mean and variance estimates, in units of their reference variance."""
    mu = float(np.mean(ref))
    g_ref = (ref - mu) ** 2
    e_mean = (float(np.mean(chain)) - mu) ** 2 / max(float(np.var(ref)), 1e-300)
    e_var = (float(np.mean((chain - mu) ** 2)) - float(np.mean(g_ref))) ** 2 / max(float(np.var(g_ref)), 1e-300)
    return e_mean, e_var


def compute_reference_ess(chains: np.ndarray, ref_samples: np.ndarray) -> float:
    """ESS implied by how well the pooled chains recover mean & variance of a reference distribution.

    Combines per-chain variance MSE (``mean_c(err_c) / n_chains``, low-noise for unbiased
    samplers) with pooled systematic bias squared (``err_pooled``, which does NOT shrink
    with ``n_chains`` when all chains share the same bias). Taking
    ``max(mean_c(err_c) / n_chains, err_pooled)`` for both moments ensures frozen or
    penalty-relaxed chains cannot accumulate ``M×`` free ESS simply by running ``M`` stuck
    copies (fixing the ``O(M)`` bias floor of naive per-chain averaging).
    """
    arr = np.asarray(chains, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    ref = np.asarray(ref_samples, dtype=np.float64).reshape(-1)
    m = arr.shape[0]
    per_chain_errs = np.array([_moment_errors(c, ref) for c in arr])
    pooled_errs = np.array(_moment_errors(arr.reshape(-1), ref))
    eff_mse = np.maximum(np.mean(per_chain_errs, axis=0) / float(m), pooled_errs)
    return float(min(1.0 / max(float(np.max(eff_mse)), 1e-300), arr.size))


def _loo_reference_ess(chains: np.ndarray) -> float:
    """Leave-one-chain-out reference ESS of a sampler against its own pooled other chains.

    Because the reference's own Monte Carlo noise inflates ``err_c``, this is conservative.
    """
    arr = np.asarray(chains, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    errs = np.array(
        [_moment_errors(arr[c], np.delete(arr, c, axis=0).reshape(-1)) for c in range(arr.shape[0])]
    )
    return float(min(arr.shape[0] / max(float(np.max(np.mean(errs, axis=0))), 1e-300), arr.size))


def compute_esjd(chains: np.ndarray) -> float:
    """Compute Expected Squared Jump Distance ``E[(x_{t+1} - x_t)^2]`` along a scalar observable.

    Unlike raw Geyer ESS (which hits a misleading ``O(M)`` chain-count floor even when
    chains are completely frozen near ``q0``), ESJD measures actual physical exploration
    speed per step and vanishes cleanly as ``O(1 / k_pen)`` when an ambient sampler freezes.
    """
    arr = np.asarray(chains, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2 or arr.shape[1] < 2:
        return 0.0
    diffs = np.diff(arr, axis=1)
    return float(np.mean(diffs * diffs))


def check_self_intersections(
    samples: np.ndarray | jnp.ndarray,
    n_verts: int,
    contact_pairs: ContactPairs,
    tol: float = 1e-6,
    chunk_size: int = 256,
) -> Tuple[float, int]:
    """Minimum VF/EE panel separation, and the number of states with touching or crossed panels.

    A state is a hit when two panels come within ``tol`` or when a panel edge passes through
    another panel. ``contact_pairs`` must be the full list from ``build_contact_pairs``.
    """
    flat = np.asarray(samples, dtype=np.float64).reshape((-1, n_verts, 3))
    if flat.shape[0] == 0:
        return float("inf"), 0

    ef_pairs = build_edge_face_pairs(contact_pairs)
    n_pairs = int(contact_pairs.vf_pairs.shape[0]) + int(contact_pairs.ee_pairs.shape[0]) + len(ef_pairs)
    eff_chunk = max(1, min(int(chunk_size), 2_000_000 // max(n_pairs, 1)))
    check_fn = jax.jit(
        jax.vmap(lambda q: (min_panel_distance(q, contact_pairs), count_panel_crossings(q, ef_pairs)))
    )
    min_d = float("inf")
    n_hits = 0
    for start in range(0, flat.shape[0], eff_chunk):
        batch = jnp.asarray(flat[start : start + eff_chunk], dtype=jnp.float64)
        dists, crossings = (np.asarray(x) for x in check_fn(batch))
        min_d = min(min_d, float(np.min(dists)))
        n_hits += int(np.sum((dists <= tol) | (crossings > 0)))
    return min_d, n_hits


def compute_branch_coverage(
    samples: np.ndarray | jnp.ndarray,
    branch_fn: Callable[[np.ndarray], np.ndarray],
    n_branches: int,
    valid_mask: np.ndarray | None = None,
) -> Tuple[int, float, Dict[int, int]]:
    """Classify samples into discrete branch IDs ``0 .. n_branches - 1`` and compute coverage."""
    if n_branches < 1:
        raise ValueError(f"n_branches ({n_branches}) must be >= 1.")
    arr = np.asarray(samples, dtype=np.float64)
    ids = np.asarray(branch_fn(arr), dtype=np.int64).reshape(-1)
    if valid_mask is not None:
        mask = np.asarray(valid_mask, dtype=bool).reshape(-1)
        ids = np.where(mask, ids, -1)

    counts: Dict[int, int] = {b: 0 for b in range(n_branches)}
    for b in range(n_branches):
        counts[b] = int(np.sum(ids == b))
    found = sum(1 for c in counts.values() if c > 0)
    return found, float(found / n_branches), counts


# ---------------------------------------------------------------------------
# Benchmark problem factories
# ---------------------------------------------------------------------------


def build_single_hinge_problem(
    fold_angle_deg: float = 40.0,
    k_crease: float = 2.0,
    thickness: float = 0.08,
    kappa: float = 200.0,
) -> BenchmarkProblem:
    """Build a 12-DOF (4-vertex, 2-triangle) 1-DOF folding crease benchmark."""
    half = 0.5 * np.deg2rad(fold_angle_deg)
    verts = np.array(
        [
            [-np.cos(half), 0.5, np.sin(half)],
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [np.cos(half), 0.5, np.sin(half)],
        ],
        dtype=np.float64,
    )
    tris = np.array([[0, 1, 2], [1, 3, 2]], dtype=np.int32)
    mesh = _build_bar_hinge_mesh(verts, tris, k_bar=0.0, k_crease=k_crease)
    pairs = build_contact_pairs(mesh, mollifier_factor=1e-3)

    q0 = jnp.asarray(mesh.vertices.reshape(-1), dtype=jnp.float64)
    bars = jnp.asarray(mesh.bars, dtype=jnp.int32)
    rl = jnp.asarray(mesh.bar_rest_lengths, dtype=jnp.float64)
    hinges = jnp.asarray(mesh.hinges, dtype=jnp.int32)
    ra = jnp.asarray(mesh.hinge_rest_angles, dtype=jnp.float64)
    kh = jnp.asarray(mesh.hinge_stiffness, dtype=jnp.float64)

    def constraint_fn(q_flat: jnp.ndarray) -> jnp.ndarray:
        q = q_flat.reshape((4, 3))
        diff = q[bars[:, 1]] - q[bars[:, 0]]
        bar_c = 0.5 * (jnp.sum(diff * diff, axis=-1) - rl * rl)
        gauge_c = jnp.array(
            [q[1, 0], q[1, 1], q[1, 2], q[2, 0], q[2, 2], q[0, 2] - q[3, 2]], dtype=q_flat.dtype
        )
        return jnp.concatenate([bar_c, gauge_c], axis=0)

    def potential_fn(q_flat: jnp.ndarray) -> jnp.ndarray:
        q = q_flat.reshape((4, 3))
        return hinge_energy(q, hinges, ra, kh) + ipc_contact_energy(
            q, pairs, thickness=thickness, kappa=kappa
        )

    def observable_fn(samples: np.ndarray) -> np.ndarray:
        return np.asarray(samples)[..., 3 * 3 + 2]

    return BenchmarkProblem(
        name="hinge_1",
        mesh=mesh,
        contact_pairs=pairs,
        q0=q0,
        potential_fn=potential_fn,
        constraint_fn=constraint_fn,
        observable_fn=observable_fn,
        n_dofs=12,
        n_constraints=len(mesh.bars) + 6,
        thickness=thickness,
        kappa=kappa,
        default_chmc_dt=0.05,
    )


def build_miura_problem(
    n_rows: int,
    n_cols: int,
    fold_angle_deg: float = 35.0,
    k_crease: float = 2.0,
    k_facet: float = 40.0,
    thickness: float = 0.08,
    kappa: float = 200.0,
) -> BenchmarkProblem:
    """Build a rigid-bar ``n_rows x n_cols`` Miura-ori tessellation benchmark (27 -> 243+ DOFs)."""
    mesh = make_miura_ori_tessellation(
        n_rows=n_rows,
        n_cols=n_cols,
        fold_angle_deg=fold_angle_deg,
        k_bar=0.0,
        k_crease=k_crease,
        k_facet=k_facet,
    )
    pairs = build_contact_pairs(mesh, mollifier_factor=1e-3)
    n_verts = int(mesh.vertices.shape[0])
    n_c = 2 * n_cols + 1
    vc = n_rows * n_c + n_cols

    q0 = jnp.asarray(mesh.vertices.reshape(-1), dtype=jnp.float64)
    q_ref = jnp.asarray(mesh.vertices, dtype=jnp.float64)
    bars = jnp.asarray(mesh.bars, dtype=jnp.int32)
    rl = jnp.asarray(mesh.bar_rest_lengths, dtype=jnp.float64)
    hinges = jnp.asarray(mesh.hinges, dtype=jnp.int32)
    ra = jnp.asarray(mesh.hinge_rest_angles, dtype=jnp.float64)
    kh = jnp.asarray(mesh.hinge_stiffness, dtype=jnp.float64)

    def _gauge(q: jnp.ndarray) -> jnp.ndarray:
        return jnp.array(
            [q[vc, 0], q[vc, 1], q[vc, 2], q[vc + 1, 1], q[vc - 1, 1], q[vc + n_c, 2]],
            dtype=q.dtype,
        )

    gauge_ref = _gauge(q_ref)

    def constraint_fn(q_flat: jnp.ndarray) -> jnp.ndarray:
        q = q_flat.reshape((n_verts, 3))
        diff = q[bars[:, 1]] - q[bars[:, 0]]
        bar_c = 0.5 * (jnp.sum(diff * diff, axis=-1) - rl * rl)
        return jnp.concatenate([bar_c, _gauge(q) - gauge_ref], axis=0)

    def potential_fn(q_flat: jnp.ndarray) -> jnp.ndarray:
        q = q_flat.reshape((n_verts, 3))
        return hinge_energy(q, hinges, ra, kh) + ipc_contact_energy(
            q, pairs, thickness=thickness, kappa=kappa
        )

    # Global folding amplitude: mean z of even-column ridges minus odd-column valleys.
    even_cols = [r * n_c + c for r in range(2 * n_rows + 1) for c in range(0, n_c, 2)]
    odd_cols = [r * n_c + c for r in range(2 * n_rows + 1) for c in range(1, n_c, 2)]
    even_z = np.array([3 * idx + 2 for idx in even_cols], dtype=np.int32)
    odd_z = np.array([3 * idx + 2 for idx in odd_cols], dtype=np.int32)

    def observable_fn(samples: np.ndarray) -> np.ndarray:
        arr = np.asarray(samples)
        return np.mean(arr[..., even_z], axis=-1) - np.mean(arr[..., odd_z], axis=-1)

    n_dofs = 3 * n_verts
    # Mild step-size decay with dimension to keep RATTLE acceptance high and reversible.
    default_dt = float(np.clip(0.055 * (27.0 / n_dofs) ** 0.25, 0.025, 0.055))

    return BenchmarkProblem(
        name=f"miura_{n_rows}x{n_cols}",
        mesh=mesh,
        contact_pairs=pairs,
        q0=q0,
        potential_fn=potential_fn,
        constraint_fn=constraint_fn,
        observable_fn=observable_fn,
        n_dofs=n_dofs,
        n_constraints=len(mesh.bars) + 6,
        thickness=thickness,
        kappa=kappa,
        default_chmc_dt=default_dt,
    )


def build_kresling_tower_problem(
    n_stories: int = 1,
    n_sides: int = 4,
    radius: float = 1.0,
    h_dep: float = 1.55,
    tw_dep: float = 20.0,
    k_diag: float = 1500.0,
    k_chord: float = 200.0,
    k_hinge: float = 0.1,
    k_ring_crease: float = 0.0,
    story_hinge_biases: Sequence[float] | None = None,
    thickness: float = 0.08,
    kappa: float = 2500.0,
) -> Tuple[BenchmarkProblem, Callable[[np.ndarray], np.ndarray], np.ndarray, float, float]:
    """Build a multi-story alternating Kresling tower with ``2^n_stories`` bistable branches.

    Bottom ring is pinned; upper polygon rings and vertical bars are held strictly rigid;
    diagonal bars (driving bistable snapping), upper-ring stiffening chords, dihedral
    hinges, and finite-thickness VF/EE IPC barriers enter ``U(q)``. With
    ``k_ring_crease = 0.0`` and ``story_hinge_biases = None``, all ``2^n_stories`` states
    are exactly degenerate; setting ``k_ring_crease > 0`` and per-story ``story_hinge_biases``
    creates a coupled, non-degenerate energy landscape with distinct branch energies.

    Returns:
        ``(problem, branch_fn, exact_branch_states, h_col, tw_col)`` where
        ``exact_branch_states`` has shape ``(2**n_stories, D)``.
    """
    dual = kresling_dual_state(n_sides, radius, h_dep, tw_dep)
    if dual is None:
        raise ValueError(f"No real dual state for Kresling ({n_sides}, {radius}, {h_dep}, {tw_dep}).")
    h_col, tw_col = dual

    m_dep = make_kresling_tower(
        n_stories=n_stories,
        n_sides=n_sides,
        radius=radius,
        story_height=h_dep,
        twist_deg=tw_dep,
        chirality="alternating",
        k_bar=0.0,
        k_crease=k_hinge,
        k_ring_crease=k_ring_crease,
    )
    n_verts = int(m_dep.vertices.shape[0])
    n_branches = 1 << n_stories

    exact_states = np.zeros((n_branches, 3 * n_verts), dtype=np.float64)
    for mask in range(n_branches):
        hs = [h_col if ((mask >> s) & 1) else h_dep for s in range(n_stories)]
        tws = [tw_col if ((mask >> s) & 1) else tw_dep for s in range(n_stories)]
        ms = make_kresling_tower(
            n_stories=n_stories,
            n_sides=n_sides,
            radius=radius,
            story_height=hs,
            twist_deg=tws,
            chirality="alternating",
        )
        exact_states[mask] = ms.vertices.reshape(-1)

    rigid_bars, rigid_l0 = [], []
    diag_bars, diag_l0 = [], []
    for (u, v), l0 in zip(m_dep.bars, m_dep.bar_rest_lengths):
        u, v = int(u), int(v)
        ru, rv = u // n_sides, v // n_sides
        if ru == 0 and rv == 0:
            continue
        if ru == rv or (v - u == n_sides):
            rigid_bars.append((u, v))
            rigid_l0.append(float(l0))
        else:
            diag_bars.append((u, v))
            diag_l0.append(float(l0))

    chords, chord_l0 = [], []
    if n_sides >= 4:
        step = n_sides // 2
        for s in range(1, n_stories + 1):
            base = s * n_sides
            for i in range(n_sides // 2 if n_sides % 2 == 0 else n_sides):
                j = (i + step) % n_sides
                chords.append((base + i, base + j))
                chord_l0.append(float(np.linalg.norm(m_dep.vertices[base + j] - m_dep.vertices[base + i])))

    rigid_bars_j = jnp.array(rigid_bars, dtype=jnp.int32)
    rigid_l0_j = jnp.array(rigid_l0, dtype=jnp.float64)
    diag_bars_j = jnp.array(diag_bars, dtype=jnp.int32)
    diag_l0_j = jnp.array(diag_l0, dtype=jnp.float64)
    chords_j = jnp.array(chords, dtype=jnp.int32) if chords else jnp.zeros((0, 2), dtype=jnp.int32)
    chord_l0_j = jnp.array(chord_l0, dtype=jnp.float64) if chord_l0 else jnp.zeros((0,), dtype=jnp.float64)
    k_diag_j = jnp.full((len(diag_bars),), float(k_diag), dtype=jnp.float64)
    k_chord_j = jnp.full((len(chords),), float(k_chord), dtype=jnp.float64)
    bot_ref = jnp.asarray(m_dep.vertices[:n_sides], dtype=jnp.float64)

    hinges_j = jnp.asarray(m_dep.hinges, dtype=jnp.int32)
    kh_j = jnp.asarray(m_dep.hinge_stiffness, dtype=jnp.float64)
    phi_all = np.stack(
        [np.asarray(dihedral_angles(jnp.asarray(exact_states[b].reshape((n_verts, 3))), hinges_j)) for b in range(n_branches)],
        axis=0,
    )
    phi_mid_np = np.arctan2(np.mean(np.sin(phi_all), axis=0), np.mean(np.cos(phi_all), axis=0))
    if story_hinge_biases is not None:
        if len(story_hinge_biases) != n_stories:
            raise ValueError(f"story_hinge_biases length ({len(story_hinge_biases)}) != n_stories ({n_stories}).")
        for idx, (_, j, k, _) in enumerate(m_dep.hinges):
            lo, hi = (int(j), int(k)) if j < k else (int(k), int(j))
            r_lo, r_hi = lo // n_sides, hi // n_sides
            if r_hi == r_lo + 1 and (hi - lo) == n_sides:
                phi_mid_np[idx] = float(
                    np.arctan2(
                        np.sin(phi_mid_np[idx] + story_hinge_biases[r_lo]),
                        np.cos(phi_mid_np[idx] + story_hinge_biases[r_lo]),
                    )
                )
    phi_mid_j = jnp.asarray(phi_mid_np, dtype=jnp.float64)
    pairs = build_contact_pairs(m_dep, mollifier_factor=1e-3)

    def constraint_fn(q_flat: jnp.ndarray) -> jnp.ndarray:
        q = q_flat.reshape((n_verts, 3))
        pin = (q[:n_sides] - bot_ref).reshape(-1)
        diff = q[rigid_bars_j[:, 1]] - q[rigid_bars_j[:, 0]]
        bar_c = 0.5 * (jnp.sum(diff * diff, axis=-1) - rigid_l0_j * rigid_l0_j)
        return jnp.concatenate([pin, bar_c], axis=0)

    def potential_fn(q_flat: jnp.ndarray) -> jnp.ndarray:
        q = q_flat.reshape((n_verts, 3))
        u = (
            bar_energy(q, diag_bars_j, diag_l0_j, k_diag_j)
            + hinge_energy(q, hinges_j, phi_mid_j, kh_j)
            + ipc_contact_energy(q, pairs, thickness=thickness, kappa=kappa)
        )
        if chords:
            u = u + bar_energy(q, chords_j, chord_l0_j, k_chord_j)
        return u

    top_z_idx = np.array([3 * (n_stories * n_sides + i) + 2 for i in range(n_sides)], dtype=np.int32)

    def observable_fn(samples: np.ndarray) -> np.ndarray:
        return np.mean(np.asarray(samples)[..., top_z_idx], axis=-1)

    h_cut = 0.5 * (h_dep + h_col)

    def branch_fn(samples: np.ndarray) -> np.ndarray:
        pts = np.asarray(samples, dtype=np.float64).reshape((-1, n_verts, 3))
        ring_z = np.mean(pts.reshape((-1, n_stories + 1, n_sides, 3))[..., 2], axis=-1)
        story_h = np.diff(ring_z, axis=-1)
        bits = (story_h < h_cut).astype(np.int64)
        weights = (1 << np.arange(n_stories, dtype=np.int64))[None, :]
        return np.sum(bits * weights, axis=-1)

    problem = BenchmarkProblem(
        name=f"kresling_s{n_stories}_n{n_sides}",
        mesh=m_dep,
        contact_pairs=pairs,
        q0=jnp.asarray(m_dep.vertices.reshape(-1), dtype=jnp.float64),
        potential_fn=potential_fn,
        constraint_fn=constraint_fn,
        observable_fn=observable_fn,
        n_dofs=3 * n_verts,
        n_constraints=3 * n_sides + len(rigid_bars),
        thickness=thickness,
        kappa=kappa,
        default_chmc_dt=0.04,
    )
    return problem, branch_fn, exact_states, h_col, tw_col


def default_scaling_problems() -> List[BenchmarkProblem]:
    """Standard 7-point DOF ladder spanning 12 -> 243 DOFs."""
    return [
        build_single_hinge_problem(),
        build_miura_problem(1, 1),
        build_miura_problem(1, 2),
        build_miura_problem(2, 2),
        build_miura_problem(3, 2),
        build_miura_problem(3, 3),
        build_miura_problem(4, 4),
    ]


# ---------------------------------------------------------------------------
# Benchmark runners
# ---------------------------------------------------------------------------


def _compile_and_time(fn: Callable[[jax.Array], Tuple], key: jax.Array):
    t_c0 = time.perf_counter()
    compiled = jax.jit(fn).lower(key).compile()
    compile_s = time.perf_counter() - t_c0

    t_r0 = time.perf_counter()
    out = compiled(key)
    jax.tree_util.tree_map(lambda x: x.block_until_ready() if hasattr(x, "block_until_ready") else x, out)
    wall_s = time.perf_counter() - t_r0
    return out, wall_s, compile_s


def run_scaling_benchmark(
    problems: Sequence[BenchmarkProblem] | None = None,
    n_chains: int = 8,
    n_samples: int = 120,
    n_leapfrog: int = 4,
    burn_in: int = 20,
    penalty_k: float = 1e4,
    beta: float = 1.0,
    newton_iters: int = 6,
    step_jitter: float = 0.0,
    use_verlet_above_dofs: int | None = None,
    tune_rw: bool = True,
    seed: int = 0,
    verbose: bool = True,
) -> List[ScalingResult]:
    """Benchmark RATTLE-CHMC vs. tuned ambient RW-MCMC across a sequence of DOF counts."""
    if problems is None:
        problems = default_scaling_problems()
    if burn_in >= n_samples:
        raise ValueError(f"burn_in ({burn_in}) must be < n_samples ({n_samples}).")

    results: List[ScalingResult] = []
    for idx, prob in enumerate(problems):
        k_chmc, k_tune, k_rw = jax.random.split(jax.random.PRNGKey(seed + 101 * idx), 3)
        n_verts = int(prob.mesh.vertices.shape[0])
        n_vf = int(prob.contact_pairs.vf_pairs.shape[0])
        n_ee = int(prob.contact_pairs.ee_pairs.shape[0])

        # --- RATTLE-CHMC (exact Verlet broad-phase when enabled for high DOFs) ---
        dt = prob.default_chmc_dt
        if use_verlet_above_dofs is not None and prob.n_dofs >= use_verlet_above_dofs:
            hinges_j = jnp.asarray(prob.mesh.hinges, dtype=jnp.int32)
            ra_j = jnp.asarray(prob.mesh.hinge_rest_angles, dtype=jnp.float64)
            kh_j = jnp.asarray(prob.mesh.hinge_stiffness, dtype=jnp.float64)

            def _el_fn(qf, h=hinges_j, ra=ra_j, kh=kh_j, nv=n_verts):
                return hinge_energy(qf.reshape((nv, 3)), h, ra, kh)

            t_r0 = time.perf_counter()
            v_st = run_verlet_chmc_chains(
                prob.q0, prob.mesh, _el_fn, prob.constraint_fn, k_chmc,
                thickness=prob.thickness, kappa=prob.kappa, skin=0.80,
                chunk_size=max(min(50, n_samples), 20), n_samples=n_samples,
                n_chains=n_chains, step_size=dt, n_leapfrog=n_leapfrog,
                beta=beta, newton_iters=newton_iters, step_jitter=step_jitter,
            )
            v_st.samples.block_until_ready()
            ch_wall = time.perf_counter() - t_r0
            ch_comp = 0.0
            ch_s, ch_acc, ch_c, ch_t = (
                v_st.samples, v_st.accept_rate, v_st.max_constraint_residual, v_st.max_tangent_residual
            )
        else:
            (ch_s, ch_acc, ch_c, ch_t), ch_wall, ch_comp = _compile_and_time(
                lambda k, p=prob, step=dt: _chmc_tuple(
                    p, k, n_samples=n_samples, n_chains=n_chains, step_size=step,
                    n_leapfrog=n_leapfrog, beta=beta, newton_iters=newton_iters,
                    step_jitter=step_jitter,
                ),
                k_chmc,
            )
        obs_ch = prob.observable_fn(np.asarray(ch_s[:, burn_in:, :]))
        ess_ch = compute_ess(obs_ch)
        ess_ref_ch = _loo_reference_ess(obs_ch) if obs_ch.shape[0] > 1 else None
        rhat_ch = compute_rhat(obs_ch)
        esjd_ch = compute_esjd(obs_ch)
        var_ch = float(np.var(obs_ch))
        sec_per_step_ch = max(ch_wall, 1e-12) / float(n_samples)
        min_d_ch, hits_ch = check_self_intersections(ch_s[:, burn_in:, :], n_verts, prob.contact_pairs)
        res_ch = ScalingResult(
            problem_name=prob.name,
            method="RATTLE-CHMC",
            n_dofs=prob.n_dofs,
            n_constraints=prob.n_constraints,
            n_vf_pairs=n_vf,
            n_ee_pairs=n_ee,
            accept_rate=float(ch_acc),
            ess=ess_ch,
            ess_per_sec=ess_ch / max(ch_wall, 1e-12),
            rhat=rhat_ch,
            wall_time_s=ch_wall,
            compile_time_s=ch_comp,
            max_constraint_residual=float(ch_c),
            max_tangent_residual=float(ch_t),
            min_panel_distance=min_d_ch,
            n_self_intersections=hits_ch,
            step_param=dt,
            ess_ref=ess_ref_ch,
            ess_ref_per_sec=None if ess_ref_ch is None else ess_ref_ch / max(ch_wall, 1e-12),
            obs_std=float(np.std(obs_ch)),
            esjd=esjd_ch,
            esjd_per_sec=esjd_ch / sec_per_step_ch,
            rel_var=1.0,
        )
        results.append(res_ch)

        # --- Tuned Ambient RW-MCMC ---
        if tune_rw:
            prop_std = tune_random_walk_std(
                prob.q0, prob.potential_fn, prob.constraint_fn, k_tune, penalty_k=penalty_k, beta=beta
            )
        else:
            prop_std = 2.38 / np.sqrt(max(beta * penalty_k * prob.n_dofs, 1.0))

        (rw_s, rw_acc, rw_c), rw_wall, rw_comp = _compile_and_time(
            lambda k, p=prob, std=prop_std: _rw_tuple(
                p, k, n_samples=n_samples, n_chains=n_chains, proposal_std=std,
                penalty_k=penalty_k, beta=beta,
            ),
            k_rw,
        )
        obs_rw = prob.observable_fn(np.asarray(rw_s[:, burn_in:, :]))
        ess_rw = compute_ess(obs_rw)
        ess_ref_rw = compute_reference_ess(obs_rw, obs_ch)
        rhat_rw = compute_rhat(obs_rw)
        esjd_rw = compute_esjd(obs_rw)
        var_rw = float(np.var(obs_rw))
        sec_per_step_rw = max(rw_wall, 1e-12) / float(n_samples)
        min_d_rw, hits_rw = check_self_intersections(rw_s[:, burn_in:, :], n_verts, prob.contact_pairs)
        res_rw = ScalingResult(
            problem_name=prob.name,
            method="RW-MCMC",
            n_dofs=prob.n_dofs,
            n_constraints=prob.n_constraints,
            n_vf_pairs=n_vf,
            n_ee_pairs=n_ee,
            accept_rate=float(rw_acc),
            ess=ess_rw,
            ess_per_sec=ess_rw / max(rw_wall, 1e-12),
            rhat=rhat_rw,
            wall_time_s=rw_wall,
            compile_time_s=rw_comp,
            max_constraint_residual=float(rw_c),
            max_tangent_residual=None,
            min_panel_distance=min_d_rw,
            n_self_intersections=hits_rw,
            step_param=prop_std,
            ess_ref=ess_ref_rw,
            ess_ref_per_sec=ess_ref_rw / max(rw_wall, 1e-12),
            obs_std=float(np.std(obs_rw)),
            esjd=esjd_rw,
            esjd_per_sec=esjd_rw / sec_per_step_rw,
            rel_var=var_rw / max(var_ch, 1e-18),
        )
        results.append(res_rw)

        if verbose:
            print(
                f"[{prob.name:9s} D={prob.n_dofs:3d} M={prob.n_constraints:3d}] "
                f"CHMC: acc={res_ch.accept_rate:.2f} Rhat={res_ch.rhat:.3f} ESS={res_ch.ess:6.1f} "
                f"ESS_ref={res_ch.ess_ref or 0.0:6.1f} ESJD/s={res_ch.esjd_per_sec:.4f} |c|={res_ch.max_constraint_residual:.1e} ({ch_wall:.2f}s) | "
                f"RW: acc={res_rw.accept_rate:.2f} Rhat={res_rw.rhat:.3f} ESS_ref={res_rw.ess_ref:.2f} "
                f"ESJD/s={res_rw.esjd_per_sec:.4e} |c|={res_rw.max_constraint_residual:.1e} ({rw_wall:.2f}s)"
            )
    return results


def _chmc_tuple(prob: BenchmarkProblem, key: jax.Array, **kwargs):
    st = run_chmc_chains(prob.q0, prob.potential_fn, prob.constraint_fn, key, **kwargs)
    return (st.samples, st.accept_rate, st.max_constraint_residual, st.max_tangent_residual)


def _rw_tuple(prob: BenchmarkProblem, key: jax.Array, **kwargs):
    st = run_random_walk_baseline(prob.q0, prob.potential_fn, prob.constraint_fn, key, **kwargs)
    return (st.samples, st.accept_rate, st.max_constraint_residual)


def run_branch_coverage_benchmark(
    n_stories: int = 1,
    n_sides: int = 4,
    beta_cold: float = 3.0,
    n_replicas: int = 6,
    beta_min: float = 0.15,
    n_chains: int = 6,
    n_rounds: int = 240,
    chmc_steps_per_swap: int = 2,
    burn_in_rounds: int = 80,
    n_leapfrog: int = 6,
    newton_iters: int = 10,
    penalty_k: float = 1e4,
    opt_restarts: int = 16,
    opt_init_std: float = 0.05,
    wide_init_std: float | None = 0.4,
    near_branch_rms: float = 0.05,
    adam_steps: int = 500,
    lbfgs_maxiter: int = 300,
    include_strong_baselines: bool = True,
    global_opt_restarts: int = 64,
    global_opt_std: float = 0.8,
    pt_rw_steps_per_swap: int | None = None,
    step_jitter: float = 0.0,
    seed: int = 0,
    verbose: bool = True,
) -> List[BranchCoverageResult]:
    """Compare multi-stable branch discovery on a Kresling tower across local and global baselines.

    All samplers start in the deployed state (``q0``). An optimizer end point only counts
    toward a branch if it lies within ``near_branch_rms`` (RMS vertex distance) of that
    branch's exact stable state, so distorted or penalty-violating end points are never
    credited. When ``include_strong_baselines=True``, additionally benchmarks non-strawman
    competitors: ``PT-RW-MCMC (DEO)`` on the exact same temperature ladder as ``PT-CHMC``
    (with ``max(chmc_steps_per_swap * n_leapfrog, 12)`` RW steps per swap), plus
    ``L-BFGS-B (global)`` with large random perturbations (``R=64, std=0.8``).
    """
    prob, branch_fn, exact_states, _, _ = build_kresling_tower_problem(n_stories=n_stories, n_sides=n_sides)
    n_verts = int(prob.mesh.vertices.shape[0])
    n_branches = 1 << n_stories
    keys = jax.random.split(jax.random.PRNGKey(seed), 10)

    def near_exact(x: np.ndarray) -> np.ndarray:
        d = np.asarray(x).reshape(-1, 1, n_verts, 3) - exact_states.reshape(1, -1, n_verts, 3)
        return np.sqrt(np.mean(np.sum(d * d, axis=-1), axis=-1)).min(axis=1) < near_branch_rms

    betas = make_beta_ladder(beta_min, beta_cold, n_replicas)
    dts = 0.045 / jnp.sqrt(jnp.maximum(betas / beta_min, 1.0))
    total_single_steps = n_rounds * chmc_steps_per_swap
    burn_single = burn_in_rounds * chmc_steps_per_swap
    results: List[BranchCoverageResult] = []

    # 1. PT-CHMC (DEO)
    t0 = time.perf_counter()
    u_guarded = forbid_panel_crossings(prob.potential_fn, prob.contact_pairs)
    pt = run_parallel_tempering_chmc(
        prob.q0, u_guarded, prob.constraint_fn, betas, keys[0],
        n_rounds=n_rounds, n_chains=n_chains, step_size=dts, n_leapfrog=n_leapfrog,
        chmc_steps_per_swap=chmc_steps_per_swap, swap_scheme="deo", newton_iters=newton_iters,
        step_jitter=step_jitter,
    )
    pt.samples.block_until_ready()
    pt_wall = time.perf_counter() - t0
    pt_cold = np.asarray(pt.samples[:, burn_in_rounds:, -1, :])
    pt_mind, pt_hits = check_self_intersections(pt_cold, n_verts, prob.contact_pairs)
    pt_found, pt_cov, pt_counts = compute_branch_coverage(pt_cold, branch_fn, n_branches)
    pt_rt = int(count_round_trips(pt.replica_labels).sum())
    results.append(
        BranchCoverageResult(
            problem_name=prob.name, method="PT-CHMC (DEO)", n_dofs=prob.n_dofs,
            n_constraints=prob.n_constraints, n_branches_total=n_branches,
            n_branches_found=pt_found, coverage=pt_cov, branch_counts=pt_counts,
            wall_time_s=pt_wall, max_constraint_residual=float(pt.max_constraint_residual),
            max_tangent_residual=float(pt.max_tangent_residual), min_panel_distance=pt_mind,
            n_self_intersections=pt_hits, round_trips=pt_rt,
            notes=f"K={n_replicas}, swap={np.round(np.asarray(pt.swap_accept_rates), 2).tolist()}",
        )
    )

    # 2. Single-temperature RATTLE-CHMC
    t0 = time.perf_counter()
    sc = run_chmc_chains(
        prob.q0, u_guarded, prob.constraint_fn, keys[1],
        n_samples=total_single_steps, n_chains=n_chains, step_size=float(dts[-1]),
        n_leapfrog=n_leapfrog, beta=beta_cold, newton_iters=newton_iters,
    )
    sc.samples.block_until_ready()
    sc_wall = time.perf_counter() - t0
    sc_post = np.asarray(sc.samples[:, burn_single:, :])
    sc_mind, sc_hits = check_self_intersections(sc_post, n_verts, prob.contact_pairs)
    sc_found, sc_cov, sc_counts = compute_branch_coverage(sc_post, branch_fn, n_branches)
    results.append(
        BranchCoverageResult(
            problem_name=prob.name, method="RATTLE-CHMC", n_dofs=prob.n_dofs,
            n_constraints=prob.n_constraints, n_branches_total=n_branches,
            n_branches_found=sc_found, coverage=sc_cov, branch_counts=sc_counts,
            wall_time_s=sc_wall, max_constraint_residual=float(sc.max_constraint_residual),
            max_tangent_residual=float(sc.max_tangent_residual), min_panel_distance=sc_mind,
            n_self_intersections=sc_hits, round_trips=None,
            notes=f"beta={beta_cold}, acc={float(sc.accept_rate):.3f}",
        )
    )

    # 3. Tuned ambient RW-MCMC
    prop_std = tune_random_walk_std(
        prob.q0, prob.potential_fn, prob.constraint_fn, keys[2], penalty_k=penalty_k, beta=beta_cold
    )
    t0 = time.perf_counter()
    rw = run_random_walk_baseline(
        prob.q0, prob.potential_fn, prob.constraint_fn, keys[3],
        n_samples=total_single_steps, n_chains=n_chains, proposal_std=prop_std,
        penalty_k=penalty_k, beta=beta_cold,
    )
    rw.samples.block_until_ready()
    rw_wall = time.perf_counter() - t0
    rw_post = np.asarray(rw.samples[:, burn_single:, :])
    rw_mind, rw_hits = check_self_intersections(rw_post, n_verts, prob.contact_pairs)
    rw_found, rw_cov, rw_counts = compute_branch_coverage(rw_post, branch_fn, n_branches)
    results.append(
        BranchCoverageResult(
            problem_name=prob.name, method="RW-MCMC", n_dofs=prob.n_dofs,
            n_constraints=prob.n_constraints, n_branches_total=n_branches,
            n_branches_found=rw_found, coverage=rw_cov, branch_counts=rw_counts,
            wall_time_s=rw_wall, max_constraint_residual=float(rw.max_constraint_residual),
            max_tangent_residual=None, min_panel_distance=rw_mind,
            n_self_intersections=rw_hits, round_trips=None,
            notes=f"k_pen={penalty_k:.0e}, std={prop_std:.2e}, acc={float(rw.accept_rate):.3f}",
        )
    )

    # 4-7. Multi-start Adam / L-BFGS-B (narrow starts around q0, plus optional wide starts)
    starts = [("multi", opt_init_std, keys[4], keys[5])]
    if wide_init_std is not None:
        starts.append(("wide multi", wide_init_std, keys[6], keys[7]))
    for tag, init_std, k_ad, k_lb in starts:
        for name, runner in (
            ("Adam", lambda k, sd=init_std: run_adam_baseline(
                prob.q0, prob.potential_fn, prob.constraint_fn, k,
                n_restarts=opt_restarts, n_steps=adam_steps, lr=5e-3,
                init_std=sd, penalty_k=penalty_k,
            )),
            ("L-BFGS-B", lambda k, sd=init_std: run_lbfgs_baseline(
                prob.q0, prob.potential_fn, prob.constraint_fn, k,
                n_restarts=opt_restarts, maxiter=lbfgs_maxiter,
                init_std=sd, penalty_k=penalty_k,
            )),
        ):
            t0 = time.perf_counter()
            op = runner(k_ad if name == "Adam" else k_lb)
            op_wall = time.perf_counter() - t0
            valid = near_exact(op.final_samples)
            op_mind, op_hits = check_self_intersections(op.final_samples, n_verts, prob.contact_pairs)
            op_found, op_cov, op_counts = compute_branch_coverage(
                op.final_samples, branch_fn, n_branches, valid_mask=valid
            )
            results.append(
                BranchCoverageResult(
                    problem_name=prob.name, method=f"{name} ({tag})", n_dofs=prob.n_dofs,
                    n_constraints=prob.n_constraints, n_branches_total=n_branches,
                    n_branches_found=op_found, coverage=op_cov, branch_counts=op_counts,
                    wall_time_s=op_wall, max_constraint_residual=op.max_constraint_residual,
                    max_tangent_residual=None, min_panel_distance=op_mind,
                    n_self_intersections=op_hits, round_trips=None,
                    notes=(
                        f"R={opt_restarts}, init_std={init_std}, conv={op.n_converged}/{opt_restarts}, "
                        f"near-branch={int(valid.sum())}/{opt_restarts}"
                    ),
                )
            )

    if include_strong_baselines:
        # 8. Parallel-Tempered Ambient RW-MCMC (DEO) on the EXACT same beta ladder
        rw_per_swap = (
            int(pt_rw_steps_per_swap)
            if pt_rw_steps_per_swap is not None
            else max(chmc_steps_per_swap * n_leapfrog, 12)
        )
        t0 = time.perf_counter()
        ptrw_s, _, _ptrw_acc, ptrw_sw, ptrw_c, ptrw_labels = run_parallel_tempering_rw_baseline(
            prob.q0, prob.potential_fn, prob.constraint_fn, betas, keys[8],
            n_rounds=n_rounds, n_chains=n_chains, rw_steps_per_swap=rw_per_swap,
            penalty_k=penalty_k, swap_scheme="deo",
        )
        ptrw_s.block_until_ready()
        ptrw_wall = time.perf_counter() - t0
        ptrw_cold = np.asarray(ptrw_s[:, burn_in_rounds:, -1, :])
        ptrw_mind, ptrw_hits = check_self_intersections(ptrw_cold, n_verts, prob.contact_pairs)
        ptrw_found, ptrw_cov, ptrw_counts = compute_branch_coverage(ptrw_cold, branch_fn, n_branches)
        ptrw_rt = int(count_round_trips(ptrw_labels).sum())
        results.append(
            BranchCoverageResult(
                problem_name=prob.name, method="PT-RW-MCMC (DEO)", n_dofs=prob.n_dofs,
                n_constraints=prob.n_constraints, n_branches_total=n_branches,
                n_branches_found=ptrw_found, coverage=ptrw_cov, branch_counts=ptrw_counts,
                wall_time_s=ptrw_wall, max_constraint_residual=float(ptrw_c),
                max_tangent_residual=None, min_panel_distance=ptrw_mind,
                n_self_intersections=ptrw_hits, round_trips=ptrw_rt,
                notes=(
                    f"K={n_replicas}, rw/swap={rw_per_swap}, k_pen={penalty_k:.0e}, "
                    f"swap={np.round(np.asarray(ptrw_sw), 2).tolist()}"
                ),
            )
        )

        # 9. Global multi-start L-BFGS-B (R=64, large std=0.8, strictly filtered via near_exact)
        t0 = time.perf_counter()
        lb_g = run_lbfgs_baseline(
            prob.q0, prob.potential_fn, prob.constraint_fn, keys[9],
            n_restarts=global_opt_restarts, maxiter=max(lbfgs_maxiter, 400),
            init_std=global_opt_std, penalty_k=penalty_k,
        )
        lb_g_wall = time.perf_counter() - t0
        valid_lbg = near_exact(lb_g.final_samples)
        lbg_mind, lbg_hits = check_self_intersections(lb_g.final_samples, n_verts, prob.contact_pairs)
        lbg_found, lbg_cov, lbg_counts = compute_branch_coverage(
            lb_g.final_samples, branch_fn, n_branches, valid_mask=valid_lbg
        )
        results.append(
            BranchCoverageResult(
                problem_name=prob.name, method="L-BFGS-B (global)", n_dofs=prob.n_dofs,
                n_constraints=prob.n_constraints, n_branches_total=n_branches,
                n_branches_found=lbg_found, coverage=lbg_cov, branch_counts=lbg_counts,
                wall_time_s=lb_g_wall, max_constraint_residual=lb_g.max_constraint_residual,
                max_tangent_residual=None, min_panel_distance=lbg_mind,
                n_self_intersections=lbg_hits, round_trips=None,
                notes=(
                    f"R={global_opt_restarts}, init_std={global_opt_std}, "
                    f"conv={lb_g.n_converged}/{global_opt_restarts}, "
                    f"near-branch={int(valid_lbg.sum())}/{global_opt_restarts}"
                ),
            )
        )

    if verbose:
        print(f"\n=== Branch Coverage: {prob.name} ({prob.n_dofs} DOFs, {n_branches} branches) ===")
        for r in results:
            print(
                f"  {r.method:16s}: {r.n_branches_found}/{r.n_branches_total} ({100*r.coverage:5.1f}%) "
                f"|c|={r.max_constraint_residual:.1e} min_d={r.min_panel_distance:.4f} "
                f"hits={r.n_self_intersections} ({r.wall_time_s:.2f}s)  {r.notes}"
            )
    return results


def run_penalty_sweep_benchmark(
    problem: BenchmarkProblem | None = None,
    penalty_ks: Sequence[float] = (1e4, 1e6, 1e8, 1e10),
    n_chains: int = 16,
    n_samples: int = 500,
    burn_in: int = 100,
    n_leapfrog: int = 14,
    beta: float = 1.0,
    newton_iters: int = 10,
    step_jitter: float = 0.2,
    seed: int = 0,
    verbose: bool = True,
) -> List[PenaltySweepResult]:
    """Compare converged RATTLE-CHMC against tuned ambient RW-MCMC as ``k_pen`` increases.

    Reports physical Expected Squared Jump Distance per second (``ESJD/s``) and relative
    variance recovery (``Var_est / Var_CHMC``), demonstrating why raw Geyer ESS/s is an
    artifact on frozen chains while physical exploration collapses as ``O(1 / k_pen)``.
    """
    prob = build_miura_problem(1, 1) if problem is None else problem
    if burn_in >= n_samples:
        raise ValueError(f"burn_in ({burn_in}) must be < n_samples ({n_samples}).")

    n_verts = int(prob.mesh.vertices.shape[0])
    results: List[PenaltySweepResult] = []
    keys = jax.random.split(jax.random.PRNGKey(seed), 1 + 2 * len(penalty_ks))

    # Reference RATTLE-CHMC (exact manifold, converged R-hat < 1.05)
    dt = prob.default_chmc_dt
    (ch_s, ch_acc, ch_c, ch_t), ch_wall, _ = _compile_and_time(
        lambda k: _chmc_tuple(
            prob, k, n_samples=n_samples, n_chains=n_chains, step_size=dt,
            n_leapfrog=n_leapfrog, beta=beta, newton_iters=newton_iters,
            step_jitter=step_jitter,
        ),
        keys[0],
    )
    obs_ch = prob.observable_fn(np.asarray(ch_s[:, burn_in:, :]))
    ess_ch = compute_ess(obs_ch)
    ess_ref_ch = _loo_reference_ess(obs_ch) if obs_ch.shape[0] > 1 else None
    rhat_ch = compute_rhat(obs_ch)
    esjd_ch = compute_esjd(obs_ch)
    var_ch = float(np.var(obs_ch))
    sec_per_step_ch = max(ch_wall, 1e-12) / float(n_samples)
    mind_ch, hits_ch = check_self_intersections(ch_s[:, burn_in:, :], n_verts, prob.contact_pairs)
    results.append(
        PenaltySweepResult(
            problem_name=prob.name,
            method="RATTLE-CHMC",
            penalty_k=None,
            step_param=dt,
            accept_rate=float(ch_acc),
            ess=ess_ch,
            ess_per_sec=ess_ch / max(ch_wall, 1e-12),
            rhat=rhat_ch,
            obs_std=float(np.std(obs_ch)),
            wall_time_s=ch_wall,
            max_constraint_residual=float(ch_c),
            max_tangent_residual=float(ch_t),
            min_panel_distance=mind_ch,
            n_self_intersections=hits_ch,
            ess_ref=ess_ref_ch,
            esjd=esjd_ch,
            esjd_per_sec=esjd_ch / sec_per_step_ch,
            rel_var=1.0,
        )
    )

    for idx, k_pen in enumerate(penalty_ks):
        k_tune = keys[1 + 2 * idx]
        k_rw = keys[2 + 2 * idx]
        prop_std = tune_random_walk_std(
            prob.q0, prob.potential_fn, prob.constraint_fn, k_tune, penalty_k=float(k_pen), beta=beta
        )
        (rw_s, rw_acc, rw_c), rw_wall, _ = _compile_and_time(
            lambda k, std=prop_std, kp=float(k_pen): _rw_tuple(
                prob, k, n_samples=n_samples, n_chains=n_chains, proposal_std=std,
                penalty_k=kp, beta=beta,
            ),
            k_rw,
        )
        obs_rw = prob.observable_fn(np.asarray(rw_s[:, burn_in:, :]))
        ess_rw = compute_ess(obs_rw)
        ess_ref_rw = compute_reference_ess(obs_rw, obs_ch)
        rhat_rw = compute_rhat(obs_rw)
        esjd_rw = compute_esjd(obs_rw)
        var_rw = float(np.var(obs_rw))
        sec_per_step_rw = max(rw_wall, 1e-12) / float(n_samples)
        mind_rw, hits_rw = check_self_intersections(rw_s[:, burn_in:, :], n_verts, prob.contact_pairs)
        results.append(
            PenaltySweepResult(
                problem_name=prob.name,
                method=f"RW-MCMC (k={k_pen:.0e})",
                penalty_k=float(k_pen),
                step_param=prop_std,
                accept_rate=float(rw_acc),
                ess=ess_rw,
                ess_per_sec=ess_rw / max(rw_wall, 1e-12),
                rhat=rhat_rw,
                obs_std=float(np.std(obs_rw)),
                wall_time_s=rw_wall,
                max_constraint_residual=float(rw_c),
                max_tangent_residual=None,
                min_panel_distance=mind_rw,
                n_self_intersections=hits_rw,
                ess_ref=ess_ref_rw,
                esjd=esjd_rw,
                esjd_per_sec=esjd_rw / sec_per_step_rw,
                rel_var=var_rw / max(var_ch, 1e-18),
            )
        )

    if verbose:
        print(f"\n=== Penalty-Matched Collapse Sweep: {prob.name} ({prob.n_dofs} DOFs) ===")
        for r in results:
            print(
                f"  {r.method:20s}: step={r.step_param:.2e} acc={r.accept_rate:.3f} "
                f"|c|={r.max_constraint_residual:.2e} std={r.obs_std:.5f} relVar={r.rel_var:.2e} "
                f"ESJD/s={r.esjd_per_sec:.4e} R-hat={r.rhat:.4f}"
            )
    return results


def format_penalty_markdown(results: Sequence[PenaltySweepResult]) -> str:
    """Format penalty-sweep rows as a GitHub-flavored Markdown table."""
    lines = [
        "| Method | Penalty `k_pen` | Step | Acc | Max `\\|c\\|` | Fold `std` | ESS_ref | ESJD/s | R-hat | Min `d` |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        kp = f"`{r.penalty_k:.0e}`" if r.penalty_k is not None else "Exact (manifold)"
        rhat_str = f"{r.rhat:.3f}" if np.isfinite(r.rhat) else "nan"
        er_str = f"{r.ess_ref:.1f}" if r.ess_ref is not None else "N/A"
        lines.append(
            f"| {r.method} | {kp} | `{r.step_param:.2e}` | {r.accept_rate:.3f} | "
            f"`{r.max_constraint_residual:.2e}` | {r.obs_std:.5f} | {er_str} | "
            f"`{r.esjd_per_sec:.2e}` | {rhat_str} | {r.min_panel_distance:.4f} |"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Formatting & CLI
# ---------------------------------------------------------------------------


def format_scaling_markdown(results: Sequence[ScalingResult]) -> str:
    """Format scaling benchmark rows as a GitHub-flavored Markdown table."""
    lines = [
        "| Problem | DOFs | Constr | Method | Step | Acc | ESS | ESS_ref | ESJD/s | Wall (s) | R-hat | Max `\\|c\\|` | Max `\\|Jp\\|` | Min `d` | Hits |",
        "| :--- | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        t_str = f"`{r.max_tangent_residual:.2e}`" if r.max_tangent_residual is not None else "N/A"
        rhat_str = f"{r.rhat:.3f}" if np.isfinite(r.rhat) else "nan"
        er_str = f"{r.ess_ref:.1f}" if r.ess_ref is not None else "N/A"
        lines.append(
            f"| `{r.problem_name}` | {r.n_dofs} | {r.n_constraints} | {r.method} | "
            f"`{r.step_param:.2e}` | {r.accept_rate:.3f} | {r.ess:.1f} | {er_str} | "
            f"`{r.esjd_per_sec:.2e}` | {r.wall_time_s:.3f} | {rhat_str} | `{r.max_constraint_residual:.2e}` | "
            f"{t_str} | {r.min_panel_distance:.4f} | {r.n_self_intersections} |"
        )
    return "\n".join(lines)


def format_branch_markdown(results: Sequence[BranchCoverageResult]) -> str:
    """Format branch-coverage benchmark rows as a GitHub-flavored Markdown table."""
    lines = [
        "| Problem | DOFs | Method | Branches | Coverage | Max `\\|c\\|` | Max `\\|Jp\\|` | Min `d` | Hits | Round Trips | Wall (s) | Notes |",
        "| :--- | ---: | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for r in results:
        t_str = f"`{r.max_tangent_residual:.2e}`" if r.max_tangent_residual is not None else "N/A"
        rt_str = str(r.round_trips) if r.round_trips is not None else "N/A"
        lines.append(
            f"| `{r.problem_name}` | {r.n_dofs} | {r.method} | "
            f"{r.n_branches_found}/{r.n_branches_total} | {100.0 * r.coverage:.1f}% | "
            f"`{r.max_constraint_residual:.2e}` | {t_str} | {r.min_panel_distance:.4f} | "
            f"{r.n_self_intersections} | {rt_str} | {r.wall_time_s:.2f} | {r.notes} |"
        )
    return "\n".join(lines)


def save_results_json(
    path: str | Path,
    scaling: Sequence[ScalingResult] = (),
    branches: Sequence[BranchCoverageResult] = (),
    penalty_sweep: Sequence[PenaltySweepResult] = (),
) -> None:
    """Serialize benchmark outputs to JSON for plotting or downstream analysis."""
    payload = {
        "scaling": [asdict(r) for r in scaling],
        "branches": [asdict(r) for r in branches],
        "penalty_sweep": [asdict(r) for r in penalty_sweep],
    }
    Path(path).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    jax.config.update("jax_enable_x64", True)
    parser = argparse.ArgumentParser(description="Run manifold-chmc Phase 4 benchmarks.")
    parser.add_argument("--mode", choices=["all", "scaling", "branches", "penalty"], default="all")
    parser.add_argument("--n-chains", type=int, default=8)
    parser.add_argument("--n-samples", type=int, default=1000)
    parser.add_argument("--n-leapfrog", type=int, default=8)
    parser.add_argument("--burn-in", type=int, default=200)
    parser.add_argument("--step-jitter", type=float, default=0.2)
    parser.add_argument("--use-verlet-above", type=int, default=200)
    parser.add_argument("--stories", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--out-json", type=str, default=None)
    args = parser.parse_args()
    if args.out_json and Path(args.out_json).exists():
        # The archived files also hold rows from longer runs that this command does not produce.
        parser.error(f"{args.out_json} already exists; choose a new file name.")

    scaling: List[ScalingResult] = []
    branches: List[BranchCoverageResult] = []
    penalty: List[PenaltySweepResult] = []

    if args.mode in ("all", "scaling"):
        scaling = run_scaling_benchmark(
            n_chains=args.n_chains,
            n_samples=args.n_samples,
            n_leapfrog=args.n_leapfrog,
            burn_in=args.burn_in,
            step_jitter=args.step_jitter,
            use_verlet_above_dofs=args.use_verlet_above if args.use_verlet_above > 0 else None,
        )
        print("\n" + format_scaling_markdown(scaling))

    if args.mode in ("all", "branches"):
        for s in args.stories:
            n_rounds = 240 if s == 1 else 320
            n_replicas = 6 if s == 1 else 8
            branches.extend(
                run_branch_coverage_benchmark(
                    n_stories=s, n_replicas=n_replicas, n_rounds=n_rounds
                )
            )
        print("\n" + format_branch_markdown(branches))

    if args.mode in ("all", "penalty"):
        penalty = run_penalty_sweep_benchmark()
        print("\n" + format_penalty_markdown(penalty))

    if args.out_json:
        save_results_json(args.out_json, scaling=scaling, branches=branches, penalty_sweep=penalty)


if __name__ == "__main__":
    main()

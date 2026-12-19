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
    dihedral_angles,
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
    run_random_walk_baseline,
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


def check_self_intersections(
    samples: np.ndarray | jnp.ndarray,
    n_verts: int,
    contact_pairs: ContactPairs,
    tol: float = 1e-6,
    chunk_size: int = 256,
) -> Tuple[float, int]:
    """Evaluate minimum VF/EE panel separation and collision count across sampled states."""
    flat = np.asarray(samples, dtype=np.float64).reshape((-1, n_verts, 3))
    if flat.shape[0] == 0:
        return float("inf"), 0

    mind_fn = jax.jit(jax.vmap(lambda q: min_panel_distance(q, contact_pairs)))
    min_d = float("inf")
    n_hits = 0
    for start in range(0, flat.shape[0], chunk_size):
        batch = jnp.asarray(flat[start : start + chunk_size], dtype=jnp.float64)
        dists = np.asarray(mind_fn(batch))
        min_d = min(min_d, float(np.min(dists)))
        n_hits += int(np.sum(dists <= tol))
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
    thickness: float = 0.08,
    kappa: float = 2500.0,
) -> Tuple[BenchmarkProblem, Callable[[np.ndarray], np.ndarray], np.ndarray, float, float]:
    """Build a multi-story alternating Kresling tower with ``2^n_stories`` bistable branches.

    Bottom ring is pinned; upper polygon rings and vertical bars are held strictly rigid;
    diagonal bars (driving bistable snapping), upper-ring stiffening chords, symmetric
    midpoint dihedral hinges (with ``k_ring_crease = 0`` for exact degeneracy across all
    ``2^n_stories`` branches), and finite-thickness VF/EE IPC barriers enter ``U(q)``.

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
        k_ring_crease=0.0,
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
    phi_mid_j = jnp.asarray(np.arctan2(np.mean(np.sin(phi_all), axis=0), np.mean(np.cos(phi_all), axis=0)))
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

        # --- RATTLE-CHMC ---
        dt = prob.default_chmc_dt
        (ch_s, ch_acc, ch_c, ch_t), ch_wall, ch_comp = _compile_and_time(
            lambda k, p=prob, step=dt: _chmc_tuple(
                p, k, n_samples=n_samples, n_chains=n_chains, step_size=step,
                n_leapfrog=n_leapfrog, beta=beta, newton_iters=newton_iters,
            ),
            k_chmc,
        )
        obs_ch = prob.observable_fn(np.asarray(ch_s[:, burn_in:, :]))
        ess_ch = compute_ess(obs_ch)
        rhat_ch = compute_rhat(obs_ch)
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
        rhat_rw = compute_rhat(obs_rw)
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
        )
        results.append(res_rw)

        if verbose:
            print(
                f"[{prob.name:9s} D={prob.n_dofs:3d} M={prob.n_constraints:3d}] "
                f"CHMC: acc={res_ch.accept_rate:.2f} ESS={res_ch.ess:6.1f} ESS/s={res_ch.ess_per_sec:6.1f} "
                f"|c|={res_ch.max_constraint_residual:.1e} min_d={res_ch.min_panel_distance:.3f} ({ch_wall:.2f}s) | "
                f"RW: acc={res_rw.accept_rate:.2f} ESS={res_rw.ess:6.1f} ESS/s={res_rw.ess_per_sec:6.1f} "
                f"|c|={res_rw.max_constraint_residual:.1e} ({rw_wall:.2f}s)"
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
    adam_steps: int = 500,
    lbfgs_maxiter: int = 300,
    seed: int = 0,
    verbose: bool = True,
) -> List[BranchCoverageResult]:
    """Compare multi-stable branch discovery on a Kresling tower across all 5 methods.

    All samplers start strictly in the deployed state (``q0``); multi-start Adam and
    L-BFGS-B start from Gaussian perturbations of std ``opt_init_std`` around ``q0``.
    """
    prob, branch_fn, _, _, _ = build_kresling_tower_problem(n_stories=n_stories, n_sides=n_sides)
    n_verts = int(prob.mesh.vertices.shape[0])
    n_branches = 1 << n_stories
    keys = jax.random.split(jax.random.PRNGKey(seed), 6)

    betas = make_beta_ladder(beta_min, beta_cold, n_replicas)
    dts = 0.045 / jnp.sqrt(jnp.maximum(betas / beta_min, 1.0))
    total_single_steps = n_rounds * chmc_steps_per_swap
    burn_single = burn_in_rounds * chmc_steps_per_swap
    results: List[BranchCoverageResult] = []

    # 1. PT-CHMC (DEO)
    t0 = time.perf_counter()
    pt = run_parallel_tempering_chmc(
        prob.q0, prob.potential_fn, prob.constraint_fn, betas, keys[0],
        n_rounds=n_rounds, n_chains=n_chains, step_size=dts, n_leapfrog=n_leapfrog,
        chmc_steps_per_swap=chmc_steps_per_swap, swap_scheme="deo", newton_iters=newton_iters,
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
        prob.q0, prob.potential_fn, prob.constraint_fn, keys[1],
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

    # 4. Multi-start Adam
    t0 = time.perf_counter()
    ad = run_adam_baseline(
        prob.q0, prob.potential_fn, prob.constraint_fn, keys[4],
        n_restarts=opt_restarts, n_steps=adam_steps, lr=5e-3,
        init_std=opt_init_std, penalty_k=penalty_k,
    )
    ad_wall = time.perf_counter() - t0
    ad_mind, ad_hits = check_self_intersections(ad.final_samples, n_verts, prob.contact_pairs)
    ad_found, ad_cov, ad_counts = compute_branch_coverage(ad.final_samples, branch_fn, n_branches)
    results.append(
        BranchCoverageResult(
            problem_name=prob.name, method="Adam (multi)", n_dofs=prob.n_dofs,
            n_constraints=prob.n_constraints, n_branches_total=n_branches,
            n_branches_found=ad_found, coverage=ad_cov, branch_counts=ad_counts,
            wall_time_s=ad_wall, max_constraint_residual=ad.max_constraint_residual,
            max_tangent_residual=None, min_panel_distance=ad_mind,
            n_self_intersections=ad_hits, round_trips=None,
            notes=f"R={opt_restarts}, init_std={opt_init_std}, conv={ad.n_converged}/{opt_restarts}",
        )
    )

    # 5. Multi-start L-BFGS-B
    t0 = time.perf_counter()
    lb = run_lbfgs_baseline(
        prob.q0, prob.potential_fn, prob.constraint_fn, keys[5],
        n_restarts=opt_restarts, maxiter=lbfgs_maxiter,
        init_std=opt_init_std, penalty_k=penalty_k,
    )
    lb_wall = time.perf_counter() - t0
    lb_mind, lb_hits = check_self_intersections(lb.final_samples, n_verts, prob.contact_pairs)
    lb_found, lb_cov, lb_counts = compute_branch_coverage(lb.final_samples, branch_fn, n_branches)
    results.append(
        BranchCoverageResult(
            problem_name=prob.name, method="L-BFGS-B (multi)", n_dofs=prob.n_dofs,
            n_constraints=prob.n_constraints, n_branches_total=n_branches,
            n_branches_found=lb_found, coverage=lb_cov, branch_counts=lb_counts,
            wall_time_s=lb_wall, max_constraint_residual=lb.max_constraint_residual,
            max_tangent_residual=None, min_panel_distance=lb_mind,
            n_self_intersections=lb_hits, round_trips=None,
            notes=f"R={opt_restarts}, init_std={opt_init_std}, conv={lb.n_converged}/{opt_restarts}",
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
    n_samples: int = 300,
    burn_in: int = 50,
    n_leapfrog: int = 6,
    beta: float = 1.0,
    newton_iters: int = 8,
    seed: int = 0,
    verbose: bool = True,
) -> List[PenaltySweepResult]:
    """Compare RATTLE-CHMC against tuned ambient RW-MCMC as quadratic penalty ``k_pen`` increases.

    Demonstrates empirically how forcing ambient RW-MCMC toward RATTLE-CHMC's constraint
    accuracy shrinks ``proposal_std ~ 1 / sqrt(k_pen)`` and freezes exploration (``obs_std``
    and ``ESS/s`` collapse while ``R-hat`` blows up).
    """
    prob = build_miura_problem(1, 1) if problem is None else problem
    if burn_in >= n_samples:
        raise ValueError(f"burn_in ({burn_in}) must be < n_samples ({n_samples}).")

    n_verts = int(prob.mesh.vertices.shape[0])
    results: List[PenaltySweepResult] = []
    keys = jax.random.split(jax.random.PRNGKey(seed), 1 + 2 * len(penalty_ks))

    # Reference RATTLE-CHMC (exact manifold, no penalty needed)
    dt = prob.default_chmc_dt
    (ch_s, ch_acc, ch_c, ch_t), ch_wall, _ = _compile_and_time(
        lambda k: _chmc_tuple(
            prob, k, n_samples=n_samples, n_chains=n_chains, step_size=dt,
            n_leapfrog=n_leapfrog, beta=beta, newton_iters=newton_iters,
        ),
        keys[0],
    )
    obs_ch = prob.observable_fn(np.asarray(ch_s[:, burn_in:, :]))
    ess_ch = compute_ess(obs_ch)
    rhat_ch = compute_rhat(obs_ch)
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
        rhat_rw = compute_rhat(obs_rw)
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
            )
        )

    if verbose:
        print(f"\n=== Penalty-Matched Collapse Sweep: {prob.name} ({prob.n_dofs} DOFs) ===")
        for r in results:
            print(
                f"  {r.method:20s}: step={r.step_param:.2e} acc={r.accept_rate:.3f} "
                f"|c|={r.max_constraint_residual:.2e} obs_std={r.obs_std:.4f} "
                f"ESS={r.ess:6.1f} ESS/s={r.ess_per_sec:7.1f} R-hat={r.rhat:.3f}"
            )
    return results


def format_penalty_markdown(results: Sequence[PenaltySweepResult]) -> str:
    """Format penalty-sweep rows as a GitHub-flavored Markdown table."""
    lines = [
        "| Method | Penalty `k_pen` | Step | Acc | Max `\\|c\\|` | Fold `std` | ESS | Wall (s) | ESS/s | R-hat | Min `d` |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        kp = f"`{r.penalty_k:.0e}`" if r.penalty_k is not None else "Exact (manifold)"
        rhat_str = f"{r.rhat:.3f}" if np.isfinite(r.rhat) else "nan"
        lines.append(
            f"| {r.method} | {kp} | `{r.step_param:.2e}` | {r.accept_rate:.3f} | "
            f"`{r.max_constraint_residual:.2e}` | {r.obs_std:.5f} | {r.ess:.1f} | "
            f"{r.wall_time_s:.3f} | {r.ess_per_sec:.2f} | {rhat_str} | {r.min_panel_distance:.4f} |"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Formatting & CLI
# ---------------------------------------------------------------------------


def format_scaling_markdown(results: Sequence[ScalingResult]) -> str:
    """Format scaling benchmark rows as a GitHub-flavored Markdown table."""
    lines = [
        "| Problem | DOFs | Constr | Method | Step | Acc | ESS | Wall (s) | ESS/s | R-hat | Max `\\|c\\|` | Max `\\|Jp\\|` | Min `d` | Hits |",
        "| :--- | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        t_str = f"`{r.max_tangent_residual:.2e}`" if r.max_tangent_residual is not None else "N/A"
        rhat_str = f"{r.rhat:.3f}" if np.isfinite(r.rhat) else "nan"
        lines.append(
            f"| `{r.problem_name}` | {r.n_dofs} | {r.n_constraints} | {r.method} | "
            f"`{r.step_param:.2e}` | {r.accept_rate:.3f} | {r.ess:.1f} | {r.wall_time_s:.3f} | "
            f"{r.ess_per_sec:.2f} | {rhat_str} | `{r.max_constraint_residual:.2e}` | "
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
    parser.add_argument("--n-samples", type=int, default=120)
    parser.add_argument("--burn-in", type=int, default=20)
    parser.add_argument("--stories", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--out-json", type=str, default=None)
    args = parser.parse_args()

    scaling: List[ScalingResult] = []
    branches: List[BranchCoverageResult] = []
    penalty: List[PenaltySweepResult] = []

    if args.mode in ("all", "scaling"):
        scaling = run_scaling_benchmark(
            n_chains=args.n_chains, n_samples=args.n_samples, burn_in=args.burn_in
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

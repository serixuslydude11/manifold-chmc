"""Differentiable inverse design via thermodynamic free-energy gradients and IFT.

Never backpropagates through discrete Metropolis-Hastings accept/reject steps.
Implements two exact, mathematically grounded differentiation frameworks:
1. Constrained-equilibrium Implicit Function Theorem (IFT) adjoint differentiation:
   solves the KKT stationarity system at constrained equilibria on M = {q: c(q, theta) = 0}
   and computes exact total derivatives dL(q*(theta), theta) / dtheta via a single symmetric
   KKT adjoint solve (supporting both theta-dependent potentials and theta-dependent
   holonomic constraints).
2. Thermodynamic free-energy gradients over PT-CHMC-discovered basins:
   computes grad_theta F_k(theta) = E_{pi_theta^(k)}[grad_theta U_theta(q)] and bounded
   KL basin-occupancy gradients beta * (p_B* - p_B(theta)) * (grad F_B - grad F_A),
   paired with optax optimizers to program multi-stable energy landscapes under active
   finite-thickness IPC contact barriers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, NamedTuple, Sequence, Tuple
import weakref

import jax
import jax.numpy as jnp
import numpy as np
import optax
from scipy.optimize import minimize

from manifold_chmc.geometry import BarHingeMesh, kresling_dual_state, make_kresling_cell
from manifold_chmc.physics import (
    ContactPairs,
    bar_energy,
    build_contact_pairs,
    build_edge_face_pairs,
    build_ipc_friction_state,
    count_panel_crossings,
    dihedral_angles,
    forbid_panel_crossings,
    hinge_energy,
    ipc_contact_energy,
    ipc_friction_potential,
    min_panel_distance,
    quadratic_contact_energy,
)
from manifold_chmc.samplers import (
    ParallelTemperingStats,
    make_beta_ladder,
    run_parallel_tempering_chmc,
)


# Cardstock in the fold test: 0.3 mm at the 40 mm-per-unit print scale of the cut patterns.
CARDSTOCK_THICKNESS = 0.3 / 40.0
# The barrier energy grows with thickness squared, so this gives 0.3 mm sheet the same barrier
# height as kappa = 500 at a thickness of 0.16, the setting of the earlier thick-panel study.
CARDSTOCK_KAPPA = 500.0 * (0.16 / CARDSTOCK_THICKNESS) ** 2


@dataclass(frozen=True)
class ConstrainedEquilibrium:
    """Converged KKT constrained equilibrium (q*, lambda*) on M = {q: c(q, theta) = 0}."""

    q_star: jnp.ndarray
    lam_star: jnp.ndarray
    energy: float
    stationarity_residual: float
    constraint_residual: float
    min_reduced_hessian_eig: float
    n_iters: int
    converged: bool


@dataclass(frozen=True)
class InverseDesignHistory:
    """Per-iteration trace of an inverse-design optimization run."""

    thetas: List[np.ndarray]
    losses: List[float]
    grad_norms: List[float]
    metrics: List[Dict[str, float]]


@dataclass(frozen=True)
class FreeEnergyDesignResult:
    """Outputs of a thermodynamic free-energy inverse design optimization."""

    theta_init: np.ndarray
    theta_opt: np.ndarray
    target_prob_b: float
    init_prob_b: float
    final_prob_b: float
    final_prob_b_std_err: float
    history: InverseDesignHistory
    final_pt_stats: ParallelTemperingStats
    final_min_panel_distance: float


@dataclass(frozen=True)
class KreslingThicknessDesignResult:
    """Comparison of zero-thickness vs. finite-thickness IFT inverse design."""

    name: str
    thickness: float
    kappa: float
    theta_init: np.ndarray
    theta_opt: np.ndarray
    q_dep: np.ndarray
    q_col: np.ndarray
    energy_dep: float
    energy_col: float
    energy_gap: float
    stroke: float
    min_panel_distance_dep: float
    min_panel_distance_col: float
    n_panel_crossings_col: int
    max_constraint_residual: float
    history: InverseDesignHistory


@dataclass(frozen=True)
class StentThicknessDesignResult:
    """Outputs of zero- vs. finite-thickness IFT inverse design on a cylindrical stent."""

    name: str
    n_circ: int
    thickness: float
    kappa: float
    theta_init: np.ndarray
    theta_opt: np.ndarray
    q_dep: np.ndarray
    q_crimped: np.ndarray
    q_trajectory: np.ndarray
    r_rms_dep: float
    r_rms_crimped: float
    r_max_dep: float
    r_max_crimped: float
    r_in_dep: float
    r_in_crimped: float
    area_compaction_pct: float
    min_panel_distance_dep: float
    min_panel_distance_crimped: float
    min_panel_distance_during_opt: float
    n_path_crossings: int
    vert_dihedral_deg_crimped: float
    max_constraint_residual: float
    max_stationarity_residual: float
    history: InverseDesignHistory


# ---------------------------------------------------------------------------
# 1. Constrained Equilibrium Solver & Exact IFT Adjoint Differentiation
# ---------------------------------------------------------------------------


def _lagrangian(
    q: jnp.ndarray,
    lam: jnp.ndarray,
    theta: jnp.ndarray,
    potential_fn: Callable[[jnp.ndarray, jnp.ndarray], jnp.ndarray],
    constraint_fn: Callable[[jnp.ndarray, jnp.ndarray], jnp.ndarray],
) -> jnp.ndarray:
    return potential_fn(q, theta) + jnp.dot(lam, constraint_fn(q, theta))


_KKT_CACHE: "weakref.WeakKeyDictionary[Callable, weakref.WeakKeyDictionary[Callable, Tuple[Callable, Callable, Callable, Callable]]]" = weakref.WeakKeyDictionary()


def _get_kkt_fns(
    potential_fn: Callable[[jnp.ndarray, jnp.ndarray], jnp.ndarray],
    constraint_fn: Callable[[jnp.ndarray, jnp.ndarray], jnp.ndarray],
):
    """Cache JIT-compiled (u, vg_u, jac_c, hess_l) weakly keyed by (potential_fn, constraint_fn)."""
    try:
        inner = _KKT_CACHE.get(potential_fn)
        if inner is not None:
            cached = inner.get(constraint_fn)
            if cached is not None:
                return cached
    except TypeError:
        inner = None

    u_jit = jax.jit(potential_fn)
    vg_u = jax.jit(jax.value_and_grad(potential_fn, argnums=0))
    jac_c = jax.jit(jax.jacrev(constraint_fn, argnums=0))
    hess_l = jax.jit(
        jax.hessian(lambda x, l, t: potential_fn(x, t) + jnp.dot(l, constraint_fn(x, t)), argnums=0)
    )
    fns = (u_jit, vg_u, jac_c, hess_l)
    try:
        if inner is None:
            inner = weakref.WeakKeyDictionary()
            _KKT_CACHE[potential_fn] = inner
        inner[constraint_fn] = fns
    except TypeError:
        pass
    return fns


def solve_constrained_equilibrium(
    q_init: jnp.ndarray,
    theta: jnp.ndarray,
    potential_fn: Callable[[jnp.ndarray, jnp.ndarray], jnp.ndarray],
    constraint_fn: Callable[[jnp.ndarray, jnp.ndarray], jnp.ndarray],
    max_iters: int = 60,
    tol: float = 1e-10,
    c_tol: float = 1e-11,
    reg: float = 1e-12,
    enforce_minimum: bool = True,
) -> ConstrainedEquilibrium:
    """Find a local constrained equilibrium (q*, lam*) via inertia-regularized KKT Newton.

    Solves the KKT stationarity conditions::

        grad_q U(q*, theta) + J_q(q*, theta)^T lam* = 0
        c(q*, theta)                                = 0

    using exact second-order Hessian-of-Lagrangian steps with nullspace inertia
    regularization (ensuring descent into a local minimum when ``enforce_minimum=True``)
    and exact L1 merit-function backtracking line search.
    """
    q = jnp.asarray(q_init, dtype=jnp.float64)
    th = theta if isinstance(theta, tuple) else jnp.asarray(theta, dtype=jnp.float64)
    d = int(q.shape[0])

    u_jit, vg_u, jac_c, hess_l = _get_kkt_fns(potential_fn, constraint_fn)

    c0 = constraint_fn(q, th)
    m = int(c0.shape[0])
    _, g0 = vg_u(q, th)
    J0 = jac_c(q, th)
    # Least-squares multiplier estimate minimizing ||g + J^T lam||_2
    lam = -jnp.linalg.solve(J0 @ J0.T + reg * jnp.eye(m, dtype=q.dtype), J0 @ g0)

    stat_res = float("inf")
    c_res = float("inf")
    min_eig = float("nan")
    converged = False
    eye_d = np.eye(d, dtype=np.float64)
    eye_m = np.eye(m, dtype=np.float64)

    n_done = 0
    for it in range(max_iters):
        n_done = it
        u_val, g_val = vg_u(q, th)
        c_val = constraint_fn(q, th)
        J_val = jac_c(q, th)

        g_np = np.asarray(g_val, dtype=np.float64)
        c_np = np.asarray(c_val, dtype=np.float64)
        J_np = np.asarray(J_val, dtype=np.float64)
        lam_np = np.asarray(lam, dtype=np.float64)

        grad_l = g_np + J_np.T @ lam_np
        stat_res = float(np.max(np.abs(grad_l)))
        c_res = float(np.max(np.abs(c_np)))

        H_np = np.asarray(hess_l(q, lam, th), dtype=np.float64)
        H_np = 0.5 * (H_np + H_np.T)

        # Compute reduced Hessian Z^T H Z in tangent space ker(J) for inertia control
        _, _, vt = np.linalg.svd(J_np, full_matrices=True)
        Z = vt[m:].T if d > m else np.zeros((d, 0), dtype=np.float64)
        if Z.shape[1] > 0:
            H_red = Z.T @ H_np @ Z
            H_red = 0.5 * (H_red + H_red.T)
            min_eig = float(np.min(np.linalg.eigvalsh(H_red)))
        else:
            min_eig = float("inf")

        if stat_res < tol and c_res < c_tol and (not enforce_minimum or min_eig >= -1e-9):
            converged = True
            break

        gamma = 0.0
        if enforce_minimum and Z.shape[1] > 0 and min_eig <= 1e-6:
            gamma = max(-min_eig + 1e-2, 1e-3)

        # Assemble & solve symmetric KKT saddle-point linear system
        K = np.zeros((d + m, d + m), dtype=np.float64)
        K[:d, :d] = H_np + (gamma + reg) * eye_d
        K[:d, d:] = J_np.T
        K[d:, :d] = J_np
        K[d:, d:] = -reg * eye_m
        rhs = -np.concatenate([grad_l, c_np])

        try:
            sol = np.linalg.solve(K, rhs)
        except np.linalg.LinAlgError:
            sol, *_ = np.linalg.lstsq(K, rhs, rcond=None)
        dq = sol[:d]
        dlam = sol[d:]

        # Cap huge trial steps early in optimization to stay within the basin
        step_norm = float(np.linalg.norm(dq))
        if step_norm > 0.5:
            scale = 0.5 / step_norm
            dq = dq * scale
            dlam = dlam * scale

        # Accept full Newton step immediately when it strictly contracts the KKT residual
        # (standard Maratos-effect safeguard for curved manifolds near a solution).
        q_np = np.asarray(q, dtype=np.float64)
        kkt_res = max(stat_res, c_res)
        if gamma == 0.0 and step_norm < 0.25:
            q_full = jnp.asarray(q_np + dq, dtype=jnp.float64)
            lam_full = jnp.asarray(lam_np + dlam, dtype=jnp.float64)
            u_f, g_f = vg_u(q_full, th)
            c_f = constraint_fn(q_full, th)
            J_f = jac_c(q_full, th)
            kkt_f = max(
                float(jnp.max(jnp.abs(g_f + J_f.T @ lam_full))),
                float(jnp.max(jnp.abs(c_f))),
            )
            if np.isfinite(float(u_f)) and np.isfinite(kkt_f) and kkt_f < 0.8 * kkt_res:
                q, lam = q_full, lam_full
                continue

        # Exact L1 merit backtracking line search
        mu = max(float(np.max(np.abs(lam_np + dlam))) * 2.0 + 10.0, 100.0)
        merit0 = float(u_val) + mu * float(np.sum(np.abs(c_np)))
        alpha = 1.0
        q_np = np.asarray(q, dtype=np.float64)
        accepted = False
        for _ in range(18):
            q_try = jnp.asarray(q_np + alpha * dq, dtype=jnp.float64)
            u_try = float(u_jit(q_try, th))
            c_try = np.asarray(constraint_fn(q_try, th), dtype=np.float64)
            merit_try = u_try + mu * float(np.sum(np.abs(c_try)))
            if np.isfinite(merit_try) and (
                merit_try <= merit0 - 1e-4 * alpha * max(abs(merit0) * 1e-8, 0.0)
                or float(np.max(np.abs(c_try))) < 0.5 * c_res
            ):
                q = q_try
                lam = jnp.asarray(lam_np + alpha * dlam, dtype=jnp.float64)
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            if not np.isfinite(float(u_jit(jnp.asarray(q_np + alpha * dq, dtype=jnp.float64), th))):
                break  # blocked by contact: report "not converged" instead of stepping through a panel
            q = jnp.asarray(q_np + alpha * dq, dtype=jnp.float64)
            lam = jnp.asarray(lam_np + alpha * dlam, dtype=jnp.float64)
    else:
        n_done = max_iters

    # Final exact residual & multiplier refresh
    u_final, g_final = vg_u(q, th)
    c_final = constraint_fn(q, th)
    J_final = jac_c(q, th)
    lam = -jnp.linalg.solve(J_final @ J_final.T + reg * jnp.eye(m, dtype=q.dtype), J_final @ g_final)
    stat_res = float(jnp.max(jnp.abs(g_final + J_final.T @ lam)))
    c_res = float(jnp.max(jnp.abs(c_final)))
    if not converged and stat_res < tol and c_res < c_tol and (not enforce_minimum or min_eig >= -1e-9):
        converged = True

    return ConstrainedEquilibrium(
        q_star=q,
        lam_star=lam,
        energy=float(u_final),
        stationarity_residual=stat_res,
        constraint_residual=c_res,
        min_reduced_hessian_eig=min_eig,
        n_iters=n_done,
        converged=converged,
    )


def implicit_equilibrium_grad(
    q_star: jnp.ndarray,
    lam_star: jnp.ndarray,
    theta: jnp.ndarray,
    potential_fn: Callable[[jnp.ndarray, jnp.ndarray], jnp.ndarray],
    constraint_fn: Callable[[jnp.ndarray, jnp.ndarray], jnp.ndarray],
    loss_fn: Callable[[jnp.ndarray, jnp.ndarray], jnp.ndarray],
    reg: float = 1e-12,
) -> jnp.ndarray:
    """Compute exact total derivative ``dL(q*(theta), theta) / dtheta`` via IFT adjoint.

    Solves one symmetric KKT adjoint system ``K [v_q; v_lam] = [grad_q L; 0]`` and
    returns::

        grad_theta L(q*, theta)
          - grad_theta ( <v_q, grad_q L_lag(q*, lam*, theta)> + <v_lam, c(q*, theta)> )

    holding ``(q*, lam*, v_q, v_lam)`` fixed. Supports both ``theta``-dependent
    potentials and ``theta``-dependent holonomic constraints.
    """
    q = jnp.asarray(q_star, dtype=jnp.float64)
    lam = jnp.asarray(lam_star, dtype=jnp.float64)
    th = jnp.asarray(theta, dtype=jnp.float64)
    d = int(q.shape[0])

    _, _, jac_c, hess_l = _get_kkt_fns(potential_fn, constraint_fn)
    c_val = constraint_fn(q, th)
    m = int(c_val.shape[0])

    H = hess_l(q, lam, th)
    H = 0.5 * (H + H.T)
    J = jac_c(q, th)

    K = jnp.block(
        [
            [H + reg * jnp.eye(d, dtype=q.dtype), J.T],
            [J, -reg * jnp.eye(m, dtype=q.dtype)],
        ]
    )
    grad_q_loss = jax.grad(loss_fn, argnums=0)(q, th)
    grad_th_loss = jax.grad(loss_fn, argnums=1)(q, th)

    rhs = jnp.concatenate([grad_q_loss, jnp.zeros((m,), dtype=q.dtype)], axis=0)
    adj = jnp.linalg.solve(K, rhs)
    v_q = jax.lax.stop_gradient(adj[:d])
    v_lam = jax.lax.stop_gradient(adj[d:])

    def coupling(th_var: jnp.ndarray) -> jnp.ndarray:
        grad_q_lag = jax.grad(lambda x: _lagrangian(x, lam, th_var, potential_fn, constraint_fn))(q)
        return jnp.dot(v_q, grad_q_lag) + jnp.dot(v_lam, constraint_fn(q, th_var))

    return grad_th_loss - jax.grad(coupling)(th)


def implicit_equilibrium_jacobian(
    q_star: jnp.ndarray,
    lam_star: jnp.ndarray,
    theta: jnp.ndarray,
    potential_fn: Callable[[jnp.ndarray, jnp.ndarray], jnp.ndarray],
    constraint_fn: Callable[[jnp.ndarray, jnp.ndarray], jnp.ndarray],
    reg: float = 1e-12,
) -> jnp.ndarray:
    """Compute the full implicit equilibrium Jacobian ``dq*(theta) / dtheta`` of shape ``(D, P)``."""
    q = jnp.asarray(q_star, dtype=jnp.float64)
    lam = jnp.asarray(lam_star, dtype=jnp.float64)
    th = jnp.asarray(theta, dtype=jnp.float64)
    d = int(q.shape[0])
    m = int(constraint_fn(q, th).shape[0])

    H = jax.hessian(lambda x: _lagrangian(x, lam, th, potential_fn, constraint_fn))(q)
    H = 0.5 * (H + H.T)
    J = jax.jacrev(lambda x: constraint_fn(x, th))(q)
    K = jnp.block(
        [
            [H + reg * jnp.eye(d, dtype=q.dtype), J.T],
            [J, -reg * jnp.eye(m, dtype=q.dtype)],
        ]
    )

    d_grad_l_d_th = jax.jacrev(
        lambda t: jax.grad(lambda x: _lagrangian(x, lam, t, potential_fn, constraint_fn))(q)
    )(th)
    d_c_d_th = jax.jacrev(lambda t: constraint_fn(q, t))(th)
    rhs = -jnp.concatenate([d_grad_l_d_th, d_c_d_th], axis=0)
    sol = jnp.linalg.solve(K, rhs)
    return sol[:d]


# ---------------------------------------------------------------------------
# 2. Thermodynamic Free-Energy Gradients over CHMC-Discovered Basins
# ---------------------------------------------------------------------------


def free_energy_gradient(
    samples: jnp.ndarray | np.ndarray,
    theta: jnp.ndarray,
    potential_fn: Callable[[jnp.ndarray, jnp.ndarray], jnp.ndarray],
    weights: jnp.ndarray | np.ndarray | None = None,
) -> jnp.ndarray:
    """Estimate exact basin free-energy gradient ``grad_theta F_k = E_{pi_k}[grad_theta U_theta(q)]``.

    Args:
        samples: States sampled from basin ``k``, shape ``(N, D)`` (or arbitrary leading dims).
        theta: Current design parameters, shape ``(P,)`` or pytree.
        potential_fn: Parameterized potential ``U(q, theta) -> scalar``.
        weights: Optional non-negative sample weights of shape ``(N,)`` (normalized internally).
    """
    pts = jnp.asarray(samples, dtype=jnp.float64)
    pts = pts.reshape((-1, pts.shape[-1]))
    if pts.shape[0] == 0:
        raise ValueError("samples must be non-empty.")

    grad_th = jax.jit(jax.vmap(jax.grad(potential_fn, argnums=1), in_axes=(0, None)))
    per_sample = grad_th(pts, theta)

    if weights is None:
        return jax.tree_util.tree_map(lambda x: jnp.mean(x, axis=0), per_sample)

    w = jnp.asarray(weights, dtype=jnp.float64).reshape((-1,))
    w_sum = jnp.sum(w)
    if float(w_sum) <= 0.0:
        raise ValueError("weights must have positive sum.")
    w_norm = w / w_sum
    return jax.tree_util.tree_map(
        lambda x: jnp.tensordot(w_norm, x, axes=([0], [0])), per_sample
    )


def free_energy_diff_gradient(
    samples_a: jnp.ndarray | np.ndarray,
    samples_b: jnp.ndarray | np.ndarray,
    theta: jnp.ndarray,
    potential_fn: Callable[[jnp.ndarray, jnp.ndarray], jnp.ndarray],
) -> jnp.ndarray:
    """Estimate exact gradient of free-energy difference ``grad_theta (F_B - F_A)``."""
    g_a = free_energy_gradient(samples_a, theta, potential_fn)
    g_b = free_energy_gradient(samples_b, theta, potential_fn)
    return jax.tree_util.tree_map(lambda b, a: b - a, g_b, g_a)


def basin_kl_gradient(
    samples_a: jnp.ndarray | np.ndarray,
    samples_b: jnp.ndarray | np.ndarray,
    prob_b_est: float,
    prob_b_target: float,
    beta: float,
    theta: jnp.ndarray,
    potential_fn: Callable[[jnp.ndarray, jnp.ndarray], jnp.ndarray],
) -> jnp.ndarray:
    """Exact bounded gradient of ``KL(Bernoulli(p_B*) || Bernoulli(p_B(theta)))``.

    Using ``d/dtheta KL(p* || p_theta) = beta * (p_B* - p_B(theta)) * (grad F_B - grad F_A)``,
    this avoids ``log(0)`` singularities and requires zero differentiation through MH steps.
    """
    grad_df = free_energy_diff_gradient(samples_a, samples_b, theta, potential_fn)
    coeff = float(beta) * (float(prob_b_target) - float(prob_b_est))
    return jax.tree_util.tree_map(lambda g: coeff * g, grad_df)


def optimize_kresling_free_energy(
    target_prob_col: float = 0.80,
    n_sides: int = 4,
    radius: float = 1.0,
    h_dep: float = 1.55,
    tw_dep: float = 20.0,
    k_diag: float = 1500.0,
    k_chord: float = 200.0,
    k_hinge: float = 0.6,
    thickness: float = 0.08,
    kappa: float = 2500.0,
    beta_cold: float = 3.0,
    beta_min: float = 0.15,
    n_replicas: int = 6,
    n_opt_steps: int = 10,
    learning_rate: float = 0.05,
    l2_reg: float = 0.02,
    n_chains: int = 6,
    n_rounds: int = 180,
    burn_in_rounds: int = 50,
    chmc_steps_per_swap: int = 2,
    n_leapfrog: int = 6,
    n_val_rounds: int = 240,
    seed: int = 0,
    verbose: bool = True,
) -> FreeEnergyDesignResult:
    """Program a bistable Kresling cell's Boltzmann basin occupancy via PT-CHMC + optax.

    Design parameters ``theta = (delta_phi_vert, delta_phi_diag)`` shift the rest dihedral
    angles of the vertical and diagonal creases away from the symmetric midpoint, tuning
    the thermodynamic free-energy difference ``Delta F = F_col - F_dep`` to achieve
    ``P(collapsed) = target_prob_col`` under active VF/EE IPC finite-thickness contact.
    """
    if not (0.05 <= target_prob_col <= 0.95):
        raise ValueError(f"target_prob_col ({target_prob_col}) must be in [0.05, 0.95].")

    dual = kresling_dual_state(n_sides, radius, h_dep, tw_dep)
    if dual is None:
        raise ValueError("Invalid Kresling geometry: no real collapsed dual state.")
    h_col, tw_col = dual

    m_dep = make_kresling_cell(n_sides, radius, h_dep, tw_dep)
    m_col = make_kresling_cell(n_sides, radius, h_col, tw_col)
    n_verts = 2 * n_sides

    rigid_bars, rigid_l0, diag_bars, diag_l0 = [], [], [], []
    for (u, v), l0 in zip(m_dep.bars, m_dep.bar_rest_lengths):
        u, v = int(u), int(v)
        if u < n_sides and v < n_sides:
            continue
        if (u >= n_sides and v >= n_sides) or (v - u == n_sides):
            rigid_bars.append((u, v))
            rigid_l0.append(float(l0))
        else:
            diag_bars.append((u, v))
            diag_l0.append(float(l0))

    rigid_bars_j = jnp.array(rigid_bars, dtype=jnp.int32)
    rigid_l0_j = jnp.array(rigid_l0, dtype=jnp.float64)
    diag_bars_j = jnp.array(diag_bars, dtype=jnp.int32)
    diag_l0_j = jnp.array(diag_l0, dtype=jnp.float64)
    bot_ref = jnp.asarray(m_dep.vertices[:n_sides], dtype=jnp.float64)

    chords_list, chord_l0_list = [], []
    if n_sides >= 4:
        step = n_sides // 2
        for i in range(n_sides // 2 if n_sides % 2 == 0 else n_sides):
            u, v = n_sides + i, n_sides + (i + step) % n_sides
            chords_list.append((u, v))
            chord_l0_list.append(float(np.linalg.norm(m_dep.vertices[v] - m_dep.vertices[u])))
    chords = jnp.array(chords_list, dtype=jnp.int32) if chords_list else jnp.zeros((0, 2), dtype=jnp.int32)
    chord_l0 = jnp.array(chord_l0_list, dtype=jnp.float64) if chord_l0_list else jnp.zeros((0,), dtype=jnp.float64)
    k_chord_j = jnp.full((chords.shape[0],), float(k_chord), dtype=jnp.float64)
    k_diag_j = jnp.full((len(diag_bars),), float(k_diag), dtype=jnp.float64)

    hinges_j = jnp.asarray(m_dep.hinges, dtype=jnp.int32)
    is_vert_hinge = jnp.asarray((m_dep.hinges[:, 2] - m_dep.hinges[:, 1]) == n_sides, dtype=jnp.float64)
    is_diag_hinge = 1.0 - is_vert_hinge

    phi_dep = dihedral_angles(jnp.asarray(m_dep.vertices), hinges_j)
    phi_col = dihedral_angles(jnp.asarray(m_col.vertices), hinges_j)
    phi_mid = jnp.arctan2(jnp.sin(phi_dep) + jnp.sin(phi_col), jnp.cos(phi_dep) + jnp.cos(phi_col))
    k_hinge_j = jnp.full((len(m_dep.hinges),), float(k_hinge), dtype=jnp.float64)
    pairs = build_contact_pairs(m_dep, mollifier_factor=1e-3)

    def constraint_fn(q_flat: jnp.ndarray) -> jnp.ndarray:
        q = q_flat.reshape((n_verts, 3))
        pin = (q[:n_sides] - bot_ref).reshape(-1)
        diff = q[rigid_bars_j[:, 1]] - q[rigid_bars_j[:, 0]]
        bar_c = 0.5 * (jnp.sum(diff * diff, axis=-1) - rigid_l0_j * rigid_l0_j)
        return jnp.concatenate([pin, bar_c], axis=0)

    def potential_theta(q_flat: jnp.ndarray, theta: jnp.ndarray) -> jnp.ndarray:
        q = q_flat.reshape((n_verts, 3))
        rest_angles = phi_mid + theta[0] * is_vert_hinge + theta[1] * is_diag_hinge
        return (
            bar_energy(q, diag_bars_j, diag_l0_j, k_diag_j)
            + bar_energy(q, chords, chord_l0, k_chord_j)
            + hinge_energy(q, hinges_j, rest_angles, k_hinge_j)
            + ipc_contact_energy(q, pairs, thickness=thickness, kappa=kappa)
        )

    potential_theta = forbid_panel_crossings(potential_theta, pairs)

    q_dep_flat = jnp.asarray(m_dep.vertices.reshape(-1), dtype=jnp.float64)
    q_col_flat = jnp.asarray(m_col.vertices.reshape(-1), dtype=jnp.float64)
    h_cut = 0.5 * (h_dep + h_col)

    betas = make_beta_ladder(beta_min, beta_cold, n_replicas)
    dts = 0.045 / jnp.sqrt(jnp.maximum(betas / beta_min, 1.0))

    theta = jnp.zeros((2,), dtype=jnp.float64)
    theta_init = np.asarray(theta).copy()
    schedule = optax.cosine_decay_schedule(
        init_value=learning_rate, decay_steps=max(n_opt_steps, 1), alpha=0.15
    )
    optimizer = optax.adam(learning_rate=schedule, b1=0.5, b2=0.9)
    opt_state = optimizer.init(theta)

    thetas_hist: List[np.ndarray] = []
    losses_hist: List[float] = []
    gnorms_hist: List[float] = []
    metrics_hist: List[Dict[str, float]] = []

    # Balanced split-basin initialization (even chains at q_dep, odd chains at q_col)
    # eliminates warm-start hysteresis bias in stochastic free-energy gradient estimates.
    q_bal_1d = jnp.stack(
        [q_dep_flat if (c % 2 == 0) else q_col_flat for c in range(n_chains)], axis=0
    )
    q_bal = jnp.broadcast_to(q_bal_1d[:, None, :], (n_chains, n_replicas, q_dep_flat.shape[0]))
    init_prob_b = 0.5
    final_pt: ParallelTemperingStats | None = None
    keys = jax.random.split(jax.random.PRNGKey(seed), n_opt_steps + 1)

    for step in range(n_opt_steps):
        u_cur = lambda q, th=theta: potential_theta(q, th)
        pt = run_parallel_tempering_chmc(
            q_bal,
            u_cur,
            constraint_fn,
            betas,
            keys[step],
            n_rounds=n_rounds,
            n_chains=n_chains,
            step_size=dts,
            n_leapfrog=n_leapfrog,
            chmc_steps_per_swap=chmc_steps_per_swap,
            swap_scheme="deo",
        )
        cold = np.asarray(pt.samples[:, burn_in_rounds:, -1, :]).reshape((-1, 3 * n_verts))
        z_top = np.mean(cold.reshape((-1, n_verts, 3))[:, n_sides:, 2], axis=-1)
        in_col = z_top < h_cut
        p_col = float(np.mean(in_col))
        if step == 0:
            init_prob_b = p_col

        samples_dep = cold[~in_col] if np.any(~in_col) else np.asarray(q_dep_flat)[None, :]
        samples_col = cold[in_col] if np.any(in_col) else np.asarray(q_col_flat)[None, :]

        grad_kl = basin_kl_gradient(
            samples_dep, samples_col, p_col, target_prob_col, beta_cold, theta, potential_theta
        )
        grad_total = grad_kl + l2_reg * theta

        # KL(Bernoulli(p*) || Bernoulli(p_col)) + 0.5 * l2_reg * ||theta||^2
        p_clip = float(np.clip(p_col, 1e-6, 1.0 - 1e-6))
        kl_val = float(
            target_prob_col * np.log(target_prob_col / p_clip)
            + (1.0 - target_prob_col) * np.log((1.0 - target_prob_col) / (1.0 - p_clip))
        )
        loss_val = kl_val + 0.5 * l2_reg * float(jnp.sum(theta * theta))
        gnorm = float(jnp.linalg.norm(grad_total))

        thetas_hist.append(np.asarray(theta).copy())
        losses_hist.append(loss_val)
        gnorms_hist.append(gnorm)
        metrics_hist.append(
            {
                "p_col": p_col,
                "kl": kl_val,
                "max_c": float(pt.max_constraint_residual),
                "max_jp": float(pt.max_tangent_residual),
            }
        )
        if verbose:
            print(
                f"[FE-OPT step {step:2d}] theta={np.round(np.asarray(theta), 4).tolist()} "
                f"p_col={p_col:.3f} (target={target_prob_col:.2f}) KL={kl_val:.4f} |g|={gnorm:.3f}"
            )

        updates, opt_state = optimizer.update(grad_total, opt_state, theta)
        theta = jnp.clip(optax.apply_updates(theta, updates), -1.2, 1.2)
        final_pt = pt

    # Final independent validation PT-CHMC run at theta_opt (freshly initialized 100% from q_dep)
    u_opt = lambda q: potential_theta(q, theta)
    val_pt = run_parallel_tempering_chmc(
        q_dep_flat,
        u_opt,
        constraint_fn,
        betas,
        keys[-1],
        n_rounds=max(n_rounds, n_val_rounds),
        n_chains=n_chains,
        step_size=dts,
        n_leapfrog=n_leapfrog,
        chmc_steps_per_swap=chmc_steps_per_swap,
        swap_scheme="deo",
    )
    val_burn = max(burn_in_rounds, 80)
    cold_val = np.asarray(val_pt.samples[:, val_burn:, -1, :]).reshape((-1, n_verts, 3))
    in_col_val = np.mean(cold_val[:, n_sides:, 2], axis=-1) < h_cut
    final_p_col = float(np.mean(in_col_val))
    chain_p = in_col_val.reshape((n_chains, -1)).mean(axis=1)
    final_p_err = float(np.std(chain_p, ddof=1) / np.sqrt(n_chains)) if n_chains > 1 else float("nan")
    vmap_mind = jax.jit(jax.vmap(lambda q: min_panel_distance(q, pairs)))
    final_min_d = float(jnp.min(vmap_mind(jnp.asarray(cold_val))))
    if verbose:
        print(
            f"[FE-OPT VALIDATED] theta_opt={np.round(np.asarray(theta), 4).tolist()} "
            f"p_col: {init_prob_b:.3f} -> {final_p_col:.3f} +/- {final_p_err:.3f} (target={target_prob_col:.2f}), "
            f"min_d_cold={final_min_d:.4f}, max|c|={float(val_pt.max_constraint_residual):.2e}"
        )

    return FreeEnergyDesignResult(
        theta_init=theta_init,
        theta_opt=np.asarray(theta).copy(),
        target_prob_b=float(target_prob_col),
        init_prob_b=init_prob_b,
        final_prob_b=final_p_col,
        final_prob_b_std_err=final_p_err,
        history=InverseDesignHistory(thetas_hist, losses_hist, gnorms_hist, metrics_hist),
        final_pt_stats=val_pt,
        final_min_panel_distance=final_min_d,
    )


# ---------------------------------------------------------------------------
# 3. Finite-Thickness vs. Zero-Thickness IFT Inverse Design Comparison
# ---------------------------------------------------------------------------


class _DesignModel(NamedTuple):
    """One elastic model shared by the optimizer and the evaluator of a design problem."""

    mesh: BarHingeMesh
    pairs: ContactPairs
    vert_mask: np.ndarray
    potential: Callable[[jnp.ndarray, jnp.ndarray], jnp.ndarray]
    constraint: Callable[[jnp.ndarray, jnp.ndarray], jnp.ndarray]
    q_starts: Tuple[np.ndarray, ...]

    def panel_distance(self, q: jnp.ndarray) -> float:
        return float(min_panel_distance(jnp.reshape(q, (-1, 3)), self.pairs))

    def crossings(self, q: jnp.ndarray) -> int:
        return int(count_panel_crossings(jnp.reshape(q, (-1, 3)), build_edge_face_pairs(self.pairs)))

    def vert_dihedral_deg(self, q: jnp.ndarray) -> float:
        phi = dihedral_angles(jnp.reshape(q, (-1, 3)), jnp.asarray(self.mesh.hinges, dtype=jnp.int32))
        return float(np.mean(np.rad2deg(np.asarray(phi))[self.vert_mask]))


def _with_contact(
    elastic_fn: Callable[[jnp.ndarray, jnp.ndarray], jnp.ndarray],
    pairs: ContactPairs,
    thickness: float,
    kappa: float,
    contact_model: str,
) -> Callable[[jnp.ndarray, jnp.ndarray], jnp.ndarray]:
    """Add the contact energy to ``elastic_fn``; ``kappa = 0`` leaves contact out."""
    if contact_model not in ("ipc", "quadratic"):
        raise ValueError(f"Unknown contact_model {contact_model!r}; expected 'ipc' or 'quadratic'.")
    if kappa == 0.0:
        return elastic_fn
    contact = ipc_contact_energy if contact_model == "ipc" else quadratic_contact_energy

    def potential(q_flat: jnp.ndarray, theta: jnp.ndarray) -> jnp.ndarray:
        return elastic_fn(q_flat, theta) + contact(
            q_flat.reshape((-1, 3)), pairs, thickness=thickness, kappa=kappa
        )

    # The quadratic penalty is the baseline that allows crossing, so only the barrier is guarded.
    return forbid_panel_crossings(potential, pairs) if contact_model == "ipc" else potential


def _track_equilibrium(
    eq: ConstrainedEquilibrium,
    theta_from: np.ndarray,
    theta_to: np.ndarray,
    model: _DesignModel,
    max_step: float = 0.02,
) -> ConstrainedEquilibrium | None:
    """Follow one equilibrium from ``theta_from`` to ``theta_to``; ``None`` if it cannot be followed.

    Small design steps matter for thin sheet: with large ones the solver can put a panel on the
    wrong side of another one and still report a converged state.
    """
    a, b = np.asarray(theta_from, dtype=np.float64), np.asarray(theta_to, dtype=np.float64)
    length = float(np.max(np.abs(b - a)))
    full_step = min(1.0, max_step / max(length, 1e-300))
    done, step = 0.0, full_step
    while done < 1.0:
        nxt = min(1.0, done + step)
        trial = solve_constrained_equilibrium(
            eq.q_star, jnp.asarray(a + nxt * (b - a)), model.potential, model.constraint
        )
        if trial.converged:
            eq, done, step = trial, nxt, min(2.0 * step, full_step)
        else:
            step *= 0.5
            if step * length < 1e-5:
                return None
    return eq


def _minimize_design(
    objective: Callable[[np.ndarray], Tuple[float, np.ndarray]],
    theta_init: np.ndarray,
    bounds: Sequence[Tuple[float, float]],
    max_iters: int,
    on_iterate: Callable[[np.ndarray], None],
):
    """Bounded L-BFGS-B; with Adam the result still depended on the number of steps."""
    on_iterate(theta_init)
    return minimize(
        objective,
        theta_init,
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        callback=on_iterate,
        options={"maxiter": max_iters, "ftol": 1e-10, "gtol": 1e-6},
    )


def _projected_grad_norm(theta: np.ndarray, grad: np.ndarray, bounds: Sequence[Tuple[float, float]]) -> float:
    """Largest gradient component that a bound does not block (zero at a bounded optimum)."""
    lo, hi = np.asarray(bounds, dtype=np.float64).T
    return float(np.max(np.abs(np.clip(theta - grad, lo, hi) - theta)))


def _kresling_design_model(
    thickness: float,
    kappa: float,
    contact_model: str,
    n_sides: int,
    radius: float,
    h_dep_init: float,
    tw_dep_init: float,
    k_diag: float,
    k_chord: float,
    k_hinge: float,
) -> _DesignModel:
    dual = kresling_dual_state(n_sides, radius, h_dep_init, tw_dep_init)
    if dual is None:
        raise ValueError("Invalid initial Kresling geometry.")
    m_dep = make_kresling_cell(n_sides, radius, h_dep_init, tw_dep_init)
    m_col = make_kresling_cell(n_sides, radius, *dual)
    n_verts = 2 * n_sides

    top_bars, top_l0, vert_bars, vert_l0, diag_bars, diag_l0 = [], [], [], [], [], []
    for (u, v), l0 in zip(m_dep.bars, m_dep.bar_rest_lengths):
        u, v = int(u), int(v)
        if u < n_sides and v < n_sides:
            continue
        if u >= n_sides and v >= n_sides:
            top_bars.append((u, v))
            top_l0.append(float(l0))
        elif v - u == n_sides:
            vert_bars.append((u, v))
            vert_l0.append(float(l0))
        else:
            diag_bars.append((u, v))
            diag_l0.append(float(l0))

    top_bars_j = jnp.array(top_bars, dtype=jnp.int32)
    top_l0_j = jnp.array(top_l0, dtype=jnp.float64)
    vert_bars_j = jnp.array(vert_bars, dtype=jnp.int32)
    vert_l0_j = jnp.array(vert_l0, dtype=jnp.float64)
    diag_bars_j = jnp.array(diag_bars, dtype=jnp.int32)
    diag_l0_j = jnp.array(diag_l0, dtype=jnp.float64)
    bot_ref = jnp.asarray(m_dep.vertices[:n_sides], dtype=jnp.float64)

    chords_list, chord_l0_list = [], []
    if n_sides >= 4:
        step = n_sides // 2
        for i in range(n_sides // 2 if n_sides % 2 == 0 else n_sides):
            u, v = n_sides + i, n_sides + (i + step) % n_sides
            chords_list.append((u, v))
            chord_l0_list.append(float(np.linalg.norm(m_dep.vertices[v] - m_dep.vertices[u])))
    chords = jnp.array(chords_list, dtype=jnp.int32) if chords_list else jnp.zeros((0, 2), dtype=jnp.int32)
    chord_l0 = jnp.array(chord_l0_list, dtype=jnp.float64) if chord_l0_list else jnp.zeros((0,), dtype=jnp.float64)
    k_chord_j = jnp.full((chords.shape[0],), float(k_chord), dtype=jnp.float64)
    k_diag_j = jnp.full((len(diag_bars),), float(k_diag), dtype=jnp.float64)

    hinges_j = jnp.asarray(m_dep.hinges, dtype=jnp.int32)
    is_vert = (m_dep.hinges[:, 2] - m_dep.hinges[:, 1]) == n_sides
    is_vert_hinge = jnp.asarray(is_vert, dtype=jnp.float64)
    phi_dep0 = dihedral_angles(jnp.asarray(m_dep.vertices), hinges_j)
    phi_col0 = dihedral_angles(jnp.asarray(m_col.vertices), hinges_j)
    phi_mid = jnp.arctan2(
        jnp.sin(phi_dep0) + jnp.sin(phi_col0), jnp.cos(phi_dep0) + jnp.cos(phi_col0)
    )
    k_hinge_j = jnp.full((len(m_dep.hinges),), float(k_hinge), dtype=jnp.float64)
    pairs = build_contact_pairs(m_dep, mollifier_factor=1e-3)

    def constraint_theta(q_flat: jnp.ndarray, theta: jnp.ndarray) -> jnp.ndarray:
        q = q_flat.reshape((n_verts, 3))
        pin = (q[:n_sides] - bot_ref).reshape(-1)
        d_top = q[top_bars_j[:, 1]] - q[top_bars_j[:, 0]]
        c_top = 0.5 * (jnp.sum(d_top * d_top, axis=-1) - top_l0_j * top_l0_j)
        d_vert = q[vert_bars_j[:, 1]] - q[vert_bars_j[:, 0]]
        l_vert = vert_l0_j + theta[0]
        c_vert = 0.5 * (jnp.sum(d_vert * d_vert, axis=-1) - l_vert * l_vert)
        return jnp.concatenate([pin, c_top, c_vert], axis=0)

    def elastic(q_flat: jnp.ndarray, theta: jnp.ndarray) -> jnp.ndarray:
        q = q_flat.reshape((n_verts, 3))
        return (
            bar_energy(q, diag_bars_j, diag_l0_j + theta[1], k_diag_j)
            + bar_energy(q, chords, chord_l0, k_chord_j)
            + hinge_energy(q, hinges_j, phi_mid + theta[2] * is_vert_hinge, k_hinge_j)
        )

    return _DesignModel(
        mesh=m_dep,
        pairs=pairs,
        vert_mask=is_vert,
        potential=_with_contact(elastic, pairs, thickness, kappa, contact_model),
        constraint=constraint_theta,
        q_starts=(m_dep.vertices.reshape(-1), m_col.vertices.reshape(-1)),
    )


def optimize_kresling_thickness_ift(
    thickness: float = CARDSTOCK_THICKNESS,
    kappa: float = CARDSTOCK_KAPPA,
    target_energy_gap: float = 0.0,
    n_sides: int = 4,
    radius: float = 1.0,
    h_dep_init: float = 1.55,
    tw_dep_init: float = 20.0,
    k_diag: float = 1200.0,
    k_chord: float = 200.0,
    k_hinge: float = 1.0,
    stroke_weight: float = 2.0,
    gap_weight: float = 1.0,
    n_opt_steps: int = 60,
    contact_model: str = "ipc",
    name: str = "finite_thickness_ift",
    verbose: bool = True,
) -> KreslingThicknessDesignResult:
    """Optimize a bistable Kresling cell for maximal compression stroke via exact IFT.

    Design vector ``theta = (delta_L_vert, delta_L_diag, delta_phi_bias)`` tunes the
    vertical bar length (entering the **holonomic constraint** ``c(q, theta) = 0``),
    the elastic diagonal rest length, and the crease rest-angle bias (entering
    ``U(q, theta)``) to maximize axial stroke ``h_dep - h_col`` while keeping the two
    bistable basins balanced near ``U_col - U_dep = target_energy_gap``.

    ``kappa = 0.0`` is the zero-thickness baseline: the model has no contact, so its panels may
    pass through each other. ``kappa > 0.0`` puts the VF/EE IPC barrier inside the KKT equilibria
    and the IFT adjoint, and rejects every state with crossed panels.
    """
    model = _kresling_design_model(
        thickness, kappa, contact_model, n_sides, radius, h_dep_init, tw_dep_init, k_diag, k_chord, k_hinge
    )
    potential_theta, constraint_theta = model.potential, model.constraint

    def height_fn(q_flat: jnp.ndarray) -> jnp.ndarray:
        return jnp.mean(q_flat.reshape((-1, 3))[n_sides:, 2])

    theta_init = np.zeros(3)
    bounds = [(-0.22, 0.22), (-0.05, 0.28), (-0.8, 0.8)]
    th_eq = theta_init
    eqs = [
        solve_constrained_equilibrium(jnp.asarray(q0), jnp.asarray(theta_init), potential_theta, constraint_theta)
        for q0 in model.q_starts
    ]
    if not all(e.converged for e in eqs):
        raise RuntimeError("The initial deployed or collapsed Kresling state did not converge.")

    thetas_hist: List[np.ndarray] = []
    losses_hist: List[float] = []
    gnorms_hist: List[float] = []
    metrics_hist: List[Dict[str, float]] = []
    seen: Dict[bytes, tuple] = {}

    def objective(th_np: np.ndarray) -> Tuple[float, np.ndarray]:
        # Every trial starts from the last accepted design, so a bad line-search trial leaves no trace.
        # -stroke_weight * stroke + 0.5 * gap_weight * (gap - target)^2 + 0.25 * |theta|^2
        new_eqs = [_track_equilibrium(e, th_eq, th_np, model) for e in eqs]
        if any(e is None for e in new_eqs) or float(height_fn(new_eqs[0].q_star) - height_fn(new_eqs[1].q_star)) < 0.15:
            return 1e3, np.zeros(3)  # a state was lost: make the line search shorten its step
        theta = jnp.asarray(th_np)
        h_dep, h_col = (float(height_fn(e.q_star)) for e in new_eqs)
        gap = new_eqs[1].energy - new_eqs[0].energy
        d_gap = gap_weight * (gap - target_energy_gap)
        grad = 0.5 * np.array(th_np)
        for sign, e in zip((-1.0, 1.0), new_eqs):
            grad += np.asarray(
                implicit_equilibrium_grad(
                    e.q_star, e.lam_star, theta, potential_theta, constraint_theta,
                    lambda q, th, s=sign: s * (stroke_weight * height_fn(q) + d_gap * potential_theta(q, th)),
                )
            )
        loss = (
            -stroke_weight * (h_dep - h_col)
            + 0.5 * gap_weight * (gap - target_energy_gap) ** 2
            + 0.25 * float(np.sum(th_np * th_np))
        )
        seen[np.asarray(th_np).tobytes()] = (loss, grad, {
            "stroke": h_dep - h_col,
            "h_dep": h_dep,
            "h_col": h_col,
            "gap": gap,
            "min_d_col": model.panel_distance(new_eqs[1].q_star),
            "n_crossings": model.crossings(new_eqs[1].q_star),
            "max_c": max(e.constraint_residual for e in new_eqs),
        }, new_eqs)
        return loss, grad

    def record(xk: np.ndarray) -> None:
        nonlocal eqs, th_eq
        th_new = np.array(xk)
        if th_new.tobytes() not in seen:
            objective(th_new)
        xk, (loss, grad, metrics, eqs) = th_new, seen[th_new.tobytes()]
        th_eq = xk
        seen.clear()
        thetas_hist.append(xk)
        losses_hist.append(loss)
        gnorms_hist.append(_projected_grad_norm(xk, grad, bounds))
        metrics_hist.append(metrics)
        if verbose:
            print(
                f"[IFT {name:20s} iter {len(losses_hist) - 1:2d}] loss={loss:+.5f} stroke={metrics['stroke']:.3f} "
                f"gap={metrics['gap']:+.3f} min_d_col={metrics['min_d_col']:.4f} |pg|={gnorms_hist[-1]:.1e}"
            )

    _minimize_design(objective, theta_init, bounds, n_opt_steps, record)
    theta_opt = thetas_hist[-1]
    eq_dep, eq_col = eqs

    return KreslingThicknessDesignResult(
        name=name,
        thickness=float(thickness),
        kappa=float(kappa),
        theta_init=theta_init,
        theta_opt=theta_opt.copy(),
        q_dep=np.asarray(eq_dep.q_star).reshape((-1, 3)),
        q_col=np.asarray(eq_col.q_star).reshape((-1, 3)),
        energy_dep=eq_dep.energy,
        energy_col=eq_col.energy,
        energy_gap=eq_col.energy - eq_dep.energy,
        stroke=float(height_fn(eq_dep.q_star) - height_fn(eq_col.q_star)),
        min_panel_distance_dep=model.panel_distance(eq_dep.q_star),
        min_panel_distance_col=model.panel_distance(eq_col.q_star),
        n_panel_crossings_col=model.crossings(eq_col.q_star),
        max_constraint_residual=max(eq_dep.constraint_residual, eq_col.constraint_residual),
        history=InverseDesignHistory(thetas_hist, losses_hist, gnorms_hist, metrics_hist),
    )


def _stent_design_model(
    thickness: float,
    kappa: float,
    contact_model: str,
    n_circ: int,
    a: float,
    b: float,
    deployment_angle_deg: float,
    k_hinge: float,
) -> _DesignModel:
    from manifold_chmc.geometry import make_cylindrical_stent

    if n_circ < 3:
        raise ValueError(f"n_circ ({n_circ}) must be >= 3.")
    if thickness <= 0.0:
        raise ValueError(f"thickness ({thickness}) must be positive.")
    if kappa < 0.0:
        raise ValueError(f"kappa ({kappa}) must be non-negative.")

    m_dep = make_cylindrical_stent(
        n_circ=n_circ,
        n_axial=1,
        a=a,
        b=b,
        deployment_angle_deg=deployment_angle_deg,
        branch="waterbomb",
    )
    n_verts = len(m_dep.vertices)
    n_ring = 2 * n_circ
    mid_lo = n_ring
    mid_hi = n_ring + n_circ
    top_lo = mid_hi

    # Topological classification of interior fold edges into the 3 symmetric families
    is_vert_bnd = np.zeros(len(m_dep.hinges), dtype=np.float64)
    is_mid_vert = np.zeros(len(m_dep.hinges), dtype=np.float64)
    is_diag = np.zeros(len(m_dep.hinges), dtype=np.float64)
    for idx, (_, j, k, _) in enumerate(m_dep.hinges):
        lo, hi = (int(j), int(k)) if j < k else (int(k), int(j))
        if lo < n_ring and hi >= top_lo:
            is_vert_bnd[idx] = 1.0
        elif mid_lo <= lo < mid_hi or mid_lo <= hi < mid_hi:
            v_ring = hi if mid_lo <= lo < mid_hi else lo
            local_idx = v_ring - top_lo if v_ring >= top_lo else v_ring
            if local_idx % 2 == 1:
                is_mid_vert[idx] = 1.0
            else:
                is_diag[idx] = 1.0
        else:
            raise RuntimeError(f"Unexpected interior hinge edge ({lo}, {hi}) on waterbomb stent.")
    assert np.allclose(is_vert_bnd + is_mid_vert + is_diag, 1.0)

    q_ref = jnp.asarray(m_dep.vertices, dtype=jnp.float64)
    com_ref = jnp.mean(q_ref, axis=0)
    bars_j = jnp.asarray(m_dep.bars, dtype=jnp.int32)
    l0_j = jnp.asarray(m_dep.bar_rest_lengths, dtype=jnp.float64)
    hinges_j = jnp.asarray(m_dep.hinges, dtype=jnp.int32)
    k_hinge_j = jnp.full((len(m_dep.hinges),), float(k_hinge), dtype=jnp.float64)
    phi_dep = dihedral_angles(q_ref, hinges_j)
    pairs = build_contact_pairs(m_dep, mollifier_factor=1e-3)

    m_mid_j = jnp.asarray(is_mid_vert, dtype=jnp.float64)
    m_diag_j = jnp.asarray(is_diag, dtype=jnp.float64)
    m_vert_j = jnp.asarray(is_vert_bnd, dtype=jnp.float64)

    def constraint_fn(q_flat: jnp.ndarray, theta: jnp.ndarray) -> jnp.ndarray:
        del theta
        q = q_flat.reshape((n_verts, 3))
        diff = q[bars_j[:, 1]] - q[bars_j[:, 0]]
        bar_c = 0.5 * (jnp.sum(diff * diff, axis=-1) - l0_j * l0_j)
        trans = jnp.mean(q - q_ref, axis=0)
        rot = jnp.mean(jnp.cross(q_ref - com_ref, q - q_ref), axis=0)
        return jnp.concatenate([bar_c, trans, rot], axis=0)

    def elastic(q_flat: jnp.ndarray, theta: jnp.ndarray) -> jnp.ndarray:
        rest_a = phi_dep + theta[0] * m_mid_j + theta[1] * m_diag_j + theta[2] * m_vert_j
        return hinge_energy(q_flat.reshape((n_verts, 3)), hinges_j, rest_a, k_hinge_j)

    return _DesignModel(
        mesh=m_dep,
        pairs=pairs,
        vert_mask=is_vert_bnd > 0.5,
        potential=_with_contact(elastic, pairs, thickness, kappa, contact_model),
        constraint=constraint_fn,
        q_starts=(m_dep.vertices.reshape(-1),),
    )


def _stent_radii(q: np.ndarray) -> Tuple[float, float, float]:
    """``(r_rms, r_max, r_in)`` of the vertices around the tube axis."""
    rad = np.linalg.norm(np.asarray(q).reshape((-1, 3))[:, :2], axis=-1)
    return float(np.sqrt(np.mean(rad * rad))), float(np.max(rad)), float(np.min(rad))


def optimize_stent_thickness_ift(
    thickness: float = CARDSTOCK_THICKNESS,
    kappa: float = CARDSTOCK_KAPPA,
    n_circ: int = 4,
    a: float = 1.0,
    b: float = 1.0,
    deployment_angle_deg: float = 35.0,
    k_hinge: float = 1.0,
    actuation_reg: float = 0.03,
    n_opt_steps: int = 60,
    n_path_frames: int = 25,
    contact_model: str = "ipc",
    name: str = "stent_finite_thickness_ift",
    verbose: bool = True,
) -> StentThicknessDesignResult:
    """Optimize a deployable Kuribayashi-You waterbomb stent for radial crimping via IFT.

    Uses the exact rigid-bar manifold ``c(q) = 0`` coupled with a symmetric 6-DOF Eckart
    center-of-mass / rotation gauge (50 constraints on 60 DOFs for ``n_circ = 4``).
    Design vector ``theta = (delta_phi_mid, delta_phi_diag, delta_phi_vert)`` programs
    the three symmetry-distinct interior crease families to minimize the crimped radial
    footprint ``mean(x_i^2 + y_i^2) + actuation_reg * |theta|^2``.

    ``kappa = 0.0`` is the zero-thickness baseline: the model has no contact, so its panels may
    pass through each other. ``kappa > 0.0`` puts the VF/EE IPC barrier inside the KKT adjoint and
    rejects every state with crossed panels. ``q_trajectory`` is the actuation path from the
    deployed tube (``theta = 0``) to the crimped one in ``n_path_frames`` equal steps.
    """
    if n_opt_steps < 1:
        raise ValueError(f"n_opt_steps ({n_opt_steps}) must be >= 1.")
    model = _stent_design_model(thickness, kappa, contact_model, n_circ, a, b, deployment_angle_deg, k_hinge)

    def loss_fn(q_flat: jnp.ndarray, theta: jnp.ndarray) -> jnp.ndarray:
        q = q_flat.reshape((-1, 3))
        return jnp.mean(q[:, 0] ** 2 + q[:, 1] ** 2) + actuation_reg * jnp.sum(theta * theta)

    rest = solve_constrained_equilibrium(
        jnp.asarray(model.q_starts[0]), jnp.zeros(3), model.potential, model.constraint
    )
    theta_init = np.array([-0.2, 0.2, -0.2])
    bounds = [(-1.8, 1.8)] * 3
    th_eq, eq = theta_init, _track_equilibrium(rest, np.zeros(3), theta_init, model) if rest.converged else None
    if eq is None:
        raise RuntimeError("The initial stent equilibrium did not converge.")

    thetas_hist: List[np.ndarray] = []
    losses_hist: List[float] = []
    gnorms_hist: List[float] = []
    metrics_hist: List[Dict[str, float]] = []
    seen: Dict[bytes, tuple] = {}

    def state_metrics(e: ConstrainedEquilibrium) -> Dict[str, float]:
        r_rms, r_max, r_in = _stent_radii(e.q_star)
        return {
            "r_rms": r_rms,
            "r_max": r_max,
            "r_in": r_in,
            "min_d": model.panel_distance(e.q_star),
            "n_crossings": model.crossings(e.q_star),
            "vert_phi_deg": model.vert_dihedral_deg(e.q_star),
            "max_c": e.constraint_residual,
            "max_stat": e.stationarity_residual,
        }

    def objective(th_np: np.ndarray) -> Tuple[float, np.ndarray]:
        new_eq = _track_equilibrium(eq, th_eq, th_np, model)
        if new_eq is None:
            return 1e3, np.zeros(3)  # the state was lost: make the line search shorten its step
        theta = jnp.asarray(th_np)
        loss = float(loss_fn(new_eq.q_star, theta))
        grad = np.array(
            implicit_equilibrium_grad(new_eq.q_star, new_eq.lam_star, theta, model.potential, model.constraint, loss_fn)
        )
        seen[np.asarray(th_np).tobytes()] = (loss, grad, state_metrics(new_eq), new_eq)
        return loss, grad

    def record(xk: np.ndarray) -> None:
        nonlocal eq, th_eq
        th_new = np.array(xk)
        if th_new.tobytes() not in seen:
            objective(th_new)
        xk, (loss, grad, m, eq) = th_new, seen[th_new.tobytes()]
        th_eq = xk
        seen.clear()
        thetas_hist.append(xk)
        losses_hist.append(loss)
        gnorms_hist.append(_projected_grad_norm(xk, grad, bounds))
        metrics_hist.append(m)
        if verbose:
            print(
                f"[STENT-IFT {name:20s} iter {len(losses_hist) - 1:2d}] loss={loss:.5f} r_max={m['r_max']:.4f} "
                f"r_in={m['r_in']:.4f} min_d={m['min_d']:.4f} phi_v={m['vert_phi_deg']:+.1f}deg |pg|={gnorms_hist[-1]:.1e}"
            )

    _minimize_design(objective, theta_init, bounds, n_opt_steps, record)
    theta_opt = thetas_hist[-1]

    path, path_metrics = [rest], [state_metrics(rest)]
    for k in range(1, n_path_frames + 1):
        nxt = _track_equilibrium(
            path[-1], (k - 1) / n_path_frames * theta_opt, k / n_path_frames * theta_opt, model
        )
        if nxt is None:
            raise RuntimeError(f"The actuation path stopped at frame {k} of {n_path_frames}.")
        path.append(nxt)
        path_metrics.append(state_metrics(nxt))
    q_final = np.asarray(path[-1].q_star).reshape((-1, 3))
    (r_rms_dep, r_max_dep, r_in_dep), (r_rms_f, r_max_f, r_in_f) = _stent_radii(model.q_starts[0]), _stent_radii(q_final)
    all_metrics = metrics_hist + path_metrics

    return StentThicknessDesignResult(
        name=name,
        n_circ=int(n_circ),
        thickness=float(thickness),
        kappa=float(kappa),
        theta_init=theta_init,
        theta_opt=theta_opt.copy(),
        q_dep=model.mesh.vertices.copy(),
        q_crimped=q_final,
        q_trajectory=np.stack([np.asarray(e.q_star).reshape((-1, 3)) for e in path], axis=0),
        r_rms_dep=r_rms_dep,
        r_rms_crimped=r_rms_f,
        r_max_dep=r_max_dep,
        r_max_crimped=r_max_f,
        r_in_dep=r_in_dep,
        r_in_crimped=r_in_f,
        area_compaction_pct=float(100.0 * (1.0 - (r_max_f / r_max_dep) ** 2)),
        min_panel_distance_dep=model.panel_distance(model.q_starts[0]),
        min_panel_distance_crimped=model.panel_distance(q_final),
        min_panel_distance_during_opt=min(m["min_d"] for m in all_metrics),
        n_path_crossings=int(sum(m["n_crossings"] > 0 for m in path_metrics)),
        vert_dihedral_deg_crimped=model.vert_dihedral_deg(q_final),
        max_constraint_residual=max(m["max_c"] for m in all_metrics),
        max_stationarity_residual=max(m["max_stat"] for m in all_metrics),
        history=InverseDesignHistory(thetas_hist, losses_hist, gnorms_hist, metrics_hist),
    )


def evaluate_kresling_under_thick_physics(
    theta: np.ndarray | jnp.ndarray,
    thickness: float = CARDSTOCK_THICKNESS,
    kappa: float = CARDSTOCK_KAPPA,
    target_energy_gap: float = 0.0,
    n_sides: int = 4,
    radius: float = 1.0,
    h_dep_init: float = 1.55,
    tw_dep_init: float = 20.0,
    k_diag: float = 1200.0,
    k_chord: float = 200.0,
    k_hinge: float = 1.0,
    stroke_weight: float = 2.0,
    gap_weight: float = 1.0,
) -> Dict[str, float | bool]:
    """Evaluate any Kresling design ``theta`` in the same finite-thickness IPC model.

    Follows ``t * theta`` for ``t in [0, 1]`` from the initial deployed and collapsed equilibria,
    so a zero-thickness optimum and a contact-aware optimum are compared under equal physics.
    ``converged`` is false when either state could not be followed all the way.
    """
    model = _kresling_design_model(
        thickness, kappa, "ipc", n_sides, radius, h_dep_init, tw_dep_init, k_diag, k_chord, k_hinge
    )
    th = np.asarray(theta, dtype=np.float64)
    eqs, converged = [], True
    for q0 in model.q_starts:
        start = solve_constrained_equilibrium(jnp.asarray(q0), jnp.zeros(3), model.potential, model.constraint)
        end = _track_equilibrium(start, np.zeros(3), th, model) if start.converged else None
        converged = converged and end is not None
        eqs.append(start if end is None else end)
    eq_dep, eq_col = eqs
    h_dep, h_col = (float(jnp.mean(e.q_star.reshape((-1, 3))[n_sides:, 2])) for e in eqs)
    gap = float(eq_col.energy - eq_dep.energy)
    return {
        "thickness": float(thickness),
        "kappa": float(kappa),
        "h_dep": h_dep,
        "h_col": h_col,
        "stroke": h_dep - h_col,
        "energy_dep": float(eq_dep.energy),
        "energy_col": float(eq_col.energy),
        "energy_gap": gap,
        "ipc_contact_energy_col": float(
            ipc_contact_energy(eq_col.q_star.reshape((-1, 3)), model.pairs, thickness=thickness, kappa=kappa)
        ),
        "min_panel_distance_col": model.panel_distance(eq_col.q_star),
        "n_panel_crossings": model.crossings(eq_dep.q_star) + model.crossings(eq_col.q_star),
        "vert_dihedral_deg_col": model.vert_dihedral_deg(eq_col.q_star),
        "min_reduced_hessian_eig": min(e.min_reduced_hessian_eig for e in eqs),
        "true_objective_loss": float(
            -stroke_weight * (h_dep - h_col)
            + 0.5 * gap_weight * (gap - target_energy_gap) ** 2
            + 0.25 * float(np.sum(th * th))
        ),
        "max_constraint_residual": max(eq_dep.constraint_residual, eq_col.constraint_residual),
        "converged": converged,
    }


def kresling_snap_path(
    theta: np.ndarray | jnp.ndarray,
    thickness: float = CARDSTOCK_THICKNESS,
    kappa: float = CARDSTOCK_KAPPA,
    n_steps: int = 24,
    n_sides: int = 4,
    radius: float = 1.0,
    h_dep_init: float = 1.55,
    tw_dep_init: float = 20.0,
    k_diag: float = 1200.0,
    k_chord: float = 200.0,
    k_hinge: float = 1.0,
) -> Dict[str, object]:
    """Energy and panel stretch between the deployed and the collapsed state of one design.

    The top-ring twist is the path variable, because the height is not monotone when the deployed
    twist is negative. At each twist the energy is minimized over all other coordinates, so the
    peak bounds the snap barrier from above. ``max_diagonal_stretch`` is the largest relative
    change of a diagonal crease on the path: real sheet tears or buckles when it is too large, and
    the model has no such limit.
    """
    model = _kresling_design_model(
        thickness, kappa, "ipc", n_sides, radius, h_dep_init, tw_dep_init, k_diag, k_chord, k_hinge
    )
    th = np.asarray(theta, dtype=np.float64)
    bottom = jnp.asarray(model.mesh.vertices[:n_sides])

    def twist(q_flat: jnp.ndarray) -> jnp.ndarray:
        top = q_flat.reshape((-1, 3))[n_sides:]
        cross = jnp.sum(bottom[:, 0] * top[:, 1] - bottom[:, 1] * top[:, 0])
        return jnp.arctan2(cross, jnp.sum(bottom[:, :2] * top[:, :2]))

    ends = []
    for q0 in model.q_starts:
        eq = solve_constrained_equilibrium(jnp.asarray(q0), jnp.zeros(3), model.potential, model.constraint)
        ends.append(_track_equilibrium(eq, np.zeros(3), th, model) if eq.converged else None)
    if None in ends:
        raise RuntimeError("Could not follow both stable states to this design.")
    twist_dep, twist_col = (float(twist(e.q_star)) for e in ends)

    held = model._replace(
        potential=lambda q, x: model.potential(q, x[:3]),
        constraint=lambda q, x: jnp.concatenate([model.constraint(q, x[:3]), jnp.array([twist(q) - x[3]])]),
    )
    bars = np.asarray(model.mesh.bars)
    is_diag = (bars[:, 0] < n_sides) & (bars[:, 1] >= n_sides) & (bars[:, 1] - bars[:, 0] != n_sides)
    diag, rest = bars[is_diag], np.asarray(model.mesh.bar_rest_lengths)[is_diag] + th[1]

    twists = np.linspace(twist_dep, twist_col, n_steps + 1)
    eq = solve_constrained_equilibrium(
        ends[0].q_star, jnp.asarray([*th, twist_dep]), held.potential, held.constraint
    )
    energies, heights, stretch, crossings = [], [], [], 0
    for i, tw in enumerate(twists):
        if i:
            eq = _track_equilibrium(eq, np.array([*th, twists[i - 1]]), np.array([*th, tw]), held, max_step=0.05)
            if eq is None:
                raise RuntimeError(f"Lost the snap path at a twist of {np.rad2deg(tw):.1f} degrees.")
        q = np.asarray(eq.q_star).reshape((-1, 3))
        energies.append(float(eq.energy))
        heights.append(float(np.mean(q[n_sides:, 2])))
        stretch.append(float(np.max(np.abs(np.linalg.norm(q[diag[:, 1]] - q[diag[:, 0]], axis=1) / rest - 1.0))))
        crossings += model.crossings(eq.q_star)
    return {
        "thickness": float(thickness),
        "kappa": float(kappa),
        "twist_deg": np.rad2deg(twists).tolist(),
        "energy": energies,
        "height": heights,
        "peak_energy": max(energies),
        "barrier_to_collapse": max(energies) - ends[0].energy,
        "barrier_to_deploy": max(energies) - ends[1].energy,
        "end_energy_error": abs(energies[-1] - ends[1].energy),
        "max_diagonal_stretch": max(stretch),
        "n_panel_crossings": crossings,
    }


def evaluate_stent_under_thick_physics(
    theta: np.ndarray | jnp.ndarray,
    thickness: float = CARDSTOCK_THICKNESS,
    kappa: float = CARDSTOCK_KAPPA,
    n_circ: int = 4,
    a: float = 1.0,
    b: float = 1.0,
    deployment_angle_deg: float = 35.0,
    k_hinge: float = 1.0,
    actuation_reg: float = 0.03,
) -> Dict[str, float | bool]:
    """Evaluate any stent design ``theta`` in the same finite-thickness IPC model.

    Follows ``t * theta`` for ``t in [0, 1]`` from the deployed tube. ``converged`` is false when
    the state could not be followed all the way.
    """
    model = _stent_design_model(thickness, kappa, "ipc", n_circ, a, b, deployment_angle_deg, k_hinge)
    th = np.asarray(theta, dtype=np.float64)
    start = solve_constrained_equilibrium(
        jnp.asarray(model.q_starts[0]), jnp.zeros(3), model.potential, model.constraint
    )
    end = _track_equilibrium(start, np.zeros(3), th, model) if start.converged else None
    eq = start if end is None else end
    r_max_dep = _stent_radii(model.q_starts[0])[1]
    r_rms_f, r_max_f, r_in_f = _stent_radii(eq.q_star)
    act_sq = float(np.sum(th * th))
    return {
        "thickness": float(thickness),
        "kappa": float(kappa),
        "r_max_crimped": r_max_f,
        "r_rms_crimped": r_rms_f,
        "r_in_crimped": r_in_f,
        "area_compaction_pct": float(100.0 * (1.0 - (r_max_f / r_max_dep) ** 2)),
        "actuation_norm_sq": act_sq,
        "ipc_contact_energy": float(
            ipc_contact_energy(eq.q_star.reshape((-1, 3)), model.pairs, thickness=thickness, kappa=kappa)
        ),
        "min_panel_distance_crimped": model.panel_distance(eq.q_star),
        "n_panel_crossings": model.crossings(eq.q_star),
        "vert_dihedral_deg_crimped": model.vert_dihedral_deg(eq.q_star),
        "min_reduced_hessian_eig": eq.min_reduced_hessian_eig,
        "true_objective_loss": r_rms_f**2 + actuation_reg * act_sq,
        "max_constraint_residual": float(eq.constraint_residual),
        "converged": end is not None,
    }


def run_phase5_pipeline(out_dir: str | Path = "exports", seed: int = 0) -> Dict[str, object]:
    """Run full Phase 5 inverse-design experiments and export SVG, STL, and Plotly HTML files."""
    import json
    from pathlib import Path as _Path

    from manifold_chmc.eval.visualize import (
        plot_benchmark_summary,
        plot_folding_animation_3d,
        plot_origami_mesh_3d,
    )
    from manifold_chmc.geometry import (
        export_stl_mesh,
        export_svg_pattern,
        make_cylindrical_stent,
        make_miura_ori_tessellation,
    )

    out = _Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 1. Thermodynamic Free-Energy Inverse Design (PT-CHMC + optax)
    fe_res = optimize_kresling_free_energy(
        target_prob_col=0.80,
        n_opt_steps=15,
        n_chains=8,
        n_rounds=600,
        burn_in_rounds=100,
        n_val_rounds=2000,
        seed=seed,
        verbose=True,
    )

    # 2. Zero-Thickness vs. Finite-Thickness IFT Inverse Design (optax + exact KKT adjoint)
    ift_zero = optimize_kresling_thickness_ift(kappa=0.0, name="zero_thickness")
    ift_thick = optimize_kresling_thickness_ift(name="finite_thickness")

    # 2b. Deployable Cylindrical Waterbomb Stent: Zero- vs. Finite-Thickness IFT Crimping
    stent_zero = optimize_stent_thickness_ift(kappa=0.0, name="stent_zero_thickness")
    stent_thick = optimize_stent_thickness_ift(name="stent_finite_thickness")

    # 2c. Both designs in the same cardstock model. The contact-aware design was optimized on this
    # model, so it is expected to win here; contact_baselines.py scores held-out thicknesses.
    kresling_same_thick_eval = {
        "theta_zero_in_thick_physics": evaluate_kresling_under_thick_physics(ift_zero.theta_opt),
        "theta_ipc_in_thick_physics": evaluate_kresling_under_thick_physics(ift_thick.theta_opt),
    }
    kresling_snap_paths = {
        "start_design": kresling_snap_path(np.zeros(3)),
        "theta_zero_in_thick_physics": kresling_snap_path(ift_zero.theta_opt),
        "theta_ipc_in_thick_physics": kresling_snap_path(ift_thick.theta_opt),
    }
    stent_same_thick_eval = {
        "theta_zero_in_thick_physics": evaluate_stent_under_thick_physics(stent_zero.theta_opt),
        "theta_ipc_in_thick_physics": evaluate_stent_under_thick_physics(stent_thick.theta_opt),
    }

    # 3. Export printable .svg cut-fold patterns and watertight solid .stl meshes
    base_kresling = make_kresling_cell(n_sides=4, radius=1.0, height=1.55, twist_deg=20.0)
    miura_2x2 = make_miura_ori_tessellation(2, 2, fold_angle_deg=35.0)
    stent_pl = make_cylindrical_stent(n_circ=6, n_axial=2, deployment_angle_deg=35.0, branch="pleated")
    stent_wb = make_cylindrical_stent(n_circ=6, n_axial=1, deployment_angle_deg=35.0, branch="waterbomb")
    stent_wb4 = make_cylindrical_stent(n_circ=4, n_axial=1, deployment_angle_deg=35.0, branch="waterbomb")

    svg_files = {
        "kresling_zero_thickness": export_svg_pattern(
            base_kresling, out / "kresling_zero_thickness.svg", q=ift_zero.q_dep,
            title="Kresling design optimized without panel contact",
        ),
        "kresling_finite_thickness": export_svg_pattern(
            base_kresling, out / "kresling_finite_thickness.svg", q=ift_thick.q_dep,
            title="Kresling design optimized for 0.3 mm cardstock",
        ),
        "miura_2x2": export_svg_pattern(
            miura_2x2, out / "miura_ori_2x2.svg", title="Miura-ori 2x2 Tessellation"
        ),
        "stent_waterbomb": export_svg_pattern(
            stent_wb, out / "cylindrical_stent_waterbomb.svg", title="Cylindrical Waterbomb Stent"
        ),
        "stent_ift_finite": export_svg_pattern(
            stent_wb4, out / "stent_ift_finite.svg", q=stent_thick.q_crimped,
            title="Waterbomb stent designed for 0.3 mm cardstock, crimped state",
        ),
    }

    stl_files = {
        "kresling_zero_dep": export_stl_mesh(
            base_kresling, out / "kresling_zero_deployed.stl", q=ift_zero.q_dep, panel_thickness=0.04
        ),
        "kresling_zero_col": export_stl_mesh(
            base_kresling, out / "kresling_zero_collapsed.stl", q=ift_zero.q_col, panel_thickness=0.04
        ),
        "kresling_finite_dep": export_stl_mesh(
            base_kresling, out / "kresling_finite_deployed.stl", q=ift_thick.q_dep, panel_thickness=0.04
        ),
        "kresling_finite_col": export_stl_mesh(
            base_kresling, out / "kresling_finite_collapsed.stl", q=ift_thick.q_col, panel_thickness=0.04
        ),
        "miura_2x2": export_stl_mesh(miura_2x2, out / "miura_ori_2x2.stl", panel_thickness=0.04),
        "stent_pleated": export_stl_mesh(stent_pl, out / "cylindrical_stent_pleated.stl", panel_thickness=0.04),
        "stent_waterbomb": export_stl_mesh(stent_wb, out / "cylindrical_stent_waterbomb.stl", panel_thickness=0.04),
        "stent_ift_zero": export_stl_mesh(
            stent_wb4, out / "stent_ift_zero.stl", q=stent_zero.q_crimped, panel_thickness=0.04
        ),
        "stent_ift_finite": export_stl_mesh(
            stent_wb4, out / "stent_ift_finite.stl", q=stent_thick.q_crimped, panel_thickness=0.04
        ),
    }

    # 4. Interactive Plotly 3D visualizations & folding animations
    cold_chain = np.asarray(fe_res.final_pt_stats.samples[0, 50::2, -1, :])
    plot_folding_animation_3d(
        base_kresling,
        cold_chain,
        title="Programmed Kresling PT-CHMC Snapping Trajectory (Target P_col = 0.80)",
        save_html=out / "kresling_pt_snapping.html",
    )
    stent_angles = np.linspace(15.0, 75.0, 25)
    stent_traj = np.stack(
        [make_cylindrical_stent(6, 2, deployment_angle_deg=float(a), branch="pleated").vertices for a in stent_angles],
        axis=0,
    )
    plot_folding_animation_3d(
        stent_pl,
        stent_traj,
        frame_labels=[f"{a:.1f} deg" for a in stent_angles],
        title="Deployable Cylindrical Waterbomb Stent (15 -> 75 deg)",
        save_html=out / "cylindrical_stent_deployment.html",
    )
    plot_folding_animation_3d(
        stent_wb4,
        stent_thick.q_trajectory,
        frame_labels=[f"{100 * i / (len(stent_thick.q_trajectory) - 1):.0f}% actuated" for i in range(len(stent_thick.q_trajectory))],
        title="Contact-Aware Cylindrical Stent: Actuation Path from Deployed to Crimped",
        save_html=out / "stent_ift_deployment.html",
    )
    plot_origami_mesh_3d(
        base_kresling,
        q=ift_thick.q_col,
        title="Contact-Aware Kresling Design for 0.3 mm Cardstock (Collapsed Equilibrium)",
        save_html=out / "kresling_finite_collapsed_3d.html",
    )

    p4_json = _Path("docs/phase4_benchmarks.json")
    if p4_json.exists():
        plot_benchmark_summary(p4_json, save_html=out / "phase4_benchmark_summary.html")

    def _hist_dict(h: InverseDesignHistory) -> Dict[str, object]:
        return {
            "thetas": [t.tolist() for t in h.thetas],
            "losses": [float(x) for x in h.losses],
            "grad_norms": [float(x) for x in h.grad_norms],
            "metrics": h.metrics,
        }

    stent_summary = {
        "stent_ift_zero": {
            "n_circ": stent_zero.n_circ,
            "thickness": stent_zero.thickness,
            "kappa": stent_zero.kappa,
            "r_rms_dep": stent_zero.r_rms_dep,
            "r_rms_crimped": stent_zero.r_rms_crimped,
            "r_max_dep": stent_zero.r_max_dep,
            "r_max_crimped": stent_zero.r_max_crimped,
            "r_in_dep": stent_zero.r_in_dep,
            "r_in_crimped": stent_zero.r_in_crimped,
            "area_compaction_pct": stent_zero.area_compaction_pct,
            "min_panel_distance_dep": stent_zero.min_panel_distance_dep,
            "min_panel_distance_crimped": stent_zero.min_panel_distance_crimped,
            "min_panel_distance_during_opt": stent_zero.min_panel_distance_during_opt,
            "n_path_crossings": stent_zero.n_path_crossings,
            "n_path_states": len(stent_zero.q_trajectory),
            "vert_dihedral_deg_crimped": stent_zero.vert_dihedral_deg_crimped,
            "max_constraint_residual": stent_zero.max_constraint_residual,
            "max_stationarity_residual": stent_zero.max_stationarity_residual,
            "theta_opt": stent_zero.theta_opt.tolist(),
            "history": _hist_dict(stent_zero.history),
        },
        "stent_ift_finite": {
            "n_circ": stent_thick.n_circ,
            "thickness": stent_thick.thickness,
            "kappa": stent_thick.kappa,
            "r_rms_dep": stent_thick.r_rms_dep,
            "r_rms_crimped": stent_thick.r_rms_crimped,
            "r_max_dep": stent_thick.r_max_dep,
            "r_max_crimped": stent_thick.r_max_crimped,
            "r_in_dep": stent_thick.r_in_dep,
            "r_in_crimped": stent_thick.r_in_crimped,
            "area_compaction_pct": stent_thick.area_compaction_pct,
            "min_panel_distance_dep": stent_thick.min_panel_distance_dep,
            "min_panel_distance_crimped": stent_thick.min_panel_distance_crimped,
            "min_panel_distance_during_opt": stent_thick.min_panel_distance_during_opt,
            "n_path_crossings": stent_thick.n_path_crossings,
            "n_path_states": len(stent_thick.q_trajectory),
            "vert_dihedral_deg_crimped": stent_thick.vert_dihedral_deg_crimped,
            "max_constraint_residual": stent_thick.max_constraint_residual,
            "max_stationarity_residual": stent_thick.max_stationarity_residual,
            "theta_opt": stent_thick.theta_opt.tolist(),
            "history": _hist_dict(stent_thick.history),
        },
        "same_thick_physics_eval": stent_same_thick_eval,
    }
    (out / "stent_design_results.json").write_text(json.dumps(stent_summary, indent=2) + "\n", encoding="utf-8")

    summary: Dict[str, object] = {
        "free_energy_design": {
            "target_prob_col": fe_res.target_prob_b,
            "init_prob_col": fe_res.init_prob_b,
            "final_prob_col": fe_res.final_prob_b,
            "final_prob_col_std_err": fe_res.final_prob_b_std_err,
            "theta_init": fe_res.theta_init.tolist(),
            "theta_opt": fe_res.theta_opt.tolist(),
            "final_min_panel_distance": fe_res.final_min_panel_distance,
            "max_constraint_residual": float(fe_res.final_pt_stats.max_constraint_residual),
            "max_tangent_residual": float(fe_res.final_pt_stats.max_tangent_residual),
            "history": _hist_dict(fe_res.history),
        },
        "ift_zero_thickness": {
            "stroke": ift_zero.stroke,
            "energy_gap": ift_zero.energy_gap,
            "min_panel_distance_dep": ift_zero.min_panel_distance_dep,
            "min_panel_distance_col": ift_zero.min_panel_distance_col,
            "n_panel_crossings_col": ift_zero.n_panel_crossings_col,
            "min_panel_distance_during_opt": min(m["min_d_col"] for m in ift_zero.history.metrics),
            "max_constraint_residual": ift_zero.max_constraint_residual,
            "theta_opt": ift_zero.theta_opt.tolist(),
            "history": _hist_dict(ift_zero.history),
        },
        "ift_finite_thickness": {
            "thickness": ift_thick.thickness,
            "kappa": ift_thick.kappa,
            "stroke": ift_thick.stroke,
            "energy_gap": ift_thick.energy_gap,
            "min_panel_distance_dep": ift_thick.min_panel_distance_dep,
            "min_panel_distance_col": ift_thick.min_panel_distance_col,
            "n_panel_crossings_col": ift_thick.n_panel_crossings_col,
            "min_panel_distance_during_opt": min(m["min_d_col"] for m in ift_thick.history.metrics),
            "max_constraint_residual": ift_thick.max_constraint_residual,
            "theta_opt": ift_thick.theta_opt.tolist(),
            "history": _hist_dict(ift_thick.history),
        },
        "kresling_same_thick_physics_eval": kresling_same_thick_eval,
        "kresling_snap_paths": kresling_snap_paths,
        **stent_summary,
        "svg_exports": {
            k: {
                "path": str(v.path),
                "width_mm": round(v.width_mm, 2),
                "height_mm": round(v.height_mm, 2),
                "n_cut": v.n_cut_edges,
                "n_mountain": v.n_mountain_edges,
                "n_valley": v.n_valley_edges,
                "n_glue_tabs": v.n_glue_tabs,
                "max_length_error": v.max_length_error,
            }
            for k, v in svg_files.items()
        },
        "stl_exports": {
            k: {
                "path": str(v.path),
                "n_faces": v.n_faces,
                "is_watertight": v.is_watertight,
                "volume_mm3": round(v.volume_mm3, 2),
            }
            for k, v in stl_files.items()
        },
    }
    (out / "phase5_results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


@dataclass(frozen=True)
class FrictionHysteresisResult:
    """Quasi-static axial loading/unloading hysteresis loop with smooth IPC dry friction."""

    mu: float
    thickness: float
    kappa: float
    eps_v: float
    heights_load: np.ndarray
    forces_load: np.ndarray
    min_d_load: np.ndarray
    heights_unload: np.ndarray
    forces_unload: np.ndarray
    min_d_unload: np.ndarray
    dissipated_energy: float
    max_constraint_residual: float
    peak_force_load: float
    peak_force_unload: float


def run_kresling_friction_hysteresis(
    mu: float = 0.35,
    thickness: float = 0.28,
    kappa: float = 500.0,
    eps_v: float = 2e-3,
    n_half_steps: int = 22,
    h_min: float = 1.05,
    n_sides: int = 4,
    radius: float = 1.0,
    h_dep: float = 1.55,
    tw_dep: float = 20.0,
    k_diag: float = 1500.0,
    k_chord: float = 200.0,
    k_hinge: float = 0.5,
) -> FrictionHysteresisResult:
    """Simulate quasi-static displacement-controlled compression & unloading with IPC dry friction.

    Enforces exact holonomic bar inextensibility plus an exact loading-plate height constraint
    ``mean(z_top) - h_target = 0`` inside the KKT Newton solver. The plate Lagrange multiplier
    ``lambda_plate`` gives the exact downward compressive reaction force ``F_comp(h) = -dU/dh``.
    """
    m_dep = make_kresling_cell(n_sides=n_sides, radius=radius, height=h_dep, twist_deg=tw_dep)
    h_col_ref, tw_col_ref = kresling_dual_state(n_sides, radius, h_dep, tw_dep)
    m_col = make_kresling_cell(n_sides=n_sides, radius=radius, height=h_col_ref, twist_deg=tw_col_ref)
    n_verts = int(m_dep.vertices.shape[0])
    pairs = build_contact_pairs(m_dep, mollifier_factor=1e-3)

    bot_ref = jnp.asarray(m_dep.vertices[:n_sides], dtype=jnp.float64)
    top_bars = jnp.asarray([[n_sides + i, n_sides + (i + 1) % n_sides] for i in range(n_sides)], dtype=jnp.int32)
    top_l0 = jnp.linalg.norm(
        jnp.asarray(m_dep.vertices)[top_bars[:, 1]] - jnp.asarray(m_dep.vertices)[top_bars[:, 0]], axis=-1
    )
    vert_bars = jnp.asarray([[i, n_sides + i] for i in range(n_sides)], dtype=jnp.int32)
    vert_l0 = jnp.linalg.norm(
        jnp.asarray(m_dep.vertices)[vert_bars[:, 1]] - jnp.asarray(m_dep.vertices)[vert_bars[:, 0]], axis=-1
    )
    diag_bars = jnp.asarray([[i, n_sides + (i + 1) % n_sides] for i in range(n_sides)], dtype=jnp.int32)
    diag_l0 = jnp.linalg.norm(
        jnp.asarray(m_dep.vertices)[diag_bars[:, 1]] - jnp.asarray(m_dep.vertices)[diag_bars[:, 0]], axis=-1
    )
    chords = jnp.asarray([[n_sides + i, n_sides + (i + 2) % n_sides] for i in range(n_sides // 2)], dtype=jnp.int32)
    chord_l0 = jnp.linalg.norm(
        jnp.asarray(m_dep.vertices)[chords[:, 1]] - jnp.asarray(m_dep.vertices)[chords[:, 0]], axis=-1
    )

    hinges_j = jnp.asarray(m_dep.hinges, dtype=jnp.int32)
    k_diag_j = jnp.full((n_sides,), k_diag, dtype=jnp.float64)
    k_chord_j = jnp.full((len(chords),), k_chord, dtype=jnp.float64)
    k_hinge_j = jnp.full((len(m_dep.hinges),), k_hinge, dtype=jnp.float64)
    phi_dep = dihedral_angles(jnp.asarray(m_dep.vertices, dtype=jnp.float64), hinges_j)
    phi_col = dihedral_angles(jnp.asarray(m_col.vertices, dtype=jnp.float64), hinges_j)
    phi_mid = jnp.arctan2(jnp.sin(phi_dep) + jnp.sin(phi_col), jnp.cos(phi_dep) + jnp.cos(phi_col))

    def c_plate(q_flat: jnp.ndarray, params: Tuple) -> jnp.ndarray:
        h_arr = params[0]
        q = q_flat.reshape((n_verts, 3))
        pin = (q[:n_sides] - bot_ref).reshape(-1)
        d_top = q[top_bars[:, 1]] - q[top_bars[:, 0]]
        c_top = 0.5 * (jnp.sum(d_top * d_top, axis=-1) - top_l0 * top_l0)
        d_vert = q[vert_bars[:, 1]] - q[vert_bars[:, 0]]
        c_vert = 0.5 * (jnp.sum(d_vert * d_vert, axis=-1) - vert_l0 * vert_l0)
        c_h = jnp.array([jnp.mean(q[n_sides:, 2]) - h_arr[0]], dtype=jnp.float64)
        return jnp.concatenate([pin, c_top, c_vert, c_h], axis=0)

    def u_step_single(q_flat: jnp.ndarray, params: Tuple) -> jnp.ndarray:
        _, fstate = params
        q = q_flat.reshape((n_verts, 3))
        u = (
            bar_energy(q, diag_bars, diag_l0, k_diag_j)
            + bar_energy(q, chords, chord_l0, k_chord_j)
            + hinge_energy(q, hinges_j, phi_mid, k_hinge_j)
            + ipc_contact_energy(q, pairs, thickness=thickness, kappa=kappa)
        )
        if mu > 0.0:
            u = u + ipc_friction_potential(q, fstate, mu=mu, eps_v=eps_v)
        return u

    build_fstate_jit = jax.jit(
        lambda q_p: build_ipc_friction_state(q_p, pairs, thickness=thickness, kappa=kappa, fixed_shape=True)
    )
    h_grid_load = np.linspace(h_dep, h_min, n_half_steps + 1)
    h_grid_unload = h_grid_load[::-1]

    q_cur = jnp.asarray(m_dep.vertices.reshape(-1), dtype=jnp.float64)
    dummy_fstate = build_fstate_jit(q_cur)
    max_c_res = 0.0

    def _step_to(q_prev: jnp.ndarray, h_target: float) -> Tuple[jnp.ndarray, float, float]:
        nonlocal max_c_res
        h_arr = jnp.array([h_target], dtype=jnp.float64)
        fs = build_fstate_jit(q_prev) if mu > 0.0 else dummy_fstate
        eq = solve_constrained_equilibrium(q_prev, (h_arr, fs), u_step_single, c_plate, max_iters=40, tol=1e-10)
        max_c_res = max(max_c_res, eq.constraint_residual)
        # KKT convention: grad_q U + J^T lam = 0, c_plate = mean(z_top) - h_target -> F_comp = -dU/dh = +lam[-1]
        f_comp = float(eq.lam_star[-1])
        d_min = float(min_panel_distance(eq.q_star.reshape((n_verts, 3)), pairs))
        return eq.q_star, f_comp, d_min

    f_load, d_load = [], []
    for h_t in h_grid_load:
        q_cur, fc, dm = _step_to(q_cur, float(h_t))
        f_load.append(fc)
        d_load.append(dm)

    # Start unloading directly from q_cur at h_min -> h_{N-1}, ..., h_0 (NO duplicate zero-step dwell at h_min!)
    f_unload = [f_load[-1]]
    d_unload = [d_load[-1]]
    for h_t in h_grid_unload[1:]:
        q_cur, fc, dm = _step_to(q_cur, float(h_t))
        f_unload.append(fc)
        d_unload.append(dm)

    f_load_arr = np.asarray(f_load, dtype=np.float64)
    f_unload_arr = np.asarray(f_unload, dtype=np.float64)
    # Exact closed-loop frictional dissipation W_diss = int_{h_min}^{h_dep} (F_load(h) - F_unload(h)) dh
    w_diss = float(np.trapezoid(f_load_arr[::-1] - f_unload_arr, h_grid_unload))

    return FrictionHysteresisResult(
        mu=float(mu),
        thickness=float(thickness),
        kappa=float(kappa),
        eps_v=float(eps_v),
        heights_load=h_grid_load,
        forces_load=f_load_arr,
        min_d_load=np.asarray(d_load, dtype=np.float64),
        heights_unload=h_grid_unload,
        forces_unload=f_unload_arr,
        min_d_unload=np.asarray(d_unload, dtype=np.float64),
        dissipated_energy=w_diss,
        max_constraint_residual=max_c_res,
        peak_force_load=float(np.max(f_load_arr)),
        peak_force_unload=float(np.max(f_unload_arr[1:])),
    )


@dataclass(frozen=True)
class NiTiThermalStentResult:
    """Thermally actuated 60-DOF NiTi (Nitinol) waterbomb stent IFT inverse design."""

    thickness: float
    kappa: float
    t_catheter_c: float
    t_body_c: float
    t_mid_c: float
    r_target_body: float
    theta_opt: np.ndarray
    ift_vs_fd_max_err: float
    r_max_catheter: float
    r_max_body: float
    r_in_catheter: float
    r_in_body: float
    area_expansion_pct: float
    min_d_catheter: float
    min_d_body: float
    min_d_sweep: float
    max_constraint_residual: float
    temps_c: np.ndarray
    r_max_sweep: np.ndarray
    r_in_sweep: np.ndarray
    min_d_sweep_curve: np.ndarray
    q_sweep: np.ndarray  # (n_temps, 20, 3)


def optimize_niti_thermal_stent_ift(
    thickness: float = 0.25,
    kappa: float = 500.0,
    n_circ: int = 4,
    t_catheter_c: float = 20.0,
    t_body_c: float = 37.0,
    t_mid_c: float = 30.0,
    delta_t_c: float = 2.5,
    k_martensite: float = 1.0,
    k_austenite: float = 2.5,
    r_target_body: float = 1.39,
    n_opt_steps: int = 20,
    learning_rate: float = 0.08,
    verify_ift_fd: bool = True,
    verbose: bool = True,
) -> NiTiThermalStentResult:
    """Differentiable KKT-IFT inverse design of a thermally self-deploying 60-DOF NiTi stent.

    Couples martensite-to-austenite transformation ``alpha(T) = sigmoid((T - T_mid) / dT)``
    to both hinge rest angles ``phi_0(T; theta)`` and austenite stiffening ``k_h(T)`` under
    exact rigid-bar + Eckart gauge holonomic constraints (50 constraints) and IPC contact.
    Jointly optimizes catheter-temp crimping (20 C) and body-temp target deployment (37 C).
    """
    from manifold_chmc.geometry import make_cylindrical_stent

    m_ref = make_cylindrical_stent(n_circ=n_circ, n_axial=1, deployment_angle_deg=35.0, branch="waterbomb")
    n_verts = int(m_ref.vertices.shape[0])
    q_ref = jnp.asarray(m_ref.vertices, dtype=jnp.float64)
    com_ref = jnp.mean(q_ref, axis=0)
    bars_j = jnp.asarray(m_ref.bars, dtype=jnp.int32)
    l0_j = jnp.asarray(m_ref.bar_rest_lengths, dtype=jnp.float64)
    hinges_j = jnp.asarray(m_ref.hinges, dtype=jnp.int32)
    phi_ref = dihedral_angles(q_ref, hinges_j)
    pairs = build_contact_pairs(m_ref, mollifier_factor=1e-3)

    edge_lens = np.linalg.norm(m_ref.vertices[m_ref.hinges[:, 2]] - m_ref.vertices[m_ref.hinges[:, 1]], axis=-1)
    m_mid = jnp.asarray(np.isclose(edge_lens, 1.0, atol=1e-3), dtype=jnp.float64)
    m_diag = jnp.asarray(np.isclose(edge_lens, np.sqrt(2.0), atol=1e-3), dtype=jnp.float64)
    m_vert = jnp.asarray(np.isclose(edge_lens, 2.0, atol=1e-3), dtype=jnp.float64)

    def _alpha(temp_c: float) -> float:
        return float(1.0 / (1.0 + np.exp(-(temp_c - t_mid_c) / delta_t_c)))

    def stent_c(q_flat: jnp.ndarray, _th: jnp.ndarray) -> jnp.ndarray:
        q = q_flat.reshape((n_verts, 3))
        diff = q[bars_j[:, 1]] - q[bars_j[:, 0]]
        bar_c = 0.5 * (jnp.sum(diff * diff, axis=-1) - l0_j * l0_j)
        trans = jnp.mean(q - q_ref, axis=0)
        rot = jnp.mean(jnp.cross(q_ref - com_ref, q - q_ref), axis=0)
        return jnp.concatenate([bar_c, trans, rot], axis=0)

    def u_thermal(q_flat: jnp.ndarray, th_aug: jnp.ndarray) -> jnp.ndarray:
        # th_aug = [th_crimp(3), th_deploy(3), alpha_T(1)] -> single JAX compilation across ALL temperatures!
        th = th_aug[:6]
        a_t = th_aug[6]
        k_t = k_martensite + a_t * (k_austenite - k_martensite)
        k_vec = jnp.full((len(m_ref.hinges),), k_t, dtype=jnp.float64)
        q = q_flat.reshape((n_verts, 3))
        d_crimp = th[0] * m_mid + th[1] * m_diag + th[2] * m_vert
        d_deploy = th[3] * m_mid + th[4] * m_diag + th[5] * m_vert
        rest_a = phi_ref + (1.0 - a_t) * d_crimp + a_t * d_deploy
        return hinge_energy(q, hinges_j, rest_a, k_vec) + ipc_contact_energy(
            q, pairs, thickness=thickness, kappa=kappa
        )

    a_cold = _alpha(t_catheter_c)
    a_body = _alpha(t_body_c)

    def _aug(th: jnp.ndarray, a_val: float) -> jnp.ndarray:
        return jnp.concatenate([th, jnp.array([a_val], dtype=jnp.float64)], axis=0)

    def _outer_r_sq_mean(q_flat: jnp.ndarray) -> jnp.ndarray:
        q = q_flat.reshape((n_verts, 3))
        return jnp.mean(q[:, 0] ** 2 + q[:, 1] ** 2)

    def _outer_r_max(q_flat: jnp.ndarray) -> jnp.ndarray:
        q = q_flat.reshape((n_verts, 3))
        return jnp.max(jnp.sqrt(q[:, 0] ** 2 + q[:, 1] ** 2 + 1e-18))

    def _loss_cold(q_flat: jnp.ndarray, th_aug: jnp.ndarray) -> jnp.ndarray:
        return _outer_r_sq_mean(q_flat) + 0.025 * jnp.sum(th_aug[:3] ** 2)

    def _loss_body(q_flat: jnp.ndarray, th_aug: jnp.ndarray) -> jnp.ndarray:
        q = q_flat.reshape((n_verts, 3))
        r_vals = jnp.sqrt(q[:, 0] ** 2 + q[:, 1] ** 2 + 1e-18)
        # Centered smooth max over the 2*n_circ outer-ring vertices (removes +ln(2*n_circ)/beta offset)
        r_max_soft = (1.0 / 25.0) * (jax.scipy.special.logsumexp(25.0 * r_vals) - np.log(2.0 * n_circ))
        return 8.0 * (r_max_soft - r_target_body) ** 2 + 0.020 * jnp.sum(th_aug[3:6] ** 2)

    theta = jnp.array([-0.5, 0.5, -0.4, 0.25, -0.25, 0.2], dtype=jnp.float64)
    theta_lo = jnp.full((6,), -2.2, dtype=jnp.float64)
    theta_hi = jnp.full((6,), 2.2, dtype=jnp.float64)
    eq_cold = solve_constrained_equilibrium(q_ref.reshape(-1), _aug(theta, a_cold), u_thermal, stent_c)
    eq_body = solve_constrained_equilibrium(q_ref.reshape(-1), _aug(theta, a_body), u_thermal, stent_c)

    ift_fd_err = 0.0
    if verify_ift_fd:
        g_ift = np.asarray(
            implicit_equilibrium_grad(eq_cold.q_star, eq_cold.lam_star, _aug(theta, a_cold), u_thermal, stent_c, _loss_cold)[:6]
            + implicit_equilibrium_grad(eq_body.q_star, eq_body.lam_star, _aug(theta, a_body), u_thermal, stent_c, _loss_body)[:6]
        )
        eps = 1e-6
        g_fd = np.zeros(6, dtype=np.float64)
        for j in range(6):
            e = np.zeros(6, dtype=np.float64)
            e[j] = eps
            ec_p = solve_constrained_equilibrium(eq_cold.q_star, _aug(theta + e, a_cold), u_thermal, stent_c)
            ec_m = solve_constrained_equilibrium(eq_cold.q_star, _aug(theta - e, a_cold), u_thermal, stent_c)
            eb_p = solve_constrained_equilibrium(eq_body.q_star, _aug(theta + e, a_body), u_thermal, stent_c)
            eb_m = solve_constrained_equilibrium(eq_body.q_star, _aug(theta - e, a_body), u_thermal, stent_c)
            lp = float(_loss_cold(ec_p.q_star, _aug(theta + e, a_cold)) + _loss_body(eb_p.q_star, _aug(theta + e, a_body)))
            lm = float(_loss_cold(ec_m.q_star, _aug(theta - e, a_cold)) + _loss_body(eb_m.q_star, _aug(theta - e, a_body)))
            g_fd[j] = (lp - lm) / (2.0 * eps)
        ift_fd_err = float(np.max(np.abs(g_ift - g_fd)))

    optimizer = optax.chain(optax.clip_by_global_norm(3.0), optax.adam(learning_rate=learning_rate))
    opt_state = optimizer.init(theta)
    max_c_res = max(eq_cold.constraint_residual, eq_body.constraint_residual)

    for step in range(n_opt_steps):
        gc = implicit_equilibrium_grad(eq_cold.q_star, eq_cold.lam_star, _aug(theta, a_cold), u_thermal, stent_c, _loss_cold)[:6]
        gb = implicit_equilibrium_grad(eq_body.q_star, eq_body.lam_star, _aug(theta, a_body), u_thermal, stent_c, _loss_body)[:6]
        grad = gc + gb
        if verbose and (step % 5 == 0 or step == n_opt_steps - 1):
            print(
                f"[NiTi STENT step {step:2d}] R(20C)={float(_outer_r_max(eq_cold.q_star)):.4f} "
                f"R(37C)={float(_outer_r_max(eq_body.q_star)):.4f} (tgt={r_target_body:.2f}) |g|={float(jnp.linalg.norm(grad)):.3f}"
            )
        updates, opt_state = optimizer.update(grad, opt_state, theta)
        theta = jnp.clip(optax.apply_updates(theta, updates), theta_lo, theta_hi)
        eq_cold = solve_constrained_equilibrium(eq_cold.q_star, _aug(theta, a_cold), u_thermal, stent_c)
        eq_body = solve_constrained_equilibrium(eq_body.q_star, _aug(theta, a_body), u_thermal, stent_c)
        max_c_res = max(max_c_res, eq_cold.constraint_residual, eq_body.constraint_residual)

    # Full smooth thermal deployment sweep 20 C -> 37 C (zero re-JIT!)
    temps_c = np.linspace(t_catheter_c, t_body_c, 18)
    r_max_s, r_in_s, d_min_s, q_traj = [], [], [], []
    q_w = eq_cold.q_star
    for tc in temps_c:
        eq_t = solve_constrained_equilibrium(q_w, _aug(theta, _alpha(float(tc))), u_thermal, stent_c)
        q_w = eq_t.q_star
        max_c_res = max(max_c_res, eq_t.constraint_residual)
        q3 = np.asarray(q_w).reshape((n_verts, 3))
        radii = np.linalg.norm(q3[:, :2], axis=-1)
        r_max_s.append(float(np.max(radii)))
        r_in_s.append(float(np.min(radii)))
        d_min_s.append(float(min_panel_distance(q_w.reshape((n_verts, 3)), pairs)))
        q_traj.append(q3)

    area_exp_pct = 100.0 * ((r_max_s[-1] ** 2) / (r_max_s[0] ** 2) - 1.0)
    return NiTiThermalStentResult(
        thickness=float(thickness),
        kappa=float(kappa),
        t_catheter_c=float(t_catheter_c),
        t_body_c=float(t_body_c),
        t_mid_c=float(t_mid_c),
        r_target_body=float(r_target_body),
        theta_opt=np.asarray(theta).copy(),
        ift_vs_fd_max_err=ift_fd_err,
        r_max_catheter=r_max_s[0],
        r_max_body=r_max_s[-1],
        r_in_catheter=r_in_s[0],
        r_in_body=r_in_s[-1],
        area_expansion_pct=area_exp_pct,
        min_d_catheter=d_min_s[0],
        min_d_body=d_min_s[-1],
        min_d_sweep=float(np.min(d_min_s)),
        max_constraint_residual=max_c_res,
        temps_c=temps_c,
        r_max_sweep=np.asarray(r_max_s, dtype=np.float64),
        r_in_sweep=np.asarray(r_in_s, dtype=np.float64),
        min_d_sweep_curve=np.asarray(d_min_s, dtype=np.float64),
        q_sweep=np.asarray(q_traj, dtype=np.float64),
    )


@dataclass(frozen=True)
class KreslingS2LogicResult:
    """2-story (36-DOF) Kresling sequential mechanical-memory IFT inverse design."""

    branch_names: Tuple[str, str, str, str]
    theta_init: np.ndarray
    theta_opt: np.ndarray
    energies_init: np.ndarray
    energies_opt: np.ndarray
    heights_opt: np.ndarray
    target_relative_energies: np.ndarray
    f_crit_dd_to_cd: float
    f_crit_cd_to_cc: float
    selectivity_gap_dc_minus_cd: float
    barrier_dd_to_cd: float
    barrier_dd_to_dc: float
    ift_vs_fd_max_err: float
    min_panel_distance_opt: float
    max_constraint_residual: float
    ordering_satisfied: bool
    loss_history: List[float]


def optimize_kresling_s2_sequential_logic_ift(
    target_rel_energies: Sequence[float] = (0.0, 0.90, 0.20, 1.35),
    target_barrier_margin: float = 4.0,
    n_opt_steps: int = 60,
    verify_ift_fd: bool = True,
    verbose: bool = True,
) -> KreslingS2LogicResult:
    """Program sequential axial-load snapping ``DD -> CD -> CC`` (thermodynamics & kinetics aligned).

    Uses exact multi-equilibrium KKT-IFT adjoints across all 4 topological branches simultaneously
    (``DD=0, DC=1, CD=2, CC=3``) plus explicit diagonal-stiffness saddle-barrier programming
    (``theta = [bias_s0, bias_s1, ring_angle, log_k_ring, diag_asym]``). Aligns BOTH:
      1. Gibbs enthalpy switching ``DD -> CD`` at ``F_c1`` and ``CD -> CC`` at ``F_c2 > F_c1``
         with wrong-order ``DC`` suppressed above ``CD`` for all ``F >= 0``, AND
      2. Kinetic buckling barrier ordering ``Delta U_barrier(DD->CD) < Delta U_barrier(DD->DC)``
         so the same story is favored to buckle first by energy and by barrier.

    Branch index bits are stories (bit ``s`` set = story ``s`` collapsed, story 0 at the bottom),
    so the rightmost letter is the bottom story: ``CD`` (index 2) collapses the top story and
    ``DC`` (index 1) collapses the bottom story.
    """
    from manifold_chmc.eval.benchmarks import build_kresling_tower_problem
    from manifold_chmc.geometry import make_kresling_tower

    prob, _, branch_states, _, tw_col = build_kresling_tower_problem(
        n_stories=2,
        n_sides=4,
        k_hinge=0.5,
        k_ring_crease=0.25,
        thickness=0.08,
        kappa=2500.0,
    )
    mesh = prob.mesh
    n_verts = int(mesh.vertices.shape[0])
    n_sides = 4
    pairs = prob.contact_pairs

    # Partition hinges into story 0, story 1, and inter-story ring crease
    hinges_np = np.asarray(mesh.hinges, dtype=np.int32)
    is_s0 = np.zeros(len(hinges_np), dtype=np.float64)
    is_s1 = np.zeros(len(hinges_np), dtype=np.float64)
    is_ring = np.zeros(len(hinges_np), dtype=np.float64)
    for idx, (_, j, k, _) in enumerate(hinges_np):
        r_lo, r_hi = min(j, k) // n_sides, max(j, k) // n_sides
        if r_lo == 0 and r_hi == 1:
            is_s0[idx] = 1.0
        elif r_lo == 1 and r_hi == 2:
            is_s1[idx] = 1.0
        elif r_lo == 1 and r_hi == 1:
            is_ring[idx] = 1.0

    q_dep_j = jnp.asarray(branch_states[0].reshape((n_verts, 3)), dtype=jnp.float64)
    q_cc_j = jnp.asarray(branch_states[3].reshape((n_verts, 3)), dtype=jnp.float64)
    hinges_j = jnp.asarray(hinges_np, dtype=jnp.int32)
    phi_dep = dihedral_angles(q_dep_j, hinges_j)
    phi_cc = dihedral_angles(q_cc_j, hinges_j)
    phi_mid = jnp.arctan2(jnp.sin(phi_dep) + jnp.sin(phi_cc), jnp.cos(phi_dep) + jnp.cos(phi_cc))

    is_s0_j = jnp.asarray(is_s0, dtype=jnp.float64)
    is_s1_j = jnp.asarray(is_s1, dtype=jnp.float64)
    is_ring_j = jnp.asarray(is_ring, dtype=jnp.float64)

    diag_list, diag_story, chord_list = [], [], []
    for s in range(2):
        lo, hi = s * n_sides, (s + 1) * n_sides
        for i in range(n_sides):
            j_next = (i + 1) % n_sides if (s % 2 == 0) else (i - 1) % n_sides
            diag_list.append([lo + i, hi + j_next])
            diag_story.append(s)
        for i in range(n_sides // 2):
            chord_list.append([hi + i, hi + (i + 2) % n_sides])
    diag_bars = jnp.asarray(diag_list, dtype=jnp.int32)
    diag_s0_mask = jnp.asarray([1.0 if s == 0 else 0.0 for s in diag_story], dtype=jnp.float64)
    diag_s1_mask = 1.0 - diag_s0_mask
    chord_bars = jnp.asarray(chord_list, dtype=jnp.int32)
    diag_l0 = jnp.linalg.norm(q_dep_j[diag_bars[:, 1]] - q_dep_j[diag_bars[:, 0]], axis=-1)
    chord_l0 = jnp.linalg.norm(q_dep_j[chord_bars[:, 1]] - q_dep_j[chord_bars[:, 0]], axis=-1)
    k_chord_j = jnp.full((len(chord_list),), 200.0, dtype=jnp.float64)

    # Rigid-bar paths that collapse one story while the other stays deployed; the story is the
    # branch's index bit, so each path ends exactly at its own branch state.
    lv = float(np.linalg.norm(branch_states[0].reshape((n_verts, 3))[n_sides] - branch_states[0].reshape((n_verts, 3))[0]))
    tw_mid = 0.5 * (20.0 + tw_col)

    def _collapse_path_state(branch: int, tw: float) -> jnp.ndarray:
        h_t = float(np.sqrt(lv * lv - 2.0 * (1.0 - np.cos(np.deg2rad(tw)))))
        hs = [h_t if (branch >> s) & 1 else 1.55 for s in range(2)]
        tws_s = [float(tw) if (branch >> s) & 1 else 20.0 for s in range(2)]
        return jnp.asarray(make_kresling_tower(2, 4, 1.0, hs, tws_s).vertices.reshape(-1), dtype=jnp.float64)

    for b in (1, 2):
        if float(np.max(np.abs(np.asarray(_collapse_path_state(b, tw_col)) - branch_states[b]))) > 1e-8:
            raise RuntimeError(f"Collapse path for branch {b} does not end at that branch state.")
    q_sad_dc = _collapse_path_state(1, tw_mid)
    q_sad_cd = _collapse_path_state(2, tw_mid)

    def c_fn(q_flat: jnp.ndarray, _th: jnp.ndarray) -> jnp.ndarray:
        return prob.constraint_fn(q_flat)

    def u_fn(q_flat: jnp.ndarray, th: jnp.ndarray) -> jnp.ndarray:
        # th = [bias_s0, bias_s1, ring_angle_offset, log_k_ring_scale, diag_stiffness_asym]
        q = q_flat.reshape((n_verts, 3))
        rest_a = phi_mid + th[0] * is_s0_j + th[1] * is_s1_j + th[2] * is_ring_j
        k_ring_eff = 0.5 * jnp.exp(jnp.clip(th[3], -1.5, 2.0))
        k_h = 0.5 * (is_s0_j + is_s1_j) + k_ring_eff * is_ring_j
        asym = jnp.clip(th[4], -0.40, 0.40)
        k_diag_vec = 1500.0 * (jnp.exp(-asym) * diag_s0_mask + jnp.exp(asym) * diag_s1_mask)
        return (
            bar_energy(q, diag_bars, diag_l0, k_diag_vec)
            + bar_energy(q, chord_bars, chord_l0, k_chord_j)
            + hinge_energy(q, hinges_j, rest_a, k_h)
            + ipc_contact_energy(q, pairs, thickness=0.08, kappa=2500.0)
        )

    def _saddle_loss(th: jnp.ndarray) -> jnp.ndarray:
        # Smooth penalty enforcing U(q_sad_dc) - U(q_sad_cd) >= target_barrier_margin
        gap_sad = u_fn(q_sad_dc, th) - u_fn(q_sad_cd, th)
        return 0.15 * jnp.maximum(0.0, target_barrier_margin - gap_sad) ** 2

    vg_saddle_loss = jax.jit(jax.value_and_grad(_saddle_loss))

    tgt_rel = np.asarray(target_rel_energies, dtype=np.float64)
    theta = jnp.array([0.0, 0.0, 0.0, 0.0, 0.0], dtype=jnp.float64)
    theta_init = np.asarray(theta).copy()
    theta_lo = jnp.array([-1.2, -1.2, -1.8, -1.2, -0.35], dtype=jnp.float64)
    theta_hi = jnp.array([1.2, 1.2, 1.8, 1.8, 0.35], dtype=jnp.float64)

    eqs = [
        solve_constrained_equilibrium(jnp.asarray(branch_states[i], dtype=jnp.float64), theta, u_fn, c_fn)
        for i in range(4)
    ]
    energies_init = np.array([e.energy for e in eqs], dtype=np.float64)

    def _compute_loss_and_grad(cur_eqs, cur_th):
        us = np.array([float(u_fn(e.q_star, cur_th)) for e in cur_eqs], dtype=np.float64)
        rel = us - us[0]
        diffs = rel - tgt_rel
        s_loss, g_sad = vg_saddle_loss(cur_th)
        loss_val = float(0.5 * np.sum(diffs[1:] ** 2) + float(s_loss) + 0.01 * float(jnp.sum(cur_th * cur_th)))
        w_u = np.array([-np.sum(diffs[1:]), diffs[1], diffs[2], diffs[3]], dtype=np.float64)
        g_tot = 0.02 * cur_th + g_sad
        for i in range(4):
            wi = float(w_u[i])
            g_tot = g_tot + wi * implicit_equilibrium_grad(
                cur_eqs[i].q_star, cur_eqs[i].lam_star, cur_th, u_fn, c_fn, u_fn
            )
        return loss_val, g_tot, us

    ift_fd_err = 0.0
    if verify_ift_fd:
        th_check = jnp.array([0.15, -0.10, 0.25, 0.20, 0.12], dtype=jnp.float64)
        eqs_c = [solve_constrained_equilibrium(eqs[i].q_star, th_check, u_fn, c_fn) for i in range(4)]
        _, g_ift, _ = _compute_loss_and_grad(eqs_c, th_check)
        g_ift_np = np.asarray(g_ift)
        eps = 1e-6
        g_fd = np.zeros(5, dtype=np.float64)
        for j in range(5):
            e = np.zeros(5, dtype=np.float64)
            e[j] = eps
            ep = [solve_constrained_equilibrium(eqs_c[i].q_star, th_check + e, u_fn, c_fn) for i in range(4)]
            em = [solve_constrained_equilibrium(eqs_c[i].q_star, th_check - e, u_fn, c_fn) for i in range(4)]
            lp, _, _ = _compute_loss_and_grad(ep, th_check + e)
            lm, _, _ = _compute_loss_and_grad(em, th_check - e)
            g_fd[j] = (lp - lm) / (2.0 * eps)
        ift_fd_err = float(np.max(np.abs(g_ift_np - g_fd)))

    # Bounded quasi-Newton: with Adam the switching force F_c1 still depended on the step count.
    max_c_res = max(e.constraint_residual for e in eqs)
    loss_hist: List[float] = []

    def _objective(th_np: np.ndarray):
        nonlocal eqs, max_c_res
        th = jnp.asarray(th_np, dtype=jnp.float64)
        eqs = [solve_constrained_equilibrium(e.q_star, th, u_fn, c_fn) for e in eqs]
        max_c_res = max(max_c_res, *(e.constraint_residual for e in eqs))
        loss_v, grad, us = _compute_loss_and_grad(eqs, th)
        return loss_v, np.asarray(grad), us

    def _record(intermediate_result) -> None:
        loss_hist.append(float(intermediate_result.fun))
        if verbose and (len(loss_hist) - 1) % 5 == 0:
            print(f"[S2 LOGIC iter {len(loss_hist):2d}] loss={loss_hist[-1]:.6f}")

    opt = minimize(
        lambda x: _objective(x)[:2],
        theta_init,
        jac=True,
        method="L-BFGS-B",
        bounds=list(zip(np.asarray(theta_lo), np.asarray(theta_hi))),
        callback=_record,
        options={"maxiter": n_opt_steps, "ftol": 1e-12, "gtol": 1e-7},
    )
    theta = jnp.asarray(opt.x, dtype=jnp.float64)
    _objective(opt.x)  # re-solve the equilibria at the accepted optimum

    energies_opt = np.array([float(u_fn(e.q_star, theta)) for e in eqs], dtype=np.float64)
    heights_opt = np.array(
        [float(jnp.mean(e.q_star.reshape((n_verts, 3))[2 * n_sides :, 2])) for e in eqs],
        dtype=np.float64,
    )
    min_d_opt = float(min(min_panel_distance(e.q_star.reshape((n_verts, 3)), pairs) for e in eqs))
    # Scan exact rigid-bar kinematic buckling barriers DD->CD vs DD->DC
    tws = np.linspace(20.0, tw_col, 41)
    u_path_dc = [float(u_fn(_collapse_path_state(1, tw), theta)) for tw in tws]
    u_path_cd = [float(u_fn(_collapse_path_state(2, tw), theta)) for tw in tws]
    bar_cd = float(max(u_path_cd) - energies_opt[0])
    bar_dc = float(max(u_path_dc) - energies_opt[0])

    # Enthalpy G_k(F) = U_k + F * h_k: critical loads for sequential DD -> CD -> CC switching
    f_c1 = float((energies_opt[2] - energies_opt[0]) / max(heights_opt[0] - heights_opt[2], 1e-6))
    f_c2 = float((energies_opt[3] - energies_opt[2]) / max(heights_opt[2] - heights_opt[3], 1e-6))
    sel_gap = float(energies_opt[1] - energies_opt[2])
    # Both thermodynamics (Gibbs enthalpy) AND kinetics (buckling barrier) must agree!
    ordered = bool(
        (energies_opt[0] < energies_opt[2] < energies_opt[1] < energies_opt[3])
        and (0.0 < f_c1 < f_c2)
        and (sel_gap > 0.30)
        and (bar_cd < bar_dc - 2.0)
    )

    return KreslingS2LogicResult(
        branch_names=("DD", "DC", "CD", "CC"),
        theta_init=theta_init,
        theta_opt=np.asarray(theta).copy(),
        energies_init=energies_init,
        energies_opt=energies_opt,
        heights_opt=heights_opt,
        target_relative_energies=tgt_rel,
        f_crit_dd_to_cd=f_c1,
        f_crit_cd_to_cc=f_c2,
        selectivity_gap_dc_minus_cd=sel_gap,
        barrier_dd_to_cd=bar_cd,
        barrier_dd_to_dc=bar_dc,
        ift_vs_fd_max_err=ift_fd_err,
        min_panel_distance_opt=min_d_opt,
        max_constraint_residual=max_c_res,
        ordering_satisfied=ordered,
        loss_history=loss_hist,
    )


if __name__ == "__main__":
    import argparse

    jax.config.update("jax_enable_x64", True)
    parser = argparse.ArgumentParser(description="Run manifold-chmc Phase 5 inverse design & export pipeline.")
    parser.add_argument("--out-dir", type=str, default="exports")
    parser.add_argument("--seed", type=int, default=0)
    cli_args = parser.parse_args()
    run_phase5_pipeline(out_dir=cli_args.out_dir, seed=cli_args.seed)

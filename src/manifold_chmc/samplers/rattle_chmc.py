"""Symplectic RATTLE Constrained HMC & replica-exchange parallel tempering on M = {q: c(q)=0}."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal, Tuple

import jax
import jax.numpy as jnp
import numpy as np


@dataclass(frozen=True)
class CHMCStats:
    """Outputs and manifold-invariant diagnostics from parallel RATTLE CHMC chains."""

    samples: jnp.ndarray
    accept_rate: jnp.ndarray
    max_constraint_residual: jnp.ndarray
    max_tangent_residual: jnp.ndarray


@dataclass(frozen=True)
class VerletCHMCStats:
    """Outputs from exact Verlet-skin broad-phase RATTLE-CHMC chains."""

    samples: jnp.ndarray
    accept_rate: jnp.ndarray
    max_constraint_residual: jnp.ndarray
    max_tangent_residual: jnp.ndarray
    n_chunks: int
    n_replays: int
    mean_active_vf: float
    mean_active_ee: float
    skin: float


@dataclass(frozen=True)
class ParallelTemperingStats:
    """Outputs and mixing diagnostics from multi-temperature parallel-tempering CHMC.

    Attributes:
        samples: Sampled states on M, shape ``(n_chains, n_rounds, n_replicas, D)``.
        energies: Unscaled potential energies ``U(q)``, shape ``(n_chains, n_rounds, n_replicas)``.
        betas: Inverse-temperature ladder, shape ``(n_replicas,)``. By convention with
            ``make_beta_ladder``, ``betas[0]`` is hottest and ``betas[-1]`` is coldest.
        replica_accept_rates: Mean CHMC MH acceptance rate per replica, shape ``(n_replicas,)``.
        swap_accept_rates: Mean replica-exchange acceptance rate per adjacent pair
            ``(k, k + 1)`` (computed over attempted swaps only), shape ``(n_replicas - 1,)``.
        replica_labels: Walker identity index ``0 .. n_replicas - 1`` currently occupying each
            temperature slot after each swap sweep, shape ``(n_chains, n_rounds, n_replicas)``.
        max_constraint_residual: Global max ``||c(q)||_inf`` across all steps, replicas, and chains.
        max_tangent_residual: Global max ``||J(q)p||_inf`` across all steps, replicas, and chains.
    """

    samples: jnp.ndarray
    energies: jnp.ndarray
    betas: jnp.ndarray
    replica_accept_rates: jnp.ndarray
    swap_accept_rates: jnp.ndarray
    replica_labels: jnp.ndarray
    max_constraint_residual: jnp.ndarray
    max_tangent_residual: jnp.ndarray


def make_beta_ladder(
    beta_min: float,
    beta_max: float,
    n_replicas: int,
    dtype=jnp.float64,
) -> jnp.ndarray:
    """Construct a geometric inverse-temperature ladder from hot (beta_min) to cold (beta_max)."""
    if n_replicas < 1:
        raise ValueError(f"n_replicas ({n_replicas}) must be >= 1.")
    if beta_min <= 0.0 or beta_max <= 0.0:
        raise ValueError(f"beta_min ({beta_min}) and beta_max ({beta_max}) must be > 0.")
    if beta_min > beta_max:
        raise ValueError(f"beta_min ({beta_min}) must be <= beta_max ({beta_max}).")
    if n_replicas == 1:
        return jnp.array([beta_max], dtype=dtype)
    return jnp.geomspace(beta_min, beta_max, n_replicas, dtype=dtype)


def _cho_factor_gram(J: jnp.ndarray, reg: float = 1e-12) -> jnp.ndarray:
    """Compute lower-triangular Cholesky factor L of regularized Gram matrix J J^T + reg I."""
    gram = J @ J.T + reg * jnp.eye(J.shape[0], dtype=J.dtype)
    L, _ = jax.scipy.linalg.cho_factor(gram, lower=True)
    return L


def _project_with_cho(p: jnp.ndarray, J: jnp.ndarray, L: jnp.ndarray) -> jnp.ndarray:
    """Orthogonally project momentum p onto ker(J) using precomputed Cholesky factor L."""
    return p - J.T @ jax.scipy.linalg.cho_solve((L, True), J @ p)


def _project_with_jacobian(p: jnp.ndarray, J: jnp.ndarray, reg: float = 1e-12) -> jnp.ndarray:
    """Orthogonally project momentum p onto ker(J) using SPD Cholesky factorization."""
    L = _cho_factor_gram(J, reg=reg)
    return _project_with_cho(p, J, L)


def project_momentum(
    q: jnp.ndarray,
    p: jnp.ndarray,
    constraint_fn: Callable[[jnp.ndarray], jnp.ndarray],
    reg: float = 1e-12,
) -> jnp.ndarray:
    """Orthogonally project momentum p onto the tangent space T_q M = {v : J(q) v = 0}."""
    J = jax.jacrev(constraint_fn)(q)
    return _project_with_jacobian(p, J, reg=reg)


def _rattle_step_fsal(
    q: jnp.ndarray,
    p: jnp.ndarray,
    F0: jnp.ndarray,
    J0: jnp.ndarray,
    L0: jnp.ndarray,
    beta: float | jnp.ndarray,
    vg_fn: Callable[[jnp.ndarray], Tuple[jnp.ndarray, jnp.ndarray]],
    jac_c: Callable[[jnp.ndarray], jnp.ndarray],
    constraint_fn: Callable[[jnp.ndarray], jnp.ndarray],
    step_size: float | jnp.ndarray,
    newton_iters: int,
    tol: float | jnp.ndarray,
    reg: float,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Internal FSAL RATTLE step with O(M^2) Cholesky chord-Newton SHAKE and full-Newton fallback."""
    m = J0.shape[0]
    eye_m = jnp.eye(m, dtype=q.dtype)

    p_half_free = p + 0.5 * step_size * F0
    q_trial0 = q + step_size * p_half_free

    lam0 = jnp.zeros(m, dtype=q.dtype)
    c_val0 = constraint_fn(q_trial0)
    c_res0 = jnp.max(jnp.abs(c_val0))
    stop_tol = jnp.maximum(tol * 1e-2, 1e-14)

    # Phase 1: Fast O(M^2) chord-Newton SHAKE reusing FSAL Cholesky factor L0 of J0 @ J0.T
    def cond_chord(state):
        it, _lam, _q_cur, _c_val, c_res = state
        return (it < newton_iters) & (c_res >= stop_tol) & jnp.isfinite(c_res)

    def body_chord(state):
        it, lam, _q_cur, c_val, _c_res = state
        dlam = jax.scipy.linalg.cho_solve((L0, True), c_val / step_size)
        lam_new = lam + dlam
        q_new = q_trial0 - step_size * (J0.T @ lam_new)
        c_val_new = constraint_fn(q_new)
        c_res_new = jnp.max(jnp.abs(c_val_new))
        return (it + 1, lam_new, q_new, c_val_new, c_res_new)

    _, lam_c, q_c, c_val_c, c_res_c = jax.lax.while_loop(
        cond_chord, body_chord, (jnp.array(0, dtype=jnp.int32), lam0, q_trial0, c_val0, c_res0)
    )

    # Phase 2: Rare exact full-Newton polish only if chord-Newton did not reach stop_tol
    def cond_full(state):
        it, _lam, _q_cur, _c_val, c_res = state
        return (it < 4) & (c_res >= stop_tol) & jnp.isfinite(c_res)

    def body_full(state):
        it, lam, q_cur, c_val, _c_res = state
        J_cur = jac_c(q_cur)
        A = J_cur @ J0.T + reg * eye_m
        dlam = jnp.linalg.solve(A, c_val / step_size)
        lam_new = lam + dlam
        q_new = q_trial0 - step_size * (J0.T @ lam_new)
        c_val_new = constraint_fn(q_new)
        c_res_new = jnp.max(jnp.abs(c_val_new))
        return (it + 1, lam_new, q_new, c_val_new, c_res_new)

    _, lam_final, q_next, _, c_res = jax.lax.while_loop(
        cond_full, body_full, (jnp.array(0, dtype=jnp.int32), lam_c, q_c, c_val_c, c_res_c)
    )
    converged = (c_res < tol) & jnp.all(jnp.isfinite(q_next))

    p_half = p_half_free - J0.T @ lam_final

    u_next, g_next = vg_fn(q_next)
    F1 = -beta * g_next
    p_free = p_half + 0.5 * step_size * F1
    J1 = jac_c(q_next)
    L1 = _cho_factor_gram(J1, reg=reg)
    p_next = _project_with_cho(p_free, J1, L1)
    return q_next, p_next, u_next, g_next, J1, L1, c_res, converged


def _rattle_trajectory_fsal(
    q0: jnp.ndarray,
    p0: jnp.ndarray,
    u0: jnp.ndarray,
    g0: jnp.ndarray,
    J0: jnp.ndarray,
    L0: jnp.ndarray,
    c_res0: jnp.ndarray,
    beta: float | jnp.ndarray,
    vg_fn: Callable[[jnp.ndarray], Tuple[jnp.ndarray, jnp.ndarray]],
    jac_c: Callable[[jnp.ndarray], jnp.ndarray],
    constraint_fn: Callable[[jnp.ndarray], jnp.ndarray],
    step_size: float | jnp.ndarray,
    n_steps: int,
    newton_iters: int,
    tol: float | jnp.ndarray,
    reg: float,
):
    """Integrate n_steps of RATTLE on T*M with FSAL reuse of (u, grad U, J, Cholesky L)."""

    def body(_, carry):
        q, p, _u, g, J, L, _cr, ok = carry
        q_n, p_n, u_n, g_n, J_n, L_n, cr_n, step_ok = _rattle_step_fsal(
            q, p, -beta * g, J, L, beta, vg_fn, jac_c, constraint_fn, step_size, newton_iters, tol, reg
        )
        return (q_n, p_n, u_n, g_n, J_n, L_n, cr_n, ok & step_ok)

    return jax.lax.fori_loop(0, n_steps, body, (q0, p0, u0, g0, J0, L0, c_res0, jnp.array(True)))


def rattle_step(
    q: jnp.ndarray,
    p: jnp.ndarray,
    potential_fn: Callable[[jnp.ndarray], jnp.ndarray],
    constraint_fn: Callable[[jnp.ndarray], jnp.ndarray],
    step_size: float | jnp.ndarray,
    newton_iters: int = 12,
    tol: float = 1e-10,
    reg: float = 1e-12,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Perform one reversible, symplectic RATTLE integration step on T*M.

    Returns:
        (q_next, p_next, converged_flag)
    """
    vg_fn = jax.value_and_grad(potential_fn)
    jac_c = jax.jacrev(constraint_fn)
    _, g0 = vg_fn(q)
    J0 = jac_c(q)
    L0 = _cho_factor_gram(J0, reg=reg)
    q_next, p_next, _, _, _, _, _, converged = _rattle_step_fsal(
        q, p, -g0, J0, L0, 1.0, vg_fn, jac_c, constraint_fn, step_size, newton_iters, tol, reg
    )
    return q_next, p_next, converged


def rattle_trajectory(
    q0: jnp.ndarray,
    p0: jnp.ndarray,
    potential_fn: Callable[[jnp.ndarray], jnp.ndarray],
    constraint_fn: Callable[[jnp.ndarray], jnp.ndarray],
    step_size: float | jnp.ndarray,
    n_steps: int,
    newton_iters: int = 12,
    tol: float = 1e-10,
    reg: float = 1e-12,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Integrate n_steps of RATTLE on T*M."""
    vg_fn = jax.value_and_grad(potential_fn)
    jac_c = jax.jacrev(constraint_fn)
    u0, g0 = vg_fn(q0)
    J0 = jac_c(q0)
    L0 = _cho_factor_gram(J0, reg=reg)
    c_res0 = jnp.max(jnp.abs(constraint_fn(q0)))
    q_f, p_f, _, _, _, _, _, ok = _rattle_trajectory_fsal(
        q0, p0, u0, g0, J0, L0, c_res0, 1.0, vg_fn, jac_c, constraint_fn, step_size, n_steps, newton_iters, tol, reg
    )
    return q_f, p_f, ok


def _chmc_step_cached(
    q_cur: jnp.ndarray,
    u_cur: jnp.ndarray,
    g_cur: jnp.ndarray,
    J_cur: jnp.ndarray,
    L_cur: jnp.ndarray,
    c_res_cur: jnp.ndarray,
    beta: float | jnp.ndarray,
    step_size: float | jnp.ndarray,
    step_key: jax.Array,
    vg_fn: Callable[[jnp.ndarray], Tuple[jnp.ndarray, jnp.ndarray]],
    jac_c: Callable[[jnp.ndarray], jnp.ndarray],
    constraint_fn: Callable[[jnp.ndarray], jnp.ndarray],
    n_leapfrog: int,
    newton_iters: int,
    tol: float,
    rev_tol: float,
    reg: float,
    step_jitter: float = 0.0,
):
    """Execute one reversible RATTLE-CHMC MH step reusing cached (u, grad U, J, L, c_res).

    When ``step_jitter > 0``, draws a symmetric uniform multiplier in
    ``[1 - step_jitter, 1 + step_jitter]`` independently per proposal (Neal 2011, Sec. 4.2),
    preserving exact detailed balance while eliminating harmonic-oscillator U-turn resonance.
    """
    k_mom, k_acc = jax.random.split(step_key)
    if step_jitter > 0.0:
        k_jit = jax.random.fold_in(step_key, 1)
        jitter_mult = jax.random.uniform(
            k_jit, shape=(), dtype=q_cur.dtype, minval=1.0 - step_jitter, maxval=1.0 + step_jitter
        )
        dt_eff = step_size * jitter_mult
    else:
        dt_eff = step_size

    p_raw = jax.random.normal(k_mom, shape=q_cur.shape, dtype=q_cur.dtype)
    p_cur = _project_with_cho(p_raw, J_cur, L_cur)

    H0 = beta * u_cur + 0.5 * jnp.sum(p_cur * p_cur)
    q_prop, p_prop, u_prop, g_prop, J_prop, L_prop, c_res_prop, ok_fwd = _rattle_trajectory_fsal(
        q_cur, p_cur, u_cur, g_cur, J_cur, L_cur, c_res_cur,
        beta, vg_fn, jac_c, constraint_fn, dt_eff, n_leapfrog, newton_iters, tol, reg,
    )
    q_back, p_back, _, _, _, _, _, ok_rev = _rattle_trajectory_fsal(
        q_prop, -p_prop, u_prop, g_prop, J_prop, L_prop, c_res_prop,
        beta, vg_fn, jac_c, constraint_fn, dt_eff, n_leapfrog, newton_iters, tol, reg,
    )
    rev_ok = (
        ok_fwd
        & ok_rev
        & (jnp.max(jnp.abs(q_back - q_cur)) < rev_tol)
        & (jnp.max(jnp.abs(p_back + p_cur)) < rev_tol)
    )

    H1 = beta * u_prop + 0.5 * jnp.sum(p_prop * p_prop)
    dH = H1 - H0
    log_u = jnp.log(jax.random.uniform(k_acc, dtype=q_cur.dtype))
    accept = rev_ok & jnp.isfinite(dH) & jnp.isfinite(u_prop) & (log_u < -dH)

    q_next = jnp.where(accept, q_prop, q_cur)
    u_next = jnp.where(accept, u_prop, u_cur)
    g_next = jnp.where(accept, g_prop, g_cur)
    J_next = jnp.where(accept, J_prop, J_cur)
    L_next = jnp.where(accept, L_prop, L_cur)
    c_res = jnp.where(accept, c_res_prop, c_res_cur)
    p_check = jnp.where(accept, p_prop, p_cur)
    t_res = jnp.max(jnp.abs(J_next @ p_check))
    return q_next, u_next, g_next, J_next, L_next, accept.astype(q_cur.dtype), c_res, t_res


def chmc_step(
    q_cur: jnp.ndarray,
    u_cur: jnp.ndarray,
    beta: float | jnp.ndarray,
    step_size: float | jnp.ndarray,
    step_key: jax.Array,
    potential_fn: Callable[[jnp.ndarray], jnp.ndarray],
    constraint_fn: Callable[[jnp.ndarray], jnp.ndarray],
    n_leapfrog: int = 8,
    newton_iters: int = 12,
    tol: float = 1e-9,
    rev_tol: float = 1e-5,
    reg: float = 1e-12,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Execute one reversible RATTLE-CHMC Metropolis-Hastings step targeting exp(-beta * U(q)).

    Integrates the scaled Hamiltonian ``H_beta(q, p) = beta * U(q) + 0.5 * ||p||^2`` on
    ``T*M`` with unit-variance projected Gaussian momentum ``p ~ N(0, I_{T_q M})``, so the
    stationary distribution is the exact Boltzmann-Hausdorff measure
    ``pi_beta(dq) proportional to exp(-beta * U(q)) sigma_M(dq)`` for all ``beta > 0``.
    Includes the Lelievre-Rousset-Stoltz (2019) forward-backward reversibility check on
    both position and momentum.
    """
    vg_fn = jax.value_and_grad(potential_fn)
    jac_c = jax.jacrev(constraint_fn)
    _, g_cur = vg_fn(q_cur)
    J_cur = jac_c(q_cur)
    L_cur = _cho_factor_gram(J_cur, reg=reg)
    c_res_cur = jnp.max(jnp.abs(constraint_fn(q_cur)))
    q_next, u_next, _, _, _, acc, c_res, t_res = _chmc_step_cached(
        q_cur, u_cur, g_cur, J_cur, L_cur, c_res_cur, beta, step_size, step_key,
        vg_fn, jac_c, constraint_fn, n_leapfrog, newton_iters, tol, rev_tol, reg,
    )
    return q_next, u_next, acc, c_res, t_res


def run_chmc_chains(
    q_init: jnp.ndarray,
    potential_fn: Callable[[jnp.ndarray], jnp.ndarray],
    constraint_fn: Callable[[jnp.ndarray], jnp.ndarray],
    key: jax.Array,
    n_samples: int = 200,
    n_chains: int = 16,
    step_size: float = 0.05,
    n_leapfrog: int = 8,
    beta: float = 1.0,
    newton_iters: int = 12,
    tol: float = 1e-9,
    rev_tol: float = 1e-5,
    reg: float = 1e-12,
    step_jitter: float = 0.0,
) -> CHMCStats:
    """Run n_chains parallel RATTLE CHMC chains via jax.vmap + jax.jit."""
    if not (0.0 <= step_jitter < 1.0):
        raise ValueError(f"step_jitter ({step_jitter}) must be in [0, 1).")
    beta_val = jnp.asarray(beta, dtype=q_init.dtype)
    dt_val = jnp.asarray(step_size, dtype=q_init.dtype)

    if q_init.ndim == 1:
        q0_batch = jnp.broadcast_to(q_init[None, :], (n_chains, q_init.shape[0]))
    elif q_init.ndim == 2 and q_init.shape[0] == n_chains:
        q0_batch = q_init
    else:
        raise ValueError(
            f"q_init must have shape (D,) or ({n_chains}, D), got {q_init.shape}."
        )

    vg_fn = jax.value_and_grad(potential_fn)
    jac_c = jax.jacrev(constraint_fn)

    def single_chain(chain_key: jax.Array, q0: jnp.ndarray):
        u0, g0 = vg_fn(q0)
        J0 = jac_c(q0)
        L0 = _cho_factor_gram(J0, reg=reg)
        c0 = jnp.max(jnp.abs(constraint_fn(q0)))

        def mh_step(carry, step_key):
            q_cur, u_cur, g_cur, J_cur, L_cur, c_cur = carry
            q_next, u_next, g_next, J_next, L_next, acc, c_res, t_res = _chmc_step_cached(
                q_cur, u_cur, g_cur, J_cur, L_cur, c_cur, beta_val, dt_val, step_key,
                vg_fn, jac_c, constraint_fn, n_leapfrog, newton_iters, tol, rev_tol, reg,
                step_jitter=step_jitter,
            )
            return (q_next, u_next, g_next, J_next, L_next, c_res), (q_next, acc, c_res, t_res)

        step_keys = jax.random.split(chain_key, n_samples)
        _, (qs, accs, c_ress, t_ress) = jax.lax.scan(mh_step, (q0, u0, g0, J0, L0, c0), step_keys)
        return qs, accs, c_ress, t_ress

    chain_keys = jax.random.split(key, n_chains)
    qs, accs, c_ress, t_ress = jax.jit(jax.vmap(single_chain))(chain_keys, q0_batch)

    return CHMCStats(
        samples=qs,
        accept_rate=jnp.mean(accs),
        max_constraint_residual=jnp.max(c_ress),
        max_tangent_residual=jnp.max(t_ress),
    )


def run_verlet_chmc_chains(
    q_init: jnp.ndarray,
    mesh,
    elastic_potential_fn: Callable[[jnp.ndarray], jnp.ndarray],
    constraint_fn: Callable[[jnp.ndarray], jnp.ndarray],
    key: jax.Array,
    thickness: float = 0.08,
    kappa: float = 250.0,
    skin: float = 0.50,
    chunk_size: int = 30,
    n_samples: int = 120,
    n_chains: int = 8,
    step_size: float = 0.03,
    n_leapfrog: int = 4,
    beta: float = 1.0,
    newton_iters: int = 10,
    tol: float = 1e-9,
    rev_tol: float = 1e-5,
    reg: float = 1e-12,
    mollifier_factor: float = 1e-3,
    step_jitter: float = 0.0,
) -> VerletCHMCStats:
    """Exact Verlet-skin broad-phase RATTLE-CHMC for high-DOF origami meshes (200-1000+ DOFs).

    Rebuilds an O(N) 3D spatial-hash broad-phase VF/EE contact list with cutoff
    ``thickness + skin`` around the multi-chain bounding envelope at the start of each
    chunk, padding to static bucket capacities with far-away sentinel vertices so JAX
    compiles once. Inside every single intermediate leapfrog and reversed-trajectory step,
    tracks the exact maximum per-vertex excursion outside the reference envelope; if
    ``2 * max_excursion >= skin``, automatically doubles ``skin`` and replays that chunk
    with the identical PRNG key, guaranteeing bit-for-bit exactness vs. all-pairs IPC
    with zero detailed-balance bias.
    """
    from manifold_chmc.physics.contact import (
        ContactPairs,
        build_broadphase_contact_pairs,
        ipc_contact_energy,
    )

    if not (0.0 <= step_jitter < 1.0):
        raise ValueError(f"step_jitter ({step_jitter}) must be in [0, 1).")
    if skin <= 0.0:
        raise ValueError(f"skin ({skin}) must be positive.")
    if chunk_size < 1 or n_samples < 1:
        raise ValueError("chunk_size and n_samples must be >= 1.")

    n_verts = int(mesh.vertices.shape[0])
    dtype = q_init.dtype
    beta_val = jnp.asarray(beta, dtype=dtype)
    dt_val = jnp.asarray(step_size, dtype=dtype)

    if q_init.ndim == 1:
        q_cur_batch = jnp.broadcast_to(q_init[None, :], (n_chains, q_init.shape[0]))
    elif q_init.ndim == 2 and q_init.shape[0] == n_chains:
        q_cur_batch = q_init
    else:
        raise ValueError(f"q_init must have shape (D,) or ({n_chains}, D), got {q_init.shape}.")

    # Five far-away sentinel vertices for static-shape zero-energy dummy contact padding
    sentinel = jnp.array(
        [
            [1e6, 0.0, 0.0],
            [1e6 + 1.0, 0.0, 0.0],
            [2e6, 0.0, 0.0],
            [2e6 + 1.0, 0.0, 0.0],
            [2e6, 1.0, 0.0],
        ],
        dtype=dtype,
    )
    dummy_vf = np.array([n_verts, n_verts + 2, n_verts + 3, n_verts + 4], dtype=np.int32)
    dummy_ee = np.array([n_verts, n_verts + 1, n_verts + 2, n_verts + 3], dtype=np.int32)

    def _pad_pairs(bp: ContactPairs, cap_vf: int, cap_ee: int):
        vf_np = np.asarray(bp.vf_pairs, dtype=np.int32)
        ee_np = np.asarray(bp.ee_pairs, dtype=np.int32)
        eps_np = np.asarray(bp.ee_mollifier_eps, dtype=np.float64)
        n_vf, n_ee = len(vf_np), len(ee_np)
        vf_pad = np.broadcast_to(dummy_vf, (cap_vf, 4)).copy()
        if n_vf > 0:
            vf_pad[:n_vf] = vf_np
        ee_pad = np.broadcast_to(dummy_ee, (cap_ee, 4)).copy()
        eps_pad = np.ones((cap_ee,), dtype=np.float64) * 1e-3
        if n_ee > 0:
            ee_pad[:n_ee] = ee_np
            eps_pad[:n_ee] = eps_np
        return (
            jnp.asarray(vf_pad, dtype=jnp.int32),
            jnp.asarray(ee_pad, dtype=jnp.int32),
            jnp.asarray(eps_pad, dtype=dtype),
        )

    jac_c = jax.jacrev(constraint_fn)
    compiled_cache: dict[Tuple[int, int, int], Callable] = {}

    def _get_chunk_runner(n_steps_chunk: int, cap_vf: int, cap_ee: int):
        cache_key = (n_steps_chunk, cap_vf, cap_ee)
        if cache_key in compiled_cache:
            return compiled_cache[cache_key]

        def _run_chunk(chain_keys, q0_b, vf_p, ee_p, eps_p, v_min, v_max):
            pairs_j = ContactPairs(vf_pairs=vf_p, ee_pairs=ee_p, ee_mollifier_eps=eps_p)

            def pot_fn(q_flat: jnp.ndarray) -> jnp.ndarray:
                q3_ext = jnp.concatenate([q_flat.reshape((n_verts, 3)), sentinel], axis=0)
                return elastic_potential_fn(q_flat) + ipc_contact_energy(
                    q3_ext, pairs_j, thickness=thickness, kappa=kappa
                )

            vg_fn = jax.value_and_grad(pot_fn)

            def _box_excursion(q_flat: jnp.ndarray) -> jnp.ndarray:
                q3 = q_flat.reshape((n_verts, 3))
                gap = jnp.maximum(0.0, jnp.maximum(v_min - q3, q3 - v_max))
                return jnp.max(jnp.sqrt(jnp.sum(gap * gap, axis=-1)))

            def _traj_with_disp(q0, p0, u0, g0, J0, L0, c0, dt_eff):
                def body(_, carry):
                    q, p, _u, g, J, L, _cr, ok, md = carry
                    q_n, p_n, u_n, g_n, J_n, L_n, cr_n, step_ok = _rattle_step_fsal(
                        q, p, -beta_val * g, J, L, beta_val, vg_fn, jac_c, constraint_fn,
                        dt_eff, newton_iters, tol, reg,
                    )
                    md_n = jnp.maximum(md, _box_excursion(q_n))
                    return (q_n, p_n, u_n, g_n, J_n, L_n, cr_n, ok & step_ok, md_n)

                return jax.lax.fori_loop(
                    0, n_leapfrog, body,
                    (q0, p0, u0, g0, J0, L0, c0, jnp.array(True), _box_excursion(q0)),
                )

            def single_chain(c_key, q0):
                u0, g0 = vg_fn(q0)
                J0 = jac_c(q0)
                L0 = _cho_factor_gram(J0, reg=reg)
                c0 = jnp.max(jnp.abs(constraint_fn(q0)))

                def mh_step(carry, step_key):
                    q_cur, u_cur, g_cur, J_cur, L_cur, c_cur = carry
                    k_mom, k_acc = jax.random.split(step_key)
                    if step_jitter > 0.0:
                        k_jit = jax.random.fold_in(step_key, 1)
                        dt_eff = dt_val * jax.random.uniform(
                            k_jit, shape=(), dtype=dtype, minval=1.0 - step_jitter, maxval=1.0 + step_jitter
                        )
                    else:
                        dt_eff = dt_val
                    p_raw = jax.random.normal(k_mom, shape=q_cur.shape, dtype=dtype)
                    p_cur = _project_with_cho(p_raw, J_cur, L_cur)
                    H0 = beta_val * u_cur + 0.5 * jnp.sum(p_cur * p_cur)

                    q_prop, p_prop, u_prop, g_prop, J_prop, L_prop, c_res_prop, ok_fwd, md_f = _traj_with_disp(
                        q_cur, p_cur, u_cur, g_cur, J_cur, L_cur, c_cur, dt_eff
                    )
                    q_back, p_back, _, _, _, _, _, ok_rev, md_r = _traj_with_disp(
                        q_prop, -p_prop, u_prop, g_prop, J_prop, L_prop, c_res_prop, dt_eff
                    )
                    rev_ok = (
                        ok_fwd
                        & ok_rev
                        & (jnp.max(jnp.abs(q_back - q_cur)) < rev_tol)
                        & (jnp.max(jnp.abs(p_back + p_cur)) < rev_tol)
                    )
                    H1 = beta_val * u_prop + 0.5 * jnp.sum(p_prop * p_prop)
                    dH = H1 - H0
                    log_u = jnp.log(jax.random.uniform(k_acc, dtype=dtype))
                    accept = rev_ok & jnp.isfinite(dH) & jnp.isfinite(u_prop) & (log_u < -dH)

                    q_next = jnp.where(accept, q_prop, q_cur)
                    u_next = jnp.where(accept, u_prop, u_cur)
                    g_next = jnp.where(accept, g_prop, g_cur)
                    J_next = jnp.where(accept, J_prop, J_cur)
                    L_next = jnp.where(accept, L_prop, L_cur)
                    c_res = jnp.where(accept, c_res_prop, c_cur)
                    p_check = jnp.where(accept, p_prop, p_cur)
                    t_res = jnp.max(jnp.abs(J_next @ p_check))
                    md_step = jnp.maximum(md_f, md_r)
                    return (q_next, u_next, g_next, J_next, L_next, c_res), (q_next, acc := accept.astype(dtype), c_res, t_res, md_step)

                s_keys = jax.random.split(c_key, n_steps_chunk)
                _, (qs, accs, c_ress, t_ress, mds) = jax.lax.scan(mh_step, (q0, u0, g0, J0, L0, c0), s_keys)
                return qs, accs, c_ress, t_ress, jnp.max(mds)

            return jax.vmap(single_chain)(chain_keys, q0_b)

        fn = jax.jit(_run_chunk)
        compiled_cache[cache_key] = fn
        return fn

    def _bucket_cap(n: int) -> int:
        if n <= 64:
            return 64
        # Round up with ~25% headroom to powers/multiples of 256 so rebuilds reuse compiled kernels
        padded = int(np.ceil(1.25 * n))
        return int(np.ceil(padded / 256.0) * 256)

    samples_chunks = []
    accs_chunks = []
    max_c_all = 0.0
    max_t_all = 0.0
    n_replays = 0
    active_vf_counts = []
    active_ee_counts = []

    cur_skin = float(skin)
    cur_cap_vf = 0
    cur_cap_ee = 0
    rem = int(n_samples)
    chunk_idx = 0
    cur_key = key

    while rem > 0:
        n_step = min(chunk_size, rem)
        cur_key, chunk_key = jax.random.split(cur_key)
        c_keys = jax.random.split(chunk_key, n_chains)

        q_start_np = np.asarray(q_cur_batch, dtype=np.float64).reshape((n_chains, n_verts, 3))
        v_min_np = np.min(q_start_np, axis=0)
        v_max_np = np.max(q_start_np, axis=0)
        v_min_j = jnp.asarray(v_min_np, dtype=dtype)
        v_max_j = jnp.asarray(v_max_np, dtype=dtype)

        while True:
            bp = build_broadphase_contact_pairs(
                mesh, q=q_start_np, cutoff=float(thickness) + cur_skin, mollifier_factor=mollifier_factor
            )
            n_vf_cur, n_ee_cur = len(bp.vf_pairs), len(bp.ee_pairs)
            if n_vf_cur > cur_cap_vf:
                cur_cap_vf = _bucket_cap(n_vf_cur)
            if n_ee_cur > cur_cap_ee:
                cur_cap_ee = _bucket_cap(n_ee_cur)
            vf_p, ee_p, eps_p = _pad_pairs(bp, cur_cap_vf, cur_cap_ee)

            runner = _get_chunk_runner(n_step, cur_cap_vf, cur_cap_ee)
            qs_c, accs_c, c_ress_c, t_ress_c, mds_c = runner(
                c_keys, q_cur_batch, vf_p, ee_p, eps_p, v_min_j, v_max_j
            )
            max_excursion = float(jnp.max(mds_c))
            if 2.0 * max_excursion < cur_skin:
                active_vf_counts.append(n_vf_cur)
                active_ee_counts.append(n_ee_cur)
                samples_chunks.append(qs_c)
                accs_chunks.append(accs_c)
                max_c_all = max(max_c_all, float(jnp.max(c_ress_c)))
                max_t_all = max(max_t_all, float(jnp.max(t_ress_c)))
                q_cur_batch = qs_c[:, -1, :]
                break
            # Exact safety trigger: widen skin and replay the exact same chunk with identical keys
            n_replays += 1
            cur_skin = max(2.0 * cur_skin, 2.5 * max_excursion)

        rem -= n_step
        chunk_idx += 1

    all_qs = jnp.concatenate(samples_chunks, axis=1)
    all_accs = jnp.concatenate(accs_chunks, axis=1)
    return VerletCHMCStats(
        samples=all_qs,
        accept_rate=jnp.mean(all_accs),
        max_constraint_residual=jnp.array(max_c_all, dtype=dtype),
        max_tangent_residual=jnp.array(max_t_all, dtype=dtype),
        n_chunks=chunk_idx,
        n_replays=n_replays,
        mean_active_vf=float(np.mean(active_vf_counts)),
        mean_active_ee=float(np.mean(active_ee_counts)),
        skin=cur_skin,
    )


def replica_exchange_sweep(
    qs: jnp.ndarray,
    us: jnp.ndarray,
    labels: jnp.ndarray,
    betas: jnp.ndarray,
    parity: int | jnp.ndarray,
    key: jax.Array,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Perform one vectorized disjoint-pair replica-exchange Metropolis sweep.

    Attempts simultaneous swaps on ``(0, 1), (2, 3), ...`` when ``parity == 0`` and
    ``(1, 2), (3, 4), ...`` when ``parity == 1``. Because all replicas share the same
    constraint manifold M and Hausdorff measure, the exact acceptance probability is
    ``min(1, exp((beta_k - beta_{k+1}) * (U_k - U_{k+1})))``.

    Returns:
        ``(qs_new, us_new, labels_new, accepted, attempted)`` where ``accepted`` and
        ``attempted`` have shape ``(n_replicas - 1,)`` indicating swaps per adjacent pair.
    """
    n_replicas = qs.shape[0]
    dtype = qs.dtype
    if n_replicas < 2:
        empty = jnp.zeros((0,), dtype=dtype)
        return qs, us, labels, empty, empty

    even_left = np.arange(0, n_replicas - 1, 2, dtype=np.int32)
    odd_left = np.arange(1, n_replicas - 1, 2, dtype=np.int32)

    def _apply_pairs(left_np: np.ndarray):
        accepted = jnp.zeros((n_replicas - 1,), dtype=dtype)
        attempted = jnp.zeros((n_replicas - 1,), dtype=dtype)
        if left_np.size == 0:
            return qs, us, labels, accepted, attempted

        left = jnp.asarray(left_np)
        right = left + 1
        log_alpha = (betas[left] - betas[right]) * (us[left] - us[right])
        log_u = jnp.log(jax.random.uniform(key, shape=(left_np.size,), dtype=dtype))
        swap = jnp.isfinite(log_alpha) & (log_u < log_alpha)

        q_l, q_r = qs[left], qs[right]
        qs_new = qs.at[left].set(jnp.where(swap[:, None], q_r, q_l))
        qs_new = qs_new.at[right].set(jnp.where(swap[:, None], q_l, q_r))

        u_l, u_r = us[left], us[right]
        us_new = us.at[left].set(jnp.where(swap, u_r, u_l))
        us_new = us_new.at[right].set(jnp.where(swap, u_l, u_r))

        l_l, l_r = labels[left], labels[right]
        labels_new = labels.at[left].set(jnp.where(swap, l_r, l_l))
        labels_new = labels_new.at[right].set(jnp.where(swap, l_l, l_r))

        accepted = accepted.at[left].set(swap.astype(dtype))
        attempted = attempted.at[left].set(jnp.ones((left_np.size,), dtype=dtype))
        return qs_new, us_new, labels_new, accepted, attempted

    return jax.lax.cond(
        (parity % 2) == 0,
        lambda: _apply_pairs(even_left),
        lambda: _apply_pairs(odd_left),
    )


def count_round_trips(replica_labels: np.ndarray | jnp.ndarray) -> np.ndarray:
    """Count completed extreme-to-extreme-and-back round trips per walker.

    Args:
        replica_labels: Array of shape ``(n_rounds, n_replicas)`` or
            ``(n_chains, n_rounds, n_replicas)`` recording which walker ID sits at
            each temperature slot.

    Returns:
        Integer array of completed round trips per walker, shape ``(n_replicas,)`` or
        ``(n_chains, n_replicas)``.
    """
    arr = np.asarray(replica_labels, dtype=np.int64)
    squeeze = arr.ndim == 2
    if squeeze:
        arr = arr[None, :, :]
    if arr.ndim != 3:
        raise ValueError(f"replica_labels must have 2 or 3 dims, got shape {arr.shape}.")

    n_chains, n_rounds, n_replicas = arr.shape
    trips = np.zeros((n_chains, n_replicas), dtype=np.int64)
    if n_replicas < 2 or n_rounds == 0:
        return trips[0] if squeeze else trips

    # Invert permutation: slot[c, t, w] is the temperature index of walker w at round t.
    slots = np.argsort(arr, axis=-1)
    top = n_replicas - 1
    for c in range(n_chains):
        for w in range(n_replicas):
            origin = 0
            reached_opp = False
            for s in slots[c, :, w]:
                if origin == 0:
                    if s == 0:
                        origin = -1
                    elif s == top:
                        origin = 1
                elif not reached_opp:
                    if (origin == -1 and s == top) or (origin == 1 and s == 0):
                        reached_opp = True
                else:
                    if (origin == -1 and s == 0) or (origin == 1 and s == top):
                        trips[c, w] += 1
                        reached_opp = False
    return trips[0] if squeeze else trips


def run_parallel_tempering_chmc(
    q_init: jnp.ndarray,
    potential_fn: Callable[[jnp.ndarray], jnp.ndarray],
    constraint_fn: Callable[[jnp.ndarray], jnp.ndarray],
    betas: jnp.ndarray | np.ndarray,
    key: jax.Array,
    n_rounds: int = 200,
    n_chains: int = 8,
    step_size: float | jnp.ndarray | np.ndarray = 0.05,
    n_leapfrog: int = 8,
    chmc_steps_per_swap: int = 1,
    swap_scheme: Literal["deo", "seo"] = "deo",
    newton_iters: int = 12,
    tol: float = 1e-9,
    rev_tol: float = 1e-5,
    reg: float = 1e-12,
    step_jitter: float = 0.0,
) -> ParallelTemperingStats:
    """Run ``n_chains`` independent multi-temperature parallel-tempering RATTLE CHMC ensembles.

    Each round runs ``chmc_steps_per_swap`` reversible RATTLE-CHMC MH steps across all
    ``n_replicas`` temperatures in parallel via ``jax.vmap``, followed by one disjoint-pair
    replica-exchange sweep across adjacent temperatures.

    Args:
        q_init: Initial configuration(s) on M, shape ``(D,)``, ``(n_replicas, D)``, or
            ``(n_chains, n_replicas, D)``.
        potential_fn: Unscaled potential energy ``U(q)``.
        constraint_fn: Holonomic constraint vector ``c(q) = 0``.
        betas: 1D inverse-temperature ladder of length ``n_replicas`` (finite, ``>= 0``).
        key: JAX PRNGKey.
        n_rounds: Number of (CHMC + swap sweep) rounds per ensemble.
        n_chains: Number of independent parallel-tempering ensembles.
        step_size: Scalar RATTLE step size or 1D array of shape ``(n_replicas,)``.
        n_leapfrog: Number of RATTLE steps per CHMC proposal.
        chmc_steps_per_swap: Number of CHMC MH transitions per replica per round (>= 1).
        swap_scheme: ``"deo"`` (deterministic alternating even-odd, Syed et al. 2022) for
            non-reversible ballistic mixing, or ``"seo"`` (stochastic even-odd) for strict
            single-sweep detailed balance.
        newton_iters: Max SHAKE Newton iterations per RATTLE step.
        tol: SHAKE constraint convergence tolerance.
        rev_tol: Forward-backward reversibility tolerance on position and momentum.
        reg: Tikhonov regularization for Jacobian Gram solves.
    """
    if n_rounds < 1:
        raise ValueError(f"n_rounds ({n_rounds}) must be >= 1.")
    if n_chains < 1:
        raise ValueError(f"n_chains ({n_chains}) must be >= 1.")
    if chmc_steps_per_swap < 1:
        raise ValueError(f"chmc_steps_per_swap ({chmc_steps_per_swap}) must be >= 1.")
    if swap_scheme not in ("deo", "seo"):
        raise ValueError(f"swap_scheme must be 'deo' or 'seo', got {swap_scheme!r}.")
    if not (0.0 <= step_jitter < 1.0):
        raise ValueError(f"step_jitter ({step_jitter}) must be in [0, 1).")

    dtype = q_init.dtype
    betas_arr = jnp.asarray(betas, dtype=dtype)
    if betas_arr.ndim != 1 or betas_arr.shape[0] < 1:
        raise ValueError(f"betas must be a non-empty 1D array, got shape {betas_arr.shape}.")
    if bool(jnp.any(betas_arr < 0.0)) or not bool(jnp.all(jnp.isfinite(betas_arr))):
        raise ValueError("betas must contain finite non-negative values.")
    n_replicas = int(betas_arr.shape[0])

    dt_arr = jnp.asarray(step_size, dtype=dtype)
    if dt_arr.ndim == 0:
        dt_arr = jnp.full((n_replicas,), dt_arr, dtype=dtype)
    elif dt_arr.shape != (n_replicas,):
        raise ValueError(
            f"step_size must be a scalar or shape ({n_replicas},), got {dt_arr.shape}."
        )

    if q_init.ndim == 1:
        q0_batch = jnp.broadcast_to(q_init[None, None, :], (n_chains, n_replicas, q_init.shape[0]))
    elif q_init.ndim == 2 and q_init.shape[0] == n_replicas:
        q0_batch = jnp.broadcast_to(q_init[None, :, :], (n_chains, n_replicas, q_init.shape[1]))
    elif q_init.ndim == 3 and q_init.shape[:2] == (n_chains, n_replicas):
        q0_batch = q_init
    else:
        raise ValueError(
            f"q_init must have shape (D,), ({n_replicas}, D), or "
            f"({n_chains}, {n_replicas}, D), got {q_init.shape}."
        )

    vg_fn = jax.value_and_grad(potential_fn)
    jac_c = jax.jacrev(constraint_fn)
    vmap_vg = jax.vmap(vg_fn)
    vmap_jac = jax.vmap(jac_c)
    vmap_cho = jax.vmap(lambda J: _cho_factor_gram(J, reg=reg))
    vmap_cres = jax.vmap(lambda q: jnp.max(jnp.abs(constraint_fn(q))))

    def _one_replica_step(q_cur, u_cur, g_cur, J_cur, L_cur, c_cur, beta, dt, r_key):
        return _chmc_step_cached(
            q_cur, u_cur, g_cur, J_cur, L_cur, c_cur, beta, dt, r_key,
            vg_fn, jac_c, constraint_fn, n_leapfrog, newton_iters, tol, rev_tol, reg,
            step_jitter=step_jitter,
        )

    vmap_chmc = jax.vmap(_one_replica_step, in_axes=(0, 0, 0, 0, 0, 0, 0, 0, 0))

    def single_ensemble(ens_key: jax.Array, q0: jnp.ndarray):
        u0, g0 = vmap_vg(q0)
        J0 = vmap_jac(q0)
        L0 = vmap_cho(J0)
        c0 = vmap_cres(q0)
        labels0 = jnp.arange(n_replicas, dtype=jnp.int32)

        def round_body(carry, inputs):
            qs, us, gs, Js, Ls, cs, labels = carry
            round_idx, round_key = inputs
            k_chmc, k_swap, k_par = jax.random.split(round_key, 3)

            def inner_step(inner_carry, inner_key):
                q_in, u_in, g_in, J_in, L_in, c_in = inner_carry
                r_keys = jax.random.split(inner_key, n_replicas)
                q_out, u_out, g_out, J_out, L_out, acc, c_res, t_res = vmap_chmc(
                    q_in, u_in, g_in, J_in, L_in, c_in, betas_arr, dt_arr, r_keys
                )
                return (q_out, u_out, g_out, J_out, L_out, c_res), (acc, c_res, t_res)

            inner_keys = jax.random.split(k_chmc, chmc_steps_per_swap)
            (qs, us, gs, Js, Ls, cs), (accs, c_ress, t_ress) = jax.lax.scan(
                inner_step, (qs, us, gs, Js, Ls, cs), inner_keys
            )
            acc_mean = jnp.mean(accs, axis=0)
            c_max = jnp.max(c_ress)
            t_max = jnp.max(t_ress)

            if swap_scheme == "deo":
                parity = round_idx % 2
            else:
                parity = jax.random.randint(k_par, shape=(), minval=0, maxval=2)

            qs_new, us_new, labels_new, sw_acc, sw_att = replica_exchange_sweep(
                qs, us, labels, betas_arr, parity, k_swap
            )
            # Reindex cached (gs, Js, Ls, cs) whenever adjacent pairs swapped (no recomputation).
            if n_replicas >= 2:
                swapped = sw_acc > 0.5
                perm = jnp.arange(n_replicas, dtype=jnp.int32)
                perm = jnp.where(
                    jnp.concatenate([swapped, jnp.array([False])]),
                    perm + 1,
                    jnp.where(jnp.concatenate([jnp.array([False]), swapped]), perm - 1, perm),
                )
                gs_new, Js_new, Ls_new, cs_new = gs[perm], Js[perm], Ls[perm], cs[perm]
            else:
                gs_new, Js_new, Ls_new, cs_new = gs, Js, Ls, cs
            return (qs_new, us_new, gs_new, Js_new, Ls_new, cs_new, labels_new), (
                qs_new, us_new, labels_new, acc_mean, sw_acc, sw_att, c_max, t_max
            )

        round_keys = jax.random.split(ens_key, n_rounds)
        round_indices = jnp.arange(n_rounds, dtype=jnp.int32)
        _, outputs = jax.lax.scan(
            round_body, (q0, u0, g0, J0, L0, c0, labels0), (round_indices, round_keys)
        )
        return outputs

    ens_keys = jax.random.split(key, n_chains)
    qs, us, labels, accs, sw_accs, sw_atts, c_maxs, t_maxs = jax.jit(jax.vmap(single_ensemble))(
        ens_keys, q0_batch
    )

    replica_accept_rates = jnp.mean(accs, axis=(0, 1))
    if n_replicas > 1:
        total_att = jnp.sum(sw_atts, axis=(0, 1))
        total_acc = jnp.sum(sw_accs, axis=(0, 1))
        swap_accept_rates = total_acc / jnp.maximum(total_att, 1.0)
    else:
        swap_accept_rates = jnp.zeros((0,), dtype=dtype)

    return ParallelTemperingStats(
        samples=qs,
        energies=us,
        betas=betas_arr,
        replica_accept_rates=replica_accept_rates,
        swap_accept_rates=swap_accept_rates,
        replica_labels=labels,
        max_constraint_residual=jnp.max(c_maxs),
        max_tangent_residual=jnp.max(t_maxs),
    )


def run_random_walk_mcmc(
    q_init: jnp.ndarray,
    penalized_potential_fn: Callable[[jnp.ndarray], jnp.ndarray],
    key: jax.Array,
    n_samples: int = 200,
    n_chains: int = 16,
    proposal_std: float = 0.02,
    beta: float = 1.0,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Ambient isotropic random-walk Metropolis-Hastings baseline (with soft penalty)."""

    def single_chain(chain_key: jax.Array, q0: jnp.ndarray):
        def rw_step(q_cur, step_key):
            k_prop, k_acc = jax.random.split(step_key)
            q_prop = q_cur + proposal_std * jax.random.normal(
                k_prop, shape=q_cur.shape, dtype=q_cur.dtype
            )
            dU = beta * (penalized_potential_fn(q_prop) - penalized_potential_fn(q_cur))
            log_u = jnp.log(jax.random.uniform(k_acc, dtype=q_cur.dtype))
            accept = jnp.isfinite(dU) & (log_u < -dU)
            q_next = jnp.where(accept, q_prop, q_cur)
            return q_next, (q_next, accept.astype(q_cur.dtype))

        step_keys = jax.random.split(chain_key, n_samples)
        _, (qs, accs) = jax.lax.scan(rw_step, q0, step_keys)
        return qs, accs

    chain_keys = jax.random.split(key, n_chains)
    q0_batch = jnp.broadcast_to(q_init[None, :], (n_chains,) + q_init.shape)
    qs, accs = jax.jit(jax.vmap(single_chain))(chain_keys, q0_batch)
    return qs, jnp.mean(accs)

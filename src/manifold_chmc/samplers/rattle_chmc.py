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


def _project_with_jacobian(p: jnp.ndarray, J: jnp.ndarray, reg: float = 1e-12) -> jnp.ndarray:
    """Orthogonally project momentum p onto ker(J) using SPD Cholesky factorization."""
    gram = J @ J.T + reg * jnp.eye(J.shape[0], dtype=p.dtype)
    cho = jax.scipy.linalg.cho_factor(gram, lower=True)
    return p - J.T @ jax.scipy.linalg.cho_solve(cho, J @ p)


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
    beta: float | jnp.ndarray,
    vg_fn: Callable[[jnp.ndarray], Tuple[jnp.ndarray, jnp.ndarray]],
    jac_c: Callable[[jnp.ndarray], jnp.ndarray],
    constraint_fn: Callable[[jnp.ndarray], jnp.ndarray],
    step_size: float | jnp.ndarray,
    newton_iters: int,
    tol: float | jnp.ndarray,
    reg: float,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Internal First-Same-As-Last (FSAL) RATTLE step reusing (F0, J0) and returning (u1, g1, J1, c_res)."""
    m = J0.shape[0]
    eye_m = jnp.eye(m, dtype=q.dtype)

    p_half_free = p + 0.5 * step_size * F0
    q_trial0 = q + step_size * p_half_free

    lam0 = jnp.zeros(m, dtype=q.dtype)
    c_val0 = constraint_fn(q_trial0)
    c_res0 = jnp.max(jnp.abs(c_val0))
    stop_tol = jnp.maximum(tol * 1e-2, 1e-14)

    def cond_fn(state):
        it, _lam, _q_cur, _c_val, c_res = state
        return (it < newton_iters) & (c_res >= stop_tol) & jnp.isfinite(c_res)

    def body_fn(state):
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
        cond_fn, body_fn, (jnp.array(0, dtype=jnp.int32), lam0, q_trial0, c_val0, c_res0)
    )
    converged = (c_res < tol) & jnp.all(jnp.isfinite(q_next))

    p_half = p_half_free - J0.T @ lam_final

    u_next, g_next = vg_fn(q_next)
    F1 = -beta * g_next
    p_free = p_half + 0.5 * step_size * F1
    J1 = jac_c(q_next)
    p_next = _project_with_jacobian(p_free, J1, reg=reg)
    return q_next, p_next, u_next, g_next, J1, c_res, converged


def _rattle_trajectory_fsal(
    q0: jnp.ndarray,
    p0: jnp.ndarray,
    u0: jnp.ndarray,
    g0: jnp.ndarray,
    J0: jnp.ndarray,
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
    """Integrate n_steps of RATTLE on T*M with FSAL reuse of potential gradient and Jacobian."""

    def body(_, carry):
        q, p, _u, g, J, _cr, ok = carry
        q_n, p_n, u_n, g_n, J_n, cr_n, step_ok = _rattle_step_fsal(
            q, p, -beta * g, J, beta, vg_fn, jac_c, constraint_fn, step_size, newton_iters, tol, reg
        )
        return (q_n, p_n, u_n, g_n, J_n, cr_n, ok & step_ok)

    return jax.lax.fori_loop(0, n_steps, body, (q0, p0, u0, g0, J0, c_res0, jnp.array(True)))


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
    q_next, p_next, _, _, _, _, converged = _rattle_step_fsal(
        q, p, -g0, J0, 1.0, vg_fn, jac_c, constraint_fn, step_size, newton_iters, tol, reg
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
    c_res0 = jnp.max(jnp.abs(constraint_fn(q0)))
    q_f, p_f, _, _, _, _, ok = _rattle_trajectory_fsal(
        q0, p0, u0, g0, J0, c_res0, 1.0, vg_fn, jac_c, constraint_fn, step_size, n_steps, newton_iters, tol, reg
    )
    return q_f, p_f, ok


def _chmc_step_cached(
    q_cur: jnp.ndarray,
    u_cur: jnp.ndarray,
    g_cur: jnp.ndarray,
    J_cur: jnp.ndarray,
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
):
    """Execute one reversible RATTLE-CHMC MH step reusing cached (u, grad U, J, c_res)."""
    k_mom, k_acc = jax.random.split(step_key)
    p_raw = jax.random.normal(k_mom, shape=q_cur.shape, dtype=q_cur.dtype)
    p_cur = _project_with_jacobian(p_raw, J_cur, reg=reg)

    H0 = beta * u_cur + 0.5 * jnp.sum(p_cur * p_cur)
    q_prop, p_prop, u_prop, g_prop, J_prop, c_res_prop, ok_fwd = _rattle_trajectory_fsal(
        q_cur, p_cur, u_cur, g_cur, J_cur, c_res_cur,
        beta, vg_fn, jac_c, constraint_fn, step_size, n_leapfrog, newton_iters, tol, reg,
    )
    q_back, p_back, _, _, _, _, ok_rev = _rattle_trajectory_fsal(
        q_prop, -p_prop, u_prop, g_prop, J_prop, c_res_prop,
        beta, vg_fn, jac_c, constraint_fn, step_size, n_leapfrog, newton_iters, tol, reg,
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
    c_res = jnp.where(accept, c_res_prop, c_res_cur)
    p_check = jnp.where(accept, p_prop, p_cur)
    t_res = jnp.max(jnp.abs(J_next @ p_check))
    return q_next, u_next, g_next, J_next, accept.astype(q_cur.dtype), c_res, t_res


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
    c_res_cur = jnp.max(jnp.abs(constraint_fn(q_cur)))
    q_next, u_next, _, _, acc, c_res, t_res = _chmc_step_cached(
        q_cur, u_cur, g_cur, J_cur, c_res_cur, beta, step_size, step_key,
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
) -> CHMCStats:
    """Run n_chains parallel RATTLE CHMC chains via jax.vmap + jax.jit."""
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
        c0 = jnp.max(jnp.abs(constraint_fn(q0)))

        def mh_step(carry, step_key):
            q_cur, u_cur, g_cur, J_cur, c_cur = carry
            q_next, u_next, g_next, J_next, acc, c_res, t_res = _chmc_step_cached(
                q_cur, u_cur, g_cur, J_cur, c_cur, beta_val, dt_val, step_key,
                vg_fn, jac_c, constraint_fn, n_leapfrog, newton_iters, tol, rev_tol, reg,
            )
            return (q_next, u_next, g_next, J_next, c_res), (q_next, acc, c_res, t_res)

        step_keys = jax.random.split(chain_key, n_samples)
        _, (qs, accs, c_ress, t_ress) = jax.lax.scan(mh_step, (q0, u0, g0, J0, c0), step_keys)
        return qs, accs, c_ress, t_ress

    chain_keys = jax.random.split(key, n_chains)
    qs, accs, c_ress, t_ress = jax.jit(jax.vmap(single_chain))(chain_keys, q0_batch)

    return CHMCStats(
        samples=qs,
        accept_rate=jnp.mean(accs),
        max_constraint_residual=jnp.max(c_ress),
        max_tangent_residual=jnp.max(t_ress),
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
    vmap_cres = jax.vmap(lambda q: jnp.max(jnp.abs(constraint_fn(q))))

    def _one_replica_step(q_cur, u_cur, g_cur, J_cur, c_cur, beta, dt, r_key):
        return _chmc_step_cached(
            q_cur, u_cur, g_cur, J_cur, c_cur, beta, dt, r_key,
            vg_fn, jac_c, constraint_fn, n_leapfrog, newton_iters, tol, rev_tol, reg,
        )

    vmap_chmc = jax.vmap(_one_replica_step, in_axes=(0, 0, 0, 0, 0, 0, 0, 0))

    def single_ensemble(ens_key: jax.Array, q0: jnp.ndarray):
        u0, g0 = vmap_vg(q0)
        J0 = vmap_jac(q0)
        c0 = vmap_cres(q0)
        labels0 = jnp.arange(n_replicas, dtype=jnp.int32)

        def round_body(carry, inputs):
            qs, us, gs, Js, cs, labels = carry
            round_idx, round_key = inputs
            k_chmc, k_swap, k_par = jax.random.split(round_key, 3)

            def inner_step(inner_carry, inner_key):
                q_in, u_in, g_in, J_in, c_in = inner_carry
                r_keys = jax.random.split(inner_key, n_replicas)
                q_out, u_out, g_out, J_out, acc, c_res, t_res = vmap_chmc(
                    q_in, u_in, g_in, J_in, c_in, betas_arr, dt_arr, r_keys
                )
                return (q_out, u_out, g_out, J_out, c_res), (acc, c_res, t_res)

            inner_keys = jax.random.split(k_chmc, chmc_steps_per_swap)
            (qs, us, gs, Js, cs), (accs, c_ress, t_ress) = jax.lax.scan(
                inner_step, (qs, us, gs, Js, cs), inner_keys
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
            # Reindex cached (gs, Js, cs) whenever adjacent pairs swapped (no recomputation).
            if n_replicas >= 2:
                swapped = sw_acc > 0.5
                perm = jnp.arange(n_replicas, dtype=jnp.int32)
                perm = jnp.where(
                    jnp.concatenate([swapped, jnp.array([False])]),
                    perm + 1,
                    jnp.where(jnp.concatenate([jnp.array([False]), swapped]), perm - 1, perm),
                )
                gs_new, Js_new, cs_new = gs[perm], Js[perm], cs[perm]
            else:
                gs_new, Js_new, cs_new = gs, Js, cs
            return (qs_new, us_new, gs_new, Js_new, cs_new, labels_new), (
                qs_new, us_new, labels_new, acc_mean, sw_acc, sw_att, c_max, t_max
            )

        round_keys = jax.random.split(ens_key, n_rounds)
        round_indices = jnp.arange(n_rounds, dtype=jnp.int32)
        _, outputs = jax.lax.scan(
            round_body, (q0, u0, g0, J0, c0, labels0), (round_indices, round_keys)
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

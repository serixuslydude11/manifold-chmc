"""Baseline samplers and gradient-based optimizers for manifold-chmc benchmarks.

Provides ambient (unconstrained) baselines operating on the quadratic-penalty potential
``U_pen(q) = U(q) + 0.5 * penalty_k * ||c(q)||_2^2``:
- Isotropic random-walk Metropolis-Hastings (with optional Roberts-Gelman-Gilks step tuning).
- Multi-start Adam in pure JAX (no external optimizer dependency).
- Multi-start L-BFGS-B via SciPy backed by JIT-compiled ``jax.value_and_grad``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Tuple

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize


@dataclass(frozen=True)
class RandomWalkStats:
    """Outputs and diagnostics from ambient isotropic random-walk MCMC."""

    samples: jnp.ndarray
    energies: jnp.ndarray
    accept_rate: jnp.ndarray
    max_constraint_residual: jnp.ndarray
    proposal_std: float
    penalty_k: float


@dataclass(frozen=True)
class OptimizationStats:
    """Outputs and diagnostics from multi-start penalized gradient-based optimization."""

    final_samples: np.ndarray
    final_energies: np.ndarray
    final_penalized_energies: np.ndarray
    max_constraint_residual: float
    n_converged: int
    n_evals: int
    init_std: float
    penalty_k: float


def make_penalized_potential(
    potential_fn: Callable[[jnp.ndarray], jnp.ndarray],
    constraint_fn: Callable[[jnp.ndarray], jnp.ndarray],
    penalty_k: float = 1e4,
) -> Callable[[jnp.ndarray], jnp.ndarray]:
    """Build quadratic-penalty ambient potential ``U(q) + 0.5 * penalty_k * ||c(q)||^2``."""
    if penalty_k < 0.0:
        raise ValueError(f"penalty_k ({penalty_k}) must be >= 0.")

    def penalized(q: jnp.ndarray) -> jnp.ndarray:
        c = constraint_fn(q)
        return potential_fn(q) + 0.5 * penalty_k * jnp.sum(c * c)

    return penalized


def _prepare_batch_init(q_init: jnp.ndarray, n_batch: int) -> jnp.ndarray:
    if q_init.ndim == 1:
        return jnp.broadcast_to(q_init[None, :], (n_batch, q_init.shape[0]))
    if q_init.ndim == 2 and q_init.shape[0] == n_batch:
        return q_init
    raise ValueError(f"q_init must have shape (D,) or ({n_batch}, D), got {q_init.shape}.")


def run_random_walk_baseline(
    q_init: jnp.ndarray,
    potential_fn: Callable[[jnp.ndarray], jnp.ndarray],
    constraint_fn: Callable[[jnp.ndarray], jnp.ndarray],
    key: jax.Array,
    n_samples: int = 200,
    n_chains: int = 16,
    proposal_std: float = 0.01,
    penalty_k: float = 1e4,
    beta: float = 1.0,
) -> RandomWalkStats:
    """Run ``n_chains`` parallel ambient isotropic RW-MCMC chains on the penalized potential."""
    if n_samples < 1:
        raise ValueError(f"n_samples ({n_samples}) must be >= 1.")
    if n_chains < 1:
        raise ValueError(f"n_chains ({n_chains}) must be >= 1.")
    if proposal_std <= 0.0:
        raise ValueError(f"proposal_std ({proposal_std}) must be > 0.")

    if penalty_k < 0.0:
        raise ValueError(f"penalty_k ({penalty_k}) must be >= 0.")

    q0_batch = _prepare_batch_init(q_init, n_chains)
    dtype = q_init.dtype

    def single_chain(chain_key: jax.Array, q0: jnp.ndarray):
        u0 = potential_fn(q0)
        c0 = constraint_fn(q0)
        up0 = u0 + 0.5 * penalty_k * jnp.sum(c0 * c0)
        c_max0 = jnp.max(jnp.abs(c0))

        def rw_step(carry, step_key):
            q_cur, u_cur, up_cur, c_max_cur = carry
            k_prop, k_acc = jax.random.split(step_key)
            q_prop = q_cur + proposal_std * jax.random.normal(k_prop, shape=q_cur.shape, dtype=dtype)
            u_prop = potential_fn(q_prop)
            c_prop = constraint_fn(q_prop)
            up_prop = u_prop + 0.5 * penalty_k * jnp.sum(c_prop * c_prop)
            dU = beta * (up_prop - up_cur)
            log_u = jnp.log(jax.random.uniform(k_acc, dtype=dtype))
            accept = jnp.isfinite(dU) & jnp.isfinite(u_prop) & (log_u < -dU)

            q_next = jnp.where(accept, q_prop, q_cur)
            u_next = jnp.where(accept, u_prop, u_cur)
            up_next = jnp.where(accept, up_prop, up_cur)
            c_max_next = jnp.where(accept, jnp.max(jnp.abs(c_prop)), c_max_cur)
            return (q_next, u_next, up_next, c_max_next), (q_next, u_next, accept.astype(dtype), c_max_next)

        step_keys = jax.random.split(chain_key, n_samples)
        _, (qs, us, accs, c_ress) = jax.lax.scan(rw_step, (q0, u0, up0, c_max0), step_keys)
        return qs, us, accs, c_ress

    chain_keys = jax.random.split(key, n_chains)
    qs, us, accs, c_ress = jax.jit(jax.vmap(single_chain))(chain_keys, q0_batch)
    return RandomWalkStats(
        samples=qs,
        energies=us,
        accept_rate=jnp.mean(accs),
        max_constraint_residual=jnp.max(c_ress),
        proposal_std=float(proposal_std),
        penalty_k=float(penalty_k),
    )


def tune_random_walk_std(
    q_init: jnp.ndarray,
    potential_fn: Callable[[jnp.ndarray], jnp.ndarray],
    constraint_fn: Callable[[jnp.ndarray], jnp.ndarray],
    key: jax.Array,
    penalty_k: float = 1e4,
    beta: float = 1.0,
    target_accept: float = 0.234,
    n_pilot_steps: int = 80,
    n_pilot_chains: int = 8,
    n_rounds: int = 8,
    initial_std: float | None = None,
) -> float:
    """Adapt isotropic RW-MCMC proposal std via Robbins-Monro log-scale pilot tuning.

    Targets the Roberts-Gelman-Gilks optimal acceptance rate (default ``0.234``) so
    benchmark comparisons against RW-MCMC are fairly tuned rather than arbitrary.
    """
    dim = int(q_init.shape[-1])
    if initial_std is None:
        scale = max(float(beta) * max(float(penalty_k), 1.0), 1.0)
        std = 2.38 / np.sqrt(scale * max(dim, 1))
    else:
        std = float(initial_std)

    q0 = q_init if q_init.ndim == 1 else q_init[0]
    pen_fn = make_penalized_potential(potential_fn, constraint_fn, penalty_k=penalty_k)
    dtype = q0.dtype

    @jax.jit
    def pilot_accept(prop_std: jnp.ndarray, pilot_key: jax.Array) -> jnp.ndarray:
        def one_chain(ck):
            up0 = pen_fn(q0)

            def body(carry, sk):
                qc, upc = carry
                kp, ka = jax.random.split(sk)
                qp = qc + prop_std * jax.random.normal(kp, shape=qc.shape, dtype=dtype)
                upp = pen_fn(qp)
                dU = beta * (upp - upc)
                acc = jnp.isfinite(dU) & (jnp.log(jax.random.uniform(ka, dtype=dtype)) < -dU)
                return (jnp.where(acc, qp, qc), jnp.where(acc, upp, upc)), acc.astype(dtype)

            _, accs = jax.lax.scan(body, (q0, up0), jax.random.split(ck, n_pilot_steps))
            return jnp.mean(accs)

        return jnp.mean(jax.vmap(one_chain)(jax.random.split(pilot_key, n_pilot_chains)))

    log_std = float(np.log(max(std, 1e-10)))
    keys = jax.random.split(key, n_rounds)
    for r in range(n_rounds):
        acc = float(pilot_accept(jnp.asarray(np.exp(log_std), dtype=dtype), keys[r]))
        gain = 1.6 / (1.0 + 0.35 * r)
        log_std += gain * (acc - target_accept)
        log_std = float(np.clip(log_std, np.log(1e-10), np.log(2.0)))
    return float(np.exp(log_std))


def run_adam_baseline(
    q_init: jnp.ndarray,
    potential_fn: Callable[[jnp.ndarray], jnp.ndarray],
    constraint_fn: Callable[[jnp.ndarray], jnp.ndarray],
    key: jax.Array,
    n_restarts: int = 16,
    n_steps: int = 500,
    lr: float = 1e-2,
    init_std: float = 0.05,
    penalty_k: float = 1e4,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    grad_tol: float = 1e-4,
) -> OptimizationStats:
    """Run ``n_restarts`` parallel pure-JAX Adam optimizations on the penalized potential."""
    if n_restarts < 1 or n_steps < 1:
        raise ValueError("n_restarts and n_steps must be >= 1.")
    if lr <= 0.0:
        raise ValueError(f"lr ({lr}) must be > 0.")

    dtype = q_init.dtype
    base = q_init if q_init.ndim == 1 else q_init[0]
    noise = init_std * jax.random.normal(key, shape=(n_restarts, base.shape[0]), dtype=dtype)
    q0_batch = base[None, :] + noise

    pen_fn = make_penalized_potential(potential_fn, constraint_fn, penalty_k=penalty_k)
    val_and_grad = jax.value_and_grad(pen_fn)

    def single_run(q0: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
        m0 = jnp.zeros_like(q0)
        v0 = jnp.zeros_like(q0)

        def step_body(carry, step_idx):
            q, m, v = carry
            _, g = val_and_grad(q)
            finite = jnp.all(jnp.isfinite(g))
            g_safe = jnp.where(finite, g, 0.0)
            m_new = beta1 * m + (1.0 - beta1) * g_safe
            v_new = beta2 * v + (1.0 - beta2) * (g_safe * g_safe)
            t = step_idx + 1
            m_hat = m_new / (1.0 - beta1**t)
            v_hat = v_new / (1.0 - beta2**t)
            q_new = q - lr * m_hat / (jnp.sqrt(v_hat) + eps)
            q_out = jnp.where(finite & jnp.all(jnp.isfinite(q_new)), q_new, q)
            return (q_out, m_new, v_new), None

        (qf, _, _), _ = jax.lax.scan(step_body, (q0, m0, v0), jnp.arange(n_steps, dtype=jnp.int32))
        _, gf = val_and_grad(qf)
        return qf, jnp.max(jnp.abs(gf))

    final_q, final_gnorm = jax.jit(jax.vmap(single_run))(q0_batch)
    final_u = jax.jit(jax.vmap(potential_fn))(final_q)
    final_up = jax.jit(jax.vmap(pen_fn))(final_q)
    final_c = jax.jit(jax.vmap(lambda q: jnp.max(jnp.abs(constraint_fn(q)))))(final_q)

    return OptimizationStats(
        final_samples=np.asarray(final_q),
        final_energies=np.asarray(final_u),
        final_penalized_energies=np.asarray(final_up),
        max_constraint_residual=float(jnp.max(final_c)),
        n_converged=int(jnp.sum(final_gnorm < grad_tol)),
        n_evals=int(n_restarts * n_steps),
        init_std=float(init_std),
        penalty_k=float(penalty_k),
    )


def run_lbfgs_baseline(
    q_init: jnp.ndarray,
    potential_fn: Callable[[jnp.ndarray], jnp.ndarray],
    constraint_fn: Callable[[jnp.ndarray], jnp.ndarray],
    key: jax.Array,
    n_restarts: int = 16,
    maxiter: int = 300,
    init_std: float = 0.05,
    penalty_k: float = 1e4,
    gtol: float = 1e-6,
    ftol: float = 1e-12,
) -> OptimizationStats:
    """Run ``n_restarts`` SciPy L-BFGS-B optimizations backed by JIT-compiled JAX gradients."""
    if n_restarts < 1 or maxiter < 1:
        raise ValueError("n_restarts and maxiter must be >= 1.")

    dtype = q_init.dtype
    base = q_init if q_init.ndim == 1 else q_init[0]
    noise = init_std * jax.random.normal(key, shape=(n_restarts, base.shape[0]), dtype=dtype)
    q0_batch = np.asarray(base[None, :] + noise, dtype=np.float64)

    pen_fn = make_penalized_potential(potential_fn, constraint_fn, penalty_k=penalty_k)
    vg_jit = jax.jit(jax.value_and_grad(pen_fn))

    def scipy_obj(x: np.ndarray) -> Tuple[float, np.ndarray]:
        val, grad = vg_jit(jnp.asarray(x, dtype=dtype))
        return float(val), np.asarray(grad, dtype=np.float64)

    # Warm-up compile once
    _ = scipy_obj(q0_batch[0])

    finals = np.zeros_like(q0_batch)
    n_conv = 0
    total_evals = 0
    for i in range(n_restarts):
        res = minimize(
            scipy_obj,
            q0_batch[i],
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": maxiter, "gtol": gtol, "ftol": ftol},
        )
        finals[i] = res.x
        if res.success:
            n_conv += 1
        total_evals += int(getattr(res, "nfev", 0))

    finals_j = jnp.asarray(finals, dtype=dtype)
    final_u = jax.jit(jax.vmap(potential_fn))(finals_j)
    final_up = jax.jit(jax.vmap(pen_fn))(finals_j)
    final_c = jax.jit(jax.vmap(lambda q: jnp.max(jnp.abs(constraint_fn(q)))))(finals_j)

    return OptimizationStats(
        final_samples=finals,
        final_energies=np.asarray(final_u),
        final_penalized_energies=np.asarray(final_up),
        max_constraint_residual=float(jnp.max(final_c)),
        n_converged=n_conv,
        n_evals=total_evals,
        init_std=float(init_std),
        penalty_k=float(penalty_k),
    )


def run_parallel_tempering_rw_baseline(
    q_init: jnp.ndarray,
    potential_fn: Callable[[jnp.ndarray], jnp.ndarray],
    constraint_fn: Callable[[jnp.ndarray], jnp.ndarray],
    betas: jnp.ndarray | np.ndarray,
    key: jax.Array,
    n_rounds: int = 240,
    n_chains: int = 8,
    rw_steps_per_swap: int = 2,
    proposal_stds: jnp.ndarray | np.ndarray | None = None,
    penalty_k: float = 1e4,
    swap_scheme: str = "deo",
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, np.ndarray]:
    """Run parallel-tempered ambient RW-MCMC (DEO/SEO) on the exact same beta ladder as PT-CHMC.

    Provides an apples-to-apples tempered baseline for ambient penalty MCMC: each replica
    runs tuned isotropic RW-MCMC on ``U_pen(q) = U(q) + 0.5 * penalty_k * ||c(q)||_2^2``
    at inverse temperature ``betas[k]`` and performs vectorized replica-exchange swaps
    using ``U_pen`` (preserving exact joint Boltzmann invariance across tempered penalized
    replicas).

    Returns:
        ``(samples, energies_unpen, replica_acc, swap_acc, max_c, replica_labels)`` where
        ``samples`` has shape ``(n_chains, n_rounds, n_replicas, D)``.
    """
    from manifold_chmc.samplers.rattle_chmc import replica_exchange_sweep

    dtype = q_init.dtype
    betas_arr = jnp.asarray(betas, dtype=dtype)
    n_replicas = int(betas_arr.shape[0])
    q0 = q_init if q_init.ndim == 1 else q_init[0]

    if proposal_stds is None:
        tune_keys = jax.random.split(key, n_replicas + 1)
        key = tune_keys[0]
        stds_list = [
            tune_random_walk_std(
                q0, potential_fn, constraint_fn, tune_keys[r + 1],
                penalty_k=penalty_k, beta=float(betas_arr[r]),
            )
            for r in range(n_replicas)
        ]
        stds_arr = jnp.asarray(stds_list, dtype=dtype)
    else:
        stds_arr = jnp.asarray(proposal_stds, dtype=dtype)

    q0_batch = jnp.broadcast_to(q0[None, None, :], (n_chains, n_replicas, q0.shape[0]))

    def eval_state(q):
        u = potential_fn(q)
        c = constraint_fn(q)
        up = u + 0.5 * penalty_k * jnp.sum(c * c)
        return u, up, jnp.max(jnp.abs(c))

    vmap_eval = jax.vmap(eval_state)

    def one_rw(q_cur, u_cur, up_cur, c_cur, beta, std, r_key):
        kp, ka = jax.random.split(r_key)
        q_prop = q_cur + std * jax.random.normal(kp, shape=q_cur.shape, dtype=dtype)
        u_prop, up_prop, c_prop = eval_state(q_prop)
        dU = beta * (up_prop - up_cur)
        acc = jnp.isfinite(dU) & jnp.isfinite(u_prop) & (jnp.log(jax.random.uniform(ka, dtype=dtype)) < -dU)
        return (
            jnp.where(acc, q_prop, q_cur),
            jnp.where(acc, u_prop, u_cur),
            jnp.where(acc, up_prop, up_cur),
            jnp.where(acc, c_prop, c_cur),
            acc.astype(dtype),
        )

    vmap_rw = jax.vmap(one_rw, in_axes=(0, 0, 0, 0, 0, 0, 0))

    def single_ensemble(ens_key, q0_ens):
        u0, up0, c0 = vmap_eval(q0_ens)
        labels0 = jnp.arange(n_replicas, dtype=jnp.int32)

        def round_body(carry, inputs):
            qs, us, ups, cs, labels = carry
            round_idx, round_key = inputs
            k_rw, k_swap, k_par = jax.random.split(round_key, 3)

            def inner_step(ic, ik):
                qi, ui, upi, ci = ic
                rks = jax.random.split(ik, n_replicas)
                qo, uo, upo, co, acc = vmap_rw(qi, ui, upi, ci, betas_arr, stds_arr, rks)
                return (qo, uo, upo, co), (acc, co)

            (qs, us, ups, cs), (accs, c_ress) = jax.lax.scan(
                inner_step, (qs, us, ups, cs), jax.random.split(k_rw, rw_steps_per_swap)
            )
            parity = (round_idx % 2) if swap_scheme == "deo" else jax.random.randint(k_par, (), 0, 2)
            qs_n, ups_n, labels_n, sw_acc, sw_att = replica_exchange_sweep(
                qs, ups, labels, betas_arr, parity, k_swap
            )
            if n_replicas >= 2:
                swapped = sw_acc > 0.5
                perm = jnp.arange(n_replicas, dtype=jnp.int32)
                perm = jnp.where(
                    jnp.concatenate([swapped, jnp.array([False])]),
                    perm + 1,
                    jnp.where(jnp.concatenate([jnp.array([False]), swapped]), perm - 1, perm),
                )
                us_n, cs_n = us[perm], cs[perm]
            else:
                us_n, cs_n = us, cs
            return (qs_n, us_n, ups_n, cs_n, labels_n), (
                qs_n, us_n, labels_n, jnp.mean(accs, axis=0), sw_acc, sw_att, jnp.max(c_ress)
            )

        r_keys = jax.random.split(ens_key, n_rounds)
        r_idx = jnp.arange(n_rounds, dtype=jnp.int32)
        _, outs = jax.lax.scan(round_body, (q0_ens, u0, up0, c0, labels0), (r_idx, r_keys))
        return outs

    ens_keys = jax.random.split(key, n_chains)
    qs, us, labels, accs, sw_accs, sw_atts, c_maxs = jax.jit(jax.vmap(single_ensemble))(ens_keys, q0_batch)
    rep_acc = jnp.mean(accs, axis=(0, 1))
    sw_rate = (
        jnp.sum(sw_accs, axis=(0, 1)) / jnp.maximum(jnp.sum(sw_atts, axis=(0, 1)), 1.0)
        if n_replicas > 1
        else jnp.zeros((0,), dtype=dtype)
    )
    return qs, us, rep_acc, sw_rate, jnp.max(c_maxs), np.asarray(labels)

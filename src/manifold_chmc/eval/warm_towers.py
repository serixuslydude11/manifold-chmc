"""Kresling tower state probabilities at every temperature of the ladder, not only the coldest.

Three estimates per temperature: ``PT-CHMC``, the harmonic (Laplace) formula, and an independent
importance-sampling reference that uses the energy and constraints but not the sampler::

    python -m manifold_chmc.eval.warm_towers run --tower s2 --part 0 --out-dir runs   # parts 0, 1, 2; resumes if stopped
    python -m manifold_chmc.eval.warm_towers reference --tower s2 --out-dir runs
    python -m manifold_chmc.eval.warm_towers merge --out-dir runs --docs-dir docs

Towers are ``s1``, ``s2``, ``asym`` and ``s3``. Temperatures and sampler settings are those of ``tower_reruns``,
but half of the chains start fully deployed and half fully collapsed, with a longer burn-in.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import gammaln
from scipy.stats import f as f_dist

from manifold_chmc.design.inverse import solve_constrained_equilibrium
from manifold_chmc.eval.benchmarks import build_kresling_tower_problem, check_self_intersections, compute_rhat
from manifold_chmc.eval.tower_reruns import ASYM_LADDER, ASYM_TOWER, BETA_COLD, LADDERS
from manifold_chmc.physics import forbid_panel_crossings
from manifold_chmc.samplers.rattle_chmc import make_beta_ladder, run_parallel_tempering_chmc

# (stories, tower options, ladder, temperatures run, rounds, burn-in). The 3-story tower runs only the seven
# warmest of its twelve temperatures; ``tower_reruns`` already covers the coldest one.
TOWERS = {
    "s1": (1, {}, {"n_replicas": 6, "beta_min": 0.15}, 6, 3000, 1000),
    "s2": (2, {}, LADDERS[2], 8, 2000, 500),
    "asym": (2, ASYM_TOWER, ASYM_LADDER, 10, 2000, 500),
    "s3": (3, {}, LADDERS[3], 7, 1000, 250),
}
PARTS, N_CHAINS, SEGMENT, THIN = (0, 1, 2), 8, 500, 50


def _build(tower: str):
    stories, options, ladder, n_run = TOWERS[tower][:4]
    prob, branch_fn, exact, _, _ = build_kresling_tower_problem(n_stories=stories, **options)
    return prob, branch_fn, np.asarray(exact), np.asarray(
        make_beta_ladder(ladder["beta_min"], BETA_COLD, int(ladder["n_replicas"]))
    )[:n_run]


def run_part(tower: str, part: int, out_dir: Path) -> None:
    """Run 8 chains and keep the tower state of every replica at every round.

    Every segment is saved before the next one starts, so a stopped part resumes. Short segments also
    bound the memory, which grows with the number of rounds inside one compiled call.
    """
    prob, branch_fn, exact, betas = _build(tower)
    n_rounds, energy = TOWERS[tower][4], forbid_panel_crossings(prob.potential_fn, prob.contact_pairs)
    f = out_dir / f"{tower}_pt{part}.npz"
    if f.exists():
        st = dict(np.load(f))
    else:
        start = np.where((np.arange(N_CHAINS) % 2 == 0)[:, None, None], exact[0], exact[-1])
        shape = (N_CHAINS, 0, len(betas))
        st = {
            "q": np.broadcast_to(start, (N_CHAINS, len(betas), prob.n_dofs)), "ids": np.zeros(shape, np.int8),
            "q_thin": np.zeros((*shape, prob.n_dofs)), "swap": np.zeros((0, len(betas) - 1)), "max_c": 0.0, "wall": 0.0,
        }
    key = jax.random.PRNGKey(20261227 + 10 * list(TOWERS).index(tower) + part)
    while (done := st["ids"].shape[1]) < n_rounds:
        t0 = time.perf_counter()
        pt = run_parallel_tempering_chmc(
            jnp.asarray(st["q"]), energy, prob.constraint_fn, jnp.asarray(betas), jax.random.fold_in(key, done),
            n_rounds=SEGMENT, n_chains=N_CHAINS, step_size=0.045 / np.sqrt(betas / betas[0]), n_leapfrog=6,
            chmc_steps_per_swap=2, swap_scheme="deo", newton_iters=10, step_jitter=0.15,
        )
        q = np.asarray(pt.samples)
        st = {
            "q": q[:, -1], "ids": np.concatenate([st["ids"], branch_fn(q).reshape(q.shape[:3]).astype(np.int8)], 1),
            "q_thin": np.concatenate([st["q_thin"], q[:, THIN - 1 :: THIN]], 1),
            "swap": np.vstack([st["swap"], np.asarray(pt.swap_accept_rates)]),
            "max_c": max(float(st["max_c"]), float(pt.max_constraint_residual)),
            "wall": float(st["wall"]) + time.perf_counter() - t0,
        }
        tmp = f.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **st)
        tmp.replace(f)
        print(f"{tower} part {part}: {st['ids'].shape[1]}/{n_rounds} rounds, {st['wall']:.0f} s", flush=True)


def _charts(prob, exact):
    """Tangent chart at each equilibrium: ``q = q_k + Z v + N a(v)`` with ``c(q) = 0``."""
    c, jac = prob.constraint_fn, jax.jacrev(prob.constraint_fn)
    energy = forbid_panel_crossings(prob.potential_fn, prob.contact_pairs)
    wells = []
    for q0 in exact:
        eq = solve_constrained_equilibrium(
            jnp.asarray(q0), jnp.zeros(1), lambda q, _: prob.potential_fn(q), lambda q, _: c(q)
        )
        if not eq.converged:
            raise RuntimeError("No constrained equilibrium found.")
        q, lam = eq.q_star, eq.lam_star
        hess = np.asarray(jax.hessian(lambda x, lam=lam: prob.potential_fn(x) + lam @ c(x))(q))
        j = np.asarray(jac(q))
        vt = np.linalg.svd(j)[2]
        nrm, tan = vt[: len(j)].T, vt[len(j) :].T
        wells.append((np.asarray(q), nrm, tan, tan.T @ hess @ tan, float(prob.potential_fn(q))))

    @jax.jit
    def lift(q_k, nrm, tan, v):
        def one(v):
            base = q_k + tan @ v
            a = jax.lax.fori_loop(
                0, 10, lambda _, a: a - jnp.linalg.solve(jac(base + nrm @ a) @ nrm, c(base + nrm @ a)),
                jnp.zeros(nrm.shape[1]),
            )
            q = base + nrm @ a
            slope = -jnp.linalg.solve(jac(q) @ nrm, jac(q) @ tan)
            log_area = 0.5 * jnp.linalg.slogdet(jnp.eye(tan.shape[1]) + slope.T @ slope)[1]
            return energy(q), log_area, jnp.max(jnp.abs(c(q))), q
        return jax.vmap(one)(v)

    return wells, lift


def _batched(lift, well, v, size=4000):
    out = [lift(*map(jnp.asarray, well[:3]), jnp.asarray(v[i : i + size])) for i in range(0, len(v), size)]
    return [np.concatenate([np.asarray(o[k]) for o in out]) for k in range(4)]


def _importance(wells, lift, branch_fn, beta, rng, n, df, inflate):
    """Weight of every state from an adapted multivariate-t proposal around its own well."""
    log_z, rel_se, eff = [], [], []
    for k, well in enumerate(wells):
        d = well[2].shape[1]
        mu, cov = np.zeros(d), np.linalg.inv(beta * well[3])
        for m in (n // 4, n // 4, n):  # two rounds adapt the proposal, the last one is used
            chol = np.linalg.cholesky(cov * inflate)
            t = rng.standard_normal((m, d)) / np.sqrt(rng.chisquare(df, m) / df)[:, None]
            v = mu + t @ chol.T
            log_p = (
                gammaln((df + d) / 2) - gammaln(df / 2) - d / 2 * np.log(df * np.pi)
                - np.log(np.diag(chol)).sum() - (df + d) / 2 * np.log1p((t**2).sum(1) / df)
            )
            u, log_area, res, q = _batched(lift, well, v)
            ok = np.isfinite(u) & np.isfinite(log_area) & (res < 1e-8) & np.isfinite(q).all(1)
            ok[ok] = branch_fn(q[ok]) == k
            lw = np.full(m, -np.inf)
            lw[ok] = -beta * u[ok] + log_area[ok] - log_p[ok]
            w = np.exp(lw - lw.max())
            mu = w @ v / w.sum()
            cov = (w[:, None] * (v - mu)).T @ (v - mu) / w.sum()
        log_z.append(lw.max() + np.log(w.mean()))
        rel_se.append(w.std(ddof=1) / w.mean() / np.sqrt(m))
        eff.append(w.sum() ** 2 / (w**2).sum() / m)
    p = np.exp(np.asarray(log_z) - max(log_z))
    p /= p.sum()
    s2 = (p * np.asarray(rel_se)) ** 2
    se = np.sqrt(((1 - p) * np.asarray(rel_se) * p) ** 2 + p**2 * (s2.sum() - s2))
    return p, se, float(min(eff))


def run_reference(tower: str, out_dir: Path, n: int = 12000) -> None:
    """Laplace formula and two independent importance-sampling estimates at every ladder temperature."""
    prob, branch_fn, exact, betas = _build(tower)
    wells, lift = _charts(prob, exact)
    rows = []
    for beta in betas:
        lw = np.array([-beta * w[4] - 0.5 * np.linalg.slogdet(w[3])[1] for w in wells])
        lap = np.exp(lw - lw.max())
        a = _importance(wells, lift, branch_fn, beta, np.random.default_rng(1), n, 5, 1.5)
        b = _importance(wells, lift, branch_fn, beta, np.random.default_rng(2), n, 4, 2.5)
        rows.append({
            "beta": float(beta), "laplace": (lap / lap.sum()).tolist(), "reference": a[0].tolist(),
            "reference_se": a[1].tolist(), "min_effective_fraction": a[2],
            "reference_repeat": b[0].tolist(), "tv_between_references": float(0.5 * np.abs(a[0] - b[0]).sum()),
        })
        print(tower, rows[-1], flush=True)
    (out_dir / f"{tower}_reference.json").write_text(json.dumps(rows), encoding="utf-8")


def chart_coverage(wells, lift, ids: np.ndarray, q: np.ndarray) -> float:
    """Share of sampler states that the importance-sampling charts can reach (1.0 = nothing is missed)."""
    # Every chart gets all states, so the array shape is fixed and JAX compiles only once.
    near = [np.abs(_batched(lift, well, (q - well[0]) @ well[2])[3] - q).max(1) < 1e-6 for well in wells]
    return float(np.choose(ids, near).mean())


def hotelling_p(per_chain: np.ndarray, target: np.ndarray) -> float:
    """p-value that independent chains, shape ``(n_chains, n_states)``, have mean ``target``."""
    x = per_chain[:, 1:] - target[1:]  # probabilities sum to one, so one state is redundant
    n, d = x.shape
    t2 = n * x.mean(0) @ np.linalg.solve(np.atleast_2d(np.cov(x.T)), x.mean(0))
    return float(f_dist.sf(t2 * (n - d) / (d * (n - 1)), d, n - d))


def merge(out_dir: Path, docs_dir: Path) -> None:
    """Pool the parts of every finished tower into ``docs/warm_towers.json``."""
    result = {}
    for tower, (*_, n_rounds, burn_in) in TOWERS.items():
        parts = [np.load(out_dir / f"{tower}_pt{p}.npz") for p in PARTS]
        rows = json.loads((out_dir / f"{tower}_reference.json").read_text(encoding="utf-8"))
        ids = np.concatenate([p["ids"] for p in parts])[:, burn_in:]
        q = np.concatenate([p["q_thin"] for p in parts])[:, burn_in // THIN :]
        prob, branch_fn, exact, _ = _build(tower)
        wells, lift = _charts(prob, exact)
        n_states = len(rows[0]["laplace"])
        for r, row in enumerate(rows):
            is_k = ids[:, :, r, None] == np.arange(n_states)
            x = is_k.mean(1)
            p, ref, lap = x.mean(0), np.asarray(row["reference"]), np.asarray(row["laplace"])
            flat = q[:, :, r].reshape(-1, q.shape[-1])
            row.update(
                ptchmc=p.tolist(), ptchmc_se=(x.std(0, ddof=1) / np.sqrt(len(x))).tolist(),
                rhat_max=max(compute_rhat(is_k[..., k].astype(float)) for k in range(n_states)),
                tv_laplace_reference=float(0.5 * np.abs(lap - ref).sum()),
                tv_ptchmc_reference=float(0.5 * np.abs(p - ref).sum()),
                p_ptchmc_equals_reference=hotelling_p(x, ref), p_ptchmc_equals_laplace=hotelling_p(x, lap),
                start_gap_tv=float(0.5 * np.abs(x[::2].mean(0) - x[1::2].mean(0)).sum()),
                chart_coverage=chart_coverage(wells, lift, branch_fn(flat), flat),
                n_crossed_checked=len(flat),
                n_crossed=int(check_self_intersections(flat, prob.n_dofs // 3, prob.contact_pairs)[1]),
            )
        result[tower] = {
            "problem": prob.name, "n_chains": len(ids), "n_rounds": n_rounds, "burn_in": burn_in,
            "min_swap_rate": float(min(p["swap"].mean(0).min() for p in parts)),
            "max_constraint_residual": float(max(p["max_c"] for p in parts)),
            "wall_time_s": float(sum(p["wall"] for p in parts)), "temperatures": rows,
        }
        jax.clear_caches()  # one process cannot hold the compiled code of all towers
    (docs_dir / "warm_towers.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    jax.config.update("jax_enable_x64", True)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=["run", "reference", "merge"])
    p.add_argument("--tower", choices=list(TOWERS), default="s1")
    p.add_argument("--part", type=int, choices=PARTS, default=0)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--docs-dir", type=Path, default=Path("docs"))
    a = p.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    if a.action == "run":
        run_part(a.tower, a.part, a.out_dir)
    elif a.action == "reference":
        run_reference(a.tower, a.out_dir)
    else:
        merge(a.out_dir, a.docs_dir)


if __name__ == "__main__":
    main()

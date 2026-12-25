"""Budget-matched Kresling tower reruns, resumable in independent shards.

Each baseline gets the wall-clock budget of the ``PT-CHMC`` run it is compared with, converted
to restarts / RW steps using the per-unit costs archived for one machine (the Apple Silicon
rows in ``docs/``), so the comparison does not depend on where the shards are executed::

    python -m manifold_chmc.eval.tower_reruns run --job s3_lbfgs --shard 0 --out-dir shards
    python -m manifold_chmc.eval.tower_reruns merge --out-dir shards --docs-dir docs
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path
from typing import Dict, List

import jax
import jax.numpy as jnp
import numpy as np

from manifold_chmc.design.inverse import solve_constrained_equilibrium
from manifold_chmc.eval.benchmarks import (
    build_kresling_tower_problem,
    check_self_intersections,
    compute_branch_coverage,
    compute_rhat,
)
from manifold_chmc.physics import forbid_panel_crossings
from manifold_chmc.samplers.baselines import run_lbfgs_baseline, run_parallel_tempering_rw_baseline
from manifold_chmc.samplers.rattle_chmc import (
    count_round_trips,
    make_beta_ladder,
    run_parallel_tempering_chmc,
)

BETA_COLD = 3.0
PENALTY_K = 1e4
NEAR_BRANCH_RMS = 0.05

# PT ladders/rounds are shared by PT-CHMC and PT-RW-MCMC on the same tower.
LADDERS: Dict[int, Dict[str, float]] = {
    2: {"n_replicas": 8, "beta_min": 0.15, "n_rounds": 1600, "burn_in": 300},
    3: {"n_replicas": 12, "beta_min": 0.05, "n_rounds": 1800, "burn_in": 300},
}
ASYM_LADDER = {"n_replicas": 10, "beta_min": 0.04, "n_rounds": 1600, "burn_in": 300}
ASYM_TOWER = {"k_hinge": 0.5, "k_ring_crease": 0.25, "story_hinge_biases": (0.12, -0.06)}
JOBS: Dict[str, Dict[str, object]] = {
    "s2_ptchmc": {"seed": 1, "kind": "ptchmc", "stories": 2, "shards": 4, "chains": 2},
    "s2_ptrw": {"seed": 2, "kind": "ptrw", "stories": 2, "shards": 4, "chains": 2, "rw_per_swap": 32},
    "s2_lbfgs": {"seed": 0, "kind": "lbfgs", "stories": 2, "shards": 4, "restarts": 640},
    "s3_ptchmc": {"seed": 7, "kind": "ptchmc", "stories": 3, "shards": 4, "chains": 2},
    # Same seed, so shards 0-3 are the shards of s3_ptchmc and 4-11 are 16 more chains. Not budget-matched.
    "s3_ptchmc_long": {"seed": 7, "kind": "ptchmc", "stories": 3, "shards": 12, "chains": 2},
    "s3_ptrw": {"seed": 4, "kind": "ptrw", "stories": 3, "shards": 4, "chains": 2, "rw_per_swap": 48},
    "s3_lbfgs": {"seed": 3, "kind": "lbfgs", "stories": 3, "shards": 12, "restarts": 448},
    "asym_ptchmc_dd": {"seed": 8, "kind": "ptchmc", "stories": 2, "asym": True, "shards": 4, "chains": 2, "init": 0},
    "asym_ptchmc_cc": {"seed": 9, "kind": "ptchmc", "stories": 2, "asym": True, "shards": 4, "chains": 2, "init": 3},
    "asym_ptrw": {"seed": 5, "kind": "ptrw", "stories": 2, "asym": True, "shards": 4, "chains": 2, "rw_per_swap": 40},
    "asym_lbfgs": {"seed": 6, "kind": "lbfgs", "stories": 2, "asym": True, "shards": 4, "restarts": 576},
}


def _tower(cfg: Dict[str, object]):
    return build_kresling_tower_problem(
        n_stories=int(cfg["stories"]), **(ASYM_TOWER if cfg.get("asym") else {})
    )


def _ladder(cfg: Dict[str, object]) -> Dict[str, float]:
    return ASYM_LADDER if cfg.get("asym") else LADDERS[int(cfg["stories"])]


def manifold_laplace_probs(n_stories: int, beta: float = BETA_COLD) -> np.ndarray:
    """Branch weights ``exp(-beta U) |det(Z^T H_Lag Z)|^(-1/2)`` at the exact equilibria."""
    prob, branch_fn, exact, _, _ = build_kresling_tower_problem(n_stories=n_stories)

    def u_th(q, _th):
        return prob.potential_fn(q)

    def c_th(q, _th):
        return prob.constraint_fn(q)

    logw = []
    for k, q0 in enumerate(np.asarray(exact)):
        eq = solve_constrained_equilibrium(jnp.asarray(q0), jnp.zeros(1), u_th, c_th)
        q, lam = eq.q_star, eq.lam_star
        if not eq.converged or int(branch_fn(np.asarray(q))[0]) != k:
            raise RuntimeError(f"No constrained equilibrium found on branch {k}.")
        hess = jax.hessian(lambda x, lam=lam: prob.potential_fn(x) + lam @ prob.constraint_fn(x))(q)
        jac = np.asarray(jax.jacrev(prob.constraint_fn)(q))
        null = np.linalg.svd(jac)[2][jac.shape[0]:].T
        sign, logdet = np.linalg.slogdet(null.T @ np.asarray(hess) @ null)
        if sign <= 0:
            raise RuntimeError(f"Reduced Hessian is not positive definite on branch {k}.")
        logw.append(-beta * float(prob.potential_fn(q)) - 0.5 * logdet)
    w = np.exp(np.asarray(logw) - max(logw))
    return w / w.sum()


def run_shard(job: str, shard: int) -> Dict[str, object]:
    """Run one shard of ``job`` and return its raw, mergeable record."""
    cfg = JOBS[job]
    stories, kind = int(cfg["stories"]), str(cfg["kind"])
    if not 0 <= shard < int(cfg["shards"]):
        raise ValueError(f"{job} has shards 0..{int(cfg['shards']) - 1}, got {shard}.")
    prob, branch_fn, exact, _, _ = _tower(cfg)
    n_verts, n_branches = prob.n_dofs // 3, 1 << stories
    key = jax.random.fold_in(jax.random.PRNGKey(stories), 1000 * int(cfg["seed"]) + shard)
    rec: Dict[str, object] = {"job": job, "shard": shard, "machine": f"{platform.system()} {platform.machine()}"}
    t0 = time.perf_counter()

    if kind == "lbfgs":
        n = int(cfg["restarts"])
        op = run_lbfgs_baseline(
            prob.q0, prob.potential_fn, prob.constraint_fn, key,
            n_restarts=n, maxiter=400, init_std=0.8, penalty_k=PENALTY_K,
        )
        rec["wall_time_s"] = time.perf_counter() - t0
        states = op.final_samples
        d = states.reshape(-1, 1, n_verts, 3) - np.asarray(exact).reshape(1, -1, n_verts, 3)
        valid = np.sqrt(np.mean(np.sum(d * d, axis=-1), axis=-1)).min(axis=1) < NEAR_BRANCH_RMS
        _, _, counts = compute_branch_coverage(states, branch_fn, n_branches, valid_mask=valid)
        rec.update(
            n_restarts=n, n_valid=int(valid.sum()), n_converged=op.n_converged, n_evals=op.n_evals,
            max_constraint_residual=op.max_constraint_residual,
        )
    else:
        lad = _ladder(cfg)
        n_rep, n_rounds, burn = int(lad["n_replicas"]), int(lad["n_rounds"]), int(lad["burn_in"])
        betas = make_beta_ladder(lad["beta_min"], BETA_COLD, n_rep)
        if kind == "ptchmc":
            pt = run_parallel_tempering_chmc(
                jnp.asarray(exact[int(cfg.get("init", 0))]),
                forbid_panel_crossings(prob.potential_fn, prob.contact_pairs), prob.constraint_fn, betas, key,
                n_rounds=n_rounds, n_chains=int(cfg["chains"]),
                step_size=0.045 / jnp.sqrt(betas / betas[0]), n_leapfrog=6, chmc_steps_per_swap=2,
                swap_scheme="deo", newton_iters=10, step_jitter=0.15,
            )
            samples, swaps, labels = pt.samples, pt.swap_accept_rates, pt.replica_labels
            rec["max_constraint_residual"] = float(pt.max_constraint_residual)
            rec["max_tangent_residual"] = float(pt.max_tangent_residual)
            every = np.asarray(samples).reshape(-1, prob.n_dofs)
            rec["n_states_all_replicas"] = len(every)
            _, rec["n_hits_all_replicas"] = check_self_intersections(every, n_verts, prob.contact_pairs)
        else:
            samples, _, _, swaps, max_c, labels = run_parallel_tempering_rw_baseline(
                prob.q0, prob.potential_fn, prob.constraint_fn, betas, key,
                n_rounds=n_rounds, n_chains=int(cfg["chains"]),
                rw_steps_per_swap=int(cfg["rw_per_swap"]), penalty_k=PENALTY_K,
            )
            rec["max_constraint_residual"] = float(max_c)
        states = np.asarray(samples[:, burn:, -1, :])
        rec["wall_time_s"] = time.perf_counter() - t0
        _, _, counts = compute_branch_coverage(states, branch_fn, n_branches)
        rec["heights"] = np.round(np.asarray(prob.observable_fn(states)), 6).tolist()
        rec["branch_ids"] = np.asarray(branch_fn(states)).reshape(states.shape[:2]).tolist()
        rec["swap"] = np.asarray(swaps).tolist()
        rec["round_trips"] = int(count_round_trips(labels).sum())

    rec["branch_counts"] = [int(counts[k]) for k in range(n_branches)]
    rec["min_panel_distance"], rec["n_self_intersections"] = check_self_intersections(
        states.reshape(-1, prob.n_dofs), n_verts, prob.contact_pairs
    )
    return rec


def merge_job(job: str, out_dir: Path) -> Dict[str, object]:
    """Pool all shards of ``job`` into one ``BranchCoverageResult``-shaped row."""
    cfg = JOBS[job]
    recs: List[dict] = [
        json.loads((out_dir / f"{job}_{i}.json").read_text(encoding="utf-8")) for i in range(int(cfg["shards"]))
    ]
    stories, kind = int(cfg["stories"]), str(cfg["kind"])
    prob, *_ = _tower(cfg)
    counts = np.sum([r["branch_counts"] for r in recs], axis=0)
    found = int((counts > 0).sum())
    row: Dict[str, object] = {
        "problem_name": prob.name,
        "method": {"ptchmc": "PT-CHMC (DEO)", "ptrw": "PT-RW-MCMC (DEO)", "lbfgs": "L-BFGS-B (global)"}[kind],
        "n_dofs": prob.n_dofs,
        "n_constraints": prob.n_constraints,
        "n_branches_total": len(counts),
        "n_branches_found": found,
        "coverage": found / len(counts),
        "branch_counts": {str(k): int(c) for k, c in enumerate(counts)},
        "wall_time_s": float(sum(r["wall_time_s"] for r in recs)),
        "max_constraint_residual": max(r["max_constraint_residual"] for r in recs),
        "max_tangent_residual": max((r["max_tangent_residual"] for r in recs if "max_tangent_residual" in r), default=None),
        "min_panel_distance": min(r["min_panel_distance"] for r in recs),
        "n_self_intersections": sum(r["n_self_intersections"] for r in recs),
        "round_trips": None,
        "machine": recs[0]["machine"],
    }
    if kind == "lbfgs":
        n, valid = (sum(r[k] for r in recs) for k in ("n_restarts", "n_valid"))
        row.update(n_restarts=n, n_valid_near_branch=valid)
        row["notes"] = f"R={n}, init_std=0.8, near-branch={valid}/{n} (wall-clock matched to PT-CHMC)"
        return row
    lad, swap = _ladder(cfg), np.mean([r["swap"] for r in recs], axis=0)
    row["round_trips"] = sum(r["round_trips"] for r in recs)
    row["rhat_height"] = float(compute_rhat(np.concatenate([np.asarray(r["heights"]) for r in recs])))
    if kind == "ptchmc":
        row["n_states_all_replicas"], row["n_hits_all_replicas"] = (
            sum(r[k] for r in recs) for k in ("n_states_all_replicas", "n_hits_all_replicas")
        )
        ids = np.concatenate([np.asarray(r["branch_ids"]) for r in recs])
        is_k = (ids[None] == np.arange(len(counts))[:, None, None]).astype(float)
        row["branch_probs"] = is_k.mean(axis=(1, 2)).tolist()
        # Chains are independent, so their spread already contains the autocorrelation within a chain.
        row["branch_prob_std_errors"] = (is_k.mean(axis=2).std(axis=1, ddof=1) / np.sqrt(len(ids))).tolist()
        row["rhat_branch_max"] = max(float(compute_rhat(x)) for x in is_k)
        # Every replica starts in the same state, and the first few hundred rounds still remember it.
        late = is_k[:, :, int(lad["n_rounds"]) // 2 - int(lad["burn_in"]):].mean(axis=2)
        row["second_half_probs"] = late.mean(axis=1).tolist()
        row["second_half_std_errors"] = (late.std(axis=1, ddof=1) / np.sqrt(len(ids))).tolist()
    extra = f", rw/swap={cfg['rw_per_swap']}, k_pen={PENALTY_K:.0e}" if kind == "ptrw" else ", jitter=0.15"
    row["notes"] = (
        f"K={lad['n_replicas']}, beta_min={lad['beta_min']}, "
        f"{int(cfg['shards']) * int(cfg['chains'])}x{lad['n_rounds']} rounds{extra}, "
        f"swap={np.round(swap, 2).tolist()}"
    )
    if cfg.get("asym"):
        return row
    laplace = manifold_laplace_probs(stories)
    row["manifold_laplace_probs"] = laplace.tolist()
    row["tv_vs_laplace"] = float(0.5 * np.abs(counts / counts.sum() - laplace).sum())
    if kind == "ptchmc":
        row["second_half_tv_vs_laplace"] = float(0.5 * np.abs(np.asarray(row["second_half_probs"]) - laplace).sum())
    return row


def merge_into_docs(out_dir: Path, docs_dir: Path) -> None:
    """Replace the superseded rows in the archived benchmark JSON files."""
    for name, field, jobs in (
        ("phase4_benchmarks.json", "branches", ("s2_ptchmc", "s2_ptrw", "s2_lbfgs")),
        ("kresling_s3_branches.json", "branches_s3", ("s3_ptchmc", "s3_ptrw", "s3_lbfgs")),
    ):
        path = docs_dir / name
        data = json.loads(path.read_text(encoding="utf-8"))
        new = {(r["problem_name"], r["method"]): r for r in (merge_job(j, out_dir) for j in jobs)}
        data[field] = [new.pop((r["problem_name"], r["method"]), r) for r in data[field]]
        if new:
            raise KeyError(f"No archived row to replace for {sorted(new)} in {name}.")
        if field == "branches_s3":
            data["pt_chmc_long_run"] = merge_job("s3_ptchmc_long", out_dir)
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

    path = docs_dir / "asymmetric_kresling.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    for field, job in (
        ("pt_chmc_from_deployed", "asym_ptchmc_dd"), ("pt_chmc_from_highest", "asym_ptchmc_cc"),
        ("pt_rw_mcmc", "asym_ptrw"), ("lbfgs_global", "asym_lbfgs"),
    ):
        row = merge_job(job, out_dir)
        data[field] = {k: v for k, v in row.items() if k not in ("problem_name", "method", "n_dofs", "n_constraints")}
    dd, cc = (np.asarray(data[k]["branch_probs"]) for k in ("pt_chmc_from_deployed", "pt_chmc_from_highest"))
    pooled = 0.5 * (dd + cc)
    data.update(
        pooled_pt_chmc_probs=pooled.tolist(),
        bidirectional_tv_distance=float(0.5 * np.abs(dd - cc).sum()),
        bidirectional_max_prob_diff=float(np.abs(dd - cc).max()),
        pooled_vs_laplace_tv_distance=float(
            0.5 * np.abs(pooled - np.asarray(data["manifold_laplace_free_energy_probs"])).sum()
        ),
        pooled_vs_energy_only_tv_distance=float(
            0.5 * np.abs(pooled - np.asarray(data["boltzmann_energy_only_probs"])).sum()
        ),
    )
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    jax.config.update("jax_enable_x64", True)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=["run", "merge"])
    p.add_argument("--job", choices=sorted(JOBS))
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--docs-dir", type=Path, default=Path("docs"))
    a = p.parse_args()
    if a.action == "merge":
        merge_into_docs(a.out_dir, a.docs_dir)
        return
    if a.job is None:
        p.error("run needs --job")
    a.out_dir.mkdir(parents=True, exist_ok=True)
    rec = run_shard(a.job, a.shard)
    (a.out_dir / f"{a.job}_{a.shard}.json").write_text(json.dumps(rec) + "\n", encoding="utf-8")
    print({k: v for k, v in rec.items() if k not in ("heights", "branch_ids")})


if __name__ == "__main__":
    main()

"""Resumable 4-story (60 DOFs, 2^4 = 16 branches) Kresling PT-CHMC run on CPU.

Three independent parts of 8 chains, checkpointed every 200 rounds, so a stopped part resumes::

    python -m manifold_chmc.eval.kresling_s4 run --part 1 --out-dir runs   # also parts 2 and 3
    python -m manifold_chmc.eval.kresling_s4 merge --out-dir runs --docs-dir docs

The archived ``docs/kresling_s4_branches.json`` was made before ``forbid_panel_crossings`` was added here.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from manifold_chmc.eval.benchmarks import (
    build_kresling_tower_problem,
    check_self_intersections,
    compute_branch_coverage,
    compute_rhat,
)
from manifold_chmc.eval.tower_reruns import BETA_COLD, manifold_laplace_probs
from manifold_chmc.physics import forbid_panel_crossings
from manifold_chmc.samplers.rattle_chmc import (
    count_round_trips,
    make_beta_ladder,
    run_parallel_tempering_chmc,
)

N_REPLICAS, BETA_MIN, N_CHAINS, N_LEAPFROG, STEP_JITTER = 14, 0.05, 8, 6, 0.15
PARTS = (1, 2, 3)
N_ROUNDS, BURN_IN, SEGMENT = 5000, 1000, 200


def run_part(part: int, out_dir: Path, n_rounds: int = N_ROUNDS) -> None:
    """Extend one part to ``n_rounds``; every segment is written before the next one starts."""
    prob, *_ = build_kresling_tower_problem(n_stories=4, n_sides=4)
    betas = make_beta_ladder(BETA_MIN, BETA_COLD, N_REPLICAS)
    step_sizes = 0.045 / jnp.sqrt(jnp.maximum(betas / 0.15, 1.0))
    out_dir.mkdir(parents=True, exist_ok=True)
    f = out_dir / f"part{part}.npz"
    if f.exists():
        st = dict(np.load(f))
    else:
        st = {
            "q": np.broadcast_to(np.asarray(prob.q0), (N_CHAINS, N_REPLICAS, prob.n_dofs)),
            "lab": np.tile(np.arange(N_REPLICAS), (N_CHAINS, 1)),
            "cold": np.zeros((N_CHAINS, 0, prob.n_dofs)),
            "labels": np.zeros((N_CHAINS, 0, N_REPLICAS), int),
            "swaps": np.zeros((0, N_REPLICAS - 1)), "res": 0.0, "wall": 0.0,
        }
    while st["cold"].shape[1] < n_rounds:
        t0 = time.perf_counter()
        pt = run_parallel_tempering_chmc(
            jnp.asarray(st["q"]), forbid_panel_crossings(prob.potential_fn, prob.contact_pairs), prob.constraint_fn, betas,
            jax.random.fold_in(jax.random.PRNGKey(1000 + part), len(st["swaps"])),
            n_rounds=SEGMENT, n_chains=N_CHAINS, step_size=step_sizes, n_leapfrog=N_LEAPFROG,
            swap_scheme="deo", step_jitter=STEP_JITTER,
        )
        s, lab = np.asarray(pt.samples), np.asarray(pt.replica_labels)
        # Labels restart at each segment, so map them back to the original replicas.
        lab = np.take_along_axis(np.broadcast_to(st["lab"][:, None, :], lab.shape), lab, axis=2)
        st = {
            "q": s[:, -1], "lab": lab[:, -1],
            "cold": np.concatenate([st["cold"], s[:, :, -1]], axis=1),
            "labels": np.concatenate([st["labels"], lab], axis=1),
            "swaps": np.vstack([st["swaps"], np.asarray(pt.swap_accept_rates)]),
            "res": max(float(st["res"]), float(pt.max_constraint_residual)),
            "wall": float(st["wall"]) + time.perf_counter() - t0,
        }
        tmp = f.with_name(f.stem + ".tmp.npz")
        np.savez(tmp, **st)
        tmp.replace(f)
        print(f"part={part} rounds={st['cold'].shape[1]}", flush=True)


def merge(out_dir: Path, docs_dir: Path) -> None:
    """Pool the parts, compare with the manifold Laplace weights, and write ``kresling_s4_branches.json``."""
    ps = [dict(np.load(out_dir / f"part{i}.npz")) for i in PARTS]
    n = min(p["cold"].shape[1] for p in ps)
    cold = np.concatenate([p["cold"][:, BURN_IN:n] for p in ps])
    labels = np.concatenate([p["labels"][:, :n] for p in ps])
    prob, branch_fn, *_ = build_kresling_tower_problem(n_stories=4, n_sides=4)
    found, coverage, counts = compute_branch_coverage(cold, branch_fn, 16)
    c = np.array([counts[k] for k in range(16)], dtype=float)
    laplace = manifold_laplace_probs(4)
    checked = cold[:, ::4]
    min_d, hits = check_self_intersections(checked, prob.n_dofs // 3, prob.contact_pairs)
    row = {
        "problem_name": prob.name, "method": "PT-CHMC (DEO)",
        "n_dofs": prob.n_dofs, "n_constraints": prob.n_constraints,
        "n_replicas": N_REPLICAS, "beta_min": BETA_MIN, "beta_cold": BETA_COLD,
        "n_chains": len(cold), "n_rounds": n, "burn_in": BURN_IN, "n_cold_samples": int(c.sum()),
        "n_branches_total": 16, "n_branches_found": int(found), "coverage": float(coverage),
        "branch_counts": {str(k): int(v) for k, v in enumerate(c)},
        "occupancy": (c / c.sum()).tolist(), "manifold_laplace_probs": laplace.tolist(),
        "tv_vs_laplace": float(0.5 * np.abs(c / c.sum() - laplace).sum()),
        "rhat_height": float(compute_rhat(prob.observable_fn(cold))),
        "round_trips": int(count_round_trips(labels).sum()),
        "swap_accept_rates": np.mean(np.concatenate([p["swaps"] for p in ps]), axis=0).tolist(),
        "max_constraint_residual": max(float(p["res"]) for p in ps),
        "min_panel_distance": min_d, "n_self_intersections": hits,
        "n_states_checked": checked.shape[0] * checked.shape[1],
        "wall_time_s": float(sum(float(p["wall"]) for p in ps)),
        "machine": f"{platform.system()} {platform.machine()}, 3 single-threaded processes",
    }
    (docs_dir / "kresling_s4_branches.json").write_text(json.dumps({"branches_s4": [row]}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in row.items() if not isinstance(v, (list, dict))}, indent=1))


def main() -> None:
    jax.config.update("jax_enable_x64", True)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["run", "merge"])
    ap.add_argument("--part", type=int, choices=PARTS)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--docs-dir", type=Path, default=Path("docs"))
    a = ap.parse_args()
    if a.action == "merge":
        merge(a.out_dir, a.docs_dir)
    elif a.part is None:
        ap.error("run needs --part")
    else:
        run_part(a.part, a.out_dir)


if __name__ == "__main__":
    main()

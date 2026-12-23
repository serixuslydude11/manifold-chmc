"""Long, resumable RATTLE-CHMC runs that test convergence of the 363-, 507- and 1,083-DOF Miura sheets.

The 8 x 120-step rows in ``docs/high_dof_verlet_scaling.json`` only time the solver. These runs
measure whether the chains converge. The 867-DOF sheet has a timing row only. The archived 1,083-DOF
row used 16 chains x 240 samples (84 on a Colab GPU, 156 on CPU from the same checkpoint). Each size runs as two independent halves of 4 chains (one
process each), and every segment is checkpointed, so a stopped run resumes::

    python -m manifold_chmc.eval.high_dof_runs run --size 6 --part 0 --out-dir runs
    python -m manifold_chmc.eval.high_dof_runs run --size 6 --part 1 --out-dir runs
    python -m manifold_chmc.eval.high_dof_runs merge --out-dir runs --docs-dir docs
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

from manifold_chmc.eval.benchmarks import (
    build_miura_problem,
    check_self_intersections,
    compute_ess,
    compute_rhat,
)
from manifold_chmc.physics import hinge_energy
from manifold_chmc.samplers.rattle_chmc import run_sparse_verlet_chmc_chains

STEP_SIZES = {2: 0.035, 5: 0.028, 6: 0.0245, 9: 0.034}  # 5 and 6 match the timing rows; 2 is a smoke test
# Trajectory length 0.5, but 3 for 9x9, where 0.5 to 0.9 did not converge. The timing rows use L=4, which moves the soft folding
# mode only a little per step and would need far longer chains to converge.
N_LEAPFROG = {2: 14, 5: 18, 6: 20, 9: 90}
SKIN = {9: 3.0}  # longer trajectories need a wider Verlet skin; others use 1.5
N_PARTS = 2  # CPU runs; a GPU run uses one part with more chains
CHAINS_PER_PART = 4
N_SAMPLES = 480  # raised once from 240, where 5x5 had R-hat 1.053
STEP_JITTER = 0.2


def run_long_chain(size: int, part: int, n_samples: int, segment: int, out_dir: str | Path, seed: int = 0,
                   n_chains: int = CHAINS_PER_PART, gram_solver: str = "banded_cholesky") -> Path:
    """Extend one part of the ``miura_{size}x{size}`` chains to ``n_samples`` per chain, one checkpoint per segment."""
    out = Path(out_dir) / f"miura_{size}x{size}_part{part}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    prob = build_miura_problem(size, size)
    mesh = prob.mesh
    n_verts = int(mesh.vertices.shape[0])
    n_c = 2 * size + 1
    vc = size * n_c + size
    gauge = [3 * vc, 3 * vc + 1, 3 * vc + 2, 3 * (vc + 1) + 1, 3 * (vc - 1) + 1, 3 * (vc + n_c) + 2]
    hinges = jnp.asarray(mesh.hinges, dtype=jnp.int32)
    ra = jnp.asarray(mesh.hinge_rest_angles, dtype=jnp.float64)
    kh = jnp.asarray(mesh.hinge_stiffness, dtype=jnp.float64)

    if out.exists():
        st = dict(np.load(out))
    else:
        st = {
            "q": np.broadcast_to(np.asarray(prob.q0), (n_chains, prob.n_dofs)).copy(),
            "obs": np.zeros((n_chains, 0)), "acc": np.zeros(0), "wall": np.zeros(0),
            "max_c": 0.0, "max_t": 0.0, "min_d": np.inf, "hits": 0, "checked": 0, "skin": SKIN.get(size, 1.5),
        }
    while st["obs"].shape[1] < n_samples:
        n = min(segment, n_samples - st["obs"].shape[1])
        t0 = time.perf_counter()
        res = run_sparse_verlet_chmc_chains(
            jnp.asarray(st["q"]), mesh, gauge,
            lambda q: hinge_energy(q.reshape((n_verts, 3)), hinges, ra, kh),
            jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(seed + size), len(st["acc"])), 100 + part),
            thickness=prob.thickness, kappa=prob.kappa, skin=SKIN.get(size, 1.5), chunk_size=1,
            n_samples=n, n_chains=n_chains, step_size=STEP_SIZES[size], n_leapfrog=N_LEAPFROG[size],
            step_jitter=STEP_JITTER, gram_solver=gram_solver,
        )
        qs = np.asarray(res.samples)
        wall = time.perf_counter() - t0
        min_d, hits = check_self_intersections(qs[:, ::4, :], n_verts, prob.contact_pairs)
        st = {
            "q": qs[:, -1, :],
            "obs": np.concatenate([st["obs"], prob.observable_fn(qs)], axis=1),
            "acc": np.append(st["acc"], float(res.accept_rate)),
            "wall": np.append(st["wall"], wall),
            "max_c": max(float(st["max_c"]), float(res.max_constraint_residual)),
            "max_t": max(float(st["max_t"]), float(res.max_tangent_residual)),
            "min_d": min(float(st["min_d"]), min_d),
            "hits": int(st["hits"]) + hits,
            "checked": int(st["checked"]) + qs[:, ::4, :].shape[0] * qs[:, ::4, :].shape[1],
            "skin": float(res.skin),
            "machine": f"{platform.system()} {platform.machine()}, {jax.devices()[0].device_kind}",
        }
        tmp = out.with_name(out.stem + ".tmp.npz")
        np.savez(tmp, **st)
        tmp.replace(out)
        s = summarize([out])
        print(f"{prob.name} part={part} skin={st['skin']:.1f} n={s['n_samples_per_chain']} rhat={s['rhat']:.3f} ess={s['ess']:.0f} acc={s['accept_rate']:.3f} wall={wall:.0f}s", flush=True)
    return out


def summarize(paths: List[Path]) -> Dict[str, object]:
    """Diagnostics of one size over all its chains, dropping the first quarter of every chain as burn-in."""
    sts = [np.load(p) for p in paths]
    size = int(paths[0].stem.split("x")[1].split("_")[0])
    n_common = min(s["obs"].shape[1] for s in sts)
    obs = np.concatenate([s["obs"][:, :n_common] for s in sts], axis=0)
    burn = obs.shape[1] // 4
    kept = obs[:, burn:]
    n_v = (2 * size + 1) ** 2
    return {
        "problem_name": f"miura_{size}x{size}",
        "n_dofs": 3 * n_v,
        "n_chains": int(obs.shape[0]),
        "n_samples_per_chain": int(obs.shape[1]),
        "burn_in": burn,
        "n_leapfrog": N_LEAPFROG[size],
        "step_size": STEP_SIZES[size],
        "step_jitter": STEP_JITTER,
        "rhat": compute_rhat(kept),
        "ess": compute_ess(kept),
        "accept_rate": float(np.mean([np.mean(s["acc"]) for s in sts])),
        "obs_mean": float(np.mean(kept)),
        "obs_std": float(np.std(kept)),
        "max_constraint_residual": max(float(s["max_c"]) for s in sts),
        "max_tangent_residual": max(float(s["max_t"]) for s in sts),
        "min_panel_distance": min(float(s["min_d"]) for s in sts),
        "n_self_intersections": sum(int(s["hits"]) for s in sts),
        "n_states_checked": sum(int(s["checked"]) for s in sts),
        "wall_time_s": float(sum(np.sum(s["wall"]) for s in sts)),
        "machine": str(sts[0]["machine"]) if "machine" in sts[0] else f"{platform.system()} {platform.machine()}",
    }


def merge(out_dir: str | Path, docs_dir: str | Path) -> None:
    """Write the sizes found in ``out_dir`` to ``convergence_runs`` in ``docs/high_dof_verlet_scaling.json``; keep the rest."""
    p = Path(docs_dir) / "high_dof_verlet_scaling.json"
    data = json.loads(p.read_text(encoding="utf-8"))
    rows = {r["n_dofs"]: r for r in data.get("convergence_runs", [])}
    for s in STEP_SIZES:
        files = sorted(f for f in Path(out_dir).glob(f"miura_{s}x{s}_part*.npz") if ".tmp" not in f.name)
        if files:
            row = summarize(files)
            rows[row["n_dofs"]] = row
    data["convergence_runs"] = [rows[k] for k in sorted(rows)]
    p.write_text(json.dumps(data, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--size", type=int, choices=sorted(STEP_SIZES), required=True)
    r.add_argument("--part", type=int, choices=range(N_PARTS), required=True)
    r.add_argument("--n-samples", type=int, default=N_SAMPLES)
    r.add_argument("--segment", type=int, default=24)
    r.add_argument("--out-dir", required=True)
    m = sub.add_parser("merge")
    m.add_argument("--out-dir", required=True)
    m.add_argument("--docs-dir", default="docs")
    a = ap.parse_args()
    jax.config.update("jax_enable_x64", True)
    if a.cmd == "run":
        run_long_chain(a.size, a.part, a.n_samples, a.segment, a.out_dir)
    else:
        merge(a.out_dir, a.docs_dir)


if __name__ == "__main__":
    main()

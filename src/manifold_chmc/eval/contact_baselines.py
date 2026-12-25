"""Contact-model comparison for 0.3 mm cardstock: no contact, quadratic penalties, and the IPC barrier.

Every design is optimized with its own contact model and then scored in one common model (IPC
barrier, ``CARDSTOCK_KAPPA``) at several sheet thicknesses, including ones it was not designed for::

    python -m manifold_chmc.eval.contact_baselines --out exports/contact_baseline_comparison.json

Every stiffness tried is written to the file. The quadratic penalties have no crossing guard,
because a finite penalty cannot rule crossings out; the number of crossed states is reported.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import jax
import numpy as np

from manifold_chmc.design.inverse import (
    CARDSTOCK_KAPPA,
    CARDSTOCK_THICKNESS,
    evaluate_kresling_under_thick_physics,
    evaluate_stent_under_thick_physics,
    optimize_kresling_thickness_ift,
    optimize_stent_thickness_ift,
)
from manifold_chmc.eval.benchmarks import (
    build_kresling_tower_problem,
    check_self_intersections,
    compute_branch_coverage,
)
from manifold_chmc.physics import forbid_panel_crossings, quadratic_contact_energy
from manifold_chmc.samplers.rattle_chmc import (
    count_round_trips,
    make_beta_ladder,
    run_parallel_tempering_chmc,
)

MM_PER_UNIT = 40.0
HELD_OUT_MM = (0.25, 0.4, 0.5)
# Same stiffness relative to the sheet thickness as 50, 500, 5e3 and 5e4 at a thickness of 0.16.
QUAD_KAPPAS = tuple(CARDSTOCK_KAPPA * f for f in (0.1, 1.0, 10.0, 100.0))
DESIGN_METHODS = (
    ("Zero-thickness (k=0)", "ipc", 0.0),
    *((f"Quad penalty (k={k:.1e})", "quadratic", k) for k in QUAD_KAPPAS),
    ("IPC barrier (k=500)", "ipc", 500.0),
    (f"IPC barrier (k={CARDSTOCK_KAPPA:.1e})", "ipc", CARDSTOCK_KAPPA),
)


def _scores(evaluate, theta: np.ndarray) -> Dict[str, object]:
    held_out = {f"{mm:g} mm": evaluate(theta, thickness=mm / MM_PER_UNIT) for mm in HELD_OUT_MM}
    return {"same_thick_eval": evaluate(theta), "held_out_thickness_eval": held_out}


def compare_kresling_designs() -> List[Dict[str, object]]:
    rows = [{"method": "Starting design (no optimization)", "theta_opt": [0.0, 0.0, 0.0],
             **_scores(evaluate_kresling_under_thick_physics, np.zeros(3))}]
    for method, model, kappa in DESIGN_METHODS:
        r = optimize_kresling_thickness_ift(kappa=kappa, contact_model=model, name=method, verbose=False)
        rows.append({
            "method": method, "contact_model": model, "kappa": kappa, "thickness": CARDSTOCK_THICKNESS,
            "theta_opt": r.theta_opt.tolist(), "stroke": r.stroke, "energy_gap_opt": r.energy_gap,
            "loss_opt": r.history.losses[-1], "projected_grad_opt": r.history.grad_norms[-1],
            "min_d_during_opt": min(m["min_d_col"] for m in r.history.metrics),
            "min_d_col_opt": r.min_panel_distance_col, "n_panel_crossings_opt": r.n_panel_crossings_col,
            "max_constraint_residual": r.max_constraint_residual, "n_opt_iterations": len(r.history.losses) - 1,
            **_scores(evaluate_kresling_under_thick_physics, r.theta_opt),
        })
        print(f"[kresling] {method}: loss in common model {rows[-1]['same_thick_eval']['true_objective_loss']:.4f}", flush=True)
    return rows


def compare_stent_designs() -> List[Dict[str, object]]:
    rows = []
    for method, model, kappa in DESIGN_METHODS:
        r = optimize_stent_thickness_ift(kappa=kappa, contact_model=model, name=method, verbose=False)
        rows.append({
            "method": method, "contact_model": model, "kappa": kappa, "thickness": CARDSTOCK_THICKNESS,
            "theta_opt": r.theta_opt.tolist(), "r_max_crimped_opt": r.r_max_crimped,
            "area_compaction_pct_opt": r.area_compaction_pct,
            "loss_opt": r.history.losses[-1], "projected_grad_opt": r.history.grad_norms[-1],
            "min_d_during_opt": r.min_panel_distance_during_opt, "min_d_crimped_opt": r.min_panel_distance_crimped,
            "n_path_states_crossed": r.n_path_crossings, "n_path_states": len(r.q_trajectory),
            "vert_dihedral_deg_opt": r.vert_dihedral_deg_crimped,
            "max_constraint_residual": r.max_constraint_residual,
            "max_stationarity_residual": r.max_stationarity_residual, "n_opt_iterations": len(r.history.losses) - 1,
            **_scores(evaluate_stent_under_thick_physics, r.theta_opt),
        })
        print(f"[stent] {method}: loss in common model {rows[-1]['same_thick_eval']['true_objective_loss']:.4f}", flush=True)
    return rows


def compare_samplers(n_rounds: int = 400, n_chains: int = 6, burn_in: int = 80) -> List[Dict[str, object]]:
    """PT-CHMC on the 1-story tower (thickness 0.08) with each contact energy; counts crossings on every replica."""
    ipc, branch_fn, *_ = build_kresling_tower_problem(n_stories=1)
    free, *_ = build_kresling_tower_problem(n_stories=1, kappa=0.0)
    n_verts = ipc.n_dofs // 3
    betas = make_beta_ladder(0.15, 3.0, 6)

    def with_quadratic(kappa: float):
        return lambda q: free.potential_fn(q) + quadratic_contact_energy(
            q.reshape((n_verts, 3)), ipc.contact_pairs, thickness=ipc.thickness, kappa=kappa
        )

    rows = []
    for method, model, kappa, potential in (
        *((f"Quad penalty (k={k:g})", "quadratic", k, with_quadratic(k)) for k in (2.5e3, 2.5e4, 2.5e5)),
        ("IPC barrier (k=2500), no crossing guard", "ipc", 2500.0, ipc.potential_fn),
        ("IPC barrier (k=2500)", "ipc", 2500.0, forbid_panel_crossings(ipc.potential_fn, ipc.contact_pairs)),
    ):
        pt = run_parallel_tempering_chmc(
            ipc.q0, potential, ipc.constraint_fn, betas, jax.random.PRNGKey(0), n_rounds=n_rounds,
            n_chains=n_chains, step_size=0.045 / np.sqrt(np.asarray(betas) / 0.15), n_leapfrog=6,
            chmc_steps_per_swap=2, swap_scheme="deo", newton_iters=10,
        )
        s = np.asarray(pt.samples)
        cold = s[:, burn_in:, -1]
        d_all, hits_all = check_self_intersections(s, n_verts, ipc.contact_pairs)
        d_cold, hits_cold = check_self_intersections(cold, n_verts, ipc.contact_pairs)
        rows.append({
            "method": method, "contact_model": model, "kappa": kappa,
            "n_branches_found": compute_branch_coverage(cold, branch_fn, 2)[0],
            "round_trips": int(count_round_trips(pt.replica_labels).sum()),
            "acc_hot": float(pt.replica_accept_rates[0]), "acc_cold": float(pt.replica_accept_rates[-1]),
            "n_states_all_replicas": int(np.prod(s.shape[:3])), "min_d_all_replicas": d_all, "hits_all_replicas": hits_all,
            "min_d_cold": d_cold, "hits_cold": hits_cold,
        })
        print(f"[sampling] {method}: hits {hits_all}, min d {d_all:.4f}", flush=True)
    return rows


def main() -> None:
    jax.config.update("jax_enable_x64", True)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--only", choices=["kresling", "stent", "pt_chmc_sampling"], help="refresh one section, keep the others")
    a = p.parse_args()
    parts = {"kresling": compare_kresling_designs, "stent": compare_stent_designs, "pt_chmc_sampling": compare_samplers}
    data = json.loads(a.out.read_text(encoding="utf-8")) if a.only and a.out.exists() else {}
    for name, fn in parts.items():
        if a.only in (None, name):
            data[name] = fn()
    a.out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

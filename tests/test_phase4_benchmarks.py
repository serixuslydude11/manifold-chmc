"""Phase 4 Verification: Baselines (RW-MCMC, Adam, L-BFGS) & Scaling/Branch Benchmarks.

Verifies:
1. Ambient RW-MCMC baseline, Robbins-Monro step tuning, multi-start pure-JAX Adam, and
   multi-start SciPy L-BFGS-B baselines (shapes, convergence, NaN safety, input checks).
2. Multi-chain ESS (Geyer IPS), split R-hat, self-intersection checker, and branch
   coverage metrics on synthetic i.i.d., AR(1), constant, and bimodal/stuck traces.
3. Benchmark problem factories from 12 to 243 DOFs (single hinge + Miura-ori 1x1..4x4):
   exact initial manifold satisfaction, full Jacobian rank, check_grads on hinge_1, and
   compact end-to-end scaling run including 243 DOFs with RATTLE invariants preserved.
4. Multi-story Kresling tower (S=2, 36 DOFs, 4 branches DD/DC/CD/CC) exact degeneracy and
   compact 5-method branch-coverage runner on S=1 (PT-CHMC vs RATTLE-CHMC vs RW-MCMC vs
   Adam vs L-BFGS-B).
"""

from __future__ import annotations

import json
from pathlib import Path
import re

import jax
import jax.numpy as jnp
from jax.test_util import check_grads
import numpy as np
import pytest

from manifold_chmc.eval import high_dof_runs
from manifold_chmc.eval import (
    build_kresling_tower_problem,
    build_miura_problem,
    build_single_hinge_problem,
    check_self_intersections,
    compute_branch_coverage,
    compute_ess,
    compute_rhat,
    default_scaling_problems,
    format_branch_markdown,
    format_penalty_markdown,
    format_scaling_markdown,
    run_branch_coverage_benchmark,
    run_penalty_sweep_benchmark,
    run_scaling_benchmark,
    save_results_json,
)
from manifold_chmc.samplers import (
    make_penalized_potential,
    run_adam_baseline,
    run_lbfgs_baseline,
    run_random_walk_baseline,
    tune_random_walk_std,
)

jax.config.update("jax_enable_x64", True)


def _circle_c(q: jnp.ndarray) -> jnp.ndarray:
    return jnp.array([0.5 * (jnp.sum(q * q) - 1.0)], dtype=q.dtype)


def _circle_u(q: jnp.ndarray) -> jnp.ndarray:
    # Unique global minimum on S^1 at q = (1, 0) with U = -1.0
    return -q[0]


def test_baselines_rw_adam_lbfgs_on_circle():
    q0 = jnp.array([0.0, 1.0], dtype=jnp.float64)

    # Penalized potential sanity & validation
    pen = make_penalized_potential(_circle_u, _circle_c, penalty_k=100.0)
    assert float(pen(jnp.array([2.0, 0.0]))) > float(pen(jnp.array([1.0, 0.0])))
    with pytest.raises(ValueError):
        make_penalized_potential(_circle_u, _circle_c, penalty_k=-1.0)

    # RW-MCMC tuning targets ~0.234 acceptance rate
    std = tune_random_walk_std(q0, _circle_u, _circle_c, jax.random.PRNGKey(0), penalty_k=1e3, n_rounds=12, n_pilot_steps=120)
    rw = run_random_walk_baseline(
        q0, _circle_u, _circle_c, jax.random.PRNGKey(1), n_samples=400, n_chains=16, proposal_std=std, penalty_k=1e3
    )
    assert rw.samples.shape == (16, 400, 2)
    assert rw.energies.shape == (16, 400)
    assert 0.12 < float(rw.accept_rate) < 0.38, f"Tuned RW acc out of band: {float(rw.accept_rate)}"
    assert np.isfinite(float(rw.max_constraint_residual))

    # Higher penalty tightens constraint residual
    std_hi = tune_random_walk_std(q0, _circle_u, _circle_c, jax.random.PRNGKey(2), penalty_k=1e5, n_rounds=10)
    rw_hi = run_random_walk_baseline(
        q0, _circle_u, _circle_c, jax.random.PRNGKey(3), n_samples=300, n_chains=8, proposal_std=std_hi, penalty_k=1e5
    )
    assert float(rw_hi.max_constraint_residual) < float(rw.max_constraint_residual)

    # Multi-start Adam converges to global minimum (1, 0) on moderately stiff penalty
    ad = run_adam_baseline(
        q0, _circle_u, _circle_c, jax.random.PRNGKey(4), n_restarts=8, n_steps=1500, lr=0.01, init_std=0.1, penalty_k=1e3
    )
    assert ad.final_samples.shape == (8, 2)
    assert np.all(np.isfinite(ad.final_samples))
    assert float(np.min(ad.final_energies)) < -0.999
    assert ad.max_constraint_residual < 2e-3

    # Multi-start L-BFGS-B converges tightly to (1, 0)
    lb = run_lbfgs_baseline(
        q0, _circle_u, _circle_c, jax.random.PRNGKey(5), n_restarts=8, maxiter=200, init_std=0.1, penalty_k=1e5
    )
    assert lb.final_samples.shape == (8, 2)
    assert lb.n_converged == 8
    assert float(np.min(lb.final_energies)) < -0.9999
    assert lb.max_constraint_residual < 1e-4

    # Input validation
    with pytest.raises(ValueError):
        run_random_walk_baseline(q0, _circle_u, _circle_c, jax.random.PRNGKey(0), proposal_std=0.0)
    with pytest.raises(ValueError):
        run_adam_baseline(q0, _circle_u, _circle_c, jax.random.PRNGKey(0), lr=0.0)
    with pytest.raises(ValueError):
        run_lbfgs_baseline(q0, _circle_u, _circle_c, jax.random.PRNGKey(0), n_restarts=0)


def test_ess_rhat_collision_and_branch_metrics():
    rng = np.random.default_rng(2026)
    m, n = 16, 600
    iid = rng.standard_normal((m, n))
    ess_iid = compute_ess(iid)
    rhat_iid = compute_rhat(iid)
    assert 0.75 * m * n < ess_iid <= m * n, f"Unexpected i.i.d. ESS: {ess_iid}"
    assert 0.99 < rhat_iid < 1.02, f"Unexpected i.i.d. R-hat: {rhat_iid}"

    # Constant chains
    assert compute_ess(np.ones((4, 100))) == 0.0
    assert np.isnan(compute_rhat(np.ones((4, 100))))

    # AR(1) with rho = 0.8 -> theoretical ESS = M * N * (1 - rho) / (1 + rho) = M * N / 9
    rho = 0.8
    ar = np.zeros((m, n))
    noise_std = np.sqrt(1.0 - rho * rho)
    ar[:, 0] = rng.standard_normal(m)
    for t in range(1, n):
        ar[:, t] = rho * ar[:, t - 1] + noise_std * rng.standard_normal(m)
    ess_ar = compute_ess(ar)
    expected_ar = m * n * (1.0 - rho) / (1.0 + rho)
    assert 0.65 * expected_ar < ess_ar < 1.45 * expected_ar, f"AR(1) ESS={ess_ar} vs {expected_ar}"

    # Chains stuck in two separate basins -> high R-hat, tiny ESS
    stuck = np.concatenate([rng.normal(-5.0, 0.05, (4, 200)), rng.normal(+5.0, 0.05, (4, 200))], axis=0)
    assert compute_rhat(stuck) > 20.0
    assert compute_ess(stuck) < 20.0

    # Collision check on single hinge: open (no hit) vs flattened (hit)
    hinge = build_single_hinge_problem(fold_angle_deg=40.0)
    q_open = np.asarray(hinge.mesh.vertices)
    q_flat_fold = q_open.copy()
    q_flat_fold[0] = q_flat_fold[3]  # exact vertex/panel overlap
    min_d, hits = check_self_intersections(np.stack([q_open, q_flat_fold]), 4, hinge.contact_pairs, chunk_size=1)
    assert min_d < 1e-12 and hits == 1

    # Panels that already passed through each other are far apart but still a hit
    from manifold_chmc.geometry import make_kresling_cell
    from manifold_chmc.physics import build_contact_pairs

    cells = {tw: make_kresling_cell(4, 1.0, 1.0, tw) for tw in (60.0, 80.0, 100.7, 130.0)}
    pairs = build_contact_pairs(cells[60.0])
    for tw, cell in cells.items():
        d_cell, hits_cell = check_self_intersections(cell.vertices[None], 8, pairs)
        assert d_cell > 0.01 and hits_cell == int(tw > 90.0), f"twist {tw}: d={d_cell}, hits={hits_cell}"

    # Branch coverage with valid mask
    samples = np.array([0.0, 1.0, 2.0, 0.0])
    found, cov, counts = compute_branch_coverage(
        samples, lambda x: x.astype(int), n_branches=4, valid_mask=np.array([True, True, False, True])
    )
    assert found == 2 and np.isclose(cov, 0.5) and counts == {0: 2, 1: 1, 2: 0, 3: 0}


def test_scaling_problems_12_to_243_dofs_and_compact_runner(tmp_path):
    all_probs = default_scaling_problems()
    dofs = [p.n_dofs for p in all_probs]
    assert dofs[0] == 12 and dofs[-1] == 243
    assert dofs == sorted(dofs)

    for p in all_probs:
        assert float(jnp.max(jnp.abs(p.constraint_fn(p.q0)))) < 1e-13
        assert len(p.contact_pairs.vf_pairs) > 0
        assert len(p.contact_pairs.ee_pairs) > 0

    # Full Jacobian rank on small/medium instances + check_grads on hinge_1
    for p in (all_probs[0], all_probs[1], all_probs[3]):
        svals = jnp.linalg.svd(jax.jacrev(p.constraint_fn)(p.q0), compute_uv=False)
        assert float(jnp.min(svals)) > 1e-2, f"{p.name} min_sv={float(jnp.min(svals))}"

    hinge = all_probs[0]
    q_pert = hinge.q0 + 0.02 * jnp.asarray(np.random.default_rng(7).standard_normal(hinge.n_dofs))
    check_grads(hinge.potential_fn, (q_pert,), order=1, modes=["rev"], rtol=1e-5, atol=1e-6)

    # Compact end-to-end scaling run spanning 12 -> 243 DOFs
    subset = [build_single_hinge_problem(), build_miura_problem(1, 1), build_miura_problem(4, 4)]
    res = run_scaling_benchmark(
        problems=subset, n_chains=2, n_samples=16, n_leapfrog=3, burn_in=4,
        newton_iters=6, tune_rw=False, seed=0, verbose=False,
    )
    assert len(res) == 6
    for r in res:
        assert r.n_self_intersections == 0
        assert r.wall_time_s > 0.0
        if r.method == "RATTLE-CHMC":
            assert r.max_constraint_residual < 1e-6
            assert r.max_tangent_residual is not None and r.max_tangent_residual < 1e-6
            assert r.accept_rate > 0.5

    md = format_scaling_markdown(res)
    assert "miura_4x4" in md and "243" in md
    out_file = tmp_path / "bench.json"
    save_results_json(out_file, scaling=res)
    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    assert len(loaded["scaling"]) == 6

    # Long 363/507/1,083-DOF runs: merge() pools both halves; the archive holds no 867-DOF convergence claim
    rng = np.random.default_rng(0)
    for part in range(2):
        np.savez(
            tmp_path / f"miura_5x5_part{part}.npz", q=np.zeros((4, 363)), obs=rng.standard_normal((4, 400)) + 9.0 * part,
            acc=np.array([0.9]), wall=np.array([1.0]), max_c=1e-11, max_t=1e-10, min_d=0.2, hits=part, checked=400, skin=1.5,
        )
    (tmp_path / "high_dof_verlet_scaling.json").write_text('{"kept": 1}', encoding="utf-8")
    high_dof_runs.merge(tmp_path, tmp_path)
    merged = json.loads((tmp_path / "high_dof_verlet_scaling.json").read_text(encoding="utf-8"))
    (row,) = merged["convergence_runs"]  # 6x6 has no halves here, so it is left out
    assert merged["kept"] == 1 and (row["n_dofs"], row["n_chains"], row["burn_in"]) == (363, 8, 100)
    assert row["rhat"] > 2.0 and row["n_self_intersections"] == 1 and row["n_states_checked"] == 800
    archived = json.loads(Path("docs/high_dof_verlet_scaling.json").read_text(encoding="utf-8"))["convergence_runs"]
    assert [r["n_dofs"] for r in archived] == [363, 507, 1083]
    assert all(r["rhat"] < 1.05 and r["n_self_intersections"] == 0 and r["max_constraint_residual"] < 1e-8 for r in archived)


def test_kresling_tower_2story_and_branch_coverage_runner():
    # Triangular Kresling tower (n_sides=3): rings are already rigid (no duplicate chord bars)
    prob3, bf3, ex3, _, _ = build_kresling_tower_problem(n_stories=1, n_sides=3, h_dep=2.0, tw_dep=10.0)
    np.testing.assert_array_equal(bf3(ex3), np.array([0, 1]))
    assert abs(float(prob3.potential_fn(jnp.asarray(ex3[0]))) - float(prob3.potential_fn(jnp.asarray(ex3[1])))) < 1e-12

    # 2-story Kresling tower: 36 DOFs, 28 rigid constraints, 4 degenerate branches (DD/DC/CD/CC)
    prob2, branch_fn2, exact2, _, _ = build_kresling_tower_problem(n_stories=2, n_sides=4)
    assert prob2.n_dofs == 36 and prob2.n_constraints == 28
    assert exact2.shape == (4, 36)
    ids = branch_fn2(exact2)
    np.testing.assert_array_equal(ids, np.array([0, 1, 2, 3]))
    energies = [float(prob2.potential_fn(jnp.asarray(exact2[i]))) for i in range(4)]
    for i in range(4):
        assert float(jnp.max(jnp.abs(prob2.constraint_fn(jnp.asarray(exact2[i]))))) < 1e-13
        assert abs(energies[i] - energies[0]) < 1e-12, f"Non-degenerate branches: {energies}"

    # Compact 9-method branch-coverage check on 1-story Kresling (2 branches)
    rows = run_branch_coverage_benchmark(
        n_stories=1, n_sides=4, beta_cold=3.0, n_replicas=6, beta_min=0.15,
        n_chains=4, n_rounds=160, chmc_steps_per_swap=2, burn_in_rounds=40,
        opt_restarts=8, opt_init_std=0.05, wide_init_std=0.4,
        adam_steps=250, lbfgs_maxiter=150,
        include_strong_baselines=True, global_opt_restarts=16, global_opt_std=0.8,
        pt_rw_steps_per_swap=8, seed=0, verbose=False,
    )
    by_method = {r.method: r for r in rows}
    assert set(by_method.keys()) == {
        "PT-CHMC (DEO)", "RATTLE-CHMC", "RW-MCMC", "Adam (multi)", "L-BFGS-B (multi)",
        "Adam (wide multi)", "L-BFGS-B (wide multi)", "PT-RW-MCMC (DEO)", "L-BFGS-B (global)",
    }
    for name_opt in ("Adam (wide multi)", "L-BFGS-B (wide multi)", "PT-RW-MCMC (DEO)", "L-BFGS-B (global)"):
        assert 0 <= by_method[name_opt].n_branches_found <= 2

    pt = by_method["PT-CHMC (DEO)"]
    assert pt.n_branches_found == 2 and pt.coverage == 1.0
    assert pt.max_constraint_residual < 1e-6
    assert pt.max_tangent_residual is not None and pt.max_tangent_residual < 1e-6
    assert pt.n_self_intersections == 0
    assert pt.round_trips is not None and pt.round_trips > 10

    for local_name in ("RATTLE-CHMC", "RW-MCMC", "Adam (multi)", "L-BFGS-B (multi)"):
        assert by_method[local_name].n_branches_found == 1

    md = format_branch_markdown(rows)
    assert "PT-CHMC (DEO)" in md and "100.0%" in md


def test_reference_ess_and_esjd_penalise_wrong_or_frozen_chains():
    from manifold_chmc.eval import compute_esjd, compute_reference_ess
    from manifold_chmc.eval.benchmarks import _loo_reference_ess

    rng = np.random.default_rng(0)
    good = rng.standard_normal((8, 500))
    ref = rng.standard_normal(20000)
    frozen_shifted = 0.01 * rng.standard_normal((8, 500)) + 1.0  # wrong mean + tiny spread
    frozen_at_mean_8 = 0.01 * rng.standard_normal((8, 500))  # right mean, ~0 spread (8 chains)
    frozen_at_mean_64 = 0.01 * rng.standard_normal((64, 500))  # 64 stuck copies must NOT get 8x ESS!

    assert _loo_reference_ess(good) > 500.0
    assert compute_reference_ess(good, ref) > 500.0
    assert compute_reference_ess(frozen_shifted, ref) < 2.0
    # Pooled-bias fix: systematic variance bias does not shrink with n_chains!
    assert compute_reference_ess(frozen_at_mean_8, ref) < 3.0
    assert compute_reference_ess(frozen_at_mean_64, ref) < 3.0
    assert compute_ess(frozen_shifted) > 1000.0  # raw Geyer ESS is fooled; ESS_ref is not
    assert compute_esjd(good) > 1000.0 * compute_esjd(frozen_at_mean_8)


def test_penalty_sweep_collapse_benchmark(tmp_path):
    rows = run_penalty_sweep_benchmark(
        penalty_ks=(1e4, 1e6, 1e8),
        n_chains=4,
        n_samples=60,
        n_leapfrog=4,
        burn_in=15,
        seed=0,
        verbose=False,
    )
    assert len(rows) == 4
    chmc = rows[0]
    rws = rows[1:]
    assert chmc.method == "RATTLE-CHMC"
    assert chmc.max_constraint_residual < 1e-6
    assert chmc.max_tangent_residual is not None and chmc.max_tangent_residual < 1e-6
    assert chmc.n_self_intersections == 0

    # Tuned RW-MCMC step size and residual scale ~ O(1/sqrt(k_pen)), collapsing exploration
    assert rws[0].step_param > rws[1].step_param > rws[2].step_param
    assert rws[0].max_constraint_residual > rws[1].max_constraint_residual > rws[2].max_constraint_residual
    assert rws[2].obs_std < 0.05 * chmc.obs_std

    md = format_penalty_markdown(rows)
    assert "RATTLE-CHMC" in md and "RW-MCMC" in md
    out_file = tmp_path / "penalty.json"
    save_results_json(out_file, penalty_sweep=rows)
    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    assert len(loaded["penalty_sweep"]) == 4


def test_asymmetric_kresling_tower_distinct_branch_energies():
    prob, _, branch_states, _, _ = build_kresling_tower_problem(
        n_stories=2,
        n_sides=4,
        k_hinge=0.5,
        k_ring_crease=0.25,
        story_hinge_biases=(0.12, -0.06),
        thickness=0.08,
        kappa=2500.0,
    )
    assert prob.n_dofs == 36 and prob.n_constraints == 28
    assert branch_states.shape == (4, 36)

    energies = []
    for i in range(4):
        q_i = jnp.asarray(branch_states[i], dtype=jnp.float64)
        assert float(jnp.max(jnp.abs(prob.constraint_fn(q_i)))) < 1e-11
        energies.append(float(prob.potential_fn(q_i)))

    # Strictly 4 distinct non-degenerate branch energies (CD is minimum, CC is maximum)
    sorted_e = sorted(energies)
    assert min(sorted_e[i + 1] - sorted_e[i] for i in range(3)) > 0.03
    assert int(np.argmin(energies)) == 2  # CD
    assert int(np.argmax(energies)) == 3  # CC


def test_tower_reruns_laplace_and_archived_rows_are_budget_matched():
    from manifold_chmc.eval.tower_reruns import manifold_laplace_probs

    assert np.allclose(manifold_laplace_probs(1), [0.308, 0.692], atol=1e-3)

    def ladder(row):
        return tuple(re.search(rf"{k}=([\d.]+)", row["notes"]).group(1) for k in ("K", "beta_min"))

    p4 = json.loads(Path("docs/phase4_benchmarks.json").read_text(encoding="utf-8"))["branches"]
    s3_file = json.loads(Path("docs/kresling_s3_branches.json").read_text(encoding="utf-8"))
    s3, s3_long = s3_file["branches_s3"], s3_file["pt_chmc_long_run"]
    for rows, name in ((p4, "kresling_s2_n4"), (s3, "kresling_s3_n4")):
        by = {r["method"]: r for r in rows if r["problem_name"] == name}
        pt, rw, lb = (by[m] for m in ("PT-CHMC (DEO)", "PT-RW-MCMC (DEO)", "L-BFGS-B (global)"))
        assert ladder(pt) == ladder(rw)
        assert lb["n_restarts"] >= 2000
        # Eight budget-matched chains are too few for the 3-story occupancies (TV = 0.141),
        # so those are quoted from the 24-chain run, which has to meet the same limit.
        occ = pt if name == "kresling_s2_n4" else s3_long
        assert pt["rhat_height"] < 1.05 and occ["rhat_height"] < 1.05 and occ["tv_vs_laplace"] < 0.10

    (s4,) = json.loads(Path("docs/kresling_s4_branches.json").read_text(encoding="utf-8"))["branches_s4"]
    assert s4["n_branches_found"] == 16 and s4["rhat_height"] < 1.05 and s4["n_self_intersections"] == 0
    assert np.allclose(manifold_laplace_probs(4), s4["manifold_laplace_probs"], atol=1e-6)

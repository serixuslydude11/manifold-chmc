"""Phase 3 Verification: Parallel Tempering RATTLE-CHMC, Detailed Balance & Basin Discovery.

Verifies:
1. Proper inverse-temperature (beta != 1.0) Hamiltonian conservation and exact Boltzmann
   moments on S^1 (regression guard for scaling potential_fn inside rattle_trajectory).
2. Exact Riemannian/Hausdorff surface measure sampling on a non-constant-Jacobian ellipse
   for both single-temperature and parallel-tempering RATTLE-CHMC.
3. Replica-exchange sweep exactness: 2-replica detailed balance (analytical & 100k-trial
   empirical), K = 1/2/4/5 edge cases, NaN/Inf rejection safety, round-trip counting, and
   joint Boltzmann invariance under both DEO and SEO swap schemes.
4. Multi-temperature parallel tempering on a deep asymmetric double-well on S^1
   (beta * dU ~ 15): starting in the metastable basin, single-temperature CHMC stays
   trapped while PT-CHMC matches exact quadrature marginals across all replicas.
5. Real origami bistable snapping on a 4-sided Kresling cell (24 DOFs, 20 constraints,
   elastic diagonals + creases + active VF/EE IPC finite-thickness contact, dU = 9.95,
   beta * dU = 29.8): starting in the deployed state, single-temperature CHMC stays
   trapped while PT-CHMC discovers both deployed and collapsed equilibria with machine-
   precision manifold/tangent residuals, positive round trips, and zero self-intersections.
6. PRNG independence of ``step_jitter`` vs. Metropolis-Hastings accept uniform
   (regression guard against ``fold_in(step_key, 1) == split(step_key, 2)[1]``) and
   unbiased Hausdorff-Boltzmann sampling on a curved asymmetric ellipse at ``step_jitter=0.40``.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import quad

from manifold_chmc.geometry import kresling_dual_state, make_kresling_cell
from manifold_chmc.physics import (
    bar_energy,
    build_contact_pairs,
    dihedral_angles,
    hinge_energy,
    ipc_contact_energy,
    min_panel_distance,
)
from manifold_chmc.samplers import (
    count_round_trips,
    make_beta_ladder,
    project_momentum,
    rattle_trajectory,
    replica_exchange_sweep,
    run_chmc_chains,
    run_parallel_tempering_chmc,
)

jax.config.update("jax_enable_x64", True)


def _circle_constraint(q: jnp.ndarray) -> jnp.ndarray:
    return jnp.array([0.5 * (jnp.sum(q * q) - 1.0)], dtype=q.dtype)


def _exact_circle_moments(u_theta_fn, beta: float):
    """Exact Boltzmann moments E[cos(theta)], E[cos(2*theta)], P(cos(theta) > 0) on S^1."""
    grid = np.linspace(-np.pi, np.pi, 4096)
    u_min = float(np.min(u_theta_fn(grid)))
    w = lambda th: np.exp(-beta * (u_theta_fn(th) - u_min))
    z, _ = quad(w, -np.pi, np.pi, limit=200, epsabs=1e-13, epsrel=1e-13)
    e_cos, _ = quad(lambda th: np.cos(th) * w(th), -np.pi, np.pi, limit=200, epsabs=1e-13, epsrel=1e-13)
    e_cos2, _ = quad(
        lambda th: np.cos(2.0 * th) * w(th), -np.pi, np.pi, limit=200, epsabs=1e-13, epsrel=1e-13
    )
    p_pos, _ = quad(w, -0.5 * np.pi, 0.5 * np.pi, limit=200, epsabs=1e-13, epsrel=1e-13)
    return e_cos / z, e_cos2 / z, p_pos / z


def _chain_se(vals_mn: np.ndarray) -> float:
    """Standard error of the grand mean estimated across M independent chains."""
    chain_means = np.mean(vals_mn, axis=1)
    return float(np.std(chain_means, ddof=1) / np.sqrt(len(chain_means)))


def test_chmc_beta_scaling_and_boltzmann_moments_on_circle():
    def u_fn(q):
        return -(q[0] * q[0] - q[1] * q[1]) - 0.35 * q[0]

    u_theta = lambda th: -np.cos(2.0 * th) - 0.35 * np.cos(th)

    # Verify H_beta conservation at beta = 5.0 with O(dt^2) symplectic scaling
    # (and verify it dramatically beats unscaled integration of U(q)).
    beta_hi = 5.0
    q0 = jnp.array([np.cos(0.4), np.sin(0.4)], dtype=jnp.float64)
    p0 = project_momentum(q0, jnp.array([0.8, 1.1], dtype=jnp.float64), _circle_constraint)
    h0 = float(beta_hi * u_fn(q0) + 0.5 * jnp.sum(p0 * p0))

    def _dH(pot, dt, n_steps):
        qf, pf, ok = rattle_trajectory(q0, p0, pot, _circle_constraint, step_size=dt, n_steps=n_steps)
        assert bool(ok)
        return abs(float(beta_hi * u_fn(qf) + 0.5 * jnp.sum(pf * pf)) - h0)

    dh_coarse = _dH(lambda q: beta_hi * u_fn(q), 0.04, 10)
    dh_fine = _dH(lambda q: beta_hi * u_fn(q), 0.01, 40)
    dh_unscaled = _dH(u_fn, 0.01, 40)
    assert dh_fine < 1e-3, f"Scaled Hamiltonian not conserved at dt=0.01: |dH|={dh_fine}"
    assert dh_fine < dh_coarse / 10.0, f"Expected O(dt^2) scaling: {dh_coarse} -> {dh_fine}"
    assert dh_unscaled > 50.0 * dh_fine, f"Expected unscaled drift >> scaled: {dh_unscaled} vs {dh_fine}"

    # Spread initial points across the circle so both wells are populated even at beta = 5.0
    n_chains = 32
    init_angles = np.linspace(0.0, 2.0 * np.pi, n_chains, endpoint=False)
    q_init = jnp.asarray(np.stack([np.cos(init_angles), np.sin(init_angles)], axis=-1))

    for idx, (beta, dt) in enumerate([(0.3, 0.25), (1.0, 0.20), (3.0, 0.12)]):
        stats = run_chmc_chains(
            q_init,
            u_fn,
            _circle_constraint,
            jax.random.PRNGKey(100 + idx),
            n_samples=600,
            n_chains=n_chains,
            step_size=dt,
            n_leapfrog=6,
            beta=beta,
        )
        assert float(stats.accept_rate) > 0.85
        assert float(stats.max_constraint_residual) < 1e-6
        assert float(stats.max_tangent_residual) < 1e-6

        s = np.asarray(stats.samples[:, 150:, :])
        c1 = s[..., 0]
        c2 = s[..., 0] ** 2 - s[..., 1] ** 2
        ref_c1, ref_c2, _ = _exact_circle_moments(u_theta, beta)
        tol_c1 = max(4.0 * _chain_se(c1), 0.025)
        tol_c2 = max(4.0 * _chain_se(c2), 0.025)
        assert abs(float(np.mean(c1)) - ref_c1) < tol_c1, f"beta={beta}: E[cos]={np.mean(c1):.4f} vs {ref_c1:.4f}"
        assert abs(float(np.mean(c2)) - ref_c2) < tol_c2, f"beta={beta}: E[cos2]={np.mean(c2):.4f} vs {ref_c2:.4f}"


def test_hausdorff_measure_on_ellipse():
    a, b = 2.0, 0.7

    def ellipse_c(q):
        return jnp.array([0.5 * ((q[0] / a) ** 2 + (q[1] / b) ** 2 - 1.0)], dtype=q.dtype)

    zero_u = lambda q: jnp.array(0.0, dtype=q.dtype)

    # Exact arc-length (Hausdorff) E[x^2] != a^2 / 2 = 2.0
    ds = lambda t: np.sqrt((a * np.sin(t)) ** 2 + (b * np.cos(t)) ** 2)
    perim, _ = quad(ds, 0.0, 2.0 * np.pi, epsabs=1e-13, epsrel=1e-13)
    num, _ = quad(lambda t: (a * np.cos(t)) ** 2 * ds(t), 0.0, 2.0 * np.pi, epsabs=1e-13, epsrel=1e-13)
    exact_x2 = num / perim

    q0 = jnp.array([a, 0.0], dtype=jnp.float64)
    sc = run_chmc_chains(
        q0, zero_u, ellipse_c, jax.random.PRNGKey(7), n_samples=700, n_chains=24, step_size=0.18, n_leapfrog=6
    )
    x2_sc = np.asarray(sc.samples[:, 150:, 0]) ** 2
    assert float(sc.max_constraint_residual) < 1e-6
    assert float(sc.max_tangent_residual) < 1e-6
    assert abs(float(np.mean(x2_sc)) - exact_x2) < max(4.0 * _chain_se(x2_sc), 0.05)

    # Also verify parallel tempering with non-uniform betas preserves exact Hausdorff measure
    betas = make_beta_ladder(0.1, 5.0, 4)
    pt = run_parallel_tempering_chmc(
        q0, zero_u, ellipse_c, betas, jax.random.PRNGKey(8), n_rounds=500, n_chains=16, step_size=0.18, n_leapfrog=5
    )
    x2_pt = np.asarray(pt.samples[:, 100:, -1, 0]) ** 2
    assert float(pt.max_constraint_residual) < 1e-6
    assert float(pt.max_tangent_residual) < 1e-6
    assert abs(float(np.mean(x2_pt)) - exact_x2) < max(4.0 * _chain_se(x2_pt), 0.06)
    print(
        f"\n[PHASE 3 HAUSDORFF] ellipse ({a}, {b}): exact E[x^2]={exact_x2:.4f} (angle-unif=2.0000) | "
        f"CHMC={float(np.mean(x2_sc)):.4f} | PT-CHMC={float(np.mean(x2_pt)):.4f}"
    )


def test_replica_exchange_sweep_detailed_balance_and_invariance():
    # 1. make_beta_ladder validation
    ladder = make_beta_ladder(0.2, 5.0, 5)
    assert ladder.shape == (5,)
    np.testing.assert_allclose(float(ladder[0]), 0.2, atol=1e-15)
    np.testing.assert_allclose(float(ladder[-1]), 5.0, atol=1e-15)
    assert make_beta_ladder(0.5, 2.0, 1).tolist() == [2.0]
    with pytest.raises(ValueError):
        make_beta_ladder(2.0, 1.0, 3)
    with pytest.raises(ValueError):
        make_beta_ladder(0.0, 1.0, 3)
    with pytest.raises(ValueError):
        make_beta_ladder(0.1, 1.0, 0)

    # 2. count_round_trips unit checks
    # 4 slots; track walker 0: 0 -> 1 -> 3 -> 2 -> 0 -> 3 -> 0 (2 full round trips)
    labels_seq = np.array(
        [
            [0, 1, 2, 3],
            [1, 0, 2, 3],
            [1, 2, 3, 0],
            [1, 2, 0, 3],
            [0, 1, 2, 3],
            [1, 2, 3, 0],
            [0, 1, 2, 3],
        ]
    )
    assert int(count_round_trips(labels_seq)[0]) == 2
    assert np.all(count_round_trips(np.zeros((5, 1), dtype=int)) == 0)
    # Half trip only: 0 -> 3 -> 2 -> 0 trips = 1 for last row removed -> 0
    assert int(count_round_trips(labels_seq[:3])[0]) == 0

    # 3. Edge cases K = 1, 2, 4, 5 and NaN/Inf safety
    for k in (1, 2, 4, 5):
        qs = jnp.arange(k * 2, dtype=jnp.float64).reshape((k, 2))
        us = jnp.linspace(0.0, float(k), k, dtype=jnp.float64)
        labels = jnp.arange(k, dtype=jnp.int32)
        betas = make_beta_ladder(0.5, 2.0, k)
        for parity in (0, 1):
            qn, un, ln, acc, att = replica_exchange_sweep(qs, us, labels, betas, parity, jax.random.PRNGKey(k))
            assert qn.shape == qs.shape and un.shape == us.shape and ln.shape == labels.shape
            assert acc.shape == (max(k - 1, 0),) and att.shape == (max(k - 1, 0),)
            assert set(np.asarray(ln).tolist()) == set(range(k))
            if k == 2 and parity == 1:
                assert float(att[0]) == 0.0 and float(acc[0]) == 0.0

    # NaN / Inf energies must never trigger a swap
    qs_nan = jnp.array([[1.0, 0.0], [0.0, 1.0]])
    us_nan = jnp.array([jnp.inf, jnp.inf])
    qn, _, _, acc_nan, _ = replica_exchange_sweep(
        qs_nan, us_nan, jnp.array([0, 1]), jnp.array([0.5, 2.0]), 0, jax.random.PRNGKey(0)
    )
    assert float(acc_nan[0]) == 0.0
    np.testing.assert_array_equal(np.asarray(qn), np.asarray(qs_nan))

    # 4. Exact 2-replica detailed balance (analytical identity & 100k empirical trials)
    b0, b1 = 0.4, 2.1
    ua, ub = 3.2, 2.5  # (b0 - b1) * (ua - ub) = -1.7 * 0.7 = -1.19 < 0 (uphill)
    alpha_ab = min(1.0, np.exp((b0 - b1) * (ua - ub)))
    alpha_ba = min(1.0, np.exp((b0 - b1) * (ub - ua)))
    lhs = np.exp(-b0 * ua - b1 * ub) * alpha_ab
    rhs = np.exp(-b0 * ub - b1 * ua) * alpha_ba
    assert np.isclose(lhs, rhs, rtol=1e-14)

    n_trials = 100_000
    keys = jax.random.split(jax.random.PRNGKey(42), n_trials)
    qs_pair = jnp.array([[1.0], [2.0]], dtype=jnp.float64)
    betas_pair = jnp.array([b0, b1], dtype=jnp.float64)
    _, _, _, acc_up, _ = jax.jit(
        jax.vmap(lambda k: replica_exchange_sweep(qs_pair, jnp.array([ua, ub]), jnp.array([0, 1]), betas_pair, 0, k))
    )(keys)
    rate_up = float(jnp.mean(acc_up[:, 0]))
    se_up = np.sqrt(alpha_ab * (1.0 - alpha_ab) / n_trials)
    assert abs(rate_up - alpha_ab) < 4.0 * se_up

    _, _, _, acc_dn, _ = jax.jit(
        jax.vmap(lambda k: replica_exchange_sweep(qs_pair, jnp.array([ub, ua]), jnp.array([0, 1]), betas_pair, 0, k))
    )(keys)
    assert float(jnp.mean(acc_dn[:, 0])) == 1.0

    # 5. Exact joint-measure stationarity under DEO and SEO swaps alone (no CHMC)
    betas = make_beta_ladder(0.3, 4.0, 4)
    u_theta = lambda th: -np.cos(2.0 * th) - 0.5 * np.cos(th)
    grid = np.linspace(-np.pi, np.pi, 10_001)
    rng = np.random.default_rng(123)
    n_ens = 16_000
    q_draw = np.zeros((n_ens, 4, 2), dtype=np.float64)
    u_draw = np.zeros((n_ens, 4), dtype=np.float64)
    for k, bk in enumerate(np.asarray(betas)):
        vals = u_theta(grid)
        pdf = np.exp(-bk * (vals - np.min(vals)))
        cdf = np.cumsum(0.5 * (pdf[:-1] + pdf[1:]) * np.diff(grid))
        cdf = np.concatenate([[0.0], cdf / cdf[-1]])
        th = np.interp(rng.uniform(size=n_ens), cdf, grid)
        q_draw[:, k, 0] = np.cos(th)
        q_draw[:, k, 1] = np.sin(th)
        u_draw[:, k] = u_theta(th)

    q_init_j = jnp.asarray(q_draw)
    u_init_j = jnp.asarray(u_draw)
    labels_init_j = jnp.broadcast_to(jnp.arange(4, dtype=jnp.int32)[None, :], (n_ens, 4))

    for scheme in ("deo", "seo"):
        def apply_swaps(q0, u0, l0, key):
            def body(carry, inputs):
                qs, us, ls = carry
                r_idx, r_key = inputs
                k_sw, k_par = jax.random.split(r_key)
                par = (r_idx % 2) if scheme == "deo" else jax.random.randint(k_par, (), 0, 2)
                qn, un, ln, _, _ = replica_exchange_sweep(qs, us, ls, betas, par, k_sw)
                return (qn, un, ln), None

            rk = jax.random.split(key, 40)
            (qf, _, _), _ = jax.lax.scan(body, (q0, u0, l0), (jnp.arange(40), rk))
            return qf

        e_keys = jax.random.split(jax.random.PRNGKey(9 if scheme == "deo" else 10), n_ens)
        q_after = np.asarray(jax.jit(jax.vmap(apply_swaps))(q_init_j, u_init_j, labels_init_j, e_keys))
        for k, bk in enumerate(np.asarray(betas)):
            ref_c1, ref_c2, _ = _exact_circle_moments(u_theta, float(bk))
            m1 = float(np.mean(q_after[:, k, 0]))
            m2 = float(np.mean(q_after[:, k, 0] ** 2 - q_after[:, k, 1] ** 2))
            assert abs(m1 - ref_c1) < 0.025, f"{scheme} k={k}: E[cos]={m1:.4f} vs {ref_c1:.4f}"
            assert abs(m2 - ref_c2) < 0.025, f"{scheme} k={k}: E[cos2]={m2:.4f} vs {ref_c2:.4f}"


def test_parallel_tempering_deep_double_well_exact_marginals_on_circle():
    def u_fn(q):
        return 1.5 * (1.0 - q[0] * q[0]) - 0.05 * q[0]

    u_theta = lambda th: 1.5 * np.sin(th) ** 2 - 0.05 * np.cos(th)
    q_meta = jnp.array([-1.0, 0.0], dtype=jnp.float64)  # higher-energy metastable basin
    beta_cold = 10.0  # beta * dU = 14.5 from metastable basin

    # Single-temperature cold CHMC remains trapped in metastable basin
    sc = run_chmc_chains(
        q_meta, u_fn, _circle_constraint, jax.random.PRNGKey(1), n_samples=500, n_chains=16, step_size=0.06, n_leapfrog=6, beta=beta_cold
    )
    frac_pos_sc = float(jnp.mean(sc.samples[:, 100:, 0] > 0.0))
    assert frac_pos_sc == 0.0, f"Expected single-temp cold CHMC to stay trapped, got frac_pos={frac_pos_sc}"

    # Parallel tempering (DEO) escapes metastable basin and matches exact marginals across all replicas
    betas = make_beta_ladder(0.25, beta_cold, 6)
    dts = 0.28 / jnp.sqrt(jnp.maximum(betas / 0.25, 1.0))
    pt = run_parallel_tempering_chmc(
        q_meta,
        u_fn,
        _circle_constraint,
        betas,
        jax.random.PRNGKey(2),
        n_rounds=500,
        n_chains=20,
        step_size=dts,
        n_leapfrog=6,
        chmc_steps_per_swap=1,
        swap_scheme="deo",
    )
    assert pt.samples.shape == (20, 500, 6, 2)
    assert float(pt.max_constraint_residual) < 1e-6
    assert float(pt.max_tangent_residual) < 1e-6
    assert np.all(np.asarray(pt.swap_accept_rates) > 0.15)

    rt_total = int(count_round_trips(pt.replica_labels).sum())
    assert rt_total > 100, f"Expected > 100 round trips, got {rt_total}"

    post = np.asarray(pt.samples[:, 150:, :, :])
    for k, bk in enumerate(np.asarray(betas)):
        ref_c1, _, ref_ppos = _exact_circle_moments(u_theta, float(bk))
        emp_c1 = post[:, :, k, 0]
        emp_ppos = (post[:, :, k, 0] > 0.0).astype(np.float64)
        assert abs(float(np.mean(emp_c1)) - ref_c1) < max(4.0 * _chain_se(emp_c1), 0.05), (
            f"k={k} beta={bk:.2f}: E[x]={np.mean(emp_c1):.4f} vs {ref_c1:.4f}"
        )
        assert abs(float(np.mean(emp_ppos)) - ref_ppos) < max(4.0 * _chain_se(emp_ppos), 0.04), (
            f"k={k} beta={bk:.2f}: P(x>0)={np.mean(emp_ppos):.4f} vs {ref_ppos:.4f}"
        )

    # Also verify SEO swap scheme escapes cleanly and satisfies invariants
    pt_seo = run_parallel_tempering_chmc(
        q_meta, u_fn, _circle_constraint, betas, jax.random.PRNGKey(3), n_rounds=250, n_chains=8, step_size=dts, n_leapfrog=5, swap_scheme="seo"
    )
    assert float(pt_seo.max_constraint_residual) < 1e-6
    assert float(pt_seo.max_tangent_residual) < 1e-6
    assert float(jnp.mean(pt_seo.samples[:, 80:, -1, 0] > 0.0)) > 0.3

    _, _, ref_ppos_cold = _exact_circle_moments(u_theta, beta_cold)
    print(
        f"\n[PHASE 3 DOUBLE-WELL S1] beta_cold={beta_cold} (beta*dU=14.5): "
        f"exact P(x>0)={ref_ppos_cold:.3f} | single-temp={frac_pos_sc:.3f} | "
        f"PT-DEO={float(np.mean(post[:, :, -1, 0] > 0.0)):.3f}, "
        f"swap={np.round(np.asarray(pt.swap_accept_rates), 2).tolist()}, round_trips={rt_total}, "
        f"max|c|={float(pt.max_constraint_residual):.2e}, max|Jp|={float(pt.max_tangent_residual):.2e}"
    )


def test_parallel_tempering_kresling_bistable_snapping_with_ipc():
    n = 4
    radius = 1.0
    h_dep, tw_dep = 1.55, 20.0
    dual = kresling_dual_state(n, radius, h_dep, tw_dep)
    assert dual is not None
    h_col, tw_col = dual

    m_dep = make_kresling_cell(n, radius, h_dep, tw_dep)
    m_col = make_kresling_cell(n, radius, h_col, tw_col)

    top_bars, vert_bars, diag_bars = [], [], []
    top_l0, vert_l0, diag_l0 = [], [], []
    for (u, v), l0 in zip(m_dep.bars, m_dep.bar_rest_lengths):
        u, v = int(u), int(v)
        if u < n and v < n:
            continue
        if u >= n and v >= n:
            top_bars.append((u, v))
            top_l0.append(float(l0))
        elif v - u == n:
            vert_bars.append((u, v))
            vert_l0.append(float(l0))
        else:
            diag_bars.append((u, v))
            diag_l0.append(float(l0))

    rigid_bars = jnp.array(top_bars + vert_bars, dtype=jnp.int32)
    rigid_l0 = jnp.array(top_l0 + vert_l0, dtype=jnp.float64)
    diag_bars_j = jnp.array(diag_bars, dtype=jnp.int32)
    diag_l0_j = jnp.array(diag_l0, dtype=jnp.float64)
    bot_ref = jnp.asarray(m_dep.vertices[:n], dtype=jnp.float64)

    chords = jnp.array([[n, n + 2], [n + 1, n + 3]], dtype=jnp.int32)
    chord_l0 = jnp.array([2.0 * radius, 2.0 * radius], dtype=jnp.float64)
    k_chord = jnp.array([200.0, 200.0], dtype=jnp.float64)

    hinges = jnp.asarray(m_dep.hinges, dtype=jnp.int32)
    phi_dep = dihedral_angles(jnp.asarray(m_dep.vertices), hinges)
    phi_col = dihedral_angles(jnp.asarray(m_col.vertices), hinges)
    phi_mid = jnp.arctan2(jnp.sin(phi_dep) + jnp.sin(phi_col), jnp.cos(phi_dep) + jnp.cos(phi_col))
    k_hinge = jnp.full((len(m_dep.hinges),), 0.1, dtype=jnp.float64)
    k_diag = jnp.full((len(diag_bars),), 1500.0, dtype=jnp.float64)
    pairs = build_contact_pairs(m_dep, mollifier_factor=1e-3)

    def constraint_fn(q_flat):
        q = q_flat.reshape((2 * n, 3))
        pin = (q[:n] - bot_ref).reshape(-1)
        diff = q[rigid_bars[:, 1]] - q[rigid_bars[:, 0]]
        bar_c = 0.5 * (jnp.sum(diff * diff, axis=-1) - rigid_l0 * rigid_l0)
        return jnp.concatenate([pin, bar_c], axis=0)

    # Scale kappa ~ O(1 / d_hat^2) (Li et al. 2020) so the barrier remains firm even at beta_min = 0.15
    d_hat_ipc = 0.08
    kappa_ipc = 2500.0

    def potential_fn(q_flat):
        q = q_flat.reshape((2 * n, 3))
        return (
            bar_energy(q, diag_bars_j, diag_l0_j, k_diag)
            + bar_energy(q, chords, chord_l0, k_chord)
            + hinge_energy(q, hinges, phi_mid, k_hinge)
            + ipc_contact_energy(q, pairs, thickness=d_hat_ipc, kappa=kappa_ipc)
        )

    q_dep = jnp.asarray(m_dep.vertices.reshape(-1), dtype=jnp.float64)
    q_col = jnp.asarray(m_col.vertices.reshape(-1), dtype=jnp.float64)
    u_dep = float(potential_fn(q_dep))
    u_col = float(potential_fn(q_col))
    assert abs(u_dep - u_col) < 1e-12
    assert float(jnp.max(jnp.abs(constraint_fn(q_dep)))) < 1e-14
    assert float(jnp.max(jnp.abs(constraint_fn(q_col)))) < 1e-14

    # Verify exact energy barrier along symmetric Kresling snapping path
    l_vert = float(vert_l0[0])
    u_path = []
    for tw in np.linspace(tw_dep, tw_col, 21):
        h = np.sqrt(l_vert * l_vert - 4.0 * radius * radius * np.sin(0.5 * np.deg2rad(tw)) ** 2)
        mt = make_kresling_cell(n, radius, h, tw)
        u_path.append(float(potential_fn(jnp.asarray(mt.vertices.reshape(-1)))))
    barrier = max(u_path) - u_dep
    assert barrier > 9.0

    # Input validation check
    with pytest.raises(ValueError):
        run_parallel_tempering_chmc(q_dep, potential_fn, constraint_fn, [1.0, 2.0], jax.random.PRNGKey(0), swap_scheme="bad")
    with pytest.raises(ValueError):
        run_parallel_tempering_chmc(q_dep, potential_fn, constraint_fn, [1.0, 2.0], jax.random.PRNGKey(0), step_size=[0.1, 0.2, 0.3])

    betas = make_beta_ladder(0.15, 3.0, 6)
    dts = 0.045 / jnp.sqrt(jnp.maximum(betas / 0.15, 1.0))

    pt = run_parallel_tempering_chmc(
        q_dep,
        potential_fn,
        constraint_fn,
        betas,
        jax.random.PRNGKey(0),
        n_rounds=240,
        n_chains=6,
        step_size=dts,
        n_leapfrog=6,
        chmc_steps_per_swap=2,
        swap_scheme="deo",
    )
    assert float(pt.max_constraint_residual) < 1e-6
    assert float(pt.max_tangent_residual) < 1e-6
    assert np.all(np.asarray(pt.swap_accept_rates) > 0.25)
    assert np.all(np.asarray(pt.replica_accept_rates) > 0.75)

    # Verify cached energies match recomputed potential_fn across all swapped final-round samples
    recomp_u = jax.jit(jax.vmap(jax.vmap(potential_fn)))(pt.samples[:, -1, :, :])
    assert float(jnp.max(jnp.abs(recomp_u - pt.energies[:, -1, :]))) < 1e-12

    rt_total = int(count_round_trips(pt.replica_labels).sum())
    assert rt_total > 20

    # Compute mean top-ring height and twist angle in cold post-burn-in samples
    cold = np.asarray(pt.samples[:, 80:, -1, :]).reshape((-1, 2 * n, 3))
    z_cold = np.mean(cold[:, n:, 2], axis=-1)
    base_ang = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    top_ang = np.arctan2(cold[:, n:, 1], cold[:, n:, 0]) - base_ang[None, :]
    twist_cold_deg = np.rad2deg(np.arctan2(np.mean(np.sin(top_ang), axis=-1), np.mean(np.cos(top_ang), axis=-1)))

    h_cut = 0.5 * (h_dep + h_col)
    in_col = z_cold < h_cut
    in_dep = ~in_col
    frac_col_pt = float(np.mean(in_col))
    assert 0.15 < frac_col_pt < 0.85, f"Expected both basins populated, got frac_col={frac_col_pt:.3f}"

    mean_h_dep = float(np.mean(z_cold[in_dep]))
    mean_h_col = float(np.mean(z_cold[in_col]))
    mean_tw_dep = float(np.mean(twist_cold_deg[in_dep]))
    mean_tw_col = float(np.mean(twist_cold_deg[in_col]))
    assert abs(mean_h_dep - h_dep) < 0.06 and abs(mean_tw_dep - tw_dep) < 6.0
    assert abs(mean_h_col - h_col) < 0.06 and abs(mean_tw_col - tw_col) < 6.0

    # Zero panel self-intersections across ALL sampled states (all replicas, chains, rounds)
    vmap_mind = jax.jit(jax.vmap(lambda q: min_panel_distance(q, pairs)))
    min_d_all = float(jnp.min(vmap_mind(pt.samples.reshape((-1, 2 * n, 3)))))
    min_d_cold = float(jnp.min(vmap_mind(jnp.asarray(cold))))
    assert min_d_all > 0.005, f"Panel self-intersection/contact collapse: min_d_all={min_d_all}"
    assert min_d_cold > 0.02, f"Cold panel collapse: min_d_cold={min_d_cold}"

    # Single-temperature cold baseline stays trapped in deployed basin
    sc = run_chmc_chains(
        q_dep,
        potential_fn,
        constraint_fn,
        jax.random.PRNGKey(0),
        n_samples=480,
        n_chains=6,
        step_size=float(dts[-1]),
        n_leapfrog=6,
        beta=3.0,
    )
    z_sc = np.mean(np.asarray(sc.samples[:, 160:, 3 * n + 2 :: 3]), axis=-1)
    frac_col_sc = float(np.mean(z_sc < h_cut))
    assert frac_col_sc == 0.0, f"Expected single-temp cold CHMC trapped, got frac_col={frac_col_sc:.3f}"

    print(
        f"\n[PHASE 3 KRESLING] n=4 (24 DOFs, 20 constraints, barrier dU={barrier:.3f}, beta*dU={3.0*barrier:.1f}):\n"
        f"  single-temp (beta=3.0): acc={float(sc.accept_rate):.3f}, frac_col={frac_col_sc:.3f}\n"
        f"  PT-DEO (K=6, 0.15..3.0): acc={np.round(np.asarray(pt.replica_accept_rates), 2).tolist()}, "
        f"swap={np.round(np.asarray(pt.swap_accept_rates), 2).tolist()}, round_trips={rt_total}\n"
        f"  cold frac_col={frac_col_pt:.3f}, dep=({mean_h_dep:.3f}, {mean_tw_dep:.1f} deg) [ref ({h_dep:.3f}, {tw_dep:.1f})], "
        f"col=({mean_h_col:.3f}, {mean_tw_col:.1f} deg) [ref ({h_col:.3f}, {tw_col:.1f})]\n"
        f"  max|c|={float(pt.max_constraint_residual):.2e}, max|Jp|={float(pt.max_tangent_residual):.2e}, "
        f"min_panel_dist_all={min_d_all:.4f}, min_panel_dist_cold={min_d_cold:.4f}"
    )


def test_step_jitter_prng_independence_and_unbiased_hausdorff():
    """Regression guard: step_jitter key must be independent of MH accept uniform.

    In JAX Threefry, ``jax.random.split(k, 2)[1]`` is bit-for-bit identical to
    ``jax.random.fold_in(k, 1)``, which would correlate large jittered step sizes
    with large MH acceptance thresholds and bias the stationary distribution on
    curved manifolds. Using ``fold_in(step_key, 2)`` removes the collision completely.
    """
    keys = jax.random.split(jax.random.PRNGKey(12345), 512)
    u_acc = np.asarray(jax.vmap(lambda k: jax.random.uniform(jax.random.split(k, 2)[1]))(keys))
    u_bad = np.asarray(jax.vmap(lambda k: jax.random.uniform(jax.random.fold_in(k, 1)))(keys))
    u_good = np.asarray(jax.vmap(lambda k: jax.random.uniform(jax.random.fold_in(k, 2)))(keys))
    assert np.allclose(u_acc, u_bad, atol=0.0, rtol=0.0), "Sanity check: split[1] == fold_in(1)"
    corr_good = float(np.corrcoef(u_acc, u_good)[0, 1])
    assert abs(corr_good) < 0.15, f"Expected independent fold_in(2) stream, got corr={corr_good:.4f}"

    # Asymmetric potential on curved ellipse (a=2.0, b=0.7) at dt=0.35, jitter=0.40
    # so MH accept rate is nontrivial (~0.70) and any jitter/accept correlation causes
    # an O(0.02) bias easily detectable across 32 chains.
    a, b = 2.0, 0.7

    def ellipse_c(q):
        return jnp.array([0.5 * ((q[0] / a) ** 2 + (q[1] / b) ** 2 - 1.0)], dtype=q.dtype)

    def asym_u(q):
        return 0.7 * q[0] + 0.25 * (q[1] ** 2)

    ds = lambda t: np.sqrt((a * np.sin(t)) ** 2 + (b * np.cos(t)) ** 2)
    u_t = lambda t: 0.7 * (a * np.cos(t)) + 0.25 * ((b * np.sin(t)) ** 2)
    w = lambda t: np.exp(-u_t(t)) * ds(t)
    z_exact, _ = quad(w, 0.0, 2.0 * np.pi, epsabs=1e-13, epsrel=1e-13)
    ex_exact, _ = quad(lambda t: (a * np.cos(t)) * w(t), 0.0, 2.0 * np.pi, epsabs=1e-13, epsrel=1e-13)
    ex_exact /= z_exact

    n_chains = 32
    angles = np.linspace(0.0, 2.0 * np.pi, n_chains, endpoint=False)
    q_init = jnp.asarray(np.stack([a * np.cos(angles), b * np.sin(angles)], axis=-1), dtype=jnp.float64)
    stats = run_chmc_chains(
        q_init,
        asym_u,
        ellipse_c,
        jax.random.PRNGKey(99),
        n_samples=600,
        n_chains=n_chains,
        step_size=0.35,
        n_leapfrog=4,
        beta=1.0,
        step_jitter=0.40,
    )
    acc = float(stats.accept_rate)
    assert 0.35 < acc < 0.90, f"Expected nontrivial MH rejection rate to exercise jitter, got acc={acc:.3f}"
    assert float(stats.max_constraint_residual) < 1e-6
    assert float(stats.max_tangent_residual) < 1e-6

    x_post = np.asarray(stats.samples[:, 150:, 0])
    ex_hat = float(np.mean(x_post))
    se = _chain_se(x_post)
    err = abs(ex_hat - ex_exact)
    tol = max(3.5 * se, 0.025)
    assert err < tol, (
        f"Biased E[x] with step_jitter=0.40: hat={ex_hat:.5f} +/- {se:.5f} vs exact={ex_exact:.5f} "
        f"(z={err / max(se, 1e-12):.2f})"
    )
    print(
        f"\n[STEP-JITTER PRNG] corr(split[1], fold_in(2))={corr_good:+.4f}, acc={acc:.3f}, "
        f"E[x]={ex_hat:.5f} +/- {se:.5f} vs exact={ex_exact:.5f} (z={(ex_hat - ex_exact)/se:+.2f})"
    )

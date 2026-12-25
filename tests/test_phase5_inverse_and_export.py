"""Phase 5 Verification: Inverse Design (IFT & Free-Energy Gradients), SVG/STL Export & 3D Plots.

Verifies:
1. Exact Implicit Function Theorem (IFT) constrained equilibrium solver, implicit Jacobian
   dq*/dtheta, and adjoint gradient dL(q*(theta), theta)/dtheta against central finite
   differences on both a parameterized ellipse (theta in both U and c) and a 24-DOF
   constrained Kresling origami cell with active VF/EE IPC contact.
2. Exact thermodynamic free-energy gradients grad_theta F_k = E_k[grad_theta U_theta(q)]
   and bounded KL basin-occupancy gradients against exact SciPy quadrature on S^1.
3. End-to-end optax inverse design:
   - Free-energy occupancy programming on a bistable Kresling cell via PT-CHMC (no
     differentiation through discrete MH accept/reject steps).
   - Zero-thickness vs. finite-thickness IPC+IFT comparison at cardstock thickness: without
     contact the collapsed panels cross, with the barrier they do not, and evaluating the
     zero-thickness design in thin sheet does not let panels jump through each other.
4. Isometric 2D unfolding (< 1e-12 length error), printable SVG cut-fold patterns (valid XML,
   cylindrical seam cuts & glue tabs), watertight solid STL meshes (trimesh verified),
   and interactive Plotly 3D animations across Miura-ori, Kresling, and cylindrical stents.
"""

from __future__ import annotations

from pathlib import Path
import xml.etree.ElementTree as ET

import jax
import jax.numpy as jnp
import numpy as np
from scipy.integrate import quad
import trimesh

from manifold_chmc.design import (
    basin_kl_gradient,
    free_energy_diff_gradient,
    free_energy_gradient,
    implicit_equilibrium_grad,
    implicit_equilibrium_jacobian,
    optimize_kresling_free_energy,
    optimize_kresling_thickness_ift,
    optimize_stent_thickness_ift,
    solve_constrained_equilibrium,
)
from manifold_chmc.eval import (
    generate_all_figures,
    plot_benchmark_summary,
    plot_folding_animation_3d,
    plot_origami_mesh_3d,
)
from manifold_chmc.geometry import (
    export_stl_mesh,
    export_svg_pattern,
    kresling_dual_state,
    make_cylindrical_stent,
    make_kresling_cell,
    make_kresling_tower,
    make_miura_ori_tessellation,
)
from manifold_chmc.physics import (
    bar_energy,
    build_contact_pairs,
    dihedral_angles,
    hinge_energy,
    ipc_contact_energy,
)
from manifold_chmc.samplers import make_beta_ladder, run_parallel_tempering_chmc

jax.config.update("jax_enable_x64", True)


def test_ift_equilibrium_and_adjoint_grad_vs_finite_diff():
    # 1. Parameterized ellipse: theta = (a, b, tx, ty) enters BOTH constraint c(q, theta) and U(q, theta)
    def ell_c(q, th):
        return jnp.array([0.5 * ((q[0] / th[0]) ** 2 + (q[1] / th[1]) ** 2 - 1.0)], dtype=q.dtype)

    def ell_u(q, th):
        return 0.5 * ((q[0] - th[2]) ** 2 + (q[1] - th[3]) ** 2)

    def ell_loss(q, th):
        return q[0] ** 3 + 0.4 * q[1] * th[2] + 0.2 * jnp.sum(th * th)

    th0 = jnp.array([1.8, 0.9, 2.4, 1.3], dtype=jnp.float64)
    q_init = jnp.array([1.2, 0.7], dtype=jnp.float64)
    eq = solve_constrained_equilibrium(q_init, th0, ell_u, ell_c)
    assert eq.converged
    assert eq.stationarity_residual < 1e-11
    assert eq.constraint_residual < 1e-12
    assert eq.min_reduced_hessian_eig > 0.0

    jac_ift = np.asarray(implicit_equilibrium_jacobian(eq.q_star, eq.lam_star, th0, ell_u, ell_c))
    grad_ift = np.asarray(implicit_equilibrium_grad(eq.q_star, eq.lam_star, th0, ell_u, ell_c, ell_loss))

    eps = 1e-6
    jac_fd = np.zeros_like(jac_ift)
    grad_fd = np.zeros_like(grad_ift)
    for j in range(4):
        e = np.zeros(4, dtype=np.float64)
        e[j] = eps
        ep = solve_constrained_equilibrium(eq.q_star, th0 + e, ell_u, ell_c)
        em = solve_constrained_equilibrium(eq.q_star, th0 - e, ell_u, ell_c)
        assert ep.converged and em.converged
        jac_fd[:, j] = (np.asarray(ep.q_star) - np.asarray(em.q_star)) / (2.0 * eps)
        lp = float(ell_loss(ep.q_star, th0 + e))
        lm = float(ell_loss(em.q_star, th0 - e))
        grad_fd[j] = (lp - lm) / (2.0 * eps)

    np.testing.assert_allclose(jac_ift, jac_fd, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(grad_ift, grad_fd, rtol=1e-6, atol=1e-7)

    # 2. 24-DOF constrained Kresling cell with theta in constraint (vertical length),
    #    elastic diagonal length, crease rest angle, and active VF/EE IPC contact
    n = 4
    h_dep, tw_dep = 1.55, 20.0
    h_col, tw_col = kresling_dual_state(n, 1.0, h_dep, tw_dep)
    m_dep = make_kresling_cell(n, 1.0, h_dep, tw_dep)
    m_col = make_kresling_cell(n, 1.0, h_col, tw_col)
    pairs = build_contact_pairs(m_dep, mollifier_factor=1e-3)

    top_b, top_l, vert_b, vert_l, diag_b, diag_l = [], [], [], [], [], []
    for (u, v), l0 in zip(m_dep.bars, m_dep.bar_rest_lengths):
        u, v = int(u), int(v)
        if u < n and v < n:
            continue
        if u >= n and v >= n:
            top_b.append((u, v)); top_l.append(float(l0))
        elif v - u == n:
            vert_b.append((u, v)); vert_l.append(float(l0))
        else:
            diag_b.append((u, v)); diag_l.append(float(l0))

    top_bj, top_lj = jnp.array(top_b, dtype=jnp.int32), jnp.array(top_l)
    vert_bj, vert_lj = jnp.array(vert_b, dtype=jnp.int32), jnp.array(vert_l)
    diag_bj, diag_lj = jnp.array(diag_b, dtype=jnp.int32), jnp.array(diag_l)
    bot_ref = jnp.asarray(m_dep.vertices[:n])
    chords = jnp.array([[n, n + 2], [n + 1, n + 3]], dtype=jnp.int32)
    hinges = jnp.asarray(m_dep.hinges, dtype=jnp.int32)
    phi0 = dihedral_angles(jnp.asarray(m_dep.vertices), hinges)

    def kres_c(q_flat, th):
        q = q_flat.reshape((8, 3))
        pin = (q[:4] - bot_ref).reshape(-1)
        dt = q[top_bj[:, 1]] - q[top_bj[:, 0]]
        dv = q[vert_bj[:, 1]] - q[vert_bj[:, 0]]
        lv = vert_lj + th[0]
        return jnp.concatenate(
            [pin, 0.5 * (jnp.sum(dt * dt, axis=-1) - top_lj**2), 0.5 * (jnp.sum(dv * dv, axis=-1) - lv**2)]
        )

    # Use thickness = 0.25 > min_d_col (0.16) so IPC VF/EE barrier is actively differentiated inside IFT
    def kres_u(q_flat, th):
        q = q_flat.reshape((8, 3))
        return (
            bar_energy(q, diag_bj, diag_lj + th[1], jnp.full((4,), 1000.0))
            + bar_energy(q, chords, jnp.array([2.0, 2.0]), jnp.array([200.0, 200.0]))
            + hinge_energy(q, hinges, phi0 + th[2], jnp.full((len(m_dep.hinges),), 1.0))
            + ipc_contact_energy(q, pairs, thickness=0.25, kappa=100.0)
        )

    def kres_loss(q_flat, th):
        q = q_flat.reshape((8, 3))
        return jnp.mean(q[4:, 2]) + 0.1 * kres_u(q_flat, th) + 0.3 * jnp.sum(th * th)

    th_k = jnp.array([0.02, -0.01, 0.15], dtype=jnp.float64)
    eq_k = solve_constrained_equilibrium(jnp.asarray(m_col.vertices.reshape(-1)), th_k, kres_u, kres_c)
    assert eq_k.converged and eq_k.stationarity_residual < 1e-9 and eq_k.constraint_residual < 1e-11
    assert float(ipc_contact_energy(eq_k.q_star.reshape((8, 3)), pairs, thickness=0.25, kappa=100.0)) > 0.0

    g_ift = np.asarray(implicit_equilibrium_grad(eq_k.q_star, eq_k.lam_star, th_k, kres_u, kres_c, kres_loss))
    eps_k = 1e-5
    g_fd = np.zeros(3, dtype=np.float64)
    for j in range(3):
        e = np.zeros(3, dtype=np.float64)
        e[j] = eps_k
        ep = solve_constrained_equilibrium(eq_k.q_star, th_k + e, kres_u, kres_c)
        em = solve_constrained_equilibrium(eq_k.q_star, th_k - e, kres_u, kres_c)
        assert ep.converged and em.converged
        g_fd[j] = (float(kres_loss(ep.q_star, th_k + e)) - float(kres_loss(em.q_star, th_k - e))) / (2.0 * eps_k)

    max_err = float(np.max(np.abs(g_ift - g_fd)))
    print(f"\n[PHASE 5 IFT] 24-DOF Kresling (active IPC) IFT vs FD: max_err={max_err:.3e}, g_ift={np.round(g_ift, 6)}")
    np.testing.assert_allclose(g_ift, g_fd, rtol=1e-4, atol=1e-5)


def test_free_energy_and_kl_gradients_vs_exact_quadrature():
    def circle_c(q):
        return jnp.array([0.5 * (jnp.sum(q * q) - 1.0)], dtype=q.dtype)

    def u_theta(q, th):
        return 1.5 * (1.0 - q[0] * q[0]) + th[0] * q[0] + th[1] * (q[0] * q[0])

    beta = 4.0
    th0 = jnp.array([-0.15, 0.2], dtype=jnp.float64)
    p_target = 0.85

    def exact_free_energies(th_np):
        def f_basin(lo, hi):
            grid = np.linspace(lo, hi, 2048)
            u_vals = 1.5 * np.sin(grid) ** 2 + th_np[0] * np.cos(grid) + th_np[1] * np.cos(grid) ** 2
            u_min = float(np.min(u_vals))
            z, _ = quad(
                lambda a: np.exp(-beta * (1.5 * np.sin(a) ** 2 + th_np[0] * np.cos(a) + th_np[1] * np.cos(a) ** 2 - u_min)),
                lo, hi, epsabs=1e-13, epsrel=1e-13,
            )
            return u_min - np.log(z) / beta

        fa = f_basin(0.5 * np.pi, 1.5 * np.pi)
        fb = f_basin(-0.5 * np.pi, 0.5 * np.pi)
        pb = 1.0 / (1.0 + np.exp(beta * (fb - fa)))
        kl = p_target * np.log(p_target / pb) + (1.0 - p_target) * np.log((1.0 - p_target) / (1.0 - pb))
        return fa, fb, pb, kl

    eps = 1e-5
    th_np = np.asarray(th0)
    fa0, fb0, pb0, _ = exact_free_energies(th_np)
    g_fa_exact, g_fb_exact, g_kl_exact = np.zeros(2), np.zeros(2), np.zeros(2)
    for j in range(2):
        e = np.zeros(2); e[j] = eps
        fap, fbp, _, klp = exact_free_energies(th_np + e)
        fam, fbm, _, klm = exact_free_energies(th_np - e)
        g_fa_exact[j] = (fap - fam) / (2.0 * eps)
        g_fb_exact[j] = (fbp - fbm) / (2.0 * eps)
        g_kl_exact[j] = (klp - klm) / (2.0 * eps)

    # Sample with PT-CHMC
    betas = make_beta_ladder(0.25, beta, 5)
    dts = 0.25 / jnp.sqrt(jnp.maximum(betas / 0.25, 1.0))
    pt = run_parallel_tempering_chmc(
        jnp.array([-1.0, 0.0]), lambda q: u_theta(q, th0), circle_c, betas,
        jax.random.PRNGKey(42), n_rounds=450, n_chains=16, step_size=dts, n_leapfrog=5,
    )
    cold = np.asarray(pt.samples[:, 120:, -1, :]).reshape((-1, 2))
    mask_b = cold[:, 0] > 0.0
    pb_est = float(np.mean(mask_b))

    g_fa_mc = np.asarray(free_energy_gradient(cold[~mask_b], th0, u_theta))
    g_fb_mc = np.asarray(free_energy_gradient(cold[mask_b], th0, u_theta))
    g_df_mc = np.asarray(free_energy_diff_gradient(cold[~mask_b], cold[mask_b], th0, u_theta))
    g_kl_mc = np.asarray(basin_kl_gradient(cold[~mask_b], cold[mask_b], pb_est, p_target, beta, th0, u_theta))

    np.testing.assert_allclose(g_fa_mc, g_fa_exact, atol=0.04)
    np.testing.assert_allclose(g_fb_mc, g_fb_exact, atol=0.04)
    np.testing.assert_allclose(g_df_mc, g_fb_exact - g_fa_exact, atol=0.05)
    np.testing.assert_allclose(g_kl_mc, g_kl_exact, atol=0.15)

    # Exact weighted free_energy_gradient check
    pts = jnp.array([[1.0, 0.0], [-1.0, 0.0]])
    w = jnp.array([1.0, 3.0])
    gw = np.asarray(free_energy_gradient(pts, th0, u_theta, weights=w))
    # grad_th U = (q0, q0^2) -> weighted mean = (1*1 + 3*(-1))/4 = -0.5, (1+3)/4 = 1.0
    np.testing.assert_allclose(gw, np.array([-0.5, 1.0]), atol=1e-14)
    print(
        f"\n[PHASE 5 FREE-ENERGY] S1 grad_dF: MC={np.round(g_df_mc, 4)} vs exact={np.round(g_fb_exact - g_fa_exact, 4)} | "
        f"grad_KL: MC={np.round(g_kl_mc, 4)} vs exact={np.round(g_kl_exact, 4)}"
    )


def test_kresling_free_energy_and_thickness_ift_inverse_design():
    # 1. Free-energy basin-occupancy programming via PT-CHMC + optax
    fe = optimize_kresling_free_energy(
        target_prob_col=0.80, n_opt_steps=6, learning_rate=0.05,
        n_chains=4, n_rounds=140, burn_in_rounds=40, seed=0, verbose=False,
    )
    assert fe.final_prob_b > fe.init_prob_b + 0.12
    assert 0.62 < fe.final_prob_b < 0.98
    assert float(fe.final_pt_stats.max_constraint_residual) < 1e-6
    assert float(fe.final_pt_stats.max_tangent_residual) < 1e-6
    assert fe.final_min_panel_distance > 0.05

    # 2. Zero-thickness vs. contact-aware design for 0.3 mm cardstock
    from manifold_chmc.design import evaluate_kresling_under_thick_physics
    from manifold_chmc.design.inverse import CARDSTOCK_THICKNESS

    r_zero = optimize_kresling_thickness_ift(kappa=0.0, name="zero_thickness", verbose=False)
    r_thick = optimize_kresling_thickness_ift(name="finite_thickness", verbose=False)
    for r in (r_zero, r_thick):
        assert r.max_constraint_residual < 1e-10
        assert r.history.grad_norms[-1] < 1e-3  # the optimizer really converged
    assert r_zero.n_panel_crossings_col > 0  # no contact in the model, so panels pass through
    assert r_thick.n_panel_crossings_col == 0
    assert r_thick.min_panel_distance_col > 0.5 * CARDSTOCK_THICKNESS
    assert r_thick.stroke > 0.70 and abs(r_thick.energy_gap) < 0.05

    # Same cardstock model for both designs. With too large design steps the zero-thickness design
    # used to tunnel here: 16 crossings, a gap of +0.08 and converged = True.
    ev_k_zero = evaluate_kresling_under_thick_physics(r_zero.theta_opt)
    ev_k_ipc = evaluate_kresling_under_thick_physics(r_thick.theta_opt)
    for ev in (ev_k_zero, ev_k_ipc):
        assert ev["converged"] and ev["n_panel_crossings"] == 0
        assert ev["min_reduced_hessian_eig"] > 0.0  # both states of both designs are stable
    assert ev_k_zero["energy_gap"] > 10.0
    np.testing.assert_allclose(ev_k_ipc["energy_gap"], r_thick.energy_gap, atol=1e-6)

    # Snap path of the starting design. With rigid verticals and square ends the diagonal is longest
    # at a twist of 45 degrees: L^2 = L_vert^2 + 2 sqrt(2).
    from manifold_chmc.design import kresling_snap_path

    path = kresling_snap_path(np.zeros(3), n_steps=8)
    v = make_kresling_cell(4, 1.0, 1.55, 20.0).vertices
    l_vert, l_diag = np.linalg.norm(v[4] - v[0]), np.linalg.norm(v[5] - v[0])
    geometric = np.sqrt(l_vert**2 + 2.0 * np.sqrt(2.0)) / l_diag - 1.0
    np.testing.assert_allclose(path["max_diagonal_stretch"], geometric, rtol=0.02)
    assert path["n_panel_crossings"] == 0 and path["end_energy_error"] < 1e-6
    assert path["barrier_to_collapse"] > 5.0 and path["barrier_to_deploy"] > 5.0

    # Odd-sided Kresling (n_sides=5) regression check for non-diametral chord rest lengths
    r_pent = optimize_kresling_thickness_ift(
        thickness=0.12, kappa=500.0, n_sides=5, h_dep_init=1.65, tw_dep_init=20.0,
        n_opt_steps=2, name="pent_check", verbose=False,
    )
    assert r_pent.max_constraint_residual < 1e-10 and r_pent.stroke > 0.2
    print(
        f"\n[PHASE 5 DESIGN] Free-Energy P_col: {fe.init_prob_b:.3f} -> {fe.final_prob_b:.3f} (target=0.80, "
        f"min_d={fe.final_min_panel_distance:.4f}) | "
        f"IFT Zero min_d_col={r_zero.min_panel_distance_col:.4f} (stroke={r_zero.stroke:.3f}) vs "
        f"IFT Finite min_d_col={r_thick.min_panel_distance_col:.4f} (stroke={r_thick.stroke:.3f})"
    )


def test_svg_stl_exports_and_plotly_visualizers(tmp_path: Path):
    meshes = [
        ("miura_2x2", make_miura_ori_tessellation(2, 2, fold_angle_deg=35.0), 0, (10, 14)),
        ("kresling_s2", make_kresling_tower(2, 4, story_height=1.2, twist_deg=25.0), 2, (12, 8)),
        ("stent_wb", make_cylindrical_stent(6, 1, deployment_angle_deg=35.0, branch="waterbomb"), 1, (18, 24)),
        ("stent_pl", make_cylindrical_stent(6, 2, deployment_angle_deg=35.0, branch="pleated"), 3, (18, 18)),
    ]
    for name, mesh, expected_min_tabs, (exp_m, exp_v) in meshes:
        svg_info = export_svg_pattern(mesh, tmp_path / f"{name}.svg", title=name)
        assert svg_info.max_length_error < 1e-12
        assert svg_info.width_mm > 10.0 and svg_info.height_mm > 10.0
        assert svg_info.n_cut_edges > 0
        assert svg_info.n_mountain_edges == exp_m, f"{name}: M={svg_info.n_mountain_edges} vs {exp_m}"
        assert svg_info.n_valley_edges == exp_v, f"{name}: V={svg_info.n_valley_edges} vs {exp_v}"
        if expected_min_tabs == 0:
            assert svg_info.n_glue_tabs == 0
        else:
            assert svg_info.n_glue_tabs >= expected_min_tabs
        if name == "stent_wb":
            # Exact minimum-area horizontal strip: 12*40=480mm wide, 2*40=80mm tall (+margins/tab/footer)
            assert svg_info.width_mm > 480.0 and svg_info.height_mm < 130.0

        root = ET.fromstring(svg_info.path.read_text(encoding="utf-8"))
        ids = {elem.attrib.get("id") for elem in root.iter() if "id" in elem.attrib}
        assert {"panels", "cut_lines", "mountain_folds", "valley_folds", "annotations"}.issubset(ids)

        stl_info = export_stl_mesh(mesh, tmp_path / f"{name}.stl", panel_thickness=0.04, scale_mm=40.0)
        assert stl_info.is_watertight
        assert stl_info.volume_mm3 > 0.0
        loaded = trimesh.load(str(stl_info.path))
        assert loaded.is_watertight
        assert loaded.volume > 0.0
        assert len(loaded.faces) == stl_info.n_faces

        # Zero-thickness surface STL check
        surf_info = export_stl_mesh(mesh, tmp_path / f"{name}_surf.stl", panel_thickness=0.0)
        assert surf_info.n_faces == len(mesh.triangles)

    # Plotly 3D static mesh & folding animation HTML export
    stent = make_cylindrical_stent(6, 1, deployment_angle_deg=35.0, branch="pleated")
    fig_static = plot_origami_mesh_3d(stent, save_html=tmp_path / "stent_static.html")
    assert len(fig_static.data) == 4
    assert (tmp_path / "stent_static.html").stat().st_size > 1000

    traj = np.stack(
        [make_cylindrical_stent(6, 1, deployment_angle_deg=a, branch="pleated").vertices for a in (20.0, 45.0, 70.0)],
        axis=0,
    )
    fig_anim = plot_folding_animation_3d(
        stent, traj, frame_labels=["20 deg", "45 deg", "70 deg"], save_html=tmp_path / "stent_anim.html"
    )
    assert len(fig_anim.frames) == 3
    assert (tmp_path / "stent_anim.html").stat().st_size > 1000

    p4_json = Path("docs/phase4_benchmarks.json")
    if p4_json.exists():
        fig_p4 = plot_benchmark_summary(p4_json, save_html=tmp_path / "p4.html")
        assert len(fig_p4.data) >= 4
        assert (tmp_path / "p4.html").stat().st_size > 1000


def test_stent_ift_inverse_design_zero_vs_finite_thickness():
    # 1. Exact IFT gradient vs central finite differences on 60-DOF stent with active VF/EE IPC
    m_dep = make_cylindrical_stent(4, 1, a=1.0, b=1.0, deployment_angle_deg=35.0, branch="waterbomb")
    n_verts = len(m_dep.vertices)
    q_ref = jnp.asarray(m_dep.vertices, dtype=jnp.float64)
    com_ref = jnp.mean(q_ref, axis=0)
    bars_j = jnp.asarray(m_dep.bars, dtype=jnp.int32)
    l0_j = jnp.asarray(m_dep.bar_rest_lengths, dtype=jnp.float64)
    hinges_j = jnp.asarray(m_dep.hinges, dtype=jnp.int32)
    k_hinge_j = jnp.full((len(m_dep.hinges),), 1.0, dtype=jnp.float64)
    phi_dep = dihedral_angles(q_ref, hinges_j)
    pairs = build_contact_pairs(m_dep, mollifier_factor=1e-3)

    edge_lens = np.linalg.norm(m_dep.vertices[m_dep.hinges[:, 2]] - m_dep.vertices[m_dep.hinges[:, 1]], axis=-1)
    m_mid = jnp.asarray(np.isclose(edge_lens, 1.0, atol=1e-3), dtype=jnp.float64)
    m_diag = jnp.asarray(np.isclose(edge_lens, np.sqrt(2.0), atol=1e-3), dtype=jnp.float64)
    m_vert = jnp.asarray(np.isclose(edge_lens, 2.0, atol=1e-3), dtype=jnp.float64)

    def stent_c(q_flat, th):
        del th
        q = q_flat.reshape((n_verts, 3))
        diff = q[bars_j[:, 1]] - q[bars_j[:, 0]]
        bar_c = 0.5 * (jnp.sum(diff * diff, axis=-1) - l0_j * l0_j)
        trans = jnp.mean(q - q_ref, axis=0)
        rot = jnp.mean(jnp.cross(q_ref - com_ref, q - q_ref), axis=0)
        return jnp.concatenate([bar_c, trans, rot], axis=0)

    def stent_u(q_flat, th):
        q = q_flat.reshape((n_verts, 3))
        rest_a = phi_dep + th[0] * m_mid + th[1] * m_diag + th[2] * m_vert
        return hinge_energy(q, hinges_j, rest_a, k_hinge_j) + ipc_contact_energy(
            q, pairs, thickness=0.25, kappa=500.0
        )

    def stent_loss(q_flat, th):
        q = q_flat.reshape((n_verts, 3))
        return jnp.mean(q[:, 0] ** 2 + q[:, 1] ** 2) + 0.03 * jnp.sum(th * th)

    th_t = jnp.array([-1.2, 1.3, -1.0], dtype=jnp.float64)
    eq = solve_constrained_equilibrium(q_ref.reshape(-1), th_t, stent_u, stent_c)
    assert eq.converged and eq.constraint_residual < 1e-12 and eq.stationarity_residual < 1e-9
    assert float(ipc_contact_energy(eq.q_star.reshape((n_verts, 3)), pairs, thickness=0.25, kappa=500.0)) > 0.0

    g_ift = np.asarray(implicit_equilibrium_grad(eq.q_star, eq.lam_star, th_t, stent_u, stent_c, stent_loss))
    eps = 1e-6
    g_fd = np.zeros(3, dtype=np.float64)
    for j in range(3):
        e = np.zeros(3, dtype=np.float64)
        e[j] = eps
        ep = solve_constrained_equilibrium(eq.q_star, th_t + e, stent_u, stent_c)
        em = solve_constrained_equilibrium(eq.q_star, th_t - e, stent_u, stent_c)
        assert ep.converged and em.converged
        g_fd[j] = (float(stent_loss(ep.q_star, th_t + e)) - float(stent_loss(em.q_star, th_t - e))) / (2.0 * eps)
    np.testing.assert_allclose(g_ift, g_fd, rtol=1e-6, atol=1e-7)

    # 2. End-to-end zero-thickness (panels cross) vs. finite-thickness IPC crimping, thick panels
    s_zero = optimize_stent_thickness_ift(
        thickness=0.25, kappa=0.0, n_circ=4, n_opt_steps=25, name="stent_zero", verbose=False
    )
    s_thick = optimize_stent_thickness_ift(
        thickness=0.25, kappa=500.0, n_circ=4, n_opt_steps=25, name="stent_finite", verbose=False
    )
    assert s_zero.max_constraint_residual < 1e-10
    assert s_thick.max_constraint_residual < 1e-10
    # Zero-thickness crushes panels through the axis (min_d -> 0, inverted vertical crease > +120 deg)
    assert s_zero.min_panel_distance_during_opt < 0.02
    assert s_zero.vert_dihedral_deg_crimped > 120.0
    # Finite-thickness achieves strong compaction (>30% outer area) while preserving full physical clearance
    assert s_thick.area_compaction_pct > 30.0
    assert s_thick.min_panel_distance_crimped > 0.22
    assert s_thick.min_panel_distance_during_opt > 0.22
    assert s_thick.vert_dihedral_deg_crimped < -140.0
    assert s_zero.n_path_crossings > 0 and s_thick.n_path_crossings == 0
    assert s_thick.q_trajectory.shape == (26, 20, 3)

    # 3. Both designs in the same thick-panel model
    from manifold_chmc.design import evaluate_stent_under_thick_physics

    ev_zero = evaluate_stent_under_thick_physics(s_zero.theta_opt, thickness=0.25, kappa=500.0, n_circ=4)
    ev_ipc = evaluate_stent_under_thick_physics(s_thick.theta_opt, thickness=0.25, kappa=500.0, n_circ=4)
    assert ev_zero["converged"] and ev_ipc["converged"]
    assert ev_zero["n_panel_crossings"] == ev_ipc["n_panel_crossings"] == 0
    assert ev_ipc["true_objective_loss"] < ev_zero["true_objective_loss"] - 0.10
    assert ev_zero["actuation_norm_sq"] > 1.8 * ev_ipc["actuation_norm_sq"]
    assert ev_zero["ipc_contact_energy"] > 3.0 * ev_ipc["ipc_contact_energy"]


def test_publication_static_figures_generation(tmp_path: Path):
    req = [
        Path("docs/phase4_benchmarks.json"),
        Path("docs/penalty_sweep.json"),
        Path("exports/phase5_results.json"),
        Path("exports/stent_design_results.json"),
    ]
    if all(p.exists() for p in req):
        outs = generate_all_figures(out_dir=tmp_path)
        assert len(outs) >= 6
        for _, (png_p, svg_p) in outs.items():
            assert png_p.exists() and png_p.stat().st_size > 20_000
            assert svg_p.exists() and svg_p.stat().st_size > 10_000


def test_quadratic_contact_inverse_design_and_cardstock_pack(tmp_path: Path):
    from manifold_chmc.geometry import export_cardstock_print_pack_pdf

    # 1. Quadratic soft-contact penalty path inside Kresling IFT optimizer
    res_q = optimize_kresling_thickness_ift(
        thickness=0.16,
        kappa=500.0,
        contact_model="quadratic",
        n_opt_steps=2,
        name="kresling_quad_smoke",
        verbose=False,
    )
    assert res_q.max_constraint_residual < 1e-10
    assert res_q.stroke > 0.40
    assert res_q.min_panel_distance_col > 0.10

    # 2. 1:1 calibrated cardstock PDF print pack export
    pdf_out = export_cardstock_print_pack_pdf(
        tmp_path / "cardstock_pack.pdf", phase5_json="exports/phase5_results.json"
    )
    assert pdf_out.exists() and pdf_out.stat().st_size > 30_000
    assert pdf_out.read_bytes().startswith(b"%PDF-")


def test_deliverables_generation_deck_poster_overleaf_preview(tmp_path: Path):
    import zipfile
    from manifold_chmc.eval import (
        build_overleaf_bundle_zip,
        build_paper_preview_html,
        build_poster_48x36,
        build_presentation_deck_html,
    )

    deck_p = build_presentation_deck_html(out_path=tmp_path / "deck.html", repo_root=".")
    assert deck_p.exists() and deck_p.stat().st_size > 100_000
    deck_txt = deck_p.read_text(encoding="utf-8")
    assert deck_txt.count('<section class="slide') == 16
    assert deck_txt.count("data:image/png;base64,") == 7

    pdf_p, png_p, svg_p = build_poster_48x36(out_stem=tmp_path / "poster", repo_root=".")
    assert pdf_p.exists() and pdf_p.read_bytes().startswith(b"%PDF-")
    assert png_p.exists() and png_p.stat().st_size > 200_000
    assert svg_p.exists() and svg_p.stat().st_size > 200_000

    zip_p = build_overleaf_bundle_zip(out_path=tmp_path / "overleaf.zip", repo_root=".")
    with zipfile.ZipFile(zip_p) as zf:
        names = set(zf.namelist())
        assert "main.tex" in names
        assert "figures/fig6_extensions_validation.png" in names
        assert "figures/fig7_advanced_physics_and_logic.png" in names

    prev_p = build_paper_preview_html(out_path=tmp_path / "preview.html", repo_root=".")
    assert prev_p.exists() and prev_p.stat().st_size > 100_000
    assert prev_p.read_text(encoding="utf-8").count("data:image/png;base64,") == 7


def test_ipc_dry_friction_check_grads_and_hysteresis():
    from jax.test_util import check_grads
    from manifold_chmc.design import run_kresling_friction_hysteresis
    from manifold_chmc.geometry import make_miura_ori_cell
    from manifold_chmc.physics import (
        build_contact_pairs,
        build_ipc_friction_state,
        edge_edge_distance_sq,
        ipc_friction_potential,
        point_triangle_distance_sq,
    )

    mesh = make_miura_ori_cell(fold_angle_deg=48.0)
    pairs = build_contact_pairs(mesh)
    rng = np.random.default_rng(11)
    q_prev = jnp.asarray(mesh.vertices + 0.01 * rng.standard_normal(mesh.vertices.shape), dtype=jnp.float64)
    min_vf = float(jnp.sqrt(jnp.min(point_triangle_distance_sq(q_prev[pairs.vf_pairs[:, 0]], q_prev[pairs.vf_pairs[:, 1]], q_prev[pairs.vf_pairs[:, 2]], q_prev[pairs.vf_pairs[:, 3]]))))
    min_ee = float(jnp.sqrt(jnp.min(edge_edge_distance_sq(q_prev[pairs.ee_pairs[:, 0]], q_prev[pairs.ee_pairs[:, 1]], q_prev[pairs.ee_pairs[:, 2]], q_prev[pairs.ee_pairs[:, 3]]))))
    fstate = build_ipc_friction_state(q_prev, pairs, thickness=max(min_vf, min_ee) + 0.12, kappa=200.0)
    fn = jax.jit(lambda q: ipc_friction_potential(q, fstate, mu=0.35, eps_v=2e-3))

    for scale in (0.0, 4e-4, 2e-2):
        q_t = q_prev + scale * jnp.asarray(rng.standard_normal(q_prev.shape), dtype=jnp.float64)
        check_grads(fn, (q_t,), order=1, modes=["rev"], rtol=1e-5, atol=1e-6, eps=1e-6)

    fr0 = run_kresling_friction_hysteresis(mu=0.0, thickness=0.28, kappa=500.0, n_half_steps=8)
    fr1 = run_kresling_friction_hysteresis(mu=0.35, thickness=0.28, kappa=500.0, n_half_steps=8)
    assert abs(fr0.dissipated_energy) < 1e-6
    assert fr1.dissipated_energy > 5.0
    assert fr1.peak_force_load > fr0.peak_force_load
    assert fr1.peak_force_unload < fr0.peak_force_load  # verifies no duplicate h_min dwell artifact!
    assert fr1.max_constraint_residual < 1e-10


def test_niti_thermal_stent_and_s2_sequential_logic_ift(tmp_path: Path):
    from manifold_chmc.design import (
        optimize_kresling_s2_sequential_logic_ift,
        optimize_niti_thermal_stent_ift,
    )
    from manifold_chmc.eval import plot_fig7_advanced_physics

    niti = optimize_niti_thermal_stent_ift(n_opt_steps=3, verify_ift_fd=True, verbose=False)
    assert niti.ift_vs_fd_max_err < 1e-6
    assert niti.max_constraint_residual < 1e-10
    assert niti.min_d_sweep > 0.24
    assert niti.r_max_body > niti.r_max_catheter + 0.10

    s2 = optimize_kresling_s2_sequential_logic_ift(n_opt_steps=20, verify_ift_fd=True, verbose=False)
    assert s2.ift_vs_fd_max_err < 1e-6
    assert s2.max_constraint_residual < 1e-10
    assert s2.ordering_satisfied
    assert s2.selectivity_gap_dc_minus_cd > 0.30
    assert s2.barrier_dd_to_cd < s2.barrier_dd_to_dc - 2.0

    if Path("exports/advanced_physics_results.json").exists():
        png_p, svg_p = plot_fig7_advanced_physics("exports/advanced_physics_results.json", tmp_path)
        assert png_p.exists() and png_p.stat().st_size > 20_000
        assert svg_p.exists() and svg_p.stat().st_size > 10_000


def test_colab_notebook_ast_and_personalization_hooks(tmp_path: Path):
    import ast
    import json
    import zipfile
    from manifold_chmc.eval import build_overleaf_bundle_zip, build_presentation_deck_html

    nb = json.loads(Path("notebooks/manifold_chmc_colab.ipynb").read_text(encoding="utf-8"))
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 7
    for c in code_cells:
        ast.parse("".join(c["source"]))
    joined = "\n".join("".join(c["source"]) for c in code_cells)
    assert "high_dof_runs.run_long_chain" in joined
    assert "optimize_niti_thermal_stent_ift" in joined

    deck_p = build_presentation_deck_html(
        tmp_path / "deck_p.html", repo_root=".", author="Test Researcher", affiliation="Test Lab"
    )
    assert "Test Researcher" in deck_p.read_text(encoding="utf-8")
    zip_p = build_overleaf_bundle_zip(
        tmp_path / "ov_p.zip", repo_root=".", author="Test Researcher", affiliation="Test Lab"
    )
    with zipfile.ZipFile(zip_p) as zf:
        tex = zf.read("main.tex").decode("utf-8")
        assert "Test Researcher" in tex and "Test Lab" in tex

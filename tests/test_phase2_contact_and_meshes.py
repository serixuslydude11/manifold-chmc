"""Phase 2 Verification: Exact VF/EE IPC Contact Barriers & Expanded Mesh Generators.

Verifies:
1. Exact point-triangle (VF) squared distance across all 7 Voronoi regions,
   200 random 3D configurations (vs. SciPy SLSQP), 1st/2nd-order JAX check_grads,
   region-boundary C1 smoothness, and degenerate/zero-distance NaN safety.
2. Exact segment-segment (EE) squared distance across all 9 Voronoi regions,
   200 random 3D configurations (vs. SciPy L-BFGS-B), parallel/anti-parallel/
   intersecting cases, JAX check_grads, and degenerate NaN safety.
3. IPC log-barrier C2 continuity at d = d_hat and mollified EE check_grads across
   angles down to exact parallel overlap (theta = 0..pi/2).
4. Panel contact detection where vertex-vertex (VV) contact is blind (vertex-into-face
   interior and scissoring skew edges).
5. Parametric mesh generators: multi-cell Miura-ori tessellations, multi-story
   Kresling towers (alternating/uniform chirality, exact dual bistable state),
   and Kuribayashi-You cylindrical waterbomb stents (pleated & waterbomb branches,
   exact rigid foldability, exact bifurcation coincidence).
6. End-to-end float64 check_grads (N5B8 + active VF/EE IPC) across all mesh families
   and symplectic RATTLE reversibility + constraint/tangent residuals + finite-thickness
   repulsion under active VF/EE IPC barriers.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax.test_util import check_grads
import numpy as np
import pytest
from scipy.optimize import minimize

from manifold_chmc.geometry import (
    kresling_dual_state,
    make_cylindrical_stent,
    make_kresling_cell,
    make_kresling_tower,
    make_miura_ori_cell,
    make_miura_ori_tessellation,
)
from manifold_chmc.physics import (
    build_broadphase_contact_pairs,
    build_contact_pairs,
    dihedral_angles,
    edge_edge_contact_energy,
    edge_edge_distance_sq,
    edge_edge_mollifier,
    filter_broadphase_pairs,
    hinge_energy,
    ipc_contact_energy,
    ipc_log_barrier,
    min_panel_distance,
    pairwise_contact_energy,
    point_triangle_distance_sq,
    total_elastic_energy,
    verlet_skin_max_displacement,
    vertex_face_contact_energy,
)
from manifold_chmc.samplers import (
    project_momentum,
    rattle_step,
    rattle_trajectory,
    run_verlet_chmc_chains,
)

jax.config.update("jax_enable_x64", True)


def _ref_point_triangle_dist_sq(p: np.ndarray, t0: np.ndarray, t1: np.ndarray, t2: np.ndarray) -> float:
    ab = t1 - t0
    ac = t2 - t0

    def obj(uv):
        diff = p - (t0 + uv[0] * ab + uv[1] * ac)
        return float(np.dot(diff, diff))

    def jac(uv):
        diff = (t0 + uv[0] * ab + uv[1] * ac) - p
        return np.array([2.0 * np.dot(diff, ab), 2.0 * np.dot(diff, ac)])

    cons = (
        {"type": "ineq", "fun": lambda uv: uv[0]},
        {"type": "ineq", "fun": lambda uv: uv[1]},
        {"type": "ineq", "fun": lambda uv: 1.0 - uv[0] - uv[1]},
    )
    res = minimize(obj, x0=np.array([1.0 / 3.0, 1.0 / 3.0]), jac=jac, method="SLSQP", constraints=cons, tol=1e-15)
    return float(res.fun)


def _ref_edge_edge_dist_sq(a0: np.ndarray, a1: np.ndarray, b0: np.ndarray, b1: np.ndarray) -> float:
    """Independent exact brute-force QP reference over all 9 faces of [0, 1]^2."""
    d1 = a1 - a0
    d2 = b1 - b0

    def eval_st(s: float, t: float) -> float:
        s_c = float(np.clip(s, 0.0, 1.0))
        t_c = float(np.clip(t, 0.0, 1.0))
        diff = (a0 + s_c * d1) - (b0 + t_c * d2)
        return float(np.dot(diff, diff))

    best = min(eval_st(0.0, 0.0), eval_st(0.0, 1.0), eval_st(1.0, 0.0), eval_st(1.0, 1.0))
    aa = float(np.dot(d1, d1))
    ee = float(np.dot(d2, d2))
    r = a0 - b0
    bb = float(np.dot(d1, d2))
    if aa > 0.0:
        best = min(best, eval_st(-np.dot(d1, r) / aa, 0.0), eval_st((bb - np.dot(d1, r)) / aa, 1.0))
    if ee > 0.0:
        best = min(best, eval_st(0.0, np.dot(d2, r) / ee), eval_st(1.0, (bb + np.dot(d2, r)) / ee))
    mat = np.array([[aa, -bb], [-bb, ee]])
    rhs = np.array([-np.dot(d1, r), np.dot(d2, r)])
    if abs(np.linalg.det(mat)) > 1e-18:
        st = np.linalg.solve(mat, rhs)
        best = min(best, eval_st(st[0], st[1]))
    return best


def test_point_triangle_distance_all_voronoi_regions_and_grads():
    t0 = jnp.array([0.0, 0.0, 0.0])
    t1 = jnp.array([2.0, 0.0, 0.0])
    t2 = jnp.array([0.0, 2.0, 0.0])

    # 7 Voronoi regions: (point, expected_d_sq)
    cases = [
        ("v0", jnp.array([-1.0, -1.0, 0.5]), 1.0 + 1.0 + 0.25),
        ("v1", jnp.array([3.0, -0.5, 0.4]), 1.0 + 0.25 + 0.16),
        ("v2", jnp.array([-0.5, 3.0, -0.4]), 0.25 + 1.0 + 0.16),
        ("e01", jnp.array([0.8, -0.6, 0.3]), 0.36 + 0.09),
        ("e02", jnp.array([-0.7, 0.9, 0.2]), 0.49 + 0.04),
        ("e12", jnp.array([1.5, 1.5, 0.5]), 0.5 + 0.25),
        ("face", jnp.array([0.5, 0.6, 0.4]), 0.16),
    ]
    for name, p, expected in cases:
        got = float(point_triangle_distance_sq(p, t0, t1, t2))
        assert np.isclose(got, expected, atol=1e-14), f"{name}: got {got}, expected {expected}"
        check_grads(point_triangle_distance_sq, (p, t0, t1, t2), order=1, modes=["rev"], rtol=1e-5, atol=1e-6)
        check_grads(point_triangle_distance_sq, (p, t0, t1, t2), order=2, modes=["rev"], rtol=1e-4, atol=1e-5)

    # C1 smoothness right across Voronoi boundaries (face/e01, e01/v0, face/e12).
    # Because the Hessian jumps at Voronoi boundaries, central differences are O(eps),
    # so use eps=1e-6 and also verify one-sided analytical gradients match across the seam.
    boundaries = [
        (jnp.array([0.7, 0.0, 0.5]), jnp.array([0.0, 1.0, 0.0])),
        (jnp.array([0.0, -0.5, 0.5]), jnp.array([1.0, 0.0, 0.0])),
        (jnp.array([1.0, 1.0, 0.5]), jnp.array([1.0, 1.0, 0.0])),
    ]
    grad_pt = jax.grad(point_triangle_distance_sq, argnums=(0, 1, 2, 3))
    for p, normal in boundaries:
        check_grads(point_triangle_distance_sq, (p, t0, t1, t2), order=1, modes=["rev"], rtol=1e-4, atol=1e-5, eps=1e-6)
        g_plus = grad_pt(p + 1e-10 * normal, t0, t1, t2)
        g_minus = grad_pt(p - 1e-10 * normal, t0, t1, t2)
        for gp, gm in zip(g_plus, g_minus):
            np.testing.assert_allclose(np.asarray(gp), np.asarray(gm), atol=1e-9)

    # Scale-invariance check at tiny coordinates (n_sq ~ scale^4 must not trigger degenerate fallback)
    for scale in (1e-8, 1e4):
        ps = jnp.array([0.2, 0.2, 0.5]) * scale
        got_s = float(point_triangle_distance_sq(ps, t0 * scale, t1 * scale, t2 * scale))
        assert np.isclose(got_s, (0.5 * scale) ** 2, rtol=1e-13, atol=0.0)

    # Degenerate triangles & zero-distance contact: finite value & finite gradients
    deg_cases = [
        (jnp.array([0.5, 1.0, 0.0]), jnp.zeros(3), jnp.array([1.0, 0.0, 0.0]), jnp.array([2.0, 0.0, 0.0])),
        (jnp.array([0.5, 1.0, 0.0]), jnp.zeros(3), jnp.zeros(3), jnp.array([2.0, 0.0, 0.0])),
        (jnp.array([0.5, 1.0, 0.0]), jnp.zeros(3), jnp.zeros(3), jnp.zeros(3)),
        (jnp.array([0.3, 0.4, 0.0]), t0, t1, t2),
        (t0, t0, t1, t2),
    ]
    val_and_grad = jax.value_and_grad(point_triangle_distance_sq, argnums=(0, 1, 2, 3))
    for args in deg_cases:
        val, grads = val_and_grad(*args)
        assert np.isfinite(float(val))
        for g in grads:
            assert np.all(np.isfinite(np.asarray(g)))


def test_point_triangle_random_vs_scipy():
    rng = np.random.default_rng(2026)
    n = 200
    pts = rng.normal(size=(n, 3))
    tris = rng.normal(size=(n, 3, 3))
    got = np.asarray(
        point_triangle_distance_sq(jnp.asarray(pts), jnp.asarray(tris[:, 0]), jnp.asarray(tris[:, 1]), jnp.asarray(tris[:, 2]))
    )
    ref = np.array([_ref_point_triangle_dist_sq(pts[i], tris[i, 0], tris[i, 1], tris[i, 2]) for i in range(n)])
    max_err = float(np.max(np.abs(got - ref)))
    print(f"\n[PHASE 2 VF] 200 random point-triangle vs SciPy SLSQP: max_err={max_err:.3e}")
    assert max_err < 1e-10, f"Max VF distance error vs SciPy: {max_err}"


def test_edge_edge_distance_all_voronoi_regions_and_grads():
    a0 = jnp.array([0.0, 0.0, 0.0])
    a1 = jnp.array([2.0, 0.0, 0.0])

    # 9 Voronoi regions: (name, b0, b1, expected_d_sq)
    cases = [
        ("v00", jnp.array([-1.0, -1.0, 0.5]), jnp.array([-2.0, -2.0, 0.5]), 2.25),
        ("v01", jnp.array([-2.0, -2.0, 0.5]), jnp.array([-1.0, -1.0, 0.5]), 2.25),
        ("v10", jnp.array([3.0, 1.0, 0.5]), jnp.array([4.0, 2.0, 0.5]), 2.25),
        ("v11", jnp.array([4.0, 2.0, 0.5]), jnp.array([3.0, 1.0, 0.5]), 2.25),
        ("s0_t", jnp.array([-1.0, -1.0, 0.4]), jnp.array([-1.0, 2.0, 0.4]), 1.16),
        ("s1_t", jnp.array([3.0, -1.0, 0.4]), jnp.array([3.0, 2.0, 0.4]), 1.16),
        ("s_t0", jnp.array([0.8, 0.7, 0.3]), jnp.array([0.9, 2.0, 0.3]), 0.58),
        ("s_t1", jnp.array([0.9, 2.0, 0.3]), jnp.array([0.8, 0.7, 0.3]), 0.58),
        ("int", jnp.array([1.0, -1.0, 0.5]), jnp.array([1.0, 1.0, 0.5]), 0.25),
    ]
    for name, b0, b1, expected in cases:
        got = float(edge_edge_distance_sq(a0, a1, b0, b1))
        assert np.isclose(got, expected, atol=1e-14), f"{name}: got {got}, expected {expected}"
        check_grads(edge_edge_distance_sq, (a0, a1, b0, b1), order=1, modes=["rev"], rtol=1e-5, atol=1e-6)
        check_grads(edge_edge_distance_sq, (a0, a1, b0, b1), order=2, modes=["rev"], rtol=1e-4, atol=1e-5)

    # Parallel & anti-parallel exact distances
    par_cases = [
        (jnp.array([1.0, 0.5, 0.0]), jnp.array([3.0, 0.5, 0.0]), 0.25),
        (jnp.array([3.0, 0.5, 0.0]), jnp.array([1.0, 0.5, 0.0]), 0.25),
        (jnp.array([3.0, 1.0, 0.0]), jnp.array([4.0, 1.0, 0.0]), 2.0),
        (jnp.array([-3.0, 1.0, 0.0]), jnp.array([-1.0, 1.0, 0.0]), 2.0),
        (jnp.array([-1.0, 0.3, 0.4]), jnp.array([3.0, 0.3, 0.4]), 0.25),
        (jnp.array([1.0, -1.0, 0.0]), jnp.array([1.0, 1.0, 0.0]), 0.0),  # intersecting
    ]
    for b0, b1, expected in par_cases:
        got = float(edge_edge_distance_sq(a0, a1, b0, b1))
        assert np.isclose(got, expected, atol=1e-14)

    # Degenerate segments & zero-distance intersection: finite val & grad
    deg_cases = [
        (a0, a0, jnp.array([0.5, 1.0, 0.0]), jnp.array([1.5, 1.0, 0.0])),
        (a0, a1, jnp.array([1.0, 1.0, 0.0]), jnp.array([1.0, 1.0, 0.0])),
        (a0, a0, jnp.array([1.0, 0.0, 0.0]), jnp.array([1.0, 0.0, 0.0])),
        (a0, a0, a0, a0),
        (a0, a1, jnp.array([1.0, -1.0, 0.0]), jnp.array([1.0, 1.0, 0.0])),
        (a0, a1, a0, a1),
    ]
    val_and_grad = jax.value_and_grad(edge_edge_distance_sq, argnums=(0, 1, 2, 3))
    for args in deg_cases:
        val, grads = val_and_grad(*args)
        assert np.isfinite(float(val))
        for g in grads:
            assert np.all(np.isfinite(np.asarray(g)))


def test_edge_edge_random_vs_scipy():
    rng = np.random.default_rng(2027)
    n = 200
    segs = rng.normal(size=(n, 4, 3))
    got = np.asarray(
        edge_edge_distance_sq(
            jnp.asarray(segs[:, 0]), jnp.asarray(segs[:, 1]), jnp.asarray(segs[:, 2]), jnp.asarray(segs[:, 3])
        )
    )
    ref = np.array([_ref_edge_edge_dist_sq(segs[i, 0], segs[i, 1], segs[i, 2], segs[i, 3]) for i in range(n)])
    max_err = float(np.max(np.abs(got - ref)))
    print(f"\n[PHASE 2 EE] 200 random edge-edge vs exact 9-face KKT QP: max_err={max_err:.3e}")
    assert max_err < 1e-12, f"Max EE distance error vs exact KKT QP: {max_err}"


def test_ipc_barrier_c2_and_mollified_ee_parallel_grads():
    d_hat = 0.2
    kappa = 5.0
    b = lambda d: ipc_log_barrier(d, d_hat=d_hat, kappa=kappa)

    for d_val in [0.05, 0.15, d_hat, 0.35]:
        check_grads(b, (jnp.array(d_val),), order=1, modes=["rev"], rtol=1e-5, atol=1e-6)

    # C2 at d = d_hat: b''(d_hat - delta) = 6 * kappa * delta / d_hat + O(delta^2) -> 0
    assert float(b(jnp.array(d_hat))) == 0.0
    for delta in (1e-8, 1e-10):
        g1 = float(jax.grad(b)(jnp.array(d_hat - delta)))
        g2 = float(jax.grad(jax.grad(b))(jnp.array(d_hat - delta)))
        assert np.isclose(g1, -3.0 * kappa * delta * delta / d_hat, rtol=1e-5, atol=1e-18)
        assert np.isclose(g2, 6.0 * kappa * delta / d_hat, rtol=1e-5, atol=1e-12)

    # NaN safety at d <= 0
    for d_val in [0.0, -1e-6]:
        val, g = jax.value_and_grad(b)(jnp.array(d_val))
        assert np.isfinite(float(val)) and np.isfinite(float(g))

    # Mollifier C1 transition: e_m'(eps_x - delta) = 2 * delta / eps_x^2 -> 0
    assert float(edge_edge_mollifier(jnp.array(0.0), 1e-3)) == 0.0
    assert float(edge_edge_mollifier(jnp.array(1e-3), 1e-3)) == 1.0
    assert float(edge_edge_mollifier(jnp.array(0.5), 1e-3)) == 1.0
    for delta in (1e-10, 1e-12):
        dm = float(jax.grad(edge_edge_mollifier)(jnp.array(1e-3 - delta), 1e-3))
        assert np.isclose(dm, 2.0 * delta / (1e-3**2), rtol=1e-4, atol=1e-10)

    # Mollified EE energy across skew angles down to exact parallel overlap (theta = 0)
    ee_pairs = jnp.array([[0, 1, 2, 3]], dtype=jnp.int32)
    eps_x = 1e-3 * (2.0**2) * (2.0**2)
    for theta in [0.0, 1e-12, 1e-8, 1e-5, 1e-3, 1e-2, 0.1, np.pi / 4.0, np.pi / 2.0]:
        q = jnp.array(
            [
                [-1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [-np.cos(theta), -np.sin(theta), 0.1],
                [np.cos(theta), np.sin(theta), 0.1],
            ],
            dtype=jnp.float64,
        )
        fn = lambda x: edge_edge_contact_energy(x, ee_pairs, thickness=0.25, kappa=10.0, eps_x=eps_x)
        val, g = jax.value_and_grad(fn)(q)
        assert np.isfinite(float(val)) and np.all(np.isfinite(np.asarray(g)))
        # Use eps=1e-6 (float64 central-diff optimum) to avoid O(eps^2 / eps_x) truncation error at theta ~ 0
        check_grads(fn, (q,), order=1, modes=["rev"], rtol=1e-5, atol=1e-6, eps=1e-6)


def test_panel_contact_catches_cases_missed_by_vertex_vertex():
    # 1. Vertex hovering right above center of a large triangle (all VV dists >> thickness)
    q_vf = jnp.array(
        [
            [0.0, 0.0, 0.05],
            [-1.0, -1.0, 0.0],
            [2.0, 0.0, 0.0],
            [-1.0, 2.0, 0.0],
        ],
        dtype=jnp.float64,
    )
    vv_pairs = jnp.array([[0, 1], [0, 2], [0, 3]], dtype=jnp.int32)
    vf_pairs = jnp.array([[0, 1, 2, 3]], dtype=jnp.int32)
    assert float(pairwise_contact_energy(q_vf, vv_pairs, thickness=0.2, kappa=10.0)) == 0.0
    assert float(vertex_face_contact_energy(q_vf, vf_pairs, thickness=0.2, kappa=10.0)) > 0.0

    # 2. Two long orthogonal skew edges passing closely at midpoints (all VV dists >> thickness)
    q_ee = jnp.array(
        [
            [-1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, -1.0, 0.05],
            [0.0, 1.0, 0.05],
        ],
        dtype=jnp.float64,
    )
    vv_ee = jnp.array([[0, 2], [0, 3], [1, 2], [1, 3]], dtype=jnp.int32)
    ee_pairs = jnp.array([[0, 1, 2, 3]], dtype=jnp.int32)
    assert float(pairwise_contact_energy(q_ee, vv_ee, thickness=0.2, kappa=10.0)) == 0.0
    assert float(edge_edge_contact_energy(q_ee, ee_pairs, thickness=0.2, kappa=10.0, eps_x=1e-3)) > 0.0


def test_miura_ori_tessellation_geometry_and_foldability():
    c = make_miura_ori_cell(fold_angle_deg=35.0)
    t = make_miura_ori_tessellation(n_rows=1, n_cols=1, fold_angle_deg=35.0)
    np.testing.assert_allclose(c.vertices, t.vertices, atol=1e-15)
    np.testing.assert_array_equal(c.bars, t.bars)
    np.testing.assert_array_equal(c.hinges, t.hinges)

    # Facet diagonals must be flat (rest angle == 0)
    phi_all = np.asarray(dihedral_angles(jnp.asarray(c.vertices), jnp.asarray(c.hinges)))
    np.testing.assert_allclose(phi_all[~c.hinge_is_crease], 0.0, atol=1e-14)
    assert np.all(c.hinge_rest_angles[~c.hinge_is_crease] == 0.0)

    # Collapsed triangle in dihedral_angles (m = 0): must yield finite value & finite grad (no atan2 0/0 NaN)
    q_col_tri = jnp.array([[0.0, 0.5, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    h_one = jnp.array([[0, 1, 2, 3]], dtype=jnp.int32)
    dv, dg = jax.value_and_grad(lambda x: hinge_energy(x, h_one, jnp.array([0.5]), jnp.array([1.0])))(q_col_tri)
    assert np.isfinite(float(dv)) and np.all(np.isfinite(np.asarray(dg)))

    # Miura-ori Kawasaki/Maekawa parity: 3 valleys + 1 mountain (or 3 mountains + 1 valley)
    crease_signs = np.sign(c.hinge_rest_angles[c.hinge_is_crease])
    assert abs(int(np.sum(crease_signs))) == 2

    for nr, nc in [(1, 2), (2, 2), (2, 3), (3, 3), (4, 4)]:
        m1 = make_miura_ori_tessellation(nr, nc, fold_angle_deg=10.0)
        m2 = make_miura_ori_tessellation(nr, nc, fold_angle_deg=30.0)
        m3 = make_miura_ori_tessellation(nr, nc, fold_angle_deg=50.0)
        v_exp = (2 * nr + 1) * (2 * nc + 1)
        f_exp = 8 * nr * nc
        assert m1.vertices.shape == (v_exp, 3)
        assert m1.triangles.shape == (f_exp, 3)
        # Disk Euler characteristic V - E + F = 1
        assert len(m1.vertices) - len(m1.bars) + len(m1.triangles) == 1
        np.testing.assert_allclose(m1.bar_rest_lengths, m2.bar_rest_lengths, atol=1e-13)
        np.testing.assert_allclose(m1.bar_rest_lengths, m3.bar_rest_lengths, atol=1e-13)

    # 4x4 reaches 243 DOFs (> 200)
    assert make_miura_ori_tessellation(4, 4).vertices.size == 243


def test_kresling_tower_geometry_and_bistable_dual():
    cell = make_kresling_cell(n_sides=6, radius=1.0, height=1.2, twist_deg=35.0)
    t1 = make_kresling_tower(n_stories=1, n_sides=6, radius=1.0, story_height=1.2, twist_deg=35.0)
    np.testing.assert_allclose(cell.vertices, t1.vertices, atol=1e-15)
    assert cell.bars.shape == (24, 2)
    assert cell.triangles.shape == (12, 3)
    assert cell.hinges.shape == (12, 4)

    for chirality in ("alternating", "uniform"):
        tower = make_kresling_tower(
            n_stories=4, n_sides=6, radius=1.0, story_height=1.2, twist_deg=25.0, chirality=chirality, k_ring_crease=2.5
        )
        assert tower.vertices.shape == (30, 3)
        assert tower.bars.shape == (78, 2)
        assert tower.triangles.shape == (48, 3)
        assert tower.hinges.shape == (66, 4)
        # Cylinder Euler characteristic V - E + F = 0
        assert len(tower.vertices) - len(tower.bars) + len(tower.triangles) == 0
        assert np.sum(tower.hinge_stiffness == 2.5) == 3 * 6

    # Alternating chirality cancels net twist over even stories
    alt2 = make_kresling_tower(n_stories=2, n_sides=6, twist_deg=30.0, chirality="alternating")
    np.testing.assert_allclose(alt2.vertices[:6, :2], alt2.vertices[12:18, :2], atol=1e-14)
    # Odd and even stories are exact mirror copies -> identical multiset of bar lengths
    uni2 = make_kresling_tower(n_stories=2, n_sides=6, twist_deg=30.0, chirality="uniform")
    np.testing.assert_allclose(np.sort(alt2.bar_rest_lengths), np.sort(uni2.bar_rest_lengths), atol=1e-14)

    # Exact bistable dual state (zero bar strain) & involution
    h_dep, tw_dep = 1.6, 20.0
    dual = kresling_dual_state(6, 1.0, h_dep, tw_dep)
    assert dual is not None
    h_col, tw_col = dual
    assert h_col < h_dep and tw_col > tw_dep
    back = kresling_dual_state(6, 1.0, h_col, tw_col)
    assert back is not None
    np.testing.assert_allclose(back, (h_dep, tw_dep), atol=1e-12)

    dep_tower = make_kresling_tower(n_stories=3, n_sides=6, story_height=h_dep, twist_deg=tw_dep)
    col_tower = make_kresling_tower(n_stories=3, n_sides=6, story_height=[h_dep, h_col, h_col], twist_deg=[tw_dep, tw_col, tw_col])
    np.testing.assert_allclose(dep_tower.bar_rest_lengths, col_tower.bar_rest_lengths, atol=1e-13)


def test_cylindrical_stent_geometry_foldability_and_bifurcation():
    a, b = 1.0, 1.0
    expected_lengths = np.array([a, b, 2.0 * a, np.sqrt(a * a + b * b)])

    for n_circ, n_axial in [(6, 1), (6, 2), (6, 4), (8, 2)]:
        s_crimp = make_cylindrical_stent(n_circ, n_axial, a, b, deployment_angle_deg=15.0, branch="pleated")
        s_mid = make_cylindrical_stent(n_circ, n_axial, a, b, deployment_angle_deg=45.0, branch="pleated")
        s_open = make_cylindrical_stent(n_circ, n_axial, a, b, deployment_angle_deg=70.0, branch="pleated")

        assert s_mid.vertices.shape == ((3 * n_axial + 2) * n_circ, 3)
        assert s_mid.bars.shape == ((9 * n_axial + 2) * n_circ, 2)
        assert s_mid.triangles.shape == (6 * n_axial * n_circ, 3)
        assert len(s_mid.vertices) - len(s_mid.bars) + len(s_mid.triangles) == 0

        np.testing.assert_allclose(s_crimp.bar_rest_lengths, s_mid.bar_rest_lengths, atol=1e-13)
        np.testing.assert_allclose(s_crimp.bar_rest_lengths, s_open.bar_rest_lengths, atol=1e-13)
        for length in s_mid.bar_rest_lengths:
            assert np.min(np.abs(expected_lengths - length)) < 1e-13

        r_crimp = np.min(np.linalg.norm(s_crimp.vertices[:, :2], axis=-1))
        r_open = np.min(np.linalg.norm(s_open.vertices[:, :2], axis=-1))
        assert r_open > 2.0 * r_crimp

    # Waterbomb 3D popped branch: exact rigid foldability + non-zero 3D waterbomb dihedrals
    wb1 = make_cylindrical_stent(6, 1, a, b, deployment_angle_deg=25.0, branch="waterbomb")
    wb2 = make_cylindrical_stent(6, 1, a, b, deployment_angle_deg=45.0, branch="waterbomb")
    np.testing.assert_allclose(wb1.bar_rest_lengths, wb2.bar_rest_lengths, atol=1e-13)
    for length in wb1.bar_rest_lengths:
        assert np.min(np.abs(expected_lengths - length)) < 1e-13
    assert np.max(np.abs(wb1.hinge_rest_angles)) > 0.2
    assert np.min(np.abs(wb1.hinge_rest_angles)) > 0.05

    # Exact coincidence at the bifurcation psi = 90 - 180 / n_circ (60 deg for n_circ = 6)
    pl_bif = make_cylindrical_stent(6, 1, a, b, deployment_angle_deg=60.0, branch="pleated")
    wb_bif = make_cylindrical_stent(6, 1, a, b, deployment_angle_deg=60.0, branch="waterbomb")
    np.testing.assert_allclose(pl_bif.vertices, wb_bif.vertices, atol=1e-13)

    with pytest.raises(ValueError):
        make_cylindrical_stent(6, 2, branch="waterbomb")
    with pytest.raises(ValueError):
        make_cylindrical_stent(6, 1, deployment_angle_deg=0.0)
    with pytest.raises(ValueError):
        make_cylindrical_stent(6, 1, deployment_angle_deg=160.0)


def test_end_to_end_check_grads_active_vf_ee_on_all_meshes():
    rng = np.random.default_rng(99)
    meshes = [
        ("miura_1x2", make_miura_ori_tessellation(1, 2, fold_angle_deg=35.0)),
        ("kresling_2x5", make_kresling_tower(n_stories=2, n_sides=5, story_height=1.1, twist_deg=30.0)),
        ("stent_wb_4x1", make_cylindrical_stent(n_circ=4, n_axial=1, deployment_angle_deg=30.0, branch="waterbomb")),
        ("stent_pl_4x2", make_cylindrical_stent(n_circ=4, n_axial=2, deployment_angle_deg=35.0, branch="pleated")),
    ]
    for name, mesh in meshes:
        pairs = build_contact_pairs(mesh, mollifier_factor=1e-3)
        q_pert = jnp.asarray(mesh.vertices + 0.02 * rng.standard_normal(mesh.vertices.shape), dtype=jnp.float64)
        # Ensure thickness exceeds both min VF and min EE separation so both barriers are active
        min_vf = float(
            jnp.sqrt(
                jnp.min(
                    point_triangle_distance_sq(
                        q_pert[pairs.vf_pairs[:, 0]],
                        q_pert[pairs.vf_pairs[:, 1]],
                        q_pert[pairs.vf_pairs[:, 2]],
                        q_pert[pairs.vf_pairs[:, 3]],
                    )
                )
            )
        )
        min_ee = float(
            jnp.sqrt(
                jnp.min(
                    edge_edge_distance_sq(
                        q_pert[pairs.ee_pairs[:, 0]],
                        q_pert[pairs.ee_pairs[:, 1]],
                        q_pert[pairs.ee_pairs[:, 2]],
                        q_pert[pairs.ee_pairs[:, 3]],
                    )
                )
            )
        )
        thickness = max(min_vf, min_ee) + 0.08
        u_vf = float(vertex_face_contact_energy(q_pert, pairs.vf_pairs, thickness=thickness, kappa=5.0))
        u_ee = float(
            edge_edge_contact_energy(q_pert, pairs.ee_pairs, thickness=thickness, kappa=5.0, eps_x=pairs.ee_mollifier_eps)
        )
        assert u_vf > 0.0 and u_ee > 0.0, f"{name}: expected active VF & EE barriers (u_vf={u_vf}, u_ee={u_ee})"

        energy_fn = jax.jit(
            lambda q, cp=pairs, m=mesh, th=thickness: total_elastic_energy(q, m)
            + ipc_contact_energy(q, cp, thickness=th, kappa=5.0)
        )
        check_grads(energy_fn, (q_pert,), order=1, modes=["rev"], rtol=1e-5, atol=1e-6)
        print(
            f"\n[PHASE 2 GRADS] {name}: DOFs={mesh.vertices.size}, VF={len(pairs.vf_pairs)}, "
            f"EE={len(pairs.ee_pairs)}, min_d={float(min_panel_distance(q_pert, pairs)):.4f}, "
            f"d_hat={thickness:.4f}, u_vf={u_vf:.3e}, u_ee={u_ee:.3e} -> PASSED"
        )


def test_rattle_reversibility_and_repulsion_with_active_ipc_contact():
    # 1. Miura-ori 1x1 under active VF+EE IPC contact: RATTLE invariants & reversibility
    mesh = make_miura_ori_cell(fold_angle_deg=48.0, k_bar=0.0, k_crease=2.0, k_facet=40.0)
    pairs = build_contact_pairs(mesh, mollifier_factor=1e-3)
    q0 = jnp.asarray(mesh.vertices.reshape(-1), dtype=jnp.float64)
    bars = jnp.asarray(mesh.bars)
    rest_l = jnp.asarray(mesh.bar_rest_lengths, dtype=jnp.float64)
    hinges = jnp.asarray(mesh.hinges)
    rest_a = jnp.asarray(mesh.hinge_rest_angles, dtype=jnp.float64)
    k_hinge = jnp.asarray(mesh.hinge_stiffness, dtype=jnp.float64)

    d0 = float(min_panel_distance(mesh.vertices, pairs))
    d_hat = d0 + 0.15  # actively engaged at q0

    def constraint_fn(q_flat):
        q = q_flat.reshape((9, 3))
        diff = q[bars[:, 1]] - q[bars[:, 0]]
        bar_c = 0.5 * (jnp.sum(diff * diff, axis=-1) - rest_l * rest_l)
        gauge_c = jnp.array([q[4, 0], q[4, 1], q[4, 2], q[5, 1], q[3, 1], q[7, 2]], dtype=q_flat.dtype)
        return jnp.concatenate([bar_c, gauge_c], axis=0)

    def potential_ipc(q_flat):
        q = q_flat.reshape((9, 3))
        return hinge_energy(q, hinges, rest_a, k_hinge) + ipc_contact_energy(
            q, pairs, thickness=d_hat, kappa=20.0
        )

    assert float(ipc_contact_energy(q0.reshape((9, 3)), pairs, thickness=d_hat, kappa=20.0)) > 0.0
    p0 = project_momentum(q0, 0.35 * jax.random.normal(jax.random.PRNGKey(11), shape=q0.shape), constraint_fn)
    q_fwd, p_fwd, ok_fwd = rattle_trajectory(q0, p0, potential_ipc, constraint_fn, step_size=0.03, n_steps=10)
    assert bool(ok_fwd)
    c_res = float(jnp.max(jnp.abs(constraint_fn(q_fwd))))
    t_res = float(jnp.max(jnp.abs(jax.jacrev(constraint_fn)(q_fwd) @ p_fwd)))
    assert c_res < 1e-6 and t_res < 1e-6

    q_rev, p_rev, ok_rev = rattle_trajectory(q_fwd, -p_fwd, potential_ipc, constraint_fn, step_size=0.03, n_steps=10)
    assert bool(ok_rev)
    pos_err = float(jnp.max(jnp.abs(q_rev - q0)))
    mom_err = float(jnp.max(jnp.abs(p_rev + p0)))
    assert pos_err < 1e-5 and mom_err < 1e-5
    print(
        f"\n[PHASE 2 RATTLE] miura_1x1 (active VF+EE, d0={d0:.4f}, d_hat={d_hat:.4f}): "
        f"max|c|={c_res:.2e}, max|Jp|={t_res:.2e}, pos_err={pos_err:.2e}, mom_err={mom_err:.2e}"
    )

    # 2. Finite-thickness repulsion vs zero-thickness baseline: fold sharply toward closure
    m_tight = make_miura_ori_cell(fold_angle_deg=54.0, k_bar=0.0, k_crease=1.0, k_facet=40.0)
    q_start = jnp.asarray(m_tight.vertices.reshape(-1), dtype=jnp.float64)
    # Direction along rigid folding from 54 deg -> 56 deg (increasing fold / closing panels)
    m_next = make_miura_ori_cell(fold_angle_deg=56.0, k_bar=0.0, k_crease=1.0, k_facet=40.0)
    fold_dir = jnp.asarray((m_next.vertices - m_tight.vertices).reshape(-1), dtype=jnp.float64)
    fold_dir = fold_dir / jnp.linalg.norm(fold_dir)
    p_close = project_momentum(q_start, 1.5 * fold_dir, constraint_fn)

    def potential_zero(q_flat):
        q = q_flat.reshape((9, 3))
        return hinge_energy(q, hinges, rest_a, k_hinge)

    def potential_thick(q_flat):
        q = q_flat.reshape((9, 3))
        return hinge_energy(q, hinges, rest_a, k_hinge) + ipc_contact_energy(
            q, pairs, thickness=0.25, kappa=100.0
        )

    def min_dist_along_traj(pot_fn, n_steps=30, dt=0.015):
        q, p = q_start, p_close
        d_min = float(min_panel_distance(q.reshape((9, 3)), pairs))
        for _ in range(n_steps):
            q, p, ok = rattle_step(q, p, pot_fn, constraint_fn, step_size=dt)
            assert bool(ok)
            d_min = min(d_min, float(min_panel_distance(q.reshape((9, 3)), pairs)))
        return d_min, float(min_panel_distance(q.reshape((9, 3)), pairs))

    d_start = float(min_panel_distance(q_start.reshape((9, 3)), pairs))
    d_min_zero, d_end_zero = min_dist_along_traj(potential_zero)
    d_min_thick, d_end_thick = min_dist_along_traj(potential_thick)
    print(
        f"[PHASE 2 REPULSION] miura_1x1 folding closure (d_start={d_start:.4f}, d_hat=0.25): "
        f"zero-thickness d_min={d_min_zero:.4f} (d_end={d_end_zero:.4f}) | "
        f"finite-thickness IPC d_min={d_min_thick:.4f} (d_end={d_end_thick:.4f})"
    )
    assert d_min_thick > d_min_zero
    assert d_min_thick > 0.05

    # 3. Larger multi-cell Miura-ori 1x2 (45 DOFs, 30 bars + 6 gauge = 36 constraints) RATTLE check
    m12 = make_miura_ori_tessellation(1, 2, fold_angle_deg=35.0, k_bar=0.0, k_crease=2.0, k_facet=40.0)
    pairs12 = build_contact_pairs(m12, mollifier_factor=1e-3)
    q12 = jnp.asarray(m12.vertices.reshape(-1), dtype=jnp.float64)
    bars12 = jnp.asarray(m12.bars)
    rl12 = jnp.asarray(m12.bar_rest_lengths, dtype=jnp.float64)
    h12 = jnp.asarray(m12.hinges)
    ra12 = jnp.asarray(m12.hinge_rest_angles, dtype=jnp.float64)
    kh12 = jnp.asarray(m12.hinge_stiffness, dtype=jnp.float64)

    # Pin center vertex v7=(r=1,c=2), plus v8_y, v6_y, v12_z relative to q12 so c12(q12) == 0
    q12_ref = jnp.asarray(m12.vertices, dtype=jnp.float64)

    def _gauge12(q):
        return jnp.array([q[7, 0], q[7, 1], q[7, 2], q[8, 1], q[6, 1], q[12, 2]], dtype=q.dtype)

    gauge12_ref = _gauge12(q12_ref)

    def c12(q_flat):
        q = q_flat.reshape((15, 3))
        diff = q[bars12[:, 1]] - q[bars12[:, 0]]
        bar_c = 0.5 * (jnp.sum(diff * diff, axis=-1) - rl12 * rl12)
        return jnp.concatenate([bar_c, _gauge12(q) - gauge12_ref], axis=0)

    assert float(jnp.max(jnp.abs(c12(q12)))) < 1e-14

    d12_0 = float(min_panel_distance(m12.vertices, pairs12))
    d12_hat = d12_0 + 0.1

    def u12(q_flat):
        q = q_flat.reshape((15, 3))
        return hinge_energy(q, h12, ra12, kh12) + ipc_contact_energy(q, pairs12, thickness=d12_hat, kappa=10.0)

    svals = jnp.linalg.svd(jax.jacrev(c12)(q12), compute_uv=False)
    assert float(jnp.min(svals)) > 1e-2

    p12 = project_momentum(q12, 0.25 * jax.random.normal(jax.random.PRNGKey(23), shape=q12.shape), c12)
    qf, pf, okf = rattle_trajectory(q12, p12, u12, c12, step_size=0.025, n_steps=8)
    qr, pr, okr = rattle_trajectory(qf, -pf, u12, c12, step_size=0.025, n_steps=8)
    assert bool(okf) and bool(okr)
    c12_res = float(jnp.max(jnp.abs(c12(qf))))
    t12_res = float(jnp.max(jnp.abs(jax.jacrev(c12)(qf) @ pf)))
    p12_err = float(jnp.max(jnp.abs(qr - q12)))
    m12_err = float(jnp.max(jnp.abs(pr + p12)))
    assert c12_res < 1e-6 and t12_res < 1e-6 and p12_err < 1e-5 and m12_err < 1e-5
    print(
        f"[PHASE 2 RATTLE] miura_1x2 ({q12.size} DOFs, {len(c12(q12))} constraints, min_sv={float(jnp.min(svals)):.3f}): "
        f"max|c|={c12_res:.2e}, max|Jp|={t12_res:.2e}, pos_err={p12_err:.2e}, mom_err={m12_err:.2e}"
    )


def test_spatial_hash_broadphase_exactness_and_verlet_chmc():
    # 1. Zero-false-negative spatial hash broad-phase vs exact brute-force AABB filtering
    rng = np.random.default_rng(123)
    for name, mesh in [
        ("miura_2x2", make_miura_ori_tessellation(2, 2, fold_angle_deg=35.0)),
        ("kresling_s2", make_kresling_tower(2, 4, story_height=1.2, twist_deg=25.0)),
        ("stent_wb", make_cylindrical_stent(4, 1, deployment_angle_deg=35.0, branch="waterbomb")),
    ]:
        all_p = build_contact_pairs(mesh, mollifier_factor=1e-3)
        # Test both single state and multi-state batch bounding envelope
        batch_q = mesh.vertices[None, :, :] + rng.normal(0.0, 0.02, size=(4,) + mesh.vertices.shape)
        for q_in in (mesh.vertices, batch_q):
            ref = filter_broadphase_pairs(q_in, all_p, cutoff=0.45)
            sh = build_broadphase_contact_pairs(mesh, q=q_in, cutoff=0.45, mollifier_factor=1e-3)
            assert {tuple(x) for x in np.asarray(ref.vf_pairs)} == {tuple(x) for x in np.asarray(sh.vf_pairs)}, name
            assert {tuple(x) for x in np.asarray(ref.ee_pairs)} == {tuple(x) for x in np.asarray(sh.ee_pairs)}, name

        # Exact energy and reverse-mode gradient equality for d_hat = 0.25 (< cutoff 0.45)
        q_pert = jnp.asarray(mesh.vertices + rng.uniform(-0.04, 0.04, size=mesh.vertices.shape), dtype=jnp.float64)
        disp = verlet_skin_max_displacement(q_pert, mesh.vertices)
        assert 2.0 * disp < 0.20  # guarantees triangle-inequality safety for skin = 0.20
        sh0 = build_broadphase_contact_pairs(mesh, q=mesh.vertices, cutoff=0.45, mollifier_factor=1e-3)
        u_all, g_all = jax.value_and_grad(lambda x: ipc_contact_energy(x, all_p, 0.25, 100.0))(q_pert)
        u_sh, g_sh = jax.value_and_grad(lambda x: ipc_contact_energy(x, sh0, 0.25, 100.0))(q_pert)
        assert float(jnp.abs(u_all - u_sh)) < 1e-13
        assert float(jnp.max(jnp.abs(g_all - g_sh))) < 1e-12

    # 2. Exact Verlet-skin RATTLE-CHMC including automatic skin-widening replay on tight initial skin
    m11 = make_miura_ori_cell(fold_angle_deg=35.0, k_bar=0.0, k_crease=2.0, k_facet=40.0)
    q0 = jnp.asarray(m11.vertices.reshape(-1), dtype=jnp.float64)
    q_ref = jnp.asarray(m11.vertices, dtype=jnp.float64)
    bars = jnp.asarray(m11.bars, dtype=jnp.int32)
    rl = jnp.asarray(m11.bar_rest_lengths, dtype=jnp.float64)
    hinges = jnp.asarray(m11.hinges, dtype=jnp.int32)
    ra = jnp.asarray(m11.hinge_rest_angles, dtype=jnp.float64)
    kh = jnp.asarray(m11.hinge_stiffness, dtype=jnp.float64)

    def c11(qf):
        q = qf.reshape((9, 3))
        diff = q[bars[:, 1]] - q[bars[:, 0]]
        bar_c = 0.5 * (jnp.sum(diff * diff, axis=-1) - rl * rl)
        gauge = jnp.array([
            q[4, 0] - q_ref[4, 0], q[4, 1] - q_ref[4, 1], q[4, 2] - q_ref[4, 2],
            q[5, 1] - q_ref[5, 1], q[5, 2] - q_ref[5, 2], q[7, 2] - q_ref[7, 2],
        ], dtype=qf.dtype)
        return jnp.concatenate([bar_c, gauge], axis=0)

    def el11(qf):
        return hinge_energy(qf.reshape((9, 3)), hinges, ra, kh)

    v_res = run_verlet_chmc_chains(
        q0, m11, el11, c11, jax.random.PRNGKey(0),
        thickness=0.25, kappa=200.0, skin=0.05, chunk_size=15,
        n_samples=30, n_chains=4, step_size=0.04, n_leapfrog=4,
    )
    assert v_res.samples.shape == (4, 30, 27)
    assert float(v_res.accept_rate) > 0.7
    assert float(v_res.max_constraint_residual) < 1e-6
    assert float(v_res.max_tangent_residual) < 1e-6
    assert v_res.n_replays >= 1 and v_res.skin > 0.05


def test_quadratic_contact_energy_check_grads():
    from manifold_chmc.physics import quadratic_contact_energy, quadratic_contact_penalty

    # C^1 quadratic soft-contact penalty vanishing at d >= d_hat
    d_hat, kappa = 0.25, 500.0
    assert float(quadratic_contact_penalty(jnp.array(0.25), d_hat, kappa)) == 0.0
    assert float(quadratic_contact_penalty(jnp.array(0.40), d_hat, kappa)) == 0.0
    assert float(quadratic_contact_penalty(jnp.array(0.15), d_hat, kappa)) == pytest.approx(0.5 * kappa * 0.10**2)
    assert float(jax.grad(lambda d: quadratic_contact_penalty(d, d_hat, kappa))(jnp.array(0.25))) == 0.0

    # End-to-end reverse-mode float64 gradient verification on active-contact miura_1x1
    mesh = make_miura_ori_cell(fold_angle_deg=48.0, k_bar=0.0, k_crease=2.0, k_facet=40.0)
    pairs = build_contact_pairs(mesh, mollifier_factor=1e-3)
    rng = np.random.default_rng(7)
    q_pert = jnp.asarray(mesh.vertices + 0.015 * rng.standard_normal(mesh.vertices.shape), dtype=jnp.float64)
    d0 = float(min_panel_distance(q_pert, pairs))
    th = d0 + 0.12
    u_q = float(quadratic_contact_energy(q_pert, pairs, thickness=th, kappa=kappa))
    assert u_q > 0.0
    check_grads(
        jax.jit(lambda q: quadratic_contact_energy(q, pairs, thickness=th, kappa=kappa)),
        (q_pert,),
        order=1,
        modes=["rev"],
        rtol=1e-5,
        atol=1e-6,
        eps=1e-6,
    )


def test_sparse_and_banded_verlet_chmc_parity():
    from manifold_chmc.samplers import run_sparse_verlet_chmc_chains
    from manifold_chmc.samplers.rattle_chmc import (
        _banded_cho_factor,
        _banded_cho_solve,
        _build_bar_gauge_sparsity,
    )

    # 1. Exact algebraic parity of analytical sparse Gram & RCM-banded Cholesky on 75-DOF miura_2x2
    mesh = make_miura_ori_tessellation(2, 2, fold_angle_deg=35.0, k_bar=0.0, k_crease=2.0, k_facet=40.0)
    n_verts = mesh.vertices.shape[0]
    q0 = jnp.asarray(mesh.vertices.reshape(-1), dtype=jnp.float64)
    bars_np = np.asarray(mesh.bars, dtype=np.int32)
    bars_j = jnp.asarray(bars_np, dtype=jnp.int32)
    rl_j = jnp.asarray(mesh.bar_rest_lengths, dtype=jnp.float64)
    hinges_j = jnp.asarray(mesh.hinges, dtype=jnp.int32)
    ra_j = jnp.asarray(mesh.hinge_rest_angles, dtype=jnp.float64)
    kh_j = jnp.asarray(mesh.hinge_stiffness, dtype=jnp.float64)

    # Center vertex gauge for 5x5 grid (r=2, c=2 -> idx=12)
    gauge_dofs = np.array([12 * 3 + 0, 12 * 3 + 1, 12 * 3 + 2, 13 * 3 + 1, 13 * 3 + 2, 17 * 3 + 2], dtype=np.int32)
    gauge_ref = q0[jnp.asarray(gauge_dofs)]

    def c_dense(qf):
        q3 = qf.reshape((n_verts, 3))
        d = q3[bars_j[:, 1]] - q3[bars_j[:, 0]]
        return jnp.concatenate([0.5 * (jnp.sum(d * d, axis=-1) - rl_j * rl_j), qf[jnp.asarray(gauge_dofs)] - gauge_ref])

    J_dense = jax.jacrev(c_dense)(q0)
    reg = 1e-12
    G_dense = J_dense @ J_dense.T + reg * jnp.eye(J_dense.shape[0], dtype=jnp.float64)

    sp = _build_bar_gauge_sparsity(bars_np, gauge_dofs, use_rcm=True)
    m_total, bw = sp["m_total"], sp["bandwidth"]
    assert bw < m_total // 2
    q3 = q0.reshape((n_verts, 3))
    d = q3[bars_j[:, 1]] - q3[bars_j[:, 0]]
    diag_all = jnp.concatenate([2.0 * jnp.sum(d * d, axis=-1) + reg, jnp.full((len(gauge_dofs),), 1.0 + reg)])
    bb_i, bb_j, bb_s = jnp.asarray(sp["bb_i"]), jnp.asarray(sp["bb_j"]), jnp.asarray(sp["bb_s"], dtype=jnp.float64)
    bg_b, bg_g, bg_ax, bg_s = (
        jnp.asarray(sp["bg_bar"]),
        jnp.asarray(sp["bg_g"]),
        jnp.asarray(sp["bg_ax"]),
        jnp.asarray(sp["bg_s"], dtype=jnp.float64),
    )
    bb_v = bb_s * jnp.sum(d[bb_i] * d[bb_j], axis=-1)
    bg_v = bg_s * d[bg_b, bg_ax]
    G_sparse = jnp.zeros((m_total, m_total), dtype=jnp.float64)
    G_sparse = G_sparse.at[jnp.arange(m_total), jnp.arange(m_total)].add(diag_all)
    G_sparse = G_sparse.at[bb_i, bb_j].add(bb_v).at[bb_j, bb_i].add(bb_v)
    G_sparse = G_sparse.at[bg_b, bg_g].add(bg_v).at[bg_g, bg_b].add(bg_v)
    assert float(jnp.max(jnp.abs(G_dense - G_sparse))) < 1e-13

    perm = jnp.asarray(sp["perm"])
    inv_perm = jnp.asarray(sp["inv_perm"])
    ab = jnp.zeros((m_total + bw, bw + 1), dtype=jnp.float64).at[inv_perm, 0].add(diag_all)
    ab = ab.at[jnp.minimum(inv_perm[bb_i], inv_perm[bb_j]), jnp.abs(inv_perm[bb_i] - inv_perm[bb_j])].add(bb_v)
    ab = ab.at[jnp.minimum(inv_perm[bg_b], inv_perm[bg_g]), jnp.abs(inv_perm[bg_b] - inv_perm[bg_g])].add(bg_v)
    lb = _banded_cho_factor(ab, m_total, bw)
    rhs = jax.random.normal(jax.random.PRNGKey(5), shape=(m_total,), dtype=jnp.float64)
    x_dense = jnp.linalg.solve(G_dense, rhs)
    x_banded = _banded_cho_solve(lb, rhs[perm], m_total, bw)[inv_perm]
    assert float(jnp.max(jnp.abs(x_dense - x_banded))) < 1e-11

    # 2. Exact sampling parity between sparse_cholesky and banded_cholesky with strict RATTLE invariants
    def el_fn(qf):
        return hinge_energy(qf.reshape((n_verts, 3)), hinges_j, ra_j, kh_j)

    res_sp = run_sparse_verlet_chmc_chains(
        q0, mesh, gauge_dofs, el_fn, jax.random.PRNGKey(0),
        thickness=0.10, kappa=200.0, skin=0.40, chunk_size=10,
        n_samples=20, n_chains=2, step_size=0.03, n_leapfrog=4,
        gram_solver="sparse_cholesky",
    )
    res_bd = run_sparse_verlet_chmc_chains(
        q0, mesh, gauge_dofs, el_fn, jax.random.PRNGKey(0),
        thickness=0.10, kappa=200.0, skin=0.40, chunk_size=10,
        n_samples=20, n_chains=2, step_size=0.03, n_leapfrog=4,
        gram_solver="banded_cholesky",
    )
    assert res_bd.samples.shape == (2, 20, 75)
    assert float(res_bd.max_constraint_residual) < 1e-6
    assert float(res_bd.max_tangent_residual) < 1e-6
    assert float(res_sp.accept_rate) == pytest.approx(float(res_bd.accept_rate), abs=1e-12)
    assert float(jnp.max(jnp.abs(res_sp.samples - res_bd.samples))) < 1e-10

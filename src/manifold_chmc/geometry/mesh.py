"""Parametric N4B5 bar-and-hinge mesh generators for origami & metamaterials."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Literal, Sequence, Set, Tuple

import numpy as np


Edge = Tuple[int, int]


@dataclass(frozen=True)
class BarHingeMesh:
    """Triangulated N4B5 bar-and-hinge mesh representation.

    Attributes:
        vertices: Initial 3D vertex positions, shape (N, 3).
        bars: Edge vertex indices (i, j), shape (E, 2).
        bar_rest_lengths: Rest lengths L0 for each bar, shape (E,).
        bar_stiffness: Axial stiffness k_bar for each bar, shape (E,).
        hinges: Quad vertex indices (i, j, k, l) where (j, k) is the shared hinge
            edge and i, l are opposing vertices of the two adjacent triangles,
            shape (H, 4).
        hinge_rest_angles: Rest dihedral angles phi0 in radians, shape (H,).
        hinge_stiffness: Rotational stiffness k_hinge for each hinge, shape (H,).
        hinge_is_crease: Boolean mask distinguishing fold creases from facet
            triangulation diagonals, shape (H,).
        triangles: Triangle vertex indices, shape (F, 3).
        non_adjacent_pairs: Pairs of vertices (u, v) not sharing an edge, for
            finite-thickness contact barrier checks, shape (P, 2).
    """

    vertices: np.ndarray
    bars: np.ndarray
    bar_rest_lengths: np.ndarray
    bar_stiffness: np.ndarray
    hinges: np.ndarray
    hinge_rest_angles: np.ndarray
    hinge_stiffness: np.ndarray
    hinge_is_crease: np.ndarray
    triangles: np.ndarray
    non_adjacent_pairs: np.ndarray


def _canon_edge(u: int, v: int) -> Edge:
    return (int(u), int(v)) if u < v else (int(v), int(u))


def _compute_dihedral_np(verts: np.ndarray, hinges: np.ndarray) -> np.ndarray:
    """Compute signed dihedral angles in [-pi, pi] for hinge quads (i, j, k, l)."""
    if hinges.shape[0] == 0:
        return np.zeros((0,), dtype=np.float64)
    qi = verts[hinges[:, 0]]
    qj = verts[hinges[:, 1]]
    qk = verts[hinges[:, 2]]
    ql = verts[hinges[:, 3]]

    b1 = qi - qj
    b2 = qk - qj
    b3 = ql - qj

    m = np.cross(b1, b2)
    n = np.cross(b2, b3)
    b2_norm = np.linalg.norm(b2, axis=-1, keepdims=True)
    b2_hat = b2 / np.maximum(b2_norm, 1e-12)

    y = np.sum(np.cross(m, n) * b2_hat, axis=-1)
    x = np.sum(m * n, axis=-1)
    return np.arctan2(y, x)


def _non_adjacent_vertex_pairs(n_verts: int, bars: np.ndarray) -> np.ndarray:
    adj = set()
    for u, v in bars:
        adj.add(_canon_edge(int(u), int(v)))
    pairs = []
    for u in range(n_verts):
        for v in range(u + 1, n_verts):
            if (u, v) not in adj:
                pairs.append((u, v))
    return np.array(pairs, dtype=np.int32) if pairs else np.zeros((0, 2), dtype=np.int32)


def _build_bar_hinge_mesh(
    verts: np.ndarray,
    triangles: np.ndarray,
    k_bar: float,
    k_crease: float,
    k_facet: float = 0.0,
    facet_diagonals: Iterable[Edge] = (),
    edge_hinge_stiffness: Dict[Edge, float] | None = None,
    flat_diagonals: bool = True,
) -> BarHingeMesh:
    """Assemble bars, consistently oriented interior hinges, and contact topology.

    Triangles must form an oriented 2-manifold (with or without boundary). For each
    shared edge ``(j, k)`` traversed as ``j -> k`` in ``tri_a = (j, k, opp_jk)`` and
    ``k -> j`` in ``tri_b = (k, j, opp_kj)``, the emitted hinge is
    ``(opp_kj, j, k, opp_jk)``, giving ``phi = 0`` for coplanar triangles, ``phi > 0``
    for valley folds (folding toward the outward normal), and ``phi < 0`` for mountain
    folds.
    """
    verts = np.asarray(verts, dtype=np.float64)
    tris = np.asarray(triangles, dtype=np.int32)
    diag_set: Set[Edge] = {_canon_edge(u, v) for u, v in facet_diagonals}
    custom_k: Dict[Edge, float] = (
        {_canon_edge(u, v): float(val) for (u, v), val in edge_hinge_stiffness.items()}
        if edge_hinge_stiffness
        else {}
    )

    # Map undirected edge (u, v) -> list of (directed_edge, opposing_vertex).
    incident: Dict[Edge, list[Tuple[Edge, int]]] = {}
    for t0, t1, t2 in tris:
        a, b, c = int(t0), int(t1), int(t2)
        for u, v, opp in ((a, b, c), (b, c, a), (c, a, b)):
            key = _canon_edge(u, v)
            incident.setdefault(key, []).append(((u, v), opp))

    structural = sorted(e for e in incident if e not in diag_set)
    diagonals = sorted(e for e in incident if e in diag_set)
    ordered_edges = structural + diagonals

    bars = np.array(ordered_edges, dtype=np.int32) if ordered_edges else np.zeros((0, 2), dtype=np.int32)
    bar_rest_lengths = (
        np.linalg.norm(verts[bars[:, 1]] - verts[bars[:, 0]], axis=-1)
        if bars.shape[0] > 0
        else np.zeros((0,), dtype=np.float64)
    )
    bar_stiffness = np.full(len(bars), float(k_bar), dtype=np.float64)

    crease_hinges = []
    crease_k = []
    facet_hinges = []
    facet_k = []
    for edge in ordered_edges:
        inc = incident[edge]
        if len(inc) == 1:
            continue
        if len(inc) != 2:
            raise ValueError(f"Non-manifold edge {edge} shared by {len(inc)} triangles.")
        (d0, opp0), (d1, opp1) = inc
        if d0 == (d1[1], d1[0]):
            j, k = edge
            if d0 == (j, k):
                opp_jk, opp_kj = opp0, opp1
            else:
                opp_jk, opp_kj = opp1, opp0
            quad = (opp_kj, j, k, opp_jk)
        else:
            raise ValueError(
                f"Inconsistent triangle winding across shared edge {edge}: {d0} vs {d1}."
            )

        if edge in diag_set:
            facet_hinges.append(quad)
            facet_k.append(custom_k.get(edge, float(k_facet)))
        else:
            crease_hinges.append(quad)
            crease_k.append(custom_k.get(edge, float(k_crease)))

    hinge_list = crease_hinges + facet_hinges
    hinges = np.array(hinge_list, dtype=np.int32) if hinge_list else np.zeros((0, 4), dtype=np.int32)
    hinge_is_crease = np.array([True] * len(crease_hinges) + [False] * len(facet_hinges), dtype=bool)
    hinge_stiffness = np.array(crease_k + facet_k, dtype=np.float64)
    hinge_rest_angles = _compute_dihedral_np(verts, hinges)
    if flat_diagonals and np.any(~hinge_is_crease):
        hinge_rest_angles[~hinge_is_crease] = 0.0

    non_adj = _non_adjacent_vertex_pairs(len(verts), bars)

    return BarHingeMesh(
        vertices=verts,
        bars=bars,
        bar_rest_lengths=bar_rest_lengths,
        bar_stiffness=bar_stiffness,
        hinges=hinges,
        hinge_rest_angles=hinge_rest_angles,
        hinge_stiffness=hinge_stiffness,
        hinge_is_crease=hinge_is_crease,
        triangles=tris,
        non_adjacent_pairs=non_adj,
    )


def make_miura_ori_tessellation(
    n_rows: int = 1,
    n_cols: int = 1,
    a: float = 1.0,
    b: float = 1.0,
    alpha_deg: float = 60.0,
    fold_angle_deg: float = 35.0,
    k_bar: float = 100.0,
    k_crease: float = 1.0,
    k_facet: float = 25.0,
) -> BarHingeMesh:
    """Generate an exact rigid-foldable ``n_rows x n_cols`` Miura-ori tessellation.

    Each unit cell consists of 2x2 parallelogram quads, yielding
    ``(2 * n_rows + 1) * (2 * n_cols + 1)`` vertices and
    ``8 * n_rows * n_cols`` triangles. For any ``fold_angle_deg in [0, alpha_deg)``,
    all facets remain exact flat parallelograms with side lengths ``(a, b)`` and
    interior angle ``alpha_deg`` (zero bar-length drift).
    """
    if n_rows < 1 or n_cols < 1:
        raise ValueError(f"n_rows ({n_rows}) and n_cols ({n_cols}) must be >= 1.")
    if a <= 0.0 or b <= 0.0:
        raise ValueError("Panel edge lengths a and b must be positive.")
    alpha = np.deg2rad(alpha_deg)
    theta = np.deg2rad(fold_angle_deg)
    if not (0.0 < alpha < np.pi):
        raise ValueError(f"alpha_deg ({alpha_deg}) must be in (0, 180).")
    max_fold_deg = min(alpha_deg, 180.0 - alpha_deg)
    if not (0.0 <= fold_angle_deg < max_fold_deg):
        raise ValueError(
            f"fold_angle_deg ({fold_angle_deg}) must be in [0, {max_fold_deg:.4f}) "
            f"for alpha_deg={alpha_deg}."
        )

    sx = a * np.cos(theta)
    sz = a * np.sin(theta)
    ratio = np.cos(alpha) / np.cos(theta)
    if abs(ratio) > 1.0:
        raise ValueError(
            f"Incompatible fold_angle_deg={fold_angle_deg} for alpha_deg={alpha_deg}: "
            f"|cos(alpha)/cos(theta)| = {abs(ratio):.6f} > 1."
        )
    xy = b * ratio
    yy = b * np.sqrt(max(1.0 - ratio * ratio, 0.0))

    n_r = 2 * n_rows + 1
    n_c = 2 * n_cols + 1
    verts = np.zeros((n_r * n_c, 3), dtype=np.float64)
    for r in range(n_r):
        y_val = (r - n_rows) * yy
        x_shift = xy * (1 - (r % 2))
        for c in range(n_c):
            x_val = (c - n_cols) * sx + x_shift
            z_val = sz * (1 - (c % 2))
            verts[r * n_c + c] = (x_val, y_val, z_val)

    tris_list = []
    facet_diagonals = []
    for r in range(n_r - 1):
        for c in range(n_c - 1):
            v00 = r * n_c + c
            v01 = r * n_c + c + 1
            v10 = (r + 1) * n_c + c
            v11 = (r + 1) * n_c + c + 1
            tris_list.append([v00, v01, v11])
            tris_list.append([v00, v11, v10])
            facet_diagonals.append((v00, v11))

    return _build_bar_hinge_mesh(
        verts=verts,
        triangles=np.array(tris_list, dtype=np.int32),
        k_bar=k_bar,
        k_crease=k_crease,
        k_facet=k_facet,
        facet_diagonals=facet_diagonals,
        flat_diagonals=True,
    )


def make_miura_ori_cell(
    a: float = 1.0,
    b: float = 1.0,
    alpha_deg: float = 60.0,
    fold_angle_deg: float = 35.0,
    k_bar: float = 100.0,
    k_crease: float = 1.0,
    k_facet: float = 25.0,
) -> BarHingeMesh:
    """Generate an exact rigid-foldable 3x3 Miura-ori unit cell (9 vertices, 4 quads)."""
    return make_miura_ori_tessellation(
        n_rows=1,
        n_cols=1,
        a=a,
        b=b,
        alpha_deg=alpha_deg,
        fold_angle_deg=fold_angle_deg,
        k_bar=k_bar,
        k_crease=k_crease,
        k_facet=k_facet,
    )


def kresling_dual_state(
    n_sides: int,
    radius: float,
    height: float,
    twist_deg: float,
) -> Tuple[float, float] | None:
    """Compute the second zero-bar-strain Kresling equilibrium ``(h_dual, twist_dual_deg)``.

    Returns ``None`` if no real collapsed/deployed twin exists with ``h_dual >= 0``
    and ``0 < twist_dual < 180`` deg.
    """
    if n_sides < 3 or radius <= 0.0 or height < 0.0:
        raise ValueError("Require n_sides >= 3, radius > 0, height >= 0.")
    delta = 2.0 * np.pi / n_sides
    twist = np.deg2rad(twist_deg)
    twist_dual = np.pi - delta - twist
    if not (0.0 < twist_dual < np.pi):
        return None
    h_dual_sq = height * height + 4.0 * radius * radius * (
        np.sin(0.5 * twist) ** 2 - np.sin(0.5 * twist_dual) ** 2
    )
    if h_dual_sq < -1e-15:
        return None
    return float(np.sqrt(max(h_dual_sq, 0.0))), float(np.rad2deg(twist_dual))


def _broadcast_story_param(
    value: float | Sequence[float],
    n_stories: int,
    name: str,
) -> np.ndarray:
    if np.ndim(value) == 0:
        return np.full(n_stories, float(value), dtype=np.float64)
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape != (n_stories,):
        raise ValueError(f"{name} must be a scalar or sequence of length {n_stories}, got {arr.shape}.")
    return arr


def make_kresling_tower(
    n_stories: int = 3,
    n_sides: int = 6,
    radius: float = 1.0,
    story_height: float | Sequence[float] = 1.2,
    twist_deg: float | Sequence[float] = 35.0,
    chirality: Literal["alternating", "uniform"] = "alternating",
    k_bar: float = 100.0,
    k_crease: float = 1.0,
    k_ring_crease: float | None = None,
) -> BarHingeMesh:
    """Generate a multi-story bistable Kresling cylindrical origami tower.

    Args:
        n_stories: Number of stacked Kresling stories (>= 1).
        n_sides: Polygon sides per horizontal ring (>= 3).
        radius: Circumradius of every horizontal polygon ring (> 0).
        story_height: Height per story (scalar or length-``n_stories`` sequence).
        twist_deg: Relative twist magnitude in degrees per story (scalar or
            length-``n_stories`` sequence).
        chirality: ``"alternating"`` flips twist and diagonal handedness on odd
            stories (canceling net end-to-end twist for uniform stories);
            ``"uniform"`` keeps identical handedness across all stories.
        k_bar: Axial bar stiffness.
        k_crease: Rotational stiffness for vertical and diagonal creases.
        k_ring_crease: Rotational stiffness for interior horizontal inter-story
            ring creases (defaults to ``k_crease``).
    """
    if n_stories < 1:
        raise ValueError(f"n_stories ({n_stories}) must be >= 1.")
    if n_sides < 3:
        raise ValueError(f"n_sides ({n_sides}) must be >= 3.")
    if radius <= 0.0:
        raise ValueError(f"radius ({radius}) must be > 0.")
    if chirality not in ("alternating", "uniform"):
        raise ValueError(f"chirality must be 'alternating' or 'uniform', got {chirality!r}.")

    heights = _broadcast_story_param(story_height, n_stories, "story_height")
    twists = np.deg2rad(_broadcast_story_param(twist_deg, n_stories, "twist_deg"))
    if np.any(heights < 0.0):
        raise ValueError("story_height entries must be non-negative.")

    base_angles = np.linspace(0.0, 2.0 * np.pi, n_sides, endpoint=False)
    signs = [1.0 if (chirality == "uniform" or s % 2 == 0) else -1.0 for s in range(n_stories)]

    rings = []
    phi_cum = 0.0
    z_cum = 0.0
    for k in range(n_stories + 1):
        ang = base_angles + phi_cum
        ring = np.stack(
            [radius * np.cos(ang), radius * np.sin(ang), np.full(n_sides, z_cum)],
            axis=-1,
        )
        rings.append(ring)
        if k < n_stories:
            phi_cum += signs[k] * twists[k]
            z_cum += heights[k]
    verts = np.concatenate(rings, axis=0).astype(np.float64)

    tris_list = []
    ring_edges: Dict[Edge, float] = {}
    ring_k = float(k_crease if k_ring_crease is None else k_ring_crease)
    for s in range(n_stories):
        sgn = signs[s]
        for i in range(n_sides):
            j = (i + 1) % n_sides
            bi, bj = s * n_sides + i, s * n_sides + j
            ti, tj = (s + 1) * n_sides + i, (s + 1) * n_sides + j
            if sgn > 0.0:
                tris_list.extend([[bi, bj, tj], [bi, tj, ti]])
            else:
                # Mirror diagonal (bj, ti) so odd stories are exact reflections of even ones.
                tris_list.extend([[bi, bj, ti], [bj, tj, ti]])
            if s < n_stories - 1:
                ring_edges[_canon_edge(ti, tj)] = ring_k

    return _build_bar_hinge_mesh(
        verts=verts,
        triangles=np.array(tris_list, dtype=np.int32),
        k_bar=k_bar,
        k_crease=k_crease,
        edge_hinge_stiffness=ring_edges,
    )


def make_kresling_cell(
    n_sides: int = 6,
    radius: float = 1.0,
    height: float = 1.2,
    twist_deg: float = 35.0,
    k_bar: float = 100.0,
    k_crease: float = 1.0,
) -> BarHingeMesh:
    """Generate a single-story bistable Kresling cylindrical origami cell."""
    return make_kresling_tower(
        n_stories=1,
        n_sides=n_sides,
        radius=radius,
        story_height=height,
        twist_deg=twist_deg,
        chirality="uniform",
        k_bar=k_bar,
        k_crease=k_crease,
    )


def make_cylindrical_stent(
    n_circ: int = 6,
    n_axial: int = 2,
    a: float = 1.0,
    b: float = 1.0,
    deployment_angle_deg: float = 35.0,
    branch: Literal["pleated", "waterbomb"] = "pleated",
    k_bar: float = 100.0,
    k_crease: float = 1.0,
) -> BarHingeMesh:
    """Generate a radially deployable Kuribayashi-You waterbomb cylindrical origami stent.

    Each unit cell is a flat ``2b`` (circumferential) by ``2a`` (axial) rectangle
    subdivided into 6 triangles around a central degree-6 waterbomb vertex. Across
    all valid ``deployment_angle_deg`` values ``psi in (0, 180 - 180 / n_circ)``,
    every bar has exact length ``a``, ``b``, ``2a``, or ``sqrt(a^2 + b^2)`` (exact
    1-DOF rigid foldability).

    Args:
        n_circ: Number of waterbomb cells around the circumference (>= 3).
        n_axial: Number of axial rings (>= 1).
        a: Half axial height of each waterbomb unit cell (> 0).
        b: Half circumferential width of each waterbomb unit cell (> 0).
        deployment_angle_deg: Radial deployment parameter ``psi`` in degrees.
            Small ``psi`` gives a crimped stent; ``psi = 90 - 90 / n_circ``
            gives a circular ``2 * n_circ``-gon cylinder (``r_1 = r_c``). At the
            bifurcation ``psi = 90 - 180 / n_circ``, ``"pleated"`` and
            ``"waterbomb"`` coincide identically for ``n_axial = 1``.
        branch: ``"pleated"`` builds an arbitrary-``n_axial`` staggered
            Kuribayashi-You stent along the exact uniform star-pleated branch.
            ``"waterbomb"`` builds the single-ring (``n_axial = 1``) popped 3D
            symmetric waterbomb branch (Chen et al. 2016) with non-zero dihedral
            angles on all 6 creases around every waterbomb vertex.
        k_bar: Axial bar stiffness.
        k_crease: Rotational stiffness for all interior fold creases.
    """
    if n_circ < 3:
        raise ValueError(f"n_circ ({n_circ}) must be >= 3.")
    if n_axial < 1:
        raise ValueError(f"n_axial ({n_axial}) must be >= 1.")
    if a <= 0.0 or b <= 0.0:
        raise ValueError("Cell half-dimensions a and b must be positive.")
    if branch not in ("pleated", "waterbomb"):
        raise ValueError(f"branch must be 'pleated' or 'waterbomb', got {branch!r}.")

    phi0 = np.pi / n_circ
    max_deg = 180.0 - 180.0 / n_circ
    if not (0.0 < deployment_angle_deg < max_deg):
        raise ValueError(
            f"deployment_angle_deg ({deployment_angle_deg}) must be in (0, {max_deg:.4f})."
        )

    psi = np.deg2rad(deployment_angle_deg)
    sin_phi = np.sin(phi0)
    r1 = b * np.sin(psi + phi0) / sin_phi
    rc = b * np.sin(psi) / sin_phi

    n_ring = 2 * n_circ
    verts_list = []
    ring_offsets = []
    mid_offsets = []

    if branch == "pleated":
        for s in range(n_axial + 1):
            ring_offsets.append(len(verts_list))
            z = 2.0 * s * a
            for j in range(n_ring):
                r = r1 if (j % 2 == 0) else rc
                ang = j * phi0
                verts_list.append((r * np.cos(ang), r * np.sin(ang), z))
            if s < n_axial:
                mid_offsets.append(len(verts_list))
                zm = (2.0 * s + 1.0) * a
                for i in range(n_circ):
                    jj = (2 * i + 1) if (s % 2 == 0) else (2 * i)
                    r = rc if (s % 2 == 0) else r1
                    ang = jj * phi0
                    verts_list.append((r * np.cos(ang), r * np.sin(ang), zm))
    else:
        if n_axial != 1:
            raise ValueError(
                "branch='waterbomb' supports n_axial=1 (exact uniform-radius symmetric "
                "3D waterbomb ring; Chen et al. 2016). Use branch='pleated' for n_axial > 1."
            )
        u = r1 * np.cos(phi0) - rc
        denom = a * a + u * u
        r2 = rc + 2.0 * a * a * u / denom
        h2 = a * (a * a - u * u) / denom
        if r2 <= 1e-8 or h2 <= 1e-8:
            raise ValueError(
                f"Invalid waterbomb branch geometry at deployment_angle_deg={deployment_angle_deg}: "
                f"r2={r2:.6f}, h2={h2:.6f} (both must be > 0)."
            )

        # Bottom ring shifted so z_min = 0 (matching branch='pleated' at the bifurcation).
        ring_offsets.append(len(verts_list))
        for j in range(n_ring):
            r = r1 if (j % 2 == 0) else r2
            z = 0.0 if (j % 2 == 0) else (a - h2)
            ang = j * phi0
            verts_list.append((r * np.cos(ang), r * np.sin(ang), z))

        mid_offsets.append(len(verts_list))
        for i in range(n_circ):
            ang = (2 * i + 1) * phi0
            verts_list.append((rc * np.cos(ang), rc * np.sin(ang), a))

        ring_offsets.append(len(verts_list))
        for j in range(n_ring):
            r = r1 if (j % 2 == 0) else r2
            z = 2.0 * a if (j % 2 == 0) else (a + h2)
            ang = j * phi0
            verts_list.append((r * np.cos(ang), r * np.sin(ang), z))

    tris_list = []
    for s in range(n_axial):
        rb = ring_offsets[s]
        rt = ring_offsets[s + 1]
        rm = mid_offsets[s]
        shift = 0 if (s % 2 == 0) else -1
        for i in range(n_circ):
            jl = (2 * i + shift) % n_ring
            jm = (2 * i + 1 + shift) % n_ring
            jr = (2 * i + 2 + shift) % n_ring
            bl, bm, br = rb + jl, rb + jm, rb + jr
            tl, tm, tr = rt + jl, rt + jm, rt + jr
            c = rm + i
            # Outward-oriented (CCW from outside the cylinder) 6-triangle waterbomb fan.
            tris_list.extend(
                [
                    [c, bl, bm],
                    [c, bm, br],
                    [c, br, tr],
                    [c, tr, tm],
                    [c, tm, tl],
                    [c, tl, bl],
                ]
            )

    return _build_bar_hinge_mesh(
        verts=np.array(verts_list, dtype=np.float64),
        triangles=np.array(tris_list, dtype=np.int32),
        k_bar=k_bar,
        k_crease=k_crease,
    )

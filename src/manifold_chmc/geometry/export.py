"""Fabrication exporters: isometric 2D SVG cut-fold patterns and watertight 3D STL meshes."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Set, Tuple
from xml.sax.saxutils import escape

import numpy as np
import trimesh

from manifold_chmc.geometry.mesh import BarHingeMesh, _canon_edge, _compute_dihedral_np


@dataclass(frozen=True)
class UnfoldedPattern:
    """Isometrically unfolded 2D crease pattern derived from a 3D triangulated mesh.

    Attributes:
        tri_coords_2d: Placed 2D triangle vertex coordinates, shape ``(F, 3, 2)``.
        cut_segments: Outer boundary and seam cut segments, shape ``(N_cut, 2, 2)``.
        mountain_segments: Mountain-fold crease segments (``phi < -angle_tol``), shape ``(N_m, 2, 2)``.
        valley_segments: Valley-fold crease segments (``phi > +angle_tol``), shape ``(N_v, 2, 2)``.
        flat_segments: Flat / facet-diagonal segments (``|phi| <= angle_tol``), shape ``(N_f, 2, 2)``.
        glue_tab_polygons: Optional trapezoid glue-tab polylines along cylindrical cut seams,
            shape ``(N_tab, 4, 2)`` where vertices 0..3 trace the outward tab perimeter.
        max_length_error: Maximum absolute difference between 2D unfolded and 3D edge lengths.
    """

    tri_coords_2d: np.ndarray
    cut_segments: np.ndarray
    mountain_segments: np.ndarray
    valley_segments: np.ndarray
    flat_segments: np.ndarray
    glue_tab_polygons: np.ndarray
    max_length_error: float


@dataclass(frozen=True)
class SVGExportInfo:
    """Summary metadata returned by ``export_svg_pattern``."""

    path: Path
    width_mm: float
    height_mm: float
    n_cut_edges: int
    n_mountain_edges: int
    n_valley_edges: int
    n_flat_edges: int
    n_glue_tabs: int
    max_length_error: float


@dataclass(frozen=True)
class STLExportInfo:
    """Summary metadata returned by ``export_stl_mesh``."""

    path: Path
    n_vertices: int
    n_faces: int
    is_watertight: bool
    volume_mm3: float
    bounds_mm: np.ndarray


def _place_third_vertex_2d(
    p_a: np.ndarray,
    p_b: np.ndarray,
    l_ab: float,
    l_ac: float,
    l_bc: float,
    side: float = 1.0,
) -> np.ndarray:
    """Place vertex C at exact distances (l_ac, l_bc) from (p_a, p_b) on left (+1) or right (-1) side."""
    e = (p_b - p_a) / max(l_ab, 1e-15)
    n_left = np.array([-e[1], e[0]], dtype=np.float64)
    x = (l_ab * l_ab + l_ac * l_ac - l_bc * l_bc) / max(2.0 * l_ab, 1e-15)
    y_sq = max(l_ac * l_ac - x * x, 0.0)
    return p_a + x * e + side * np.sqrt(y_sq) * n_left


def unfold_mesh_2d(
    mesh: BarHingeMesh,
    q: np.ndarray | None = None,
    angle_tol: float = 1e-3,
    glue_tab_width: float = 0.0,
    include_facet_diagonals: bool = False,
) -> UnfoldedPattern:
    """Isometrically unfold a developable ``BarHingeMesh`` into a 2D cut-and-fold pattern.

    Uses exact 3D edge lengths from ``q`` (or ``mesh.vertices`` if ``q is None``) so
    every triangle preserves its 3D side lengths to machine precision. For topological
    cylinders (``V - E + F == 0``), automatically introduces a clean longitudinal seam
    cut along the ``theta = +-pi`` meridian so the cylinder unrolls into a single strip.
    """
    verts = (
        np.asarray(mesh.vertices, dtype=np.float64)
        if q is None
        else np.asarray(q, dtype=np.float64).reshape((-1, 3))
    )
    tris = np.asarray(mesh.triangles, dtype=np.int32)
    n_tris = int(tris.shape[0])
    if n_tris == 0:
        empty_seg = np.zeros((0, 2, 2), dtype=np.float64)
        return UnfoldedPattern(
            np.zeros((0, 3, 2)), empty_seg, empty_seg, empty_seg, empty_seg, np.zeros((0, 4, 2)), 0.0
        )

    # Map undirected edge -> list of (tri_idx, local_i, local_j, u, v) where (u -> v) is directed in tri
    edge_inc: Dict[Tuple[int, int], List[Tuple[int, int, int, int, int]]] = {}
    for f_idx, (v0, v1, v2) in enumerate(tris):
        tri_v = (int(v0), int(v1), int(v2))
        for li in range(3):
            lj = (li + 1) % 3
            u, v = tri_v[li], tri_v[lj]
            edge_inc.setdefault(_canon_edge(u, v), []).append((f_idx, li, lj, u, v))

    # Build dual adjacency and detect longitudinal seam cuts for cylinders (V - E + F == 0)
    euler = int(verts.shape[0]) - len(edge_inc) + n_tris
    tri_centers = np.mean(verts[tris], axis=1)
    tri_phi = np.arctan2(tri_centers[:, 1], tri_centers[:, 0])

    preferred_cuts: Set[Tuple[int, int]] = set()
    if euler == 0:
        for edge, inc in edge_inc.items():
            if len(inc) == 2:
                f_a, f_b = inc[0][0], inc[1][0]
                if abs(float(tri_phi[f_a] - tri_phi[f_b])) > np.pi:
                    preferred_cuts.add(edge)

    adj_primary: List[List[Tuple[int, Tuple[int, int]]]] = [[] for _ in range(n_tris)]
    adj_fallback: List[List[Tuple[int, Tuple[int, int]]]] = [[] for _ in range(n_tris)]
    for edge, inc in edge_inc.items():
        if len(inc) == 2:
            f_a, f_b = inc[0][0], inc[1][0]
            if edge in preferred_cuts:
                adj_fallback[f_a].append((f_b, edge))
                adj_fallback[f_b].append((f_a, edge))
            else:
                adj_primary[f_a].append((f_b, edge))
                adj_primary[f_b].append((f_a, edge))

    def _edge_len(u: int, v: int) -> float:
        return float(np.linalg.norm(verts[v] - verts[u]))

    # BFS isometric placement
    placed = np.zeros(n_tris, dtype=bool)
    coords = np.zeros((n_tris, 3, 2), dtype=np.float64)

    def _seed_triangle(f0: int, x_offset: float) -> None:
        v0, v1, v2 = (int(tris[f0, 0]), int(tris[f0, 1]), int(tris[f0, 2]))
        l01, l02, l12 = _edge_len(v0, v1), _edge_len(v0, v2), _edge_len(v1, v2)
        p0 = np.array([x_offset, 0.0], dtype=np.float64)
        p1 = np.array([x_offset + l01, 0.0], dtype=np.float64)
        p2 = _place_third_vertex_2d(p0, p1, l01, l02, l12, side=1.0)
        coords[f0] = np.stack([p0, p1, p2], axis=0)
        placed[f0] = True

    def _expand_from(start_f: int, use_fallback: bool) -> None:
        queue: deque[int] = deque([start_f])
        while queue:
            cur = queue.popleft()
            neighbors = adj_primary[cur] + (adj_fallback[cur] if use_fallback else [])
            for nb, edge in neighbors:
                if placed[nb]:
                    continue
                inc = edge_inc[edge]
                cur_rec = inc[0] if inc[0][0] == cur else inc[1]
                nb_rec = inc[1] if inc[0][0] == cur else inc[0]
                _, cur_li, cur_lj, u_cur, v_cur = cur_rec
                _, nb_li, nb_lj, u_nb, v_nb = nb_rec
                nb_lk = 3 - nb_li - nb_lj
                w_nb = int(tris[nb, nb_lk])

                # Map cur's placed endpoints to nb's shared edge vertices
                if u_nb == v_cur and v_nb == u_cur:
                    p_u_nb = coords[cur, cur_lj]
                    p_v_nb = coords[cur, cur_li]
                    # In nb, edge is u_nb -> v_nb (reversed from cur), so nb's third vertex lies on +1 left of (u_nb -> v_nb)
                    side = 1.0
                else:
                    p_u_nb = coords[cur, cur_li]
                    p_v_nb = coords[cur, cur_lj]
                    side = -1.0

                l_uv = _edge_len(u_nb, v_nb)
                l_uw = _edge_len(u_nb, w_nb)
                l_vw = _edge_len(v_nb, w_nb)
                p_w = _place_third_vertex_2d(p_u_nb, p_v_nb, l_uv, l_uw, l_vw, side=side)

                coords[nb, nb_li] = p_u_nb
                coords[nb, nb_lj] = p_v_nb
                coords[nb, nb_lk] = p_w
                placed[nb] = True
                queue.append(nb)

    _seed_triangle(0, 0.0)
    _expand_from(0, use_fallback=False)
    # If preferred cuts split a component, reconnect via fallback edges before seeding disjoint parts
    if not np.all(placed):
        for f_idx in range(n_tris):
            if placed[f_idx]:
                _expand_from(f_idx, use_fallback=True)
    while not np.all(placed):
        next_f = int(np.argmax(~placed))
        x_off = float(np.max(coords[placed, :, 0])) + 0.5
        _seed_triangle(next_f, x_off)
        _expand_from(next_f, use_fallback=True)

    # Align unfolded pattern to its minimum-area enclosing bounding box (width >= height)
    # via a proper 2D rotation (det=+1, preserving CCW orientation & exact edge lengths).
    pts_flat = coords.reshape((-1, 2))
    if pts_flat.shape[0] >= 3:
        from scipy.spatial import ConvexHull

        try:
            hull_pts = pts_flat[ConvexHull(pts_flat).vertices]
            edge_vecs = np.roll(hull_pts, -1, axis=0) - hull_pts
            cand_angles = np.arctan2(edge_vecs[:, 1], edge_vecs[:, 0])
            best_area = float("inf")
            best_angle = 0.0
            for ang in cand_angles:
                ca, sa = np.cos(-ang), np.sin(-ang)
                r = np.array([[ca, -sa], [sa, ca]], dtype=np.float64)
                proj = hull_pts @ r.T
                w, h = np.max(proj, axis=0) - np.min(proj, axis=0)
                area = float(w * h)
                if area < best_area - 1e-12:
                    best_area = area
                    best_angle = float(ang if w >= h else ang + 0.5 * np.pi)
            ca, sa = np.cos(-best_angle), np.sin(-best_angle)
            rot = np.array([[ca, -sa], [sa, ca]], dtype=np.float64)
            coords = coords @ rot.T
        except Exception:
            pass

    # Shift coordinates so bounding box starts at (0, 0)
    xy_min = np.min(coords.reshape((-1, 2)), axis=0)
    coords = coords - xy_min[None, None, :]

    # Compute exact length distortion across every triangle edge
    max_err = 0.0
    for f_idx in range(n_tris):
        for li in range(3):
            lj = (li + 1) % 3
            l3 = _edge_len(int(tris[f_idx, li]), int(tris[f_idx, lj]))
            l2 = float(np.linalg.norm(coords[f_idx, lj] - coords[f_idx, li]))
            max_err = max(max_err, abs(l2 - l3))

    # Dihedral angles on current geometry for mountain/valley classification
    phi_cur = _compute_dihedral_np(verts, mesh.hinges)
    edge_phi: Dict[Tuple[int, int], float] = {}
    edge_is_crease: Dict[Tuple[int, int], bool] = {}
    for h_idx, quad in enumerate(mesh.hinges):
        key = _canon_edge(int(quad[1]), int(quad[2]))
        edge_phi[key] = float(phi_cur[h_idx])
        edge_is_crease[key] = bool(mesh.hinge_is_crease[h_idx])

    cuts: List[np.ndarray] = []
    mountains: List[np.ndarray] = []
    valleys: List[np.ndarray] = []
    flats: List[np.ndarray] = []
    tabs: List[np.ndarray] = []

    for edge, inc in sorted(edge_inc.items()):
        if len(inc) == 1:
            f0, li, lj, _, _ = inc[0]
            cuts.append(np.stack([coords[f0, li], coords[f0, lj]], axis=0))
            continue

        (f0, li0, lj0, u0, v0), (f1, li1, lj1, u1, v1) = inc[0], inc[1]
        p0_a, p0_b = coords[f0, li0], coords[f0, lj0]
        p1_a, p1_b = coords[f1, li1], coords[f1, lj1]
        # Check if the two triangle copies coincide in 2D (interior fold) or were split (seam cut)
        same_fwd = np.linalg.norm(p0_a - p1_a) < 1e-5 and np.linalg.norm(p0_b - p1_b) < 1e-5
        same_rev = np.linalg.norm(p0_a - p1_b) < 1e-5 and np.linalg.norm(p0_b - p1_a) < 1e-5
        if same_fwd or same_rev:
            seg = np.stack([p0_a, p0_b], axis=0)
            is_crease = edge_is_crease.get(edge, True)
            phi = edge_phi.get(edge, 0.0)
            if not is_crease:
                if include_facet_diagonals:
                    flats.append(seg)
            elif phi < -angle_tol:
                mountains.append(seg)
            elif phi > angle_tol:
                valleys.append(seg)
            else:
                flats.append(seg)
        else:
            # Cylindrical seam cut: both split edges are outer boundaries; add glue tab on f0 side
            cuts.append(np.stack([p1_a, p1_b], axis=0))
            if glue_tab_width > 0.0:
                seg_vec = p0_b - p0_a
                seg_len = float(np.linalg.norm(seg_vec))
                if seg_len > 1e-9:
                    # Outward normal of CCW triangle f0 across directed edge p0_a -> p0_b is right normal
                    e_hat = seg_vec / seg_len
                    out_n = np.array([e_hat[1], -e_hat[0]], dtype=np.float64)
                    inset = min(0.2 * seg_len, 0.7 * glue_tab_width)
                    t_a = p0_a + inset * e_hat + glue_tab_width * out_n
                    t_b = p0_b - inset * e_hat + glue_tab_width * out_n
                    tabs.append(np.stack([p0_a, t_a, t_b, p0_b], axis=0))
                    # Classify the seam fold into the glue tab by its true 3D dihedral sign
                    seam_seg = np.stack([p0_a, p0_b], axis=0)
                    phi_seam = edge_phi.get(edge, 0.0)
                    if phi_seam < -angle_tol:
                        mountains.append(seam_seg)
                    elif phi_seam > angle_tol:
                        valleys.append(seam_seg)
                    else:
                        flats.append(seam_seg)
                else:
                    cuts.append(np.stack([p0_a, p0_b], axis=0))
            else:
                cuts.append(np.stack([p0_a, p0_b], axis=0))

    def _arr(lst: List[np.ndarray], shape_tail: Tuple[int, ...]) -> np.ndarray:
        return np.stack(lst, axis=0) if lst else np.zeros((0,) + shape_tail, dtype=np.float64)

    return UnfoldedPattern(
        tri_coords_2d=coords,
        cut_segments=_arr(cuts, (2, 2)),
        mountain_segments=_arr(mountains, (2, 2)),
        valley_segments=_arr(valleys, (2, 2)),
        flat_segments=_arr(flats, (2, 2)),
        glue_tab_polygons=_arr(tabs, (4, 2)),
        max_length_error=max_err,
    )


def export_svg_pattern(
    mesh: BarHingeMesh,
    path: str | Path,
    q: np.ndarray | None = None,
    scale_mm: float = 40.0,
    margin_mm: float = 12.0,
    glue_tab_mm: float = 8.0,
    include_facet_diagonals: bool = False,
    title: str = "",
) -> SVGExportInfo:
    """Export a printable laser-cutter / cardstock SVG cut-and-fold pattern (in mm).

    Color & line convention:
    - Solid red (``#d62728``): Cut boundaries & glue-tab outer contours.
    - Dashed blue (``#1f77b4``): Mountain folds (``phi < 0``).
    - Dash-dot green (``#2ca02c``): Valley folds (``phi > 0``).
    - Dotted gray (``#999999``): Flat creases / optional facet diagonals.
    """
    if scale_mm <= 0.0:
        raise ValueError(f"scale_mm ({scale_mm}) must be > 0.")

    pat = unfold_mesh_2d(
        mesh,
        q=q,
        glue_tab_width=glue_tab_mm / scale_mm if glue_tab_mm > 0.0 else 0.0,
        include_facet_diagonals=include_facet_diagonals,
    )

    all_pts = [pat.tri_coords_2d.reshape((-1, 2))]
    if pat.glue_tab_polygons.shape[0] > 0:
        all_pts.append(pat.glue_tab_polygons.reshape((-1, 2)))
    pts_mm = np.concatenate(all_pts, axis=0) * scale_mm
    min_xy = np.min(pts_mm, axis=0)
    max_xy = np.max(pts_mm, axis=0)
    span_x, span_y = float(max_xy[0] - min_xy[0]), float(max_xy[1] - min_xy[1])

    footer_mm = 16.0
    width_mm = span_x + 2.0 * margin_mm
    height_mm = span_y + 2.0 * margin_mm + footer_mm

    def _tx(pt: np.ndarray) -> Tuple[float, float]:
        x = float(pt[0] * scale_mm - min_xy[0] + margin_mm)
        # Flip y so SVG top-down matches mathematical +y upward
        y = float(margin_mm + span_y - (pt[1] * scale_mm - min_xy[1]))
        return x, y

    svg_lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" '
            f'width="{width_mm:.2f}mm" height="{height_mm:.2f}mm" '
            f'viewBox="0 0 {width_mm:.2f} {height_mm:.2f}">'
        ),
        '  <rect width="100%" height="100%" fill="#ffffff"/>',
    ]

    # Subtle panel fill for readability when printing on cardstock
    svg_lines.append('  <g id="panels" fill="#f7f9fc" stroke="none">')
    for tri in pat.tri_coords_2d:
        pts_str = " ".join(f"{x:.3f},{y:.3f}" for x, y in (_tx(tri[0]), _tx(tri[1]), _tx(tri[2])))
        svg_lines.append(f'    <polygon points="{pts_str}"/>')
    svg_lines.append("  </g>")

    def _emit_segments(group_id: str, segs: np.ndarray, stroke: str, width: str, dash: str = "") -> None:
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        svg_lines.append(
            f'  <g id="{group_id}" fill="none" stroke="{stroke}" stroke-width="{width}" '
            f'stroke-linecap="round"{dash_attr}>'
        )
        for s in segs:
            x1, y1 = _tx(s[0])
            x2, y2 = _tx(s[1])
            svg_lines.append(f'    <line x1="{x1:.3f}" y1="{y1:.3f}" x2="{x2:.3f}" y2="{y2:.3f}"/>')
        svg_lines.append("  </g>")

    _emit_segments("flat_creases", pat.flat_segments, "#999999", "0.25", "1.2,1.8")
    _emit_segments("mountain_folds", pat.mountain_segments, "#1f77b4", "0.40", "4.0,2.0")
    _emit_segments("valley_folds", pat.valley_segments, "#2ca02c", "0.40", "4.0,1.5,1.0,1.5")

    # Outer cuts + glue-tab cut polylines
    svg_lines.append(
        '  <g id="cut_lines" fill="none" stroke="#d62728" stroke-width="0.45" stroke-linecap="round">'
    )
    for s in pat.cut_segments:
        x1, y1 = _tx(s[0])
        x2, y2 = _tx(s[1])
        svg_lines.append(f'    <line x1="{x1:.3f}" y1="{y1:.3f}" x2="{x2:.3f}" y2="{y2:.3f}"/>')
    for tab in pat.glue_tab_polygons:
        pts_str = " ".join(f"{x:.3f},{y:.3f}" for x, y in (_tx(p) for p in tab))
        svg_lines.append(f'    <polyline points="{pts_str}"/>')
    svg_lines.append("  </g>")

    # Scale bar + legend footer
    y_bar = height_mm - 9.0
    bar_mm = 50.0 if span_x >= 60.0 else 20.0
    x_bar = margin_mm
    svg_lines.append('  <g id="annotations" font-family="Helvetica, Arial, sans-serif" font-size="3.2" fill="#222222">')
    svg_lines.append(
        f'    <line x1="{x_bar:.2f}" y1="{y_bar:.2f}" x2="{x_bar + bar_mm:.2f}" y2="{y_bar:.2f}" '
        'stroke="#222222" stroke-width="0.5"/>'
    )
    svg_lines.append(
        f'    <line x1="{x_bar:.2f}" y1="{y_bar - 1.2:.2f}" x2="{x_bar:.2f}" y2="{y_bar + 1.2:.2f}" '
        'stroke="#222222" stroke-width="0.5"/>'
    )
    svg_lines.append(
        f'    <line x1="{x_bar + bar_mm:.2f}" y1="{y_bar - 1.2:.2f}" x2="{x_bar + bar_mm:.2f}" '
        f'y2="{y_bar + 1.2:.2f}" stroke="#222222" stroke-width="0.5"/>'
    )
    label = f"{bar_mm:.0f} mm  |  Red: Cut  |  Blue --: Mountain  |  Green -.-: Valley"
    if title:
        label = f"{title}  |  {label}"
    svg_lines.append(f'    <text x="{x_bar:.2f}" y="{y_bar + 4.5:.2f}">{escape(label)}</text>')
    svg_lines.append("  </g>")
    svg_lines.append("</svg>\n")

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(svg_lines), encoding="utf-8")

    return SVGExportInfo(
        path=out_path,
        width_mm=width_mm,
        height_mm=height_mm,
        n_cut_edges=int(pat.cut_segments.shape[0]),
        n_mountain_edges=int(pat.mountain_segments.shape[0]),
        n_valley_edges=int(pat.valley_segments.shape[0]),
        n_flat_edges=int(pat.flat_segments.shape[0]),
        n_glue_tabs=int(pat.glue_tab_polygons.shape[0]),
        max_length_error=pat.max_length_error,
    )


def build_thickened_trimesh(
    mesh: BarHingeMesh,
    q: np.ndarray | None = None,
    panel_thickness: float = 0.04,
    scale_mm: float = 40.0,
) -> trimesh.Trimesh:
    """Build a 3D ``trimesh.Trimesh`` (watertight solid shell when ``panel_thickness > 0``)."""
    if scale_mm <= 0.0:
        raise ValueError(f"scale_mm ({scale_mm}) must be > 0.")
    if panel_thickness < 0.0:
        raise ValueError(f"panel_thickness ({panel_thickness}) must be >= 0.")

    verts = (
        np.asarray(mesh.vertices, dtype=np.float64)
        if q is None
        else np.asarray(q, dtype=np.float64).reshape((-1, 3))
    ) * scale_mm
    tris = np.asarray(mesh.triangles, dtype=np.int64)
    n_verts = int(verts.shape[0])

    if panel_thickness == 0.0:
        return trimesh.Trimesh(vertices=verts, faces=tris, process=False)

    # Area-weighted vertex normals for clean symmetric shell extrusion
    e1 = verts[tris[:, 1]] - verts[tris[:, 0]]
    e2 = verts[tris[:, 2]] - verts[tris[:, 0]]
    face_normals = np.cross(e1, e2)  # magnitude = 2 * area
    v_normals = np.zeros_like(verts)
    for k in range(3):
        np.add.at(v_normals, tris[:, k], face_normals)
    norms = np.linalg.norm(v_normals, axis=-1, keepdims=True)
    v_normals = v_normals / np.maximum(norms, 1e-12)

    half_t = 0.5 * panel_thickness * scale_mm
    v_top = verts + half_t * v_normals
    v_bot = verts - half_t * v_normals
    all_verts = np.concatenate([v_top, v_bot], axis=0)

    top_faces = tris.copy()
    bot_faces = tris[:, ::-1] + n_verts

    # Find directed boundary half-edges (appearing in only 1 triangle) and stitch side walls
    directed_counts: Dict[Tuple[int, int], int] = {}
    for v0, v1, v2 in tris:
        for u, v in ((int(v0), int(v1)), (int(v1), int(v2)), (int(v2), int(v0))):
            key = _canon_edge(u, v)
            directed_counts[key] = directed_counts.get(key, 0) + 1

    side_faces: List[List[int]] = []
    for v0, v1, v2 in tris:
        for u, v in ((int(v0), int(v1)), (int(v1), int(v2)), (int(v2), int(v0))):
            if directed_counts[_canon_edge(u, v)] == 1:
                u_top, v_top_i = u, v
                u_bot, v_bot_i = u + n_verts, v + n_verts
                side_faces.append([v_top_i, u_top, u_bot])
                side_faces.append([v_top_i, u_bot, v_bot_i])

    faces_parts = [top_faces, bot_faces]
    if side_faces:
        faces_parts.append(np.array(side_faces, dtype=np.int64))
    all_faces = np.concatenate(faces_parts, axis=0)

    solid = trimesh.Trimesh(vertices=all_verts, faces=all_faces, process=False)
    trimesh.repair.fix_normals(solid)
    return solid


def export_stl_mesh(
    mesh: BarHingeMesh,
    path: str | Path,
    q: np.ndarray | None = None,
    panel_thickness: float = 0.04,
    scale_mm: float = 40.0,
) -> STLExportInfo:
    """Export a 3D binary STL mesh (solid thickened shell when ``panel_thickness > 0``)."""
    solid = build_thickened_trimesh(mesh, q=q, panel_thickness=panel_thickness, scale_mm=scale_mm)
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    solid.export(str(out_path), file_type="stl")

    return STLExportInfo(
        path=out_path,
        n_vertices=int(solid.vertices.shape[0]),
        n_faces=int(solid.faces.shape[0]),
        is_watertight=bool(solid.is_watertight),
        volume_mm3=float(solid.volume) if solid.is_watertight else 0.0,
        bounds_mm=np.asarray(solid.bounds, dtype=np.float64),
    )


def export_cardstock_print_pack_pdf(
    path: str | Path,
    phase5_json: str | Path = "exports/phase5_results.json",
    page_width_mm: float = 279.4,
    page_height_mm: float = 215.9,
) -> Path:
    """Export a true 1:1 millimeter-calibrated US-Letter landscape PDF print pack for cardstock tests.

    Uses full-bleed ``matplotlib`` axes mapped strictly to physical page millimeters
    (``xlim=[0, page_width_mm]``, ``ylim=[0, page_height_mm]``) so printing at **100% / Actual
    Size** avoids browser SVG scaling errors. Includes:
      - Page 1: Protocol cover sheet, cut/score legend & measurement table.
      - Page 2: Specimen A (blind label, exact 1:1 mm scale = 40 mm/unit) + 50 mm & 100 mm rulers.
      - Page 3: Specimen B (blind label, exact 1:1 mm scale = 40 mm/unit) + 50 mm & 100 mm rulers.
      - Page 4: Miura-ori 2x2 auxetic sheet (exact 1:1 mm scale = 40 mm/unit).
      - Page 5: 60-DOF Waterbomb Stent (single-sheet 70% scale = 28 mm/unit, no seam).
      - Pages 6-7: 60-DOF Waterbomb Stent (full 1:1 scale = 40 mm/unit, 2-page tiled
        with alignment registration crosshairs).
      - Page 8: Key to Specimens A/B with the model predictions, to be read after measuring.

    The key takes its numbers from ``phase5_json``, so it always matches the printed patterns.
    """
    import json
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    from manifold_chmc.geometry.mesh import (
        make_cylindrical_stent,
        make_kresling_cell,
        make_miura_ori_tessellation,
    )

    p5 = json.loads(Path(phase5_json).read_text(encoding="utf-8"))
    kres_base = make_kresling_cell(n_sides=4, radius=1.0, height=1.55, twist_deg=20.0)
    miura_2x2 = make_miura_ori_tessellation(2, 2, fold_angle_deg=35.0)
    stent_wb4 = make_cylindrical_stent(n_circ=4, n_axial=1, deployment_angle_deg=35.0, branch="waterbomb")

    def _kresling_q_from_theta(theta_opt: Sequence[float]) -> np.ndarray:
        v0 = kres_base.vertices
        lv0 = float(np.linalg.norm(v0[4] - v0[0]))
        ld0 = float(np.linalg.norm(v0[5] - v0[0]))
        lv = lv0 + float(theta_opt[0])
        ld = ld0 + float(theta_opt[1])
        rhs = np.clip((ld * ld - lv * lv) / (2.0 * np.sqrt(2.0)), -1.0, 1.0)
        tw = float(np.arcsin(rhs) - 0.25 * np.pi)
        h_sq = max(lv * lv - 2.0 * (1.0 - np.cos(tw)), 0.01)
        return make_kresling_cell(4, 1.0, float(np.sqrt(h_sq)), float(np.rad2deg(tw))).vertices

    q_zero = _kresling_q_from_theta(p5["ift_zero_thickness"]["theta_opt"])
    q_thick = _kresling_q_from_theta(p5["ift_finite_thickness"]["theta_opt"])

    # The stent design changes hinge rest angles only, so its cut pattern is the base pattern.
    r_dep = p5["stent_ift_finite"]["r_max_dep"]
    r_crimp = p5["stent_ift_finite"]["r_max_crimped"]
    stent_area = p5["stent_ift_finite"]["area_compaction_pct"]

    w_in = page_width_mm / 25.4
    h_in = page_height_mm / 25.4

    def _new_mm_page():
        fig = plt.figure(figsize=(w_in, h_in), dpi=300)
        ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
        ax.set_xlim(0.0, page_width_mm)
        ax.set_ylim(0.0, page_height_mm)
        ax.set_aspect("equal", adjustable="box")
        ax.axis("off")
        return fig, ax

    def _draw_calibration_bar(ax, x0: float, y0: float):
        # 100 mm ruler with 50 mm midpoint tick & 10 mm graduations
        ax.plot([x0, x0 + 100.0], [y0, y0], color="#111111", lw=1.4)
        for tick in range(0, 101, 10):
            th = 4.2 if tick in (0, 50, 100) else 2.2
            ax.plot([x0 + tick, x0 + tick], [y0, y0 + th], color="#111111", lw=1.0 if tick % 50 == 0 else 0.7)
        ax.text(x0, y0 - 3.6, "0", fontsize=7.5, ha="center", va="top", color="#111111")
        ax.text(x0 + 50.0, y0 - 3.6, "50 mm", fontsize=7.8, fontweight="bold", ha="center", va="top", color="#111111")
        ax.text(x0 + 100.0, y0 - 3.6, "100 mm (verify with ruler!)", fontsize=7.5, ha="center", va="top", color="#111111")

    def _draw_legend_strip(ax, x0: float, y0: float):
        items = [
            ("#d62728", "-", 1.6, "Cut (solid red)"),
            ("#0072B2", "--", 1.3, "Mountain — score OUTER face (dashed blue)"),
            ("#009E73", "-.", 1.3, "Valley — score INNER face (dash-dot green)"),
        ]
        cx = x0
        for col, ls, lw, lbl in items:
            ax.plot([cx, cx + 10.0], [y0, y0], color=col, ls=ls, lw=lw)
            ax.text(cx + 12.0, y0, lbl, fontsize=7.4, va="center", ha="left", color="#222222")
            cx += 12.0 + len(lbl) * 1.45 + 6.0

    def _draw_pattern_page(
        pdf: PdfPages,
        mesh: BarHingeMesh,
        q: np.ndarray | None,
        scale_mm: float,
        glue_tab_mm: float,
        header: str,
        subtitle: str,
        x_window_mm: Tuple[float, float] | None = None,
        reg_x_mm: float | None = None,
    ):
        pat = unfold_mesh_2d(
            mesh, q=q, glue_tab_width=glue_tab_mm / scale_mm if glue_tab_mm > 0.0 else 0.0
        )
        all_pts = [pat.tri_coords_2d.reshape((-1, 2))]
        if pat.glue_tab_polygons.shape[0] > 0:
            all_pts.append(pat.glue_tab_polygons.reshape((-1, 2)))
        pts_mm = np.concatenate(all_pts, axis=0) * scale_mm
        min_xy = np.min(pts_mm, axis=0)
        max_xy = np.max(pts_mm, axis=0)
        span_x, span_y = float(max_xy[0] - min_xy[0]), float(max_xy[1] - min_xy[1])

        fig, ax = _new_mm_page()
        # Subtle printable safe-area border (10 mm inset)
        ax.add_patch(
            mpatches.Rectangle((10.0, 10.0), page_width_mm - 20.0, page_height_mm - 20.0,
                               fill=False, edgecolor="#DDDDDD", lw=0.6, ls=":")
        )
        ax.text(14.0, page_height_mm - 15.0, header, fontsize=11.5, fontweight="bold", va="top", color="#111111")
        ax.text(14.0, page_height_mm - 21.5, subtitle, fontsize=8.0, va="top", color="#444444")

        # Center vertically inside the body band [36, page_height - 28]
        body_lo, body_hi = 34.0, page_height_mm - 28.0
        y_off = body_lo + 0.5 * ((body_hi - body_lo) - span_y)
        if x_window_mm is None:
            x_off = 0.5 * (page_width_mm - span_x)
        else:
            # Map x_window_mm[0]..x_window_mm[1] into printable x band [24, page_width - 24]
            x_off = 24.0 - x_window_mm[0]

        def _tx(arr: np.ndarray) -> np.ndarray:
            p = arr * scale_mm - min_xy
            return np.stack([p[..., 0] + x_off, p[..., 1] + y_off], axis=-1)

        clip_box = mpatches.Rectangle(
            (18.0, body_lo - 4.0), page_width_mm - 36.0, (body_hi - body_lo) + 8.0, transform=ax.transData
        )

        for tri in pat.tri_coords_2d:
            poly = mpatches.Polygon(_tx(tri), closed=True, facecolor="#FBF8F1", edgecolor="none", zorder=1)
            if x_window_mm is not None:
                poly.set_clip_path(clip_box)
            ax.add_patch(poly)
        for tab in pat.glue_tab_polygons:
            tp = _tx(tab)
            poly = mpatches.Polygon(tp, closed=True, facecolor="#EAEAEA", edgecolor="#d62728", lw=0.9, zorder=2)
            if x_window_mm is not None:
                poly.set_clip_path(clip_box)
            ax.add_patch(poly)
        for seg in pat.valley_segments:
            s = _tx(seg)
            (ln,) = ax.plot(s[:, 0], s[:, 1], color="#009E73", lw=1.25, ls="-.", zorder=3)
            if x_window_mm is not None:
                ln.set_clip_path(clip_box)
        for seg in pat.mountain_segments:
            s = _tx(seg)
            (ln,) = ax.plot(s[:, 0], s[:, 1], color="#0072B2", lw=1.35, ls="--", zorder=4)
            if x_window_mm is not None:
                ln.set_clip_path(clip_box)
        for seg in pat.cut_segments:
            s = _tx(seg)
            (ln,) = ax.plot(s[:, 0], s[:, 1], color="#d62728", lw=1.6, ls="-", zorder=5)
            if x_window_mm is not None:
                ln.set_clip_path(clip_box)

        if reg_x_mm is not None:
            rx = reg_x_mm + x_off
            ax.plot([rx, rx], [y_off - 8.0, y_off + span_y + 8.0], color="#888888", lw=0.8, ls=":", zorder=6)
            for ry in (y_off - 5.0, y_off + span_y + 5.0):
                ax.plot([rx - 3.5, rx + 3.5], [ry, ry], color="#111111", lw=0.9, zorder=7)
                ax.plot([rx, rx], [ry - 3.5, ry + 3.5], color="#111111", lw=0.9, zorder=7)
                ax.add_patch(mpatches.Circle((rx, ry), 2.0, fill=False, edgecolor="#111111", lw=0.8, zorder=7))
            ax.text(rx, y_off - 10.5, "ALIGN & TAPE HERE (x = 165 mm)", fontsize=7.2, ha="center", color="#444444")

        _draw_calibration_bar(ax, 14.0, 21.0)
        _draw_legend_strip(ax, 14.0, 12.5)
        ax.text(
            page_width_mm - 14.0, 21.0,
            f"Scale: {scale_mm:.1f} mm/unit  |  Pattern: {span_x:.1f} × {span_y:.1f} mm  |  Unfold err: {pat.max_length_error:.1e}",
            fontsize=7.4, ha="right", va="bottom", color="#555555",
        )
        pdf.savefig(fig)
        plt.close(fig)

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(out_path) as pdf:
        # Page 1: Cover Sheet & Protocol
        fig, ax = _new_mm_page()
        ax.add_patch(mpatches.Rectangle((12.0, 12.0), page_width_mm - 24.0, page_height_mm - 24.0,
                                        fill=False, edgecolor="#0072B2", lw=1.4))
        ax.text(18.0, page_height_mm - 20.0, "manifold-chmc — True 1:1 Cardstock Print Pack (<$1 Physical Test)",
                fontsize=14.0, fontweight="bold", color="#0072B2", va="top")
        ax.text(18.0, page_height_mm - 29.0,
                "PRINT SETTINGS: US Letter Landscape (11 × 8.5 in) · Scale = 100% / Actual Size (disable Fit-to-Page!) · 200–300 gsm cardstock",
                fontsize=8.6, fontweight="bold", color="#d62728", va="top")

        instructions = [
            "1. Verify Calibration: Measure the 50 mm and 100 mm scale bars on every printed sheet with a ruler (must match within ±0.5 mm).",
            "2. Cut: Cut strictly along solid RED outer boundaries and seam lines with scissors or craft knife.",
            "3. Pre-Score: Using a ruler + empty ballpoint pen, score dashed BLUE (mountain) folds on the printed OUTER face,",
            "   and dash-dot GREEN (valley) folds on the reverse INNER face (pin-prick vertices through to locate inner lines).",
            "4. Assemble: Pre-fold every crease to ~45°, roll cylindrical specimens into tubes, glue the grey trapezoidal tab inside the seam.",
            "5. Blind Compression Test: Press Specimen A and Specimen B between two flat hardcover books. The top must be free to turn:",
            "   while you press, turn it about a quarter turn in the direction that pulls the diagonal creases tight.",
            "   Record h_dep, h_col, whether it latches, and any buckling or tearing.",
            "6. Do not open the last page (the specimen key) until every measurement is written down.",
        ]
        yy = page_height_mm - 41.0
        for line in instructions:
            ax.text(18.0, yy, line, fontsize=8.3, color="#222222", va="top")
            yy -= 6.5

        ax.text(18.0, yy - 4.0, "TABLETOP MEASUREMENT LOG (fill in before you read the specimen key on Page 8):",
                fontsize=9.0, fontweight="bold", color="#111111", va="top")
        ty = yy - 12.0
        cols = [18.0, 62.0, 102.0, 142.0, 185.0, 260.0]
        headers = ["Specimen", "h_dep / D_dep (mm)", "h_col / D_crimp (mm)", "Latches? Damage?", "Notes / Observations"]
        ax.plot([18.0, 260.0], [ty + 2.0, ty + 2.0], color="#222222", lw=1.0)
        for cx, h in zip(cols[:-1], headers):
            ax.text(cx + 1.5, ty, h, fontsize=7.8, fontweight="bold", va="top", color="#111111")
        ax.plot([18.0, 260.0], [ty - 5.5, ty - 5.5], color="#222222", lw=0.8)
        rows_tbl = [
            "Specimen A (Page 2)",
            "Specimen B (Page 3)",
            "Miura-ori 2×2 (Page 4)",
            "Stent 70% / 1:1 (Pages 5–7)",
        ]
        ry = ty - 7.5
        for rlbl in rows_tbl:
            ax.text(19.5, ry, rlbl, fontsize=7.8, va="top", color="#222222")
            ax.plot([18.0, 260.0], [ry - 7.5, ry - 7.5], color="#CCCCCC", lw=0.6)
            ry -= 9.5

        _draw_calibration_bar(ax, 18.0, 21.0)
        pdf.savefig(fig)
        plt.close(fig)

        # Page 2: Specimen A (Zero-thickness Kresling, exact 1:1 = 40 mm/unit)
        _draw_pattern_page(
            pdf, kres_base, q_zero, scale_mm=40.0, glue_tab_mm=8.0,
            header="Page 2 — Specimen A (Blind Kresling Cell, True 1:1 Scale)",
            subtitle="Print at 100% / Actual Size on 200–300 gsm cardstock. Score dashed blue on outer face, dash-dot green on inner face.",
        )
        # Page 3: Specimen B (Finite-thickness IPC+IFT Kresling, exact 1:1 = 40 mm/unit)
        _draw_pattern_page(
            pdf, kres_base, q_thick, scale_mm=40.0, glue_tab_mm=8.0,
            header="Page 3 — Specimen B (Blind Kresling Cell, True 1:1 Scale)",
            subtitle="Print at 100% / Actual Size on 200–300 gsm cardstock. Score dashed blue on outer face, dash-dot green on inner face.",
        )
        # Page 4: Miura-ori 2x2 (exact 1:1 = 40 mm/unit)
        _draw_pattern_page(
            pdf, miura_2x2, None, scale_mm=40.0, glue_tab_mm=0.0,
            header="Page 4 — Miura-ori 2×2 Auxetic Tessellation (75 DOFs, True 1:1 Scale)",
            subtitle="Rigid-foldable 1-DOF auxetic sheet (10 mountain / 14 valley creases). Demonstrates negative Poisson's ratio folding.",
        )
        # Page 5: Waterbomb Stent single-sheet 70% scale (28 mm/unit) — zero seam!
        _draw_pattern_page(
            pdf, stent_wb4, None, scale_mm=28.0, glue_tab_mm=6.5,
            header="Page 5 — 60-DOF Waterbomb Cylindrical Stent (Single-Sheet 70% Scale = 28 mm/unit)",
            subtitle=(
                "Fits on one US Letter sheet with no tiling seam. Model prediction for the outer diameter: "
                f"{56.0 * r_dep:.0f} mm → {56.0 * r_crimp:.0f} mm (−{stent_area:.0f}% cross-section area)."
            ),
        )
        # Pages 6 & 7: Waterbomb Stent full 1:1 scale (40 mm/unit), tiled cleanly at x = 165 mm
        _draw_pattern_page(
            pdf, stent_wb4, None, scale_mm=40.0, glue_tab_mm=8.0,
            header="Page 6 — 60-DOF Waterbomb Stent (Full 1:1 Scale = 40 mm/unit, LEFT HALF 1/2)",
            subtitle="Full-scale tiled print: trim right edge at x = 165 mm registration crosshairs and tape cleanly to Page 7.",
            x_window_mm=(0.0, 185.0),
            reg_x_mm=165.0,
        )
        _draw_pattern_page(
            pdf, stent_wb4, None, scale_mm=40.0, glue_tab_mm=8.0,
            header="Page 7 — 60-DOF Waterbomb Stent (Full 1:1 Scale = 40 mm/unit, RIGHT HALF 2/2)",
            subtitle=(
                "Full-scale tiled print: align x = 165 mm registration crosshairs with Page 6 "
                f"(model prediction for the outer diameter: {80.0 * r_dep:.0f} mm → {80.0 * r_crimp:.0f} mm)."
            ),
            x_window_mm=(155.0, 360.0),
            reg_x_mm=165.0,
        )

        # Page 8: Specimen key, kept off the cover sheet so the test stays blind
        fig, ax = _new_mm_page()
        ax.text(18.0, page_height_mm - 20.0, "Page 8 — Specimen Key (read only after every measurement is written down)",
                fontsize=13.0, fontweight="bold", color="#0072B2", va="top")
        yy = page_height_mm - 36.0
        for name, key, label in (
            ("Specimen A (Page 2)", "theta_zero_in_thick_physics", "designed with no panel contact in the model"),
            ("Specimen B (Page 3)", "theta_ipc_in_thick_physics", "designed with panel contact for 0.3 mm cardstock"),
        ):
            ev, path = p5["kresling_same_thick_physics_eval"][key], p5["kresling_snap_paths"][key]
            ax.text(18.0, yy, f"{name}: {label}", fontsize=10.0, fontweight="bold", color="#111111", va="top")
            for line in (
                f"Model height: {40.0 * ev['h_dep']:.1f} mm deployed, {40.0 * ev['h_col']:.1f} mm collapsed. Both states are stable in the model.",
                f"Energy of the collapsed state above the deployed state: {ev['energy_gap']:+.2f} model units.",
                f"Energy needed to snap it closed: {path['barrier_to_collapse']:.0f} model units.",
                f"Largest stretch of a diagonal crease while it snaps: {100.0 * path['max_diagonal_stretch']:.0f}%.",
            ):
                yy -= 7.0
                ax.text(24.0, yy, line, fontsize=9.0, color="#222222", va="top")
            yy -= 14.0
        for line in (
            "Prediction to test: A is harder to close than B.",
            "Limit of the model: the panels in the model can stretch and cannot tear or buckle. Real cardstock stretches only a few percent,",
            "so either specimen may crumple or tear before it snaps. Write that down as the result if it happens.",
        ):
            ax.text(18.0, yy, line, fontsize=9.0, color="#222222", va="top")
            yy -= 7.0
        pdf.savefig(fig)
        plt.close(fig)

    return out_path

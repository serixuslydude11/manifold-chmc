"""Smooth IPC-style C2 log-barrier contact potentials for finite-thickness mechanics.

Implements exact, NaN-safe, reverse-mode differentiable Euclidean squared distances
for point-triangle (vertex-face, VF) and segment-segment (edge-edge, EE) primitives
using closed-form Voronoi-region expressions (Ericson 2004; Li et al. 2020, IPC),
together with the IPC C1 cross-product mollifier for near-parallel edge pairs and
the C2-continuous log-barrier potential.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import jax
import jax.numpy as jnp
import numpy as np

from manifold_chmc.geometry.mesh import BarHingeMesh


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class ContactPairs:
    """Precomputed non-incident collision primitive pairs for a triangulated mesh.

    Attributes:
        vf_pairs: Vertex-triangle indices ``(v, t0, t1, t2)`` with ``v not in {t0, t1, t2}``,
            shape ``(P_vf, 4)``.
        ee_pairs: Disjoint undirected edge indices ``(a0, a1, b0, b1)`` with
            ``{a0, a1} & {b0, b1} == set()``, shape ``(P_ee, 4)``.
        ee_mollifier_eps: Constant IPC mollifier threshold
            ``eps_x = mollifier_factor * L_a^2 * L_b^2`` derived from rest bar
            lengths (Li et al. 2020, Eq. 13), shape ``(P_ee,)``.
    """

    vf_pairs: np.ndarray
    ee_pairs: np.ndarray
    ee_mollifier_eps: np.ndarray

    def tree_flatten(self):
        return (self.vf_pairs, self.ee_pairs, self.ee_mollifier_eps), None

    @classmethod
    def tree_unflatten(cls, _aux, children):
        return cls(*children)


def _safe_sqrt(x: jnp.ndarray, eps: float = 1e-30) -> jnp.ndarray:
    """Compute sqrt(max(x, 0)) without NaN/Inf gradients at x <= 0."""
    pos = x > eps
    safe_x = jnp.where(pos, x, 1.0)
    return jnp.where(pos, jnp.sqrt(safe_x), 0.0)


def _point_line_dist_sq(p: jnp.ndarray, a: jnp.ndarray, b: jnp.ndarray) -> jnp.ndarray:
    """Squared distance from point p to infinite line (a, b), guarded for a == b."""
    ab = b - a
    ap = p - a
    ab_sq = jnp.sum(ab * ab, axis=-1)
    valid = ab_sq > 1e-30
    safe_ab_sq = jnp.where(valid, ab_sq, 1.0)
    cr = jnp.cross(ap, ab)
    return jnp.where(valid, jnp.sum(cr * cr, axis=-1) / safe_ab_sq, jnp.sum(ap * ap, axis=-1))


def _point_segment_dist_sq(p: jnp.ndarray, a: jnp.ndarray, b: jnp.ndarray) -> jnp.ndarray:
    """Exact squared distance from point p to closed segment [a, b]."""
    ab = b - a
    ap = p - a
    ab_sq = jnp.sum(ab * ab, axis=-1)
    valid = ab_sq > 1e-30
    safe_ab_sq = jnp.where(valid, ab_sq, 1.0)
    t = jnp.where(valid, jnp.clip(jnp.sum(ap * ab, axis=-1) / safe_ab_sq, 0.0, 1.0), 0.0)
    diff = p - (a + t[..., None] * ab)
    return jnp.sum(diff * diff, axis=-1)


def ipc_log_barrier(d: jnp.ndarray, d_hat: float, kappa: float = 1.0) -> jnp.ndarray:
    """C2-continuous IPC log barrier b(d) = -kappa * (d - d_hat)^2 * ln(d / d_hat) for 0 < d < d_hat.

    Uses double-where clamping so jax.grad never encounters NaN/Inf in inactive
    or zero-distance branches.
    """
    active = d < d_hat
    safe_d = jnp.where(active, jnp.maximum(d, 1e-12), d_hat)
    raw = -kappa * ((safe_d - d_hat) ** 2) * jnp.log(safe_d / d_hat)
    return jnp.where(active, raw, 0.0)


def edge_edge_mollifier(cross_sq: jnp.ndarray, eps_x: float | jnp.ndarray) -> jnp.ndarray:
    """IPC C1 edge-edge mollifier for parallel-edge smoothness (Li et al. 2020, Eq. 12).

    Returns ``(-c / eps_x + 2) * (c / eps_x)`` for ``c < eps_x`` and ``1.0``
    for ``c >= eps_x``, where ``c = ||(a1 - a0) x (b1 - b0)||^2``. When
    ``eps_x <= 0``, returns ``1.0`` (mollifier disabled).
    """
    eps_arr = jnp.asarray(eps_x, dtype=cross_sq.dtype)
    enabled = eps_arr > 0.0
    active = enabled & (cross_sq < eps_arr)
    safe_eps = jnp.where(enabled, eps_arr, 1.0)
    x = jnp.where(active, jnp.clip(cross_sq / safe_eps, 0.0, 1.0), 1.0)
    return jnp.where(active, (-x + 2.0) * x, 1.0)


def point_triangle_distance_sq(
    p: jnp.ndarray,
    t0: jnp.ndarray,
    t1: jnp.ndarray,
    t2: jnp.ndarray,
) -> jnp.ndarray:
    """Exact squared Euclidean distance from point ``p`` to triangle ``(t0, t1, t2)``.

    Supports arbitrary leading batch dimensions ``(..., 3)`` and classifies all
    7 Voronoi regions (3 vertices, 3 edges, 1 face interior) following Ericson
    (2004, Sec. 5.1.5), returning exact closed-form distances per region so both
    values and reverse-mode derivatives are free of cancellation and NaNs.
    """
    ab = t1 - t0
    ac = t2 - t0
    ap = p - t0
    d1 = jnp.sum(ab * ap, axis=-1)
    d2 = jnp.sum(ac * ap, axis=-1)

    bp = p - t1
    d3 = jnp.sum(ab * bp, axis=-1)
    d4 = jnp.sum(ac * bp, axis=-1)

    cp = p - t2
    d5 = jnp.sum(ab * cp, axis=-1)
    d6 = jnp.sum(ac * cp, axis=-1)

    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    in_v0 = (d1 <= 0.0) & (d2 <= 0.0)
    in_v1 = (d3 >= 0.0) & (d4 <= d3)
    in_e01 = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    in_v2 = (d6 >= 0.0) & (d5 <= d6)
    in_e02 = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    in_e12 = (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)

    d_v0 = jnp.sum(ap * ap, axis=-1)
    d_v1 = jnp.sum(bp * bp, axis=-1)
    d_v2 = jnp.sum(cp * cp, axis=-1)
    d_e01 = _point_line_dist_sq(p, t0, t1)
    d_e02 = _point_line_dist_sq(p, t0, t2)
    d_e12 = _point_line_dist_sq(p, t1, t2)

    normal = jnp.cross(ab, ac)
    n_sq = jnp.sum(normal * normal, axis=-1)
    ab_sq = jnp.sum(ab * ab, axis=-1)
    ac_sq = jnp.sum(ac * ac, axis=-1)
    # Scale-invariant non-degeneracy check: n_sq = ||ab||^2 * ||ac||^2 * sin^2(angle).
    valid_face = n_sq > (1e-24 * ab_sq * ac_sq)
    safe_n_sq = jnp.where(valid_face, n_sq, 1.0)
    ap_n = jnp.sum(ap * normal, axis=-1)
    d_deg = jnp.minimum(
        _point_segment_dist_sq(p, t0, t1),
        jnp.minimum(_point_segment_dist_sq(p, t0, t2), _point_segment_dist_sq(p, t1, t2)),
    )
    d_face = jnp.where(valid_face, (ap_n * ap_n) / safe_n_sq, d_deg)

    dist_sq = jnp.where(in_e12, d_e12, d_face)
    dist_sq = jnp.where(in_e02, d_e02, dist_sq)
    dist_sq = jnp.where(in_v2, d_v2, dist_sq)
    dist_sq = jnp.where(in_e01, d_e01, dist_sq)
    dist_sq = jnp.where(in_v1, d_v1, dist_sq)
    dist_sq = jnp.where(in_v0, d_v0, dist_sq)
    return jnp.maximum(dist_sq, 0.0)


def edge_edge_distance_sq(
    ea0: jnp.ndarray,
    ea1: jnp.ndarray,
    eb0: jnp.ndarray,
    eb1: jnp.ndarray,
) -> jnp.ndarray:
    """Exact squared Euclidean distance between closed segments ``[ea0, ea1]`` and ``[eb0, eb1]``.

    Supports arbitrary leading batch dimensions ``(..., 3)``. Uses Ericson
    (2004, Sec. 5.1.9) with the cancellation-free cross-product identity
    ``denom = ||d1 x d2||^2``, ``num = (d1 x d2) . (d2 x r)`` and exact
    closed-form per-region squared distances across all 9 Voronoi regions
    (4 vertex-vertex, 4 point-edge, 1 skew edge-edge interior).
    """
    d1 = ea1 - ea0
    d2 = eb1 - eb0
    r = ea0 - eb0

    a = jnp.sum(d1 * d1, axis=-1)
    e = jnp.sum(d2 * d2, axis=-1)
    f = jnp.sum(d2 * r, axis=-1)
    c = jnp.sum(d1 * r, axis=-1)
    b = jnp.sum(d1 * d2, axis=-1)

    eps = 1e-30
    deg_a = a <= eps
    deg_b = e <= eps
    safe_a = jnp.where(deg_a, 1.0, a)
    safe_e = jnp.where(deg_b, 1.0, e)

    cross = jnp.cross(d1, d2)
    denom = jnp.sum(cross * cross, axis=-1)
    not_par = denom > (1e-24 * a * e)
    safe_denom = jnp.where(not_par, denom, 1.0)
    num = jnp.sum(cross * jnp.cross(d2, r), axis=-1)

    s0 = jnp.where(not_par, jnp.clip(num / safe_denom, 0.0, 1.0), 0.0)
    t_nom = b * s0 + f
    t_lo = t_nom <= 0.0
    t_hi = t_nom >= e

    t_gen = jnp.where(t_lo, 0.0, jnp.where(t_hi, 1.0, t_nom / safe_e))
    s_gen = jnp.where(
        t_lo,
        jnp.clip(-c / safe_a, 0.0, 1.0),
        jnp.where(t_hi, jnp.clip((b - c) / safe_a, 0.0, 1.0), s0),
    )

    s_only_b = jnp.clip(-c / safe_a, 0.0, 1.0)
    t_only_a = jnp.clip(f / safe_e, 0.0, 1.0)

    s = jnp.where(deg_a, 0.0, jnp.where(deg_b, s_only_b, s_gen))
    t = jnp.where(deg_a & deg_b, 0.0, jnp.where(deg_a, t_only_a, jnp.where(deg_b, 0.0, t_gen)))

    s_at_0 = s <= 0.0
    s_at_1 = s >= 1.0
    t_at_0 = t <= 0.0
    t_at_1 = t >= 1.0

    # Whenever none of the 8 boundary masks fire, (~deg_a & ~deg_b & not_par) holds strictly,
    # so the skew-line distance is exact and avoiding s/t here cuts reverse-mode AD overhead.
    r_dot_cross = jnp.sum(r * cross, axis=-1)
    d_int = (r_dot_cross * r_dot_cross) / safe_denom

    d_t1 = _point_line_dist_sq(eb1, ea0, ea1)
    d_t0 = _point_line_dist_sq(eb0, ea0, ea1)
    d_s1 = _point_line_dist_sq(ea1, eb0, eb1)
    d_s0 = _point_line_dist_sq(ea0, eb0, eb1)

    d_11 = jnp.sum((ea1 - eb1) ** 2, axis=-1)
    d_10 = jnp.sum((ea1 - eb0) ** 2, axis=-1)
    d_01 = jnp.sum((ea0 - eb1) ** 2, axis=-1)
    d_00 = jnp.sum((ea0 - eb0) ** 2, axis=-1)

    dist_sq = jnp.where(t_at_1, d_t1, d_int)
    dist_sq = jnp.where(t_at_0, d_t0, dist_sq)
    dist_sq = jnp.where(s_at_1, d_s1, dist_sq)
    dist_sq = jnp.where(s_at_0, d_s0, dist_sq)
    dist_sq = jnp.where(s_at_1 & t_at_1, d_11, dist_sq)
    dist_sq = jnp.where(s_at_1 & t_at_0, d_10, dist_sq)
    dist_sq = jnp.where(s_at_0 & t_at_1, d_01, dist_sq)
    dist_sq = jnp.where(s_at_0 & t_at_0, d_00, dist_sq)
    return jnp.maximum(dist_sq, 0.0)


def build_contact_pairs(
    mesh: BarHingeMesh,
    mollifier_factor: float = 1e-3,
) -> ContactPairs:
    """Build all non-incident VF and disjoint EE primitive pairs for a mesh.

    Args:
        mesh: Triangulated ``BarHingeMesh``.
        mollifier_factor: Dimensionless IPC mollifier coefficient (default
            ``1e-3``, Li et al. 2020 Sec. 5.2). Set to ``0.0`` to disable.
    """
    n_verts = int(mesh.vertices.shape[0])
    tris = np.asarray(mesh.triangles, dtype=np.int32)
    bars = np.asarray(mesh.bars, dtype=np.int32)
    bar_l0 = np.asarray(mesh.bar_rest_lengths, dtype=np.float64)

    # Vertex-face pairs: all (v, t0, t1, t2) where v is not a vertex of the triangle.
    vf_list = []
    for t0, t1, t2 in tris:
        tri_set = {int(t0), int(t1), int(t2)}
        for v in range(n_verts):
            if v not in tri_set:
                vf_list.append((v, int(t0), int(t1), int(t2)))
    vf_pairs = np.array(vf_list, dtype=np.int32) if vf_list else np.zeros((0, 4), dtype=np.int32)

    # Deduplicate undirected edges and record rest lengths (also include any triangle edge).
    edge_l0: dict[Tuple[int, int], float] = {}
    for (u, v), length in zip(bars, bar_l0):
        key = (int(min(u, v)), int(max(u, v)))
        edge_l0[key] = float(length)
    for t0, t1, t2 in tris:
        for u, v in ((t0, t1), (t1, t2), (t2, t0)):
            key = (int(min(u, v)), int(max(u, v)))
            if key not in edge_l0:
                edge_l0[key] = float(np.linalg.norm(mesh.vertices[key[1]] - mesh.vertices[key[0]]))

    edges = sorted(edge_l0.keys())
    lengths = np.array([edge_l0[e] for e in edges], dtype=np.float64)
    n_edges = len(edges)

    ee_list = []
    eps_list = []
    for i in range(n_edges):
        a0, a1 = edges[i]
        la_sq = lengths[i] * lengths[i]
        for j in range(i + 1, n_edges):
            b0, b1 = edges[j]
            if a0 != b0 and a0 != b1 and a1 != b0 and a1 != b1:
                ee_list.append((a0, a1, b0, b1))
                eps_list.append(mollifier_factor * la_sq * lengths[j] * lengths[j])

    ee_pairs = np.array(ee_list, dtype=np.int32) if ee_list else np.zeros((0, 4), dtype=np.int32)
    ee_eps = np.array(eps_list, dtype=np.float64) if eps_list else np.zeros((0,), dtype=np.float64)
    return ContactPairs(vf_pairs=vf_pairs, ee_pairs=ee_pairs, ee_mollifier_eps=ee_eps)


def _vertex_aabb_bounds(q: np.ndarray, n_verts: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return per-vertex (v_min, v_max) of shape (N, 3) from a single state or batch of states."""
    arr = np.asarray(q, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape((n_verts, 3))
    if arr.ndim == 2:
        if arr.shape == (n_verts, 3):
            return arr, arr
        arr = arr.reshape((-1, n_verts, 3))
    else:
        arr = arr.reshape((-1, n_verts, 3))
    return np.min(arr, axis=0), np.max(arr, axis=0)


def filter_broadphase_pairs(
    q: np.ndarray | jnp.ndarray,
    pairs: ContactPairs,
    cutoff: float,
    n_verts: int | None = None,
) -> ContactPairs:
    """Filter an existing ``ContactPairs`` to pairs with AABB separation ``<= cutoff``.

    Accepts a single configuration ``(N, 3)`` / ``(3N,)`` or a batch ``(..., N, 3)`` /
    ``(..., 3N)`` (computing the per-vertex bounding envelope across the batch).
    """
    if cutoff < 0.0:
        raise ValueError(f"cutoff ({cutoff}) must be non-negative.")
    arr = np.asarray(q, dtype=np.float64)
    if n_verts is None:
        if arr.ndim >= 2 and arr.shape[-1] == 3:
            n_verts = int(arr.shape[-2])
        elif arr.shape[-1] % 3 == 0:
            n_verts = int(arr.shape[-1] // 3)
        else:
            raise ValueError(f"Cannot infer n_verts from q shape {arr.shape}.")
    v_min, v_max = _vertex_aabb_bounds(arr, n_verts)
    cut_sq = float(cutoff) * float(cutoff) + 1e-18

    vf = np.asarray(pairs.vf_pairs, dtype=np.int32)
    if vf.shape[0] > 0:
        f_min = np.min(v_min[vf[:, 1:]], axis=1)
        f_max = np.max(v_max[vf[:, 1:]], axis=1)
        p_min = v_min[vf[:, 0]]
        p_max = v_max[vf[:, 0]]
        gap_vf = np.maximum(0.0, np.maximum(f_min - p_max, p_min - f_max))
        vf_kept = vf[np.sum(gap_vf * gap_vf, axis=-1) <= cut_sq]
    else:
        vf_kept = vf

    ee = np.asarray(pairs.ee_pairs, dtype=np.int32)
    ee_eps = np.asarray(pairs.ee_mollifier_eps, dtype=np.float64)
    if ee.shape[0] > 0:
        a_min = np.minimum(v_min[ee[:, 0]], v_min[ee[:, 1]])
        a_max = np.maximum(v_max[ee[:, 0]], v_max[ee[:, 1]])
        b_min = np.minimum(v_min[ee[:, 2]], v_min[ee[:, 3]])
        b_max = np.maximum(v_max[ee[:, 2]], v_max[ee[:, 3]])
        gap_ee = np.maximum(0.0, np.maximum(a_min - b_max, b_min - a_max))
        ee_mask = np.sum(gap_ee * gap_ee, axis=-1) <= cut_sq
        ee_kept = ee[ee_mask]
        ee_eps_kept = ee_eps[ee_mask]
    else:
        ee_kept, ee_eps_kept = ee, ee_eps

    return ContactPairs(vf_pairs=vf_kept, ee_pairs=ee_kept, ee_mollifier_eps=ee_eps_kept)


def build_broadphase_contact_pairs(
    mesh: BarHingeMesh,
    q: np.ndarray | jnp.ndarray | None = None,
    cutoff: float = 0.6,
    mollifier_factor: float = 1e-3,
    cell_size: float | None = None,
) -> ContactPairs:
    """Build exact O(N) spatial-hash broad-phase VF and EE pairs with AABB gap ``<= cutoff``.

    Guaranteed zero false negatives: every non-incident VF pair and disjoint EE pair whose
    axis-aligned bounding-box separation at ``q`` (or across a batch of states ``q``) is at
    most ``cutoff`` is included. When ``cutoff = thickness + skin``, any configuration whose
    max per-vertex displacement from ``q`` satisfies ``2 * max_disp < skin`` yields
    bit-for-bit identical IPC energy and gradients to all-pairs ``build_contact_pairs``.
    """
    if cutoff < 0.0:
        raise ValueError(f"cutoff ({cutoff}) must be non-negative.")
    n_verts = int(mesh.vertices.shape[0])
    tris = np.asarray(mesh.triangles, dtype=np.int32)
    bars = np.asarray(mesh.bars, dtype=np.int32)
    bar_l0 = np.asarray(mesh.bar_rest_lengths, dtype=np.float64)

    q_src = mesh.vertices if q is None else q
    v_min, v_max = _vertex_aabb_bounds(np.asarray(q_src, dtype=np.float64), n_verts)

    # Deduplicate undirected edges with exact rest lengths
    edge_l0: dict[Tuple[int, int], float] = {}
    for (u, v), length in zip(bars, bar_l0):
        key = (int(min(u, v)), int(max(u, v)))
        edge_l0[key] = float(length)
    for t0, t1, t2 in tris:
        for u, v in ((t0, t1), (t1, t2), (t2, t0)):
            key = (int(min(u, v)), int(max(u, v)))
            if key not in edge_l0:
                edge_l0[key] = float(np.linalg.norm(mesh.vertices[key[1]] - mesh.vertices[key[0]]))

    edges = sorted(edge_l0.keys())
    lengths = np.array([edge_l0[e] for e in edges], dtype=np.float64)
    n_edges = len(edges)
    n_tris = int(tris.shape[0])

    # Choose spatial hash cell size large enough to keep per-primitive cell occupancy small
    if cell_size is None:
        med_len = float(np.median(lengths)) if n_edges > 0 else 1.0
        h = max(float(cutoff), med_len, 1e-3)
    else:
        h = max(float(cell_size), 1e-6)
    inv_h = 1.0 / h
    pad = 0.5 * float(cutoff) + 1e-12
    cut_sq = float(cutoff) * float(cutoff) + 1e-18

    # 1. VF broad-phase via 3D spatial hash of padded triangle AABBs
    vf_cands: set[Tuple[int, int]] = set()
    if n_tris > 0 and n_verts > 0:
        tri_min = np.min(v_min[tris], axis=1)
        tri_max = np.max(v_max[tris], axis=1)
        t_lo = np.floor((tri_min - pad) * inv_h).astype(np.int64)
        t_hi = np.floor((tri_max + pad) * inv_h).astype(np.int64)

        tri_grid: dict[Tuple[int, int, int], list[int]] = {}
        for f_idx in range(n_tris):
            x0, y0, z0 = int(t_lo[f_idx, 0]), int(t_lo[f_idx, 1]), int(t_lo[f_idx, 2])
            x1, y1, z1 = int(t_hi[f_idx, 0]), int(t_hi[f_idx, 1]), int(t_hi[f_idx, 2])
            for ix in range(x0, x1 + 1):
                for iy in range(y0, y1 + 1):
                    for iz in range(z0, z1 + 1):
                        tri_grid.setdefault((ix, iy, iz), []).append(f_idx)

        p_lo = np.floor((v_min - pad) * inv_h).astype(np.int64)
        p_hi = np.floor((v_max + pad) * inv_h).astype(np.int64)
        for v_idx in range(n_verts):
            x0, y0, z0 = int(p_lo[v_idx, 0]), int(p_lo[v_idx, 1]), int(p_lo[v_idx, 2])
            x1, y1, z1 = int(p_hi[v_idx, 0]), int(p_hi[v_idx, 1]), int(p_hi[v_idx, 2])
            for ix in range(x0, x1 + 1):
                for iy in range(y0, y1 + 1):
                    for iz in range(z0, z1 + 1):
                        bucket = tri_grid.get((ix, iy, iz))
                        if bucket is None:
                            continue
                        for f_idx in bucket:
                            t0, t1, t2 = int(tris[f_idx, 0]), int(tris[f_idx, 1]), int(tris[f_idx, 2])
                            if v_idx != t0 and v_idx != t1 and v_idx != t2:
                                vf_cands.add((v_idx, f_idx))

        if vf_cands:
            vf_idx = np.array(sorted(vf_cands), dtype=np.int32)
            v_col = vf_idx[:, 0]
            f_col = vf_idx[:, 1]
            gap_vf = np.maximum(0.0, np.maximum(tri_min[f_col] - v_max[v_col], v_min[v_col] - tri_max[f_col]))
            keep = np.sum(gap_vf * gap_vf, axis=-1) <= cut_sq
            v_keep = v_col[keep]
            t_keep = tris[f_col[keep]]
            vf_pairs = np.column_stack([v_keep, t_keep]).astype(np.int32)
        else:
            vf_pairs = np.zeros((0, 4), dtype=np.int32)
    else:
        vf_pairs = np.zeros((0, 4), dtype=np.int32)

    # 2. EE broad-phase via 3D spatial hash of padded edge AABBs
    ee_cands: set[Tuple[int, int]] = set()
    if n_edges > 1:
        edges_arr = np.array(edges, dtype=np.int32)
        e_min = np.minimum(v_min[edges_arr[:, 0]], v_min[edges_arr[:, 1]])
        e_max = np.maximum(v_max[edges_arr[:, 0]], v_max[edges_arr[:, 1]])
        e_lo = np.floor((e_min - pad) * inv_h).astype(np.int64)
        e_hi = np.floor((e_max + pad) * inv_h).astype(np.int64)

        edge_grid: dict[Tuple[int, int, int], list[int]] = {}
        for i in range(n_edges):
            x0, y0, z0 = int(e_lo[i, 0]), int(e_lo[i, 1]), int(e_lo[i, 2])
            x1, y1, z1 = int(e_hi[i, 0]), int(e_hi[i, 1]), int(e_hi[i, 2])
            a0, a1 = int(edges_arr[i, 0]), int(edges_arr[i, 1])
            for ix in range(x0, x1 + 1):
                for iy in range(y0, y1 + 1):
                    for iz in range(z0, z1 + 1):
                        bucket = edge_grid.setdefault((ix, iy, iz), [])
                        for j in bucket:
                            b0, b1 = int(edges_arr[j, 0]), int(edges_arr[j, 1])
                            if a0 != b0 and a0 != b1 and a1 != b0 and a1 != b1:
                                ee_cands.add((j, i))
                        bucket.append(i)

        if ee_cands:
            ee_idx = np.array(sorted(ee_cands), dtype=np.int32)
            i_col, j_col = ee_idx[:, 0], ee_idx[:, 1]
            gap_ee = np.maximum(0.0, np.maximum(e_min[i_col] - e_max[j_col], e_min[j_col] - e_max[i_col]))
            keep = np.sum(gap_ee * gap_ee, axis=-1) <= cut_sq
            ik, jk = i_col[keep], j_col[keep]
            ee_pairs = np.concatenate([edges_arr[ik], edges_arr[jk]], axis=-1).astype(np.int32)
            ee_eps = (mollifier_factor * (lengths[ik] ** 2) * (lengths[jk] ** 2)).astype(np.float64)
        else:
            ee_pairs = np.zeros((0, 4), dtype=np.int32)
            ee_eps = np.zeros((0,), dtype=np.float64)
    else:
        ee_pairs = np.zeros((0, 4), dtype=np.int32)
        ee_eps = np.zeros((0,), dtype=np.float64)

    return ContactPairs(vf_pairs=vf_pairs, ee_pairs=ee_pairs, ee_mollifier_eps=ee_eps)


def verlet_skin_max_displacement(
    q_states: np.ndarray | jnp.ndarray,
    q_ref: np.ndarray | jnp.ndarray,
) -> float:
    """Return max Euclidean per-vertex displacement ``max_{s, i} ||q_{s,i} - q_ref_i||_2``.

    By the triangle inequality, if a broad-phase pair list was constructed with
    ``cutoff = thickness + skin`` around ``q_ref`` (or a bounding envelope containing
    ``q_ref``), then ``2 * max_disp < skin`` guarantees every excluded VF/EE pair has
    exact separation ``> thickness`` (identically zero IPC energy and gradient).
    """
    ref = np.asarray(q_ref, dtype=np.float64).reshape((-1, 3))
    n_verts = ref.shape[0]
    pts = np.asarray(q_states, dtype=np.float64).reshape((-1, n_verts, 3))
    diff = pts - ref[None, :, :]
    return float(np.max(np.sqrt(np.sum(diff * diff, axis=-1))))


def pairwise_contact_energy(
    q: jnp.ndarray,
    non_adjacent_pairs: jnp.ndarray,
    thickness: float = 0.15,
    kappa: float = 10.0,
) -> jnp.ndarray:
    """Finite-thickness self-intersection barrier over non-adjacent vertex pairs."""
    if non_adjacent_pairs.shape[0] == 0:
        return jnp.array(0.0, dtype=q.dtype)
    diff = q[non_adjacent_pairs[:, 1]] - q[non_adjacent_pairs[:, 0]]
    dists = jnp.sqrt(jnp.sum(diff * diff, axis=-1) + 1e-18)
    return jnp.sum(ipc_log_barrier(dists, d_hat=thickness, kappa=kappa))


def vertex_face_contact_energy(
    q: jnp.ndarray,
    vf_pairs: jnp.ndarray,
    thickness: float = 0.05,
    kappa: float = 10.0,
) -> jnp.ndarray:
    """Total IPC log-barrier contact energy over non-incident vertex-triangle pairs."""
    pairs = jnp.asarray(vf_pairs)
    if pairs.shape[0] == 0:
        return jnp.array(0.0, dtype=q.dtype)
    d_sq = point_triangle_distance_sq(
        q[pairs[:, 0]], q[pairs[:, 1]], q[pairs[:, 2]], q[pairs[:, 3]]
    )
    dists = _safe_sqrt(d_sq)
    return jnp.sum(ipc_log_barrier(dists, d_hat=thickness, kappa=kappa))


def edge_edge_contact_energy(
    q: jnp.ndarray,
    ee_pairs: jnp.ndarray,
    thickness: float = 0.05,
    kappa: float = 10.0,
    eps_x: float | jnp.ndarray = 0.0,
) -> jnp.ndarray:
    """Total mollified IPC log-barrier contact energy over disjoint edge-edge pairs."""
    pairs = jnp.asarray(ee_pairs)
    if pairs.shape[0] == 0:
        return jnp.array(0.0, dtype=q.dtype)
    ea0, ea1 = q[pairs[:, 0]], q[pairs[:, 1]]
    eb0, eb1 = q[pairs[:, 2]], q[pairs[:, 3]]
    d_sq = edge_edge_distance_sq(ea0, ea1, eb0, eb1)
    dists = _safe_sqrt(d_sq)
    barrier = ipc_log_barrier(dists, d_hat=thickness, kappa=kappa)
    cross = jnp.cross(ea1 - ea0, eb1 - eb0)
    cross_sq = jnp.sum(cross * cross, axis=-1)
    moll = edge_edge_mollifier(cross_sq, eps_x)
    return jnp.sum(moll * barrier)


def ipc_contact_energy(
    q: jnp.ndarray,
    contact_pairs: ContactPairs,
    thickness: float = 0.05,
    kappa: float = 10.0,
) -> jnp.ndarray:
    """Combined finite-thickness IPC panel contact energy (VF + mollified EE)."""
    u_vf = vertex_face_contact_energy(
        q, contact_pairs.vf_pairs, thickness=thickness, kappa=kappa
    )
    u_ee = edge_edge_contact_energy(
        q,
        contact_pairs.ee_pairs,
        thickness=thickness,
        kappa=kappa,
        eps_x=jnp.asarray(contact_pairs.ee_mollifier_eps, dtype=q.dtype),
    )
    return u_vf + u_ee


def quadratic_contact_penalty(
    d: jnp.ndarray,
    d_hat: float = 0.05,
    kappa: float = 500.0,
) -> jnp.ndarray:
    """Standard C1 one-sided quadratic soft-contact penalty ``0.5 * kappa * max(0, d_hat - d)^2``.

    Unlike the C2 IPC log-barrier, this penalty has finite energy at ``d = 0`` (allowing
    penetration/inversion under large forces) and a discontinuous second derivative
    ``kappa`` at ``d = d_hat``. Provided as a contact-aware baseline for head-to-head
    comparison against IPC.
    """
    active = d < d_hat
    gap = jnp.where(active, d_hat - d, 0.0)
    return 0.5 * kappa * gap * gap


def quadratic_contact_energy(
    q: jnp.ndarray,
    contact_pairs: ContactPairs,
    thickness: float = 0.05,
    kappa: float = 500.0,
) -> jnp.ndarray:
    """Combined VF + mollified EE quadratic soft-contact penalty energy."""
    total = jnp.array(0.0, dtype=q.dtype)
    vf = jnp.asarray(contact_pairs.vf_pairs)
    if vf.shape[0] > 0:
        d_vf = _safe_sqrt(point_triangle_distance_sq(q[vf[:, 0]], q[vf[:, 1]], q[vf[:, 2]], q[vf[:, 3]]))
        total = total + jnp.sum(quadratic_contact_penalty(d_vf, d_hat=thickness, kappa=kappa))
    ee = jnp.asarray(contact_pairs.ee_pairs)
    if ee.shape[0] > 0:
        ea0, ea1 = q[ee[:, 0]], q[ee[:, 1]]
        eb0, eb1 = q[ee[:, 2]], q[ee[:, 3]]
        d_ee = _safe_sqrt(edge_edge_distance_sq(ea0, ea1, eb0, eb1))
        cross = jnp.cross(ea1 - ea0, eb1 - eb0)
        moll = edge_edge_mollifier(jnp.sum(cross * cross, axis=-1), jnp.asarray(contact_pairs.ee_mollifier_eps, dtype=q.dtype))
        total = total + jnp.sum(moll * quadratic_contact_penalty(d_ee, d_hat=thickness, kappa=kappa))
    return total


def min_panel_distance(q: jnp.ndarray, contact_pairs: ContactPairs) -> jnp.ndarray:
    """Minimum Euclidean separation across all non-incident VF and disjoint EE pairs."""
    inf = jnp.array(jnp.inf, dtype=q.dtype)
    vf = jnp.asarray(contact_pairs.vf_pairs)
    ee = jnp.asarray(contact_pairs.ee_pairs)

    min_vf = inf
    if vf.shape[0] > 0:
        vf_sq = point_triangle_distance_sq(q[vf[:, 0]], q[vf[:, 1]], q[vf[:, 2]], q[vf[:, 3]])
        min_vf = _safe_sqrt(jnp.min(vf_sq))

    min_ee = inf
    if ee.shape[0] > 0:
        ee_sq = edge_edge_distance_sq(q[ee[:, 0]], q[ee[:, 1]], q[ee[:, 2]], q[ee[:, 3]])
        min_ee = _safe_sqrt(jnp.min(ee_sq))

    return jnp.minimum(min_vf, min_ee)

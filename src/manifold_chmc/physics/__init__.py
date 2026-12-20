"""Differentiable N5B8 bar-hinge mechanics and IPC finite-thickness contact barriers."""

from .bar_hinge import bar_energy, dihedral_angles, hinge_energy, total_elastic_energy
from .contact import (
    ContactPairs,
    build_broadphase_contact_pairs,
    build_contact_pairs,
    edge_edge_contact_energy,
    edge_edge_distance_sq,
    edge_edge_mollifier,
    filter_broadphase_pairs,
    ipc_contact_energy,
    ipc_log_barrier,
    min_panel_distance,
    pairwise_contact_energy,
    point_triangle_distance_sq,
    quadratic_contact_energy,
    quadratic_contact_penalty,
    verlet_skin_max_displacement,
    vertex_face_contact_energy,
)

__all__ = [
    "bar_energy",
    "dihedral_angles",
    "hinge_energy",
    "total_elastic_energy",
    "ContactPairs",
    "build_contact_pairs",
    "build_broadphase_contact_pairs",
    "filter_broadphase_pairs",
    "verlet_skin_max_displacement",
    "ipc_log_barrier",
    "edge_edge_mollifier",
    "point_triangle_distance_sq",
    "edge_edge_distance_sq",
    "pairwise_contact_energy",
    "vertex_face_contact_energy",
    "edge_edge_contact_energy",
    "ipc_contact_energy",
    "quadratic_contact_penalty",
    "quadratic_contact_energy",
    "min_panel_distance",
]

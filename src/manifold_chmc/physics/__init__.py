"""Differentiable N5B8 bar-hinge mechanics and IPC finite-thickness contact barriers."""

from .bar_hinge import bar_energy, dihedral_angles, hinge_energy, total_elastic_energy
from .contact import (
    ContactPairs,
    build_contact_pairs,
    edge_edge_contact_energy,
    edge_edge_distance_sq,
    edge_edge_mollifier,
    ipc_contact_energy,
    ipc_log_barrier,
    min_panel_distance,
    pairwise_contact_energy,
    point_triangle_distance_sq,
    vertex_face_contact_energy,
)

__all__ = [
    "bar_energy",
    "dihedral_angles",
    "hinge_energy",
    "total_elastic_energy",
    "ContactPairs",
    "build_contact_pairs",
    "ipc_log_barrier",
    "edge_edge_mollifier",
    "point_triangle_distance_sq",
    "edge_edge_distance_sq",
    "pairwise_contact_energy",
    "vertex_face_contact_energy",
    "edge_edge_contact_energy",
    "ipc_contact_energy",
    "min_panel_distance",
]

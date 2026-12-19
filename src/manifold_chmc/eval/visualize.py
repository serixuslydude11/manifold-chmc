"""Interactive Plotly 3D origami mesh visualizers and folding animations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Sequence

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from manifold_chmc.geometry.mesh import BarHingeMesh, _compute_dihedral_np


def _edge_trace_coords(verts: np.ndarray, edges: np.ndarray):
    xs: List[float | None] = []
    ys: List[float | None] = []
    zs: List[float | None] = []
    for u, v in edges:
        xs.extend([float(verts[u, 0]), float(verts[v, 0]), None])
        ys.extend([float(verts[u, 1]), float(verts[v, 1]), None])
        zs.extend([float(verts[u, 2]), float(verts[v, 2]), None])
    return xs, ys, zs


def _mesh_traces(
    mesh: BarHingeMesh,
    verts: np.ndarray,
    panel_color: str = "#6baed6",
    opacity: float = 0.85,
) -> List[go.BaseTraceType]:
    tris = np.asarray(mesh.triangles, dtype=np.int32)
    surface = go.Mesh3d(
        x=verts[:, 0],
        y=verts[:, 1],
        z=verts[:, 2],
        i=tris[:, 0],
        j=tris[:, 1],
        k=tris[:, 2],
        color=panel_color,
        opacity=opacity,
        flatshading=True,
        lighting=dict(ambient=0.55, diffuse=0.75, specular=0.25),
        name="Panels",
    )

    phi = _compute_dihedral_np(verts, mesh.hinges)
    m_edges, v_edges = [], []
    crease_set = set()
    for idx, quad in enumerate(mesh.hinges):
        u, v = int(min(quad[1], quad[2])), int(max(quad[1], quad[2]))
        crease_set.add((u, v))
        if not bool(mesh.hinge_is_crease[idx]):
            continue
        if phi[idx] < -1e-3:
            m_edges.append((u, v))
        elif phi[idx] > 1e-3:
            v_edges.append((u, v))

    bdry_edges = [
        (int(u), int(v))
        for u, v in mesh.bars
        if (int(min(u, v)), int(max(u, v))) not in crease_set
    ]

    traces: List[go.BaseTraceType] = [surface]
    for name, ed, color, width in (
        ("Boundary", bdry_edges, "#222222", 4),
        ("Mountain", m_edges, "#1f77b4", 4),
        ("Valley", v_edges, "#2ca02c", 4),
    ):
        if ed:
            ex, ey, ez = _edge_trace_coords(verts, np.asarray(ed, dtype=np.int32))
        else:
            ex, ey, ez = [], [], []
        traces.append(
            go.Scatter3d(
                x=ex,
                y=ey,
                z=ez,
                mode="lines",
                line=dict(color=color, width=width),
                name=name,
            )
        )
    return traces


def plot_origami_mesh_3d(
    mesh: BarHingeMesh,
    q: np.ndarray | None = None,
    title: str = "Origami Metamaterial (3D)",
    panel_color: str = "#6baed6",
    save_html: str | Path | None = None,
) -> go.Figure:
    """Create an interactive 3D Plotly figure of an origami configuration."""
    verts = (
        np.asarray(mesh.vertices, dtype=np.float64)
        if q is None
        else np.asarray(q, dtype=np.float64).reshape((-1, 3))
    )
    fig = go.Figure(data=_mesh_traces(mesh, verts, panel_color=panel_color))
    fig.update_layout(
        title=title,
        scene=dict(aspectmode="data", xaxis_title="x", yaxis_title="y", zaxis_title="z"),
        margin=dict(l=0, r=0, t=40, b=0),
    )
    if save_html is not None:
        out = Path(save_html)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(str(out), include_plotlyjs="cdn")
    return fig


def plot_folding_animation_3d(
    mesh: BarHingeMesh,
    trajectory: np.ndarray,
    frame_labels: Sequence[str] | None = None,
    title: str = "Origami Folding / Snapping Trajectory",
    panel_color: str = "#6baed6",
    frame_duration_ms: int = 80,
    save_html: str | Path | None = None,
) -> go.Figure:
    """Create an interactive 3D Plotly animation with Play/Pause buttons and slider.

    Args:
        mesh: Reference ``BarHingeMesh`` supplying triangle and hinge topology.
        trajectory: Vertex sequence of shape ``(T, N, 3)`` or ``(T, 3 * N)``.
        frame_labels: Optional per-frame captions (defaults to ``"0" .. "T-1"``).
        save_html: Optional path to write standalone interactive HTML.
    """
    n_verts = int(mesh.vertices.shape[0])
    traj = np.asarray(trajectory, dtype=np.float64).reshape((-1, n_verts, 3))
    n_frames = int(traj.shape[0])
    if n_frames < 1:
        raise ValueError("trajectory must contain at least 1 frame.")

    labels = list(frame_labels) if frame_labels is not None else [str(i) for i in range(n_frames)]
    if len(labels) != n_frames:
        raise ValueError(f"frame_labels length ({len(labels)}) != n_frames ({n_frames}).")

    # Global bounding box across all frames prevents camera jumping during animation
    xyz_min = np.min(traj.reshape((-1, 3)), axis=0) - 0.1
    xyz_max = np.max(traj.reshape((-1, 3)), axis=0) + 0.1

    init_traces = _mesh_traces(mesh, traj[0], panel_color=panel_color)
    frames = [
        go.Frame(data=_mesh_traces(mesh, traj[t], panel_color=panel_color), name=labels[t])
        for t in range(n_frames)
    ]

    sliders = [
        dict(
            steps=[
                dict(
                    method="animate",
                    args=[
                        [labels[t]],
                        dict(mode="immediate", frame=dict(duration=frame_duration_ms, redraw=True)),
                    ],
                    label=labels[t],
                )
                for t in range(n_frames)
            ],
            currentvalue=dict(prefix="Frame: "),
        )
    ]
    updatemenus = [
        dict(
            type="buttons",
            showactive=False,
            buttons=[
                dict(
                    label="Play",
                    method="animate",
                    args=[
                        None,
                        dict(
                            frame=dict(duration=frame_duration_ms, redraw=True),
                            fromcurrent=True,
                        ),
                    ],
                ),
                dict(
                    label="Pause",
                    method="animate",
                    args=[[None], dict(mode="immediate", frame=dict(duration=0, redraw=False))],
                ),
            ],
        )
    ]

    fig = go.Figure(data=init_traces, frames=frames)
    fig.update_layout(
        title=title,
        scene=dict(
            aspectmode="data",
            xaxis=dict(range=[float(xyz_min[0]), float(xyz_max[0])], title="x"),
            yaxis=dict(range=[float(xyz_min[1]), float(xyz_max[1])], title="y"),
            zaxis=dict(range=[float(xyz_min[2]), float(xyz_max[2])], title="z"),
        ),
        updatemenus=updatemenus,
        sliders=sliders,
        margin=dict(l=0, r=0, t=45, b=0),
    )
    if save_html is not None:
        out = Path(save_html)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(str(out), include_plotlyjs="cdn")
    return fig


def plot_benchmark_summary(
    json_path: str | Path,
    save_html: str | Path | None = None,
) -> go.Figure:
    """Plot Phase 4 DOF-scaling constraint fidelity and branch-coverage summary from JSON."""
    payload = json.loads(Path(json_path).read_text(encoding="utf-8"))
    scaling = payload.get("scaling", [])
    branches = payload.get("branches", [])

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Constraint Drift ||c(q)||_inf vs. DOFs (log scale)",
            "Multi-Stable Branch Coverage (%)",
        ),
    )

    for method, color in (("RATTLE-CHMC", "#1f77b4"), ("RW-MCMC", "#d62728")):
        rows = [r for r in scaling if r["method"] == method]
        if rows:
            fig.add_trace(
                go.Scatter(
                    x=[r["n_dofs"] for r in rows],
                    y=[max(r["max_constraint_residual"], 1e-16) for r in rows],
                    mode="lines+markers",
                    name=method,
                    line=dict(color=color, width=2.5),
                ),
                row=1,
                col=1,
            )

    problems = sorted({r["problem_name"] for r in branches})
    for prob in problems:
        rows = [r for r in branches if r["problem_name"] == prob]
        fig.add_trace(
            go.Bar(
                x=[r["method"] for r in rows],
                y=[100.0 * r["coverage"] for r in rows],
                name=prob,
            ),
            row=1,
            col=2,
        )

    fig.update_yaxes(type="log", title_text="Max |c(q)|", row=1, col=1)
    fig.update_xaxes(title_text="Degrees of Freedom (D)", row=1, col=1)
    fig.update_yaxes(range=[0, 105], title_text="Branches Discovered (%)", row=1, col=2)
    fig.update_layout(title="manifold-chmc Phase 4 Scaling & Multi-Stable Discovery", barmode="group")

    if save_html is not None:
        out = Path(save_html)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(str(out), include_plotlyjs="cdn")
    return fig

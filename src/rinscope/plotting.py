from __future__ import annotations

from collections import defaultdict
from heapq import nlargest
from typing import Dict, Iterable, List, Sequence, Set

import plotly.graph_objects as go

from .models import AggregatedInteraction, Frame


TYPE_COLORS = {
    "hbond": "#2563eb",
    "vdw": "#9ca3af",
    "salt_bridge": "#dc2626",
    "disulfide": "#ca8a04",
    "pi_pi": "#7c3aed",
    "pi_cation": "#db2777",
    "pi_hydrogen": "#0891b2",
    "halogen": "#16a34a",
    "metal": "#ea580c",
}


def make_rin_figure(
    frame: Frame,
    positions: Dict[str, tuple[float, float]],
    interactions: List[AggregatedInteraction],
    selected_types: Set[str],
    min_frequency: float,
    is_multimodel: bool,
    max_edges: int = 8000,
    selected_chains: Set[str] | None = None,
    show_intra_chain: bool = True,
    show_inter_chain: bool = True,
    node_color_mode: str = "chain",
    edge_width_mode: str = "frequency/strength",
    edge_opacity: float = 0.72,
    highlighted_edges: Sequence[AggregatedInteraction] | None = None,
    show_node_labels: bool = False,
) -> go.Figure:
    residue_by_id = {residue.id: residue for residue in frame.residues}
    filtered = [
        edge
        for edge in interactions
        if edge.interaction_type in selected_types
        and edge.frequency >= min_frequency
        and _edge_passes_chain_filters(edge, residue_by_id, selected_chains, show_intra_chain, show_inter_chain)
    ]
    filtered = _top_edges(filtered, is_multimodel, max_edges)
    fig = go.Figure()
    by_type_width: Dict[tuple[str, float], List[AggregatedInteraction]] = defaultdict(list)
    for edge in filtered:
        width = _edge_line_width(edge, is_multimodel, edge_width_mode)
        by_type_width[(edge.interaction_type, width)].append(edge)
    legend_seen: Set[str] = set()
    for (interaction_type, width), edges in by_type_width.items():
        xs: List[float | None] = []
        ys: List[float | None] = []
        for edge in edges:
            if edge.source not in positions or edge.target not in positions:
                continue
            x1, y1 = positions[edge.source]
            x2, y2 = positions[edge.target]
            xs.extend([x1, x2, None])
            ys.extend([y1, y2, None])
        fig.add_trace(
            go.Scattergl(
                x=xs,
                y=ys,
                mode="lines",
                line={"width": width, "color": TYPE_COLORS.get(interaction_type, "#666")},
                opacity=edge_opacity,
                hoverinfo="skip",
                name=interaction_type,
                legendgroup=interaction_type,
                showlegend=interaction_type not in legend_seen,
            )
        )
        legend_seen.add(interaction_type)
    if highlighted_edges:
        hx: List[float | None] = []
        hy: List[float | None] = []
        for edge in highlighted_edges:
            if edge.source not in positions or edge.target not in positions:
                continue
            x1, y1 = positions[edge.source]
            x2, y2 = positions[edge.target]
            hx.extend([x1, x2, None])
            hy.extend([y1, y2, None])
        fig.add_trace(
            go.Scattergl(
                x=hx,
                y=hy,
                mode="lines",
                line={"width": 4.5, "color": "#111827"},
                opacity=0.95,
                hoverinfo="skip",
                name="highlight",
            )
        )

    node_x = []
    node_y = []
    texts = []
    colors = []
    sizes = []
    degree_by_residue = _degree_by_residue(filtered) if node_color_mode == "degree" else {}
    for residue in frame.residues:
        if residue.id not in positions:
            continue
        x, y = positions[residue.id]
        node_x.append(x)
        node_y.append(y)
        texts.append(f"{residue.label}<br>{residue.id}")
        colors.append(_node_color(residue, node_color_mode, degree_by_residue))
        sizes.append(14 if residue.is_ligand else 8)
    fig.add_trace(
        go.Scattergl(
            x=node_x,
            y=node_y,
            mode="markers+text" if show_node_labels else "markers",
            marker={
                "size": sizes,
                "color": colors,
                "line": {"width": 0.8, "color": "#111827"},
                "opacity": 0.92,
            },
            text=texts,
            textposition="top center",
            textfont={"size": 9, "color": "#111827"},
            hoverinfo="text",
            name="residues",
        )
    )
    fig.update_layout(
        template="plotly_white",
        height=680,
        margin={"l": 10, "r": 10, "t": 30, "b": 10},
        xaxis={"visible": False},
        yaxis={"visible": False, "scaleanchor": "x", "scaleratio": 1},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.01, "xanchor": "left", "x": 0},
    )
    return fig


def _top_edges(edges: List[AggregatedInteraction], is_multimodel: bool, max_edges: int) -> List[AggregatedInteraction]:
    score = (lambda edge: edge.frequency) if is_multimodel else (lambda edge: edge.strength)
    if len(edges) <= max_edges:
        return sorted(edges, key=score, reverse=True)
    return nlargest(max_edges, edges, key=score)


def _edge_passes_chain_filters(
    edge: AggregatedInteraction,
    residue_by_id,
    selected_chains: Set[str] | None,
    show_intra_chain: bool,
    show_inter_chain: bool,
) -> bool:
    source = residue_by_id.get(edge.source)
    target = residue_by_id.get(edge.target)
    if source is None or target is None:
        return True
    if selected_chains and (source.chain_id not in selected_chains and target.chain_id not in selected_chains):
        return False
    is_intra = source.chain_id == target.chain_id
    return (is_intra and show_intra_chain) or ((not is_intra) and show_inter_chain)


def _edge_line_width(edge: AggregatedInteraction, is_multimodel: bool, mode: str) -> float:
    if mode == "constant":
        return 1.2
    value = edge.frequency if is_multimodel else edge.strength
    raw_width = 0.8 + 3.6 * max(0.0, min(1.0, value))
    return _edge_width_bucket(raw_width)


def _edge_width_bucket(width: float) -> float:
    if width < 1.25:
        return 0.9
    if width < 1.85:
        return 1.5
    if width < 2.45:
        return 2.1
    if width < 3.05:
        return 2.7
    if width < 3.65:
        return 3.3
    return 4.1

def _degree_by_residue(edges: Sequence[AggregatedInteraction]) -> Dict[str, int]:
    degrees: Dict[str, int] = defaultdict(int)
    for edge in edges:
        degrees[edge.source] += 1
        degrees[edge.target] += 1
    return degrees


def _node_color(residue, mode: str, degree_by_residue: Dict[str, int]) -> str:
    if residue.is_ligand:
        return "#f59e0b"
    if mode == "residue type":
        return _residue_type_color(residue.name)
    if mode == "degree":
        degree = degree_by_residue.get(residue.id, 0)
        if degree >= 12:
            return "#dc2626"
        if degree >= 6:
            return "#f59e0b"
        if degree >= 3:
            return "#16a34a"
        return "#64748b"
    palette = ["#2563eb", "#16a34a", "#dc2626", "#7c3aed", "#0891b2", "#4b5563"]
    idx = sum(ord(ch) for ch in residue.chain_id) % len(palette)
    return palette[idx]


def _residue_type_color(residue_name: str) -> str:
    hydrophobic = {"ALA", "VAL", "LEU", "ILE", "MET", "PHE", "TRP", "PRO"}
    polar = {"SER", "THR", "ASN", "GLN", "TYR", "CYS"}
    positive = {"LYS", "ARG", "HIS"}
    negative = {"ASP", "GLU"}
    if residue_name in hydrophobic:
        return "#94a3b8"
    if residue_name in polar:
        return "#0ea5e9"
    if residue_name in positive:
        return "#ef4444"
    if residue_name in negative:
        return "#2563eb"
    return "#64748b"

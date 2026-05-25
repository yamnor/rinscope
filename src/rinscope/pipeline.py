from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Dict, List, Tuple

import networkx as nx

from .aggregate import aggregate_interactions
from .config import InteractionConfig
from .interactions import detect_interactions
from .layout import choose_layout_frame, compute_layout
from .models import AggregatedInteraction, Frame, Structure
from .parser import parse_pdb, parse_structure


@dataclass
class AnalysisResult:
    structure: Structure
    layout_frame: Frame
    interactions: List[AggregatedInteraction]
    node_positions: Dict[str, Tuple[float, float]]
    graph: nx.MultiGraph


def analyze_structure_from_text(
    text: str,
    filename: str,
    config: InteractionConfig,
    layout_mode: str = "medoid",
    frame_stride: int = 1,
    max_frames: int | None = None,
) -> AnalysisResult:
    if filename.lower().endswith((".cif", ".mmcif")):
        with NamedTemporaryFile("w", suffix=Path(filename).suffix, delete=False) as handle:
            handle.write(text)
            tmp = handle.name
        structure = parse_structure(tmp, filename)
        structure = _select_structure_frames(structure, frame_stride, max_frames)
    else:
        structure = parse_pdb(text.splitlines(), filename, frame_stride=frame_stride, max_frames=max_frames)
    return analyze_structure(structure, config, layout_mode)


def analyze_structure(structure: Structure, config: InteractionConfig, layout_mode: str = "medoid") -> AnalysisResult:
    frame_interactions = [detect_interactions(frame, config) for frame in structure.frames]
    interactions = aggregate_interactions(structure, frame_interactions)
    layout_frame = choose_layout_frame(structure.frames, config, mode=layout_mode)
    edge_pairs = [(edge.source, edge.target) for edge in interactions]
    node_positions = compute_layout(layout_frame, config, edge_pairs)
    graph = build_graph(layout_frame, interactions, node_positions)
    return AnalysisResult(structure, layout_frame, interactions, node_positions, graph)


def _select_structure_frames(structure: Structure, frame_stride: int = 1, max_frames: int | None = None) -> Structure:
    frame_stride = max(1, int(frame_stride))
    selected = structure.frames[::frame_stride]
    if max_frames is not None and max_frames > 0:
        selected = selected[:max_frames]
    if selected == structure.frames:
        return structure
    return Structure(
        name=structure.name,
        frames=[Frame(index=idx, residues=frame.residues) for idx, frame in enumerate(selected)],
        source_format=structure.source_format,
    )


def build_graph(frame: Frame, interactions: List[AggregatedInteraction], positions: Dict[str, Tuple[float, float]]) -> nx.MultiGraph:
    graph = nx.MultiGraph()
    residue_map = frame.residue_map()
    for residue in frame.residues:
        x, y = positions.get(residue.id, (0.0, 0.0))
        graph.add_node(
            residue.id,
            label=residue.label,
            chain=residue.chain_id,
            residue_name=residue.name,
            residue_number=residue.seq_id,
            is_ligand=residue.is_ligand,
            ligand_confidence=residue.ligand_confidence,
            x=x,
            y=y,
        )
    for edge in interactions:
        graph.add_edge(
            edge.source,
            edge.target,
            key=edge.interaction_type,
            interaction_type=edge.interaction_type,
            distance=edge.representative_distance,
            atom1=edge.representative_atom1,
            atom2=edge.representative_atom2,
            strength=edge.strength,
            frequency=edge.frequency,
            present_frames=edge.present_frames,
            valid_frames=edge.valid_frames,
            max_consecutive_frames=edge.max_consecutive_frames,
            first_seen_frame=edge.first_seen_frame,
            last_seen_frame=edge.last_seen_frame,
        )
    return graph

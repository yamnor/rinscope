from __future__ import annotations

import io
import json
from typing import Dict, List

import networkx as nx
import pandas as pd
from networkx.readwrite import json_graph

from .models import AggregatedInteraction, Frame


def nodes_dataframe(frame: Frame, positions: Dict[str, tuple[float, float]]) -> pd.DataFrame:
    rows = []
    for residue in frame.residues:
        x, y = positions.get(residue.id, (0.0, 0.0))
        rows.append(
            {
                "node_id": residue.id,
                "label": residue.label,
                "chain": residue.chain_id,
                "residue_name": residue.name,
                "residue_number": residue.seq_id,
                "is_ligand": residue.is_ligand,
                "ligand_confidence": residue.ligand_confidence,
                "x": x,
                "y": y,
            }
        )
    return pd.DataFrame(rows)


def edges_dataframe(interactions: List[AggregatedInteraction]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "source": edge.source,
                "target": edge.target,
                "interaction_type": edge.interaction_type,
                "distance": edge.representative_distance,
                "atom1": edge.representative_atom1,
                "atom2": edge.representative_atom2,
                "strength": edge.strength,
                "present_frames": edge.present_frames,
                "valid_frames": edge.valid_frames,
                "frequency": edge.frequency,
                "max_consecutive_frames": edge.max_consecutive_frames,
                "first_seen_frame": edge.first_seen_frame,
                "last_seen_frame": edge.last_seen_frame,
            }
            for edge in interactions
        ]
    )


def to_csv(interactions: List[AggregatedInteraction]) -> str:
    return edges_dataframe(interactions).to_csv(index=False)


def to_json(frame: Frame, positions: Dict[str, tuple[float, float]], interactions: List[AggregatedInteraction]) -> str:
    payload = {
        "format": "rinscope-json-v1",
        "nodes": nodes_dataframe(frame, positions).to_dict(orient="records"),
        "edges": edges_dataframe(interactions).to_dict(orient="records"),
        "edge_candidates": {
            f"{edge.source}|{edge.target}|{edge.interaction_type}": edge.all_candidates for edge in interactions
        },
    }
    return json.dumps(payload, indent=2)


def to_graphml(graph: nx.MultiGraph) -> bytes:
    clean = nx.MultiGraph()
    for node, attrs in graph.nodes(data=True):
        clean.add_node(node, **_graphml_attrs(attrs))
    for source, target, key, attrs in graph.edges(keys=True, data=True):
        clean.add_edge(source, target, key=key, **_graphml_attrs(attrs))
    handle = io.BytesIO()
    nx.write_graphml(clean, handle)
    return handle.getvalue()


def to_ring_tsv(interactions: List[AggregatedInteraction]) -> str:
    # RING 4.0-like compact edge table; column names are stable for this app.
    df = pd.DataFrame(
        [
            {
                "NodeId1": edge.source,
                "NodeId2": edge.target,
                "Interaction": edge.interaction_type,
                "Distance": round(edge.representative_distance, 4),
                "Atom1": edge.representative_atom1,
                "Atom2": edge.representative_atom2,
                "Strength": round(edge.strength, 6),
                "Frequency": round(edge.frequency, 6),
                "PresentFrames": edge.present_frames,
                "ValidFrames": edge.valid_frames,
            }
            for edge in interactions
        ]
    )
    return df.to_csv(index=False, sep="\t")


def to_cytoscape_json(graph: nx.MultiGraph) -> str:
    data = json_graph.cytoscape_data(graph)
    return json.dumps(data, indent=2)


def to_sif(interactions: List[AggregatedInteraction]) -> str:
    return "\n".join(f"{edge.source}\t{edge.interaction_type}\t{edge.target}" for edge in interactions) + "\n"


def _graphml_attrs(attrs: Dict[str, object]) -> Dict[str, str | int | float | bool]:
    clean: Dict[str, str | int | float | bool] = {}
    for key, value in attrs.items():
        if value is None:
            clean[key] = ""
        elif isinstance(value, (str, int, float, bool)):
            clean[key] = value
        else:
            clean[key] = json.dumps(value)
    return clean

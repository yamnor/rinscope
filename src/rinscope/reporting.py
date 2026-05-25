from __future__ import annotations

from collections import defaultdict
from io import StringIO
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from .models import AggregatedInteraction, Frame, Residue


RING_TYPE_LABELS = {
    "hbond": "H-Bond",
    "pi_pi": "pi-pi Stack",
    "pi_cation": "pi-Cation",
    "salt_bridge": "Ionic",
    "disulfide": "Disulphide",
    "metal": "Metal Coordination",
    "pi_hydrogen": "pi-H Bond",
    "halogen": "Halogen",
    "vdw": "van der Waals",
}

RING_TYPE_ORDER = [
    "hbond",
    "pi_pi",
    "pi_cation",
    "salt_bridge",
    "disulfide",
    "metal",
    "pi_hydrogen",
    "halogen",
    "vdw",
]

# Counts read from the user's RING screenshot for 2H9R.cif, all 10 models.
RING_2H9R_SCREENSHOT_COUNTS = {
    "hbond": {"intra": 131, "inter": 12},
    "pi_pi": {"intra": 8, "inter": 3},
    "pi_cation": {"intra": 0, "inter": 0},
    "salt_bridge": {"intra": 0, "inter": 2},
    "disulfide": {"intra": 0, "inter": 0},
    "metal": {"intra": 0, "inter": 0},
    "pi_hydrogen": {"intra": 2, "inter": 1},
    "halogen": {"intra": 0, "inter": 0},
    "vdw": {"intra": 442, "inter": 132},
}


def edge_type_summary(frame: Frame, interactions: Sequence[AggregatedInteraction]) -> pd.DataFrame:
    residues = frame.residue_map()
    counts = {kind: {"intra": 0, "inter": 0} for kind in RING_TYPE_ORDER}
    for edge in interactions:
        if edge.interaction_type not in counts:
            counts[edge.interaction_type] = {"intra": 0, "inter": 0}
        src = residues.get(edge.source)
        dst = residues.get(edge.target)
        bucket = "inter"
        if src is not None and dst is not None and src.chain_id == dst.chain_id:
            bucket = "intra"
        counts[edge.interaction_type][bucket] += 1
    rows = []
    for kind in RING_TYPE_ORDER:
        row = counts.get(kind, {"intra": 0, "inter": 0})
        rows.append(
            {
                "interaction_type": kind,
                "RING_label": RING_TYPE_LABELS.get(kind, kind),
                "intra_chain": row["intra"],
                "inter_chain": row["inter"],
                "total": row["intra"] + row["inter"],
            }
        )
    return pd.DataFrame(rows)


def compare_to_ring_counts(
    ours: pd.DataFrame,
    ring_counts: Dict[str, Dict[str, int]] | None = None,
) -> pd.DataFrame:
    ring_counts = ring_counts or RING_2H9R_SCREENSHOT_COUNTS
    rows = []
    by_type = ours.set_index("interaction_type").to_dict(orient="index") if not ours.empty else {}
    for kind in RING_TYPE_ORDER:
        ours_row = by_type.get(kind, {})
        ring_row = ring_counts.get(kind, {"intra": 0, "inter": 0})
        ours_intra = int(ours_row.get("intra_chain", 0))
        ours_inter = int(ours_row.get("inter_chain", 0))
        ring_intra = int(ring_row.get("intra", 0))
        ring_inter = int(ring_row.get("inter", 0))
        rows.append(
            {
                "interaction_type": kind,
                "RING_label": RING_TYPE_LABELS.get(kind, kind),
                "ours_intra": ours_intra,
                "ring_intra": ring_intra,
                "delta_intra": ours_intra - ring_intra,
                "ours_inter": ours_inter,
                "ring_inter": ring_inter,
                "delta_inter": ours_inter - ring_inter,
                "ours_total": ours_intra + ours_inter,
                "ring_total": ring_intra + ring_inter,
                "delta_total": ours_intra + ours_inter - ring_intra - ring_inter,
            }
        )
    return pd.DataFrame(rows)


def parse_ring_edges_table(text: str, aggregation: str = "residue_pair_type") -> Dict[str, Dict[str, int]]:
    df = parse_ring_edges_dataframe(text, aggregation=aggregation)
    counts = defaultdict(lambda: {"intra": 0, "inter": 0})
    for _, row in df.iterrows():
        counts[str(row["interaction_type"])][str(row["bucket"])] += 1
    return dict(counts)


def parse_ring_edges_dataframe(text: str, aggregation: str = "raw") -> pd.DataFrame:
    df = pd.read_csv(StringIO(text), sep=None, engine="python")
    columns = {col.lower(): col for col in df.columns}
    type_col = _first_existing(columns, ["interaction", "interaction_type", "type"])
    node1_col = _first_existing(columns, ["nodeid1", "source", "node1"])
    node2_col = _first_existing(columns, ["nodeid2", "target", "node2"])
    model_col = _first_existing(columns, ["model", "frame"])
    atom1_col = _first_existing(columns, ["atom1"])
    atom2_col = _first_existing(columns, ["atom2"])
    if type_col is None:
        raise ValueError("RING table must include an Interaction/type column.")
    if node1_col is None or node2_col is None:
        raise ValueError("RING table must include NodeId1/NodeId2 or source/target columns.")
    out = pd.DataFrame(
        {
            "node1": df[node1_col].astype(str),
            "node2": df[node2_col].astype(str),
            "interaction_type": df[type_col].astype(str).map(normalize_ring_type),
            "raw_interaction": df[type_col].astype(str),
            "model": df[model_col] if model_col else 1,
            "atom1": df[atom1_col].astype(str) if atom1_col else "",
            "atom2": df[atom2_col].astype(str) if atom2_col else "",
        }
    )
    out["bucket"] = [
        "intra" if _chain_from_ring_node(a) == _chain_from_ring_node(b) else "inter"
        for a, b in zip(out["node1"], out["node2"])
    ]
    if aggregation == "raw":
        return out
    if aggregation == "residue_pair_type":
        return out.drop_duplicates(["node1", "node2", "interaction_type"]).reset_index(drop=True)
    if aggregation == "residue_pair_type_model":
        return out.drop_duplicates(["node1", "node2", "interaction_type", "model"]).reset_index(drop=True)
    if aggregation == "atom_pair_type_model":
        return out.drop_duplicates(["node1", "node2", "interaction_type", "model", "atom1", "atom2"]).reset_index(drop=True)
    raise ValueError(f"Unknown RING aggregation policy: {aggregation}")


def ring_edges_summary_tables(text: str) -> Dict[str, pd.DataFrame]:
    tables = {}
    for aggregation in ("raw", "residue_pair_type", "residue_pair_type_model", "atom_pair_type_model"):
        df = parse_ring_edges_dataframe(text, aggregation=aggregation)
        summary = pd.crosstab(df["interaction_type"], df["bucket"]).reindex(RING_TYPE_ORDER).fillna(0).astype(int)
        summary["total"] = summary.sum(axis=1)
        summary = summary.reset_index().rename(columns={"interaction_type": "interaction_type", "intra": "intra_chain", "inter": "inter_chain"})
        if "intra_chain" not in summary.columns:
            summary["intra_chain"] = 0
        if "inter_chain" not in summary.columns:
            summary["inter_chain"] = 0
        summary["RING_label"] = summary["interaction_type"].map(lambda kind: RING_TYPE_LABELS.get(kind, kind))
        tables[aggregation] = summary[["interaction_type", "RING_label", "intra_chain", "inter_chain", "total"]]
    return tables


def conformational_contact_dataframe(interactions: Sequence[AggregatedInteraction], frame_count: int) -> pd.DataFrame:
    rows = []
    for edge in interactions:
        present = {int(candidate["frame"]) for candidate in edge.all_candidates if "frame" in candidate}
        row = {
            "contact": contact_label(edge),
            "interaction_type": edge.interaction_type,
            "frequency": edge.frequency,
        }
        for frame_idx in range(frame_count):
            row[f"model_{frame_idx + 1}"] = edge.interaction_type if frame_idx in present else ""
        rows.append(row)
    return pd.DataFrame(rows)


def probability_matrix(frame: Frame, interactions: Sequence[AggregatedInteraction]) -> pd.DataFrame:
    residues = sorted(frame.residues, key=lambda res: (res.chain_id, res.seq_id, res.insertion_code))
    labels = [node_label(res) for res in residues]
    id_to_idx = {res.id: i for i, res in enumerate(residues)}
    matrix = np.zeros((len(residues), len(residues)), dtype=float)
    for edge in interactions:
        if edge.source not in id_to_idx or edge.target not in id_to_idx:
            continue
        i = id_to_idx[edge.source]
        j = id_to_idx[edge.target]
        matrix[i, j] = max(matrix[i, j], edge.frequency)
        matrix[j, i] = max(matrix[j, i], edge.frequency)
    return pd.DataFrame(matrix, index=labels, columns=labels)


def make_conformational_contact_map(interactions: Sequence[AggregatedInteraction], frame_count: int, max_rows: int = 160) -> go.Figure:
    ordered = sorted(interactions, key=lambda edge: (edge.source, edge.target, edge.interaction_type))[:max_rows]
    labels = [contact_label(edge) for edge in ordered]
    z = []
    text = []
    type_to_code = {kind: idx + 1 for idx, kind in enumerate(RING_TYPE_ORDER)}
    for edge in ordered:
        present = {int(candidate["frame"]) for candidate in edge.all_candidates if "frame" in candidate}
        zrow = []
        trow = []
        for frame_idx in range(frame_count):
            if frame_idx in present:
                zrow.append(type_to_code.get(edge.interaction_type, 1))
                trow.append(f"{contact_label(edge)}<br>Model {frame_idx + 1}<br>{RING_TYPE_LABELS.get(edge.interaction_type, edge.interaction_type)}")
            else:
                zrow.append(0)
                trow.append(f"{contact_label(edge)}<br>Model {frame_idx + 1}<br>absent")
        z.append(zrow)
        text.append(trow)
    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=[f"{idx + 1}" for idx in range(frame_count)],
            y=labels,
            text=text,
            hoverinfo="text",
            colorscale=[
                [0.0, "#3f454d"],
                [0.001, "#3f454d"],
                [0.13, "#1f77b4"],
                [0.26, "#ff7f0e"],
                [0.39, "#2ca02c"],
                [0.52, "#d62728"],
                [0.65, "#9467bd"],
                [0.78, "#e377c2"],
                [0.91, "#bcbd22"],
                [1.0, "#17becf"],
            ],
            showscale=False,
        )
    )
    fig.update_layout(height=max(420, min(1200, 24 * max(1, len(labels)))), xaxis_title="Models", yaxis_title="Contacts", margin={"l": 140, "r": 20, "t": 20, "b": 40})
    return fig


def make_probability_contact_map(frame: Frame, interactions: Sequence[AggregatedInteraction]) -> go.Figure:
    matrix = probability_matrix(frame, interactions)
    fig = go.Figure(
        data=go.Heatmap(
            z=matrix.values,
            x=matrix.columns,
            y=matrix.index,
            zmin=0,
            zmax=1,
            colorscale="Blues",
            colorbar={"title": "Frequency"},
        )
    )
    fig.update_layout(height=720, xaxis={"showticklabels": False}, yaxis={"showticklabels": False}, margin={"l": 40, "r": 20, "t": 20, "b": 40})
    return fig


def contact_label(edge: AggregatedInteraction) -> str:
    return f"{edge.source} - {edge.target} ({RING_TYPE_LABELS.get(edge.interaction_type, edge.interaction_type)})"


def node_label(residue: Residue) -> str:
    return f"{residue.chain_id}/{residue.seq_id}/{residue.name}"


def normalize_ring_type(value: str) -> str:
    normalized = value.strip().lower().replace("π", "pi").replace(" ", "_").replace("-", "_")
    if "pihbond" in normalized or "pi_h_bond" in normalized or "pi_hydrogen" in normalized:
        return "pi_hydrogen"
    if "h_bond" in normalized or "hbond" in normalized:
        return "hbond"
    if "van" in normalized or "vdw" in normalized:
        return "vdw"
    if "cation" in normalized and "pi" in normalized:
        return "pi_cation"
    if "pi" in normalized and ("stack" in normalized or "pi_pi" in normalized):
        return "pi_pi"
    if "ionic" in normalized or "salt" in normalized:
        return "salt_bridge"
    if "disul" in normalized:
        return "disulfide"
    if "metal" in normalized:
        return "metal"
    if "pi" in normalized and ("h" in normalized or "hydrogen" in normalized):
        return "pi_hydrogen"
    if "halogen" in normalized:
        return "halogen"
    return normalized


def _first_existing(columns: Dict[str, str], candidates: Sequence[str]) -> str | None:
    for candidate in candidates:
        if candidate in columns:
            return columns[candidate]
    return None


def _chain_from_ring_node(node: str) -> str:
    if "/" in node:
        return node.split("/", 1)[0]
    parts = node.split(":")
    if len(parts) >= 3:
        if not parts[0].upper().startswith(("RES", "LIG")):
            return parts[0]
        return parts[1]
    return ""

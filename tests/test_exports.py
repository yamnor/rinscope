from __future__ import annotations

from rinscope.config import InteractionConfig
from rinscope.exports import to_cytoscape_json, to_graphml, to_ring_tsv
from rinscope.parser import parse_pdb
from rinscope.pipeline import analyze_structure
from rinscope.reporting import compare_to_ring_counts, edge_type_summary, parse_ring_edges_table

def line(record, serial, atom, res, chain, seq, x, y, z, element):
    return (
        f"{record:<6}{serial:5d} {atom:<4} {res:>3} {chain:1}{seq:4d}    "
        f"{x:8.3f}{y:8.3f}{z:8.3f}{1.0:6.2f}{20.0:6.2f}          {element:>2}"
    )


def test_export_formats_have_stable_columns():
    pdb = "\n".join(
        [
            line("ATOM", 1, "NZ", "LYS", "A", 1, 0, 0, 0, "N"),
            line("ATOM", 2, "CA", "LYS", "A", 1, 0, 1, 0, "C"),
            line("ATOM", 3, "OD1", "ASP", "A", 2, 3.2, 0, 0, "O"),
            line("ATOM", 4, "CA", "ASP", "A", 2, 3.2, 1, 0, "C"),
        ]
    )
    result = analyze_structure(parse_pdb(pdb.splitlines(), "export.pdb"), InteractionConfig(enabled_types={"hbond"}, sequence_separation=0))
    ring_tsv = to_ring_tsv(result.interactions)
    assert ring_tsv.startswith("NodeId1\tNodeId2\tInteraction\tDistance\tAtom1\tAtom2")
    assert b"<graphml" in to_graphml(result.graph)
    assert "\"elements\"" in to_cytoscape_json(result.graph)


def test_ring_style_summary_and_comparison():
    pdb = "\n".join(
        [
            line("ATOM", 1, "NZ", "LYS", "A", 1, 0, 0, 0, "N"),
            line("ATOM", 2, "CA", "LYS", "A", 1, 0, 1, 0, "C"),
            line("ATOM", 3, "OD1", "ASP", "B", 2, 3.2, 0, 0, "O"),
            line("ATOM", 4, "CA", "ASP", "B", 2, 3.2, 1, 0, "C"),
        ]
    )
    result = analyze_structure(parse_pdb(pdb.splitlines(), "summary.pdb"), InteractionConfig(enabled_types={"hbond"}, sequence_separation=0))
    summary = edge_type_summary(result.layout_frame, result.interactions)
    hbond = summary[summary["interaction_type"] == "hbond"].iloc[0]
    assert hbond["inter_chain"] == 1
    ring_counts = parse_ring_edges_table("NodeId1\tNodeId2\tInteraction\nA/1/LYS\tB/2/ASP\tH-Bond\n")
    comparison = compare_to_ring_counts(summary, ring_counts)
    assert int(comparison[comparison["interaction_type"] == "hbond"]["delta_total"].iloc[0]) == 0

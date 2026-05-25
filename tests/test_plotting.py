from __future__ import annotations

from rinscope.models import AggregatedInteraction, Frame, Residue
from rinscope.plotting import make_rin_figure


def test_multimodel_edge_width_varies_by_frequency():
    frame = Frame(
        index=0,
        residues=[
            Residue(chain_id="A", name="ALA", seq_id=1),
            Residue(chain_id="A", name="GLY", seq_id=2),
            Residue(chain_id="A", name="SER", seq_id=3),
        ],
    )
    positions = {
        "RES:A:ALA:1": (0.0, 0.0),
        "RES:A:GLY:2": (1.0, 0.0),
        "RES:A:SER:3": (0.0, 1.0),
    }
    edges = [
        _edge("RES:A:ALA:1", "RES:A:GLY:2", frequency=0.2),
        _edge("RES:A:ALA:1", "RES:A:SER:3", frequency=1.0),
    ]

    fig = make_rin_figure(
        frame,
        positions,
        edges,
        selected_types={"hbond"},
        min_frequency=0.0,
        is_multimodel=True,
    )

    widths = {trace.line.width for trace in fig.data if trace.mode == "lines"}
    assert len(widths) == 2
    assert max(widths) > min(widths)


def _edge(source: str, target: str, frequency: float) -> AggregatedInteraction:
    return AggregatedInteraction(
        source=source,
        target=target,
        interaction_type="hbond",
        representative_distance=3.0,
        representative_atom1="N",
        representative_atom2="O",
        strength=1.0,
        present_frames=1,
        valid_frames=1,
        frequency=frequency,
        max_consecutive_frames=1,
        first_seen_frame=0,
        last_seen_frame=0,
    )

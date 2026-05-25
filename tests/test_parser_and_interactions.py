from __future__ import annotations

from rinscope.config import InteractionConfig
from rinscope.interactions import detect_interactions
from rinscope.parser import parse_pdb
from rinscope.pipeline import analyze_structure


def line(record, serial, atom, res, chain, seq, x, y, z, element):
    return (
        f"{record:<6}{serial:5d} {atom:<4} {res:>3} {chain:1}{seq:4d}    "
        f"{x:8.3f}{y:8.3f}{z:8.3f}{1.0:6.2f}{20.0:6.2f}          {element:>2}"
    )


def test_parse_pdb_multimodel_and_hbond_boundary():
    pdb = "\n".join(
        [
            "MODEL        1",
            line("ATOM", 1, "NZ", "LYS", "A", 1, 0, 0, 0, "N"),
            line("ATOM", 2, "CA", "LYS", "A", 1, 0, 1, 0, "C"),
            line("ATOM", 3, "OD1", "ASP", "A", 2, 3.5, 0, 0, "O"),
            line("ATOM", 4, "CA", "ASP", "A", 2, 3.5, 1, 0, "C"),
            "ENDMDL",
            "MODEL        2",
            line("ATOM", 1, "NZ", "LYS", "A", 1, 0, 0, 0, "N"),
            line("ATOM", 2, "CA", "LYS", "A", 1, 0, 1, 0, "C"),
            line("ATOM", 3, "OD1", "ASP", "A", 2, 3.6, 0, 0, "O"),
            line("ATOM", 4, "CA", "ASP", "A", 2, 3.6, 1, 0, "C"),
            "ENDMDL",
        ]
    )
    structure = parse_pdb(pdb.splitlines(), "boundary.pdb")
    assert len(structure.frames) == 2
    result = analyze_structure(structure, InteractionConfig(enabled_types={"hbond", "salt_bridge"}, sequence_separation=0, hbond_distance=3.5))
    hbonds = [edge for edge in result.interactions if edge.interaction_type == "hbond"]
    assert len(hbonds) == 1
    assert hbonds[0].present_frames == 1
    assert hbonds[0].frequency == 0.5


def test_parse_pdb_multimodel_stride_and_max_frames_reindex_frames():
    lines = []
    for model_idx in range(5):
        lines.extend(
            [
                f"MODEL{model_idx + 1:9d}",
                line("ATOM", 1, "NZ", "LYS", "A", 1, 0, 0, 0, "N"),
                line("ATOM", 2, "CA", "LYS", "A", 1, 0, 1, 0, "C"),
                line("ATOM", 3, "OD1", "ASP", "A", 5, 3.0 + model_idx * 0.1, 0, 0, "O"),
                line("ATOM", 4, "CA", "ASP", "A", 5, 3.0 + model_idx * 0.1, 1, 0, "C"),
                "ENDMDL",
            ]
        )

    structure = parse_pdb(lines, "stride.pdb", frame_stride=2, max_frames=2)
    assert [frame.index for frame in structure.frames] == [0, 1]

    result = analyze_structure(
        structure,
        InteractionConfig(enabled_types={"hbond"}, sequence_separation=0, hbond_distance=3.5),
    )
    hbonds = [edge for edge in result.interactions if edge.interaction_type == "hbond"]
    assert len(hbonds) == 1
    assert hbonds[0].valid_frames == 2
    assert {candidate["frame"] for candidate in hbonds[0].all_candidates} == {0, 1}


def test_vdw_excludes_only_same_atom_pair_not_residue_pair():
    pdb = "\n".join(
        [
            line("ATOM", 1, "NZ", "LYS", "A", 1, 0, 0, 0, "N"),
            line("ATOM", 2, "CA", "LYS", "A", 1, 0, 4.0, 0, "C"),
            line("ATOM", 3, "OD1", "ASP", "A", 2, 3.0, 0, 0, "O"),
            line("ATOM", 4, "CA", "ASP", "A", 2, 0, 6.0, 0, "C"),
        ]
    )
    structure = parse_pdb(pdb.splitlines(), "vdw.pdb")
    interactions = detect_interactions(structure.frames[0], InteractionConfig(enabled_types={"salt_bridge", "vdw"}, sequence_separation=0, vdw_tolerance=0.5))
    kinds = [item.interaction_type for item in interactions]
    assert "salt_bridge" in kinds
    assert "vdw" in kinds


def test_altloc_tie_break_prefers_a():
    pdb = "\n".join(
        [
            "ATOM      1  CA AALA A   1       1.000   0.000   0.000  0.50 20.00           C",
            "ATOM      2  CA BALA A   1       2.000   0.000   0.000  0.50 20.00           C",
        ]
    )
    structure = parse_pdb(pdb.splitlines(), "altloc.pdb")
    atom = structure.frames[0].residues[0].atom("CA")
    assert atom is not None
    assert atom.altloc == "A"
    assert atom.coord[0] == 1.0

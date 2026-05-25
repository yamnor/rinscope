from __future__ import annotations

from pathlib import Path

import pytest

from rinscope.config import InteractionConfig
from rinscope.trajectory import _load_mdtraj_trajectory, analyze_trajectory_files

def line(record, serial, atom, res, chain, seq, x, y, z, element):
    return (
        f"{record:<6}{serial:5d} {atom:<4} {res:>3} {chain:1}{seq:4d}    "
        f"{x:8.3f}{y:8.3f}{z:8.3f}{1.0:6.2f}{20.0:6.2f}          {element:>2}"
    )


def test_mdtraj_fast_path_loads_pdb_as_single_frame_trajectory(tmp_path: Path):
    pdb = "\n".join(
        [
            line("ATOM", 1, "NZ", "LYS", "A", 1, 0, 0, 0, "N"),
            line("ATOM", 2, "CA", "LYS", "A", 1, 0, 1, 0, "C"),
            line("ATOM", 3, "OD1", "ASP", "A", 5, 3.0, 0, 0, "O"),
            line("ATOM", 4, "CA", "ASP", "A", 5, 3.0, 1, 0, "C"),
            "END",
        ]
    )
    path = tmp_path / "mini.pdb"
    path.write_text(pdb)
    result = analyze_trajectory_files(path, None, InteractionConfig(enabled_types={"hbond", "salt_bridge", "vdw"}))
    kinds = {edge.interaction_type for edge in result.interactions}
    assert "hbond" in kinds
    assert "salt_bridge" in kinds
    assert len(result.layout_frame.residues) == 2


def test_amber_prmtop_requires_coordinate_or_trajectory_file(tmp_path: Path):
    top = tmp_path / "system.prmtop"
    top.write_text("%VERSION VERSION_STAMP = V0001.000\n")

    with pytest.raises(ValueError, match="AMBER topology files"):
        _load_mdtraj_trajectory(FakeMdtraj(), top, None, stride=1)


def test_amber_prmtop_is_passed_as_topology_for_trajectory(tmp_path: Path):
    top = tmp_path / "system.prmtop"
    traj = tmp_path / "prod.mdcrd"
    top.write_text("%VERSION VERSION_STAMP = V0001.000\n")
    traj.write_text("")

    fake = FakeMdtraj()
    loaded = _load_mdtraj_trajectory(fake, top, traj, stride=5)

    assert loaded == "trajectory"
    assert fake.calls == [
        {
            "path": str(traj),
            "top": str(top),
            "stride": 5,
        }
    ]


class FakeMdtraj:
    def __init__(self):
        self.calls = []

    def load(self, path, top=None, stride=1):
        self.calls.append({"path": path, "top": top, "stride": stride})
        return "trajectory"

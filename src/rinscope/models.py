from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


STANDARD_AMINO_ACIDS = {
    "ALA",
    "ARG",
    "ASN",
    "ASP",
    "CYS",
    "GLN",
    "GLU",
    "GLY",
    "HIS",
    "ILE",
    "LEU",
    "LYS",
    "MET",
    "PHE",
    "PRO",
    "SER",
    "THR",
    "TRP",
    "TYR",
    "VAL",
}

POLYMER_MODIFIED_RESIDUES = {"MSE", "SEP", "TPO", "PTR", "CSO", "HYP", "MLY"}


@dataclass(frozen=True)
class Atom:
    serial: int
    name: str
    element: str
    coord: np.ndarray
    occupancy: float = 1.0
    altloc: str = ""
    is_het: bool = False

    @property
    def is_hydrogen(self) -> bool:
        return self.element.upper() == "H" or self.name.strip().upper().startswith("H")

    @property
    def key(self) -> str:
        return self.name.strip()


@dataclass
class Residue:
    chain_id: str
    name: str
    seq_id: int
    insertion_code: str = ""
    atoms: List[Atom] = field(default_factory=list)
    is_ligand: bool = False
    is_polymer: bool = True
    ligand_confidence: str = "high"
    atom_props: Dict[str, Dict[str, object]] = field(default_factory=dict)

    @property
    def id(self) -> str:
        icode = self.insertion_code.strip()
        suffix = icode if icode else ""
        prefix = "LIG" if self.is_ligand else "RES"
        return f"{prefix}:{self.chain_id}:{self.name}:{self.seq_id}{suffix}"

    @property
    def label(self) -> str:
        return f"{self.name} {self.chain_id}{self.seq_id}{self.insertion_code.strip()}"

    def heavy_atoms(self) -> List[Atom]:
        return [atom for atom in self.atoms if not atom.is_hydrogen]

    def atom(self, name: str) -> Optional[Atom]:
        target = name.strip()
        for atom in self.atoms:
            if atom.name.strip() == target:
                return atom
        return None

    def representative_coord(self) -> Optional[np.ndarray]:
        ca = self.atom("CA")
        if ca is not None:
            return ca.coord
        heavy = self.heavy_atoms()
        if not heavy:
            return None
        return np.mean([a.coord for a in heavy], axis=0)


@dataclass
class Frame:
    index: int
    residues: List[Residue]

    def residue_map(self) -> Dict[str, Residue]:
        return {res.id: res for res in self.residues}


@dataclass
class Structure:
    name: str
    frames: List[Frame]
    source_format: str

    @property
    def is_multimodel(self) -> bool:
        return len(self.frames) > 1


@dataclass(frozen=True)
class RingFeature:
    residue_id: str
    atom_names: Tuple[str, ...]
    center: np.ndarray
    normal: np.ndarray


@dataclass(frozen=True)
class CationSite:
    residue_id: str
    atom_names: Tuple[str, ...]
    center: np.ndarray


@dataclass
class Interaction:
    source: str
    target: str
    interaction_type: str
    distance: float
    atom1: str
    atom2: str
    strength: float
    frame_index: int = 0
    subtype: str = ""
    metadata: Dict[str, object] = field(default_factory=dict)

    @property
    def key(self) -> Tuple[str, str, str]:
        a, b = sorted((self.source, self.target))
        return a, b, self.interaction_type

    @property
    def atom_pair_key(self) -> Tuple[str, str, str, str]:
        a = f"{self.source}:{self.atom1}"
        b = f"{self.target}:{self.atom2}"
        return tuple(sorted((a, b))) + (self.interaction_type, "")


@dataclass
class AggregatedInteraction:
    source: str
    target: str
    interaction_type: str
    representative_distance: float
    representative_atom1: str
    representative_atom2: str
    strength: float
    present_frames: int
    valid_frames: int
    frequency: float
    max_consecutive_frames: int
    first_seen_frame: Optional[int]
    last_seen_frame: Optional[int]
    all_candidates: List[Dict[str, object]] = field(default_factory=list)


def residue_pairs(residues: Sequence[Residue]) -> Iterable[Tuple[Residue, Residue]]:
    for i, res1 in enumerate(residues):
        for res2 in residues[i + 1 :]:
            yield res1, res2


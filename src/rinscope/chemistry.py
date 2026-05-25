from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

from .models import Atom, CationSite, Residue, RingFeature


VDW_RADII = {
    "H": 1.20,
    "C": 1.70,
    "N": 1.55,
    "O": 1.52,
    "S": 1.80,
    "P": 1.80,
    "F": 1.47,
    "CL": 1.75,
    "BR": 1.85,
    "I": 1.98,
    "FE": 1.80,
    "ZN": 1.39,
    "MG": 1.73,
    "MN": 1.79,
    "CA": 2.31,
}

METALS = {"FE", "ZN", "MG", "MN", "CA", "NA", "K", "CU", "CO", "NI"}
HALOGENS = {"F", "CL", "BR", "I"}

HBOND_DONORS = {
    "ARG": {"NE", "NH1", "NH2"},
    "ASN": {"ND2"},
    "GLN": {"NE2"},
    "HIS": {"ND1", "NE2"},
    "LYS": {"NZ"},
    "SER": {"OG"},
    "THR": {"OG1"},
    "TRP": {"NE1"},
    "TYR": {"OH"},
    "CYS": {"SG"},
    "MET": set(),
}

HBOND_ACCEPTORS = {
    "ASN": {"OD1"},
    "ASP": {"OD1", "OD2"},
    "GLN": {"OE1"},
    "GLU": {"OE1", "OE2"},
    "HIS": {"ND1", "NE2"},
    "SER": {"OG"},
    "THR": {"OG1"},
    "TYR": {"OH"},
    "CYS": {"SG"},
    "MET": {"SD"},
}

AROMATIC_RINGS = {
    "PHE": (("CG", "CD1", "CE1", "CZ", "CE2", "CD2"),),
    "TYR": (("CG", "CD1", "CE1", "CZ", "CE2", "CD2"),),
    "TRP": (("CD2", "CE2", "CE3", "CZ3", "CH2", "CZ2"), ("CG", "CD1", "NE1", "CE2", "CD2")),
    "HIS": (("CG", "ND1", "CE1", "NE2", "CD2"),),
}

LIGAND_RING_TEMPLATES = {
    "HEM": (
        ("NA", "C1A", "C2A", "C3A", "C4A"),
        ("NB", "C1B", "C2B", "C3B", "C4B"),
        ("NC", "C1C", "C2C", "C3C", "C4C"),
        ("ND", "C1D", "C2D", "C3D", "C4D"),
        ("CHA", "CHB", "CHC", "CHD", "C1A", "C1B", "C1C", "C1D"),
    )
}

POSITIVE_ATOMS = {
    "ARG": {"NE", "NH1", "NH2"},
    "LYS": {"NZ"},
}
NEGATIVE_ATOMS = {
    "ASP": {"OD1", "OD2"},
    "GLU": {"OE1", "OE2"},
}


def normalize_element(element: str) -> str:
    return (element or "").strip().upper()


def vdw_radius(atom: Atom) -> float:
    return VDW_RADII.get(normalize_element(atom.element), 1.70)


def annotate_residue_chemistry(residue: Residue) -> None:
    props: Dict[str, Dict[str, object]] = {}
    resname = residue.name.upper()
    for atom in residue.atoms:
        name = atom.name.strip()
        element = normalize_element(atom.element)
        backbone_donor = residue.is_polymer and name == "N" and residue.name.upper() != "PRO"
        backbone_acceptor = residue.is_polymer and name in {"O", "OXT"}
        atom_props = {
            "donor": backbone_donor or name in HBOND_DONORS.get(resname, set()),
            "acceptor": backbone_acceptor or name in HBOND_ACCEPTORS.get(resname, set()),
            "positive": name in POSITIVE_ATOMS.get(resname, set()),
            "negative": name in NEGATIVE_ATOMS.get(resname, set()),
            "halogen": element in HALOGENS,
            "metal": element in METALS,
            "metal_donor": element in {"N", "O", "S"},
            "hydrophobic": element == "C",
            "formal_charge": 0,
        }
        props[name] = atom_props
    residue.atom_props = props


def atom_prop(residue: Residue, atom: Atom, prop: str) -> bool:
    return bool(residue.atom_props.get(atom.name.strip(), {}).get(prop, False))


def charged_atoms(residue: Residue, positive: bool) -> List[Atom]:
    prop = "positive" if positive else "negative"
    return [atom for atom in residue.heavy_atoms() if atom_prop(residue, atom, prop)]


def donor_atoms(residue: Residue) -> List[Atom]:
    return [atom for atom in residue.heavy_atoms() if atom_prop(residue, atom, "donor")]


def acceptor_atoms(residue: Residue) -> List[Atom]:
    return [atom for atom in residue.heavy_atoms() if atom_prop(residue, atom, "acceptor")]


def metal_atoms(residue: Residue) -> List[Atom]:
    return [atom for atom in residue.heavy_atoms() if atom_prop(residue, atom, "metal")]


def metal_donor_atoms(residue: Residue) -> List[Atom]:
    return [atom for atom in residue.heavy_atoms() if atom_prop(residue, atom, "metal_donor")]


def halogen_atoms(residue: Residue) -> List[Atom]:
    return [atom for atom in residue.heavy_atoms() if atom_prop(residue, atom, "halogen")]


def aromatic_rings(residue: Residue) -> List[RingFeature]:
    rings: List[RingFeature] = []
    templates = AROMATIC_RINGS.get(residue.name.upper(), ())
    for atom_names in templates:
        atoms = [residue.atom(name) for name in atom_names]
        if any(atom is None for atom in atoms):
            continue
        coords = np.array([atom.coord for atom in atoms if atom is not None])
        normal = _plane_normal(coords)
        if normal is None:
            continue
        rings.append(RingFeature(residue.id, tuple(atom_names), coords.mean(axis=0), normal))
    if residue.is_ligand:
        for atom_names in LIGAND_RING_TEMPLATES.get(residue.name.upper(), ()):
            atoms = [residue.atom(name) for name in atom_names]
            if any(atom is None for atom in atoms):
                continue
            coords = np.array([atom.coord for atom in atoms if atom is not None])
            normal = _plane_normal(coords)
            if normal is not None:
                rings.append(RingFeature(residue.id, tuple(atom_names), coords.mean(axis=0), normal))
    return rings


def cation_sites(residue: Residue, include_his_cation: bool = False) -> List[CationSite]:
    resname = residue.name.upper()
    sites: List[CationSite] = []
    if resname == "LYS":
        atom = residue.atom("NZ")
        if atom is not None:
            sites.append(CationSite(residue.id, ("NZ",), atom.coord))
    elif resname == "ARG":
        atoms = [residue.atom(name) for name in ("CZ", "NH1", "NH2")]
        if all(atom is not None for atom in atoms):
            coords = np.array([atom.coord for atom in atoms if atom is not None])
            sites.append(CationSite(residue.id, ("CZ", "NH1", "NH2"), coords.mean(axis=0)))
    elif resname == "HIS" and include_his_cation:
        atoms = [residue.atom(name) for name in ("CG", "ND1", "CE1", "NE2", "CD2")]
        if all(atom is not None for atom in atoms):
            coords = np.array([atom.coord for atom in atoms if atom is not None])
            sites.append(CationSite(residue.id, ("CG", "ND1", "CE1", "NE2", "CD2"), coords.mean(axis=0)))
    if residue.is_ligand:
        for atom in residue.heavy_atoms():
            if residue.atom_props.get(atom.name.strip(), {}).get("formal_charge", 0) and atom_prop(residue, atom, "positive"):
                sites.append(CationSite(residue.id, (atom.name.strip(),), atom.coord))
    return sites


def _plane_normal(coords: np.ndarray) -> Optional[np.ndarray]:
    centered = coords - coords.mean(axis=0)
    if centered.shape[0] < 3:
        return None
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    normal = vh[-1]
    norm = np.linalg.norm(normal)
    if norm == 0:
        return None
    return normal / norm

from __future__ import annotations

from collections import defaultdict
from typing import Dict, Iterable, List, Sequence, Set, Tuple

import numpy as np
from scipy.spatial import cKDTree

from .chemistry import (
    acceptor_atoms,
    aromatic_rings,
    atom_prop,
    cation_sites,
    charged_atoms,
    donor_atoms,
    halogen_atoms,
    metal_atoms,
    metal_donor_atoms,
    vdw_radius,
)
from .config import InteractionConfig
from .geometry import angle_degrees, distance, distance_strength
from .models import Frame, Interaction, Residue


def detect_interactions(frame: Frame, config: InteractionConfig) -> List[Interaction]:
    residues = frame.residues
    interactions: List[Interaction] = []
    protected_atom_pairs: Set[Tuple[str, str]] = set()

    interactions.extend(_detect_hbonds(residues, frame.index, config, protected_atom_pairs))
    interactions.extend(_detect_salt_bridges(residues, frame.index, config, protected_atom_pairs))
    interactions.extend(_detect_disulfides(residues, frame.index, config, protected_atom_pairs))
    interactions.extend(_detect_metals(residues, frame.index, config, protected_atom_pairs))
    interactions.extend(_detect_pi_pi(residues, frame.index, config))
    interactions.extend(_detect_pi_cation(residues, frame.index, config))
    interactions.extend(_detect_pi_hydrogen(residues, frame.index, config))
    interactions.extend(_detect_halogen(residues, frame.index, config))
    interactions.extend(_detect_vdw(residues, frame.index, config, protected_atom_pairs))
    return _collapse_pair_type_edges(interactions)


def _candidate_pairs(residues: Sequence[Residue], cutoff: float, config: InteractionConfig) -> Iterable[Tuple[Residue, Residue]]:
    points = []
    refs = []
    for res in residues:
        for atom in res.heavy_atoms():
            points.append(atom.coord)
            refs.append(res)
    if len(points) < 2:
        return []
    tree = cKDTree(np.array(points))
    atom_pairs = tree.query_pairs(cutoff)
    residue_pairs = set()
    for i, j in atom_pairs:
        res1 = refs[i]
        res2 = refs[j]
        if res1.id == res2.id or _excluded_by_sequence_separation(res1, res2, config):
            continue
        residue_pairs.add(tuple(sorted((res1.id, res2.id))))
    by_id = {res.id: res for res in residues}
    return ((by_id[a], by_id[b]) for a, b in residue_pairs)


def _all_pairs(residues: Sequence[Residue], cutoff: float, config: InteractionConfig) -> Iterable[Tuple[Residue, Residue]]:
    yield from _candidate_pairs(residues, cutoff, config)


def _excluded_by_sequence_separation(res1: Residue, res2: Residue, config: InteractionConfig) -> bool:
    if config.sequence_separation <= 0:
        return False
    if res1.chain_id != res2.chain_id or res1.is_ligand or res2.is_ligand:
        return False
    return abs(res1.seq_id - res2.seq_id) < config.sequence_separation


def _protect(protected: Set[Tuple[str, str]], res1: Residue, atom1: str, res2: Residue, atom2: str) -> None:
    a = f"{res1.id}:{atom1}"
    b = f"{res2.id}:{atom2}"
    protected.add(tuple(sorted((a, b))))


def _is_protected(protected: Set[Tuple[str, str]], res1: Residue, atom1: str, res2: Residue, atom2: str) -> bool:
    a = f"{res1.id}:{atom1}"
    b = f"{res2.id}:{atom2}"
    return tuple(sorted((a, b))) in protected


def _make_interaction(
    res1: Residue,
    res2: Residue,
    kind: str,
    dist: float,
    atom1: str,
    atom2: str,
    threshold: float,
    frame_index: int,
    subtype: str = "",
    metadata: Dict[str, object] | None = None,
) -> Interaction:
    return Interaction(
        source=res1.id,
        target=res2.id,
        interaction_type=kind,
        distance=dist,
        atom1=atom1,
        atom2=atom2,
        strength=distance_strength(dist, threshold),
        frame_index=frame_index,
        subtype=subtype,
        metadata=metadata or {},
    )


def _detect_hbonds(
    residues: Sequence[Residue],
    frame_index: int,
    config: InteractionConfig,
    protected: Set[Tuple[str, str]],
) -> List[Interaction]:
    if "hbond" not in config.enabled_types:
        return []
    out: List[Interaction] = []
    for res1, res2 in _all_pairs(residues, config.hbond_distance + 2.0, config):
        for donor_res, acceptor_res in ((res1, res2), (res2, res1)):
            for donor in donor_atoms(donor_res):
                for acceptor in acceptor_atoms(acceptor_res):
                    dist = distance(donor.coord, acceptor.coord)
                    if dist <= config.hbond_distance and _passes_hbond_proxy_angle(donor_res, donor, acceptor, config):
                        out.append(
                            _make_interaction(
                                donor_res,
                                acceptor_res,
                                "hbond",
                                dist,
                                donor.name.strip(),
                                acceptor.name.strip(),
                                config.hbond_distance,
                                frame_index,
                            )
                        )
                        _protect(protected, donor_res, donor.name.strip(), acceptor_res, acceptor.name.strip())
    return out


def _detect_salt_bridges(
    residues: Sequence[Residue],
    frame_index: int,
    config: InteractionConfig,
    protected: Set[Tuple[str, str]],
) -> List[Interaction]:
    if "salt_bridge" not in config.enabled_types:
        return []
    out: List[Interaction] = []
    for res1, res2 in _all_pairs(residues, config.salt_bridge_distance + 2.0, config):
        for pos_res, neg_res in ((res1, res2), (res2, res1)):
            for pos_name, pos_coord in _positive_charge_sites(pos_res):
                for neg_name, neg_coord in _negative_charge_sites(neg_res):
                    dist = distance(pos_coord, neg_coord)
                    if dist <= config.salt_bridge_distance:
                        out.append(
                            _make_interaction(
                                pos_res,
                                neg_res,
                                "salt_bridge",
                                dist,
                                pos_name,
                                neg_name,
                                config.salt_bridge_distance,
                                frame_index,
                            )
                        )
                        _protect(protected, pos_res, pos_name, neg_res, neg_name)
    return out


def _detect_disulfides(
    residues: Sequence[Residue],
    frame_index: int,
    config: InteractionConfig,
    protected: Set[Tuple[str, str]],
) -> List[Interaction]:
    if "disulfide" not in config.enabled_types:
        return []
    out: List[Interaction] = []
    cysteines = [res for res in residues if res.name == "CYS" and res.atom("SG") is not None]
    for i, res1 in enumerate(cysteines):
        for res2 in cysteines[i + 1 :]:
            sg1 = res1.atom("SG")
            sg2 = res2.atom("SG")
            if sg1 is None or sg2 is None:
                continue
            dist = distance(sg1.coord, sg2.coord)
            if dist <= config.disulfide_distance:
                out.append(_make_interaction(res1, res2, "disulfide", dist, "SG", "SG", config.disulfide_distance, frame_index))
                _protect(protected, res1, "SG", res2, "SG")
    return out


def _detect_metals(
    residues: Sequence[Residue],
    frame_index: int,
    config: InteractionConfig,
    protected: Set[Tuple[str, str]],
) -> List[Interaction]:
    if "metal" not in config.enabled_types:
        return []
    out: List[Interaction] = []
    for res1, res2 in _all_pairs(residues, config.metal_distance + 3.0, config):
        for metal_res, donor_res in ((res1, res2), (res2, res1)):
            for metal in metal_atoms(metal_res):
                for donor in metal_donor_atoms(donor_res):
                    dist = distance(metal.coord, donor.coord)
                    if dist <= config.metal_distance:
                        if metal_res.is_ligand and not donor_res.is_ligand:
                            continue
                        out.append(_make_interaction(metal_res, donor_res, "metal", dist, metal.name.strip(), donor.name.strip(), config.metal_distance, frame_index))
                        _protect(protected, metal_res, metal.name.strip(), donor_res, donor.name.strip())
    return out


def _detect_pi_pi(residues: Sequence[Residue], frame_index: int, config: InteractionConfig) -> List[Interaction]:
    if "pi_pi" not in config.enabled_types:
        return []
    rings = [ring for res in residues for ring in aromatic_rings(res)]
    residue_by_id = {res.id: res for res in residues}
    out: List[Interaction] = []
    for i, ring1 in enumerate(rings):
        for ring2 in rings[i + 1 :]:
            if ring1.residue_id == ring2.residue_id:
                continue
            if _excluded_by_sequence_separation(residue_by_id[ring1.residue_id], residue_by_id[ring2.residue_id], config):
                continue
            dist = distance(ring1.center, ring2.center)
            if dist <= config.pi_pi_distance:
                angle = abs(float(np.degrees(np.arccos(np.clip(np.dot(ring1.normal, ring2.normal), -1, 1)))))
                angle = min(angle, 180.0 - angle)
                subtype = "parallel" if angle <= 30 else "t-shaped" if angle >= 60 else "tilted"
                out.append(
                    _make_interaction(
                        residue_by_id[ring1.residue_id],
                        residue_by_id[ring2.residue_id],
                        "pi_pi",
                        dist,
                        "+".join(ring1.atom_names),
                        "+".join(ring2.atom_names),
                        config.pi_pi_distance,
                        frame_index,
                        subtype=subtype,
                        metadata={"ring_angle": angle},
                    )
                )
    return out


def _detect_pi_cation(residues: Sequence[Residue], frame_index: int, config: InteractionConfig) -> List[Interaction]:
    if "pi_cation" not in config.enabled_types:
        return []
    rings = [ring for res in residues for ring in aromatic_rings(res)]
    cations = [site for res in residues for site in cation_sites(res, config.include_his_cation)]
    residue_by_id = {res.id: res for res in residues}
    out: List[Interaction] = []
    for ring in rings:
        for cation in cations:
            if ring.residue_id == cation.residue_id:
                continue
            dist = distance(ring.center, cation.center)
            if dist <= config.pi_cation_distance and _passes_pi_cation_geometry(ring, cation):
                out.append(
                    _make_interaction(
                        residue_by_id[ring.residue_id],
                        residue_by_id[cation.residue_id],
                        "pi_cation",
                        dist,
                        "+".join(ring.atom_names),
                        "+".join(cation.atom_names),
                        config.pi_cation_distance,
                        frame_index,
                    )
                )
    return out


def _detect_pi_hydrogen(residues: Sequence[Residue], frame_index: int, config: InteractionConfig) -> List[Interaction]:
    if "pi_hydrogen" not in config.enabled_types:
        return []
    rings = [ring for res in residues for ring in aromatic_rings(res)]
    residue_by_id = {res.id: res for res in residues}
    out: List[Interaction] = []
    for donor_res in residues:
        donor_is_aromatic = bool(aromatic_rings(donor_res))
        pi_atoms = donor_atoms(donor_res) + acceptor_atoms(donor_res)
        for donor in pi_atoms:
            for ring in rings:
                if ring.residue_id == donor_res.id:
                    continue
                ring_res = residue_by_id[ring.residue_id]
                if ring_res.name == "PHE":
                    continue
                if donor_is_aromatic and bool(aromatic_rings(ring_res)):
                    continue
                if _excluded_by_sequence_separation(donor_res, ring_res, config):
                    continue
                dist = distance(donor.coord, ring.center)
                if dist <= config.pi_hydrogen_distance:
                    out.append(
                        _make_interaction(
                            donor_res,
                            residue_by_id[ring.residue_id],
                            "pi_hydrogen",
                            dist,
                            donor.name.strip(),
                            "+".join(ring.atom_names),
                            config.pi_hydrogen_distance,
                            frame_index,
                        )
                    )
    return out


def _positive_charge_sites(residue: Residue) -> List[Tuple[str, np.ndarray]]:
    if residue.name == "LYS":
        atom = residue.atom("NZ")
        return [("NZ", atom.coord)] if atom is not None else []
    if residue.name == "ARG":
        atom = residue.atom("CZ")
        return [("CZ", atom.coord)] if atom is not None else []
    if residue.name == "HIS":
        rings = aromatic_rings(residue)
        if rings:
            return [("+".join(rings[0].atom_names), rings[0].center)]
    return [(atom.name.strip(), atom.coord) for atom in charged_atoms(residue, positive=True)]


def _negative_charge_sites(residue: Residue) -> List[Tuple[str, np.ndarray]]:
    if residue.name == "ASP":
        atoms = [residue.atom("OD1"), residue.atom("OD2")]
        atoms = [atom for atom in atoms if atom is not None]
        if atoms:
            return [("OD1+OD2", np.mean([atom.coord for atom in atoms], axis=0))]
    if residue.name == "GLU":
        atoms = [residue.atom("OE1"), residue.atom("OE2")]
        atoms = [atom for atom in atoms if atom is not None]
        if atoms:
            return [("OE1+OE2", np.mean([atom.coord for atom in atoms], axis=0))]
    return [(atom.name.strip(), atom.coord) for atom in charged_atoms(residue, positive=False)]


def _passes_pi_cation_geometry(ring, cation) -> bool:
    vector = cation.center - ring.center
    dist = np.linalg.norm(vector)
    if dist == 0:
        return False
    height = abs(float(np.dot(vector, ring.normal)))
    lateral = float(max(0.0, dist * dist - height * height) ** 0.5)
    return lateral <= 3.3


def _passes_hbond_proxy_angle(donor_res: Residue, donor, acceptor, config: InteractionConfig) -> bool:
    base = _donor_base_atom(donor_res, donor.name.strip())
    if base is None:
        return True
    angle = angle_degrees(base.coord, donor.coord, acceptor.coord)
    return angle is None or angle >= config.hbond_proxy_angle


def _donor_base_atom(residue: Residue, donor_name: str):
    candidates = {
        "N": ("CA",),
        "OG": ("CB",),
        "OG1": ("CB",),
        "OH": ("CZ",),
        "SG": ("CB",),
        "NZ": ("CE",),
        "NE": ("CD", "CZ"),
        "NH1": ("CZ",),
        "NH2": ("CZ",),
        "ND2": ("CG",),
        "NE2": ("CD", "CE1", "CD2"),
        "ND1": ("CG", "CE1"),
    }.get(donor_name, ())
    for name in candidates:
        atom = residue.atom(name)
        if atom is not None:
            return atom
    return None


def _detect_halogen(residues: Sequence[Residue], frame_index: int, config: InteractionConfig) -> List[Interaction]:
    if "halogen" not in config.enabled_types:
        return []
    residue_by_id = {res.id: res for res in residues}
    out: List[Interaction] = []
    for donor_res in residues:
        for halogen in halogen_atoms(donor_res):
            carbon_neighbors = [atom for atom in donor_res.heavy_atoms() if atom.name != halogen.name and atom.element.upper() == "C"]
            carbon = min(carbon_neighbors, key=lambda atom: distance(atom.coord, halogen.coord), default=None)
            for acceptor_res in residues:
                if acceptor_res.id == donor_res.id:
                    continue
                for acceptor in acceptor_atoms(acceptor_res):
                    dist = distance(halogen.coord, acceptor.coord)
                    if dist > config.halogen_distance:
                        continue
                    if carbon is not None:
                        cxa = angle_degrees(carbon.coord, halogen.coord, acceptor.coord)
                        if cxa is not None and cxa < config.halogen_cxa_angle:
                            continue
                    out.append(
                        _make_interaction(
                            donor_res,
                            acceptor_res,
                            "halogen",
                            dist,
                            halogen.name.strip(),
                            acceptor.name.strip(),
                            config.halogen_distance,
                            frame_index,
                        )
                    )
    return out


def _detect_vdw(
    residues: Sequence[Residue],
    frame_index: int,
    config: InteractionConfig,
    protected: Set[Tuple[str, str]],
) -> List[Interaction]:
    if "vdw" not in config.enabled_types:
        return []
    out: List[Interaction] = []
    for res1, res2 in _all_pairs(residues, 8.0, config):
        for atom1 in res1.heavy_atoms():
            for atom2 in res2.heavy_atoms():
                if _is_protected(protected, res1, atom1.name.strip(), res2, atom2.name.strip()):
                    continue
                threshold = vdw_radius(atom1) + vdw_radius(atom2) + config.vdw_tolerance
                dist = distance(atom1.coord, atom2.coord)
                if dist <= threshold:
                    out.append(_make_interaction(res1, res2, "vdw", dist, atom1.name.strip(), atom2.name.strip(), threshold, frame_index))
    return out


def _collapse_pair_type_edges(interactions: List[Interaction]) -> List[Interaction]:
    grouped: Dict[Tuple[str, str, str], List[Interaction]] = defaultdict(list)
    for interaction in interactions:
        grouped[interaction.key].append(interaction)
    collapsed: List[Interaction] = []
    for candidates in grouped.values():
        best = sorted(candidates, key=lambda item: (item.distance, -item.strength))[0]
        best.metadata = {**best.metadata, "candidate_count": len(candidates)}
        collapsed.append(best)
    return collapsed

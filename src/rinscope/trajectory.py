from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Dict, Iterable, List, Tuple

import numpy as np
from scipy.spatial import cKDTree

from .aggregate import _max_consecutive
from .chemistry import VDW_RADII, annotate_residue_chemistry
from .config import InteractionConfig
from .geometry import distance_strength
from .layout import compute_layout
from .models import AggregatedInteraction, Atom, Frame, Residue, Structure
from .pipeline import AnalysisResult, build_graph

try:
    from numba import njit
except Exception:  # pragma: no cover
    njit = None


MD_TOPOLOGY_UPLOAD_TYPES = ["pdb", "ent", "cif", "mmcif", "gro", "prmtop", "parm7", "prm7"]
MD_TRAJECTORY_UPLOAD_TYPES = [
    "dcd",
    "xtc",
    "trr",
    "nc",
    "netcdf",
    "ncdf",
    "mdcrd",
    "crd",
    "rst7",
    "inpcrd",
    "restrt",
    "ncrst",
    "pdb",
]
AMBER_TOPOLOGY_SUFFIXES = {".prmtop", ".parm7", ".prm7"}


@dataclass
class AtomTable:
    source_atom_indices: np.ndarray
    atom_names: np.ndarray
    elements: np.ndarray
    residue_indices: np.ndarray
    residue_ids: np.ndarray
    residue_names: np.ndarray
    chain_ids: np.ndarray
    residue_numbers: np.ndarray
    is_ligand_residue: np.ndarray
    donor: np.ndarray
    acceptor: np.ndarray
    positive: np.ndarray
    negative: np.ndarray
    metal: np.ndarray
    metal_donor: np.ndarray
    is_sg: np.ndarray
    is_cys: np.ndarray
    vdw_radius: np.ndarray


def analyze_trajectory_files(
    topology_path: str | Path,
    trajectory_path: str | Path | None,
    config: InteractionConfig,
    stride: int = 1,
    max_frames: int | None = None,
) -> AnalysisResult:
    try:
        import mdtraj as md
    except ModuleNotFoundError as exc:  # pragma: no cover
        raise RuntimeError("MD trajectory support requires 'mdtraj'. Install dependencies with `uv sync`.") from exc

    topology_path = Path(topology_path)
    traj = _load_mdtraj_trajectory(md, topology_path, trajectory_path, stride)
    if max_frames is not None and max_frames > 0:
        traj = traj[:max_frames]
    if traj.n_frames == 0:
        raise ValueError("Trajectory contains no frames after stride/max frame filtering.")

    frame_template, atom_table = _frame_and_atom_table_from_mdtraj(traj)
    coords_angstrom = traj.xyz[:, atom_table.source_atom_indices, :].astype(np.float32) * 10.0
    interactions = analyze_trajectory_arrays(coords_angstrom, frame_template, atom_table, config)
    structure = Structure(name=topology_path.name, frames=[frame_template], source_format="trajectory")
    node_positions = compute_layout(frame_template, config, [(edge.source, edge.target) for edge in interactions])
    graph = build_graph(frame_template, interactions, node_positions)
    return AnalysisResult(structure, frame_template, interactions, node_positions, graph)


def analyze_trajectory_uploads(
    topology_bytes: bytes,
    topology_name: str,
    trajectory_bytes: bytes | None,
    trajectory_name: str | None,
    config: InteractionConfig,
    stride: int = 1,
    max_frames: int | None = None,
) -> AnalysisResult:
    with NamedTemporaryFile("wb", suffix=Path(topology_name).suffix, delete=False) as top_handle:
        top_handle.write(topology_bytes)
        top_path = top_handle.name
    traj_path = None
    if trajectory_bytes is not None and trajectory_name is not None:
        with NamedTemporaryFile("wb", suffix=Path(trajectory_name).suffix, delete=False) as traj_handle:
            traj_handle.write(trajectory_bytes)
            traj_path = traj_handle.name
    return analyze_trajectory_files(top_path, traj_path, config, stride=stride, max_frames=max_frames)


def _load_mdtraj_trajectory(md, topology_path: Path, trajectory_path: str | Path | None, stride: int):
    if trajectory_path is None:
        if topology_path.suffix.lower() in AMBER_TOPOLOGY_SUFFIXES:
            raise ValueError("AMBER topology files such as PRMTOP contain no coordinates. Upload a trajectory or restart file as well.")
        return md.load(str(topology_path), stride=max(1, stride))
    return md.load(str(trajectory_path), top=str(topology_path), stride=max(1, stride))


def analyze_trajectory_arrays(
    coords_angstrom: np.ndarray,
    frame_template: Frame,
    atom_table: AtomTable,
    config: InteractionConfig,
) -> List[AggregatedInteraction]:
    max_cutoff = max(
        config.hbond_distance,
        config.salt_bridge_distance,
        config.metal_distance,
        config.disulfide_distance,
        float(np.max(atom_table.vdw_radius) * 2 + config.vdw_tolerance),
    )
    grouped: Dict[Tuple[str, str, str], List[Dict[str, object]]] = defaultdict(list)
    best: Dict[Tuple[str, str, str], Dict[str, object]] = {}
    residue_count = len(frame_template.residues)
    valid_frames = coords_angstrom.shape[0]

    for frame_idx, xyz in enumerate(coords_angstrom):
        tree = cKDTree(xyz)
        raw_pairs = np.array(list(tree.query_pairs(max_cutoff)), dtype=np.int32)
        if raw_pairs.size == 0:
            continue
        pairs = _filter_atom_pairs(raw_pairs, atom_table, config)
        if pairs.size == 0:
            continue
        detected = _detect_distance_interactions_for_frame(xyz, pairs, atom_table, config)
        seen_frame_keys = set()
        for item in detected:
            source, target, kind = _edge_key_from_atoms(item["atom_i"], item["atom_j"], atom_table, item["kind"])
            frame_key = (source, target, kind)
            if frame_key in seen_frame_keys:
                current_best = best.get((source, target, kind, frame_idx))
                if current_best is not None and item["distance"] >= current_best["distance"]:
                    continue
            seen_frame_keys.add(frame_key)
            item = {
                **item,
                "frame": frame_idx,
                "source": source,
                "target": target,
                "kind": kind,
                "atom1": str(atom_table.atom_names[item["atom_i"]]),
                "atom2": str(atom_table.atom_names[item["atom_j"]]),
            }
            grouped[frame_key].append(item)
            overall_best = best.get(frame_key)
            if overall_best is None or item["distance"] < overall_best["distance"]:
                best[frame_key] = item

    aggregated: List[AggregatedInteraction] = []
    for (source, target, kind), items in grouped.items():
        frames = sorted({int(item["frame"]) for item in items})
        representative = best[(source, target, kind)]
        threshold = _threshold_for_kind(kind, representative, config)
        dist = float(representative["distance"])
        aggregated.append(
            AggregatedInteraction(
                source=source,
                target=target,
                interaction_type=kind,
                representative_distance=dist,
                representative_atom1=str(representative["atom1"]),
                representative_atom2=str(representative["atom2"]),
                strength=distance_strength(dist, threshold),
                present_frames=len(frames),
                valid_frames=valid_frames,
                frequency=len(frames) / valid_frames if valid_frames else 0.0,
                max_consecutive_frames=_max_consecutive(frames),
                first_seen_frame=frames[0] if frames else None,
                last_seen_frame=frames[-1] if frames else None,
                all_candidates=[
                    {
                        "frame": int(item["frame"]),
                        "distance": float(item["distance"]),
                        "atom1": str(item["atom1"]),
                        "atom2": str(item["atom2"]),
                        "strength": distance_strength(float(item["distance"]), _threshold_for_kind(kind, item, config)),
                        "subtype": "fast_distance_kernel",
                    }
                    for item in items
                ],
            )
        )
    return sorted(aggregated, key=lambda edge: (edge.source, edge.target, edge.interaction_type))


def _detect_distance_interactions_for_frame(
    xyz: np.ndarray,
    pairs: np.ndarray,
    table: AtomTable,
    config: InteractionConfig,
) -> List[Dict[str, object]]:
    i = pairs[:, 0]
    j = pairs[:, 1]
    d = np.linalg.norm(xyz[i] - xyz[j], axis=1)
    if njit is not None and len(pairs) >= 2000:
        masks = _classify_pairs_numba(
            i,
            j,
            d,
            table.donor,
            table.acceptor,
            table.positive,
            table.negative,
            table.metal,
            table.metal_donor,
            table.is_sg,
            table.is_cys,
            table.vdw_radius,
            config.hbond_distance,
            config.salt_bridge_distance,
            config.metal_distance,
            config.disulfide_distance,
            config.vdw_tolerance,
        )
        out: List[Dict[str, object]] = []
        out.extend(_items_from_mask(i, j, d, (masks & 1) != 0, "hbond") if "hbond" in config.enabled_types else [])
        out.extend(_items_from_mask(i, j, d, (masks & 2) != 0, "salt_bridge") if "salt_bridge" in config.enabled_types else [])
        out.extend(_items_from_mask(i, j, d, (masks & 4) != 0, "metal") if "metal" in config.enabled_types else [])
        out.extend(_items_from_mask(i, j, d, (masks & 8) != 0, "disulfide") if "disulfide" in config.enabled_types else [])
        out.extend(_items_from_mask(i, j, d, (masks & 16) != 0, "vdw") if "vdw" in config.enabled_types else [])
        return out
    out: List[Dict[str, object]] = []

    if "hbond" in config.enabled_types:
        mask = (
            (((table.donor[i] & table.acceptor[j]) | (table.acceptor[i] & table.donor[j])))
            & (d <= config.hbond_distance)
        )
        out.extend(_items_from_mask(i, j, d, mask, "hbond"))

    if "salt_bridge" in config.enabled_types:
        mask = (((table.positive[i] & table.negative[j]) | (table.negative[i] & table.positive[j])) & (d <= config.salt_bridge_distance))
        out.extend(_items_from_mask(i, j, d, mask, "salt_bridge"))

    if "metal" in config.enabled_types:
        mask = (((table.metal[i] & table.metal_donor[j]) | (table.metal_donor[i] & table.metal[j])) & (d <= config.metal_distance))
        out.extend(_items_from_mask(i, j, d, mask, "metal"))

    if "disulfide" in config.enabled_types:
        mask = ((table.atom_names[i] == "SG") & (table.atom_names[j] == "SG") & (table.residue_names[i] == "CYS") & (table.residue_names[j] == "CYS") & (d <= config.disulfide_distance))
        out.extend(_items_from_mask(i, j, d, mask, "disulfide"))

    if "vdw" in config.enabled_types:
        vdw_threshold = table.vdw_radius[i] + table.vdw_radius[j] + config.vdw_tolerance
        mask = d <= vdw_threshold
        out.extend(_items_from_mask(i, j, d, mask, "vdw"))

    return out


def _items_from_mask(i: np.ndarray, j: np.ndarray, d: np.ndarray, mask: np.ndarray, kind: str) -> List[Dict[str, object]]:
    indices = np.where(mask)[0]
    return [{"atom_i": int(i[idx]), "atom_j": int(j[idx]), "distance": float(d[idx]), "kind": kind} for idx in indices]


def _filter_atom_pairs(pairs: np.ndarray, table: AtomTable, config: InteractionConfig) -> np.ndarray:
    ri = table.residue_indices[pairs[:, 0]]
    rj = table.residue_indices[pairs[:, 1]]
    keep = ri != rj
    same_chain = table.chain_ids[pairs[:, 0]] == table.chain_ids[pairs[:, 1]]
    same_polymer = ~table.is_ligand_residue[pairs[:, 0]] & ~table.is_ligand_residue[pairs[:, 1]]
    seq_sep = np.abs(table.residue_numbers[pairs[:, 0]] - table.residue_numbers[pairs[:, 1]])
    keep &= ~(same_chain & same_polymer & (seq_sep < config.sequence_separation))
    return pairs[keep]


def _edge_key_from_atoms(atom_i: int, atom_j: int, table: AtomTable, kind: str) -> Tuple[str, str, str]:
    source = str(table.residue_ids[atom_i])
    target = str(table.residue_ids[atom_j])
    if source <= target:
        return source, target, kind
    return target, source, kind


def _threshold_for_kind(kind: str, item: Dict[str, object], config: InteractionConfig) -> float:
    if kind == "hbond":
        return config.hbond_distance
    if kind == "salt_bridge":
        return config.salt_bridge_distance
    if kind == "metal":
        return config.metal_distance
    if kind == "disulfide":
        return config.disulfide_distance
    if kind == "vdw":
        return float(item.get("vdw_threshold", 4.0))
    return float(item.get("distance", 1.0))


def _frame_and_atom_table_from_mdtraj(traj) -> Tuple[Frame, AtomTable]:
    topology = traj.topology
    xyz0 = traj.xyz[0] * 10.0
    residues: List[Residue] = []
    residue_index_map: Dict[int, int] = {}
    atom_names: List[str] = []
    elements: List[str] = []
    residue_indices: List[int] = []
    residue_ids: List[str] = []
    residue_names: List[str] = []
    chain_ids: List[str] = []
    residue_numbers: List[int] = []
    is_ligand_residue: List[bool] = []
    source_atom_indices: List[int] = []

    for residue in topology.residues:
        if residue.name in {"HOH", "WAT", "SOL"}:
            continue
        chain_id = _chain_id(residue.chain.index)
        is_ligand = not residue.is_protein and residue.name not in {"HOH", "WAT", "SOL"}
        seq_id = int(residue.resSeq) if residue.resSeq is not None else residue.index + 1
        atoms: List[Atom] = []
        residue_position = len(residues)
        residue_index_map[residue.index] = residue_position
        for atom in residue.atoms:
            element = atom.element.symbol.upper() if atom.element is not None else atom.name[0].upper()
            atoms.append(
                Atom(
                    serial=atom.index + 1,
                    name=atom.name,
                    element=element,
                    coord=np.array(xyz0[atom.index], dtype=float),
                    is_het=is_ligand,
                )
            )
        rin_residue = Residue(
            chain_id=chain_id,
            name=residue.name,
            seq_id=seq_id,
            atoms=atoms,
            is_ligand=is_ligand,
            is_polymer=residue.is_protein,
            ligand_confidence="low" if is_ligand else "high",
        )
        annotate_residue_chemistry(rin_residue)
        residues.append(rin_residue)

    for atom in topology.atoms:
        if atom.residue.index not in residue_index_map:
            continue
        residue = residues[residue_index_map[atom.residue.index]]
        element = atom.element.symbol.upper() if atom.element is not None else atom.name[0].upper()
        source_atom_indices.append(atom.index)
        atom_names.append(atom.name)
        elements.append(element)
        residue_indices.append(residue_index_map[atom.residue.index])
        residue_ids.append(residue.id)
        residue_names.append(residue.name)
        chain_ids.append(residue.chain_id)
        residue_numbers.append(residue.seq_id)
        is_ligand_residue.append(residue.is_ligand)

    table = _atom_table_from_lists(
        atom_names,
        elements,
        residue_indices,
        residue_ids,
        residue_names,
        chain_ids,
        residue_numbers,
        is_ligand_residue,
        source_atom_indices,
    )
    return Frame(index=0, residues=residues), table


def _atom_table_from_lists(
    atom_names: List[str],
    elements: List[str],
    residue_indices: List[int],
    residue_ids: List[str],
    residue_names: List[str],
    chain_ids: List[str],
    residue_numbers: List[int],
    is_ligand_residue: List[bool],
    source_atom_indices: List[int],
) -> AtomTable:
    names = np.array(atom_names)
    elems = np.array([element.upper() for element in elements])
    resnames = np.array(residue_names)
    donor = _donor_mask(names, elems, resnames, np.array(is_ligand_residue))
    acceptor = _acceptor_mask(names, elems, resnames, np.array(is_ligand_residue))
    positive = _positive_mask(names, resnames)
    negative = _negative_mask(names, resnames)
    metal = np.isin(elems, ["FE", "ZN", "MG", "MN", "CA", "NA", "K", "CU", "CO", "NI"])
    metal_donor = np.isin(elems, ["N", "O", "S"])
    radii = np.array([VDW_RADII.get(element.upper(), 1.70) for element in elems], dtype=np.float32)
    return AtomTable(
        source_atom_indices=np.array(source_atom_indices, dtype=np.int32),
        atom_names=names,
        elements=elems,
        residue_indices=np.array(residue_indices, dtype=np.int32),
        residue_ids=np.array(residue_ids),
        residue_names=resnames,
        chain_ids=np.array(chain_ids),
        residue_numbers=np.array(residue_numbers, dtype=np.int32),
        is_ligand_residue=np.array(is_ligand_residue, dtype=bool),
        donor=donor,
        acceptor=acceptor,
        positive=positive,
        negative=negative,
        metal=metal,
        metal_donor=metal_donor,
        is_sg=names == "SG",
        is_cys=resnames == "CYS",
        vdw_radius=radii,
    )


def _donor_mask(names: np.ndarray, elems: np.ndarray, resnames: np.ndarray, is_ligand: np.ndarray) -> np.ndarray:
    return (
        ((names == "N") & (resnames != "PRO"))
        | ((resnames == "ARG") & np.isin(names, ["NE", "NH1", "NH2"]))
        | ((resnames == "ASN") & (names == "ND2"))
        | ((resnames == "GLN") & (names == "NE2"))
        | ((resnames == "HIS") & np.isin(names, ["ND1", "NE2"]))
        | ((resnames == "LYS") & (names == "NZ"))
        | ((resnames == "SER") & (names == "OG"))
        | ((resnames == "THR") & (names == "OG1"))
        | ((resnames == "TRP") & (names == "NE1"))
        | ((resnames == "TYR") & (names == "OH"))
        | ((resnames == "CYS") & (names == "SG"))
    )


def _acceptor_mask(names: np.ndarray, elems: np.ndarray, resnames: np.ndarray, is_ligand: np.ndarray) -> np.ndarray:
    return (
        np.isin(names, ["O", "OXT"])
        | ((resnames == "ASN") & (names == "OD1"))
        | ((resnames == "ASP") & np.isin(names, ["OD1", "OD2"]))
        | ((resnames == "GLN") & (names == "OE1"))
        | ((resnames == "GLU") & np.isin(names, ["OE1", "OE2"]))
        | ((resnames == "HIS") & np.isin(names, ["ND1", "NE2"]))
        | ((resnames == "SER") & (names == "OG"))
        | ((resnames == "THR") & (names == "OG1"))
        | ((resnames == "TYR") & (names == "OH"))
        | ((resnames == "CYS") & (names == "SG"))
        | ((resnames == "MET") & (names == "SD"))
    )


def _positive_mask(names: np.ndarray, resnames: np.ndarray) -> np.ndarray:
    return ((resnames == "LYS") & (names == "NZ")) | ((resnames == "ARG") & np.isin(names, ["CZ", "NH1", "NH2"]))


def _negative_mask(names: np.ndarray, resnames: np.ndarray) -> np.ndarray:
    return ((resnames == "ASP") & np.isin(names, ["OD1", "OD2"])) | ((resnames == "GLU") & np.isin(names, ["OE1", "OE2"]))


def _chain_id(index: int) -> str:
    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    if 0 <= index < len(alphabet):
        return alphabet[index]
    return str(index + 1)


if njit is not None:

    @njit(cache=True)
    def _classify_pairs_numba(
        i,
        j,
        d,
        donor,
        acceptor,
        positive,
        negative,
        metal,
        metal_donor,
        is_sg,
        is_cys,
        vdw_radius,
        hbond_distance,
        salt_bridge_distance,
        metal_distance,
        disulfide_distance,
        vdw_tolerance,
    ):
        masks = np.zeros(i.shape[0], dtype=np.uint16)
        for idx in range(i.shape[0]):
            ai = i[idx]
            aj = j[idx]
            dist = d[idx]
            if dist <= hbond_distance and ((donor[ai] and acceptor[aj]) or (acceptor[ai] and donor[aj])):
                masks[idx] |= 1
            if dist <= salt_bridge_distance and ((positive[ai] and negative[aj]) or (negative[ai] and positive[aj])):
                masks[idx] |= 2
            if dist <= metal_distance and ((metal[ai] and metal_donor[aj]) or (metal_donor[ai] and metal[aj])):
                masks[idx] |= 4
            if dist <= disulfide_distance and is_sg[ai] and is_sg[aj] and is_cys[ai] and is_cys[aj]:
                masks[idx] |= 8
            if dist <= vdw_radius[ai] + vdw_radius[aj] + vdw_tolerance:
                masks[idx] |= 16
        return masks

else:

    def _classify_pairs_numba(*args, **kwargs):  # pragma: no cover
        raise RuntimeError("Numba is not available.")

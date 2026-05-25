from __future__ import annotations

from collections import OrderedDict, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np

from .chemistry import annotate_residue_chemistry
from .models import POLYMER_MODIFIED_RESIDUES, STANDARD_AMINO_ACIDS, Atom, Frame, Residue, Structure


def parse_structure(path: str | Path, name: str | None = None) -> Structure:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in {".cif", ".mmcif"}:
        try:
            return _parse_mmcif_with_gemmi(path, name or path.name)
        except ModuleNotFoundError as exc:
            raise RuntimeError("mmCIF support requires optional dependency 'gemmi'.") from exc
    return parse_pdb(path.read_text(errors="replace").splitlines(), name or path.name)


def parse_pdb(
    lines: Iterable[str],
    name: str = "uploaded.pdb",
    frame_stride: int = 1,
    max_frames: int | None = None,
) -> Structure:
    frames: List[Frame] = []
    current: Dict[Tuple[str, int, str, str, bool], List[Atom]] = OrderedDict()
    source_frame_index = 0
    saw_model = False
    frame_stride = max(1, int(frame_stride))

    def flush_frame() -> None:
        nonlocal current, source_frame_index
        if not current:
            return
        should_keep = source_frame_index % frame_stride == 0 and (max_frames is None or len(frames) < max_frames)
        source_frame_index += 1
        if not should_keep:
            current = OrderedDict()
            return
        residues: List[Residue] = []
        for (chain_id, seq_id, icode, resname, is_het), atoms in current.items():
            selected = _select_altloc_atoms(atoms)
            resname = resname.strip().upper()
            is_polymer = (not is_het) or resname in STANDARD_AMINO_ACIDS or resname in POLYMER_MODIFIED_RESIDUES
            is_ligand = is_het and not is_polymer and resname not in {"HOH", "WAT", "DOD"}
            if resname in {"HOH", "WAT", "DOD"}:
                continue
            residue = Residue(
                chain_id=chain_id.strip() or "_",
                name=resname,
                seq_id=seq_id,
                insertion_code=icode.strip(),
                atoms=selected,
                is_ligand=is_ligand,
                is_polymer=is_polymer,
                ligand_confidence="low" if is_ligand else "high",
            )
            annotate_residue_chemistry(residue)
            residues.append(residue)
        frames.append(Frame(index=len(frames), residues=residues))
        current = OrderedDict()

    for raw in lines:
        record = raw[:6].strip().upper()
        if record == "MODEL":
            if current:
                flush_frame()
            saw_model = True
            continue
        if record == "ENDMDL":
            flush_frame()
            continue
        if record not in {"ATOM", "HETATM"}:
            continue
        try:
            serial = int(raw[6:11])
        except ValueError:
            serial = len(current) + 1
        atom_name = raw[12:16].strip()
        altloc = raw[16:17].strip()
        resname = raw[17:20].strip().upper()
        chain_id = raw[21:22].strip() or "_"
        try:
            seq_id = int(raw[22:26])
        except ValueError:
            seq_id = 0
        icode = raw[26:27].strip()
        try:
            x = float(raw[30:38])
            y = float(raw[38:46])
            z = float(raw[46:54])
        except ValueError:
            continue
        try:
            occupancy = float(raw[54:60])
        except ValueError:
            occupancy = 1.0
        element = raw[76:78].strip() if len(raw) >= 78 else ""
        if not element:
            element = _infer_element(atom_name)
        atom = Atom(
            serial=serial,
            name=atom_name,
            element=element.upper(),
            coord=np.array([x, y, z], dtype=float),
            occupancy=occupancy,
            altloc=altloc,
            is_het=record == "HETATM",
        )
        key = (chain_id, seq_id, icode, resname, record == "HETATM")
        current.setdefault(key, []).append(atom)

    if current:
        flush_frame()
    if not frames:
        raise ValueError("No ATOM/HETATM records found.")
    return Structure(name=name, frames=frames, source_format="pdb")


def _select_altloc_atoms(atoms: List[Atom]) -> List[Atom]:
    grouped: Dict[str, List[Atom]] = defaultdict(list)
    for atom in atoms:
        grouped[atom.name.strip()].append(atom)
    selected: List[Atom] = []
    for atom_name, variants in grouped.items():
        selected.append(
            sorted(
                variants,
                key=lambda atom: (-atom.occupancy, atom.altloc or "A", atom.serial),
            )[0]
        )
    return selected


def _infer_element(atom_name: str) -> str:
    stripped = atom_name.strip()
    letters = "".join(ch for ch in stripped if ch.isalpha())
    if not letters:
        return ""
    if len(letters) >= 2 and letters[:2].capitalize() in {"Cl", "Br", "Fe", "Zn", "Mg", "Mn", "Ca", "Na", "K"}:
        return letters[:2].capitalize()
    return letters[0].upper()


def _parse_mmcif_with_gemmi(path: Path, name: str) -> Structure:
    import gemmi

    doc = gemmi.cif.read(str(path))
    block = doc.sole_block()
    structure = gemmi.make_structure_from_block(block)
    frames: List[Frame] = []
    for model_idx, model in enumerate(structure):
        residues: List[Residue] = []
        for chain in model:
            for res in chain:
                atoms: List[Atom] = []
                for idx, atom in enumerate(res):
                    element = atom.element.name if atom.element else _infer_element(atom.name)
                    atoms.append(
                        Atom(
                            serial=idx + 1,
                            name=atom.name,
                            element=element.upper(),
                            coord=np.array([atom.pos.x, atom.pos.y, atom.pos.z], dtype=float),
                            occupancy=float(atom.occ),
                            altloc=atom.altloc or "",
                            is_het=res.het_flag == "H",
                        )
                    )
                selected = _select_altloc_atoms(atoms)
                resname = res.name.upper()
                is_polymer = resname in STANDARD_AMINO_ACIDS or resname in POLYMER_MODIFIED_RESIDUES or res.het_flag != "H"
                is_ligand = res.het_flag == "H" and not is_polymer and resname not in {"HOH", "WAT", "DOD"}
                if resname in {"HOH", "WAT", "DOD"}:
                    continue
                residue = Residue(
                    chain_id=chain.name or "_",
                    name=resname,
                    seq_id=int(res.seqid.num),
                    insertion_code=res.seqid.icode.strip(),
                    atoms=selected,
                    is_ligand=is_ligand,
                    is_polymer=is_polymer,
                    ligand_confidence="low" if is_ligand else "high",
                )
                annotate_residue_chemistry(residue)
                residues.append(residue)
        frames.append(Frame(index=model_idx, residues=residues))
    return Structure(name=name, frames=frames, source_format="mmcif")

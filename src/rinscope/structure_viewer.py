from __future__ import annotations

from typing import Iterable, Sequence

import streamlit.components.v1 as components

from .models import AggregatedInteraction, Frame, Residue


def frame_to_pdb(frame: Frame) -> str:
    lines = []
    serial = 1
    for residue in frame.residues:
        record = "HETATM" if residue.is_ligand else "ATOM  "
        chain = (residue.chain_id or "A")[:1]
        resname = residue.name[:3].rjust(3)
        for atom in residue.atoms:
            element = (atom.element or atom.name[:1]).strip().upper()[:2]
            atom_name = atom.name[:4]
            x, y, z = atom.coord
            lines.append(
                f"{record}{serial:5d} {atom_name:<4} {resname} {chain}{residue.seq_id:4d}{residue.insertion_code[:1]:1}   "
                f"{x:8.3f}{y:8.3f}{z:8.3f}{atom.occupancy:6.2f}{20.0:6.2f}          {element:>2}"
            )
            serial += 1
    lines.append("END")
    return "\n".join(lines) + "\n"


def render_structure_viewer(
    frame: Frame,
    selected_edges: Sequence[AggregatedInteraction] | None = None,
    height: int = 620,
    style: str = "cartoon",
    color_scheme: str = "spectrum",
    show_surface: bool = False,
) -> None:
    try:
        import py3Dmol
    except ModuleNotFoundError:
        components.html(
            "<div style='padding:1rem;border:1px solid #ddd'>Install py3Dmol to enable 3D structure view.</div>",
            height=120,
        )
        return

    pdb = frame_to_pdb(frame)
    viewer = py3Dmol.view(width="100%", height=height)
    viewer.addModel(pdb, "pdb")
    viewer.setStyle(_base_style(style, color_scheme))
    viewer.addStyle({"hetflag": True}, {"stick": {"radius": 0.22, "colorscheme": "orangeCarbon"}})
    viewer.addStyle({"elem": "FE"}, {"sphere": {"radius": 0.55, "color": "orange"}})
    viewer.addStyle({"elem": "ZN"}, {"sphere": {"radius": 0.55, "color": "slategray"}})
    if show_surface:
        viewer.addSurface(py3Dmol.VDW, {"opacity": 0.18, "color": "white"}, {"hetflag": False})

    selected_ids = _selected_residue_ids(selected_edges or [])
    residue_map = frame.residue_map()
    for residue_id in selected_ids:
        residue = residue_map.get(residue_id)
        if residue is None:
            continue
        selection = {"chain": residue.chain_id, "resi": residue.seq_id}
        viewer.addStyle(selection, {"stick": {"radius": 0.28, "colorscheme": "magentaCarbon"}})
        viewer.addStyle(selection, {"sphere": {"radius": 0.38, "opacity": 0.65, "color": "magenta"}})
        viewer.addLabel(
            residue.label,
            {
                "fontColor": "black",
                "backgroundColor": "white",
                "fontSize": 10,
                "showBackground": True,
            },
            selection,
        )

    for edge in (selected_edges or [])[:12]:
        res1 = residue_map.get(edge.source)
        res2 = residue_map.get(edge.target)
        if res1 is None or res2 is None:
            continue
        c1 = res1.representative_coord()
        c2 = res2.representative_coord()
        if c1 is None or c2 is None:
            continue
        viewer.addCylinder(
            {
                "start": {"x": float(c1[0]), "y": float(c1[1]), "z": float(c1[2])},
                "end": {"x": float(c2[0]), "y": float(c2[1]), "z": float(c2[2])},
                "radius": 0.08,
                "color": _edge_color(edge.interaction_type),
                "dashed": True,
                "fromCap": 1,
                "toCap": 1,
            }
        )

    viewer.zoomTo()
    components.html(viewer._make_html(), height=height + 20)


def _selected_residue_ids(edges: Sequence[AggregatedInteraction]) -> list[str]:
    ids: list[str] = []
    for edge in edges:
        ids.extend([edge.source, edge.target])
    seen = set()
    return [item for item in ids if not (item in seen or seen.add(item))]


def _edge_color(interaction_type: str) -> str:
    return {
        "hbond": "#2563eb",
        "vdw": "#6b7280",
        "salt_bridge": "#dc2626",
        "disulfide": "#ca8a04",
        "pi_pi": "#7c3aed",
        "pi_cation": "#db2777",
        "pi_hydrogen": "#0891b2",
        "halogen": "#16a34a",
        "metal": "#ea580c",
    }.get(interaction_type, "#111827")


def _base_style(style: str, color_scheme: str):
    color = "spectrum" if color_scheme == "spectrum" else "chain"
    if style == "cartoon + stick":
        return {"cartoon": {"color": color}, "stick": {"radius": 0.08}}
    if style == "stick":
        return {"stick": {"radius": 0.16, "colorscheme": "default"}}
    if style == "sphere":
        return {"sphere": {"radius": 0.65, "colorscheme": "default"}}
    return {"cartoon": {"color": color}}

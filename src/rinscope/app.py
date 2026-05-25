from __future__ import annotations

import hashlib
from dataclasses import replace
from heapq import nlargest

import pandas as pd
import streamlit as st

try:
    from streamlit_plotly_events import plotly_events
except Exception:  # pragma: no cover
    plotly_events = None

from .config import INTERACTION_TYPES, InteractionConfig
from .ccd import CCDCache
from .exports import (
    edges_dataframe,
    nodes_dataframe,
    to_csv,
    to_cytoscape_json,
    to_graphml,
    to_json,
    to_ring_tsv,
    to_sif,
)
from .pipeline import AnalysisResult, analyze_structure_from_text
from .plotting import make_rin_figure
from .reporting import (
    RING_TYPE_LABELS,
    conformational_contact_dataframe,
    edge_type_summary,
    make_conformational_contact_map,
    make_probability_contact_map,
    probability_matrix,
)
from .structure_viewer import render_structure_viewer
from .trajectory import MD_TOPOLOGY_UPLOAD_TYPES, MD_TRAJECTORY_UPLOAD_TYPES, analyze_trajectory_uploads


def _apply_ui_theme() -> None:
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.6rem;
            padding-bottom: 2.5rem;
        }
        [data-testid="stSidebar"] {
            border-right: 1px solid rgba(49, 51, 63, 0.12);
        }
        [data-testid="stSidebar"] [data-testid="stHeader"] {
            height: 0;
        }
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3 {
            letter-spacing: 0;
            margin-top: 0.4rem;
        }
        [data-testid="stSidebar"] label {
            font-size: 0.9rem;
        }
        div[data-testid="stMetric"] {
            border: 1px solid rgba(49, 51, 63, 0.12);
            border-radius: 8px;
            padding: 0.85rem 1rem;
            background: #ffffff;
        }
        div[data-testid="stMetric"] label {
            color: #475569;
        }
        div[data-testid="stExpander"] {
            border-radius: 8px;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.25rem;
        }
        .stTabs [data-baseweb="tab"] {
            padding: 0.55rem 0.8rem;
        }
        .stDownloadButton button {
            width: 100%;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _interaction_type_label(kind: str) -> str:
    return RING_TYPE_LABELS.get(kind, kind)


def main() -> None:
    st.set_page_config(page_title="RINscope", page_icon="RIN", layout="wide", initial_sidebar_state="expanded")
    _apply_ui_theme()
    st.title("RINscope")
    st.caption("Upload a structure, tune the analysis only when needed, then explore the 2D/3D interaction network from the main workspace.")

    with st.sidebar:
        st.header("Setup")
        input_mode = st.radio("Input mode", ["PDB/mmCIF", "MD trajectory"], horizontal=True)
        if input_mode == "PDB/mmCIF":
            uploaded = st.file_uploader("PDB / mmCIF", type=["pdb", "ent", "cif", "mmcif"])
            topology_upload = None
            trajectory_upload = None
            with st.expander("Multi-model loading", expanded=False):
                st.caption("Use these limits for large NMR ensembles or multi-frame PDB/mmCIF files.")
                pdb_stride = st.number_input("Frame stride", 1, 10000, 1, 1, key="pdb_stride")
                pdb_max_frames = st.number_input("Max frames (0 = all)", 0, 1_000_000, 0, 100, key="pdb_max_frames")
        else:
            uploaded = None
            pdb_stride = 1
            pdb_max_frames = 0
            topology_upload = st.file_uploader(
                "Topology (PDB/mmCIF/GRO/AMBER PRMTOP)",
                type=MD_TOPOLOGY_UPLOAD_TYPES,
                key="md_topology",
            )
            trajectory_upload = st.file_uploader(
                "Trajectory (DCD/XTC/TRR/AMBER NetCDF/mdcrd/restart/PDB)",
                type=MD_TRAJECTORY_UPLOAD_TYPES,
                key="md_traj",
            )
            with st.expander("Trajectory loading", expanded=True):
                st.caption("Fast MD path uses MDTraj and vectorized distance kernels. AMBER PRMTOP requires a trajectory or restart file.")
                md_stride = st.number_input("Trajectory stride", 1, 10000, 1, 1)
                md_max_frames = st.number_input("Max frames (0 = all)", 0, 1_000_000, 0, 100)

        st.divider()
        st.header("Analysis")
        detect_all_types = st.checkbox("Detect all interaction types", value=True)
        if detect_all_types:
            selected_types = set(INTERACTION_TYPES)
            st.caption(f"{len(INTERACTION_TYPES)} interaction types enabled.")
        else:
            selected_types = set(
                st.multiselect(
                    "Detect interaction types",
                    INTERACTION_TYPES,
                    default=list(INTERACTION_TYPES),
                    format_func=_interaction_type_label,
                )
            )
        with st.expander("RING-like thresholds", expanded=False):
            config = _config_controls()
        config = replace(config, enabled_types=selected_types)
        with st.expander("Layout and display defaults", expanded=False):
            layout_mode = st.radio("Layout frame", ["medoid", "first"], horizontal=True)
            min_frequency = st.slider("Minimum frequency", 0.0, 1.0, 0.0, 0.05)
            max_edges = st.slider("Max displayed edges", 200, 30000, 2500, 100)
        with st.expander("Ligand dictionary", expanded=False):
            ccd_version = _ccd_controls()

    if input_mode == "PDB/mmCIF":
        if uploaded is None:
            st.info("Upload a PDB or mmCIF file to start.")
            return
        raw = uploaded.getvalue()
        text = raw.decode("utf-8", errors="replace")
        file_hash = hashlib.sha256(raw).hexdigest()
        try:
            result = _cached_analysis(
                text,
                uploaded.name,
                file_hash,
                config,
                layout_mode,
                ccd_version,
                int(pdb_stride),
                int(pdb_max_frames) if int(pdb_max_frames) > 0 else None,
            )
        except Exception as exc:
            st.error(f"Analysis failed: {exc}")
            return
    else:
        if topology_upload is None:
            st.info("Upload a topology file to start MD trajectory analysis.")
            return
        top_raw = topology_upload.getvalue()
        traj_raw = trajectory_upload.getvalue() if trajectory_upload is not None else None
        md_hash = hashlib.sha256(top_raw + (traj_raw or b"")).hexdigest()
        try:
            result = _cached_trajectory_analysis(
                top_raw,
                topology_upload.name,
                traj_raw,
                trajectory_upload.name if trajectory_upload is not None else None,
                md_hash,
                config,
                int(md_stride),
                int(md_max_frames) if int(md_max_frames) > 0 else None,
            )
        except Exception as exc:
            st.error(f"Trajectory analysis failed: {exc}")
            return

    _render_summary(result)
    viz = _visualization_controls(result, selected_types, min_frequency, max_edges)
    view_mode = st.radio("View", ["2D RIN", "3D Structure"], horizontal=True, label_visibility="collapsed")
    if view_mode == "2D RIN":
        fig = make_rin_figure(
            result.layout_frame,
            result.node_positions,
            result.interactions,
            viz["selected_types"],
            viz["min_frequency"],
            result.structure.is_multimodel,
            max_edges=viz["max_edges"],
            selected_chains=viz["selected_chains"],
            show_intra_chain=viz["show_intra_chain"],
            show_inter_chain=viz["show_inter_chain"],
            node_color_mode=viz["node_color_mode"],
            edge_width_mode=viz["edge_width_mode"],
            edge_opacity=viz["edge_opacity"],
            highlighted_edges=viz["highlighted_edges"],
            show_node_labels=viz["show_node_labels"],
        )
        left, right = st.columns([2.2, 1.0])
        with left:
            if viz["capture_plot_clicks"] and plotly_events is not None:
                plotly_events(fig, click_event=True, hover_event=False, select_event=False, key="rin_plot")
            else:
                st.plotly_chart(fig, use_container_width=True)
            if viz["filtered_count"] > viz["max_edges"]:
                st.caption(f"Showing top {viz['max_edges']:,} of {viz['filtered_count']:,} filtered interactions.")
        with right:
            _render_tables(result, viz["selected_types"], viz["min_frequency"])
    else:
        selected_edges_for_3d = viz["highlighted_edges"] or _top_edges_for_viewer(result, viz["selected_types"], viz["min_frequency"])
        st.caption("Selected or top filtered interactions are highlighted as magenta residues and dashed cylinders.")
        render_structure_viewer(
            result.layout_frame,
            selected_edges_for_3d,
            style=viz["structure_style"],
            color_scheme=viz["structure_color"],
            show_surface=viz["show_surface"],
        )
    _render_ring_style_outputs(result, viz["selected_types"], viz["min_frequency"])
    _render_downloads(result)


def _config_controls() -> InteractionConfig:
    base = InteractionConfig()
    tab_core, tab_specific, tab_layout = st.tabs(["Core", "Specific", "Layout"])
    with tab_core:
        hbond_distance = st.number_input("H-bond distance", 2.5, 5.0, base.hbond_distance, 0.1)
        salt_bridge_distance = st.number_input("Salt bridge distance", 2.5, 6.0, base.salt_bridge_distance, 0.1)
        vdw_tolerance = st.number_input("vdW tolerance", 0.0, 1.5, base.vdw_tolerance, 0.1)
        sequence_separation = st.number_input("Sequence separation", 0, 20, base.sequence_separation, 1)
    with tab_specific:
        pi_pi_distance = st.number_input("pi-pi distance", 4.0, 8.0, base.pi_pi_distance, 0.1)
        pi_cation_distance = st.number_input("pi-cation distance", 4.0, 8.0, base.pi_cation_distance, 0.1)
        pi_hydrogen_distance = st.number_input("pi-hydrogen distance", 3.0, 6.0, base.pi_hydrogen_distance, 0.1)
        halogen_distance = st.number_input("Halogen distance", 2.5, 6.0, base.halogen_distance, 0.1)
        halogen_cxa_angle = st.number_input("C-X-A angle", 120.0, 180.0, base.halogen_cxa_angle, 1.0)
        metal_distance = st.number_input("Metal coordination distance", 1.5, 5.0, base.metal_distance, 0.1)
        disulfide_distance = st.number_input("Disulfide distance", 1.8, 3.2, base.disulfide_distance, 0.1)
        include_his_cation = st.checkbox("Treat HIS+ as pi-cation cation site", value=False)
    with tab_layout:
        layout_relax_iterations = st.slider("Layout relaxation iterations", 0, 120, base.layout_relax_iterations, 10)
        layout_rotation_steps = st.slider("Projection rotation steps", 4, 24, base.layout_rotation_steps, 2)
    return InteractionConfig(
        hbond_distance=hbond_distance,
        hbond_angle=base.hbond_angle,
        salt_bridge_distance=salt_bridge_distance,
        vdw_tolerance=vdw_tolerance,
        pi_pi_distance=pi_pi_distance,
        pi_cation_distance=pi_cation_distance,
        pi_hydrogen_distance=pi_hydrogen_distance,
        halogen_distance=halogen_distance,
        halogen_cxa_angle=halogen_cxa_angle,
        halogen_xay_angle=base.halogen_xay_angle,
        metal_distance=metal_distance,
        disulfide_distance=disulfide_distance,
        include_his_cation=include_his_cation,
        sequence_separation=sequence_separation,
        layout_relax_iterations=layout_relax_iterations,
        layout_rotation_steps=layout_rotation_steps,
    )


@st.cache_data(show_spinner="Analyzing RIN...")
def _cached_analysis(
    text: str,
    filename: str,
    file_hash: str,
    config: InteractionConfig,
    layout_mode: str,
    ccd_version: str,
    frame_stride: int,
    max_frames: int | None,
) -> AnalysisResult:
    return analyze_structure_from_text(
        text,
        filename,
        config,
        layout_mode=layout_mode,
        frame_stride=frame_stride,
        max_frames=max_frames,
    )


@st.cache_data(show_spinner="Analyzing MD trajectory with fast distance kernels...")
def _cached_trajectory_analysis(
    topology_bytes: bytes,
    topology_name: str,
    trajectory_bytes: bytes | None,
    trajectory_name: str | None,
    md_hash: str,
    config: InteractionConfig,
    stride: int,
    max_frames: int | None,
) -> AnalysisResult:
    return analyze_trajectory_uploads(
        topology_bytes,
        topology_name,
        trajectory_bytes,
        trajectory_name,
        config,
        stride=stride,
        max_frames=max_frames,
    )


def _render_summary(result: AnalysisResult) -> None:
    node_count = len(result.layout_frame.residues)
    edge_count = len(result.interactions)
    frames = len(result.structure.frames)
    cols = st.columns(4)
    cols[0].metric("Nodes", node_count)
    cols[1].metric("Edges", edge_count)
    cols[2].metric("Frames", frames)
    cols[3].metric("Layout frame", result.layout_frame.index)


def _render_tables(result: AnalysisResult, selected_types: set[str], min_frequency: float) -> None:
    table_view = st.radio("Table", ["Edges", "Nodes"], horizontal=True, label_visibility="collapsed")
    if table_view == "Edges":
        edges = edges_dataframe(result.interactions)
        if not edges.empty:
            edges = edges[(edges["interaction_type"].isin(selected_types)) & (edges["frequency"] >= min_frequency)]
        st.dataframe(edges, height=520, use_container_width=True)
    else:
        st.dataframe(nodes_dataframe(result.layout_frame, result.node_positions), height=520, use_container_width=True)


def _visualization_controls(result: AnalysisResult, selected_types: set[str], min_frequency: float, max_edges: int):
    summary = edge_type_summary(result.layout_frame, result.interactions)
    chains = sorted({residue.chain_id for residue in result.layout_frame.residues})
    totals = {row.interaction_type: int(row.total) for row in summary.itertuples(index=False)}
    type_options = [kind for kind in summary["interaction_type"].tolist() if kind in selected_types]
    default_types = [kind for kind in type_options if totals.get(kind, 0) > 0]
    type_labels = {kind: f"{_interaction_type_label(kind)} ({totals.get(kind, 0)})" for kind in type_options}

    with st.expander("Display controls", expanded=True):
        tab_filters, tab_style, tab_structure = st.tabs(["Filters", "Appearance", "3D & focus"])
        with tab_filters:
            display_types = set(
                st.multiselect(
                    "Visible interaction types",
                    type_options,
                    default=default_types,
                    format_func=lambda kind: type_labels.get(kind, kind),
                )
            )
            f1, f2, f3, f4 = st.columns([1.0, 1.0, 1.35, 1.15])
            show_intra = f1.checkbox("Intra-chain", value=True)
            show_inter = f2.checkbox("Inter-chain", value=True)
            selected_chains = set(f3.multiselect("Chains", chains, default=chains))
            min_freq = f4.slider("Frequency", 0.0, 1.0, min_frequency, 0.05)

        with tab_style:
            c1, c2, c3, c4 = st.columns(4)
            node_color = c1.selectbox("Node color", ["chain", "residue type", "degree"], index=0)
            edge_width = c2.selectbox("Edge width", ["frequency/strength", "constant"], index=0)
            opacity = c3.slider("Edge opacity", 0.1, 1.0, 0.72, 0.05)
            show_labels = c4.checkbox("Node labels", value=False)
            max_display_edges = st.slider("Display edge limit", 100, 30000, max_edges, 100)
            capture_plot_clicks = st.checkbox(
                "Capture plot clicks",
                value=False,
                disabled=plotly_events is None,
                help="Enable only when you need click events; it is slower for dense graphs.",
            )

        with tab_structure:
            c1, c2, c3 = st.columns(3)
            structure_style = c1.selectbox("3D style", ["cartoon", "cartoon + stick", "stick", "sphere"], index=0)
            structure_color = c2.selectbox("3D color", ["spectrum", "chain"], index=0)
            show_surface = c3.checkbox("3D surface", value=False)

        filtered = _filtered_interactions_for_controls(result, display_types, min_freq, selected_chains, show_intra, show_inter)
        ranked_for_focus = _ranked_interactions(filtered, result.structure.is_multimodel, 250)
        edge_options = ["Top interactions"] + [_edge_option_label(edge, result.structure.is_multimodel) for edge in ranked_for_focus]
        selected_edge_label = st.selectbox("Highlight interaction", edge_options, index=0)
        highlighted_edges = [] if selected_edge_label == "Top interactions" else [ranked_for_focus[edge_options.index(selected_edge_label) - 1]]
        st.caption(f"{len(filtered):,} interactions match the current display filters.")

    return {
        "selected_types": display_types,
        "selected_chains": selected_chains,
        "show_intra_chain": show_intra,
        "show_inter_chain": show_inter,
        "min_frequency": min_freq,
        "max_edges": max_display_edges,
        "filtered_count": len(filtered),
        "node_color_mode": node_color,
        "edge_width_mode": edge_width,
        "edge_opacity": opacity,
        "show_node_labels": show_labels,
        "structure_style": structure_style,
        "structure_color": structure_color,
        "show_surface": show_surface,
        "highlighted_edges": highlighted_edges,
        "capture_plot_clicks": capture_plot_clicks,
    }


def _render_ring_style_outputs(
    result: AnalysisResult,
    selected_types: set[str],
    min_frequency: float,
) -> None:
    st.divider()
    st.subheader("RING-style outputs")
    summary = edge_type_summary(result.layout_frame, result.interactions)
    output_view = st.selectbox(
        "Output view",
        ["Edge types", "Conformational Dependent CM", "Probability CM", "Contact table"],
        index=0,
    )
    if output_view == "Edge types":
        st.caption("Counts are grouped like RING: intra-chain and inter-chain by interaction type.")
        st.dataframe(summary, use_container_width=True, hide_index=True)
    elif output_view == "Conformational Dependent CM":
        filtered = _filtered_interactions(result, selected_types, min_frequency)
        st.caption("Rows are aggregate contacts; columns are models. Gray cells are absent contacts.")
        st.plotly_chart(make_conformational_contact_map(filtered, len(result.structure.frames)), use_container_width=True)
        st.download_button(
            "Download conformational contact map TSV",
            conformational_contact_dataframe(filtered, len(result.structure.frames)).to_csv(index=False, sep="\t"),
            "rin_conformational_dependent_cm.tsv",
            "text/tab-separated-values",
        )
    elif output_view == "Probability CM":
        filtered = _filtered_interactions(result, selected_types, min_frequency)
        st.caption("Residue-pair contact probability/frequency matrix.")
        st.plotly_chart(make_probability_contact_map(result.layout_frame, filtered), use_container_width=True)
        st.download_button(
            "Download probability contact map TSV",
            probability_matrix(result.layout_frame, filtered).to_csv(sep="\t"),
            "rin_probability_cm.tsv",
            "text/tab-separated-values",
        )
    elif output_view == "Contact table":
        filtered = _filtered_interactions(result, selected_types, min_frequency)
        st.dataframe(edges_dataframe(filtered), use_container_width=True, height=460)


def _render_downloads(result: AnalysisResult) -> None:
    with st.expander("Export", expanded=False):
        cols = st.columns(3)
        cols[0].download_button("CSV", to_csv(result.interactions), "rin_edges.csv", "text/csv")
        cols[1].download_button("RING 4.0 TSV", to_ring_tsv(result.interactions), "rin_ring4.tsv", "text/tab-separated-values")
        cols[2].download_button("JSON", to_json(result.layout_frame, result.node_positions, result.interactions), "rin.json", "application/json")
        cols = st.columns(3)
        cols[0].download_button("GraphML", to_graphml(result.graph), "rin.graphml", "application/graphml+xml")
        cols[1].download_button("Cytoscape JSON", to_cytoscape_json(result.graph), "rin_cytoscape.json", "application/json")
        cols[2].download_button("SIF", to_sif(result.interactions), "rin.sif", "text/plain")


def _filtered_interactions(result: AnalysisResult, selected_types: set[str], min_frequency: float):
    return [
        edge
        for edge in result.interactions
        if edge.interaction_type in selected_types and edge.frequency >= min_frequency
    ]


def _filtered_interactions_for_controls(
    result: AnalysisResult,
    selected_types: set[str],
    min_frequency: float,
    selected_chains: set[str],
    show_intra: bool,
    show_inter: bool,
):
    residue_by_id = result.layout_frame.residue_map()
    edges = []
    for edge in _filtered_interactions(result, selected_types, min_frequency):
        source = residue_by_id.get(edge.source)
        target = residue_by_id.get(edge.target)
        if source is not None and target is not None:
            if selected_chains and source.chain_id not in selected_chains and target.chain_id not in selected_chains:
                continue
            is_intra = source.chain_id == target.chain_id
            if is_intra and not show_intra:
                continue
            if not is_intra and not show_inter:
                continue
        edges.append(edge)
    return edges


def _edge_option_label(edge, is_multimodel: bool) -> str:
    score = edge.frequency if is_multimodel else edge.strength
    return (
        f"{RING_TYPE_LABELS.get(edge.interaction_type, edge.interaction_type)} | "
        f"{edge.source} -> {edge.target} | {score:.2f}"
    )


def _top_edges_for_viewer(result: AnalysisResult, selected_types: set[str], min_frequency: float):
    edges = _filtered_interactions(result, selected_types, min_frequency)
    return _ranked_interactions(edges, result.structure.is_multimodel, 8)


def _ranked_interactions(edges, is_multimodel: bool, limit: int):
    score = (lambda edge: edge.frequency) if is_multimodel else (lambda edge: edge.strength)
    if len(edges) <= limit:
        return sorted(edges, key=score, reverse=True)
    return nlargest(limit, edges, key=score)


def _ccd_controls() -> str:
    cache = CCDCache()
    status = cache.status()
    if status.exists:
        age = 0.0 if status.age_days is None else status.age_days
        st.caption(f"components.cif.gz: {status.path} ({age:.1f} days old)")
        if status.stale:
            st.warning("CCD cache is older than 7 days.")
    else:
        st.caption("CCD cache is not downloaded. Unknown ligands use degraded coordinate-based perception.")
    if st.button("Refresh CCD cache"):
        with st.spinner("Downloading wwPDB Chemical Component Dictionary..."):
            refreshed = cache.refresh()
        st.success(f"CCD cache refreshed: {refreshed.path}")
        return refreshed.version
    return status.version

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from .config import InteractionConfig
from .models import Frame, Residue


def choose_layout_frame(frames: List[Frame], config: InteractionConfig, mode: str = "medoid") -> Frame:
    if not frames:
        raise ValueError("No frames available.")
    if mode == "first" or len(frames) == 1:
        return frames[0]
    sample = frames
    if len(frames) > config.medoid_sample_limit:
        rng = np.random.default_rng(7)
        indices = sorted(rng.choice(len(frames), size=config.medoid_sample_limit, replace=False).tolist())
        sample = [frames[i] for i in indices]
    ca_sets = [_ca_coordinate_map(frame) for frame in sample]
    keys = set.intersection(*(set(coords) for coords in ca_sets)) if ca_sets else set()
    if len(keys) < 3:
        return frames[0]
    ordered = sorted(keys)
    matrices = [np.array([coords[key] for key in ordered], dtype=float) for coords in ca_sets]
    scores = []
    for i, matrix in enumerate(matrices):
        total = 0.0
        for j, other in enumerate(matrices):
            if i == j:
                continue
            total += _rmsd(matrix, other)
        scores.append(total / max(1, len(matrices) - 1))
    return sample[int(np.argmin(scores))]


def compute_layout(frame: Frame, config: InteractionConfig, edges: List[Tuple[str, str]] | None = None) -> Dict[str, Tuple[float, float]]:
    nodes = [(res, res.representative_coord()) for res in frame.residues]
    nodes = [(res, coord) for res, coord in nodes if coord is not None]
    if not nodes:
        return {}
    coords3 = np.array([coord for _, coord in nodes], dtype=float)
    labels = [res.id for res, _ in nodes]
    coords3_centered = coords3 - coords3.mean(axis=0)
    _, singular_values, vh = np.linalg.svd(coords3_centered, full_matrices=False)
    principal = vh[:3]
    eigen = singular_values**2
    if principal.shape[0] < 3:
        principal = np.eye(3)
        eigen = np.array([1.0, 1.0, 1.0])

    globular = eigen[0] / max(eigen[2], 1e-9) < config.globular_lambda_ratio
    candidates = _projection_candidates(coords3_centered, principal, config.layout_rotation_steps)
    if globular:
        candidates.append(_contact_map_like(frame, labels))
    best = max(candidates, key=lambda xy: _projection_score(xy, frame, labels, edges or []))
    canonical = _canonicalize(best, frame, labels)
    relaxed = _relax(canonical, config.layout_relax_iterations)
    return {label: (float(x), float(y)) for label, (x, y) in zip(labels, relaxed)}


def _ca_coordinate_map(frame: Frame) -> Dict[str, np.ndarray]:
    coords = {}
    for res in frame.residues:
        atom = res.atom("CA")
        if atom is not None:
            coords[res.id] = atom.coord
    return coords


def _rmsd(a: np.ndarray, b: np.ndarray) -> float:
    ac = a - a.mean(axis=0)
    bc = b - b.mean(axis=0)
    return float(np.sqrt(np.mean(np.sum((ac - bc) ** 2, axis=1))))


def _projection_candidates(coords3: np.ndarray, pc: np.ndarray, steps: int) -> List[np.ndarray]:
    candidates: List[np.ndarray] = []
    pairs = [(0, 1), (0, 2), (1, 2)]
    for i, j in pairs:
        xy = np.column_stack((coords3 @ pc[i], coords3 @ pc[j]))
        candidates.append(_normalize_xy(xy))
    axis = pc[0]
    for theta in np.linspace(0, 2 * np.pi, max(4, steps), endpoint=False):
        rot = _rotation_about_axis(axis, theta)
        rotated = coords3 @ rot.T
        xy = np.column_stack((rotated @ pc[1], rotated @ pc[2]))
        candidates.append(_normalize_xy(xy))
    return candidates


def _rotation_about_axis(axis: np.ndarray, theta: float) -> np.ndarray:
    axis = axis / max(np.linalg.norm(axis), 1e-12)
    x, y, z = axis
    c = np.cos(theta)
    s = np.sin(theta)
    c1 = 1 - c
    return np.array(
        [
            [c + x * x * c1, x * y * c1 - z * s, x * z * c1 + y * s],
            [y * x * c1 + z * s, c + y * y * c1, y * z * c1 - x * s],
            [z * x * c1 - y * s, z * y * c1 + x * s, c + z * z * c1],
        ]
    )


def _normalize_xy(xy: np.ndarray) -> np.ndarray:
    xy = xy - xy.mean(axis=0)
    scale = np.percentile(np.linalg.norm(xy, axis=1), 95)
    if scale <= 0:
        scale = 1.0
    return xy / scale


def _projection_score(xy: np.ndarray, frame: Frame, labels: List[str], edges: List[Tuple[str, str]]) -> float:
    label_to_idx = {label: i for i, label in enumerate(labels)}
    overlap = _overlap_score(xy)
    continuity = _backbone_continuity_score(xy, frame, label_to_idx)
    spread = _spread_score(xy)
    edge = _edge_density_score(xy, edges, label_to_idx)
    return 0.45 * overlap + 0.25 * continuity + 0.15 * spread + 0.15 * edge


def _overlap_score(xy: np.ndarray) -> float:
    if len(xy) < 2:
        return 1.0
    dists = np.sqrt(np.sum((xy[:, None, :] - xy[None, :, :]) ** 2, axis=-1))
    dists += np.eye(len(xy)) * 999.0
    penalty = float(np.mean(np.clip(0.08 - dists.min(axis=1), 0, 0.08) / 0.08))
    return 1.0 - penalty


def _backbone_continuity_score(xy: np.ndarray, frame: Frame, label_to_idx: Dict[str, int]) -> float:
    lengths = []
    by_chain: Dict[str, List[Residue]] = {}
    for res in frame.residues:
        by_chain.setdefault(res.chain_id, []).append(res)
    for residues in by_chain.values():
        residues = sorted(residues, key=lambda res: res.seq_id)
        for a, b in zip(residues, residues[1:]):
            if a.id in label_to_idx and b.id in label_to_idx:
                lengths.append(float(np.linalg.norm(xy[label_to_idx[a.id]] - xy[label_to_idx[b.id]])))
    if not lengths:
        return 1.0
    return 1.0 / (1.0 + float(np.std(lengths)))


def _spread_score(xy: np.ndarray) -> float:
    cov = np.cov(xy.T)
    det = float(np.linalg.det(cov)) if cov.shape == (2, 2) else 0.0
    return min(1.0, max(0.0, det))


def _edge_density_score(xy: np.ndarray, edges: List[Tuple[str, str]], label_to_idx: Dict[str, int]) -> float:
    if not edges:
        return 1.0
    lengths = []
    for a, b in edges[:2000]:
        if a in label_to_idx and b in label_to_idx:
            lengths.append(float(np.linalg.norm(xy[label_to_idx[a]] - xy[label_to_idx[b]])))
    if not lengths:
        return 1.0
    return 1.0 / (1.0 + float(np.mean(lengths)))


def _canonicalize(xy: np.ndarray, frame: Frame, labels: List[str]) -> np.ndarray:
    xy = xy.copy()
    label_to_idx = {label: i for i, label in enumerate(labels)}
    chains: Dict[str, List[Residue]] = {}
    for res in frame.residues:
        if res.id in label_to_idx:
            chains.setdefault(res.chain_id, []).append(res)
    if not chains:
        return xy
    longest = max(chains.values(), key=len)
    longest = sorted(longest, key=lambda res: res.seq_id)
    n_idx = label_to_idx[longest[0].id]
    c_idx = label_to_idx[longest[-1].id]
    if xy[n_idx, 0] > xy[c_idx, 0]:
        xy[:, 0] *= -1
    if xy[n_idx, 1] < xy[c_idx, 1]:
        xy[:, 1] *= -1
    if np.linalg.norm(xy[n_idx] - xy[c_idx]) < 0.2:
        sidechain_y = []
        for res in frame.residues:
            rep = res.representative_coord()
            if rep is None or res.id not in label_to_idx:
                continue
            for atom in res.heavy_atoms():
                if atom.name.strip() not in {"N", "CA", "C", "O"}:
                    sidechain_y.append(xy[label_to_idx[res.id], 1])
        if sidechain_y and float(np.mean(sidechain_y)) < 0:
            xy[:, 1] *= -1
    return xy


def _relax(xy: np.ndarray, iterations: int) -> np.ndarray:
    pos = xy.copy()
    anchor = xy.copy()
    for _ in range(max(0, iterations)):
        disp = np.zeros_like(pos)
        delta = pos[:, None, :] - pos[None, :, :]
        dist2 = np.sum(delta**2, axis=-1) + np.eye(len(pos))
        close = dist2 < 0.012
        for i in range(len(pos)):
            vectors = delta[i][close[i]]
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            if len(vectors):
                disp[i] += np.sum(vectors / np.maximum(norms, 1e-6), axis=0) * 0.004
        disp += (anchor - pos) * 0.015
        pos += disp
    return pos


def _contact_map_like(frame: Frame, labels: List[str]) -> np.ndarray:
    positions = []
    order = {res.id: i for i, res in enumerate(sorted(frame.residues, key=lambda res: (res.chain_id, res.seq_id)))}
    for label in labels:
        idx = order.get(label, len(positions))
        positions.append([idx / max(1, len(labels) - 1), 0.15 * np.sin(idx / 5)])
    return _normalize_xy(np.array(positions, dtype=float))


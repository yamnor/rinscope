from __future__ import annotations

from collections import defaultdict
from typing import Dict, Iterable, List, Tuple

from .models import AggregatedInteraction, Interaction, Structure


def aggregate_interactions(structure: Structure, frame_interactions: List[List[Interaction]]) -> List[AggregatedInteraction]:
    grouped: Dict[Tuple[str, str, str], List[Interaction]] = defaultdict(list)
    for interactions in frame_interactions:
        for interaction in interactions:
            grouped[interaction.key].append(interaction)

    residue_maps = [frame.residue_map() for frame in structure.frames]
    aggregated: List[AggregatedInteraction] = []
    for key, interactions in grouped.items():
        by_frame = {interaction.frame_index: interaction for interaction in interactions}
        frames_present = sorted(by_frame)
        best = sorted(interactions, key=lambda item: (item.distance, -item.strength))[0]
        valid_frames = sum(1 for residue_map in residue_maps if best.source in residue_map and best.target in residue_map)
        frequency = len(frames_present) / valid_frames if valid_frames else 0.0
        aggregated.append(
            AggregatedInteraction(
                source=best.source,
                target=best.target,
                interaction_type=best.interaction_type,
                representative_distance=best.distance,
                representative_atom1=best.atom1,
                representative_atom2=best.atom2,
                strength=best.strength,
                present_frames=len(frames_present),
                valid_frames=valid_frames,
                frequency=frequency,
                max_consecutive_frames=_max_consecutive(frames_present),
                first_seen_frame=frames_present[0] if frames_present else None,
                last_seen_frame=frames_present[-1] if frames_present else None,
                all_candidates=[
                    {
                        "frame": interaction.frame_index,
                        "distance": interaction.distance,
                        "atom1": interaction.atom1,
                        "atom2": interaction.atom2,
                        "strength": interaction.strength,
                        "subtype": interaction.subtype,
                        **interaction.metadata,
                    }
                    for interaction in interactions
                ],
            )
        )
    return sorted(aggregated, key=lambda item: (item.source, item.target, item.interaction_type))


def _max_consecutive(frames: List[int]) -> int:
    if not frames:
        return 0
    best = current = 1
    for prev, cur in zip(frames, frames[1:]):
        if cur == prev + 1:
            current += 1
        else:
            best = max(best, current)
            current = 1
    return max(best, current)

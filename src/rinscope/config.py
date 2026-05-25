from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Set


INTERACTION_TYPES = (
    "hbond",
    "vdw",
    "salt_bridge",
    "disulfide",
    "pi_pi",
    "pi_cation",
    "pi_hydrogen",
    "halogen",
    "metal",
)


@dataclass(frozen=True)
class InteractionConfig:
    hbond_distance: float = 3.3
    hbond_angle: float = 120.0
    hbond_proxy_angle: float = 97.0
    salt_bridge_distance: float = 4.0
    vdw_tolerance: float = 0.15
    pi_pi_distance: float = 6.5
    pi_cation_distance: float = 4.85
    pi_hydrogen_distance: float = 3.5
    halogen_distance: float = 4.0
    halogen_cxa_angle: float = 155.0
    halogen_xay_angle: float = 90.0
    metal_distance: float = 3.0
    disulfide_distance: float = 2.5
    include_his_cation: bool = False
    sequence_separation: int = 3
    enabled_types: Set[str] = field(default_factory=lambda: set(INTERACTION_TYPES))
    layout_relax_iterations: int = 50
    layout_rotation_steps: int = 12
    globular_lambda_ratio: float = 1.4
    medoid_sample_limit: int = 200

    def thresholds(self) -> Dict[str, float]:
        return {
            "hbond": self.hbond_distance,
            "salt_bridge": self.salt_bridge_distance,
            "vdw": self.vdw_tolerance,
            "disulfide": self.disulfide_distance,
            "pi_pi": self.pi_pi_distance,
            "pi_cation": self.pi_cation_distance,
            "pi_hydrogen": self.pi_hydrogen_distance,
            "halogen": self.halogen_distance,
            "metal": self.metal_distance,
        }


RING_LIKE_CONFIG = InteractionConfig()

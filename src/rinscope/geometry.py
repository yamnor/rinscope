from __future__ import annotations

import math
from typing import Optional

import numpy as np


def distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def angle_degrees(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> Optional[float]:
    v1 = a - b
    v2 = c - b
    n1 = np.linalg.norm(v1)
    n2 = np.linalg.norm(v2)
    if n1 == 0 or n2 == 0:
        return None
    cosang = float(np.dot(v1, v2) / (n1 * n2))
    cosang = max(-1.0, min(1.0, cosang))
    return math.degrees(math.acos(cosang))


def clip01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def distance_strength(distance_value: float, threshold: float) -> float:
    if threshold <= 0:
        return 0.0
    return clip01(1.0 - distance_value / threshold)


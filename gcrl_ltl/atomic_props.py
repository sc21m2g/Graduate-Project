"""Atomic proposition definitions and one-hot goal vectors."""

from __future__ import annotations

import numpy as np
from typing import Dict, List


DRIVING_AP_NAMES: List[str] = [
    "destination_reached",
    "safe_distance",
    "too_close",
    "collision",
    "at_speed_limit",
    "lane_center",
    "obstacle_ahead",
    "left_lane_clear",
    "right_lane_clear",
]


AP_ALIASES: Dict[str, str] = {
    "destination": "destination_reached",
    "d": "destination_reached",
    "safe": "safe_distance",
    "too_close": "too_close",
    "collision": "collision",
    "at_speed_limit": "at_speed_limit",
    "lane_center": "lane_center",
    "obstacle_ahead": "obstacle_ahead",
    "left_lane_clear": "left_lane_clear",
    "right_lane_clear": "right_lane_clear",
}


def normalize_ap(name: str) -> str:
    n = (name or "").strip().lower().replace(" ", "_")
    return AP_ALIASES.get(n, n)


def ap_index(name: str) -> int:
    canon = normalize_ap(name)
    if canon not in DRIVING_AP_NAMES:
        raise KeyError(f"Unknown AP {name!r} (canonical {canon!r})")
    return DRIVING_AP_NAMES.index(canon)


def goal_vector_for_ap(name: str) -> np.ndarray:
    vec = np.zeros(len(DRIVING_AP_NAMES), dtype=np.float32)
    vec[ap_index(name)] = 1.0
    return vec


def goal_vectors_dict() -> Dict[str, np.ndarray]:
    return {ap: goal_vector_for_ap(ap) for ap in DRIVING_AP_NAMES}

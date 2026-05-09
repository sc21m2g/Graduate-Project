"""Compute LTL atomic proposition labels from simulator state."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, FrozenSet, Optional, Set

if TYPE_CHECKING:
    pass

def waypoint_destination_reached(
    px: float,
    py: float,
    gx: float,
    gy: float,
    *,
    simulator_type: str = "highway",
    longitudinal_m: float = 2.0,
    lateral_max_m: float = 5.0,
    euclidean_radius_m: float = 2.0,
    speed_ms: float = 0.0,
    discrete_time_margin_s: float = 1.0,
    longitudinal_cap_m: float = 40.0,
    use_discrete_margin: bool = True,
) -> bool:
    """Check destination reachability with highway-friendly longitudinal tolerance."""
    if simulator_type == "highway":
        v = max(0.0, float(speed_ms))
        if use_discrete_margin:
            half = max(float(longitudinal_m), v * float(discrete_time_margin_s))
            half = min(half, float(longitudinal_cap_m))
        else:
            half = float(longitudinal_m)
        return abs(px - gx) <= half and abs(py - gy) <= float(lateral_max_m)
    d = ((px - gx) ** 2 + (py - gy) ** 2) ** 0.5
    return d < float(euclidean_radius_m)

def compute_driving_labels(
    simulator: Any,
    *,
    goal_position: Optional[tuple],
    vehicle_state: Dict[str, float],
    task_mode: str = "waypoint",
    safe_distance_band_m: tuple = (15.0, 30.0),
    too_close_m: float = 10.0,
    destination_radius_m: float = 2.0,
    destination_lateral_max_m: float = 5.0,
    destination_discrete_margin_s: float = 1.0,
    destination_longitudinal_cap_m: float = 40.0,
    simulator_type: str = "highway",
    speed_limit_margin_kmh: float = 5.0,
    lane_center_max_m: float = 0.5,
) -> FrozenSet[str]:
    """Build the current set of LTL atomic propositions."""
    labels: Set[str] = set()

    # Destination uses a wider longitudinal window to handle discrete simulation steps.
    if goal_position is not None:
        px = float(vehicle_state.get("x", 0.0))
        py = float(vehicle_state.get("y", 0.0))
        gx, gy = float(goal_position[0]), float(goal_position[1])
        spd0 = float(vehicle_state.get("speed", 0.0))
        if waypoint_destination_reached(
            px,
            py,
            gx,
            gy,
            simulator_type=simulator_type,
            longitudinal_m=destination_radius_m,
            lateral_max_m=destination_lateral_max_m,
            euclidean_radius_m=destination_radius_m,
            speed_ms=spd0,
            discrete_time_margin_s=destination_discrete_margin_s,
            longitudinal_cap_m=destination_longitudinal_cap_m,
            use_discrete_margin=True,
        ):
            labels.add("destination_reached")

    if hasattr(simulator, "has_collision") and simulator.has_collision():
        labels.add("collision")

    # Follow-task labels are based only on the lead vehicle in the same lane.
    lead = None
    if hasattr(simulator, "get_lead_vehicle_info"):
        lead = simulator.get_lead_vehicle_info()
    if lead is not None and lead.get("same_lane", True):
        d = float(lead.get("distance", float("inf")))
        lo, hi = safe_distance_band_m
        if lo <= d <= hi:
            labels.add("safe_distance")
        if d < too_close_m:
            labels.add("too_close")

    spd = float(vehicle_state.get("speed", 0.0))
    lim = None
    if hasattr(simulator, "get_speed_limit"):
        lim = simulator.get_speed_limit()
    if lim is not None:
        if lim > 50.0:
            lim_ms = float(lim) / 3.6
        else:
            lim_ms = float(lim)
        margin_ms = speed_limit_margin_kmh / 3.6
        if abs(spd - lim_ms) <= margin_ms:
            labels.add("at_speed_limit")

    lat = None
    if hasattr(simulator, "get_lane_lateral_offset_m"):
        try:
            lat = simulator.get_lane_lateral_offset_m()
        except Exception:
            lat = None
    if lat is not None and lat <= lane_center_max_m:
        labels.add("lane_center")

    if hasattr(simulator, "has_static_obstacle_ahead") and simulator.has_static_obstacle_ahead():
        labels.add("obstacle_ahead")
    if hasattr(simulator, "adjacent_lane_clear"):
        try:
            if simulator.adjacent_lane_clear(-1):
                labels.add("left_lane_clear")
            if simulator.adjacent_lane_clear(+1):
                labels.add("right_lane_clear")
        except Exception:
            pass

    return frozenset(labels)

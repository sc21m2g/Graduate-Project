"""Goal-vector helpers for driving propositions and GCRL labels."""

import numpy as np
from typing import Dict

def get_driving_proposition_vector() -> Dict[str, np.ndarray]:
    """Return one-hot vectors for the legacy proposition set."""
    propositions = [
        'destination',
        'intersection',
        'parking',
        'highway',
        'city',
        'collision',
        'red_light',
        'speed_limit',
        'lane_change',
        'overtake',
        'safe_distance',
        'too_close',
    ]
    

    prop_vector = {}
    for i, prop in enumerate(propositions):
        vec = np.zeros(len(propositions), dtype=np.float32)
        vec[i] = 1.0
        prop_vector[prop] = vec
    
    return prop_vector

def get_driving_goal_representation() -> Dict[str, np.ndarray]:
    return get_driving_proposition_vector()

def get_gcrl_goal_representation() -> Dict[str, np.ndarray]:
    """Return one-hot vectors for the GCRL atomic propositions."""
    from gcrl_ltl.atomic_props import goal_vectors_dict

    return goal_vectors_dict()

def get_gcrl_waypoint_goal_representation() -> Dict[str, np.ndarray]:
    """Return the single waypoint goal used by the GCRL waypoint setting."""
    from gcrl_ltl.atomic_props import goal_vector_for_ap

    return {"destination_reached": goal_vector_for_ap("destination_reached")}


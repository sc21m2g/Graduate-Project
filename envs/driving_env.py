"""Gym-compatible autonomous driving environment facade."""

try:
    import gymnasium as gym
    from gymnasium.spaces import Box, Dict, Discrete
except ImportError:
    import gym
    from gym.spaces import Box, Dict, Discrete
import numpy as np
from typing import List, Dict, Tuple, Optional
import enum

class DrivingProposition(enum.Enum):
    """Legacy proposition names exposed by the driving environment."""
    DESTINATION = "destination"
    INTERSECTION = "intersection"
    PARKING = "parking"
    HIGHWAY = "highway"
    CITY = "city"
    COLLISION = "collision"
    RED_LIGHT = "red_light"
    SPEED_LIMIT = "speed_limit"
    LANE_CHANGE = "lane_change"
    OVERTAKE = "overtake"

    SAFE_DISTANCE = "safe_distance"
    TOO_CLOSE = "too_close"
    
    def __str__(self):
        return self.value
    
    def __repr__(self):
        return self.value

class AutonomousDrivingEnv(gym.Env):
    """Common Gym facade over highway-env or CARLA simulators."""
    
    def __init__(
        self,
        simulator_type: str = "highway",
        max_steps: int = 1000,
        goal_threshold: float = 20.0,
        goal_distance_ahead: float = 50.0,
        config: Optional[Dict] = None
    ):
        super().__init__()
        
        self.simulator_type = simulator_type
        self.max_steps = max_steps
        self.goal_threshold = goal_threshold
        self.goal_distance_ahead = goal_distance_ahead
        self.current_step = 0
        

        # Policies consume a fixed 20-dimensional state vector.
        self.observation_space = Box(
            low=-np.inf, 
            high=np.inf, 
            shape=(20,),
            dtype=np.float32
        )
        

        # Actions map to left, forward, right, accelerate, coast, and brake.
        self.action_space = Discrete(6)
        

        self.vehicle_state = None
        self.goal_position = None
        self.propositions_active = set()
        self.ltl_ap_labels: frozenset = frozenset()
        

        _config = dict(config) if config else {}
        _config.setdefault('goal_distance', goal_distance_ahead)

        self._ltl_dest_radius_m = float(_config.get('ltl_destination_radius_m', 2.0))
        self._ltl_safe_band = (
            float(_config.get('ltl_safe_distance_min_m', 15.0)),
            float(_config.get('ltl_safe_distance_max_m', 30.0)),
        )
        self._ltl_too_close_m = float(_config.get('ltl_too_close_m', 10.0))
        self._ltl_speed_margin_kmh = float(_config.get('ltl_speed_margin_kmh', 5.0))
        self._ltl_lane_center_m = float(_config.get('ltl_lane_center_max_m', 0.5))
        self.task_mode = _config.get('task_mode', 'waypoint')

        _default_safe_min = 15.0 if _config.get('task_mode') == 'follow' else 5.0
        self.safe_distance_min = float(_config.get('safe_distance_min', _default_safe_min))
        self.safe_distance_max = float(_config.get('safe_distance_max', 50.0))

        self._waypoint_dest_lateral_max_m = float(_config.get('waypoint_dest_lateral_max_m', 5.0))
        self._waypoint_dest_discrete_margin_s = float(_config.get('waypoint_dest_discrete_margin_s', 1.0))
        self._waypoint_dest_long_cap_m = float(_config.get('waypoint_dest_long_cap_m', 40.0))

        if 'goal_threshold' in _config:
            self.goal_threshold = float(_config['goal_threshold'])
        self._init_simulator(_config)
    
    def _init_simulator(self, config: Optional[Dict]):
        if self.simulator_type == "highway":
            from .highway_wrapper import HighwayWrapper
            self.simulator = HighwayWrapper(config)
        elif self.simulator_type == "carla":
            from .carla_wrapper import CarlaWrapper
            try:
                self.simulator = CarlaWrapper(config)
            except RuntimeError as e:

                print("\n" + "="*60)
                print("CARLA初始化失败！")
                print("="*60)
                print("\n建议：")
                print("1. 使用Highway-Env（推荐新手）：")
                print("   python train_primitives.py --simulator highway")
                print("\n2. 如果要使用CARLA，请先启动CARLA服务器")
                print("="*60 + "\n")
                raise
        else:
            raise ValueError(f"Unsupported simulator: {self.simulator_type}")
    
    def reset(self, seed=None, options=None):

        if seed is not None:
            np.random.seed(seed)
        
        self.current_step = 0
        self.propositions_active = set()
        

        self.vehicle_state = self.simulator.reset(seed=seed, options=options)
        self.goal_position = self.simulator.get_goal_position()
        self._update_propositions()
        self._refresh_lt_ap_labels()
        
        obs = self._get_observation()
        info = {
            'propositions': list(self.propositions_active),
            'ltl_ap': sorted(self.ltl_ap_labels),
            'vehicle_state': self.vehicle_state
        }
        
        return obs, info
    
    def step(self, action):

        simulator_action = self._action_to_simulator(action)
        

        self.vehicle_state = self.simulator.step(simulator_action)
        self.current_step += 1
        

        self._update_propositions()
        self._refresh_lt_ap_labels()
        

        reward = self._compute_reward()
        

        done = self._is_done()
        

        info = {
            'propositions': list(self.propositions_active),
            'ltl_ap': sorted(self.ltl_ap_labels),
            'step': self.current_step,
            'vehicle_state': self.vehicle_state
        }
        

        terminated = done
        truncated = False
        
        return self._get_observation(), reward, terminated, truncated, info
    
    def _get_observation(self) -> np.ndarray:
        """Pack simulator state into the fixed-size policy observation."""

        obs = np.array([
            self.vehicle_state.get('x', 0.0),
            self.vehicle_state.get('y', 0.0),
            self.vehicle_state.get('vx', 0.0),
            self.vehicle_state.get('vy', 0.0),
            self.vehicle_state.get('heading', 0.0),
            self.vehicle_state.get('speed', 0.0),

        ], dtype=np.float32)
        

        if len(obs) < self.observation_space.shape[0]:
            obs = np.pad(obs, (0, self.observation_space.shape[0] - len(obs)))
        
        return obs[:self.observation_space.shape[0]]
    
    def _action_to_simulator(self, action):
        """Convert a discrete high-level action into simulator controls."""

        if isinstance(action, (np.ndarray, np.generic)):
            action = int(action.item() if action.size == 1 else action[0])
        elif hasattr(action, 'item'):
            action = int(action.item())
        else:
            action = int(action)
        
        action_map = {
            0: {'steer': -0.5, 'throttle': 0.5, 'brake': 0.0},
            1: {'steer': 0.0, 'throttle': 0.5, 'brake': 0.0},
            2: {'steer': 0.5, 'throttle': 0.5, 'brake': 0.0},
            3: {'steer': 0.0, 'throttle': 1.0, 'brake': 0.0},
            4: {'steer': 0.0, 'throttle': 0.0, 'brake': 0.0},
            5: {'steer': 0.0, 'throttle': 0.0, 'brake': 1.0},
        }
        return action_map.get(action, action_map[1])
    
    def _refresh_lt_ap_labels(self):
        """Refresh LTL labels from the latest simulator state."""
        try:
            from gcrl_ltl.labels import compute_driving_labels

            self.ltl_ap_labels = compute_driving_labels(
                self.simulator,
                goal_position=self.goal_position,
                vehicle_state=self.vehicle_state or {},
                task_mode=self.task_mode,
                safe_distance_band_m=self._ltl_safe_band,
                too_close_m=self._ltl_too_close_m,
                destination_radius_m=self._ltl_dest_radius_m,
                destination_lateral_max_m=self._waypoint_dest_lateral_max_m,
                destination_discrete_margin_s=self._waypoint_dest_discrete_margin_s,
                destination_longitudinal_cap_m=self._waypoint_dest_long_cap_m,
                simulator_type=self.simulator_type,
                speed_limit_margin_kmh=self._ltl_speed_margin_kmh,
                lane_center_max_m=self._ltl_lane_center_m,
            )
        except Exception as e:
            if not getattr(self, "_ltl_label_error_logged", False):
                import warnings

                warnings.warn(
                    f"compute_driving_labels 失败，本步 ltl_ap 为空（请检查依赖/仿真器接口）: {e}",
                    RuntimeWarning,
                    stacklevel=2,
                )
                self._ltl_label_error_logged = True
            self.ltl_ap_labels = frozenset()

    def _update_propositions(self):
        self.propositions_active = set()
        

        if self._check_destination():
            self.propositions_active.add(DrivingProposition.DESTINATION.value)
        
        if self._check_intersection():
            self.propositions_active.add(DrivingProposition.INTERSECTION.value)
        
        if self._check_parking():
            self.propositions_active.add(DrivingProposition.PARKING.value)
        
        if self._check_highway():
            self.propositions_active.add(DrivingProposition.HIGHWAY.value)
        
        if self._check_city():
            self.propositions_active.add(DrivingProposition.CITY.value)
        
        if self._check_collision():
            self.propositions_active.add(DrivingProposition.COLLISION.value)
        
        if self._check_red_light():
            self.propositions_active.add(DrivingProposition.RED_LIGHT.value)
        
        if self._check_speed_limit():
            self.propositions_active.add(DrivingProposition.SPEED_LIMIT.value)
        
        if self._check_lane_change():
            self.propositions_active.add(DrivingProposition.LANE_CHANGE.value)
        
        if self._check_overtake():
            self.propositions_active.add(DrivingProposition.OVERTAKE.value)

        if self.task_mode == 'follow':
            lead = self._get_lead_vehicle_info()
            if lead is not None:
                d = lead.get('distance', np.inf)
                if d < self.safe_distance_min:
                    self.propositions_active.add(DrivingProposition.TOO_CLOSE.value)
                elif self.safe_distance_min <= d <= self.safe_distance_max:
                    self.propositions_active.add(DrivingProposition.SAFE_DISTANCE.value)
    
    def _check_destination(self) -> bool:
        if self.goal_position is None:
            return False
        from gcrl_ltl.labels import waypoint_destination_reached

        pos = (self.vehicle_state.get('x', 0), self.vehicle_state.get('y', 0))
        goal = (self.goal_position[0], self.goal_position[1])
        spd = float(self.vehicle_state.get("speed", 0.0))
        return waypoint_destination_reached(
            float(pos[0]),
            float(pos[1]),
            float(goal[0]),
            float(goal[1]),
            simulator_type=self.simulator_type,
            longitudinal_m=self.goal_threshold,
            lateral_max_m=self._waypoint_dest_lateral_max_m,
            euclidean_radius_m=self.goal_threshold,
            speed_ms=spd,
            discrete_time_margin_s=self._waypoint_dest_discrete_margin_s,
            longitudinal_cap_m=self._waypoint_dest_long_cap_m,
            use_discrete_margin=False,
        )

    def _check_destination_ltl_relaxed(self) -> bool:
        if self.goal_position is None:
            return False
        from gcrl_ltl.labels import waypoint_destination_reached

        pos = (self.vehicle_state.get("x", 0), self.vehicle_state.get("y", 0))
        goal = (self.goal_position[0], self.goal_position[1])
        spd = float(self.vehicle_state.get("speed", 0.0))
        rd = float(self._ltl_dest_radius_m)
        return waypoint_destination_reached(
            float(pos[0]),
            float(pos[1]),
            float(goal[0]),
            float(goal[1]),
            simulator_type=self.simulator_type,
            longitudinal_m=rd,
            lateral_max_m=self._waypoint_dest_lateral_max_m,
            euclidean_radius_m=rd,
            speed_ms=spd,
            discrete_time_margin_s=self._waypoint_dest_discrete_margin_s,
            longitudinal_cap_m=self._waypoint_dest_long_cap_m,
            use_discrete_margin=True,
        )
    
    def _check_intersection(self) -> bool:

        return self.simulator.is_in_intersection()
    
    def _check_parking(self) -> bool:
        return self.simulator.is_in_parking()
    
    def _check_highway(self) -> bool:
        return self.simulator.is_on_highway()
    
    def _check_city(self) -> bool:
        return self.simulator.is_in_city()
    
    def _check_collision(self) -> bool:
        return self.simulator.has_collision()
    
    def _check_red_light(self) -> bool:
        return self.simulator.violated_red_light()
    
    def _check_speed_limit(self) -> bool:
        speed = self.vehicle_state.get('speed', 0.0)
        speed_limit = self.simulator.get_speed_limit()
        if speed_limit is None:
            return False

        if speed_limit > 50:
            speed_limit = speed_limit / 3.6
        return speed > speed_limit
    
    def _check_lane_change(self) -> bool:
        return self.simulator.did_lane_change()
    
    def _check_overtake(self) -> bool:
        return self.simulator.did_overtake()

    def _get_lead_vehicle_info(self) -> Optional[Dict]:
        if hasattr(self.simulator, 'get_lead_vehicle_info'):
            return self.simulator.get_lead_vehicle_info()
        return None
    
    def _compute_reward(self) -> float:

        collision_penalty = (-100.0 if self.task_mode == 'follow' else -5.0) if DrivingProposition.COLLISION.value in self.propositions_active else 0.0

        if self.task_mode == 'follow':
            lead = self._get_lead_vehicle_info()
            if lead is None:
                return 0.0 + collision_penalty
            if DrivingProposition.TOO_CLOSE.value in self.propositions_active:

                return -1.5 + collision_penalty
            if DrivingProposition.SAFE_DISTANCE.value in self.propositions_active:
                return 0.2 + collision_penalty

            d = float(lead.get('distance', 0))
            if d > self.safe_distance_max:
                return -0.08 + collision_penalty
            return 0.0 + collision_penalty

        if DrivingProposition.DESTINATION.value in self.propositions_active:
            return 10.0 + collision_penalty
        if self.goal_position is not None:
            pos = (self.vehicle_state.get('x', 0), self.vehicle_state.get('y', 0))
            goal = (self.goal_position[0], self.goal_position[1])
            distance = np.sqrt((pos[0] - goal[0])**2 + (pos[1] - goal[1])**2)
            max_distance = 500.0
            distance_reward = max(0, 1.0 - (distance / max_distance)) if max_distance > 0 else 0.0
            return distance_reward * 1.0 + collision_penalty
        return 0.0 + collision_penalty
    
    def _is_done(self) -> bool:

        if self.current_step >= self.max_steps:
            return True
        

        if DrivingProposition.COLLISION.value in self.propositions_active:
            return True
        

        if self.task_mode != 'follow' and DrivingProposition.DESTINATION.value in self.propositions_active:
            return True
        
        return False
    
    def get_propositions(self) -> List[str]:
        return [prop.value for prop in DrivingProposition]
    
    def get_events(self):

        props_list = list(self.propositions_active)

        if len(props_list) == 1:
            return props_list[0]
        elif len(props_list) > 1:
            return props_list
        else:
            return []
    
    def obs(self) -> np.ndarray:
        return self._get_observation()
    
    def render(self, mode='human'):
        return self.simulator.render(mode)
    
    def close(self):
        if hasattr(self, 'simulator'):
            self.simulator.close()


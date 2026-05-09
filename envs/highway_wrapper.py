"""Adapter between highway-env and the project driving API."""

import numpy as np
from typing import Dict, Optional, Tuple
try:
    import gymnasium as gym
except ImportError:
    import gym

class HighwayWrapper:
    """Expose highway-env through the project simulator interface."""
    
    def __init__(self, config: Optional[Dict] = None):
        try:

            import highway_env

            try:
                import gymnasium as gym
            except ImportError:
                import gym
        except ImportError:
            raise ImportError(
                "highway-env not installed. Install with: pip install highway-env"
            )
        

        render_mode = (config or {}).get('render_mode')
        make_kwargs = {}
        if render_mode is not None and hasattr(gym, 'Env'):
            try:
                make_kwargs['render_mode'] = render_mode
            except Exception:
                pass
        try:

            try:
                self.env = gym.make('highway-fast-v0', **make_kwargs)
            except (gym.error.NameNotFound, AttributeError, TypeError):
                self.env = gym.make('highway-v0', **make_kwargs)
        except (gym.error.NameNotFound, TypeError):

            try:
                self.env = gym.make('highway-fast-v0')
            except gym.error.NameNotFound:
                try:
                    self.env = gym.make('highway-v1')
                except gym.error.NameNotFound:

                    try:
                        if hasattr(gym.registry, 'keys'):

                            all_env_ids = list(gym.registry.keys())
                        elif hasattr(gym.registry, 'env_specs'):

                            all_env_ids = list(gym.registry.env_specs.keys())
                        else:
                            all_env_ids = list(gym.registry)
                    except Exception:
                        all_env_ids = []
                    
                    available_envs = [env_id for env_id in all_env_ids if 'highway' in env_id.lower()]
                    if available_envs:
                        print(f"Available highway environments: {available_envs}")
                        self.env = gym.make(available_envs[0])
                    else:
                        raise gym.error.NameNotFound(
                            f"Highway environment not found. Available environments: {all_env_ids[:10]}"
                        )
        

        cfg = config or {}
        highway_config = {}
        if cfg.get('task_mode') == 'follow' or cfg.get('vehicles_count') is not None:
            highway_config['vehicles_count'] = int(cfg.get('vehicles_count', 20))
        for k in ('vehicles_density', 'duration', 'policy_frequency', 'lanes_count', 'observation'):
            if k in cfg:
                highway_config[k] = cfg[k]
        # Apply only options supported by the active highway-env version.
        if highway_config:
            try:
                if hasattr(self.env, 'configure'):
                    self.env.configure(highway_config)
                elif hasattr(self.env, 'unwrapped') and hasattr(self.env.unwrapped, 'configure'):
                    self.env.unwrapped.configure(highway_config)
            except Exception:
                pass
        

        reset_result = self.env.reset()
        if isinstance(reset_result, tuple):
            obs, info = reset_result
        else:
            obs = reset_result
        

        self.vehicle_state = {}
        self.goal_position = None
        self.last_lane = None
        self.last_position = None
        

        self.intersections = []
        self.parking_spots = []
        self.highway_segments = []
        self.city_segments = []
        

        self.goal_distance = float(config.get('goal_distance', 50.0)) if config else 50.0

        if config and 'goal_position' in config:
            self.goal_position = config['goal_position']
        else:
            self.goal_position = None

        self.task_mode = (config or {}).get('task_mode', 'waypoint')
        cfg = (config or {})
        self.lead_vehicle_random_behavior = cfg.get('lead_vehicle_random_behavior', False)

        self.lead_vehicle_behavior = cfg.get('lead_vehicle_behavior', None)
        if self.lead_vehicle_behavior is None:
            self.lead_vehicle_behavior = 'random' if self.lead_vehicle_random_behavior else 'none'
        self.lead_brake_step = int(cfg.get('lead_brake_step', 200))
        self.lead_accel_step = int(cfg.get('lead_accel_step', 400))
        self.lead_speed_low = float(cfg.get('lead_speed_low', 15.0))
        self.lead_speed_high = float(cfg.get('lead_speed_high', 30.0))
        self.ensure_lead_vehicle = bool(cfg.get('ensure_lead_vehicle', False))
        self.lead_init_distance = float(cfg.get('lead_init_distance', 35.0))

        self.traffic_light_deploy = bool(cfg.get('traffic_light_deploy', False))
        self.traffic_light_distance = float(cfg.get('traffic_light_distance', 520.0))
        self.traffic_light_stop_offset = float(cfg.get('traffic_light_stop_offset', 20.0))
        self._lead_phase_steps = 0
        self._traffic_light_vehicle = None
        self._traffic_light_position = None
        self._lead_target_speed_offset = 0.0
        self._render_enabled = bool((config or {}).get('render_mode'))

        self.red_light_enabled = bool(cfg.get('red_light_enabled', False))
        self.red_light_stop_offset = float(cfg.get('red_light_stop_offset', 80.0))
        self.red_light_red_until_step = int(cfg.get('red_light_red_until_step', 50))
        self._red_light_stop_x = None
        self._step_count = 0

        self.lane_center_max_m = float(cfg.get("lane_center_max_m", 0.5))

        self.obstacle_ahead_max_m = float(cfg.get("obstacle_ahead_max_m", 50.0))
        self.obstacle_speed_max_mps = float(cfg.get("obstacle_speed_max_mps", 1.0))
        self.adjacent_clear_longitudinal_m = float(cfg.get("adjacent_clear_longitudinal_m", 40.0))
    
    def reset(self, seed=None, options=None) -> Dict:
        """Reset highway-env and rebuild task-specific scenario state."""

        self._edge_speed_multiplier = float((options or {}).get('speed_multiplier', 1.0))
        self._edge_visibility = float((options or {}).get('visibility', 1.0))

        if seed is not None or options is not None:
            try:
                reset_result = self.env.reset(seed=seed, options=options)
            except TypeError:
                reset_result = self.env.reset()
        else:
            reset_result = self.env.reset()
        

        if isinstance(reset_result, tuple):
            obs, info = reset_result
        else:
            obs = reset_result
            info = {}
        

        env = self.env
        if hasattr(env, 'unwrapped'):
            env = env.unwrapped
        
        if hasattr(env, 'vehicle') and env.vehicle is not None:
            try:
                pos = env.vehicle.position
                velocity = env.vehicle.velocity
                initial_x = float(pos[0])
                initial_y = float(pos[1])
                initial_vx = float(velocity[0])
                initial_vy = float(velocity[1])

                if getattr(self, '_edge_speed_multiplier', 1.0) != 1.0:
                    initial_vx *= self._edge_speed_multiplier
                    initial_vy *= self._edge_speed_multiplier
                    if hasattr(env.vehicle, 'velocity'):
                        env.vehicle.velocity = (initial_vx, initial_vy)
            except Exception:
                initial_x, initial_y = 0.0, 0.0
                initial_vx, initial_vy = 0.0, 0.0
        else:

            initial_x, initial_y = 0.0, 0.0
            initial_vx, initial_vy = 0.0, 0.0
        

        self._traffic_light_vehicle = None
        self._traffic_light_position = None
        if getattr(self, 'traffic_light_deploy', False) and self.task_mode == 'waypoint':
            # In waypoint mode, the traffic light scenario places the goal near the stop line.

            d = max(50.0, min(2000.0, float(getattr(self, 'traffic_light_distance', 520.0))))
            stop_off = max(3.0, min(50.0, float(getattr(self, 'traffic_light_stop_offset', 20.0))))
            self.goal_position = (initial_x + d - stop_off, initial_y)
            try:
                self._setup_traffic_light_vehicle(initial_x, initial_y, d)
            except Exception:
                pass
        elif self.goal_position is None:
            self.goal_position = (initial_x + self.goal_distance, initial_y)
        elif isinstance(self.goal_position, tuple) and len(self.goal_position) == 2:
            if self.goal_position[0] < initial_x:
                self.goal_position = (initial_x + self.goal_distance, initial_y + self.goal_position[1])
            else:
                goal_dist = min(abs(self.goal_position[0]), self.goal_distance)
                self.goal_position = (initial_x + goal_dist, initial_y + self.goal_position[1])
        

        self.last_position = (initial_x, initial_y)
        self.last_lane = self._get_current_lane()
        self._step_count = 0
        if getattr(self, 'red_light_enabled', False):
            self._red_light_stop_x = initial_x + getattr(self, 'red_light_stop_offset', 80.0)
        else:
            self._red_light_stop_x = None

        self._lead_phase_steps = 0
        self._lead_target_speed_offset = 0.0

        self.vehicle_state = {
            'x': initial_x,
            'y': initial_y,
            'vx': initial_vx,
            'vy': initial_vy,
            'heading': 0.0,
            'speed': np.sqrt(initial_vx**2 + initial_vy**2),
        }
        

        self._last_obs = obs

        try:
            if self.task_mode == 'follow' and (self.ensure_lead_vehicle or self.lead_vehicle_behavior == 'scripted'):
                self._ensure_lead_vehicle_ahead()
        except Exception:
            pass
        
        return self.vehicle_state

    def _ensure_lead_vehicle_ahead(self):
        env = self.env
        if hasattr(env, 'unwrapped'):
            env = env.unwrapped
        if not hasattr(env, 'vehicle') or env.vehicle is None:
            return
        if not hasattr(env, 'road') or not hasattr(env.road, 'vehicles') or len(env.road.vehicles) < 2:
            return

        ego = env.vehicle
        ego_lane = getattr(ego, 'lane_index', (0, 0, 0))
        if not (hasattr(ego_lane, '__getitem__') and len(ego_lane) >= 3):
            return
        ego_lane = tuple(ego_lane)

        lead = None
        for v in env.road.vehicles:
            if v is not ego:
                lead = v
                break
        if lead is None:
            return

        ego_pos = getattr(ego, 'position', np.zeros(2))
        ego_x = float(ego_pos[0])
        dx = float(getattr(self, 'lead_init_distance', 35.0))
        target_x = ego_x + max(20.0, min(80.0, dx))

        lane = None
        if hasattr(env.road, 'network') and hasattr(env.road.network, 'get_lane'):
            try:
                lane = env.road.network.get_lane(ego_lane)
            except Exception:
                lane = None
        if lane is not None and hasattr(lane, 'position'):
            try:
                pos = lane.position(target_x, 0)
                lead.position = np.array(pos, dtype=np.float64)
                lead.lane_index = ego_lane
            except Exception:
                pass
        else:

            try:
                lead_pos = getattr(lead, 'position', np.array([target_x, float(ego_pos[1])], dtype=np.float64))
                lead_pos = np.array(lead_pos, dtype=np.float64)
                lead_pos[0] = target_x
                lead_pos[1] = float(ego_pos[1])
                lead.position = lead_pos
                lead.lane_index = ego_lane
            except Exception:
                pass

        try:
            if hasattr(lead, 'target_speed'):
                lead.target_speed = float(np.clip(getattr(self, 'lead_speed_high', 30.0), 8.0, 40.0))
        except Exception:
            pass

    def _setup_traffic_light_vehicle(self, ego_x: float, ego_y: float, distance_ahead: float):
        env = self.env
        if hasattr(env, 'unwrapped'):
            env = env.unwrapped
        if not hasattr(env, 'road') or not hasattr(env.road, 'vehicles') or len(env.road.vehicles) < 2:
            return
        ego = getattr(env, 'vehicle', None)
        if ego is None:
            return
        ego_lane = getattr(ego, 'lane_index', (0, 0, 0))
        if not (hasattr(ego_lane, '__getitem__') and len(ego_lane) >= 3):
            return
        ego_lane = tuple(ego_lane)
        ego_pos = getattr(ego, 'position', np.zeros(2))
        use_y = float(ego_pos[1]) if ego_y is None else float(ego_y)
        target_x = float(ego_x) + max(20.0, min(2000.0, distance_ahead))
        for v in env.road.vehicles:
            if v is ego:
                continue
            try:
                if hasattr(env.road, 'network') and hasattr(env.road.network, 'get_lane'):
                    lane = env.road.network.get_lane(ego_lane)
                    pos = lane.position(target_x, 0)
                    v.position = np.array(pos, dtype=np.float64)
                else:
                    v.position = np.array([target_x, use_y], dtype=np.float64)
                v.lane_index = ego_lane
                v.velocity = np.array([0.0, 0.0], dtype=np.float64)
                if hasattr(v, 'target_speed'):
                    v.target_speed = 0.0
                if hasattr(v, 'speed'):
                    v.speed = 0.0
                self._traffic_light_vehicle = v
                self._traffic_light_position = np.array(v.position, dtype=np.float64)
            except Exception:
                pass
            break

    def _pin_traffic_light_vehicle(self):
        if getattr(self, '_traffic_light_vehicle', None) is None or getattr(self, '_traffic_light_position', None) is None:
            return
        try:
            v = self._traffic_light_vehicle
            v.position = np.array(self._traffic_light_position, dtype=np.float64)
            v.velocity = np.array([0.0, 0.0], dtype=np.float64)
            if hasattr(v, 'target_speed'):
                v.target_speed = 0.0
            if hasattr(v, 'speed'):
                v.speed = 0.0
        except Exception:
            pass
    
    def step(self, action: Dict) -> Dict:

        if getattr(self, 'traffic_light_deploy', False) and getattr(self, '_traffic_light_position', None) is not None and self.last_position is not None:
            try:
                ego = np.array(self.last_position, dtype=np.float64)
                light = np.array(self._traffic_light_position, dtype=np.float64)
                dist = float(np.linalg.norm(light - ego))
                if dist < 20.0 and isinstance(action, dict):
                    action = {'steer': 0.0, 'throttle': 0.0, 'brake': 1.0}
            except Exception:
                pass

        self._apply_lead_behavior()

        highway_action = self._convert_action(action)
        

        step_result = self.env.step(highway_action)
        self._pin_traffic_light_vehicle()
        if len(step_result) == 5:

            obs, reward, terminated, truncated, info = step_result
            done = terminated or truncated
        else:

            obs, reward, done, info = step_result
        

        dt = 0.1
        

        env = self.env
        if hasattr(env, 'unwrapped'):
            env = env.unwrapped
        
        if hasattr(env, 'vehicle') and env.vehicle is not None:
            try:
                pos = env.vehicle.position
                velocity = env.vehicle.velocity
                new_x = float(pos[0])
                new_y = float(pos[1])
                vx = float(velocity[0])
                vy = float(velocity[1])
            except:

                current_position = self._get_vehicle_position()
                if self.last_position is not None and (current_position[0] != 0.0 or current_position[1] != 0.0):
                    dx = current_position[0] - self.last_position[0]
                    dy = current_position[1] - self.last_position[1]
                    vx = dx / dt
                    vy = dy / dt
                    new_x = current_position[0]
                    new_y = current_position[1]
                else:

                    vx = self.vehicle_state.get('vx', 0.0)
                    vy = self.vehicle_state.get('vy', 0.0)
                    if self.last_position is not None:
                        new_x = self.last_position[0] + vx * dt
                        new_y = self.last_position[1] + vy * dt
                    else:
                        new_x, new_y = 0.0, 0.0
        else:

            if obs is not None and isinstance(obs, np.ndarray) and len(obs.shape) == 2:
                try:

                    if obs.shape[0] > 0 and obs.shape[1] >= 5:
                        new_x = float(obs[0, 1])
                        new_y = float(obs[0, 2]) if obs.shape[1] > 2 else 0.0
                        vx = float(obs[0, 3]) if obs.shape[1] > 3 else 0.0
                        vy = float(obs[0, 4]) if obs.shape[1] > 4 else 0.0
                    else:
                        raise ValueError("Observation shape not as expected")
                except:

                    current_position = self._get_vehicle_position()
                    if self.last_position is not None and (current_position[0] != 0.0 or current_position[1] != 0.0):
                        dx = current_position[0] - self.last_position[0]
                        dy = current_position[1] - self.last_position[1]
                        vx = dx / dt
                        vy = dy / dt
                        new_x = current_position[0]
                        new_y = current_position[1]
                    else:

                        vx = self.vehicle_state.get('vx', 0.0)
                        vy = self.vehicle_state.get('vy', 0.0)
                        if self.last_position is not None:
                            new_x = self.last_position[0] + vx * dt
                            new_y = self.last_position[1] + vy * dt
                        else:
                            new_x, new_y = 0.0, 0.0
            else:

                current_position = self._get_vehicle_position()
                if self.last_position is not None and (current_position[0] != 0.0 or current_position[1] != 0.0):
                    dx = current_position[0] - self.last_position[0]
                    dy = current_position[1] - self.last_position[1]
                    vx = dx / dt
                    vy = dy / dt
                    new_x = current_position[0]
                    new_y = current_position[1]
                else:

                    vx = self.vehicle_state.get('vx', 0.0)
                    vy = self.vehicle_state.get('vy', 0.0)
                    if self.last_position is not None:
                        new_x = self.last_position[0] + vx * dt
                        new_y = self.last_position[1] + vy * dt
                    else:
                        new_x, new_y = 0.0, 0.0
        

        self._last_obs = obs
        
        speed = np.sqrt(vx**2 + vy**2)
        

        self.vehicle_state = {
            'x': new_x,
            'y': new_y,
            'vx': vx,
            'vy': vy,
            'heading': 0.0,
            'speed': speed,
        }
        
        self.last_position = (new_x, new_y)
        self._step_count = getattr(self, '_step_count', 0) + 1
        self.last_lane = self._get_current_lane()
        
        return self.vehicle_state
    
    def _convert_action(self, action: Dict) -> int:

        steer = action.get('steer', 0.0)
        throttle = action.get('throttle', 0.0)
        brake = action.get('brake', 0.0)
        
        if brake > 0.5:
            return 4
        elif throttle > 0.5:
            if steer < -0.3:
                return 0
            elif steer > 0.3:
                return 2
            else:
                return 3
        else:
            if steer < -0.3:
                return 0
            elif steer > 0.3:
                return 2
            else:
                return 1
    
    def _get_vehicle_position(self) -> Tuple[float, float]:

        env = self.env
        if hasattr(env, 'unwrapped'):
            env = env.unwrapped
        
        if hasattr(env, 'vehicle') and env.vehicle is not None:
            try:
                pos = env.vehicle.position
                return (float(pos[0]), float(pos[1]))
            except:
                pass
        

        if hasattr(self, '_last_obs') and self._last_obs is not None:
            obs = self._last_obs
            if isinstance(obs, np.ndarray) and len(obs.shape) == 2 and obs.shape[0] > 0:

                if obs.shape[1] >= 2:

                    return (float(obs[0, 1]), float(obs[0, 2]) if obs.shape[1] > 2 else 0.0)
        

        if hasattr(self, 'vehicle_state') and self.vehicle_state:
            x = self.vehicle_state.get('x', 0.0)
            y = self.vehicle_state.get('y', 0.0)
            if x != 0.0 or y != 0.0:
                return (x, y)
        
        return (0.0, 0.0)
    
    def _get_current_lane(self) -> int:
        if hasattr(self.env, 'vehicle'):
            return int(self.env.vehicle.lane_index[2])
        return 0
    
    def get_goal_position(self) -> Tuple[float, float]:
        return self.goal_position

    def _get_lead_vehicle(self):
        env = self.env
        if hasattr(env, 'unwrapped'):
            env = env.unwrapped
        if not hasattr(env, 'vehicle') or env.vehicle is None:
            return None
        if not hasattr(env, 'road') or not hasattr(env.road, 'vehicles') or len(env.road.vehicles) < 2:
            return None
        ego = env.vehicle
        ego_pos = getattr(ego, 'position', np.zeros(2))
        ego_x = float(ego_pos[0])
        ego_lane = getattr(ego, 'lane_index', (0, 0, 0))
        ego_lane_id = int(ego_lane[2]) if hasattr(ego_lane, '__getitem__') and len(ego_lane) > 2 else 0
        best_vehicle = None
        best_key = (True, np.inf)
        for v in env.road.vehicles:
            if v is ego:
                continue
            pos = getattr(v, 'position', np.zeros(2))
            vx = float(pos[0])
            if vx <= ego_x:
                continue
            lane = getattr(v, 'lane_index', (0, 0, 0))
            vid = int(lane[2]) if hasattr(lane, '__getitem__') and len(lane) > 2 else 0
            dx = vx - ego_x
            if abs(vid - ego_lane_id) <= 1:
                key = (vid != ego_lane_id, dx)
                if key < best_key:
                    best_key = key
                    best_vehicle = v
        return best_vehicle

    def _apply_lead_behavior(self):
        mode = getattr(self, 'lead_vehicle_behavior', 'none')
        if mode == 'random':
            return self._apply_lead_random_behavior()
        if mode == 'scripted':
            return self._apply_lead_scripted_behavior()
        return

    def _apply_lead_random_behavior(self):
        if not getattr(self, 'lead_vehicle_random_behavior', False):
            return
        lead = self._get_lead_vehicle()
        if lead is None:
            return
        self._lead_phase_steps = getattr(self, '_lead_phase_steps', 0) + 1

        phase_len = 25
        if self._lead_phase_steps % phase_len == 1:
            self._lead_target_speed_offset = float(np.random.choice([-4.0, -2.0, 0.0, 2.0, 4.0]))

        if hasattr(lead, 'target_speed'):
            current = float(getattr(lead, 'speed', 25.0))
            base = max(15.0, min(35.0, current))
            new_target = np.clip(base + getattr(self, '_lead_target_speed_offset', 0), 12.0, 38.0)
            lead.target_speed = new_target

        elif hasattr(lead, 'velocity'):
            try:
                vel = np.array(lead.velocity, dtype=np.float64)
                spd = np.sqrt(np.sum(vel**2))
                if spd > 1e-3:
                    delta = getattr(self, '_lead_target_speed_offset', 0) * 0.05
                    lead.velocity = vel * (1 + delta / spd)
            except Exception:
                pass

    def _apply_lead_scripted_behavior(self):
        lead = self._get_lead_vehicle()
        if lead is None:
            return
        self._lead_phase_steps = getattr(self, '_lead_phase_steps', 0) + 1
        t = int(self._lead_phase_steps)
        low = float(getattr(self, 'lead_speed_low', 15.0))
        high = float(getattr(self, 'lead_speed_high', 30.0))
        brake_step = int(getattr(self, 'lead_brake_step', 200))
        accel_step = int(getattr(self, 'lead_accel_step', 400))

        if t < brake_step:
            target = high
        elif brake_step <= t < accel_step:
            target = low
        else:
            target = high

        if hasattr(lead, 'target_speed'):
            lead.target_speed = float(np.clip(target, 8.0, 40.0))
        elif hasattr(lead, 'velocity'):
            try:
                vel = np.array(lead.velocity, dtype=np.float64)
                spd = float(np.sqrt(np.sum(vel**2)))
                if spd > 1e-6:
                    lead.velocity = vel * (target / spd)
            except Exception:
                pass

    def get_lead_vehicle_info(self) -> Optional[Dict]:
        env = self.env
        if hasattr(env, 'unwrapped'):
            env = env.unwrapped
        if not hasattr(env, 'vehicle') or env.vehicle is None:
            return None
        if not hasattr(env, 'road') or not hasattr(env.road, 'vehicles') or len(env.road.vehicles) < 2:
            return None
        ego = env.vehicle
        ego_pos = getattr(ego, 'position', np.zeros(2))
        ego_x, ego_y = float(ego_pos[0]), float(ego_pos[1])
        ego_lane = getattr(ego, 'lane_index', (0, 0, 0))
        if hasattr(ego_lane, '__getitem__'):
            ego_lane_id = int(ego_lane[2]) if len(ego_lane) > 2 else 0
        else:
            ego_lane_id = 0
        best = None
        best_key = (True, np.inf)
        for v in env.road.vehicles:
            if v is ego:
                continue
            pos = getattr(v, 'position', np.zeros(2))
            vx, vy = float(pos[0]), float(pos[1])
            if vx <= ego_x:
                continue
            lane = getattr(v, 'lane_index', (0, 0, 0))
            vid = int(lane[2]) if hasattr(lane, '__getitem__') and len(lane) > 2 else 0
            dx = vx - ego_x
            dy = vy - ego_y
            dist = np.sqrt(dx * dx + dy * dy)
            if abs(vid - ego_lane_id) <= 1:
                key = (vid != ego_lane_id, dx)
                if key >= best_key:
                    continue
                best_key = key
                vel = getattr(v, 'velocity', np.zeros(2))
                spd = float(np.sqrt(vel[0]**2 + vel[1]**2)) if hasattr(vel, '__iter__') else 0.0
                best = {'distance': dist, 'speed': spd, 'same_lane': (vid == ego_lane_id)}
        return best
    
    def is_in_intersection(self) -> bool:

        return False
    
    def is_in_parking(self) -> bool:

        if self.parking_spots:
            pos = self._get_vehicle_position()
            for spot in self.parking_spots:
                if self._point_in_region(pos, spot):
                    return True
        return False
    
    def is_on_highway(self) -> bool:

        return True
    
    def is_in_city(self) -> bool:

        return False
    
    def has_collision(self) -> bool:
        if hasattr(self.env, 'vehicle'):
            return self.env.vehicle.crashed
        return False
    
    def violated_red_light(self) -> bool:
        if not getattr(self, 'red_light_enabled', False):
            return False
        stop_x = getattr(self, '_red_light_stop_x', None)
        if stop_x is None:
            return False
        steps = getattr(self, '_step_count', 0)
        red_until = getattr(self, 'red_light_red_until_step', 50)
        if steps > red_until:
            return False
        pos = self.last_position
        if pos is None or len(pos) < 1:
            return False
        if float(pos[0]) > stop_x:
            return True
        return False
    
    def get_speed_limit(self) -> Optional[float]:

        return 120.0
    
    def get_lane_lateral_offset_m(self) -> Optional[float]:
        env = self.env
        if hasattr(env, "unwrapped"):
            env = env.unwrapped
        if not hasattr(env, "vehicle") or env.vehicle is None:
            return None
        if not hasattr(env, "road") or not hasattr(env.road, "network"):
            return None
        ego = env.vehicle
        try:
            lane = env.road.network.get_lane(ego.lane_index)
            if lane is None or not hasattr(lane, "local_coordinates"):
                return None
            long_lat = lane.local_coordinates(ego.position)
            return abs(float(long_lat[1]))
        except Exception:
            return None
    
    def has_static_obstacle_ahead(self) -> bool:
        env = self.env
        if hasattr(env, "unwrapped"):
            env = env.unwrapped
        if not hasattr(env, "vehicle") or env.vehicle is None:
            return False
        if not hasattr(env, "road") or not hasattr(env.road, "vehicles"):
            return False
        ego = env.vehicle
        ego_pos = getattr(ego, "position", np.zeros(2))
        ego_x = float(ego_pos[0])
        ego_lane = getattr(ego, "lane_index", (0, 0, 0))
        ego_lane_id = int(ego_lane[2]) if hasattr(ego_lane, "__getitem__") and len(ego_lane) > 2 else 0
        max_m = getattr(self, "obstacle_ahead_max_m", 50.0)
        spd_thr = getattr(self, "obstacle_speed_max_mps", 1.0)
        for v in env.road.vehicles:
            if v is ego:
                continue
            lane = getattr(v, "lane_index", (0, 0, 0))
            vid = int(lane[2]) if hasattr(lane, "__getitem__") and len(lane) > 2 else 0
            if vid != ego_lane_id:
                continue
            pos = getattr(v, "position", np.zeros(2))
            dx = float(pos[0]) - ego_x
            if dx <= 0 or dx > max_m:
                continue
            vel = getattr(v, "velocity", np.zeros(2))
            spd = float(np.sqrt(vel[0] ** 2 + vel[1] ** 2)) if hasattr(vel, "__iter__") else 0.0
            if spd <= spd_thr:
                return True
        return False
    
    def adjacent_lane_clear(self, delta_lane: int) -> bool:
        if delta_lane not in (-1, 1):
            return False
        env = self.env
        if hasattr(env, "unwrapped"):
            env = env.unwrapped
        if not hasattr(env, "vehicle") or env.vehicle is None:
            return False
        if not hasattr(env, "road") or not hasattr(env.road, "network"):
            return False
        ego = env.vehicle
        li = list(getattr(ego, "lane_index", (0, 0, 0)))
        if len(li) < 3:
            return False
        li[2] = int(li[2]) + int(delta_lane)
        if li[2] < 0:
            return False
        try:
            env.road.network.get_lane(tuple(li))
        except Exception:
            return False
        ego_x = float(getattr(ego, "position", np.zeros(2))[0])
        win = float(getattr(self, "adjacent_clear_longitudinal_m", 40.0))
        for v in env.road.vehicles:
            if v is ego:
                continue
            vlane = getattr(v, "lane_index", (0, 0, 0))
            if len(vlane) < 3:
                continue
            if tuple(vlane) != tuple(li):
                continue
            vx = float(getattr(v, "position", np.zeros(2))[0])
            if vx > ego_x - 10.0 and vx < ego_x + win:
                return False
        return True
    
    def did_lane_change(self) -> bool:
        current_lane = self._get_current_lane()
        if self.last_lane is not None and current_lane != self.last_lane:
            return True
        return False
    
    def did_overtake(self) -> bool:

        return False
    
    def _point_in_region(self, point: Tuple[float, float], region: Dict) -> bool:
        x, y = point
        x_min, x_max = region.get('x_range', (-np.inf, np.inf))
        y_min, y_max = region.get('y_range', (-np.inf, np.inf))
        return x_min <= x <= x_max and y_min <= y <= y_max
    
    def render(self, mode='human'):
        if mode == 'human' and not self._render_enabled:
            return None
        try:
            return self.env.render(mode=mode)
        except TypeError:
            try:
                return self.env.render()
            except Exception:
                return None
        except Exception:
            return None
    
    def close(self):
        self.env.close()


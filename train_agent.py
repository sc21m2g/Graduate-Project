"""Train goal-conditioned and plain PPO agents for the driving tasks."""

import argparse
import random
import torch
import torch.nn as nn
try:
    import gymnasium as gym
except ImportError:
    import gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.logger import configure
from stable_baselines3.common.callbacks import CallbackList, EvalCallback, BaseCallback, StopTrainingOnRewardThreshold
from stable_baselines3.common.monitor import Monitor

import os
from envs import AutonomousDrivingEnv
from envs.utils import (
    get_driving_goal_representation,
    get_gcrl_goal_representation,
    get_gcrl_waypoint_goal_representation,
)

class ProgressCallback(BaseCallback):
    """Print lightweight PPO training progress."""
    def __init__(self, total_timesteps, verbose=1):
        super().__init__(verbose)
        self.total_timesteps = total_timesteps
        self.last_print = 0
        self.print_freq = max(1000, total_timesteps // 100)
        
    def _on_step(self) -> bool:
        if self.num_timesteps - self.last_print >= self.print_freq:
            progress = (self.num_timesteps / self.total_timesteps) * 100
            print(f"\r[Progress] {self.num_timesteps}/{self.total_timesteps} steps ({progress:.1f}%)", end='', flush=True)
            self.last_print = self.num_timesteps
        return True
    
    def _on_training_end(self) -> None:
        print(f"\n[Complete] Training finished: {self.num_timesteps}/{self.total_timesteps} steps")

class StopWhenEvalDrops(BaseCallback):
    """Stop training when evaluation reward keeps falling from the best value."""
    def __init__(self, eval_freq, min_fraction=0.85, patience=2, verbose=1):
        super().__init__(verbose)
        self.eval_freq = eval_freq
        self.min_fraction = min_fraction
        self.patience = patience
        self.best_eval = None
        self.drops_in_a_row = 0
        self.last_eval_step = -1

    def _on_step(self) -> bool:
        if self.num_timesteps % self.eval_freq != 0 or self.num_timesteps == 0:
            return True

        current = None
        try:
            logger = self.model.logger
            if hasattr(logger, 'name_to_value') and 'eval/mean_reward' in logger.name_to_value:
                current = float(logger.name_to_value['eval/mean_reward'])
        except Exception:
            pass
        if current is None:
            return True
        return self._check_drop(current)

    def _check_drop(self, current: float) -> bool:
        if self.best_eval is None:
            self.best_eval = current
            return True
        if current > self.best_eval:
            self.best_eval = current
            self.drops_in_a_row = 0
            return True
        if current < self.min_fraction * self.best_eval:
            self.drops_in_a_row += 1
            if self.verbose:
                print(f"\n[StopWhenEvalDrops] Eval {current:.0f} < {self.min_fraction*100:.0f}% of best {self.best_eval:.0f} ({self.drops_in_a_row}/{self.patience})")
            if self.drops_in_a_row >= self.patience:
                if self.verbose:
                    print(f"[StopWhenEvalDrops] Stopping training to keep best model (best eval={self.best_eval:.0f}).")
                return False
        else:
            self.drops_in_a_row = 0
        return True

class EvalCallbackWithStop(EvalCallback):
    """EvalCallback variant with degradation-based early stopping."""
    def __init__(self, *args, min_fraction=0.85, patience=2, **kwargs):
        super().__init__(*args, **kwargs)
        self._min_fraction = min_fraction
        self._patience = patience
        self._drops_in_a_row = 0

    def _on_step(self) -> bool:
        out = super()._on_step()
        if not out:
            return False
        current = self.last_mean_reward
        best = self.best_mean_reward
        if best <= -np.inf or current is None:
            return True

        if best > 0:
            threshold = self._min_fraction * best
        else:

            neg_tolerance = 2.5
            threshold = best * neg_tolerance
        if current < threshold:
            self._drops_in_a_row += 1
            if self.verbose >= 1:
                print(f"\n[EvalCallbackWithStop] Eval {current:.0f} < threshold {threshold:.0f} (best {best:.0f}) ({self._drops_in_a_row}/{self._patience})")
            if self._drops_in_a_row >= self._patience:
                if self.verbose >= 1:
                    print(f"[EvalCallbackWithStop] Stopping to keep best model (best eval={best:.0f}).")
                return False
        else:
            self._drops_in_a_row = 0
        return True

class DrivingGoalEnv(gym.Wrapper):
    """Goal-conditioned wrapper that turns primitives into high-level actions."""
    
    PRIMITIVE_OBS_DIM = 20
    GOAL_OBS_DIM = 10
    
    def __init__(
        self,
        env,
        primitives_path,
        goals_representation,
        temperature=1.25,
        use_primitives=True,
        rewards=[0, 1],
        device=torch.device('cpu'),
        max_timesteps=1000,
        debug=False,
        primitives_mode='essential',
        forward_injection_prob=0.0,
        timeout_penalty=-0.5,
        task_mode='waypoint',
        goal_repr='legacy',
        waypoint_ltl_success_min_steps=8,
    ):
        super().__init__(env)
        
        self.forward_injection_prob = forward_injection_prob
        self.timeout_penalty = timeout_penalty
        self.task_mode = task_mode
        self.goal_repr = goal_repr
        self.waypoint_ltl_success_min_steps = max(1, int(waypoint_ltl_success_min_steps))
        self.goals = list(goals_representation.keys())
        self.goal_index = 0
        self.goals_representation = goals_representation
        self._goal_obs_dim = len(next(iter(goals_representation.values())))
        self.propositions = self.env.get_propositions()
        self.use_primitives = use_primitives
        self.primitives_path = primitives_path
        self.device = device
        self.primitives_mode = primitives_mode
        

        # Essential mode keeps the action space small for easier learning.
        primitive_names = (
            ['forward', 'left', 'right'] if primitives_mode == 'essential'
            else ['forward', 'left', 'right', 'accelerate', 'decelerate']
        )
        

        # Load primitive policies from either best_model.zip or the final zip checkpoint.
        self.primitives = []
        if use_primitives and primitives_path:
            from stable_baselines3 import PPO
            for direction in primitive_names:
                try:

                    best_model_path = os.path.join(primitives_path, direction, 'best_model.zip')

                    final_model_path = os.path.join(primitives_path, f'{direction}.zip')

                    dir_path = os.path.join(primitives_path, direction)
                    

                    if os.path.exists(best_model_path):
                        model = PPO.load(best_model_path, device=device)
                        print(f"Loaded primitive {direction} from {best_model_path}")
                    elif os.path.exists(final_model_path):
                        model = PPO.load(final_model_path, device=device)
                        print(f"Loaded primitive {direction} from {final_model_path}")
                    elif os.path.isdir(dir_path):
                        model = PPO.load(dir_path, device=device)
                        print(f"Loaded primitive {direction} from {dir_path}")
                    else:
                        raise FileNotFoundError(f"No model found for {direction}")
                    
                    self.primitives.append(model)
                except Exception as e:
                    print(f"Warning: Could not load primitive {direction}: {e}")
                    self.primitives.append(None)
        

        goal_dim = getattr(self, '_goal_obs_dim', self.GOAL_OBS_DIM)
        self.observation_space = gym.spaces.Dict({
            'obs': gym.spaces.Box(
                low=-np.inf, 
                high=np.inf, 
                shape=(self.PRIMITIVE_OBS_DIM + goal_dim + 4,),
                dtype=np.float32
            ),
            'success': gym.spaces.Box(low=0, high=1, shape=(1,), dtype=bool),
            'steps': gym.spaces.Box(low=0, high=np.inf, shape=(1,), dtype=np.int64),
        })
        
        if self.use_primitives and len(self.primitives) > 0:
            self.action_space = gym.spaces.Discrete(len(self.primitives))
        else:
            self.action_space = self.env.action_space
        
        self.others_reward, self.success_reward = rewards[0], rewards[1]
        self.temperature = temperature
        self.max_timesteps = max_timesteps
        self.executed_timesteps = 0
        self.success = False
        self.debug = debug
    
    def is_alive(self):
        return self.executed_timesteps < self.max_timesteps
    
    def current_observation(self):
        """Combine base state, goal vector, and task-specific goal features."""
        obs = self.env.obs()
        goal = self.goals_representation[self.current_goal()]
        vehicle_state = self.env.vehicle_state
        goal_info = np.zeros(4, dtype=np.float32)

        if self.task_mode == 'follow':
            # Follow mode exposes normalized lead-vehicle distance and relative speed.
            lead = self.env._get_lead_vehicle_info() if hasattr(self.env, '_get_lead_vehicle_info') else None
            ego_speed = float(vehicle_state.get('speed', 0.0))
            if lead is not None:
                dist = float(lead.get('distance', 50.0))
                lead_speed = float(lead.get('speed', ego_speed))
                rel_speed = lead_speed - ego_speed
                goal_info[0] = np.clip(dist / 50.0, 0.0, 2.0)
                goal_info[1] = np.clip(rel_speed / 15.0, -2.0, 2.0)
        else:
            goal_position = self.env.goal_position
            if goal_position is not None:
                vehicle_pos = np.array([
                    vehicle_state.get('x', 0.0),
                    vehicle_state.get('y', 0.0)
                ], dtype=np.float32)
                goal_pos = np.array(goal_position, dtype=np.float32)
                relative_goal = goal_pos - vehicle_pos
                distance = np.linalg.norm(relative_goal)
                angle = np.arctan2(relative_goal[1], relative_goal[0]) if distance > 0.1 else 0.0
                goal_info = np.array([relative_goal[0], relative_goal[1], distance, angle], dtype=np.float32)

        current_obs = {
            'obs': np.concatenate([obs, goal, goal_info]),
            'steps': np.array([self.executed_timesteps], dtype=np.int64),
            'success': np.array([self.success], dtype=bool),
        }
        return current_obs
    
    def custom_observation(self, goal: str):
        obs = self.env.obs()
        goal_vec = self.goals_representation[goal]
        

        vehicle_state = self.env.vehicle_state
        goal_position = self.env.goal_position
        
        if goal_position is not None:
            vehicle_pos = np.array([
                vehicle_state.get('x', 0.0),
                vehicle_state.get('y', 0.0)
            ], dtype=np.float32)
            goal_pos = np.array(goal_position, dtype=np.float32)
            relative_goal = goal_pos - vehicle_pos
            distance = np.linalg.norm(relative_goal)
            angle = np.arctan2(relative_goal[1], relative_goal[0]) if distance > 0.1 else 0.0
            goal_info = np.concatenate([relative_goal, [distance], [angle]])
        else:
            goal_info = np.zeros(4, dtype=np.float32)
        
        return np.concatenate([obs, goal_vec, goal_info])
    
    def reset(self, seed=None, options=None):
        result = super().reset(seed=seed, options=options)
        if isinstance(result, tuple):
            _, info = result
        else:
            info = {}
        self.executed_timesteps = 0
        if self.task_mode == 'follow' and 'safe_distance' in self.goals:
            self.fix_goal('safe_distance')
        elif self.task_mode == 'waypoint' and 'destination_reached' in self.goals:
            self.fix_goal('destination_reached')
        else:
            self.goal_index = (self.goal_index + 1) % len(self.goals)
        obs = self.current_observation()
        return obs, info
    
    def current_goal(self):
        return self.goals[self.goal_index]
    
    def fix_goal(self, goal):
        assert goal in self.goals
        self.goal_index = self.goals.index(goal)
        self.goal_is_fixed = True
    
    def _translate_primitive(self, action):
        """Run the selected primitive policy and return its low-level action."""
        if isinstance(action, (np.ndarray, np.generic)):
            action = int(action.item() if action.size == 1 else action[0])
        elif hasattr(action, 'item'):
            action = int(action.item())
        else:
            action = int(action)
        
        if not self.use_primitives or not self.primitives or len(self.primitives) <= action or self.primitives[action] is None:

            return 1
        ob = self.env.obs()
        primitive_ob = ob[:self.PRIMITIVE_OBS_DIM]
        primitive_action, _ = self.primitives[action].predict(primitive_ob, deterministic=True)
        return primitive_action
    
    def step(self, action):

        try:
            high_level_action = int(np.asarray(action).flat[0])
        except (TypeError, IndexError):
            high_level_action = -1

        # A short same-lane gap overrides the learned primitive with direct braking.
        safety_force_brake = False
        if self.task_mode == 'follow':
            lead = self.env._get_lead_vehicle_info()
            if lead is not None and lead.get('same_lane', False):
                d = float(lead.get('distance', float('inf')))
                if d < 25.0:
                    high_level_action = 4
                    action = 5
                    safety_force_brake = True

        # During waypoint training, occasional forward actions help expose successes.
        if self.forward_injection_prob > 0 and self.current_goal() in ('destination', 'destination_reached'):
            gp = self.env.goal_position
            vs = self.env.vehicle_state
            if gp is not None and vs is not None:
                dx = gp[0] - vs.get('x', 0)
                dy = gp[1] - vs.get('y', 0)
                if dx > 5 and abs(dy) < 10 and np.random.rand() < self.forward_injection_prob:
                    high_level_action = 0
                    action = 0
        if self.use_primitives and not safety_force_brake:
            action = self._translate_primitive(action)
        
        result = self.env.step(action)

        if len(result) == 5:
            next_obs, original_reward, terminated, truncated, env_info = result
            env_done = terminated or truncated
        else:

            next_obs, original_reward, env_done, env_info = result
            terminated = env_done
            truncated = False
        
        truth_assignment = self.env.get_events()
        self.executed_timesteps += 1
        success = False

        ltl_ap = set(env_info.get('ltl_ap', []))
        if self.goal_repr == 'gcrl':

            if self.task_mode == 'waypoint' and self.current_goal() in ('destination', 'destination_reached'):
                relaxed = bool(getattr(self.env, '_check_destination_ltl_relaxed', lambda: False)())
                has_goal = relaxed and self.executed_timesteps >= self.waypoint_ltl_success_min_steps
            else:
                has_goal = self.current_goal() in ltl_ap
            is_empty = len(ltl_ap) == 0

            if self.task_mode == 'waypoint' and self.current_goal() in ('destination', 'destination_reached') and has_goal:
                is_empty = False
        elif isinstance(truth_assignment, list):
            has_goal = self.current_goal() in truth_assignment
            is_empty = len(truth_assignment) == 0
        elif isinstance(truth_assignment, str):
            has_goal = self.current_goal() in truth_assignment
            is_empty = not truth_assignment
        else:
            has_goal = False
            is_empty = not truth_assignment
        

        props_list = env_info.get('propositions', [])
        if not props_list and isinstance(truth_assignment, list):
            props_list = truth_assignment
        elif not props_list and isinstance(truth_assignment, str) and truth_assignment:
            props_list = [truth_assignment]
        
        def _make_info(proposition, task):

            zone = (self.current_goal() if has_goal else (props_list[0] if props_list else ''))
            return {'proposition': proposition, 'task': task, 'propositions': props_list, 'zone': zone, **env_info}
        

        forward_bonus = 0.0
        if self.task_mode == 'follow' and self.current_goal() == 'safe_distance':

            if 'safe_distance' in props_list:
                if high_level_action == 0:
                    forward_bonus = 0.15
                elif high_level_action in (1, 2):
                    forward_bonus = -0.05
                elif len(self.primitives) > 4 and high_level_action == 4:
                    forward_bonus = -0.05
            elif 'too_close' in props_list:
                if len(self.primitives) > 4 and high_level_action == 4:
                    forward_bonus = 0.2
                elif high_level_action in (1, 2):
                    forward_bonus = 0.2
                elif high_level_action == 0:
                    forward_bonus = -0.08
            else:

                lead = self.env._get_lead_vehicle_info() if hasattr(self.env, '_get_lead_vehicle_info') else None
                if lead is not None:
                    d = float(lead.get('distance', 0))
                    smax = getattr(self.env, 'safe_distance_max', 50.0)
                    if d > smax and high_level_action in (0, 3):
                        forward_bonus = 0.08
        elif self.current_goal() in ('destination', 'destination_reached'):
            vehicle_state = self.env.vehicle_state
            goal_position = self.env.goal_position
            if goal_position is not None:
                dx = goal_position[0] - vehicle_state.get('x', 0)
                dy = goal_position[1] - vehicle_state.get('y', 0)
                dist = float(np.linalg.norm([dx, dy]))
                ref_dist = max(float(getattr(self.env, 'goal_distance_ahead', 50.0)), 5.0)

                progress_reward = max(0.0, (ref_dist - dist) / ref_dist * 0.45)
                if dist < 5.0:
                    progress_reward += 0.8
                if high_level_action == 0:
                    forward_bonus = 0.35 + progress_reward
                elif high_level_action == 3 and len(self.primitives) > 3:
                    forward_bonus = 0.25 + progress_reward * 0.8
                elif high_level_action in (1, 2):
                    forward_bonus = -0.1
                elif high_level_action == 4 and len(self.primitives) > 4:
                    forward_bonus = -0.05
        

        no_goal_penalty = self.timeout_penalty if (env_done and not has_goal) else 0.0

        if is_empty:

            reward = original_reward + self.others_reward + forward_bonus + no_goal_penalty
            done = env_done
            terminated = done
            truncated = False
            info = _make_info(None, self.current_goal())
        else:
            if has_goal:

                if self.task_mode == 'follow' and self.current_goal() == 'safe_distance':
                    reward = 0.2 + original_reward + forward_bonus
                    success = True
                    done = env_done
                    terminated = done
                    truncated = False
                    info = _make_info(self.current_goal(), self.current_goal())
                else:

                    reward = self.success_reward + original_reward + forward_bonus
                    success = True
                    done = True
                    terminated = True
                    truncated = False
                    if self.debug:
                        print(f'Reached goal [{self.current_goal()}]')
                    info = _make_info(self.current_goal(), self.current_goal())
            else:

                reward = original_reward + self.others_reward + forward_bonus + no_goal_penalty
                done = env_done
                terminated = done
                truncated = False
                info = _make_info(truth_assignment, self.current_goal())
        
        self.success = success
        return self.current_observation(), reward, terminated, truncated, info

class DrivingBaselineEnv(gym.Wrapper):
    """Plain PPO follow-task wrapper without goal or formula conditioning."""

    PRIMITIVE_OBS_DIM = 20

    def __init__(
        self,
        env,
        primitives_path,
        use_primitives=True,
        device=torch.device('cpu'),
        max_timesteps=1000,
        task_mode='follow',
        primitives_mode='essential',
    ):
        super().__init__(env)
        self.use_primitives = use_primitives
        self.primitives_path = primitives_path
        self.device = device
        self.max_timesteps = max_timesteps
        self.task_mode = task_mode
        self.primitives_mode = primitives_mode
        self.executed_timesteps = 0
        self.success = False

        primitive_names = (
            ['forward', 'left', 'right'] if primitives_mode == 'essential'
            else ['forward', 'left', 'right', 'accelerate', 'decelerate']
        )

        self.primitives = []
        if use_primitives and primitives_path:
            from stable_baselines3 import PPO
            for direction in primitive_names:
                try:
                    best_model_path = os.path.join(primitives_path, direction, 'best_model.zip')
                    final_model_path = os.path.join(primitives_path, f'{direction}.zip')
                    dir_path = os.path.join(primitives_path, direction)

                    if os.path.exists(best_model_path):
                        model = PPO.load(best_model_path, device=device)
                        print(f"Loaded primitive {direction} from {best_model_path}")
                    elif os.path.exists(final_model_path):
                        model = PPO.load(final_model_path, device=device)
                        print(f"Loaded primitive {direction} from {final_model_path}")
                    elif os.path.isdir(dir_path):
                        model = PPO.load(dir_path, device=device)
                        print(f"Loaded primitive {direction} from {dir_path}")
                    else:
                        raise FileNotFoundError(f"No model found for {direction}")
                    self.primitives.append(model)
                except Exception as e:
                    print(f"Warning: Could not load primitive {direction}: {e}")
                    self.primitives.append(None)

        self.observation_space = gym.spaces.Dict({
            'obs': gym.spaces.Box(
                low=-np.inf,
                high=np.inf,
                shape=(self.PRIMITIVE_OBS_DIM + 4,),
                dtype=np.float32,
            ),
            'success': gym.spaces.Box(low=0, high=1, shape=(1,), dtype=bool),
            'steps': gym.spaces.Box(low=0, high=np.inf, shape=(1,), dtype=np.int64),
        })

        if self.use_primitives and len(self.primitives) > 0:
            self.action_space = gym.spaces.Discrete(len(self.primitives))
        else:
            self.action_space = self.env.action_space

    def current_observation(self):
        """Return base state plus follow-task lead-vehicle features."""
        obs = self.env.obs()
        vehicle_state = getattr(self.env, 'vehicle_state', {}) or {}
        goal_info = np.zeros(4, dtype=np.float32)

        if self.task_mode == 'follow':
            lead = self.env._get_lead_vehicle_info() if hasattr(self.env, '_get_lead_vehicle_info') else None
            ego_speed = float(vehicle_state.get('speed', 0.0))
            if lead is not None:
                dist = float(lead.get('distance', 50.0))
                lead_speed = float(lead.get('speed', ego_speed))
                rel_speed = lead_speed - ego_speed
                goal_info[0] = np.clip(dist / 50.0, 0.0, 2.0)
                goal_info[1] = np.clip(rel_speed / 15.0, -2.0, 2.0)

        return {
            'obs': np.concatenate([obs[:self.PRIMITIVE_OBS_DIM], goal_info]).astype(np.float32),
            'steps': np.array([self.executed_timesteps], dtype=np.int64),
            'success': np.array([self.success], dtype=bool),
        }

    def reset(self, seed=None, options=None):
        result = super().reset(seed=seed, options=options)
        if isinstance(result, tuple):
            _, info = result
        else:
            info = {}
        self.executed_timesteps = 0
        self.success = False
        return self.current_observation(), info

    def _translate_primitive(self, action):
        """Map a high-level discrete action through the selected primitive."""
        if isinstance(action, (np.ndarray, np.generic)):
            action = int(action.item() if action.size == 1 else action[0])
        elif hasattr(action, 'item'):
            action = int(action.item())
        else:
            action = int(action)

        if not self.use_primitives or not self.primitives or len(self.primitives) <= action or self.primitives[action] is None:
            return 1
        ob = self.env.obs()
        primitive_ob = ob[:self.PRIMITIVE_OBS_DIM]
        primitive_action, _ = self.primitives[action].predict(primitive_ob, deterministic=True)
        return primitive_action

    @staticmethod
    def _labels_from_info(info, fallback_events=None):
        labels = set(info.get('propositions', []) or [])
        labels.update(info.get('ltl_ap', []) or [])
        if not labels and isinstance(fallback_events, list):
            labels.update(fallback_events)
        elif not labels and isinstance(fallback_events, str) and fallback_events:
            labels.add(fallback_events)
        return labels

    def step(self, action):
        if self.use_primitives:
            action = self._translate_primitive(action)

        result = self.env.step(action)
        if len(result) == 5:
            _, original_reward, terminated, truncated, env_info = result
            env_done = terminated or truncated
        else:
            _, original_reward, env_done, env_info = result
            terminated = env_done
            truncated = False

        self.executed_timesteps += 1
        truth_assignment = self.env.get_events() if hasattr(self.env, 'get_events') else []
        labels = self._labels_from_info(env_info, truth_assignment)

        reward = 0.01
        collision = 'collision' in labels
        if collision:
            reward -= 10.0
        if 'safe_distance' in labels:
            reward += 1.0
        if 'too_close' in labels:
            reward -= 1.0
        if 'lane_center' in labels:
            reward += 0.1

        reward += 0.05 * float(original_reward)

        terminated = bool(env_done or collision)
        truncated = bool(self.executed_timesteps >= self.max_timesteps and not terminated)
        self.success = bool(self.task_mode == 'follow' and not collision)

        props_list = list(env_info.get('propositions', []) or [])
        if not props_list:
            props_list = list(labels)
        info = {
            'proposition': None,
            'task': 'plain_follow',
            'propositions': props_list,
            'zone': props_list[0] if props_list else '',
            **env_info,
        }
        return self.current_observation(), reward, terminated, truncated, info

def main(args):
    device = torch.device(args.device)
    timeout = args.max_steps if getattr(args, 'max_steps', None) is not None else args.timeout
    total_timesteps = args.total_timesteps
    num_cpus = args.num_cpus
    seed = args.seed
    exp_name = args.exp_name
    simulator = args.simulator
    baseline_plain = getattr(args, 'baseline_plain', False)
    if baseline_plain and exp_name == 'driving_exp' and not getattr(args, 'save_path', None):
        exp_name = 'plain_follow_baseline'
    
    primitives_mode = getattr(args, 'primitives_mode', 'essential')
    task_mode = getattr(args, 'task_mode', 'waypoint')
    goal_repr = getattr(args, 'goal_repr', 'legacy')
    gcrl_waypoint_all = getattr(args, 'gcrl_waypoint_all_goals', False)
    if goal_repr == 'gcrl' and task_mode == 'waypoint' and not gcrl_waypoint_all:
        goals_representation = get_gcrl_waypoint_goal_representation()
    elif goal_repr == 'gcrl':
        goals_representation = get_gcrl_goal_representation()
    else:
        goals_representation = get_driving_goal_representation()
    primitives_path = f'models/primitives/{simulator}'
    forward_injection = getattr(args, 'forward_injection_prob', 0.8)
    timeout_penalty = getattr(args, 'timeout_penalty', -0.5)
    ent_coef = getattr(args, 'ent_coef', 0.2)
    learning_rate_arg = getattr(args, 'learning_rate', None)
    if baseline_plain:
        if learning_rate_arg is None:
            learning_rate_arg = 1e-4
        if float(ent_coef) == 0.2:
            ent_coef = 0.01
        if getattr(args, 'ppo_rollout_steps', None) is None:
            args.ppo_rollout_steps = 10000
        if getattr(args, 'early_stop_threshold', None) is None:
            args.early_stop_threshold = 0.0
        args.no_early_stop = True
    goal_distance = getattr(args, 'goal_distance', 50)
    waypoint_ltl_min_steps = int(getattr(args, 'waypoint_ltl_min_steps', 8))
    env_config = {'task_mode': task_mode}
    gt = getattr(args, 'goal_threshold', None)
    if gt is not None:
        env_config['goal_threshold'] = float(gt)
    elif goal_repr == 'gcrl' and task_mode == 'waypoint':
        env_config['goal_threshold'] = 2.0

    if task_mode in ('follow', 'waypoint'):
        env_config['vehicles_count'] = int(getattr(args, 'vehicles_count', 20))
    if getattr(args, 'lead_vehicle_random_behavior', False):
        env_config['lead_vehicle_random_behavior'] = True
    baseline_use_primitives = True if baseline_plain else args.use_primitives

    def _make_base_env():
        return AutonomousDrivingEnv(
            simulator_type=simulator,
            max_steps=timeout,
            goal_distance_ahead=float(goal_distance),
            config=env_config,
        )

    def _make_train_env(forward_injection_prob=forward_injection):
        if baseline_plain:
            return DrivingBaselineEnv(
                env=_make_base_env(),
                primitives_path=primitives_path,
                use_primitives=baseline_use_primitives,
                device=device,
                max_timesteps=timeout,
                task_mode=task_mode,
                primitives_mode=primitives_mode,
            )
        return DrivingGoalEnv(
            env=_make_base_env(),
            primitives_path=primitives_path if args.use_primitives else None,
            goals_representation=goals_representation,
            use_primitives=args.use_primitives,
            rewards=[0, 1],
            device=device,
            max_timesteps=timeout,
            primitives_mode=primitives_mode,
            forward_injection_prob=forward_injection_prob,
            timeout_penalty=timeout_penalty,
            task_mode=task_mode,
            goal_repr=goal_repr,
            waypoint_ltl_success_min_steps=waypoint_ltl_min_steps,
        )

    env_fn = lambda: _make_train_env(forward_injection)
    
    env = make_vec_env(env_fn, n_envs=num_cpus, seed=seed, vec_env_cls=DummyVecEnv)
    

    def lr_schedule_piecewise(progress_remaining):
        """Keep the initial learning rate high, then decay linearly."""
        if progress_remaining > 0.8:
            return 0.0003

        return 0.00003 + 0.00027 * (progress_remaining / 0.8)

    lr_for_ppo = float(learning_rate_arg) if learning_rate_arg is not None else lr_schedule_piecewise
    

    from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
    
    class CustomCombinedExtractor(BaseFeaturesExtractor):
        """Feature extractor for Dict observations that only encodes obs."""
        def __init__(self, observation_space: gym.spaces.Dict):
            super().__init__(observation_space, features_dim=1)
            
            extractors = {}
            total_concat_size = 0
            
            for key, subspace in observation_space.spaces.items():
                if key == 'obs':
                    extractors[key] = nn.Linear(subspace.shape[0], 100)
                    total_concat_size += 100
            
            self.extractors = nn.ModuleDict(extractors)
            self._features_dim = total_concat_size
        
        def forward(self, observations) -> torch.Tensor:
            encoded_tensor_list = []
            for key, extractor in self.extractors.items():
                encoded_tensor_list.append(extractor(observations[key]))
            return torch.cat(encoded_tensor_list, dim=1)
    
    save_path_arg = getattr(args, 'save_path', None)
    log_path = save_path_arg if save_path_arg else f'logs/ppo/{exp_name}/'
    new_logger = configure(log_path, ['stdout', 'csv'])

    eval_log_path = log_path
    eval_env_fn = lambda: _make_train_env(0.0)
    eval_env = make_vec_env(eval_env_fn, vec_env_cls=DummyVecEnv)
    eval_freq = max(10000, total_timesteps // 15)

    est = getattr(args, "early_stop_threshold", None)
    if est is None:
        _reward_stop_thr = 500
        stop_on_reward = True
    elif float(est) <= 0.0:
        _reward_stop_thr = None
        stop_on_reward = False
    else:
        _reward_stop_thr = float(est)
        stop_on_reward = True
    stop_callback = (
        StopTrainingOnRewardThreshold(reward_threshold=_reward_stop_thr, verbose=1)
        if stop_on_reward
        else None
    )
    no_early_stop = getattr(args, 'no_early_stop', False)

    disable_all_eval_early_stop = est is not None and float(est) <= 0.0
    use_degradation_stop = (not no_early_stop) and (not disable_all_eval_early_stop)
    if use_degradation_stop:
        eval_callback = EvalCallbackWithStop(
            eval_env=eval_env,
            best_model_save_path=eval_log_path,
            log_path=eval_log_path,
            eval_freq=eval_freq,
            n_eval_episodes=10,
            deterministic=True,
            callback_on_new_best=stop_callback,
            min_fraction=0.85,
            patience=2,
        )
    else:
        eval_callback = EvalCallback(
            eval_env=eval_env,
            best_model_save_path=eval_log_path,
            log_path=eval_log_path,
            eval_freq=eval_freq,
            n_eval_episodes=10,
            deterministic=True,
            callback_on_new_best=stop_callback,
        )
    progress_callback = ProgressCallback(total_timesteps=total_timesteps)
    callback = CallbackList([progress_callback, eval_callback])

    load_from = getattr(args, 'load_from', None)
    if load_from:
        cand = [load_from, load_from + '.zip', os.path.join(load_from, 'best_model.zip')]
        load_path = next((p for p in cand if os.path.isfile(p)), None)
        if not load_path:
            raise FileNotFoundError(f"预训练模型不存在: {load_from}，尝试过 {cand}")
        print(f"\n[PreTrain] 从 {load_path} 加载，继续训练 {total_timesteps:,} 步...")
        model = PPO.load(load_path, env=env, device=device)
        if learning_rate_arg is not None:
            model.learning_rate = float(learning_rate_arg)
    else:
        ppo_rollout = getattr(args, 'ppo_rollout_steps', None)
        n_steps_ppo = int(ppo_rollout) if ppo_rollout is not None else int(10000 / num_cpus)
        n_steps_ppo = max(128, n_steps_ppo)
        max_gn = float(getattr(args, 'max_grad_norm', 0.5))
        model = PPO(
            policy='MultiInputPolicy',
            policy_kwargs=dict(
                activation_fn=nn.ReLU,
                net_arch=[512, 1024, 256],
                features_extractor_class=CustomCombinedExtractor,
            ),
            env=env,
            verbose=1,
            learning_rate=lr_for_ppo,
            gamma=0.998,
            n_epochs=5,
            n_steps=n_steps_ppo,
            batch_size=200,
            ent_coef=ent_coef,
            max_grad_norm=max_gn,
            device=device,
        )
    model.set_logger(new_logger)

    print(f"\n{'='*60}")
    print(f"Starting training..." + (" (从预训练继续)" if load_from else ""))
    print(f"Total timesteps: {total_timesteps:,}")
    print(f"Device: {device}")
    _vc = env_config.get('vehicles_count')
    _vc_s = f", highway vehicles_count: {_vc}" if _vc is not None else ""
    mode_name = "plain PPO baseline" if baseline_plain else "goal-conditioned PPO"
    print(f"Mode: {mode_name}")
    print(f"Task: {task_mode}, goal_repr: {goal_repr}, Primitives: {primitives_mode}, forward_injection: {forward_injection}, timeout_penalty: {timeout_penalty}, ent_coef: {ent_coef}, goal_distance: {goal_distance}m{_vc_s}")
    if goal_repr == 'gcrl' and task_mode == 'waypoint' and not gcrl_waypoint_all:
        print("GCRL waypoint: 仅训练目标 destination_reached（避免 9 命题轮换导致策略崩溃）。完整轮换请加 --gcrl_waypoint_all_goals")
    if task_mode == 'waypoint':
        if goal_repr == 'gcrl':
            wms = int(getattr(args, 'waypoint_ltl_min_steps', 8))
            print(
                f"Waypoint (GCRL): episode **提前结束** + 稀疏成功 = **ltl 放宽到达区**（与验证/safety 一致）"
                f"且高层步数 ≥ {wms}；底层 destination 命题仍用严格 _check_destination。"
            )
        else:
            print(
                "Waypoint (legacy): episode 结束与成功见命题 / _check_destination（见 AutonomousDrivingEnv）。"
            )
        print(
            "  每步回报仍含 distance_reward + forward_bonus；eval mean_reward 高不完全等价于「验证成功率」。"
        )
    if learning_rate_arg is not None:
        print(f"Learning rate: constant {learning_rate_arg} (--learning_rate)")
    elif not load_from:
        print(f"Learning rate: piecewise 3e-4 (first 20% steps) then linear decay to 3e-5 (default)")
    _nsp = int(getattr(args, 'ppo_rollout_steps', None) or int(10000 / num_cpus))
    print(f"n_steps: {_nsp} (will output every {_nsp} env steps per rollout)")
    print(f"Eval frequency: {eval_freq} steps")
    if stop_on_reward:
        print(f"Reward early stop: eval mean_reward >= {_reward_stop_thr} → end training")
    else:
        print("Reward early stop: off (--early_stop_threshold <= 0)")
    if disable_all_eval_early_stop:
        print("Eval-degradation early stop: off (--early_stop_threshold <= 0)")
    elif no_early_stop:
        print("Eval-degradation early stop: off (--no_early_stop)")
    else:
        print("Eval-degradation early stop: on (eval < 85% of best for 2 consecutive evals → stop)")
    print(f"{'='*60}\n")

    model.learn(total_timesteps=total_timesteps, callback=callback)
    model.save(f'models/goal-conditioned/{exp_name}')

if __name__ == '__main__':
    import os
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', type=str, default='cpu',
                       help='Device to use for training (cuda, cuda:0, cpu). Note: PPO with MLP policy is usually faster on CPU')
    parser.add_argument('--timeout', type=int, default=1000)
    parser.add_argument('--max_steps', type=int, default=None,
                       help='Alias for --timeout; useful for matching verification commands')
    parser.add_argument('--total_timesteps', type=int, default=200000,
                       help='总训练步数。默认 200000。快速试跑可 50000~100000')
    parser.add_argument('--num_cpus', type=int, default=1)
    parser.add_argument('--seed', type=int, default=123)
    parser.add_argument('--exp_name', type=str, default='driving_exp')
    parser.add_argument('--save_path', type=str, default=None,
                       help='Directory for PPO logs and EvalCallback best_model.zip. Defaults to logs/ppo/<exp_name>/')
    parser.add_argument('--baseline_plain', action='store_true',
                       help='Train a non-LTL plain PPO baseline without goal vector or formula embedding.')
    parser.add_argument('--simulator', type=str, default='highway',
                       choices=['highway', 'carla', 'sumo'])
    parser.add_argument('--use_primitives', action='store_true', default=False)
    parser.add_argument('--primitives_mode', type=str, default='essential',
                       choices=['essential', 'all'],
                       help='essential=仅forward/left/right(更易学习), all=5个原语')
    parser.add_argument('--forward_injection_prob', type=float, default=0.8,
                       help='训练时目标在前方强制选 forward 的概率（仅 waypoint 任务）。默认 0.8；评估时恒为 0')
    parser.add_argument('--timeout_penalty', type=float, default=-0.5,
                       help='episode 因步数用尽且未到达目标时的惩罚，使“混到结束”不如“到达”(默认-0.5，0=关闭)')
    parser.add_argument('--learning_rate', type=float, default=None,
                       help='PPO 学习率。默认 None=分段调度(约 3e-4→3e-5)；稀疏奖励+primitive 发散时可试常数 1e-4')
    parser.add_argument('--ent_coef', type=float, default=0.2,
                       help='PPO 熵系数。默认 0.2；clip/approx_kl 爆炸、熵过快塌缩时可试 0.01~0.05')
    parser.add_argument('--goal_distance', type=float, default=50,
                       help='目标点在前方多少米（默认50）。waypoint 任务用；follow 时忽略')
    parser.add_argument('--task_mode', type=str, default='follow', choices=['waypoint', 'follow'],
                       help='waypoint=到达前方航点, follow=安全跟车，默认 follow')
    parser.add_argument('--goal_repr', type=str, default='legacy', choices=['legacy', 'gcrl'],
                       help='gcrl=论文原子命题+info[ltl_ap]判定成功；legacy=原命题集合')
    parser.add_argument('--gcrl_waypoint_all_goals', action='store_true',
                       help='gcrl+waypoint 时使用全部 9 个命题轮换（默认关闭，仅训 destination_reached）')
    parser.add_argument('--goal_threshold', type=float, default=None,
                       help='到达航点的距离阈值(米)。默认 None；gcrl+waypoint 时若未指定则用 2m')
    parser.add_argument('--waypoint_ltl_min_steps', type=int, default=8,
                       help='GCRL+waypoint：放宽到达判成功/结束所需最少高层步数（与 safety_verification 一致，默认 8）')
    parser.add_argument('--ppo_rollout_steps', type=int, default=None,
                       help='PPO 每轮采集步数 n_steps。默认 10000/num_cpus；短训或 KL/loss 爆炸时可试 2048～4096')
    parser.add_argument('--max_grad_norm', type=float, default=0.5,
                       help='PPO 梯度裁剪（SB3 默认 0.5）；发散时可略减至 0.3')
    parser.add_argument('--lead_vehicle_random_behavior', action='store_true',
                       help='跟车时前车随机加减速，迫使策略学会避让')
    parser.add_argument('--vehicles_count', type=int, default=20,
                       help='highway 场景车辆总数。跟车常用 2；waypoint 亦生效（车少则去目标更简单，可试 2～5；过小时视 highway-env 版本可能报错）')
    parser.add_argument('--early_stop_threshold', type=float, default=None,
                       help='评估 mean_reward ≥ 该值时提前结束训练。默认 None=500；设为 0 或负数则关闭奖励早停，并同时关闭 eval 退化早停（跑满 total_timesteps）')
    parser.add_argument('--no_early_stop', action='store_true',
                       help='仅关闭 eval 退化早停（eval 低于历史最佳 85%% 连续 2 次即停）。若已设 --early_stop_threshold<=0 则无需再加此项')
    parser.add_argument('--load_from', type=str, default=None,
                       help='从已有模型继续训练（预训练）。路径可为 best_model.zip 或目录 logs/ppo/exp_name')
    args = parser.parse_args()
    
    seed = args.seed
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    
    main(args)


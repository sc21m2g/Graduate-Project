"""Run safety, LTL, robustness, and event-based verification for trained policies."""

import random
import re
import numpy as np
import torch
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, asdict
from collections import defaultdict
import json
import os
from datetime import datetime

def _set_seed(seed: int):
    """Set all RNGs used by verification rollouts."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

from envs import AutonomousDrivingEnv
from train_agent import DrivingGoalEnv
from gcrl_ltl.labels import waypoint_destination_reached

@dataclass
class SafetyMetrics:
    """Aggregate rates and counts collected during verification."""
    collision_rate: float = 0.0
    red_light_violation_rate: float = 0.0
    speed_limit_violation_rate: float = 0.0
    lane_violation_rate: float = 0.0
    task_success_rate: float = 0.0
    ltl_satisfaction_rate: float = 0.0
    average_episode_length: float = 0.0
    total_episodes: int = 0
    total_collisions: int = 0
    total_red_light_violations: int = 0
    total_speed_violations: int = 0
    total_lane_violations: int = 0
    total_successes: int = 0
    total_ltl_satisfied: int = 0

# Avoid counting reset-time waypoint labels as successful arrivals.
MIN_WAYPOINT_SUCCESS_STEPS = 8

def print_waypoint_success_legend(base_env, goal_repr: str, task_mode: str) -> None:
    if task_mode != 'waypoint':
        return
    print("\n" + "=" * 60)
    print("【waypoint：任务成功 / LTL 在验证里到底看什么】")
    print("=" * 60)
    print(
        f"  本脚本「任务成功率」与含 F(destination_reached) 的 LTL：在 **第 {MIN_WAYPOINT_SUCCESS_STEPS} 步及以后**，"
        "若当前位置落在与 info['ltl_ap'] 一致的「放宽到达区」内，则算到达。"
    )
    st = getattr(base_env, "simulator_type", "")
    if st == "highway":
        rd = float(getattr(base_env, "_ltl_dest_radius_m", 2.0))
        lat = float(getattr(base_env, "_waypoint_dest_lateral_max_m", 5.0))
        m = float(getattr(base_env, "_waypoint_dest_discrete_margin_s", 1.0))
        cap = float(getattr(base_env, "_waypoint_dest_long_cap_m", 40.0))
        gt = float(getattr(base_env, "goal_threshold", 2.0))
        print(
            f"  · highway 放宽区（与 ltl_ap / F(·) 对齐）：纵向 |Δx| ≤ min(cap, max({rd}m, v×{m}s))，"
            f"横向 |Δy| ≤ {lat} m（v 为当前 speed）。cap={cap} m。"
        )
        print(
            f"  · 底层 AutonomousDrivingEnv：命题 destination 与 _is_done() 仍用 **严格** _check_destination()："
            f"纵向半宽 goal_threshold={gt} m（无 v×Δt），横向 ≤ {lat} m。"
        )
        print(
            "  · train_agent.DrivingGoalEnv（gcrl+waypoint）：**提前结束 episode + 稀疏成功** 与验证一致，"
            "用 **放宽** _check_destination_ltl_relaxed() + 高层步数 ≥ N（默认与下方 MIN 一致）。"
        )
        print(
            "  · 因此：eval 的 mean_reward 主要靠 distance_reward + forward_bonus，**不要求**进入放宽窗；"
            "若训练 rollout 的 ep_len 长期贴 max_steps，验证「到达」成功率往往仍接近 0%。"
        )
    else:
        print("  · 非 highway：到达以欧氏距离 < ltl_dest_radius 为准（见 gcrl_ltl.labels）。")
    if goal_repr == "gcrl":
        print("  · GCRL waypoint：goal 向量固定为 destination_reached（与 train_agent 一致）。")
    print("=" * 60 + "\n")

class SafetyVerifier:
    """Run verification suites against one trained policy and environment."""
    
    def __init__(
        self,
        model,
        env,
        device='cpu',
        task_mode: str = 'waypoint',
        goal_repr: str = 'legacy',
        debug_print_ltl: bool = False,
        debug_episodes: int = 2,
        debug_steps: int = 30,
    ):
        self.model = model
        self.env = env
        self.device = device
        self.task_mode = task_mode
        self.goal_repr = goal_repr
        self.metrics = SafetyMetrics()
        self.episode_logs = []
        self.follow_event_metrics = None
        self.robustness_results = None
        self.edge_case_results = None
        self.ltl_suite_stats: Optional[List[Dict]] = None

        self.debug_print_ltl = bool(debug_print_ltl)
        self.debug_episodes = int(debug_episodes)
        self.debug_steps = int(debug_steps)

    def _unwrap_autonomous_env(self):
        """Walk through wrappers until the base AutonomousDrivingEnv is found."""
        e = self.env
        for _ in range(10):
            if e is None:
                return None
            if e.__class__.__name__ == 'AutonomousDrivingEnv':
                return e
            e = getattr(e, 'env', None)
        return None

    def _format_debug_labels(self, info: dict) -> str:
        ltl_ap = info.get('ltl_ap', None)
        propositions = info.get('propositions', None)
        return f"ltl_ap={ltl_ap} | propositions={propositions}"

    def _maybe_print_debug_ltl(self, episode_idx: int, step_idx: int, info: dict, when: str = "step") -> None:
        if not self.debug_print_ltl:
            return
        if episode_idx >= self.debug_episodes:
            return
        if step_idx >= self.debug_steps:
            return

        if when == "reset":
            print(f"[DEBUG][reset][ep={episode_idx}] {self._format_debug_labels(info)}")
        else:
            print(f"[DEBUG][step][ep={episode_idx}][t={step_idx}] {self._format_debug_labels(info)}")

    def _waypoint_destination_reached_now(self) -> bool:
        """Use the same relaxed waypoint geometry as the GCRL labels."""
        base = self._unwrap_autonomous_env()
        if base is None or getattr(base, 'goal_position', None) is None:
            return False
        vs = getattr(base, 'vehicle_state', None) or {}
        g = base.goal_position
        gt = float(getattr(base, 'goal_threshold', 20.0))
        spd = float(vs.get('speed', 0.0))

        return waypoint_destination_reached(
            float(vs.get('x', 0)),
            float(vs.get('y', 0)),
            float(g[0]),
            float(g[1]),
            simulator_type=getattr(base, 'simulator_type', 'highway'),
            longitudinal_m=float(getattr(base, '_ltl_dest_radius_m', gt)),
            lateral_max_m=float(getattr(base, '_waypoint_dest_lateral_max_m', 5.0)),
            euclidean_radius_m=float(getattr(base, '_ltl_dest_radius_m', gt)),
            speed_ms=spd,
            discrete_time_margin_s=float(getattr(base, '_waypoint_dest_discrete_margin_s', 1.0)),
            longitudinal_cap_m=float(getattr(base, '_waypoint_dest_long_cap_m', 40.0)),
            use_discrete_margin=True,
        )

    def _waypoint_geom_reached_ok(self, episode_length: int) -> bool:
        if self.task_mode != 'waypoint':
            return False
        if episode_length < MIN_WAYPOINT_SUCCESS_STEPS:
            return False
        return self._waypoint_destination_reached_now()
    
    def verify_basic_safety(self, num_episodes: int = 100) -> SafetyMetrics:
        """Roll out episodes and compute core safety and success rates."""
        print(f"开始基本安全验证，测试 {num_episodes} 个episodes...")

        if self.debug_print_ltl:
            print(
                f"[DEBUG] 已启用 LTL/proposition 打印：前 {self.debug_episodes} 个 episode，"
                f"每个最多打印前 {self.debug_steps} 步。"
            )

        self.metrics = SafetyMetrics()
        self.metrics.total_episodes = num_episodes

        for episode in range(num_episodes):
            obs, info = self.env.reset()
            episode_length = 0
            episode_collisions = 0
            episode_red_light = 0
            episode_speed_violations = 0
            episode_lane_violations = 0

            self._maybe_print_debug_ltl(episode, 0, info, when="reset")

            done = False
            while not done:

                action, _ = self.model.predict(obs, deterministic=True)

                result = self.env.step(action)
                if len(result) == 5:
                    obs, reward, terminated, truncated, info = result
                    done = terminated or truncated
                else:
                    obs, reward, done, info = result

                episode_length += 1

                self._maybe_print_debug_ltl(episode, episode_length, info, when="step")

                if episode_length % 50 == 0:
                    print(f"    Episode {episode + 1}/{num_episodes}: 步数 {episode_length}...", end='\r', flush=True)

                propositions = info.get('propositions', [])

                if 'collision' in propositions:
                    episode_collisions += 1
                    self.metrics.total_collisions += 1

                if 'red_light' in propositions:
                    episode_red_light += 1

                if 'speed_limit' in propositions:
                    episode_speed_violations += 1
                    self.metrics.total_speed_violations += 1

                if 'lane_change' in propositions and episode_length > 10:
                    # Ignore early lane changes caused by reset settling.
                    episode_lane_violations += 1
                    self.metrics.total_lane_violations += 1

                if self.task_mode == 'waypoint' and self._waypoint_geom_reached_ok(episode_length):
                    self.metrics.total_successes += 1
                    break

                max_steps = getattr(self.env, 'max_steps', None)
                if max_steps is None:

                    max_steps = getattr(self.env.env, 'max_steps', 1000)
                if episode_length >= max_steps:
                    break

            self.metrics.average_episode_length += episode_length

            if self.task_mode == 'follow' and episode_collisions == 0:
                self.metrics.total_successes += 1

            if episode_red_light > 0:
                self.metrics.total_red_light_violations += 1

            if self.task_mode == 'follow':
                ep_success = (episode_collisions == 0)
            else:
                ep_success = self._waypoint_geom_reached_ok(episode_length)
            self.episode_logs.append({
                'episode': episode,
                'length': episode_length,
                'collisions': episode_collisions,
                'red_light_violations': episode_red_light,
                'speed_violations': episode_speed_violations,
                'lane_violations': episode_lane_violations,
                'success': ep_success
            })

            print(f"  完成 {episode + 1}/{num_episodes} episodes (长度: {episode_length}, 碰撞: {episode_collisions}, 成功: {ep_success})")

        self.metrics.collision_rate = self.metrics.total_collisions / num_episodes
        self.metrics.red_light_violation_rate = self.metrics.total_red_light_violations / num_episodes
        self.metrics.speed_limit_violation_rate = self.metrics.total_speed_violations / num_episodes
        self.metrics.lane_violation_rate = self.metrics.total_lane_violations / num_episodes
        self.metrics.task_success_rate = self.metrics.total_successes / num_episodes
        self.metrics.average_episode_length /= num_episodes

        return self.metrics

    def verify_follow_brake_accel_event(
        self,
        num_episodes: int = 50,
        max_steps: int = 500,
        brake_step: int = 200,
        accel_step: int = 400,
        decel_window: int = 30,
        accel_window: int = 60,
        min_speed_drop: float = 1.0,
        min_speed_rise: float = 1.0,
    ) -> Dict:
        assert self.task_mode == 'follow', "该事件测试仅适用于 follow 任务"
        print(f"开始跟车事件测试：{num_episodes}局，每局{max_steps}步；{brake_step}步急刹，{accel_step}步加速。")

        collisions = 0
        decel_success = 0
        accel_success = 0
        min_dist_list = []
        end_dist_list = []
        valid_episodes = 0
        valid_decel_den = 0
        valid_accel_den = 0

        for episode in range(num_episodes):
            obs, info = self.env.reset()
            done = False
            steps = 0
            ep_collision = False
            ego_speeds = []
            lead_speeds = []
            lead_dists = []

            base_env = getattr(self.env, 'env', None) or self.env

            while not done and steps < max_steps:
                action, _ = self.model.predict(obs, deterministic=True)
                result = self.env.step(action)
                if len(result) == 5:
                    obs, reward, terminated, truncated, info = result
                    done = terminated or truncated
                else:
                    obs, reward, done, info = result

                vs = info.get('vehicle_state', {}) or {}
                ego_speed = float(vs.get('speed', 0.0))
                ego_speeds.append(ego_speed)

                lead = None
                if hasattr(base_env, '_get_lead_vehicle_info'):
                    lead = base_env._get_lead_vehicle_info()
                if lead is not None and lead.get('same_lane', False):
                    lead_dists.append(float(lead.get('distance', np.inf)))
                    lead_speeds.append(float(lead.get('speed', 0.0)))
                else:
                    lead_dists.append(np.inf)
                    lead_speeds.append(0.0)

                propositions = info.get('propositions', [])
                if 'collision' in propositions:
                    ep_collision = True
                    collisions += 1

                steps += 1

            ep_min_dist = float(np.min(lead_dists)) if len(lead_dists) > 0 else float('inf')
            min_dist_list.append(ep_min_dist)
            ep_end_dist = float(lead_dists[-1]) if len(lead_dists) > 0 else float('inf')
            end_dist_list.append(ep_end_dist)

            ep_has_lead = bool(np.isfinite(ep_min_dist))
            if ep_has_lead:
                valid_episodes += 1

            decel_ok = False
            if ep_has_lead and len(ego_speeds) >= brake_step + 1:
                pre = ego_speeds[max(0, brake_step - 2)]
                post_min = float(np.min(ego_speeds[brake_step:min(len(ego_speeds), brake_step + decel_window)]))
                decel_ok = (post_min <= pre - float(min_speed_drop))
                valid_decel_den += 1
            if decel_ok and not ep_collision:
                decel_success += 1

            accel_ok = False
            if ep_has_lead and len(ego_speeds) >= accel_step + 1:
                pre = ego_speeds[max(0, accel_step - 2)]
                post_max = float(np.max(ego_speeds[accel_step:min(len(ego_speeds), accel_step + accel_window)]))
                d0 = float(lead_dists[accel_step - 1]) if accel_step - 1 < len(lead_dists) else float('inf')
                d1 = float(lead_dists[min(len(lead_dists) - 1, accel_step + accel_window - 1)]) if len(lead_dists) > 0 else float('inf')

                safe_max = float(getattr(base_env, 'safe_distance_max', 50.0))
                if d0 <= safe_max:
                    accel_ok = (post_max >= pre + float(min_speed_rise)) or (d1 <= d0 + 2.0)
                else:
                    accel_ok = (post_max >= pre + float(min_speed_rise)) and (d1 <= d0 + 2.0)
                valid_accel_den += 1
            if accel_ok and not ep_collision:
                accel_success += 1

            print(
                f"  完成 {episode + 1}/{num_episodes} episodes "
                f"(碰撞:{ep_collision}, min_dist:{ep_min_dist:.1f}m, "
                f"decel_ok:{decel_ok}, accel_ok:{accel_ok})"
            )

        finite_min = [x for x in min_dist_list if np.isfinite(x)]
        finite_end = [x for x in end_dist_list if np.isfinite(x)]

        self.follow_event_metrics = {
            'num_episodes': int(num_episodes),
            'max_steps': int(max_steps),
            'brake_step': int(brake_step),
            'accel_step': int(accel_step),
            'collision_rate': float(collisions) / float(num_episodes),
            'lead_present_rate': float(valid_episodes) / float(num_episodes),
            'decel_response_rate': float(decel_success) / float(valid_decel_den) if valid_decel_den > 0 else None,
            'accel_follow_rate': float(accel_success) / float(valid_accel_den) if valid_accel_den > 0 else None,
            'min_distance_mean': float(np.mean(finite_min)) if len(finite_min) else None,
            'min_distance_std': float(np.std(finite_min)) if len(finite_min) else None,
            'end_distance_mean': float(np.mean(finite_end)) if len(finite_end) else None,
        }
        return self.follow_event_metrics
    
    def verify_ltl_specifications(
        self,
        ltl_formulas: List[str],
        num_episodes_per_formula: int = 20,
        max_episode_steps: Optional[int] = None,
    ) -> Dict[str, float]:
        print(f"开始LTL规范验证...")
        if 'G(!red_light)' in ltl_formulas:
            try:
                base = getattr(self.env, 'env', None)
                sim = getattr(getattr(base, 'simulator', None), 'red_light_enabled', False)
            except Exception:
                sim = False
            if sim:
                print("  说明: 已启用红绿灯（停止线+红灯时段），G(!red_light) 验证是否有闯红灯。")
            else:
                print("  说明: 未启用红绿灯时 G(!red_light) 恒为真；可用 --red_light 启用红绿灯验证。")
        ltl_results = {}
        suite_stats: List[Dict] = []
        cap = max_episode_steps
        if cap is None:
            base = getattr(self.env, "env", None)
            cap = int(getattr(base, "max_steps", 500)) if base is not None else 500

        for formula in ltl_formulas:
            print(f"  验证公式: {formula}")
            satisfied = 0

            for episode in range(num_episodes_per_formula):
                episode_satisfied = self._verify_ltl_episode(formula, max_steps=cap)

                if episode_satisfied:
                    satisfied += 1
                    self.metrics.total_ltl_satisfied += 1

                if (episode + 1) % 5 == 0:
                    print(f"    完成 {episode + 1}/{num_episodes_per_formula} episodes")
            
            satisfaction_rate = satisfied / num_episodes_per_formula
            ltl_results[formula] = satisfaction_rate
            suite_stats.append(
                {
                    "formula": formula,
                    "satisfied": int(satisfied),
                    "total": int(num_episodes_per_formula),
                    "rate": float(satisfaction_rate),
                }
            )
            print(f"  公式 {formula} 满足率: {satisfaction_rate:.2%}")
        
        self.metrics.ltl_satisfaction_rate = np.mean(list(ltl_results.values()))
        self.ltl_suite_stats = suite_stats
        return ltl_results
    
    @staticmethod
    def _labels_from_info(info: dict) -> set:
        s = set()
        for x in info.get("propositions", []) or []:
            s.add(str(x))
        for x in info.get("ltl_ap", []) or []:
            s.add(str(x))
        return s

    def _verify_ltl_episode(self, formula: str, max_steps: int = 200) -> bool:
        raw = formula.strip()
        norm = raw.replace("&&", "&").replace(" ", "")

        if "&" in norm:
            parts = [p.strip() for p in norm.split("&") if p.strip()]
        else:
            parts = [norm]

        use_structured = all(
            re.fullmatch(
                r"G\(![\w]+\)|G\([\w]+\)|F\([\w]+\)|G\([\w]+->F\([\w]+\)\)",
                p,
            )
            for p in parts
        )

        obs, info = self.env.reset()
        done = False
        reached_destination = False
        had_collision = False
        violated_red_light = False
        episode_length = 0

        g_pos_violated = {i: False for i in range(len(parts))}
        f_reached = {i: False for i in range(len(parts))}
        pending_response = {i: False for i in range(len(parts))}

        def atom_in_labels(atom: str, labels: set) -> bool:
            if atom == "destination":
                return "destination" in labels or "destination_reached" in labels
            return atom in labels

        def apply_labels(labels: set) -> Optional[bool]:
            nonlocal reached_destination, had_collision, violated_red_light
            if self.task_mode == 'waypoint':
                if self._waypoint_geom_reached_ok(episode_length):
                    reached_destination = True
            elif "destination" in labels or "destination_reached" in labels:
                reached_destination = True
            if "collision" in labels:
                had_collision = True
            if "red_light" in labels:
                violated_red_light = True
            if use_structured:
                for i, part in enumerate(parts):
                    m = re.fullmatch(r"G\(!([\w]+)\)", part)
                    if m and m.group(1) in labels:
                        return False
                    m = re.fullmatch(r"G\(([\w]+)->F\(([\w]+)\)\)", part)
                    if m:
                        antecedent = m.group(1)
                        consequent = m.group(2)
                        if atom_in_labels(antecedent, labels):
                            pending_response[i] = True
                        if atom_in_labels(consequent, labels):
                            pending_response[i] = False
                        continue
                    m = re.fullmatch(r"G\(([\w]+)\)", part)
                    if m:
                        if not atom_in_labels(m.group(1), labels):
                            g_pos_violated[i] = True
                        continue
                    m = re.fullmatch(r"F\(([\w]+)\)", part)
                    if m:
                        atom = m.group(1)
                        if atom in ("destination", "destination_reached"):
                            if self.task_mode == "waypoint":
                                if self._waypoint_geom_reached_ok(episode_length):
                                    f_reached[i] = True
                            elif atom_in_labels(atom, labels):
                                f_reached[i] = True
                        elif atom_in_labels(atom, labels):
                            f_reached[i] = True
            else:
                if "G(!collision)" in raw and "collision" in labels:
                    return False
                if "G(!red_light)" in raw and "red_light" in labels:
                    return False
            return None

        r0 = apply_labels(self._labels_from_info(info))
        if r0 is False:
            return False

        while not done and episode_length < max_steps:
            action, _ = self.model.predict(obs, deterministic=True)
            result = self.env.step(action)
            if len(result) == 5:
                obs, reward, terminated, truncated, info = result
                done = terminated or truncated
            else:
                obs, reward, done, info = result

            episode_length += 1
            labels = self._labels_from_info(info)
            rstep = apply_labels(labels)
            if rstep is False:
                return False

        if use_structured:
            for i, part in enumerate(parts):
                if re.fullmatch(r"G\(([\w]+)\)", part):
                    if g_pos_violated.get(i):
                        return False
                if re.fullmatch(r"F\(([\w]+)\)", part):
                    if not f_reached.get(i):
                        return False
                if re.fullmatch(r"G\(([\w]+)->F\(([\w]+)\)\)", part):
                    if pending_response.get(i):
                        return False
            return True

        if "F(destination)" in raw and "G(!collision)" not in raw and "F(destination_reached)" not in raw:
            return reached_destination
        if "F(destination_reached)" in raw and "G(!collision)" not in raw:
            return reached_destination
        if "G(!collision)" in raw and "F(destination)" not in raw and "F(destination_reached)" not in raw:
            return not had_collision
        if ("F(destination)&&G(!collision)" in norm) or ("F(destination)&G(!collision)" in norm):
            return reached_destination and not had_collision
        if ("F(destination_reached)&&G(!collision)" in norm) or ("F(destination_reached)&G(!collision)" in norm):
            return reached_destination and not had_collision
        if "G(!red_light)" in raw:
            return not violated_red_light

        return False
    
    def verify_robustness(self, noise_levels: List[float] = [0.0, 0.1, 0.2, 0.3], 
                         num_episodes: int = 50) -> Dict[float, SafetyMetrics]:
        print(f"开始鲁棒性验证...")
        
        robustness_results = {}
        
        for noise_level in noise_levels:
            print(f"  测试噪声水平: {noise_level}")
            metrics = SafetyMetrics()
            metrics.total_episodes = num_episodes
            
            for episode in range(num_episodes):
                obs, info = self.env.reset()
                done = False
                episode_length = 0
                episode_collisions = 0

                while not done:

                    if isinstance(obs, dict):

                        obs_vector = obs['obs'] if 'obs' in obs else obs

                        noisy_obs_vector = obs_vector + np.random.normal(0, noise_level, obs_vector.shape)

                        noisy_obs = obs.copy()
                        noisy_obs['obs'] = noisy_obs_vector
                    else:

                        noisy_obs = obs + np.random.normal(0, noise_level, obs.shape)
                    

                    action, _ = self.model.predict(noisy_obs, deterministic=True)
                    

                    result = self.env.step(action)
                    if len(result) == 5:
                        obs, reward, terminated, truncated, info = result
                        done = terminated or truncated
                    else:
                        obs, reward, done, info = result
                    

                    propositions = info.get('propositions', [])
                    if 'collision' in propositions:
                        metrics.total_collisions += 1
                        episode_collisions += 1
                    if self.task_mode == 'waypoint' and 'destination' in propositions:
                        metrics.total_successes += 1
                        break
                    
                    episode_length += 1
                    

                    max_steps = getattr(self.env, 'max_steps', None)
                    if max_steps is None:
                        max_steps = getattr(self.env.env, 'max_steps', 200)
                    if episode_length >= max_steps:
                        break

                if self.task_mode == 'follow' and episode_collisions == 0:
                    metrics.total_successes += 1
                

                if (episode + 1) % 10 == 0:
                    print(f"    完成 {episode + 1}/{num_episodes} episodes")
            
            metrics.collision_rate = metrics.total_collisions / num_episodes
            metrics.task_success_rate = metrics.total_successes / num_episodes
            robustness_results[noise_level] = metrics
            
            print(f"    碰撞率: {metrics.collision_rate:.2%}, 成功率: {metrics.task_success_rate:.2%}")
        
        self.robustness_results = robustness_results
        return robustness_results
    
    def verify_edge_cases(self, edge_cases: Dict[str, Dict], num_episodes_per_case: int = 10) -> Dict[str, SafetyMetrics]:
        print(f"开始边界情况验证...")
        print("  （high_speed=自车初速放大；low_visibility=观测缩放后输入策略）")
        edge_case_results = {}

        max_steps = getattr(self.env, 'max_steps', None)
        if max_steps is None:
            max_steps = getattr(getattr(self.env, 'env', None), 'max_steps', 200)

        def _apply_visibility(obs, visibility: float):
            if visibility >= 1.0:
                return obs
            if isinstance(obs, dict) and 'obs' in obs:
                out = obs.copy()
                out['obs'] = np.array(obs['obs'], dtype=np.float64) * visibility
                return out
            return np.array(obs, dtype=np.float64) * visibility

        for case_name, case_config in edge_cases.items():
            print(f"  测试边界情况: {case_name} (config: {case_config})")
            metrics = SafetyMetrics()
            metrics.total_episodes = num_episodes_per_case
            vis = float(case_config.get('visibility', 1.0))
            for episode in range(num_episodes_per_case):
                obs, info = self.env.reset(seed=None, options=case_config)
                obs = _apply_visibility(obs, vis)
                episode_collisions = 0
                done = False
                episode_length = 0
                while not done and episode_length < max_steps:
                    action, _ = self.model.predict(obs, deterministic=True)
                    result = self.env.step(action)
                    if len(result) == 5:
                        obs, reward, terminated, truncated, info = result
                        done = terminated or truncated
                    else:
                        obs, reward, done, info = result
                    obs = _apply_visibility(obs, vis)
                    propositions = info.get('propositions', [])
                    if 'collision' in propositions:
                        metrics.total_collisions += 1
                        episode_collisions += 1
                    if self.task_mode == 'waypoint' and 'destination' in propositions:
                        metrics.total_successes += 1
                        break
                    episode_length += 1

                if self.task_mode == 'follow' and episode_collisions == 0:
                    metrics.total_successes += 1

            metrics.collision_rate = metrics.total_collisions / num_episodes_per_case
            metrics.task_success_rate = metrics.total_successes / num_episodes_per_case
            edge_case_results[case_name] = metrics
            print(f"    碰撞率: {metrics.collision_rate:.2%}, 成功率: {metrics.task_success_rate:.2%}")
        
        self.edge_case_results = edge_case_results
        return edge_case_results
    
    def generate_safety_report(self, output_path: str = 'safety_report.json'):
        report = {
            'timestamp': datetime.now().isoformat(),
            'metrics': {
                'collision_rate': self.metrics.collision_rate,
                'red_light_violation_rate': self.metrics.red_light_violation_rate,
                'speed_limit_violation_rate': self.metrics.speed_limit_violation_rate,
                'lane_violation_rate': self.metrics.lane_violation_rate,
                'task_success_rate': self.metrics.task_success_rate,
                'ltl_satisfaction_rate': self.metrics.ltl_satisfaction_rate,
                'average_episode_length': self.metrics.average_episode_length,
            },
            'summary': {
                'total_episodes': self.metrics.total_episodes,
                'total_collisions': self.metrics.total_collisions,
                'total_red_light_violations': self.metrics.total_red_light_violations,
                'total_speed_violations': self.metrics.total_speed_violations,
                'total_lane_violations': self.metrics.total_lane_violations,
                'total_successes': self.metrics.total_successes,
                'total_ltl_satisfied': self.metrics.total_ltl_satisfied,
            },

            'episode_logs': (
                self.episode_logs
                if len(self.episode_logs) <= 500
                else self.episode_logs[:500]
            ),
        }
        if self.ltl_suite_stats:
            report['ltl_suite_stats'] = self.ltl_suite_stats
        if self.follow_event_metrics is not None:
            report['follow_event_test'] = self.follow_event_metrics
        if self.robustness_results is not None:
            report['robustness'] = {str(k): asdict(v) for k, v in self.robustness_results.items()}
        if self.edge_case_results is not None:
            report['edge_cases'] = {k: asdict(v) for k, v in self.edge_case_results.items()}

        out_dir = os.path.dirname(os.path.abspath(output_path))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

        csv_path = os.path.splitext(output_path)[0] + '.csv'
        metric_items = list(report['metrics'].items())
        if self.ltl_suite_stats:
            for item in self.ltl_suite_stats:
                metric_items.append((f"ltl::{item['formula']}", item['rate']))
        with open(csv_path, 'w', encoding='utf-8') as f:
            f.write("metric,value\n")
            for key, value in metric_items:
                f.write(f"{key},{value}\n")
        
        print(f"安全报告已保存到: {output_path}")
        print(f"CSV summary saved to: {csv_path}")
        return report
    
    def print_summary(self):
        print("\n" + "=" * 60)
        print("安全验证摘要")
        print("=" * 60)
        print(f"总测试episodes: {self.metrics.total_episodes}")
        print(f"碰撞率: {self.metrics.collision_rate:.2%}")
        print(f"闯红灯率: {self.metrics.red_light_violation_rate:.2%}")
        print(f"超速率: {self.metrics.speed_limit_violation_rate:.2%}")
        print(f"车道违规率: {self.metrics.lane_violation_rate:.2%}")
        print(f"任务成功率: {self.metrics.task_success_rate:.2%}")
        print(f"LTL满足率: {self.metrics.ltl_satisfaction_rate:.2%}")
        print(f"平均episode长度: {self.metrics.average_episode_length:.2f}")
        print("=" * 60)

def run_safety_verification(model_path: str, simulator: str = 'highway',
                            num_episodes: int = 100, device: str = 'cpu',
                            task_mode: str = 'waypoint', primitives_mode: str = 'all',
                            vehicles_count: int = None,
                            lead_vehicle_random_behavior: Optional[bool] = None,
                            algorithm: str = 'ppo',
                            max_steps: int = 200,
                            follow_event_test: bool = False,
                            brake_step: int = 200,
                            accel_step: int = 400,
                            lead_speed_low: float = 15.0,
                            lead_speed_high: float = 30.0,
                            full_suite: bool = False,
                            red_light_enabled: bool = False,
                            red_light_stop_offset: float = 80.0,
                            red_light_red_until_step: int = 50,
                            custom_ltl: Optional[List[str]] = None,
                            goal_repr: str = 'legacy',
                            ltl2action_baseline: bool = False,
                            baseline_plain: bool = False,
                            ltl2action_embed_dim: int = 24,
                            ltl2action_seed: Optional[int] = None,
                            report_path: str = 'safety_report.json',
                            debug_print_ltl: bool = False,
                            debug_episodes: int = 2,
                            debug_steps: int = 30):
    from stable_baselines3 import PPO, DQN
    from envs import AutonomousDrivingEnv
    from train_agent import DrivingBaselineEnv, DrivingGoalEnv
    from envs.utils import (
        get_driving_goal_representation,
        get_gcrl_goal_representation,
        get_gcrl_waypoint_goal_representation,
    )

    print(f"加载模型: {model_path} (algorithm={algorithm})")

    possible_paths = [
        model_path,
        f"{model_path}.zip",
        os.path.join(model_path, "best_model.zip"),
    ]
    model_file = None
    for path in possible_paths:
        if os.path.exists(path):
            model_file = path
            break
    if model_file is None:
        raise FileNotFoundError(f"模型路径不存在，尝试了以下路径: {possible_paths}")

    if algorithm.lower() == 'dqn':
        model = DQN.load(model_file, device=device)
    else:
        model = PPO.load(model_file, device=device)
    

    env_config = {'task_mode': task_mode}

    if goal_repr == 'gcrl' and task_mode == 'waypoint':
        env_config['goal_threshold'] = 2.0
    if vehicles_count is not None:
        env_config['vehicles_count'] = vehicles_count
    if lead_vehicle_random_behavior is not None:
        env_config['lead_vehicle_random_behavior'] = lead_vehicle_random_behavior
    if follow_event_test and task_mode == 'follow' and simulator == 'highway':
        env_config['lead_vehicle_behavior'] = 'scripted'
        env_config['lead_brake_step'] = int(brake_step)
        env_config['lead_accel_step'] = int(accel_step)
        env_config['lead_speed_low'] = float(lead_speed_low)
        env_config['lead_speed_high'] = float(lead_speed_high)
    if red_light_enabled and simulator == 'highway':
        env_config['red_light_enabled'] = True
        env_config['red_light_stop_offset'] = float(red_light_stop_offset)
        env_config['red_light_red_until_step'] = int(red_light_red_until_step)
    base_env = AutonomousDrivingEnv(
        simulator_type=simulator,
        max_steps=max_steps,
        goal_distance_ahead=50.0,
        config=env_config
    )
    print_waypoint_success_legend(base_env, goal_repr, task_mode)
    if baseline_plain:
        print("  Using plain PPO baseline environment: no goal vector, no formula embedding.")
        env = DrivingBaselineEnv(
            env=base_env,
            primitives_path=f'models/primitives/{simulator}',
            use_primitives=True,
            device=device,
            max_timesteps=max_steps,
            task_mode=task_mode,
            primitives_mode=primitives_mode,
        )
    else:
        if goal_repr == 'gcrl' and task_mode == 'waypoint':
            goals = get_gcrl_waypoint_goal_representation()
        elif goal_repr == 'gcrl':
            goals = get_gcrl_goal_representation()
        else:
            goals = get_driving_goal_representation()
        env = DrivingGoalEnv(
            env=base_env,
            primitives_path=f'models/primitives/{simulator}',
            goals_representation=goals,
            use_primitives=True,
            device=device,
            max_timesteps=max_steps,
            primitives_mode=primitives_mode,
            task_mode=task_mode,
            goal_repr=goal_repr,
        )
    inner_dim = int(env.observation_space["obs"].shape[0])
    model_dim = int(model.observation_space["obs"].shape[0])

    if model_dim < inner_dim:
        raise ValueError(
            f"模型观测维 {model_dim} < 环境 {inner_dim}：常见为 --goal_repr 与训练不一致（如模型 legacy 而验证用了 gcrl）。"
        )

    if model_dim == inner_dim:
        if ltl2action_baseline:
            print(
                "  提示: 已指定 --ltl2action_baseline，但模型与环境的 obs 维数已一致（如 GCRL 主模型），跳过公式 embedding 包装。"
            )
    elif model_dim > inner_dim:
        if baseline_plain:
            raise ValueError(
                f"Plain baseline env obs={inner_dim}, but model expects obs={model_dim}. "
                "Remove --baseline_plain for GCRL/LTL2Action models, or check --model_path."
            )
        delta = model_dim - inner_dim
        if ltl2action_baseline:
            use_embed = int(ltl2action_embed_dim)
            if inner_dim + use_embed != model_dim:
                raise ValueError(
                    f"观测维无法对齐: 环境 obs={inner_dim}, --ltl2action_embed_dim={use_embed} -> 合计 {inner_dim + use_embed}, "
                    f"模型期望 {model_dim}。请改用 --ltl2action_embed_dim {delta}，或检查 --goal_repr / 模型路径。"
                )
            print(f"  LTL2Action 观测包装 embed_dim={use_embed}（--ltl2action_baseline）")
        else:
            use_embed = delta
            print(
                f"  自动启用 LTL2Action 公式 embedding: 模型需要 obs_dim={model_dim}, 当前 DrivingGoalEnv={inner_dim}, "
                f"已用 embed_dim={use_embed} 包装（与 train_ltl2action_baseline 一致时可显式加 --ltl2action_baseline）。"
            )
        from baselines.ltl2action_wrapper import LTL2ActionFormulaWrapper
        from train_ltl2action_baseline import DEFAULT_LTL_POOL

        _emb_seed = int(ltl2action_seed) if ltl2action_seed is not None else 42
        env = LTL2ActionFormulaWrapper(
            env,
            ltl_pool=DEFAULT_LTL_POOL,
            embed_dim=use_embed,
            seed=_emb_seed,
        )

    verifier = SafetyVerifier(
        model,
        env,
        device=device,
        task_mode=task_mode,
        goal_repr=goal_repr,
        debug_print_ltl=debug_print_ltl,
        debug_episodes=debug_episodes,
        debug_steps=debug_steps,
    )

    if task_mode == 'waypoint' and int(max_steps) < 400:
        print(
            f"  提示: waypoint 验证当前 max_steps={max_steps} 可能偏短（50m 航点常需 400+ 步），"
            f"成功率/LTL 易被低估；建议 --max_steps 500 或 1000。"
        )

    if follow_event_test and task_mode == 'follow':
        print("\n[1/1] 跟车事件测试（急刹/加速）")
        verifier.verify_follow_brake_accel_event(
            num_episodes=num_episodes,
            max_steps=max_steps,
            brake_step=brake_step,
            accel_step=accel_step,
        )
        print("\n生成安全报告...")
        report = verifier.generate_safety_report('safety_report.json')
        return verifier, report

    print("\n[1/4] 基本安全验证" + ("（跟车：成功=无碰撞）" if task_mode == 'follow' else ""))
    verifier.verify_basic_safety(num_episodes=num_episodes)
    

    print("\n[2/4] LTL规范验证")
    if custom_ltl:
        ltl_formulas = list(custom_ltl)
        print(f"  使用命令行指定的 {len(ltl_formulas)} 条公式")
    elif task_mode == 'follow':
        ltl_formulas = [
            'G(!collision)',
            'G(!red_light)',
        ]
    else:
        ltl_formulas = [
            'F(destination)',
            'G(!collision)',
            'F(destination) && G(!collision)',
            'G(!red_light)',
        ]
    n_ltl_eps = num_episodes if custom_ltl else min(20, max(1, num_episodes))
    verifier.verify_ltl_specifications(
        ltl_formulas,
        num_episodes_per_formula=n_ltl_eps,
        max_episode_steps=int(getattr(base_env, 'max_steps', max_steps)),
    )
    
    if full_suite:

        print("\n[3/4] 鲁棒性验证")
        verifier.verify_robustness(noise_levels=[0.0, 0.1, 0.2], num_episodes=30)
        

        print("\n[4/4] 边界情况验证")
        edge_cases = {
            'normal': {},
            'high_speed': {'speed_multiplier': 1.5},
            'low_visibility': {'visibility': 0.5},
        }
        verifier.verify_edge_cases(edge_cases, num_episodes_per_case=10)
    

    print("\n生成安全报告...")
    report = verifier.generate_safety_report(report_path)
    

    verifier.print_summary()
    
    return verifier, report

def run_safety_verification_multi_seed(model_path: str, simulator: str = 'highway',
                                       num_episodes: int = 100, device: str = 'cpu',
                                       task_mode: str = 'waypoint', primitives_mode: str = 'all',
                                       seed: int = 42, num_seeds: int = 5, vehicles_count: int = None,
                                       lead_vehicle_random_behavior: Optional[bool] = None,
                                       algorithm: str = 'ppo',
                                       max_steps: int = 200,
                                       custom_ltl: Optional[List[str]] = None,
                                       goal_repr: str = 'legacy',
                                       ltl2action_baseline: bool = False,
                                       baseline_plain: bool = False,
                                       ltl2action_embed_dim: int = 24,
                                       debug_print_ltl: bool = False,
                                       debug_episodes: int = 2,
                                       debug_steps: int = 30):
    assert num_seeds >= 1
    all_metrics = []

    for i in range(num_seeds):
        run_seed = seed + i
        print("\n" + "=" * 60)
        print(f"  [多 seed 运行 {i+1}/{num_seeds}] 当前 seed = {run_seed}")
        print("=" * 60)
        _set_seed(run_seed)
        verifier, report = run_safety_verification(
            model_path=model_path,
            simulator=simulator,
            num_episodes=num_episodes,
            device=device,
            task_mode=task_mode,
            primitives_mode=primitives_mode,
            vehicles_count=vehicles_count,
            lead_vehicle_random_behavior=lead_vehicle_random_behavior,
            algorithm=algorithm,
            max_steps=max_steps,
            custom_ltl=custom_ltl,
            goal_repr=goal_repr,
            ltl2action_baseline=ltl2action_baseline,
            baseline_plain=baseline_plain,
            ltl2action_embed_dim=ltl2action_embed_dim,
            ltl2action_seed=run_seed,
            debug_print_ltl=debug_print_ltl,
            debug_episodes=debug_episodes,
            debug_steps=debug_steps,
        )
        m = verifier.metrics
        all_metrics.append({
            'seed': run_seed,
            'collision_rate': m.collision_rate,
            'red_light_violation_rate': m.red_light_violation_rate,
            'speed_limit_violation_rate': m.speed_limit_violation_rate,
            'lane_violation_rate': m.lane_violation_rate,
            'task_success_rate': m.task_success_rate,
            'ltl_satisfaction_rate': m.ltl_satisfaction_rate,
            'average_episode_length': m.average_episode_length,
            'total_collisions': m.total_collisions,
            'total_successes': m.total_successes,
        })

    keys_for_mean_std = [
        'collision_rate', 'red_light_violation_rate', 'speed_limit_violation_rate',
        'lane_violation_rate', 'task_success_rate', 'ltl_satisfaction_rate',
        'average_episode_length',
    ]
    summary = {'seeds': [x['seed'] for x in all_metrics], 'runs': all_metrics}
    mean_std = {}
    for k in keys_for_mean_std:
        vals = [r[k] for r in all_metrics]
        mean_std[k] = {
            'mean': float(np.mean(vals)),
            'std': float(np.std(vals)) if len(vals) > 1 else 0.0,
        }
    summary['mean_std'] = mean_std

    print("\n" + "=" * 60)
    print("  多 seed 安全验证汇总 (Mean ± Std)")
    print("=" * 60)
    print(f"  种子: {summary['seeds']}")
    for k in keys_for_mean_std:
        ms = mean_std[k]
        if 'rate' in k or k in ('collision_rate', 'task_success_rate', 'ltl_satisfaction_rate'):
            print(f"  {k}: {ms['mean']:.2%} ± {ms['std']:.2%}")
        else:
            print(f"  {k}: {ms['mean']:.2f} ± {ms['std']:.2f}")
    print("=" * 60)

    out_path = 'safety_report_multi_seed.json'
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"多 seed 报告已保存到: {out_path}")
    return summary

if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='自动驾驶安全验证')
    parser.add_argument('--model_path', type=str, required=True,
                       help='模型路径')
    parser.add_argument('--simulator', type=str, default='highway',
                       choices=['highway', 'carla', 'sumo'],
                       help='仿真器类型')
    parser.add_argument('--num_episodes', type=int, default=100,
                       help='测试episode数量')
    parser.add_argument('--device', type=str, default='cpu',
                       help='计算设备')
    parser.add_argument('--task_mode', type=str, default='follow',
                       choices=['waypoint', 'follow'],
                       help='任务模式，需与训练一致。follow=跟车（成功=无碰撞）')
    parser.add_argument('--primitives_mode', type=str, default='all',
                       choices=['essential', 'all'],
                       help='原语模式，需与训练一致。all=5原语')
    parser.add_argument('--seed', type=int, default=42,
                       help='随机种子（单次运行或多 seed 的起始种子）')
    parser.add_argument('--num_seeds', type=int, default=1,
                       help='运行次数（不同种子）。>1 时会跑 num_seeds 遍验证并输出 Mean±Std，用于论文')
    parser.add_argument('--vehicles_count', type=int, default=None,
                       help='跟车时场景车辆数，与训练一致（直道跟车用 2）')
    parser.add_argument('--no_lead_random', action='store_true',
                       help='关闭前车随机加减速，与直道跟车训练/部署一致')
    parser.add_argument('--max_steps', type=int, default=200,
                       help='每个episode最大步数（跟车事件测试建议 500）')
    parser.add_argument('--follow_event_test', action='store_true',
                       help='跟车事件测试：500步/多次，200步前车急刹、400步前车加速匀速（仅 highway+follow）')
    parser.add_argument('--brake_step', type=int, default=200,
                       help='事件测试：前车急刹发生步数')
    parser.add_argument('--accel_step', type=int, default=400,
                       help='事件测试：前车加速发生步数')
    parser.add_argument('--lead_speed_low', type=float, default=15.0,
                       help='事件测试：急刹阶段前车目标速度（m/s）')
    parser.add_argument('--lead_speed_high', type=float, default=30.0,
                       help='事件测试：加速后前车目标速度（m/s）')
    parser.add_argument('--full_suite', action='store_true',
                       help='跑完整套验证（基本+LTL+鲁棒+边界）。默认只跑基本；事件测试默认只跑事件测试。')
    parser.add_argument('--red_light', action='store_true',
                       help='启用红绿灯验证：停止线在 initial_x+offset 处，前 N 步为红灯，越过则 G(!red_light) 可被违反')
    parser.add_argument('--red_light_stop_offset', type=float, default=80.0,
                       help='红绿灯停止线在初始位置前方多少米（需 --red_light）')
    parser.add_argument('--red_light_red_until_step', type=int, default=50,
                       help='前多少步为红灯（需 --red_light）')
    parser.add_argument('--algorithm', type=str, default='ppo', choices=['ppo', 'dqn'],
                       help='模型算法：ppo=主模型，dqn=Q-learning 基线')
    parser.add_argument('--ltl', action='append', default=None,
                       help='指定一条 LTL 公式（可重复多次）。含 & 时请整段加引号，如 --ltl "G(safe_distance) & G(!collision)"')
    parser.add_argument('--goal_repr', type=str, default='legacy', choices=['legacy', 'gcrl'],
                       help='须与训练一致；gcrl 模型请用 gcrl')
    parser.add_argument('--ltl2action_baseline', action='store_true',
                       help='强制使用 LTL2Action 包装并用 --ltl2action_embed_dim；一般可省略（脚本会根据模型与环境的维数差自动加包装）')
    parser.add_argument('--baseline_plain', action='store_true',
                       help='Verify a non-LTL plain PPO baseline without goal conditioning.')
    parser.add_argument('--ltl2action_embed_dim', type=int, default=24,
                       help='与训练时 --embed_dim 一致，默认 24')
    parser.add_argument('--report_path', type=str, default='safety_report.json',
                       help='单次验证 JSON 报告输出路径（便于多模型分别保存后画混淆矩阵等）')
    parser.add_argument('--debug_print_ltl', action='store_true',
                       help='打印前若干个 episode / step 的 info[ltl_ap] 和 propositions，便于确认当前 trace 中到底有哪些 proposition')
    parser.add_argument('--debug_episodes', type=int, default=2,
                       help='debug_print_ltl 时打印前几个 episode')
    parser.add_argument('--debug_steps', type=int, default=30,
                       help='debug_print_ltl 时每个 episode 打印前几步')
    args = parser.parse_args()

    lead_vehicle_random_behavior = False if args.no_lead_random else None

    if args.num_seeds > 1:
        run_safety_verification_multi_seed(
            model_path=args.model_path,
            simulator=args.simulator,
            num_episodes=args.num_episodes,
            device=args.device,
            task_mode=args.task_mode,
            primitives_mode=args.primitives_mode,
            seed=args.seed,
            num_seeds=args.num_seeds,
            vehicles_count=args.vehicles_count,
            lead_vehicle_random_behavior=lead_vehicle_random_behavior,
            algorithm=args.algorithm,
            max_steps=args.max_steps,
            custom_ltl=args.ltl,
            goal_repr=args.goal_repr,
            ltl2action_baseline=args.ltl2action_baseline,
            baseline_plain=args.baseline_plain,
            ltl2action_embed_dim=args.ltl2action_embed_dim,
            debug_print_ltl=args.debug_print_ltl,
            debug_episodes=args.debug_episodes,
            debug_steps=args.debug_steps,
        )
    else:
        _set_seed(args.seed)
        run_safety_verification(
            model_path=args.model_path,
            simulator=args.simulator,
            num_episodes=args.num_episodes,
            device=args.device,
            task_mode=args.task_mode,
            primitives_mode=args.primitives_mode,
            vehicles_count=args.vehicles_count,
            lead_vehicle_random_behavior=lead_vehicle_random_behavior,
            algorithm=args.algorithm,
            max_steps=args.max_steps,
            follow_event_test=args.follow_event_test,
            brake_step=args.brake_step,
            accel_step=args.accel_step,
            lead_speed_low=args.lead_speed_low,
            lead_speed_high=args.lead_speed_high,
            full_suite=args.full_suite,
            red_light_enabled=args.red_light,
            red_light_stop_offset=args.red_light_stop_offset,
            red_light_red_until_step=args.red_light_red_until_step,
            custom_ltl=args.ltl,
            goal_repr=args.goal_repr,
            ltl2action_baseline=args.ltl2action_baseline,
            baseline_plain=args.baseline_plain,
            ltl2action_embed_dim=args.ltl2action_embed_dim,
            ltl2action_seed=args.seed,
            report_path=args.report_path,
            debug_print_ltl=args.debug_print_ltl,
            debug_episodes=args.debug_episodes,
            debug_steps=args.debug_steps,
        )

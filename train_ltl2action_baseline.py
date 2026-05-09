"""Train the LTL2Action-style baseline with formula embeddings."""

import argparse
import os
import random

import numpy as np
import torch
import torch.nn as nn

try:
    import gymnasium as gym
except ImportError:
    import gym

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CallbackList, EvalCallback, StopTrainingOnRewardThreshold
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import DummyVecEnv

from baselines.ltl2action_wrapper import LTL2ActionFormulaWrapper
from envs import AutonomousDrivingEnv
from envs.utils import get_gcrl_goal_representation, get_driving_goal_representation
from train_agent import DrivingGoalEnv, EvalCallbackWithStop, ProgressCallback

# Formula pool sampled by the wrapper during training.
DEFAULT_LTL_POOL = [
    "G(safe_distance)",
    "G(!collision)",
    "F(destination_reached)",
    "F(destination_reached) & G(!collision)",
    "G(lane_center)",
    "G(safe_distance) & G(!collision)",
]

def main():
    parser = argparse.ArgumentParser(description="LTL2Action-style baseline (formula embedding + PPO)")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--timeout", type=int, default=1000)
    parser.add_argument("--total_timesteps", type=int, default=200000)
    parser.add_argument("--num_cpus", type=int, default=1)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--exp_name", type=str, default="ltl2action_baseline")
    parser.add_argument("--simulator", type=str, default="highway", choices=["highway", "carla", "sumo"])
    parser.add_argument("--use_primitives", action="store_true", default=False)
    parser.add_argument("--primitives_mode", type=str, default="all", choices=["essential", "all"])
    parser.add_argument("--task_mode", type=str, default="follow", choices=["waypoint", "follow"])
    parser.add_argument("--goal_repr", type=str, default="gcrl", choices=["legacy", "gcrl"])
    parser.add_argument("--vehicles_count", type=int, default=20)
    parser.add_argument("--goal_distance", type=float, default=50.0)
    parser.add_argument("--embed_dim", type=int, default=24, help="LTL formula embedding size")
    parser.add_argument("--learning_rate", type=float, default=None,
                        help="PPO 学习率；默认 None 使用 3e-4；不稳定时可试 1e-4")
    parser.add_argument("--ent_coef", type=float, default=0.2)
    parser.add_argument(
        "--early_stop_threshold",
        type=float,
        default=None,
        help="评估 mean_reward≥该值则提前结束；默认 None=500；≤0 关闭奖励早停并关闭 eval 退化早停（与 train_agent 一致）",
    )
    parser.add_argument("--no_early_stop", action="store_true", help="仅关闭 eval 退化早停")
    args = parser.parse_args()

    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    goals = (
        get_gcrl_goal_representation() if args.goal_repr == "gcrl" else get_driving_goal_representation()
    )
    primitives_path = f"models/primitives/{args.simulator}"
    env_config: dict = {"task_mode": args.task_mode}
    if args.task_mode == "follow":
        env_config["vehicles_count"] = int(args.vehicles_count)
    if args.goal_repr == "gcrl" and args.task_mode == "waypoint":
        env_config["goal_threshold"] = 2.0

    def make_base_env():
        """Build a goal-conditioned env and append the sampled formula embedding."""
        base = DrivingGoalEnv(
            env=AutonomousDrivingEnv(
                simulator_type=args.simulator,
                max_steps=args.timeout,
                goal_distance_ahead=float(args.goal_distance),
                config=env_config,
            ),
            primitives_path=primitives_path if args.use_primitives else None,
            goals_representation=goals,
            use_primitives=args.use_primitives,
            rewards=[0, 1],
            device=device,
            primitives_mode=args.primitives_mode,
            forward_injection_prob=0.8 if args.task_mode == "waypoint" else 0.0,
            timeout_penalty=-0.5,
            task_mode=args.task_mode,
            goal_repr=args.goal_repr,
        )
        return LTL2ActionFormulaWrapper(
            base, ltl_pool=DEFAULT_LTL_POOL, embed_dim=args.embed_dim, seed=args.seed
        )

    env = make_vec_env(make_base_env, n_envs=args.num_cpus, seed=args.seed, vec_env_cls=DummyVecEnv)
    _obs_dim = int(env.observation_space["obs"].shape[0])
    _base_dim = _obs_dim - int(args.embed_dim)
    print(
        f"Observation: policy sees obs dim = {_obs_dim} (= {_base_dim} DrivingGoalEnv + "
        f"{args.embed_dim} LTL embed), goal_repr={args.goal_repr}. "
        f"GCRL train_agent (no embed) = {_base_dim} with same goal_repr. "
        f"Verify this model: add --ltl2action_baseline --ltl2action_embed_dim {args.embed_dim}"
    )

    from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

    class CustomCombinedExtractor(BaseFeaturesExtractor):
        """Feature extractor for the augmented Dict observation."""
        def __init__(self, observation_space: gym.spaces.Dict):
            super().__init__(observation_space, features_dim=1)
            extractors = {}
            total = 0
            for key, subspace in observation_space.spaces.items():
                if key == "obs":
                    extractors[key] = nn.Linear(subspace.shape[0], 100)
                    total += 100
            self.extractors = nn.ModuleDict(extractors)
            self._features_dim = total

        def forward(self, observations) -> torch.Tensor:
            parts = []
            for key, ex in self.extractors.items():
                parts.append(ex(observations[key]))
            return torch.cat(parts, dim=1)

    log_path = f"logs/ppo/{args.exp_name}/"
    new_logger = configure(log_path, ["stdout", "csv"])
    eval_env = make_vec_env(make_base_env, vec_env_cls=DummyVecEnv)
    eval_freq = max(10000, args.total_timesteps // 15)
    est = args.early_stop_threshold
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
    disable_all_eval_early_stop = est is not None and float(est) <= 0.0
    use_degradation_stop = (not args.no_early_stop) and (not disable_all_eval_early_stop)
    if use_degradation_stop:
        eval_cb = EvalCallbackWithStop(
            eval_env=eval_env,
            best_model_save_path=log_path,
            log_path=log_path,
            eval_freq=eval_freq,
            n_eval_episodes=10,
            deterministic=True,
            callback_on_new_best=stop_callback,
            min_fraction=0.85,
            patience=2,
        )
    else:
        eval_cb = EvalCallback(
            eval_env=eval_env,
            best_model_save_path=log_path,
            log_path=log_path,
            eval_freq=eval_freq,
            n_eval_episodes=10,
            deterministic=True,
            callback_on_new_best=stop_callback,
        )
    if stop_on_reward:
        print(f"Reward early stop: eval mean_reward >= {_reward_stop_thr}")
    else:
        print("Reward early stop: off (--early_stop_threshold <= 0)")
    if disable_all_eval_early_stop:
        print("Eval-degradation early stop: off (--early_stop_threshold <= 0)")
    elif args.no_early_stop:
        print("Eval-degradation early stop: off (--no_early_stop)")
    else:
        print("Eval-degradation early stop: on")
    progress = ProgressCallback(total_timesteps=args.total_timesteps)
    lr = float(args.learning_rate) if args.learning_rate is not None else 3e-4
    model = PPO(
        policy="MultiInputPolicy",
        policy_kwargs=dict(
            activation_fn=nn.ReLU,
            net_arch=[512, 1024, 256],
            features_extractor_class=CustomCombinedExtractor,
        ),
        env=env,
        verbose=1,
        learning_rate=lr,
        gamma=0.998,
        n_epochs=5,
        n_steps=int(10000 / max(1, args.num_cpus)),
        batch_size=200,
        ent_coef=args.ent_coef,
        device=device,
    )
    model.set_logger(new_logger)
    print(
        f"LTL2Action-style baseline | obs_dim={_obs_dim} | lr={lr} | ent_coef={args.ent_coef} | "
        f"embed_dim={args.embed_dim} | pool={len(DEFAULT_LTL_POOL)} | goal_repr={args.goal_repr}"
    )
    model.learn(total_timesteps=args.total_timesteps, callback=CallbackList([progress, eval_cb]))
    os.makedirs("models/goal-conditioned", exist_ok=True)
    model.save(f"models/goal-conditioned/{args.exp_name}")

if __name__ == "__main__":
    main()

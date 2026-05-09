"""Run one GCRL-LTL rollout from a Spot-derived subgoal plan."""

import argparse
import os

import numpy as np
import torch
from stable_baselines3 import PPO

from envs import AutonomousDrivingEnv
from envs.utils import get_gcrl_goal_representation
from gcrl_ltl.spot_planner import plan_subgoals_from_ltl, spot_available
from train_agent import DrivingGoalEnv

def main():
    """Plan subgoals from an LTL formula and execute them with a trained policy."""
    parser = argparse.ArgumentParser(description="GCRL-LTL test: Büchi plan + goal-conditioned rollout")
    parser.add_argument("--ltl", type=str, required=True, help="LTL over driving atomic propositions (Spot syntax)")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--simulator", type=str, default="highway")
    parser.add_argument("--task_mode", type=str, default="waypoint", choices=["waypoint", "follow"])
    parser.add_argument("--max_steps", type=int, default=500)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--primitives_path", type=str, default=None)
    parser.add_argument("--primitives_mode", type=str, default="all", choices=["essential", "all"])
    args = parser.parse_args()

    if not spot_available():
        print("Spot is not installed; cannot build Büchi automaton.")
        print("Install Spot for your OS: https://spot.lrde.epita.fr/install.html")
        return

    # The planner returns AP names that the goal-conditioned policy can pursue in order.
    subgoals = plan_subgoals_from_ltl(args.ltl)
    if not subgoals:
        print("Planner returned empty subgoal list (unsuitable formula or unreachable acceptance).")
        return
    print("Planned subgoal sequence:", subgoals)

    goals = get_gcrl_goal_representation()
    prim = args.primitives_path or f"models/primitives/{args.simulator}"
    env_config = {"task_mode": args.task_mode, "goal_threshold": 2.0}
    if args.task_mode == "follow":
        env_config["vehicles_count"] = 3

    env = DrivingGoalEnv(
        env=AutonomousDrivingEnv(
            simulator_type=args.simulator,
            max_steps=args.max_steps,
            config=env_config,
        ),
        primitives_path=prim,
        goals_representation=goals,
        use_primitives=True,
        rewards=[0, 1],
        device=torch.device(args.device),
        primitives_mode=args.primitives_mode,
        forward_injection_prob=0.0,
        task_mode=args.task_mode,
        goal_repr="gcrl",
    )

    model_path = args.model_path
    if os.path.isdir(model_path):
        cand = os.path.join(model_path, "best_model.zip")
        model_path = cand if os.path.isfile(cand) else model_path
    model = PPO.load(model_path, device=args.device)

    obs, _ = env.reset()
    sg_idx = 0
    env.fix_goal(subgoals[min(sg_idx, len(subgoals) - 1)])

    for t in range(args.max_steps):
        action, _ = model.predict(obs, deterministic=True)
        obs, r, term, trunc, info = env.step(action)
        ap = set(info.get("ltl_ap", []))
        cur = subgoals[min(sg_idx, len(subgoals) - 1)]
        if cur in ap:
            sg_idx = min(sg_idx + 1, len(subgoals) - 1)
            env.fix_goal(subgoals[sg_idx])
        if term or trunc:
            print(f"Ended at t={t}, terminal={term}, truncated={trunc}, last_info_keys={list(info.keys())}")
            break
    print("Final ltl_ap:", info.get("ltl_ap"))

if __name__ == "__main__":
    main()

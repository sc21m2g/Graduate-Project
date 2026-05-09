"""Deploy a trained Highway-Env policy and optionally save a rollout video."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
from stable_baselines3 import PPO

from envs import AutonomousDrivingEnv
from envs.utils import (
    get_driving_goal_representation,
    get_gcrl_goal_representation,
    get_gcrl_waypoint_goal_representation,
)
from train_agent import DrivingBaselineEnv, DrivingGoalEnv

def _obs_dim(env: Any) -> int:
    """Return the policy-facing observation vector size."""
    obs_space = env.observation_space
    if hasattr(obs_space, "spaces") and "obs" in obs_space.spaces:
        return int(obs_space["obs"].shape[0])
    return int(obs_space.shape[0])

def _select_goals(task_mode: str, goal_repr: str) -> Dict[str, np.ndarray]:
    if goal_repr == "gcrl" and task_mode == "waypoint":
        return get_gcrl_waypoint_goal_representation()
    if goal_repr == "gcrl":
        return get_gcrl_goal_representation()
    return get_driving_goal_representation()

def build_env(args: argparse.Namespace, model: PPO) -> Tuple[Any, AutonomousDrivingEnv]:
    """Build the rollout environment that matches the loaded checkpoint."""
    env_config: Dict[str, Any] = {
        "task_mode": args.task_mode,
        "vehicles_count": args.vehicles_count,
    }
    if args.render_mode != "none":
        env_config["render_mode"] = args.render_mode
    if args.ensure_lead_vehicle:
        env_config["ensure_lead_vehicle"] = True

    base_env = AutonomousDrivingEnv(
        simulator_type="highway",
        max_steps=args.max_steps,
        goal_distance_ahead=50.0,
        config=env_config,
    )

    if args.baseline_plain or args.method == "plain":
        env = DrivingBaselineEnv(
            env=base_env,
            primitives_path="models/primitives/highway",
            use_primitives=True,
            device=args.device,
            max_timesteps=args.max_steps,
            task_mode=args.task_mode,
            primitives_mode=args.primitives_mode,
        )
    else:
        env = DrivingGoalEnv(
            env=base_env,
            primitives_path="models/primitives/highway",
            goals_representation=_select_goals(args.task_mode, args.goal_repr),
            use_primitives=True,
            device=args.device,
            max_timesteps=args.max_steps,
            primitives_mode=args.primitives_mode,
            task_mode=args.task_mode,
            goal_repr=args.goal_repr,
        )

    # Compare dimensions to detect whether the checkpoint expects formula embeddings.
    inner_dim = _obs_dim(env)
    model_dim = _obs_dim(model)

    if model_dim < inner_dim:
        raise ValueError(
            f"Model expects obs_dim={model_dim}, but the constructed env has obs_dim={inner_dim}. "
            "Check --method, --goal_repr, --task_mode, and --primitives_mode."
        )

    if model_dim > inner_dim:
        if args.method == "plain" or args.baseline_plain:
            raise ValueError(
                f"Plain baseline env obs_dim={inner_dim}, but model expects obs_dim={model_dim}. "
                "Use --method gcrl/ltl2action for goal/formula-conditioned checkpoints."
            )

        embed_dim = model_dim - inner_dim
        print(f"Detected LTL2Action-style model. Using formula embedding dim = {embed_dim}")

        from baselines.ltl2action_wrapper import LTL2ActionFormulaWrapper
        from train_ltl2action_baseline import DEFAULT_LTL_POOL

        env = LTL2ActionFormulaWrapper(
            env,
            ltl_pool=DEFAULT_LTL_POOL,
            embed_dim=embed_dim,
            seed=args.seed,
        )
    elif args.method == "ltl2action":
        print(
            "Warning: --method ltl2action was selected, but model obs_dim matches "
            "DrivingGoalEnv exactly; no formula embedding wrapper was added."
        )

    return env, base_env

def try_render(env: Any, base_env: AutonomousDrivingEnv, mode: str) -> Optional[np.ndarray]:
    """Render through the wrapper chain and return the first valid frame."""
    if mode == "none":
        return None

    candidates = [env, getattr(env, "env", None), base_env]
    for candidate in candidates:
        if candidate is None or not hasattr(candidate, "render"):
            continue
        for call in (
            lambda: candidate.render(mode=mode),
            lambda: candidate.render(),
        ):
            try:
                frame = call()
            except TypeError:
                continue
            except Exception:
                frame = None
            if frame is not None:
                return np.asarray(frame)
    return None

def save_frames(frames: list[np.ndarray], output_video: str, fps: int) -> None:
    try:
        import imageio.v2 as imageio
    except ImportError as exc:
        raise ImportError(
            "Saving rollout video requires imageio. Install it in the active environment with:\n"
            "  pip install imageio imageio-ffmpeg\n"
            "or:\n"
            "  conda install -c conda-forge imageio imageio-ffmpeg"
        ) from exc

    output = Path(output_video)
    if output.parent:
        output.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(str(output), frames, fps=fps)
    print(f"Saved simulation video to {output}")

def pump_render_events() -> bool:
    """Keep pygame windows responsive during human rendering."""
    try:
        import pygame
    except ImportError:
        return True

    try:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
    except Exception:
        return True
    return True

def responsive_sleep(seconds: float) -> bool:
    end_time = time.time() + max(0.0, seconds)
    while time.time() < end_time:
        if not pump_render_events():
            return False
        time.sleep(min(0.02, max(0.0, end_time - time.time())))
    return True

def wait_for_enter_with_window_events() -> None:
    print("Rollout finished. Press Enter in this console to close the render window...")
    if sys.platform != "win32":
        input()
        return

    import msvcrt

    while True:
        if not pump_render_events():
            return
        if msvcrt.kbhit():
            key = msvcrt.getwch()
            if key in ("\r", "\n"):
                return
        time.sleep(0.03)

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Deploy a trained Highway-Env autonomous driving policy and render the rollout."
    )
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--method", type=str, choices=["plain", "gcrl", "ltl2action"], required=True)
    parser.add_argument("--task_mode", type=str, default="follow", choices=["follow", "waypoint"])
    parser.add_argument("--goal_repr", type=str, default="gcrl", choices=["legacy", "gcrl"])
    parser.add_argument("--primitives_mode", type=str, default="all", choices=["essential", "all"])
    parser.add_argument("--vehicles_count", type=int, default=3)
    parser.add_argument("--max_steps", type=int, default=200)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--baseline_plain", action="store_true")
    parser.add_argument("--render_mode", type=str, default="rgb_array", choices=["rgb_array", "human", "none"])
    parser.add_argument("--output_video", type=str, default="outputs/deploy_demo.mp4")
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument(
        "--hold_window",
        action="store_true",
        help="Keep the human render window open until Enter is pressed after the rollout.",
    )
    parser.add_argument("--print_labels", action="store_true")
    parser.add_argument(
        "--ensure_lead_vehicle",
        action="store_true",
        help="Ask the Highway wrapper to keep a lead vehicle available in follow mode.",
    )
    return parser.parse_args()

def main() -> None:
    args = parse_args()
    if args.method == "plain":
        args.baseline_plain = True

    model_path = Path(args.model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {model_path}")

    model = PPO.load(str(model_path), device=args.device)
    env, base_env = build_env(args, model)

    obs, info = env.reset(seed=args.seed)
    frames: list[np.ndarray] = []

    print("Starting deterministic deployment simulation...")
    if args.print_labels and info:
        print(
            f"reset: ltl_ap={info.get('ltl_ap')}, "
            f"propositions={info.get('propositions')}, formula={info.get('ltl_formula')}"
        )

    try:
        try_render(env, base_env, args.render_mode)
        for step in range(args.max_steps):
            action, _ = model.predict(obs, deterministic=True)
            result = env.step(action)

            if len(result) == 5:
                obs, reward, terminated, truncated, info = result
                done = bool(terminated or truncated)
            else:
                obs, reward, done, info = result
                done = bool(done)

            if args.print_labels:
                print(
                    f"step={step}, action={np.asarray(action).tolist()}, reward={float(reward):.3f}, "
                    f"ltl_ap={info.get('ltl_ap')}, propositions={info.get('propositions')}, "
                    f"formula={info.get('ltl_formula')}"
                )

            frame = try_render(env, base_env, args.render_mode)
            if frame is not None and args.render_mode == "rgb_array":
                frames.append(frame)

            if args.render_mode == "human" and args.fps > 0:
                if not responsive_sleep(1.0 / float(args.fps)):
                    print("Render window closed by user.")
                    break

            if done:
                print(f"Episode finished at step {step}.")
                break

        if args.render_mode == "human" and args.hold_window:
            wait_for_enter_with_window_events()

        if args.render_mode == "rgb_array":
            if frames:
                save_frames(frames, args.output_video, args.fps)
            else:
                print(
                    "No render frames were captured. Check that Highway-Env was created "
                    "with render_mode='rgb_array'."
                )
    finally:
        env.close()

if __name__ == "__main__":
    main()

"""Plot follow-task training curves from PPO logs."""

from __future__ import annotations

import os
import sys

import matplotlib.pyplot as plt
import pandas as pd


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT_DIR = os.path.join(ROOT, "figures")
DEFAULT_RUNS = [
    ("GCRL-LTL (gcrl_follow_main_fixed_v3)", os.path.join(ROOT, "logs", "ppo", "gcrl_follow_main_fixed_v3", "progress.csv")),
    ("LTL2Action (ltl2action_follow_gcrl_fixed)", os.path.join(ROOT, "logs", "ppo", "ltl2action_follow_gcrl_fixed", "progress.csv")),
]


def extract_series(df: pd.DataFrame) -> tuple[list[int], list[float], list[int], list[float]]:
    if "time/total_timesteps" not in df.columns:
        raise ValueError("CSV 缺少 time/total_timesteps 列")

    eval_t, eval_r = [], []
    roll_t, roll_r = [], []

    for _, row in df.iterrows():
        t = row["time/total_timesteps"]
        if pd.isna(t):
            continue
        t = int(t)

        er = row["eval/mean_reward"] if "eval/mean_reward" in df.columns else float("nan")
        if pd.notna(er):
            eval_t.append(t)
            eval_r.append(float(er))

        rr = row["rollout/ep_rew_mean"] if "rollout/ep_rew_mean" in df.columns else float("nan")
        if pd.notna(rr):
            roll_t.append(t)
            roll_r.append(float(rr))

    return eval_t, eval_r, roll_t, roll_r


def main() -> None:
    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "legend.fontsize": 9,
            "figure.figsize": (10, 8),
        }
    )

    fig, axes = plt.subplots(2, 1, sharex=True, constrained_layout=True)

    colors = ["#1f77b4", "#ff7f0e"]

    for idx, (label, csv_path) in enumerate(DEFAULT_RUNS):
        if not os.path.isfile(csv_path):
            print(f"跳过（文件不存在）: {csv_path}", file=sys.stderr)
            continue
        df = pd.read_csv(csv_path)
        eval_t, eval_r, roll_t, roll_r = extract_series(df)
        c = colors[idx % len(colors)]

        axes[0].plot(eval_t, eval_r, "o-", color=c, label=label, markersize=4, linewidth=1.2)
        axes[1].plot(roll_t, roll_r, ".-", color=c, label=label, alpha=0.85, linewidth=1.0)

    axes[0].set_ylabel("eval / mean_reward")
    axes[0].set_title("Car-following training: periodic evaluation (deterministic)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="best")

    axes[1].set_ylabel("rollout / ep_rew_mean")
    axes[1].set_xlabel("environment steps (time / total_timesteps)")
    axes[1].set_title("Training rollout mean episode reward (on-policy batch)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="best")

    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, "training_follow_gcrl_vs_ltl2action.png")
    fig.savefig(out_path, dpi=150)
    print(f"Saved: {out_path}")
    plt.close()


if __name__ == "__main__":
    main()

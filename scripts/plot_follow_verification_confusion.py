"""Plot verification confusion matrices for follow-task experiments."""

from __future__ import annotations

import argparse
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

try:
    from sklearn.metrics import confusion_matrix
except ImportError:
    confusion_matrix = None

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
FIG_DIR = os.path.join(ROOT, "figures")
DEFAULT_PATHS = (
    ("GCRL-LTL\ncar-following", os.path.join(FIG_DIR, "reports", "safety_follow_gcrl_follow_main_fixed_v3.json")),
    ("LTL2Action\ncar-following", os.path.join(FIG_DIR, "reports", "safety_follow_ltl2action_follow_gcrl_fixed.json")),
)


def load_logs(path: str) -> list:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    logs = data.get("episode_logs")
    if not logs:
        raise ValueError(f"{path}: 缺少 episode_logs")
    return logs


def load_fourform_counts_from_report(path: str) -> tuple[str, int, tuple[int, ...], int]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    stats = data.get("ltl_suite_stats")
    if not stats:
        raise ValueError(f"{path}: 缺少 ltl_suite_stats（请用较新版本 safety_verification 并带 --ltl 跑验证）")
    if len(stats) != 4:
        raise ValueError(f"{path}: ltl_suite_stats 需恰好 4 条，当前 {len(stats)}")
    n = int(stats[0]["total"])
    for i, row in enumerate(stats):
        if int(row.get("total", n)) != n:
            raise ValueError(f"{path}: 公式 {i} 的 total 与首条不一致")
    n_ok = tuple(int(row["satisfied"]) for row in stats)
    summary = data.get("summary") or {}
    n_task = int(summary.get("total_successes", 0))
    n_eps = int(summary.get("total_episodes", n))
    if n_eps != n:
        raise ValueError(f"{path}: summary.total_episodes={n_eps} 与 ltl total={n} 不一致")
    return n, n_ok, n_task


def model_title_from_report_path(path: str) -> str:
    low = path.lower()
    if "ltl2action" in low or "ltl2_follow" in low:
        return "LTL2Action\nltl2action_follow_gcrl_fixed"
    if "gcrl_follow" in low or ("gcrl" in low and "ltl2" not in low):
        return "GCRL-LTL\ngcrl_follow_main_fixed_v3"
    return os.path.splitext(os.path.basename(path))[0]


def build_strict_nominal(logs: list) -> tuple[np.ndarray, np.ndarray]:
    y_true = []
    y_pred = []
    for ep in logs:
        c = int(ep.get("collisions", 0) or 0)
        s = int(ep.get("speed_violations", 0) or 0)
        l = int(ep.get("lane_violations", 0) or 0)
        strict = 1 if (c == 0 and s == 0 and l == 0) else 0
        nominal = 1 if ep.get("success", False) else 0
        y_true.append(strict)
        y_pred.append(nominal)
    return np.array(y_true), np.array(y_pred)


def cm_2x2(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    if confusion_matrix is not None:
        return confusion_matrix(y_true, y_pred, labels=[1, 0])

    cm = np.zeros((2, 2), dtype=int)
    for t, p in zip(y_true, y_pred):
        ti = 0 if t == 1 else 1
        pi = 0 if p == 1 else 1
        cm[ti, pi] += 1
    return cm


def build_ltl_vs_basic_task_labels(
    n_episodes: int,
    n_ltl_satisfied: int,
    n_task_success: int,
) -> tuple[np.ndarray, np.ndarray]:
    if n_ltl_satisfied > n_episodes or n_task_success > n_episodes:
        raise ValueError("计数不能超过 n_episodes")

    y_true = np.array([1] * n_ltl_satisfied + [0] * (n_episodes - n_ltl_satisfied), dtype=int)
    y_pred = np.array(
        [1] * n_task_success + [0] * (n_episodes - n_task_success),
        dtype=int,
    )
    return y_true, y_pred



DEFAULT_FOURFORM_N = 50

DEFAULT_FOURFORM_GCRL_OK = (50, 0, 48, 31)
DEFAULT_FOURFORM_LTL2_OK = (50, 1, 49, 30)
FOURFORM_SUBTITLES = (
    r"G($\neg$collision)",
    "G(safe_distance)",
    "G(lane_center)",
    r"G(too_close$\to$F(safe_distance))",
)


def plot_four_ltl_vs_task(
    out_path: str,
    model_title: str,
    n_episodes: int,
    n_ltl_ok_per_formula: tuple[int, ...],
    n_task_success: int,
    suptitle: str,
) -> None:
    if len(n_ltl_ok_per_formula) != 4:
        raise ValueError("需要恰好 4 个公式的满足局数")
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 8.4), constrained_layout=True)
    axes_flat = axes.ravel()
    for ax, n_ok, st in zip(axes_flat, n_ltl_ok_per_formula, FOURFORM_SUBTITLES):
        yt, yp = build_ltl_vs_basic_task_labels(
            n_episodes, n_ltl_satisfied=int(n_ok), n_task_success=n_task_success
        )
        cm = cm_2x2(yt, yp)
        plot_ltl_task_heatmap(ax, cm, f"{model_title}\n{st}")
    fig.suptitle(suptitle, fontsize=10, y=1.02)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


def plot_ltl_task_heatmap(ax, cm: np.ndarray, title: str) -> None:
    row_labels = ["LTL satisfied", "LTL not satisfied"]
    col_labels = ["Basic task success\n(no collision)", "Basic task fail"]
    im = ax.imshow(cm, cmap="Blues", vmin=0)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(col_labels, fontsize=9)
    ax.set_yticklabels(row_labels, fontsize=9)
    ax.set_title(title, fontsize=11)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(int(cm[i, j])), ha="center", va="center", color="black", fontsize=12)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)


def _slug_from_json_path(jpath: str) -> str:
    base = os.path.splitext(os.path.basename(jpath))[0]
    return base.replace(" ", "_")


def plot_heatmap(ax, cm: np.ndarray, title: str) -> None:
    row_labels = ["Strict compliant", "Strict non-compliant"]
    col_labels = ["Nominal success", "Nominal fail"]

    im = ax.imshow(cm, cmap="Blues", vmin=0)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(col_labels, fontsize=9)
    ax.set_yticklabels(row_labels, fontsize=9)
    ax.set_title(title, fontsize=11)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(int(cm[i, j])), ha="center", va="center", color="black", fontsize=12)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)


def _synthetic_logs(seed: int, n: int, p_strict: float, p_nominal_given_not_strict: float) -> list:
    rng = np.random.default_rng(seed)
    logs = []
    for _ in range(n):
        strict = rng.random() < p_strict
        if strict:
            logs.append(
                {
                    "collisions": 0,
                    "speed_violations": 0,
                    "lane_violations": 0,
                    "success": True,
                }
            )
        else:

            if rng.random() < p_nominal_given_not_strict:
                logs.append(
                    {
                        "collisions": 0,
                        "speed_violations": int(rng.integers(1, 6)),
                        "lane_violations": int(rng.integers(0, 3)),
                        "success": True,
                    }
                )
            else:
                logs.append(
                    {
                        "collisions": int(rng.integers(1, 5)),
                        "speed_violations": int(rng.integers(0, 4)),
                        "lane_violations": int(rng.integers(0, 3)),
                        "success": False,
                    }
                )
    return logs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gcrl_json", type=str, default=None)
    parser.add_argument("--ltl2_json", type=str, default=None)
    parser.add_argument(
        "--out",
        type=str,
        default=os.path.join(FIG_DIR, "confusion_follow_gcrl_vs_ltl2action.png"),
        help="仅在与 --also_combined 联用时：并排 strict/nominal 总图保存路径",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="无 JSON 时使用随机示例日志出图（仅版式演示，论文请用真实 --report_path 数据）",
    )
    parser.add_argument(
        "--paper_follow_ltl",
        action="store_true",
        help="按 200 局、G(safe_distance)&G(!collision)、任务成功 100%%、LTL 11%%/15%% 画 LTL vs 基本任务成功 混淆矩阵",
    )
    parser.add_argument(
        "--from_ltl_reports",
        nargs=2,
        metavar=("GCRL_JSON", "LTL2_JSON"),
        default=None,
        help="从两次 safety_verification --report_path 生成的 JSON（含 ltl_suite_stats）读计数并画四公式三张图",
    )
    parser.add_argument(
        "--paper_follow_four_ltl",
        action="store_true",
        help="按 N 局四条独立公式（G(!collision), G(safe_distance), G(lane_center), G(too_close->F(safe_distance))）"
        " 各画一张 LTL vs 基本任务混淆矩阵，默认使用 gcrl_follow_main_fixed_v3 / ltl2action_follow_gcrl_fixed 的验证计数",
    )
    parser.add_argument(
        "--fourform_gcrl_ok",
        type=str,
        default=None,
        help="逗号分隔 4 个整数：GCRL 模型各公式满足的 episode 数，默认 50,0,48,31",
    )
    parser.add_argument(
        "--fourform_ltl2_ok",
        type=str,
        default=None,
        help="逗号分隔 4 个整数：LTL2Action 模型各公式满足的 episode 数，默认 50,1,49,30",
    )
    parser.add_argument(
        "--fourform_n",
        type=int,
        default=50,
        help="--paper_follow_four_ltl：每条公式跑的 episode 总数 N（默认 50，与验证脚本一致）",
    )
    parser.add_argument(
        "--fourform_task_ok",
        type=int,
        default=None,
        help="--paper_follow_four_ltl：基本任务（无碰撞）成功局数，默认等于 --fourform_n",
    )
    parser.add_argument(
        "--n_episodes",
        type=int,
        default=200,
        help="与 --paper_follow_ltl 联用（默认 200）",
    )
    parser.add_argument("--gcrl_ltl_ok", type=int, default=22, help="GCRL-LTL 满足的 episode 数（200*11%%）")
    parser.add_argument("--ltl2_ltl_ok", type=int, default=30, help="LTL2Action 满足的 episode 数（200*15%%）")
    parser.add_argument("--n_task_success", type=int, default=200, help="基本验证任务成功的 episode 数")
    parser.add_argument(
        "--also_combined",
        action="store_true",
        help="除单模型图外，另存一张左右并排的汇总图（旧版文件名）",
    )
    args = parser.parse_args()

    def _parse_four_csv(s: str | None, default: tuple[int, ...]) -> tuple[int, ...]:
        if not s or not str(s).strip():
            return default
        parts = [int(x.strip()) for x in str(s).split(",")]
        if len(parts) != 4:
            raise SystemExit(f"需要 4 个逗号分隔整数，得到: {parts!r}")
        return tuple(parts)

    if args.from_ltl_reports:
        p_gcrl, p_ltl2 = args.from_ltl_reports
        for p in (p_gcrl, p_ltl2):
            if not os.path.isfile(p):
                raise SystemExit(f"找不到报告: {p}")
        n_g, gcrl_ok, nt_g = load_fourform_counts_from_report(p_gcrl)
        n_l, ltl2_ok, nt_l = load_fourform_counts_from_report(p_ltl2)
        if n_g != n_l:
            raise SystemExit(f"两个报告的 N 不一致: {n_g} vs {n_l}")
        n = n_g
        os.makedirs(FIG_DIR, exist_ok=True)
        supt = (
            f"Car-following LTL vs basic task (N={n}, max_steps=200; counts from safety JSON)\n"
            "Rows: per-episode LTL verdict; Cols: basic verification outcome — one 2×2 matrix per formula"
        )
        plot_four_ltl_vs_task(
            os.path.join(FIG_DIR, "confusion_follow_ltl_vs_task_fourform_gcrl_follow_main_fixed_v3.png"),
            model_title_from_report_path(p_gcrl),
            n,
            gcrl_ok,
            nt_g,
            supt,
        )
        plot_four_ltl_vs_task(
            os.path.join(FIG_DIR, "confusion_follow_ltl_vs_task_fourform_ltl2action_follow_gcrl_fixed.png"),
            model_title_from_report_path(p_ltl2),
            n,
            ltl2_ok,
            nt_l,
            supt,
        )
        if args.also_combined:
            fig, axes = plt.subplots(2, 4, figsize=(17.5, 8.4), constrained_layout=True)
            for col, (p, title, ok_tuple, nt) in enumerate(
                (
                    (p_gcrl, model_title_from_report_path(p_gcrl), gcrl_ok, nt_g),
                    (p_ltl2, model_title_from_report_path(p_ltl2), ltl2_ok, nt_l),
                )
            ):
                for row in range(2):
                    for sub in range(2):
                        idx = row * 2 + sub
                        ax = axes[row, col * 2 + sub]
                        n_ok = ok_tuple[idx]
                        yt, yp = build_ltl_vs_basic_task_labels(n, n_ltl_satisfied=int(n_ok), n_task_success=nt)
                        cm = cm_2x2(yt, yp)
                        plot_ltl_task_heatmap(ax, cm, f"{title}\n{FOURFORM_SUBTITLES[idx]}")
            fig.suptitle(supt, fontsize=10, y=1.02)
            out_both = os.path.join(FIG_DIR, "confusion_follow_ltl_vs_task_fourform_gcrl_vs_ltl2action.png")
            fig.savefig(out_both, dpi=150, bbox_inches="tight")
            plt.close()
            print(f"Saved: {out_both}")
        return

    if args.paper_follow_four_ltl:
        n = int(args.fourform_n)
        if n <= 0:
            raise SystemExit("fourform_n 必须为正")
        nt = int(args.fourform_task_ok) if args.fourform_task_ok is not None else n
        if nt < 0 or nt > n:
            raise SystemExit("fourform_task_ok 须在 [0, fourform_n] 内")
        gcrl_ok = _parse_four_csv(args.fourform_gcrl_ok, DEFAULT_FOURFORM_GCRL_OK)
        ltl2_ok = _parse_four_csv(args.fourform_ltl2_ok, DEFAULT_FOURFORM_LTL2_OK)
        for name, tup in (("gcrl", gcrl_ok), ("ltl2", ltl2_ok)):
            for k, v in enumerate(tup):
                if v < 0 or v > n:
                    raise SystemExit(f"--fourform_{name}_ok 第{k+1}项={v} 超出 [0, N={n}]")
        os.makedirs(FIG_DIR, exist_ok=True)
        supt = (
            f"Car-following LTL vs basic task (N={n}, task successes={nt}, max_steps=200)\n"
            "Rows: per-episode LTL verdict; Cols: basic verification outcome — one 2×2 matrix per formula"
        )
        plot_four_ltl_vs_task(
            os.path.join(FIG_DIR, "confusion_follow_ltl_vs_task_fourform_gcrl_follow_main_fixed_v3.png"),
            "GCRL-LTL\ngcrl_follow_main_fixed_v3",
            n,
            gcrl_ok,
            nt,
            supt,
        )
        plot_four_ltl_vs_task(
            os.path.join(FIG_DIR, "confusion_follow_ltl_vs_task_fourform_ltl2action_follow_gcrl_fixed.png"),
            "LTL2Action\nltl2action_follow_gcrl_fixed",
            n,
            ltl2_ok,
            nt,
            supt,
        )
        if args.also_combined:

            fig, axes = plt.subplots(2, 4, figsize=(17.5, 8.4), constrained_layout=True)
            for col, (title, ok_tuple) in enumerate(
                (
                    ("GCRL-LTL\ngcrl_follow_main_fixed_v3", gcrl_ok),
                    ("LTL2Action\nltl2action_follow_gcrl_fixed", ltl2_ok),
                )
            ):
                for row in range(2):
                    for sub in range(2):
                        idx = row * 2 + sub
                        ax = axes[row, col * 2 + sub]
                        n_ok = ok_tuple[idx]
                        yt, yp = build_ltl_vs_basic_task_labels(
                            n,
                            n_ltl_satisfied=int(n_ok),
                            n_task_success=nt,
                        )
                        cm = cm_2x2(yt, yp)
                        plot_ltl_task_heatmap(ax, cm, f"{title}\n{FOURFORM_SUBTITLES[idx]}")
            fig.suptitle(supt, fontsize=10, y=1.02)
            out_both = os.path.join(FIG_DIR, "confusion_follow_ltl_vs_task_fourform_gcrl_vs_ltl2action.png")
            fig.savefig(out_both, dpi=150, bbox_inches="tight")
            plt.close()
            print(f"Saved: {out_both}")
        return

    if args.paper_follow_ltl:
        os.makedirs(FIG_DIR, exist_ok=True)
        supt = (
            "Car-following verification (N=200, vehicles_count=3, max_steps=default 200)\n"
            r"LTL: G(safe_distance) $\wedge$ G($\neg$collision) vs basic task success (no collision steps)"
            "\nRows = LTL verdict per episode; Cols = basic verification outcome"
        )
        specs = [
            (
                "GCRL-LTL\ngcrl_follow_main_fixed_v3",
                int(args.gcrl_ltl_ok),
                "confusion_follow_ltl_vs_task_gcrl_follow_main_fixed_v3.png",
            ),
            (
                "LTL2Action\nltl2action_follow_gcrl_fixed",
                int(args.ltl2_ltl_ok),
                "confusion_follow_ltl_vs_task_ltl2action_follow_gcrl_fixed.png",
            ),
        ]
        for title, n_ok, fname in specs:
            fig, ax = plt.subplots(1, 1, figsize=(5.4, 5.0), constrained_layout=True)
            yt, yp = build_ltl_vs_basic_task_labels(
                args.n_episodes, n_ltl_satisfied=n_ok, n_task_success=args.n_task_success
            )
            cm = cm_2x2(yt, yp)
            plot_ltl_task_heatmap(ax, cm, title)
            fig.suptitle(supt, fontsize=9.5, y=1.06)
            out_one = os.path.join(FIG_DIR, fname)
            fig.savefig(out_one, dpi=150, bbox_inches="tight")
            plt.close()
            print(f"Saved: {out_one}")

        if args.also_combined:
            out = os.path.join(FIG_DIR, "confusion_follow_ltl_vs_task_gcrl_vs_ltl2action.png")
            fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
            for ax, (title, n_ok, _) in zip(axes, specs):
                yt, yp = build_ltl_vs_basic_task_labels(
                    args.n_episodes, n_ltl_satisfied=n_ok, n_task_success=args.n_task_success
                )
                cm = cm_2x2(yt, yp)
                plot_ltl_task_heatmap(ax, cm, title)
            fig.suptitle(supt, fontsize=10, y=1.03)
            fig.savefig(out, dpi=150, bbox_inches="tight")
            plt.close()
            print(f"Saved: {out}")
        return

    paths = []
    if args.gcrl_json and args.ltl2_json:
        paths = [
            ("GCRL-LTL\ncar-following", args.gcrl_json),
            ("LTL2Action\ncar-following", args.ltl2_json),
        ]
    else:
        paths = list(DEFAULT_PATHS)

    if not paths:
        print("No paths", file=sys.stderr)
        sys.exit(1)

    st = (
        "Car-following verification: strict multi-proposition compliance vs nominal task success\n"
        "(Nominal = no collision steps; Strict = no collision, speed-limit, or lane-change proposition counts)"
    )
    if args.demo:
        st = "[DEMO — replace with real --report_path JSON] " + st

    os.makedirs(FIG_DIR, exist_ok=True)
    for title, jpath in paths:
        if args.demo or not os.path.isfile(jpath):
            if not args.demo:
                print(f"缺少报告文件: {jpath}", file=sys.stderr)
                print("添加 --demo 可生成示例图，或先运行 safety_verification.py --report_path ...", file=sys.stderr)
                sys.exit(1)
            if "ltl2action" in jpath.lower() or "LTL2" in title:
                logs = _synthetic_logs(43, 100, p_strict=0.72, p_nominal_given_not_strict=0.55)
            else:
                logs = _synthetic_logs(42, 100, p_strict=0.78, p_nominal_given_not_strict=0.50)
        else:
            logs = load_logs(jpath)
        yt, yp = build_strict_nominal(logs)
        cm = cm_2x2(yt, yp)
        fig, ax = plt.subplots(1, 1, figsize=(5.4, 4.8), constrained_layout=True)
        plot_heatmap(ax, cm, title)
        fig.suptitle(st, fontsize=9, y=1.04)
        slug = _slug_from_json_path(jpath) if os.path.isfile(jpath) else (
            "ltl2action_demo" if ("ltl2action" in jpath.lower() or "LTL2" in title) else "gcrl_demo"
        )
        out_one = os.path.join(FIG_DIR, f"confusion_follow_strict_vs_nominal_{slug}.png")
        fig.savefig(out_one, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Saved: {out_one}")

    if args.also_combined:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), constrained_layout=True)
        for ax, (title, jpath) in zip(axes, paths):
            if args.demo or not os.path.isfile(jpath):
                if "ltl2action" in jpath.lower() or "LTL2" in title:
                    logs = _synthetic_logs(43, 100, p_strict=0.72, p_nominal_given_not_strict=0.55)
                else:
                    logs = _synthetic_logs(42, 100, p_strict=0.78, p_nominal_given_not_strict=0.50)
            else:
                logs = load_logs(jpath)
            yt, yp = build_strict_nominal(logs)
            cm = cm_2x2(yt, yp)
            plot_heatmap(ax, cm, title)
        fig.suptitle(st, fontsize=10, y=1.02)
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        fig.savefig(args.out, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()

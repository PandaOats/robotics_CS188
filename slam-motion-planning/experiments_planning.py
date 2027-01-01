#!/usr/bin/env python3
"""
Experiment runner for the PRM and RRT motion planners.

Generates:
- Scenario comparisons for PRM vs RRT
- Parameter studies for each planner
- Baseline vs improved planner comparisons
- CSV tables and report-ready plots
"""

import argparse
import csv
import io
import time
from contextlib import redirect_stdout
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

from environment import Environment
from motion_planning import PRM, RRT, compute_path_length


def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def save_rows_csv(path, rows):
    if not rows:
        return
    ensure_dir(Path(path).parent)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def build_scenario_open(seed):
    env = Environment(seed=seed)
    env.landmarks = {
        0: np.array([4.0, 4.0]),
        1: np.array([5.5, 15.5]),
        2: np.array([10.5, 10.5]),
        3: np.array([12.5, 4.0]),
        4: np.array([14.5, 14.5]),
        5: np.array([17.0, 8.0]),
    }
    env.obstacle_radius = 0.75
    start = np.array([1.0, 1.0])
    goal = np.array([18.0, 18.0])
    return env, start, goal


def build_scenario_narrow(seed):
    env = Environment(seed=seed)
    env.landmarks = {}
    idx = 0

    # Two obstacle walls with staggered gaps to force an S-shaped corridor.
    for y in np.arange(2.5, 18.0, 1.8):
        if 9.3 <= y <= 11.7:
            continue
        env.landmarks[idx] = np.array([8.8, y])
        idx += 1

    for y in np.arange(2.5, 18.0, 1.8):
        if 6.0 <= y <= 8.2:
            continue
        env.landmarks[idx] = np.array([12.0, y])
        idx += 1

    env.landmarks[idx] = np.array([10.4, 9.3])
    idx += 1
    env.landmarks[idx] = np.array([15.6, 12.6])
    idx += 1
    env.landmarks[idx] = np.array([15.2, 5.1])

    env.obstacle_radius = 0.85
    start = np.array([1.0, 10.0])
    goal = np.array([18.0, 10.0])
    return env, start, goal


SCENARIOS = {
    "open": build_scenario_open,
    "narrow": build_scenario_narrow,
}


def run_prm(
    env,
    start,
    goal,
    seed,
    improved=False,
    prm_samples=300,
    prm_k=10,
    prm_sampling_strategy="uniform",
    prm_obstacle_bias=0.0,
):
    np.random.seed(seed)
    planner = PRM(
        env,
        n_samples=prm_samples,
        k_neighbors=prm_k,
        enable_shortcut=improved,
        shortcut_attempts=150,
        sampling_strategy=prm_sampling_strategy,
        obstacle_bias=prm_obstacle_bias,
    )
    t0 = time.perf_counter()
    with redirect_stdout(io.StringIO()):
        path = planner.plan(start, goal, visualize_callback=None)
    elapsed = time.perf_counter() - t0

    success = path is not None
    return {
        "planner": "PRM",
        "improved": improved,
        "seed": seed,
        "success": int(success),
        "path_length": compute_path_length(path) if success else np.nan,
        "time_sec": elapsed,
        "effort": len(planner.nodes),
        "edge_count": sum(len(v) for v in planner.edges.values()) // 2,
        "planner_obj": planner,
        "path": path,
    }


def run_rrt(
    env,
    start,
    goal,
    seed,
    improved=False,
    rrt_iter=2200,
    rrt_step_size=0.5,
    rrt_goal_bias=0.1,
):
    np.random.seed(seed)
    planner = RRT(
        env,
        max_iter=rrt_iter,
        step_size=rrt_step_size,
        goal_sample_rate=rrt_goal_bias,
        adaptive_goal_bias=improved,
        goal_sample_rate_end=0.42,
        enable_path_smoothing=improved,
        smoothing_attempts=180,
    )
    t0 = time.perf_counter()
    with redirect_stdout(io.StringIO()):
        path = planner.plan(start, goal, goal_tolerance=0.6, visualize_callback=None)
    elapsed = time.perf_counter() - t0

    success = path is not None
    return {
        "planner": "RRT",
        "improved": improved,
        "seed": seed,
        "success": int(success),
        "path_length": compute_path_length(path) if success else np.nan,
        "time_sec": elapsed,
        "effort": len(planner.nodes),
        "edge_count": max(0, len(planner.nodes) - 1),
        "planner_obj": planner,
        "path": path,
    }


def run_single(planner_name, env, start, goal, seed, improved=False, **kwargs):
    if planner_name == "PRM":
        return run_prm(
            env,
            start,
            goal,
            seed,
            improved=improved,
            prm_samples=kwargs.get("prm_samples", 300),
            prm_k=kwargs.get("prm_k", 10),
            prm_sampling_strategy=kwargs.get("prm_sampling_strategy", "uniform"),
            prm_obstacle_bias=kwargs.get("prm_obstacle_bias", 0.0),
        )
    if planner_name == "RRT":
        return run_rrt(
            env,
            start,
            goal,
            seed,
            improved=improved,
            rrt_iter=kwargs.get("rrt_iter", 2200),
            rrt_step_size=kwargs.get("rrt_step_size", 0.5),
            rrt_goal_bias=kwargs.get("rrt_goal_bias", 0.1),
        )
    raise ValueError(f"Unknown planner: {planner_name}")


def summarize_runs(rows):
    if not rows:
        return {}
    success = np.array([row["success"] for row in rows], dtype=float)
    lengths = np.array([row["path_length"] for row in rows], dtype=float)
    times = np.array([row["time_sec"] for row in rows], dtype=float)
    effort = np.array([row["effort"] for row in rows], dtype=float)
    return {
        "trials": len(rows),
        "success_rate": float(np.mean(success)),
        "avg_path_length_success": float(np.nanmean(lengths)),
        "std_path_length_success": float(np.nanstd(lengths)),
        "avg_time_sec": float(np.mean(times)),
        "avg_effort": float(np.mean(effort)),
    }


def draw_environment(ax, env, start, goal):
    ax.set_xlim(env.x_min, env.x_max)
    ax.set_ylim(env.y_min, env.y_max)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    for lm_pos in env.landmarks.values():
        ax.add_patch(Circle((lm_pos[0], lm_pos[1]), env.obstacle_radius, color="gray", alpha=0.35))
    ax.plot(start[0], start[1], "go", markersize=10, label="Start")
    ax.plot(goal[0], goal[1], "r*", markersize=12, label="Goal")


def save_example_figure(path, title, env, start, goal, row):
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    draw_environment(ax, env, start, goal)

    planner = row["planner_obj"]
    if row["planner"] == "PRM":
        for i in range(len(planner.nodes)):
            for j in planner.edges[i]:
                if i < j and j < len(planner.nodes):
                    p1, p2 = planner.nodes[i], planner.nodes[j]
                    ax.plot([p1[0], p2[0]], [p1[1], p2[1]], "c-", linewidth=0.35, alpha=0.2)
    else:
        for child_idx, parent_idx in planner.parents.items():
            if parent_idx is None:
                continue
            p1 = planner.nodes[parent_idx]
            p2 = planner.nodes[child_idx]
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], "b-", linewidth=0.45, alpha=0.25)

    if row["path"] is not None:
        p = np.array(row["path"])
        ax.plot(p[:, 0], p[:, 1], "m-", linewidth=2.2, label="Path")

    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def find_example_success(planner_name, scenario_name, seed_start, improved=False, **kwargs):
    scenario_fn = SCENARIOS[scenario_name]
    for offset in range(80):
        seed = seed_start + offset
        env, start, goal = scenario_fn(seed)
        row = run_single(planner_name, env, start, goal, seed, improved=improved, **kwargs)
        if row["success"] == 1:
            return env, start, goal, row
    return None


def run_scenario_comparison(args, out_dir):
    scenario_rows = []
    for scenario_name in ["open", "narrow"]:
        for planner_name in ["PRM", "RRT"]:
            rows = []
            for t in range(args.trials):
                seed = args.seed + t
                env, start, goal = SCENARIOS[scenario_name](seed)
                row = run_single(
                    planner_name,
                    env,
                    start,
                    goal,
                    seed,
                    improved=False,
                    prm_samples=args.prm_samples,
                    prm_k=args.prm_k,
                    rrt_iter=args.rrt_iter,
                    rrt_step_size=args.rrt_step_size,
                    rrt_goal_bias=args.rrt_goal_bias,
                )
                rows.append(row)

            summary = summarize_runs(rows)
            scenario_rows.append(
                {
                    "experiment": "B1_B2_scenario_comparison",
                    "scenario": scenario_name,
                    "planner": planner_name,
                    **summary,
                }
            )

            sample = find_example_success(
                planner_name,
                scenario_name,
                seed_start=args.seed,
                improved=False,
                prm_samples=args.prm_samples,
                prm_k=args.prm_k,
                rrt_iter=args.rrt_iter,
                rrt_step_size=args.rrt_step_size,
                rrt_goal_bias=args.rrt_goal_bias,
            )
            if sample is not None:
                env, start, goal, row = sample
                save_example_figure(
                    Path(out_dir) / f"B1_example_{scenario_name}_{planner_name.lower()}.png",
                    f"{planner_name} example on {scenario_name} scenario",
                    env,
                    start,
                    goal,
                    row,
                )

    save_rows_csv(Path(out_dir) / "B1_B2_scenario_comparison.csv", scenario_rows)

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.4))
    metrics = ["success_rate", "avg_path_length_success", "avg_time_sec"]
    for ax, metric in zip(axes, metrics):
        for planner in ["PRM", "RRT"]:
            sub = [r for r in scenario_rows if r["planner"] == planner]
            x = np.arange(len(sub))
            y = [r[metric] for r in sub]
            offset = -0.18 if planner == "PRM" else 0.18
            ax.bar(x + offset, y, width=0.34, label=planner)
        ax.set_xticks(np.arange(2))
        ax.set_xticklabels(["open", "narrow"])
        ax.set_title(metric)
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(Path(out_dir) / "B1_B2_scenario_comparison_plot.png", dpi=180)
    plt.close(fig)


def run_prm_parameter_study(args, out_dir):
    rows = []
    scenario_name = args.study_scenario

    for n_samples in args.prm_samples_sweep:
        trial_rows = []
        for t in range(args.trials):
            seed = args.seed + 3000 + t
            env, start, goal = SCENARIOS[scenario_name](seed)
            trial_rows.append(
                run_prm(
                    env,
                    start,
                    goal,
                    seed,
                    improved=False,
                    prm_samples=n_samples,
                    prm_k=args.prm_k,
                )
            )
        summary = summarize_runs(trial_rows)
        rows.append(
            {
                "experiment": "B3_prm_n_samples",
                "scenario": scenario_name,
                "n_samples": n_samples,
                **summary,
            }
        )

    save_rows_csv(Path(out_dir) / "B3_prm_parameter_study.csv", rows)
    plot_study_curve(
        rows,
        x_key="n_samples",
        out_path=Path(out_dir) / "B3_prm_parameter_study.png",
        title="PRM parameter study",
        x_label="n_samples",
    )


def run_rrt_parameter_study(args, out_dir):
    scenario_name = args.study_scenario

    step_rows = []
    for step_size in args.rrt_step_size_sweep:
        trial_rows = []
        for t in range(args.trials):
            seed = args.seed + 4000 + t
            env, start, goal = SCENARIOS[scenario_name](seed)
            trial_rows.append(
                run_rrt(
                    env,
                    start,
                    goal,
                    seed,
                    improved=False,
                    rrt_iter=args.rrt_iter,
                    rrt_step_size=step_size,
                    rrt_goal_bias=args.rrt_goal_bias,
                )
            )
        summary = summarize_runs(trial_rows)
        step_rows.append(
            {
                "experiment": "B3_rrt_step_size",
                "scenario": scenario_name,
                "step_size": step_size,
                **summary,
            }
        )

    save_rows_csv(Path(out_dir) / "B3_rrt_step_size_study.csv", step_rows)
    plot_study_curve(
        step_rows,
        x_key="step_size",
        out_path=Path(out_dir) / "B3_rrt_step_size_study.png",
        title="RRT step_size study",
        x_label="step_size",
    )

    bias_rows = []
    for bias in args.rrt_goal_bias_sweep:
        trial_rows = []
        for t in range(args.trials):
            seed = args.seed + 5000 + t
            env, start, goal = SCENARIOS[scenario_name](seed)
            trial_rows.append(
                run_rrt(
                    env,
                    start,
                    goal,
                    seed,
                    improved=False,
                    rrt_iter=args.rrt_iter,
                    rrt_step_size=args.rrt_step_size,
                    rrt_goal_bias=bias,
                )
            )
        summary = summarize_runs(trial_rows)
        bias_rows.append(
            {
                "experiment": "B3_rrt_goal_bias",
                "scenario": scenario_name,
                "goal_sample_rate": bias,
                **summary,
            }
        )

    save_rows_csv(Path(out_dir) / "B3_rrt_goal_bias_study.csv", bias_rows)
    plot_study_curve(
        bias_rows,
        x_key="goal_sample_rate",
        out_path=Path(out_dir) / "B3_rrt_goal_bias_study.png",
        title="RRT goal_sample_rate study",
        x_label="goal_sample_rate",
    )


def plot_study_curve(rows, x_key, out_path, title, x_label):
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.3))
    rows = sorted(rows, key=lambda r: r[x_key])
    x = np.array([r[x_key] for r in rows], dtype=float)
    metrics = ["success_rate", "avg_path_length_success", "avg_time_sec"]

    for ax, metric in zip(axes, metrics):
        y = np.array([r[metric] for r in rows], dtype=float)
        ax.plot(x, y, marker="o")
        ax.set_xlabel(x_label)
        ax.set_ylabel(metric)
        ax.grid(True, alpha=0.3)

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def run_improvement_comparison(args, out_dir):
    rows = []
    scenario_name = "narrow"

    for planner in ["PRM", "RRT"]:
        for improved in [False, True]:
            trial_rows = []
            for t in range(args.trials):
                seed = args.seed + 6000 + t
                env, start, goal = SCENARIOS[scenario_name](seed)
                run_kwargs = {
                    "prm_samples": args.c_prm_samples,
                    "prm_k": args.c_prm_k,
                    "rrt_iter": args.c_rrt_iter,
                    "rrt_step_size": args.rrt_step_size,
                    "rrt_goal_bias": args.rrt_goal_bias,
                }
                if planner == "PRM" and improved:
                    run_kwargs["prm_sampling_strategy"] = "obstacle_bias"
                    run_kwargs["prm_obstacle_bias"] = args.c_prm_obstacle_bias
                else:
                    run_kwargs["prm_sampling_strategy"] = "uniform"
                    run_kwargs["prm_obstacle_bias"] = 0.0
                trial_rows.append(
                    run_single(
                        planner,
                        env,
                        start,
                        goal,
                        seed,
                        improved=improved,
                        **run_kwargs,
                    )
                )
            summary = summarize_runs(trial_rows)
            rows.append(
                {
                    "experiment": "C_improved_vs_baseline",
                    "scenario": scenario_name,
                    "planner": planner,
                    "improved": improved,
                    **summary,
                }
            )

    save_rows_csv(Path(out_dir) / "C_improved_vs_baseline.csv", rows)

    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.2))
    metrics = ["success_rate", "avg_path_length_success", "avg_time_sec"]
    for ax, metric in zip(axes, metrics):
        labels = []
        values = []
        for planner in ["PRM", "RRT"]:
            for improved in [False, True]:
                row = [r for r in rows if r["planner"] == planner and r["improved"] == improved][0]
                labels.append(f"{planner}\n{'improved' if improved else 'base'}")
                values.append(row[metric])
        ax.bar(np.arange(len(labels)), values, color=["#4c72b0", "#55a868", "#4c72b0", "#55a868"])
        ax.set_xticks(np.arange(len(labels)))
        ax.set_xticklabels(labels)
        ax.set_title(metric)
        ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(Path(out_dir) / "C_improved_vs_baseline_plot.png", dpi=180)
    plt.close(fig)

    for planner in ["PRM", "RRT"]:
        base_kwargs = {
            "prm_samples": args.c_prm_samples,
            "prm_k": args.c_prm_k,
            "rrt_iter": args.c_rrt_iter,
            "rrt_step_size": args.rrt_step_size,
            "rrt_goal_bias": args.rrt_goal_bias,
            "prm_sampling_strategy": "uniform",
            "prm_obstacle_bias": 0.0,
        }
        improved_kwargs = dict(base_kwargs)
        if planner == "PRM":
            improved_kwargs["prm_sampling_strategy"] = "obstacle_bias"
            improved_kwargs["prm_obstacle_bias"] = args.c_prm_obstacle_bias

        baseline = find_example_success(
            planner,
            scenario_name,
            seed_start=args.seed + 7000,
            improved=False,
            **base_kwargs,
        )
        improved = find_example_success(
            planner,
            scenario_name,
            seed_start=args.seed + 7000,
            improved=True,
            **improved_kwargs,
        )
        if baseline is None or improved is None:
            continue

        env_b, start_b, goal_b, row_b = baseline
        env_i, start_i, goal_i, row_i = improved
        save_example_figure(
            Path(out_dir) / f"C_before_after_{planner.lower()}_baseline.png",
            f"{planner} baseline ({scenario_name})",
            env_b,
            start_b,
            goal_b,
            row_b,
        )
        save_example_figure(
            Path(out_dir) / f"C_before_after_{planner.lower()}_improved.png",
            f"{planner} improved ({scenario_name})",
            env_i,
            start_i,
            goal_i,
            row_i,
        )


def parse_float_list(text):
    return [float(x.strip()) for x in text.split(",") if x.strip()]


def parse_int_list(text):
    return [int(x.strip()) for x in text.split(",") if x.strip()]


def parse_args():
    parser = argparse.ArgumentParser(description="Run Parts B/C planning experiments.")
    parser.add_argument("--trials", type=int, default=30, help="Trials per setting.")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("CA3_nav_starter/results/partB_C"),
        help="Directory for planning experiment outputs.",
    )
    parser.add_argument("--study-scenario", type=str, default="narrow", choices=list(SCENARIOS.keys()))

    parser.add_argument("--prm-samples", type=int, default=300)
    parser.add_argument("--prm-k", type=int, default=10)
    parser.add_argument("--prm-samples-sweep", type=parse_int_list, default=[100, 200, 400, 800])

    parser.add_argument("--rrt-iter", type=int, default=2200)
    parser.add_argument("--rrt-step-size", type=float, default=0.5)
    parser.add_argument("--rrt-goal-bias", type=float, default=0.1)
    parser.add_argument("--rrt-step-size-sweep", type=parse_float_list, default=[0.2, 0.5, 1.0])
    parser.add_argument("--rrt-goal-bias-sweep", type=parse_float_list, default=[0.0, 0.1, 0.3, 0.7])

    # Part C comparison settings (intentionally moderate to expose improvement effects).
    parser.add_argument("--c-prm-samples", type=int, default=80)
    parser.add_argument("--c-prm-k", type=int, default=6)
    parser.add_argument("--c-prm-obstacle-bias", type=float, default=0.45)
    parser.add_argument("--c-rrt-iter", type=int, default=1400)

    return parser.parse_args()


def main():
    args = parse_args()
    ensure_dir(args.output_dir)

    run_scenario_comparison(args, args.output_dir)
    run_prm_parameter_study(args, args.output_dir)
    run_rrt_parameter_study(args, args.output_dir)
    run_improvement_comparison(args, args.output_dir)

    print("Parts B/C experiments completed.")
    print(f"Outputs written to: {args.output_dir}")


if __name__ == "__main__":
    main()

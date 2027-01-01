#!/usr/bin/env python3
"""
Experiment runner for EKF-SLAM.

Generates:
- Path comparison metrics for two qualitatively different trajectories
- Noise sensitivity metrics (process and measurement noise sweeps)
- Plots and CSV summaries for report-ready analysis
"""

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Ellipse

from environment import Environment, RobotSimulator
from slam import EKFSLAM, get_covariance_ellipse


@dataclass
class TrialResult:
    true_path: np.ndarray
    est_path: np.ndarray
    metrics: dict
    landmark_positions: dict
    landmark_covariances: dict


def control_greedy_forward(step, total_steps):
    """Mostly forward motion with sparse turning."""
    if step < int(0.60 * total_steps):
        return (1.0, 0.00)
    if step < int(0.82 * total_steps):
        return (1.0, 0.10)
    return (1.0, 0.03)


def control_looping_revisit(step, total_steps):
    """Looping pattern that intentionally revisits earlier regions."""
    _ = total_steps
    cycle = step % 120
    if cycle < 32:
        return (1.0, 0.00)
    if cycle < 54:
        return (1.0, 0.28)
    if cycle < 86:
        return (1.0, 0.00)
    return (1.0, 0.28)


CONTROL_POLICIES = {
    "greedy_forward": control_greedy_forward,
    "looping_revisit": control_looping_revisit,
}


def diag_covariance(process_xyz, meas_rb):
    """Build process/measurement covariances from std-dev tuples."""
    px, py, ptheta_deg = process_xyz
    mr, mb_deg = meas_rb
    R = np.diag([px, py, np.deg2rad(ptheta_deg)]) ** 2
    Q = np.diag([mr, np.deg2rad(mb_deg)]) ** 2
    return R, Q


def run_slam_trial(path_name, steps, seed, process_std, meas_std):
    """Run one EKF-SLAM trial and return trajectories + metric traces."""
    control_fn = CONTROL_POLICIES[path_name]
    R, Q = diag_covariance(process_std, meas_std)

    env = Environment(seed=seed)
    init_pose = np.array([0.0, 0.0, 0.0])
    simulator = RobotSimulator(env, init_pose=init_pose, process_noise=R, measurement_noise=Q)
    ekf = EKFSLAM(init_pose=init_pose, R=R, Q=Q)

    pose_error = []
    pose_uncertainty = []
    avg_landmark_uncertainty = []
    landmarks_tracked = []

    for t in range(steps):
        control = control_fn(t, steps)
        measurements = simulator.step(control)
        ekf.step(control, measurements, dt=simulator.dt)

        true_pose = simulator.true_pose
        est_pose = ekf.get_current_pose()
        pose_error.append(float(np.linalg.norm(true_pose[:2] - est_pose[:2])))
        pose_uncertainty.append(float(np.sqrt(np.trace(ekf.get_pose_covariance()))))

        lm_covs = ekf.get_landmark_covariances()
        if lm_covs:
            avg_trace = float(np.mean([np.trace(cov) for cov in lm_covs.values()]))
        else:
            avg_trace = np.nan
        avg_landmark_uncertainty.append(avg_trace)
        landmarks_tracked.append(len(lm_covs))

    return TrialResult(
        true_path=simulator.get_true_path(),
        est_path=ekf.get_estimated_path(),
        metrics={
            "pose_error": np.array(pose_error),
            "pose_uncertainty": np.array(pose_uncertainty),
            "avg_landmark_uncertainty": np.array(avg_landmark_uncertainty),
            "landmarks_tracked": np.array(landmarks_tracked),
        },
        landmark_positions=ekf.get_estimated_landmarks(),
        landmark_covariances=ekf.get_landmark_covariances(),
    )


def nanmean_std(arrays):
    stacked = np.stack(arrays, axis=0)
    return np.nanmean(stacked, axis=0), np.nanstd(stacked, axis=0)


def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def save_rows_csv(path, rows):
    if not rows:
        return
    ensure_dir(Path(path).parent)
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def draw_environment(ax, env):
    ax.set_xlim(env.x_min, env.x_max)
    ax.set_ylim(env.y_min, env.y_max)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    for lm_pos in env.landmarks.values():
        ax.add_patch(Circle((lm_pos[0], lm_pos[1]), env.obstacle_radius, color="gray", alpha=0.25))


def plot_path_comparison(output_dir, summary_by_path, steps):
    time = np.arange(steps)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    metric_specs = [
        ("pose_error", "Pose error [m]"),
        ("pose_uncertainty", "Pose uncertainty [m]"),
        ("avg_landmark_uncertainty", "Avg landmark covariance trace"),
    ]

    for ax, (metric_key, ylabel) in zip(axes, metric_specs):
        for name, payload in summary_by_path.items():
            mean = payload[f"{metric_key}_mean"]
            std = payload[f"{metric_key}_std"]
            ax.plot(time, mean, label=name)
            ax.fill_between(time, mean - std, mean + std, alpha=0.2)

        ax.set_xlabel("Step")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        ax.legend()

    fig.suptitle("Part A1: Trajectory strategy comparison")
    fig.tight_layout()
    fig.savefig(Path(output_dir) / "partA1_path_comparison_metrics.png", dpi=180)
    plt.close(fig)


def plot_representative_trajectories(output_dir, representative_trials, seed_label):
    env = Environment(seed=seed_label)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    for ax, (path_name, trial) in zip(axes, representative_trials.items()):
        draw_environment(ax, env)
        ax.plot(trial.true_path[:, 0], trial.true_path[:, 1], "k-", linewidth=1.6, label="True path")
        ax.plot(trial.est_path[:, 0], trial.est_path[:, 1], "b--", linewidth=1.6, label="Estimated path")

        for lm_id, lm_pos in trial.landmark_positions.items():
            ax.plot(lm_pos[0], lm_pos[1], "bo", markersize=3)
            cov = trial.landmark_covariances.get(lm_id)
            if cov is None:
                continue
            w, h, angle = get_covariance_ellipse(cov, n_std=2.0)
            ell = Ellipse((lm_pos[0], lm_pos[1]), w, h, angle=angle, edgecolor="blue", facecolor="none", alpha=0.35)
            ax.add_patch(ell)

        ax.set_title(path_name)
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.legend()

    fig.suptitle("Part A1: Representative trajectories and final map uncertainty")
    fig.tight_layout()
    fig.savefig(Path(output_dir) / "partA1_representative_trajectories.png", dpi=180)
    plt.close(fig)


def summarize_final_metrics(trials):
    rows = []
    metric_keys = ["pose_error", "pose_uncertainty", "avg_landmark_uncertainty", "landmarks_tracked"]
    for key in metric_keys:
        finals = np.array([trial.metrics[key][-1] for trial in trials], dtype=float)
        rows.append((key, float(np.nanmean(finals)), float(np.nanstd(finals))))
    return rows


def run_path_comparison(args, output_dir):
    path_names = ["greedy_forward", "looping_revisit"]
    summary_by_path = {}
    representative_trials = {}
    summary_rows = []

    for path_name in path_names:
        trials = []
        for trial_i in range(args.trials):
            seed = args.seed + trial_i
            trials.append(
                run_slam_trial(
                    path_name=path_name,
                    steps=args.steps,
                    seed=seed,
                    process_std=args.base_process_std,
                    meas_std=args.base_meas_std,
                )
            )

        representative_trials[path_name] = trials[0]

        pose_error_mean, pose_error_std = nanmean_std([t.metrics["pose_error"] for t in trials])
        pose_unc_mean, pose_unc_std = nanmean_std([t.metrics["pose_uncertainty"] for t in trials])
        lm_unc_mean, lm_unc_std = nanmean_std([t.metrics["avg_landmark_uncertainty"] for t in trials])

        summary_by_path[path_name] = {
            "pose_error_mean": pose_error_mean,
            "pose_error_std": pose_error_std,
            "pose_uncertainty_mean": pose_unc_mean,
            "pose_uncertainty_std": pose_unc_std,
            "avg_landmark_uncertainty_mean": lm_unc_mean,
            "avg_landmark_uncertainty_std": lm_unc_std,
        }

        for metric_name, mean_val, std_val in summarize_final_metrics(trials):
            summary_rows.append(
                {
                    "experiment": "A1_path_comparison",
                    "path": path_name,
                    "metric": metric_name,
                    "final_mean": mean_val,
                    "final_std": std_val,
                }
            )

    plot_path_comparison(output_dir, summary_by_path, args.steps)
    plot_representative_trajectories(output_dir, representative_trials, args.seed)
    save_rows_csv(Path(output_dir) / "partA1_path_comparison_summary.csv", summary_rows)


def run_noise_sweep(args, output_dir):
    good_path = args.good_path
    process_scales = [0.5, 1.0, 2.0]
    measurement_scales = [0.5, 1.0, 2.0]

    process_rows = []
    for scale in process_scales:
        process_std = tuple(scale * np.array(args.base_process_std))
        trials = []
        for trial_i in range(args.trials):
            seed = args.seed + 1000 + trial_i
            trials.append(
                run_slam_trial(
                    path_name=good_path,
                    steps=args.steps,
                    seed=seed,
                    process_std=process_std,
                    meas_std=args.base_meas_std,
                )
            )

        for metric_name, mean_val, std_val in summarize_final_metrics(trials):
            process_rows.append(
                {
                    "sweep": "process_noise",
                    "path": good_path,
                    "scale": scale,
                    "metric": metric_name,
                    "final_mean": mean_val,
                    "final_std": std_val,
                }
            )

    meas_rows = []
    for scale in measurement_scales:
        meas_std = tuple(scale * np.array(args.base_meas_std))
        trials = []
        for trial_i in range(args.trials):
            seed = args.seed + 2000 + trial_i
            trials.append(
                run_slam_trial(
                    path_name=good_path,
                    steps=args.steps,
                    seed=seed,
                    process_std=args.base_process_std,
                    meas_std=meas_std,
                )
            )

        for metric_name, mean_val, std_val in summarize_final_metrics(trials):
            meas_rows.append(
                {
                    "sweep": "measurement_noise",
                    "path": good_path,
                    "scale": scale,
                    "metric": metric_name,
                    "final_mean": mean_val,
                    "final_std": std_val,
                }
            )

    save_rows_csv(Path(output_dir) / "partA2_process_noise_summary.csv", process_rows)
    save_rows_csv(Path(output_dir) / "partA2_measurement_noise_summary.csv", meas_rows)

    plot_noise_summary(process_rows, Path(output_dir) / "partA2_process_noise_metrics.png", "Process noise scale")
    plot_noise_summary(meas_rows, Path(output_dir) / "partA2_measurement_noise_metrics.png", "Measurement noise scale")


def plot_noise_summary(rows, out_path, x_label):
    metric_keys = ["pose_error", "pose_uncertainty", "avg_landmark_uncertainty"]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

    for ax, metric in zip(axes, metric_keys):
        subset = [r for r in rows if r["metric"] == metric]
        subset = sorted(subset, key=lambda r: r["scale"])
        x = np.array([r["scale"] for r in subset], dtype=float)
        y = np.array([r["final_mean"] for r in subset], dtype=float)
        e = np.array([r["final_std"] for r in subset], dtype=float)
        ax.errorbar(x, y, yerr=e, marker="o", capsize=4)
        ax.set_xlabel(x_label)
        ax.set_ylabel(metric)
        ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(description="Run Part A SLAM experiments.")
    parser.add_argument("--steps", type=int, default=360, help="Simulation steps per trial.")
    parser.add_argument("--trials", type=int, default=20, help="Trials per setting.")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("CA3_nav_starter/results/partA"),
        help="Directory for CSV and figures.",
    )
    parser.add_argument(
        "--good-path",
        type=str,
        default="looping_revisit",
        choices=list(CONTROL_POLICIES.keys()),
        help="Path used for Part A2 noise sensitivity.",
    )
    parser.add_argument(
        "--base-process-std",
        type=float,
        nargs=3,
        default=(0.08, 0.08, 2.0),
        metavar=("PX", "PY", "PTHETA_DEG"),
        help="Base process noise std devs: x y theta_deg.",
    )
    parser.add_argument(
        "--base-meas-std",
        type=float,
        nargs=2,
        default=(0.40, 6.0),
        metavar=("RANGE", "BEARING_DEG"),
        help="Base measurement noise std devs: range bearing_deg.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    ensure_dir(args.output_dir)

    run_path_comparison(args, args.output_dir)
    run_noise_sweep(args, args.output_dir)

    print("Part A experiments completed.")
    print(f"Outputs written to: {args.output_dir}")


if __name__ == "__main__":
    main()

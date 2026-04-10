"""
Stage 1 Optimizer: Step Response Grid Search.

For each joint independently, performs a grid search over (Kp, Kd) space
using step response data (Trajectory A). Finds the PD gains that minimize
the MSE between real and simulated joint trajectories.

This script can run in two modes:
  1. With pre-collected sim data: compare against real data files
  2. Direct sim execution: run Isaac Sim headless for each (Kp, Kd) pair

Usage:
    python scripts/optimize_stage1.py \
        --real_data data/real/trajectory_a_step_real.hdf5 \
        --trajectory data/trajectories/trajectory_a_step.hdf5 \
        --output data/results/stage1_pd.json

    # Offline mode with pre-collected sim data:
    python scripts/optimize_stage1.py \
        --real_data data/real/trajectory_a_step_real.hdf5 \
        --sim_runner scripts/collect_sim_data.py \
        --trajectory data/trajectories/trajectory_a_step.hdf5 \
        --output data/results/stage1_pd.json
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import yaml
import numpy as np
import h5py
from pathlib import Path
from datetime import datetime


def load_config(config_path: str) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)["robot_config"]


def load_real_data(hdf5_path: str) -> dict:
    """Load real robot data. Uses mean trial if available."""
    with h5py.File(hdf5_path, "r") as f:
        if "mean" in f:
            target = f["mean/target_position"][:]
            actual = f["mean/actual_position"][:]
        elif "trial_0" in f:
            target = f["trial_0/target_position"][:]
            actual = f["trial_0/actual_position"][:]
        else:
            target = f["target_position"][:]
            actual = f["actual_position"][:]
    return {"target": target, "actual": actual}


def extract_step_segments(
    trajectory: np.ndarray,
    joint_idx: int,
    rate_hz: float,
    hold_time: float,
    settle_time: float,
) -> list[dict]:
    """
    Extract step response segments for a specific joint.
    Detects step transitions by looking for changes in the target value.
    """
    n_frames = trajectory.shape[0]
    joint_traj = trajectory[:, joint_idx]

    segments = []
    in_step = False
    step_start = 0
    prev_val = joint_traj[0]

    for i in range(1, n_frames):
        curr_val = joint_traj[i]
        if abs(curr_val - prev_val) > 0.01:  # Step detected
            if in_step:
                segments.append({
                    "start": step_start,
                    "end": i,
                    "target_value": prev_val,
                })
            step_start = i
            in_step = True
        prev_val = curr_val

    # Last segment
    if in_step:
        segments.append({
            "start": step_start,
            "end": n_frames,
            "target_value": prev_val,
        })

    return segments


def compute_step_metrics(
    actual: np.ndarray,
    target_value: float,
    rate_hz: float,
) -> dict:
    """Compute step response characteristics."""
    n = len(actual)
    if n < 10:
        return {}

    t = np.arange(n) / rate_hz
    initial = actual[0]
    steady = actual[-int(n * 0.1):].mean()  # Last 10% as steady state
    step_size = target_value - initial

    if abs(step_size) < 0.001:
        return {}

    # Rise time (10% to 90%)
    val_10 = initial + 0.1 * step_size
    val_90 = initial + 0.9 * step_size
    rise_start = np.argmax(actual >= val_10) if step_size > 0 else np.argmax(actual <= val_10)
    rise_end = np.argmax(actual >= val_90) if step_size > 0 else np.argmax(actual <= val_90)
    rise_time = (rise_end - rise_start) / rate_hz if rise_end > rise_start else float("inf")

    # Overshoot
    if step_size > 0:
        peak = actual.max()
        overshoot = (peak - target_value) / abs(step_size) if abs(step_size) > 0 else 0
    else:
        peak = actual.min()
        overshoot = (target_value - peak) / abs(step_size) if abs(step_size) > 0 else 0

    # Settling time (2% band)
    band = 0.02 * abs(step_size)
    settled = np.abs(actual - target_value) < band
    if settled.any():
        # Find last time it goes outside the band
        outside = np.where(~settled)[0]
        settling_time = outside[-1] / rate_hz if len(outside) > 0 else 0
    else:
        settling_time = t[-1]

    # Steady state error
    ss_error = abs(steady - target_value)

    return {
        "rise_time": float(rise_time),
        "overshoot": float(max(0, overshoot)),
        "settling_time": float(settling_time),
        "steady_state_error": float(ss_error),
    }


def compute_trajectory_mse(real_actual: np.ndarray, sim_actual: np.ndarray, joint_idx: int) -> float:
    """Compute MSE between real and sim trajectories for a specific joint."""
    min_len = min(len(real_actual), len(sim_actual))
    diff = real_actual[:min_len, joint_idx] - sim_actual[:min_len, joint_idx]
    return float(np.mean(diff ** 2))


def compute_trajectory_loss(
    real_actual: np.ndarray,
    sim_actual: np.ndarray,
    joint_idx: int,
) -> float:
    """
    Compute combined loss for trajectory matching.
    Includes position MSE and velocity MSE.
    """
    min_len = min(len(real_actual), len(sim_actual))
    r = real_actual[:min_len, joint_idx]
    s = sim_actual[:min_len, joint_idx]

    pos_mse = float(np.mean((r - s) ** 2))

    # Velocity (finite difference)
    r_vel = np.diff(r)
    s_vel = np.diff(s)
    vel_mse = float(np.mean((r_vel - s_vel) ** 2))

    return pos_mse + 0.1 * vel_mse


def run_sim_for_pd(
    sim_runner: str,
    trajectory_path: str,
    kp: float,
    kd: float,
    output_path: str,
    config_path: str,
    device: str = "cuda:0",
) -> np.ndarray | None:
    """Run Isaac Sim with given PD gains and return actual positions."""
    if sim_runner.endswith(".sh"):
        cmd = [
            "bash", sim_runner,
            "--trajectory", trajectory_path,
            "--kp", str(kp),
            "--kd", str(kd),
            "--output", output_path,
            "--config", config_path,
            "--headless",
            "--device", device,
        ]
    else:
        cmd = [
            sys.executable, sim_runner,
            "--trajectory", trajectory_path,
            "--kp", str(kp),
            "--kd", str(kd),
            "--output", output_path,
            "--config", config_path,
            "--headless",
            "--device", device,
        ]

    result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if result.returncode != 0:
        print(f"    [ERROR] Sim failed for Kp={kp:.2f}, Kd={kd:.4f}")
        print(f"    stderr: {result.stderr[-200:]}")
        return None

    try:
        with h5py.File(output_path, "r") as f:
            return f["actual_position"][:]
    except Exception as e:
        print(f"    [ERROR] Cannot read sim output: {e}")
        return None


def grid_search_joint(
    joint_idx: int,
    joint_name: str,
    real_data: dict,
    robot_cfg: dict,
    sim_runner: str | None,
    trajectory_path: str,
    config_path: str,
    n_grid: int = 20,
    device: str = "cuda:0",
) -> dict:
    """
    Grid search for optimal (Kp, Kd) for a single joint.
    """
    joint_cfg = robot_cfg["joints"][joint_idx]
    kp_min, kp_max = joint_cfg["Kp_search_range"]
    kd_min, kd_max = joint_cfg["Kd_search_range"]

    kp_values = np.linspace(kp_min, kp_max, n_grid)
    kd_values = np.linspace(kd_min, kd_max, n_grid)

    print(f"\n[Joint {joint_idx}: {joint_name}]")
    print(f"  Kp range: [{kp_min:.2f}, {kp_max:.2f}], Kd range: [{kd_min:.4f}, {kd_max:.4f}]")
    print(f"  Grid: {n_grid}x{n_grid} = {n_grid * n_grid} evaluations")

    best_loss = float("inf")
    best_kp = kp_values[n_grid // 2]
    best_kd = kd_values[n_grid // 2]
    loss_grid = np.full((n_grid, n_grid), float("inf"))

    real_actual = real_data["actual"]

    for ki, kp in enumerate(kp_values):
        for di, kd in enumerate(kd_values):
            if sim_runner:
                # Run simulation
                tmp_output = f"/tmp/pd_calib_j{joint_idx}_kp{ki}_kd{di}.hdf5"
                sim_actual = run_sim_for_pd(
                    sim_runner, trajectory_path, kp, kd,
                    tmp_output, config_path, device,
                )
                if sim_actual is None:
                    continue
                # Clean up temp file
                try:
                    os.remove(tmp_output)
                except OSError:
                    pass
            else:
                # Analytical approximation for offline testing
                # Simple 2nd order system response: q_sim ≈ target * (1 - e^(-kp*t/kd))
                # This is a placeholder — real optimization needs actual sim
                sim_actual = _approximate_pd_response(
                    real_data["target"], kp, kd, joint_idx,
                    robot_cfg.get("recording_rate_hz", 100),
                )

            loss = compute_trajectory_loss(real_actual, sim_actual, joint_idx)
            loss_grid[ki, di] = loss

            if loss < best_loss:
                best_loss = loss
                best_kp = kp
                best_kd = kd

        if (ki + 1) % 5 == 0:
            print(f"  Progress: {ki + 1}/{n_grid} Kp values | best so far: Kp={best_kp:.3f}, Kd={best_kd:.4f}, loss={best_loss:.6f}")

    print(f"  BEST: Kp={best_kp:.3f}, Kd={best_kd:.4f}, loss={best_loss:.6f}")

    # Compute step response metrics for best PD
    segments = extract_step_segments(
        real_data["target"], joint_idx,
        robot_cfg.get("recording_rate_hz", 100),
        robot_cfg["trajectory_params"]["hold_time_s"],
        robot_cfg["trajectory_params"]["settle_time_s"],
    )
    real_metrics = {}
    if segments:
        seg = segments[0]
        real_metrics = compute_step_metrics(
            real_actual[seg["start"]:seg["end"], joint_idx],
            seg["target_value"],
            robot_cfg.get("recording_rate_hz", 100),
        )

    return {
        "joint_idx": joint_idx,
        "joint_name": joint_name,
        "best_Kp": float(best_kp),
        "best_Kd": float(best_kd),
        "best_loss": float(best_loss),
        "Kp_range": [float(kp_min), float(kp_max)],
        "Kd_range": [float(kd_min), float(kd_max)],
        "loss_grid": loss_grid.tolist(),
        "real_step_metrics": real_metrics,
    }


def _approximate_pd_response(
    target: np.ndarray,
    kp: float,
    kd: float,
    joint_idx: int,
    rate_hz: float,
) -> np.ndarray:
    """
    Approximate PD controller response using a discrete-time 2nd order system.
    This is for offline testing only — real calibration must use Isaac Sim.

    Simplified model: m*q_ddot + kd*q_dot + kp*(q - q_target) = 0
    Assuming unit inertia (m=1).
    """
    dt = 1.0 / rate_hz
    n_frames = target.shape[0]
    n_joints = target.shape[1]

    result = np.zeros_like(target)
    q = np.zeros(n_joints)
    q_dot = np.zeros(n_joints)

    for i in range(n_frames):
        # PD torque
        error = target[i] - q
        torque = kp * error - kd * q_dot

        # Integration (semi-implicit Euler)
        q_dot += torque * dt
        q += q_dot * dt

        result[i] = q.copy()

    return result


def save_results(filepath: str, results: list[dict], robot_cfg: dict):
    """Save optimization results as JSON."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)

    output = {
        "stage": 1,
        "method": "grid_search",
        "timestamp": datetime.now().isoformat(),
        "n_joints": robot_cfg["n_joints"],
        "Kp": [r["best_Kp"] for r in results],
        "Kd": [r["best_Kd"] for r in results],
        "per_joint": results,
    }

    with open(filepath, "w") as f:
        json.dump(output, f, indent=2)

    print(f"\nSaved: {filepath}")
    print("\nStage 1 Results Summary:")
    print(f"{'Joint':<20} {'Kp':>8} {'Kd':>8} {'Loss':>12}")
    print("-" * 50)
    for r in results:
        print(f"{r['joint_name']:<20} {r['best_Kp']:8.3f} {r['best_Kd']:8.4f} {r['best_loss']:12.6f}")


def plot_loss_landscape(results: list[dict], robot_cfg: dict, save_dir: str):
    """Plot loss landscape heatmaps for each joint."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[WARNING] matplotlib not available, skipping plots")
        return

    os.makedirs(save_dir, exist_ok=True)
    n_joints = len(results)
    fig, axes = plt.subplots(4, 4, figsize=(20, 16))
    fig.suptitle("Stage 1: Loss Landscape per Joint (Grid Search)", fontsize=14)

    for idx, r in enumerate(results):
        ax = axes[idx // 4, idx % 4]
        grid = np.array(r["loss_grid"])
        kp_range = r["Kp_range"]
        kd_range = r["Kd_range"]

        # Replace inf with max finite value for plotting
        finite_mask = np.isfinite(grid)
        if finite_mask.any():
            grid[~finite_mask] = grid[finite_mask].max()

        im = ax.imshow(
            grid.T, origin="lower", aspect="auto",
            extent=[kp_range[0], kp_range[1], kd_range[0], kd_range[1]],
            cmap="viridis",
        )
        ax.plot(r["best_Kp"], r["best_Kd"], "r*", markersize=10)
        ax.set_title(f"{r['joint_name']}\nKp={r['best_Kp']:.2f}, Kd={r['best_Kd']:.3f}", fontsize=8)
        ax.set_xlabel("Kp", fontsize=7)
        ax.set_ylabel("Kd", fontsize=7)

    plt.tight_layout()
    save_path = os.path.join(save_dir, "stage1_loss_landscape.png")
    plt.savefig(save_path, dpi=150)
    print(f"Plot saved: {save_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Stage 1: Step Response Grid Search")
    parser.add_argument("--real_data", type=str, required=True, help="Real robot data HDF5")
    parser.add_argument("--trajectory", type=str, required=True, help="Trajectory HDF5")
    parser.add_argument("--config", type=str, default="config/robot_config.yaml")
    parser.add_argument("--output", type=str, default="data/results/stage1_pd.json")
    parser.add_argument("--sim_runner", type=str, default=None,
                        help="Path to collect_sim_data.py (None = offline approximation)")
    parser.add_argument("--n_grid", type=int, default=20, help="Grid resolution per axis")
    parser.add_argument("--joints", type=int, nargs="*", default=None, help="Joint indices to optimize")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--plot", action="store_true", help="Generate loss landscape plots")
    args = parser.parse_args()

    robot_cfg = load_config(args.config)
    real_data = load_real_data(args.real_data)
    print(f"Real data: target={real_data['target'].shape}, actual={real_data['actual'].shape}")

    joint_indices = args.joints if args.joints else list(range(robot_cfg["n_joints"]))

    results = []
    for ji in joint_indices:
        joint_name = robot_cfg["joints"][ji]["name"]
        result = grid_search_joint(
            ji, joint_name, real_data, robot_cfg,
            args.sim_runner, args.trajectory, args.config,
            args.n_grid, args.device,
        )
        results.append(result)

    # If only a subset of joints was optimized, fill in defaults for the rest
    if args.joints and len(results) < robot_cfg["n_joints"]:
        full_results = []
        default_pd = robot_cfg["current_sim_pd"]
        result_map = {r["joint_idx"]: r for r in results}
        for ji in range(robot_cfg["n_joints"]):
            if ji in result_map:
                full_results.append(result_map[ji])
            else:
                full_results.append({
                    "joint_idx": ji,
                    "joint_name": robot_cfg["joints"][ji]["name"],
                    "best_Kp": default_pd["stiffness"],
                    "best_Kd": default_pd["damping"],
                    "best_loss": float("inf"),
                    "Kp_range": robot_cfg["joints"][ji]["Kp_search_range"],
                    "Kd_range": robot_cfg["joints"][ji]["Kd_search_range"],
                    "loss_grid": [],
                    "real_step_metrics": {},
                })
        results = full_results

    save_results(args.output, results, robot_cfg)

    if args.plot:
        plot_loss_landscape(results, robot_cfg, "data/results")


if __name__ == "__main__":
    main()

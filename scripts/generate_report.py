"""
Validation Report Generator for PD Calibration.

Generates comprehensive comparison report between real and simulated trajectories
using the final optimized PD gains.

Outputs:
  - Time-series overlay plots (sim vs real per joint)
  - Error time-series plots
  - Per-joint RMSE, MAE, Pearson correlation table
  - Updated kistar.py configuration

Usage:
    python scripts/generate_report.py \
        --real_data data/real/trajectory_a_step_real.hdf5 \
        --sim_data data/sim/trajectory_a_step_sim.hdf5 \
        --pd_json data/results/stage3_pd.json \
        --output_dir output/report
"""

from __future__ import annotations

import argparse
import json
import os
import yaml
import numpy as np
import h5py
from pathlib import Path
from datetime import datetime
from scipy.stats import pearsonr


def load_config(config_path: str) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)["robot_config"]


def load_data(hdf5_path: str) -> dict:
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


def compute_metrics(real_actual: np.ndarray, sim_actual: np.ndarray, rate_hz: float) -> dict:
    """Compute per-joint validation metrics."""
    min_len = min(len(real_actual), len(sim_actual))
    real = real_actual[:min_len]
    sim = sim_actual[:min_len]
    n_joints = real.shape[1]

    metrics = {"per_joint": [], "summary": {}}

    all_rmse = []
    all_mae = []
    all_corr = []

    for ji in range(n_joints):
        r = real[:, ji]
        s = sim[:, ji]
        diff = r - s

        rmse_rad = float(np.sqrt(np.mean(diff ** 2)))
        rmse_deg = float(np.degrees(rmse_rad))
        mae_rad = float(np.mean(np.abs(diff)))
        mae_deg = float(np.degrees(mae_rad))
        max_err_deg = float(np.degrees(np.max(np.abs(diff))))

        # Pearson correlation
        if np.std(r) > 1e-6 and np.std(s) > 1e-6:
            corr, pval = pearsonr(r, s)
        else:
            corr, pval = 1.0, 0.0

        # Quality assessment
        rmse_quality = "good" if rmse_deg < 1.5 else ("acceptable" if rmse_deg < 3.0 else "poor")
        corr_quality = "good" if corr > 0.95 else ("acceptable" if corr > 0.90 else "poor")

        joint_metric = {
            "joint_idx": ji,
            "rmse_rad": rmse_rad,
            "rmse_deg": rmse_deg,
            "mae_rad": mae_rad,
            "mae_deg": mae_deg,
            "max_error_deg": max_err_deg,
            "pearson_correlation": float(corr),
            "pearson_pvalue": float(pval),
            "rmse_quality": rmse_quality,
            "corr_quality": corr_quality,
        }
        metrics["per_joint"].append(joint_metric)
        all_rmse.append(rmse_deg)
        all_mae.append(mae_deg)
        all_corr.append(corr)

    metrics["summary"] = {
        "mean_rmse_deg": float(np.mean(all_rmse)),
        "max_rmse_deg": float(np.max(all_rmse)),
        "mean_mae_deg": float(np.mean(all_mae)),
        "mean_correlation": float(np.mean(all_corr)),
        "min_correlation": float(np.min(all_corr)),
        "n_joints_acceptable_rmse": sum(1 for r in all_rmse if r < 3.0),
        "n_joints_good_rmse": sum(1 for r in all_rmse if r < 1.5),
        "n_joints_acceptable_corr": sum(1 for c in all_corr if c > 0.90),
        "n_joints_good_corr": sum(1 for c in all_corr if c > 0.95),
    }

    return metrics


def plot_time_series_overlay(
    real_actual: np.ndarray,
    sim_actual: np.ndarray,
    target: np.ndarray,
    rate_hz: float,
    joint_names: list[str],
    save_path: str,
    title: str = "Sim vs Real Trajectory Overlay",
):
    """Plot sim vs real trajectory overlay for all joints."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    min_len = min(len(real_actual), len(sim_actual), len(target))
    t = np.arange(min_len) / rate_hz
    n_joints = real_actual.shape[1]

    finger_groups = {
        "Index": [0, 1, 2, 3],
        "Middle": [4, 5, 6, 7],
        "Ring": [8, 9, 10, 11],
        "Thumb": [12, 13, 14, 15],
    }

    for finger_name, joints in finger_groups.items():
        fig, axes = plt.subplots(len(joints), 1, figsize=(16, 3 * len(joints)), sharex=True)
        fig.suptitle(f"{title} — {finger_name} Finger", fontsize=13)

        for ax_idx, ji in enumerate(joints):
            ax = axes[ax_idx]
            ax.plot(t, np.degrees(target[:min_len, ji]), "k--", alpha=0.4, label="Target", linewidth=0.7)
            ax.plot(t, np.degrees(real_actual[:min_len, ji]), "b-", label="Real", linewidth=0.8)
            ax.plot(t, np.degrees(sim_actual[:min_len, ji]), "r-", alpha=0.7, label="Sim", linewidth=0.8)
            ax.set_ylabel(f"{joint_names[ji]}\n(deg)", fontsize=8)
            ax.legend(loc="upper right", fontsize=7)
            ax.grid(True, alpha=0.3)

        axes[-1].set_xlabel("Time (s)")
        plt.tight_layout()

        fpath = save_path.replace(".png", f"_{finger_name.lower()}.png")
        os.makedirs(os.path.dirname(fpath), exist_ok=True)
        plt.savefig(fpath, dpi=150)
        print(f"Plot saved: {fpath}")
        plt.close()


def plot_error_timeseries(
    real_actual: np.ndarray,
    sim_actual: np.ndarray,
    rate_hz: float,
    joint_names: list[str],
    save_path: str,
):
    """Plot error (sim - real) time series."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    min_len = min(len(real_actual), len(sim_actual))
    t = np.arange(min_len) / rate_hz
    error = np.degrees(sim_actual[:min_len] - real_actual[:min_len])

    fig, axes = plt.subplots(4, 1, figsize=(16, 12), sharex=True)
    fig.suptitle("Error Time Series: sim - real (deg)", fontsize=13)

    finger_groups = {"Index": [0,1,2,3], "Middle": [4,5,6,7], "Ring": [8,9,10,11], "Thumb": [12,13,14,15]}
    for ax, (fname, joints) in zip(axes, finger_groups.items()):
        for ji in joints:
            ax.plot(t, error[:, ji], label=joint_names[ji].replace("_joint_", "_j"), linewidth=0.7)
        ax.axhline(0, color="k", linewidth=0.5)
        ax.set_ylabel(f"{fname}\nError (deg)")
        ax.legend(loc="upper right", fontsize=7)
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Time (s)")
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150)
    print(f"Plot saved: {save_path}")
    plt.close()


def plot_violin(
    real_actual: np.ndarray,
    sim_actual: np.ndarray,
    joint_names: list[str],
    save_path: str,
):
    """Violin plot comparing joint position distributions."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    min_len = min(len(real_actual), len(sim_actual))
    n_joints = real_actual.shape[1]

    fig, ax = plt.subplots(figsize=(18, 6))
    positions = np.arange(n_joints)

    real_data = [np.degrees(real_actual[:min_len, j]) for j in range(n_joints)]
    sim_data = [np.degrees(sim_actual[:min_len, j]) for j in range(n_joints)]

    vp_real = ax.violinplot(real_data, positions=positions - 0.15, widths=0.25, showmedians=True)
    vp_sim = ax.violinplot(sim_data, positions=positions + 0.15, widths=0.25, showmedians=True)

    for body in vp_real["bodies"]:
        body.set_facecolor("blue")
        body.set_alpha(0.5)
    for body in vp_sim["bodies"]:
        body.set_facecolor("red")
        body.set_alpha(0.5)

    ax.set_xticks(positions)
    ax.set_xticklabels([n.replace("_joint_", "_j") for n in joint_names], rotation=45, fontsize=8)
    ax.set_ylabel("Joint Position (deg)")
    ax.set_title("Distribution Comparison: Real (blue) vs Sim (red)")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150)
    print(f"Plot saved: {save_path}")
    plt.close()


def generate_metrics_table(metrics: dict, joint_names: list[str]) -> str:
    """Generate markdown table of metrics."""
    lines = []
    lines.append("## Per-Joint Metrics\n")
    lines.append("| Joint | RMSE (deg) | MAE (deg) | Max Err (deg) | Pearson r | RMSE Quality | Corr Quality |")
    lines.append("|-------|-----------|-----------|---------------|-----------|-------------|-------------|")

    for i, m in enumerate(metrics["per_joint"]):
        name = joint_names[i] if i < len(joint_names) else f"joint_{i}"
        lines.append(
            f"| {name} | {m['rmse_deg']:.3f} | {m['mae_deg']:.3f} | "
            f"{m['max_error_deg']:.3f} | {m['pearson_correlation']:.4f} | "
            f"{m['rmse_quality']} | {m['corr_quality']} |"
        )

    lines.append("\n## Summary\n")
    s = metrics["summary"]
    lines.append(f"- Mean RMSE: {s['mean_rmse_deg']:.3f} deg")
    lines.append(f"- Max RMSE: {s['max_rmse_deg']:.3f} deg")
    lines.append(f"- Mean MAE: {s['mean_mae_deg']:.3f} deg")
    lines.append(f"- Mean Correlation: {s['mean_correlation']:.4f}")
    lines.append(f"- Min Correlation: {s['min_correlation']:.4f}")
    lines.append(f"- Joints with acceptable RMSE (<3.0 deg): {s['n_joints_acceptable_rmse']}/16")
    lines.append(f"- Joints with good RMSE (<1.5 deg): {s['n_joints_good_rmse']}/16")
    lines.append(f"- Joints with acceptable correlation (>0.90): {s['n_joints_acceptable_corr']}/16")
    lines.append(f"- Joints with good correlation (>0.95): {s['n_joints_good_corr']}/16")

    return "\n".join(lines)


def generate_kistar_config(kp_list: list[float], kd_list: list[float], friction: float,
                            effort: float, vel: float) -> str:
    """Generate updated kistar.py configuration snippet."""
    kp_str = ", ".join(f"{k:.3f}" for k in kp_list)
    kd_str = ", ".join(f"{k:.4f}" for k in kd_list)

    return f'''# Updated PD Gains from Calibration (Stage 3)
# Generated: {datetime.now().isoformat()}

CALIBRATED_PD = {{
    "Kp": [{kp_str}],
    "Kd": [{kd_str}],
    "friction": {friction},
    "effort_limit": {effort},
    "velocity_limit": {vel},
}}

# For use in kistar.py ArticulationCfg:
# actuators={{
#     "fingers": ImplicitActuatorCfg(
#         joint_names_expr=[".*"],
#         effort_limit_sim={effort},
#         velocity_limit_sim={vel},
#         stiffness={np.mean(kp_list):.3f},  # or per-joint via API
#         damping={np.mean(kd_list):.4f},    # or per-joint via API
#         friction={friction},
#     ),
# }}
'''


def main():
    parser = argparse.ArgumentParser(description="Validation Report Generator")
    parser.add_argument("--real_data", type=str, required=True, help="Real robot data HDF5")
    parser.add_argument("--sim_data", type=str, default=None, help="Sim data HDF5 (with final PD gains)")
    parser.add_argument("--pd_json", type=str, required=True, help="Final PD gains JSON")
    parser.add_argument("--config", type=str, default="config/robot_config.yaml")
    parser.add_argument("--output_dir", type=str, default="output/report")
    args = parser.parse_args()

    robot_cfg = load_config(args.config)
    joint_names = [j["name"] for j in robot_cfg["joints"]]
    rate_hz = robot_cfg.get("recording_rate_hz", 100)

    real_data = load_data(args.real_data)

    with open(args.pd_json) as f:
        pd_data = json.load(f)

    kp_list = pd_data["Kp"]
    kd_list = pd_data["Kd"]

    if args.sim_data:
        sim_data = load_data(args.sim_data)
        sim_actual = sim_data["actual"]
    else:
        # Generate sim data using offline approximation
        print("No sim data provided, using offline PD approximation...")
        from optimize_stage3 import simulate_multi_joint
        sim_actual = simulate_multi_joint(
            real_data["target"],
            np.array(kp_list), np.array(kd_list),
            rate_hz,
        )

    real_actual = real_data["actual"]
    target = real_data["target"]

    # Compute metrics
    print("\nComputing metrics...")
    metrics = compute_metrics(real_actual, sim_actual, rate_hz)

    # Generate plots
    print("\nGenerating plots...")
    os.makedirs(args.output_dir, exist_ok=True)

    plot_time_series_overlay(
        real_actual, sim_actual, target, rate_hz, joint_names,
        os.path.join(args.output_dir, "timeseries_overlay.png"),
    )
    plot_error_timeseries(
        real_actual, sim_actual, rate_hz, joint_names,
        os.path.join(args.output_dir, "error_timeseries.png"),
    )
    plot_violin(
        real_actual, sim_actual, joint_names,
        os.path.join(args.output_dir, "violin_comparison.png"),
    )

    # Generate report
    metrics_table = generate_metrics_table(metrics, joint_names)
    kistar_config = generate_kistar_config(
        kp_list, kd_list,
        pd_data.get("friction", 0.01),
        pd_data.get("effort_limit", 5.0),
        pd_data.get("velocity_limit", 4.0),
    )

    report = f"""# PD Calibration Validation Report

**Generated**: {datetime.now().isoformat()}
**PD Source**: {args.pd_json}
**Real Data**: {args.real_data}

---

{metrics_table}

---

## Calibrated PD Configuration

```python
{kistar_config}
```

---

## Plots

- `timeseries_overlay_*.png`: Sim vs Real trajectory overlay
- `error_timeseries.png`: Error (sim - real) over time
- `violin_comparison.png`: Distribution comparison
"""

    report_path = os.path.join(args.output_dir, "calibration_report.md")
    with open(report_path, "w") as f:
        f.write(report)
    print(f"\nReport saved: {report_path}")

    # Save metrics JSON
    metrics_path = os.path.join(args.output_dir, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Metrics saved: {metrics_path}")

    # Save kistar config
    config_path = os.path.join(args.output_dir, "calibrated_pd.py")
    with open(config_path, "w") as f:
        f.write(kistar_config)
    print(f"Config saved: {config_path}")

    # Print summary
    s = metrics["summary"]
    print(f"\n{'='*60}")
    print(f"VALIDATION SUMMARY")
    print(f"{'='*60}")
    print(f"  Mean RMSE:       {s['mean_rmse_deg']:.3f} deg")
    print(f"  Mean Correlation: {s['mean_correlation']:.4f}")
    print(f"  Acceptable RMSE: {s['n_joints_acceptable_rmse']}/16 joints")
    print(f"  Good RMSE:       {s['n_joints_good_rmse']}/16 joints")
    overall = "PASS" if s["n_joints_acceptable_rmse"] >= 14 else "NEEDS WORK"
    print(f"  Overall:         {overall}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()

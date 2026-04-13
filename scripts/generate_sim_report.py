"""
Generate Isaac Sim validation report: Default PD vs Calibrated PD vs Real Robot.

Usage:
    python scripts/generate_sim_report.py \
        --real_data data/real/trajectory_a_step_real.hdf5 \
        --sim_default data/sim/trajectory_a_default.hdf5 \
        --sim_calibrated data/sim/trajectory_a_calibrated.hdf5 \
        --config config/robot_config.yaml \
        --output_dir output/report
"""
import argparse
import json
import os
import numpy as np
import h5py
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from datetime import datetime


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)["robot_config"]


def load_hdf5(path):
    with h5py.File(path, "r") as f:
        if "mean" in f:
            target = f["mean/target_position"][:]
            actual = f["mean/actual_position"][:]
        elif "trial_0" in f:
            target = f["trial_0/target_position"][:]
            actual = f["trial_0/actual_position"][:]
        else:
            target = f["target_position"][:]
            actual = f["actual_position"][:]
    return target, actual


def compute_metrics(real_actual, sim_actual, n_joints):
    """Compute per-joint RMSE, MAE, max error, and Pearson correlation."""
    min_len = min(len(real_actual), len(sim_actual))
    r = real_actual[:min_len]
    s = sim_actual[:min_len]

    metrics = []
    for j in range(n_joints):
        diff = r[:, j] - s[:, j]
        rmse_rad = float(np.sqrt(np.mean(diff ** 2)))
        mae_rad = float(np.mean(np.abs(diff)))
        max_err_rad = float(np.max(np.abs(diff)))

        # Pearson correlation
        if np.std(r[:, j]) > 1e-8 and np.std(s[:, j]) > 1e-8:
            corr = float(np.corrcoef(r[:, j], s[:, j])[0, 1])
        else:
            corr = 0.0

        metrics.append({
            "rmse_deg": np.degrees(rmse_rad),
            "mae_deg": np.degrees(mae_rad),
            "max_err_deg": np.degrees(max_err_rad),
            "corr": corr,
        })
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--real_data", required=True)
    parser.add_argument("--sim_default", required=True)
    parser.add_argument("--sim_calibrated", required=True)
    parser.add_argument("--config", default="config/robot_config.yaml")
    parser.add_argument("--output_dir", default="output/report")
    args = parser.parse_args()

    cfg = load_config(args.config)
    n_joints = cfg["n_joints"]
    joint_names = [j["name"] for j in cfg["joints"]]
    short_names = [n.replace("_joint_", "_j") for n in joint_names]

    real_target, real_actual = load_hdf5(args.real_data)
    _, sim_default_actual = load_hdf5(args.sim_default)
    _, sim_cal_actual = load_hdf5(args.sim_calibrated)

    print(f"Real:      {real_actual.shape}")
    print(f"Default:   {sim_default_actual.shape}")
    print(f"Calibrated:{sim_cal_actual.shape}")

    met_def = compute_metrics(real_actual, sim_default_actual, n_joints)
    met_cal = compute_metrics(real_actual, sim_cal_actual, n_joints)

    os.makedirs(args.output_dir, exist_ok=True)

    # ── Print summary table ──
    print(f"\n{'='*80}")
    print(f"  Isaac Sim Validation: Default PD vs Calibrated PD (Stage 1)")
    print(f"{'='*80}")
    print(f"{'Joint':<20} {'RMSE_def':>9} {'RMSE_cal':>9} {'Δ':>7} {'r_def':>7} {'r_cal':>7} {'Δr':>7}")
    print("-" * 80)
    for j in range(n_joints):
        rd, rc = met_def[j]["rmse_deg"], met_cal[j]["rmse_deg"]
        cd, cc = met_def[j]["corr"], met_cal[j]["corr"]
        delta_rmse = (rc - rd) / rd * 100 if rd > 0 else 0
        delta_corr = cc - cd
        marker = " *" if rc < rd else ""
        print(f"{joint_names[j]:<20} {rd:9.3f} {rc:9.3f} {delta_rmse:+6.1f}% {cd:7.4f} {cc:7.4f} {delta_corr:+7.4f}{marker}")

    rmse_def_mean = np.mean([m["rmse_deg"] for m in met_def])
    rmse_cal_mean = np.mean([m["rmse_deg"] for m in met_cal])
    corr_def_mean = np.mean([m["corr"] for m in met_def])
    corr_cal_mean = np.mean([m["corr"] for m in met_cal])

    print("-" * 80)
    delta_rmse_mean = (rmse_cal_mean - rmse_def_mean) / rmse_def_mean * 100
    print(f"{'MEAN':<20} {rmse_def_mean:9.3f} {rmse_cal_mean:9.3f} {delta_rmse_mean:+6.1f}% "
          f"{corr_def_mean:7.4f} {corr_cal_mean:7.4f} {corr_cal_mean - corr_def_mean:+7.4f}")

    improved = sum(1 for j in range(n_joints) if met_cal[j]["rmse_deg"] < met_def[j]["rmse_deg"])
    print(f"\nImproved: {improved}/{n_joints} joints")
    good_rmse = sum(1 for m in met_cal if m["rmse_deg"] < 1.5)
    acceptable_rmse = sum(1 for m in met_cal if m["rmse_deg"] < 3.0)
    good_corr = sum(1 for m in met_cal if m["corr"] > 0.95)
    acceptable_corr = sum(1 for m in met_cal if m["corr"] > 0.90)
    print(f"Calibrated RMSE: {good_rmse} good (<1.5°), {acceptable_rmse} acceptable (<3.0°)")
    print(f"Calibrated Corr: {good_corr} good (>0.95), {acceptable_corr} acceptable (>0.90)")

    # ── 1. Bar chart: RMSE + Correlation comparison ──
    x = np.arange(n_joints)
    fig, axes = plt.subplots(2, 1, figsize=(16, 10))
    fig.suptitle("Isaac Sim Validation: Default PD vs Calibrated PD\n(Step Response Trajectory, real physics)",
                 fontsize=14, fontweight="bold")

    ax = axes[0]
    ax.bar(x - 0.2, [m["rmse_deg"] for m in met_def], 0.38,
           label=f"Default (Kp=3.0, Kd=0.1) — mean {rmse_def_mean:.2f}°", color="#e74c3c", alpha=0.8)
    ax.bar(x + 0.2, [m["rmse_deg"] for m in met_cal], 0.38,
           label=f"Calibrated (Stage 1) — mean {rmse_cal_mean:.2f}°", color="#2ecc71", alpha=0.8)
    ax.axhline(3.0, color="orange", ls="--", lw=1, label="Acceptable (<3.0°)")
    ax.axhline(1.5, color="green", ls="--", lw=1, label="Good (<1.5°)")
    ax.set_ylabel("RMSE (deg)")
    ax.set_title("Position RMSE per Joint (lower is better)")
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, rotation=45, fontsize=9)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    ax = axes[1]
    ax.bar(x - 0.2, [m["corr"] for m in met_def], 0.38,
           label=f"Default — mean {corr_def_mean:.4f}", color="#e74c3c", alpha=0.8)
    ax.bar(x + 0.2, [m["corr"] for m in met_cal], 0.38,
           label=f"Calibrated — mean {corr_cal_mean:.4f}", color="#2ecc71", alpha=0.8)
    ax.axhline(0.95, color="green", ls="--", lw=1, label="Good (>0.95)")
    ax.axhline(0.90, color="orange", ls="--", lw=1, label="Acceptable (>0.90)")
    ax.set_ylabel("Pearson Correlation")
    ax.set_title("Correlation per Joint (higher is better)")
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, rotation=45, fontsize=9)
    ax.set_ylim(max(0, min(m["corr"] for m in met_def + met_cal) - 0.1), 1.05)
    ax.legend(fontsize=9, loc="lower left")
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, "isaac_sim_validation_bars.png"), dpi=150)
    plt.close()
    print(f"\nPlot saved: {args.output_dir}/isaac_sim_validation_bars.png")

    # ── 2. Time-series overlay per joint (4x4 grid) ──
    fig, axes = plt.subplots(4, 4, figsize=(22, 18))
    fig.suptitle("Step Response: Real vs Default Sim vs Calibrated Sim (Isaac Sim)\n"
                 "Blue=Real, Red=Default, Green=Calibrated, Gray=Target",
                 fontsize=13, fontweight="bold")

    min_len = min(len(real_actual), len(sim_default_actual), len(sim_cal_actual))
    for j in range(n_joints):
        row, col = divmod(j, 4)
        ax = axes[row, col]

        # Find active region
        traj = real_target[:min_len, j]
        home = traj[0]
        active = np.where(np.abs(traj - home) > 0.005)[0]
        if len(active) > 0:
            s = max(0, active[0] - 50)
            e = min(min_len, active[0] + 1500)
        else:
            s, e = 0, min(1500, min_len)

        t_sec = np.arange(e - s) / 100.0

        ax.plot(t_sec, np.degrees(real_actual[s:e, j]), "b-", lw=1.3, label="Real", alpha=0.9)
        ax.plot(t_sec, np.degrees(sim_default_actual[s:e, j]), "r--", lw=1.0, label="Default", alpha=0.6)
        ax.plot(t_sec, np.degrees(sim_cal_actual[s:e, j]), "g-", lw=1.0, label="Calibrated", alpha=0.8)
        ax.plot(t_sec, np.degrees(real_target[s:e, j]), "k:", lw=0.7, label="Target", alpha=0.4)

        rmse_d = met_def[j]["rmse_deg"]
        rmse_c = met_cal[j]["rmse_deg"]
        delta = (rmse_c - rmse_d) / rmse_d * 100 if rmse_d > 0 else 0
        color = "#2ecc71" if delta < 0 else "#e74c3c"
        ax.set_title(f"{joint_names[j]}\nRMSE: {rmse_d:.2f}° → {rmse_c:.2f}° ({delta:+.0f}%)",
                     fontsize=9, color="black")

        ax.set_xlabel("Time (s)", fontsize=8)
        ax.set_ylabel("Angle (deg)", fontsize=8)
        ax.tick_params(labelsize=7)
        if j == 0:
            ax.legend(fontsize=7)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, "isaac_sim_timeseries.png"), dpi=150)
    plt.close()
    print(f"Plot saved: {args.output_dir}/isaac_sim_timeseries.png")

    # ── 3. Per-finger overlay (grouped) — Real vs Default vs Calibrated ──
    finger_map = {
        "Index": [0, 1, 2, 3],
        "Middle": [4, 5, 6, 7],
        "Ring": [8, 9, 10, 11],
        "Thumb": [12, 13, 14, 15],
    }
    fig, axes = plt.subplots(4, 4, figsize=(22, 16))
    fig.suptitle("Per-Finger Comparison: Real vs Default Sim vs Calibrated Sim (Isaac Sim)",
                 fontsize=13, fontweight="bold")

    for fi, (finger_name, jids) in enumerate(finger_map.items()):
        for ji_local, j in enumerate(jids):
            ax = axes[fi, ji_local]
            traj = real_target[:min_len, j]
            home = traj[0]
            active = np.where(np.abs(traj - home) > 0.005)[0]
            if len(active) > 0:
                s = max(0, active[0] - 50)
                e = min(min_len, active[-1] + 200)
            else:
                s, e = 0, min(2000, min_len)

            t_sec = np.arange(e - s) / 100.0
            ax.plot(t_sec, np.degrees(real_actual[s:e, j]), "b-", lw=1.4, alpha=0.9, label="Real" if (fi == 0 and ji_local == 0) else None)
            ax.plot(t_sec, np.degrees(sim_default_actual[s:e, j]), "r--", lw=1.0, alpha=0.7, label="Default Sim" if (fi == 0 and ji_local == 0) else None)
            ax.plot(t_sec, np.degrees(sim_cal_actual[s:e, j]), "g-", lw=1.0, alpha=0.85, label="Calibrated Sim" if (fi == 0 and ji_local == 0) else None)
            ax.plot(t_sec, np.degrees(real_target[s:e, j]), "k:", lw=0.7, alpha=0.4, label="Target" if (fi == 0 and ji_local == 0) else None)

            rd = met_def[j]["rmse_deg"]
            rc = met_cal[j]["rmse_deg"]
            cc = met_cal[j]["corr"]
            delta = (rc - rd) / rd * 100 if rd > 0 else 0
            quality = "good" if rc < 1.5 else ("ok" if rc < 3.0 else "poor")
            delta_color = "green" if delta < 0 else "darkred"
            ax.set_title(
                f"{joint_names[j]} — RMSE: {rd:.2f}° → {rc:.2f}° ({delta:+.0f}%)  r={cc:.3f} [{quality}]",
                fontsize=8, color=delta_color if abs(delta) > 5 else "black"
            )
            ax.tick_params(labelsize=7)
            ax.grid(alpha=0.3)
            if ji_local == 0:
                ax.set_ylabel(f"{finger_name}\nAngle (deg)", fontsize=9)

    axes[0, 0].legend(fontsize=8, loc="upper right")

    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, "isaac_sim_per_finger.png"), dpi=150)
    plt.close()
    print(f"Plot saved: {args.output_dir}/isaac_sim_per_finger.png")

    # ── 4. Save metrics JSON ──
    report = {
        "timestamp": datetime.now().isoformat(),
        "real_data": args.real_data,
        "sim_default": args.sim_default,
        "sim_calibrated": args.sim_calibrated,
        "summary": {
            "default": {"mean_rmse_deg": rmse_def_mean, "mean_corr": corr_def_mean},
            "calibrated": {"mean_rmse_deg": rmse_cal_mean, "mean_corr": corr_cal_mean},
            "improvement": {
                "rmse_pct": delta_rmse_mean,
                "corr_delta": corr_cal_mean - corr_def_mean,
                "joints_improved": improved,
            },
        },
        "per_joint": {
            joint_names[j]: {
                "default": met_def[j],
                "calibrated": met_cal[j],
                "improved": bool(met_cal[j]["rmse_deg"] < met_def[j]["rmse_deg"]),
            }
            for j in range(n_joints)
        },
    }
    metrics_path = os.path.join(args.output_dir, "isaac_sim_validation_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(report, f, indent=2, default=float)
    print(f"Metrics saved: {metrics_path}")


if __name__ == "__main__":
    main()

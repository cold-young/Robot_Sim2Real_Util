"""
Compare default PD vs calibrated PD (Stage 1) against real robot data.
Uses offline 2nd-order approximation for quick visualization.

Usage:
    python scripts/compare_before_after.py
"""
import json
import numpy as np
import h5py
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)["robot_config"]


def load_real(path):
    with h5py.File(path, "r") as f:
        if "mean" in f:
            return f["mean/target_position"][:], f["mean/actual_position"][:]
        elif "trial_0" in f:
            return f["trial_0/target_position"][:], f["trial_0/actual_position"][:]
        return f["target_position"][:], f["actual_position"][:]


def sim_pd(target, kp_arr, kd_arr, dt=0.01):
    n_frames, n_joints = target.shape
    q = np.zeros(n_joints)
    qd = np.zeros(n_joints)
    out = np.zeros_like(target)
    for i in range(n_frames):
        torque = kp_arr * (target[i] - q) - kd_arr * qd
        qd += torque * dt
        q += qd * dt
        out[i] = q.copy()
    return out


def main():
    cfg = load_config("config/robot_config.yaml")
    stage1 = json.load(open("data/results/stage1_pd.json"))
    n_joints = cfg["n_joints"]
    joint_names = [j["name"] for j in cfg["joints"]]

    # PD gains
    default_kp = np.full(n_joints, 3.0)
    default_kd = np.full(n_joints, 0.1)
    cal_kp = np.array(stage1["Kp"])
    cal_kd = np.array(stage1["Kd"])

    # Load all three trajectory types
    datasets = [
        ("Step Response (A)", "data/real/trajectory_a_step_real.hdf5"),
        ("Sine Sweep (B)", "data/real/trajectory_b_sine_real.hdf5"),
        ("Multi-Joint (C)", "data/real/trajectory_c_multi_real.hdf5"),
    ]

    for ds_name, real_path in datasets:
        target, real_actual = load_real(real_path)

        sim_default = sim_pd(target, default_kp, default_kd)
        sim_calibrated = sim_pd(target, cal_kp, cal_kd)

        # Per-joint RMSE
        rmse_default = np.sqrt(np.mean((real_actual - sim_default) ** 2, axis=0))
        rmse_cal = np.sqrt(np.mean((real_actual - sim_calibrated) ** 2, axis=0))

        # Correlation
        corr_default = np.array([
            np.corrcoef(real_actual[:, j], sim_default[:, j])[0, 1]
            for j in range(n_joints)
        ])
        corr_cal = np.array([
            np.corrcoef(real_actual[:, j], sim_calibrated[:, j])[0, 1]
            for j in range(n_joints)
        ])

        print(f"\n{'='*70}")
        print(f"  {ds_name}")
        print(f"{'='*70}")
        print(f"{'Joint':<20} {'RMSE_def':>10} {'RMSE_cal':>10} {'Δ%':>8} {'r_def':>8} {'r_cal':>8}")
        print("-" * 70)
        for j in range(n_joints):
            delta = (rmse_cal[j] - rmse_default[j]) / rmse_default[j] * 100
            print(f"{joint_names[j]:<20} {np.degrees(rmse_default[j]):10.3f} {np.degrees(rmse_cal[j]):10.3f} "
                  f"{delta:+7.1f}% {corr_default[j]:8.4f} {corr_cal[j]:8.4f}")
        print(f"{'MEAN':<20} {np.degrees(rmse_default.mean()):10.3f} {np.degrees(rmse_cal.mean()):10.3f} "
              f"{(rmse_cal.mean() - rmse_default.mean()) / rmse_default.mean() * 100:+7.1f}% "
              f"{corr_default.mean():8.4f} {corr_cal.mean():8.4f}")

    # --- Bar chart: RMSE comparison for Step Response ---
    target_a, real_a = load_real("data/real/trajectory_a_step_real.hdf5")
    sim_def_a = sim_pd(target_a, default_kp, default_kd)
    sim_cal_a = sim_pd(target_a, cal_kp, cal_kd)

    rmse_def = np.degrees(np.sqrt(np.mean((real_a - sim_def_a) ** 2, axis=0)))
    rmse_cal = np.degrees(np.sqrt(np.mean((real_a - sim_cal_a) ** 2, axis=0)))

    corr_def = [np.corrcoef(real_a[:, j], sim_def_a[:, j])[0, 1] for j in range(n_joints)]
    corr_cal = [np.corrcoef(real_a[:, j], sim_cal_a[:, j])[0, 1] for j in range(n_joints)]

    short_names = [n.replace("_joint_", "_j") for n in joint_names]
    x = np.arange(n_joints)

    fig, axes = plt.subplots(2, 1, figsize=(16, 10))
    fig.suptitle("PD Calibration: Default vs Calibrated (Stage 1)\nStep Response Trajectory", fontsize=14, fontweight="bold")

    # RMSE bar chart
    ax = axes[0]
    bars1 = ax.bar(x - 0.2, rmse_def, 0.38, label="Default (Kp=3.0, Kd=0.1)", color="#e74c3c", alpha=0.8)
    bars2 = ax.bar(x + 0.2, rmse_cal, 0.38, label="Calibrated (Stage 1)", color="#2ecc71", alpha=0.8)
    ax.axhline(3.0, color="orange", linestyle="--", linewidth=1, label="Acceptable (<3.0°)")
    ax.axhline(1.5, color="green", linestyle="--", linewidth=1, label="Good (<1.5°)")
    ax.set_ylabel("RMSE (deg)")
    ax.set_title("Position RMSE per Joint")
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, rotation=45, fontsize=9)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    # Correlation bar chart
    ax = axes[1]
    ax.bar(x - 0.2, corr_def, 0.38, label="Default", color="#e74c3c", alpha=0.8)
    ax.bar(x + 0.2, corr_cal, 0.38, label="Calibrated", color="#2ecc71", alpha=0.8)
    ax.axhline(0.95, color="green", linestyle="--", linewidth=1, label="Good (>0.95)")
    ax.axhline(0.90, color="orange", linestyle="--", linewidth=1, label="Acceptable (>0.90)")
    ax.set_ylabel("Pearson Correlation")
    ax.set_title("Correlation per Joint (sim vs real)")
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, rotation=45, fontsize=9)
    ax.set_ylim(0.5, 1.05)
    ax.legend(fontsize=9, loc="lower left")
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    out_path = "output/report/before_after_comparison.png"
    plt.savefig(out_path, dpi=150)
    print(f"\nPlot saved: {out_path}")
    plt.close()

    # --- Time-series overlay for a few representative joints ---
    fig, axes = plt.subplots(4, 4, figsize=(20, 16))
    fig.suptitle("Step Response: Real vs Default Sim vs Calibrated Sim\n(first 1000 frames per joint active region)", fontsize=13, fontweight="bold")

    for j in range(n_joints):
        row, col = divmod(j, 4)
        ax = axes[row, col]

        # Find active region for this joint
        traj = target_a[:, j]
        home = traj[0]
        active = np.where(np.abs(traj - home) > 0.005)[0]
        if len(active) > 0:
            s = max(0, active[0] - 50)
            e = min(len(traj), active[0] + 1000)
        else:
            s, e = 0, 1000

        t_sec = np.arange(e - s) / 100.0

        ax.plot(t_sec, np.degrees(real_a[s:e, j]), "b-", linewidth=1.2, label="Real", alpha=0.9)
        ax.plot(t_sec, np.degrees(sim_def_a[s:e, j]), "r--", linewidth=1.0, label="Default", alpha=0.7)
        ax.plot(t_sec, np.degrees(sim_cal_a[s:e, j]), "g-", linewidth=1.0, label="Calibrated", alpha=0.8)
        ax.plot(t_sec, np.degrees(target_a[s:e, j]), "k:", linewidth=0.8, label="Target", alpha=0.5)

        ax.set_title(f"{joint_names[j]}\nKp={cal_kp[j]:.1f} Kd={cal_kd[j]:.2f}", fontsize=9)
        ax.set_xlabel("Time (s)", fontsize=8)
        ax.set_ylabel("Angle (deg)", fontsize=8)
        ax.tick_params(labelsize=7)
        if j == 0:
            ax.legend(fontsize=7, loc="best")
        ax.grid(alpha=0.3)

    plt.tight_layout()
    out_path2 = "output/report/timeseries_before_after.png"
    plt.savefig(out_path2, dpi=150)
    print(f"Plot saved: {out_path2}")
    plt.close()

    # --- PD gains comparison table ---
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 8))
    fig.suptitle("PD Gains: Default → Calibrated (Stage 1, Isaac Sim)", fontsize=13, fontweight="bold")

    ax1.bar(x - 0.2, default_kp, 0.38, label="Default Kp=3.0", color="#95a5a6", alpha=0.8)
    ax1.bar(x + 0.2, cal_kp, 0.38, label="Calibrated Kp", color="#3498db", alpha=0.8)
    ax1.set_ylabel("Kp (Stiffness)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_names, rotation=45, fontsize=9)
    ax1.legend()
    ax1.grid(axis="y", alpha=0.3)

    ax2.bar(x - 0.2, default_kd, 0.38, label="Default Kd=0.1", color="#95a5a6", alpha=0.8)
    ax2.bar(x + 0.2, cal_kd, 0.38, label="Calibrated Kd", color="#e67e22", alpha=0.8)
    ax2.set_ylabel("Kd (Damping)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_names, rotation=45, fontsize=9)
    ax2.legend()
    ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    out_path3 = "output/report/pd_gains_comparison.png"
    plt.savefig(out_path3, dpi=150)
    print(f"Plot saved: {out_path3}")
    plt.close()


if __name__ == "__main__":
    main()

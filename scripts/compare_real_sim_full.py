"""
Compare Real vs Sim (Default PD) vs Sim (Calibrated PD) for trajectories A, B, C.

All HDF5 files are in CONFIG joint order (robot_config.yaml convention).

Usage:
    python scripts/compare_real_sim_full.py --output_dir output/0415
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


def load_config(path="config/robot_config.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)["robot_config"]


def load_real_mean(path):
    with h5py.File(path, "r") as f:
        order = f.attrs.get("joint_order", "unknown")
        if isinstance(order, bytes):
            order = order.decode()
        assert order == "config", f"real data joint_order={order} (expected 'config')"
        if "mean" in f:
            return f["mean/target_position"][:], f["mean/actual_position"][:]
        return f["trial_0/target_position"][:], f["trial_0/actual_position"][:]


def load_sim(path):
    with h5py.File(path, "r") as f:
        return f["target_position"][:], f["actual_position"][:]


def compute_metrics(real_actual, sim_actual, n_joints):
    n = min(len(real_actual), len(sim_actual))
    r, s = real_actual[:n], sim_actual[:n]
    metrics = []
    for j in range(n_joints):
        diff = r[:, j] - s[:, j]
        rmse = float(np.sqrt(np.mean(diff ** 2)))
        std_r, std_s = np.std(r[:, j]), np.std(s[:, j])
        corr = float(np.corrcoef(r[:, j], s[:, j])[0, 1]) if std_r > 1e-8 and std_s > 1e-8 else 0.0
        metrics.append({"rmse_deg": np.degrees(rmse), "corr": corr})
    return metrics


def plot_timeseries(real_target, real_actual, sim_def_actual, sim_cal_actual,
                    metrics_def, metrics_cal, joint_names, title, out_path):
    """4x4 grid: Real(blue) vs Default(red) vs Calibrated(green) vs Target(gray)."""
    n_joints = len(joint_names)
    n = min(len(real_target), len(real_actual), len(sim_def_actual), len(sim_cal_actual))

    fig, axes = plt.subplots(4, 4, figsize=(22, 16))
    fig.suptitle(title + "\nBlue=Real, Red=Default Sim, Green=Calibrated Sim, Gray=Target",
                 fontsize=13, fontweight="bold")

    for j in range(n_joints):
        row, col = divmod(j, 4)
        ax = axes[row, col]

        # Find active region
        traj = real_target[:n, j]
        home = traj[0]
        active = np.where(np.abs(traj - home) > 0.005)[0]
        if len(active) > 0:
            s = max(0, active[0] - 50)
            e = min(n, active[0] + 1500)
        else:
            s, e = 0, min(1500, n)

        t_sec = np.arange(e - s) / 100.0
        ax.plot(t_sec, np.degrees(real_actual[s:e, j]), "b-", lw=1.3, label="Real", alpha=0.9)
        ax.plot(t_sec, np.degrees(sim_def_actual[s:e, j]), "r--", lw=1.0, label="Default", alpha=0.6)
        ax.plot(t_sec, np.degrees(sim_cal_actual[s:e, j]), "g-", lw=1.0, label="Calibrated", alpha=0.8)
        ax.plot(t_sec, np.degrees(real_target[s:e, j]), "k:", lw=0.7, label="Target", alpha=0.4)

        rd = metrics_def[j]["rmse_deg"]
        rc = metrics_cal[j]["rmse_deg"]
        delta = (rc - rd) / rd * 100 if rd > 0 else 0
        improved = "↓" if rc < rd else "↑"
        ax.set_title(f"{joint_names[j]}\nRMSE: {rd:.2f}→{rc:.2f}° ({delta:+.0f}% {improved})", fontsize=9)
        ax.set_xlabel("Time (s)", fontsize=8)
        ax.set_ylabel("Angle (deg)", fontsize=8)
        ax.tick_params(labelsize=7)
        if j == 0:
            ax.legend(fontsize=7)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=130)
    plt.close()


def plot_bars(metrics_def_by_traj, metrics_cal_by_traj, joint_names, out_path):
    """Bar chart: per-trajectory per-joint RMSE, default vs calibrated."""
    n_joints = len(joint_names)
    short = [n.replace("_joint_", "_j") for n in joint_names]
    x = np.arange(n_joints)

    trajs = list(metrics_def_by_traj.keys())
    fig, axes = plt.subplots(len(trajs), 1, figsize=(16, 5 * len(trajs)))
    if len(trajs) == 1:
        axes = [axes]
    fig.suptitle("Real vs Sim: Default PD vs Calibrated PD — RMSE per Joint",
                 fontsize=14, fontweight="bold")

    for ax, name in zip(axes, trajs):
        mdef = metrics_def_by_traj[name]
        mcal = metrics_cal_by_traj[name]
        rmse_d = [m["rmse_deg"] for m in mdef]
        rmse_c = [m["rmse_deg"] for m in mcal]
        mean_d = np.mean(rmse_d)
        mean_c = np.mean(rmse_c)
        delta = (mean_c - mean_d) / mean_d * 100 if mean_d > 0 else 0

        ax.bar(x - 0.2, rmse_d, 0.38,
               label=f"Default (Kp=3.0, Kd=0.1) — mean {mean_d:.2f}°", color="#e74c3c", alpha=0.8)
        ax.bar(x + 0.2, rmse_c, 0.38,
               label=f"Calibrated (Stage1 v2) — mean {mean_c:.2f}° ({delta:+.1f}%)", color="#2ecc71", alpha=0.8)
        ax.axhline(3.0, color="orange", ls="--", lw=1)
        ax.axhline(1.5, color="green", ls="--", lw=1)
        ax.set_ylabel("RMSE (deg)")
        ax.set_title(f"Trajectory {name}")
        ax.set_xticks(x)
        ax.set_xticklabels(short, rotation=45, fontsize=9)
        ax.legend(fontsize=9)
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default="output/0415")
    args = parser.parse_args()

    cfg = load_config()
    n_joints = cfg["n_joints"]
    joint_names = [j["name"] for j in cfg["joints"]]

    datasets = [
        ("A step",
         "data/real/trajectory_a_step_real_20260413_230858.hdf5",
         "data/sim/trajectory_a_default.hdf5",
         "data/sim/trajectory_a_calibrated.hdf5"),
        ("B sine",
         "data/real/trajectory_b_sine_real_20260413_231957.hdf5",
         "data/sim/trajectory_b_default.hdf5",
         "data/sim/trajectory_b_calibrated.hdf5"),
        ("C multi",
         "data/real/trajectory_c_multi_real_20260413_235405.hdf5",
         "data/sim/trajectory_c_default.hdf5",
         "data/sim/trajectory_c_calibrated.hdf5"),
    ]

    os.makedirs(args.output_dir, exist_ok=True)

    metrics_def_all = {}
    metrics_cal_all = {}
    summary = {}

    for name, real_path, sim_def_path, sim_cal_path in datasets:
        print(f"\n{'='*72}")
        print(f"  {name}")
        print(f"{'='*72}")
        real_target, real_actual = load_real_mean(real_path)
        _, sim_def_actual = load_sim(sim_def_path)
        _, sim_cal_actual = load_sim(sim_cal_path)

        met_def = compute_metrics(real_actual, sim_def_actual, n_joints)
        met_cal = compute_metrics(real_actual, sim_cal_actual, n_joints)
        metrics_def_all[name] = met_def
        metrics_cal_all[name] = met_cal

        # Print table
        print(f"  {'Joint':<20} {'RMSE_def':>9} {'RMSE_cal':>9} {'Δ':>7} {'r_def':>7} {'r_cal':>7}")
        print(f"  {'-'*65}")
        for j in range(n_joints):
            rd, rc = met_def[j]["rmse_deg"], met_cal[j]["rmse_deg"]
            cd, cc = met_def[j]["corr"], met_cal[j]["corr"]
            delta = (rc - rd) / rd * 100 if rd > 0 else 0
            marker = " *" if rc < rd else ""
            print(f"  {joint_names[j]:<20} {rd:9.3f} {rc:9.3f} {delta:+6.1f}% {cd:7.4f} {cc:7.4f}{marker}")

        mean_def = np.mean([m["rmse_deg"] for m in met_def])
        mean_cal = np.mean([m["rmse_deg"] for m in met_cal])
        corr_def = np.mean([m["corr"] for m in met_def])
        corr_cal = np.mean([m["corr"] for m in met_cal])
        delta_mean = (mean_cal - mean_def) / mean_def * 100 if mean_def > 0 else 0
        improved = sum(1 for j in range(n_joints) if met_cal[j]["rmse_deg"] < met_def[j]["rmse_deg"])

        print(f"  {'-'*65}")
        print(f"  {'MEAN':<20} {mean_def:9.3f} {mean_cal:9.3f} {delta_mean:+6.1f}% {corr_def:7.4f} {corr_cal:7.4f}")
        print(f"  Improved: {improved}/{n_joints} joints")

        summary[name] = {
            "default": {"mean_rmse_deg": float(mean_def), "mean_corr": float(corr_def)},
            "calibrated": {"mean_rmse_deg": float(mean_cal), "mean_corr": float(corr_cal)},
            "delta_pct": float(delta_mean),
            "improved_joints": improved,
        }

        # Timeseries PNG
        slug = name.lower().replace(" ", "_")
        plot_timeseries(
            real_target, real_actual, sim_def_actual, sim_cal_actual,
            met_def, met_cal, joint_names,
            title=f"Trajectory {name}: Real vs Default Sim vs Calibrated Sim",
            out_path=os.path.join(args.output_dir, f"timeseries_{slug}.png"),
        )
        print(f"  Plot: {args.output_dir}/timeseries_{slug}.png")

    # Combined bar chart
    bar_path = os.path.join(args.output_dir, "rmse_bars_default_vs_calibrated.png")
    plot_bars(metrics_def_all, metrics_cal_all, joint_names, bar_path)
    print(f"\nBar chart: {bar_path}")

    # Save JSON
    json_path = os.path.join(args.output_dir, "metrics.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2, default=float)
    print(f"Metrics: {json_path}")

    # Final summary
    print(f"\n{'='*60}")
    print(f"  Final Summary: Default PD vs Calibrated PD")
    print(f"{'='*60}")
    print(f"  {'Traj':<10} {'Def RMSE':>10} {'Cal RMSE':>10} {'Δ':>8} {'Improved':>10}")
    for name, s in summary.items():
        print(f"  {name:<10} {s['default']['mean_rmse_deg']:8.3f}° {s['calibrated']['mean_rmse_deg']:8.3f}° "
              f"{s['delta_pct']:+6.1f}% {s['improved_joints']:>5}/16")


if __name__ == "__main__":
    main()

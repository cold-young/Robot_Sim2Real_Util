"""
Compare Real vs Sim (default PD) for trajectories A, B, C.

Both HDF5s are in CONFIG joint order (robot_config.yaml convention), so
direct comparison is valid without any remapping.

Usage:
    python scripts/compare_real_sim_3traj.py
"""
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
    r = real_actual[:n]
    s = sim_actual[:n]
    metrics = []
    for j in range(n_joints):
        diff = r[:, j] - s[:, j]
        rmse = float(np.sqrt(np.mean(diff ** 2)))
        corr = float(np.corrcoef(r[:, j], s[:, j])[0, 1]) if np.std(r[:, j]) > 1e-8 and np.std(s[:, j]) > 1e-8 else 0.0
        metrics.append({"rmse_deg": np.degrees(rmse), "corr": corr})
    return metrics


def plot_trajectory_comparison(real_target, real_actual, sim_actual, metrics, joint_names, title, out_path, max_frames=None):
    """4x4 grid of per-joint timeseries: Real vs Sim (default) vs Target."""
    n_joints = len(joint_names)
    n = min(len(real_target), len(real_actual), len(sim_actual))
    if max_frames:
        n = min(n, max_frames)

    fig, axes = plt.subplots(4, 4, figsize=(22, 16))
    fig.suptitle(title, fontsize=14, fontweight="bold")

    t_sec = np.arange(n) / 100.0
    for j in range(n_joints):
        row, col = divmod(j, 4)
        ax = axes[row, col]
        ax.plot(t_sec, np.degrees(real_actual[:n, j]), "b-", lw=1.2, label="Real", alpha=0.9)
        ax.plot(t_sec, np.degrees(sim_actual[:n, j]), "r--", lw=1.0, label="Sim (default)", alpha=0.8)
        ax.plot(t_sec, np.degrees(real_target[:n, j]), "k:", lw=0.7, label="Target", alpha=0.5)
        ax.set_title(f"{joint_names[j]}  RMSE={metrics[j]['rmse_deg']:.2f}°  r={metrics[j]['corr']:.3f}", fontsize=9)
        ax.set_xlabel("Time (s)", fontsize=8)
        ax.set_ylabel("Angle (deg)", fontsize=8)
        ax.tick_params(labelsize=7)
        if j == 0:
            ax.legend(fontsize=8, loc="best")
        ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=130)
    plt.close()
    print(f"  Saved: {out_path}")


def plot_bars(metrics_by_traj, joint_names, out_path):
    """Bar chart: per-joint RMSE for each trajectory."""
    n_joints = len(joint_names)
    x = np.arange(n_joints)
    short = [n.replace("_joint_", "_j") for n in joint_names]
    fig, axes = plt.subplots(2, 1, figsize=(16, 10))
    fig.suptitle("Real vs Sim (Default PD, Kp=3.0 Kd=0.1): per-joint RMSE & Correlation", fontsize=14, fontweight="bold")

    colors = {"A step": "#e74c3c", "B sine": "#3498db", "C multi": "#2ecc71"}
    width = 0.28
    offsets = {"A step": -width, "B sine": 0, "C multi": width}

    ax = axes[0]
    for name, mets in metrics_by_traj.items():
        ax.bar(x + offsets[name], [m["rmse_deg"] for m in mets], width,
               label=f"{name} — mean {np.mean([m['rmse_deg'] for m in mets]):.2f}°", color=colors[name], alpha=0.85)
    ax.axhline(3.0, color="orange", ls="--", lw=1, label="Acceptable (<3.0°)")
    ax.axhline(1.5, color="green", ls="--", lw=1, label="Good (<1.5°)")
    ax.set_ylabel("RMSE (deg)")
    ax.set_title("Position RMSE per Joint (lower is better)")
    ax.set_xticks(x)
    ax.set_xticklabels(short, rotation=45, fontsize=9)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    ax = axes[1]
    for name, mets in metrics_by_traj.items():
        ax.bar(x + offsets[name], [m["corr"] for m in mets], width,
               label=f"{name} — mean {np.mean([m['corr'] for m in mets]):.4f}", color=colors[name], alpha=0.85)
    ax.axhline(0.95, color="green", ls="--", lw=1, label="Good (>0.95)")
    ax.axhline(0.90, color="orange", ls="--", lw=1, label="Acceptable (>0.90)")
    ax.set_ylabel("Pearson Correlation")
    ax.set_title("Correlation per Joint (higher is better)")
    ax.set_xticks(x)
    ax.set_xticklabels(short, rotation=45, fontsize=9)
    all_corrs = [m["corr"] for mets in metrics_by_traj.values() for m in mets]
    ax.set_ylim(max(0, min(all_corrs) - 0.1), 1.05)
    ax.legend(fontsize=9, loc="lower left")
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved: {out_path}")


def main():
    cfg = load_config()
    n_joints = cfg["n_joints"]
    joint_names = [j["name"] for j in cfg["joints"]]

    datasets = [
        ("A step", "data/real/trajectory_a_step_real_20260413_230858.hdf5",
         "data/sim/trajectory_a_default.hdf5"),
        ("B sine", "data/real/trajectory_b_sine_real_20260413_231957.hdf5",
         "data/sim/trajectory_b_default.hdf5"),
        ("C multi", "data/real/trajectory_c_multi_real_20260413_235405.hdf5",
         "data/sim/trajectory_c_default.hdf5"),
    ]

    out_dir = "output/report_3traj"
    os.makedirs(out_dir, exist_ok=True)

    metrics_by_traj = {}
    summary = {}

    for name, real_path, sim_path in datasets:
        print(f"\n{'='*72}")
        print(f"  {name}")
        print(f"{'='*72}")
        real_target, real_actual = load_real_mean(real_path)
        sim_target, sim_actual = load_sim(sim_path)
        print(f"  real_actual: {real_actual.shape}, sim_actual: {sim_actual.shape}")

        # Verify target trajectories are the same (should be if HDF5 loaded same)
        nmin = min(len(real_target), len(sim_target))
        target_match = np.allclose(real_target[:nmin], sim_target[:nmin], atol=1e-4)
        print(f"  target match: {target_match}")

        metrics = compute_metrics(real_actual, sim_actual, n_joints)
        metrics_by_traj[name] = metrics

        # Print table
        print(f"  {'Joint':<20} {'RMSE(deg)':>10} {'Corr':>8}")
        print(f"  {'-'*42}")
        for j in range(n_joints):
            print(f"  {joint_names[j]:<20} {metrics[j]['rmse_deg']:10.3f} {metrics[j]['corr']:8.4f}")
        mean_rmse = np.mean([m["rmse_deg"] for m in metrics])
        mean_corr = np.mean([m["corr"] for m in metrics])
        print(f"  {'MEAN':<20} {mean_rmse:10.3f} {mean_corr:8.4f}")

        summary[name] = {"mean_rmse_deg": float(mean_rmse), "mean_corr": float(mean_corr),
                         "per_joint": {joint_names[j]: metrics[j] for j in range(n_joints)}}

        # Timeseries PNG
        slug = name.lower().replace(" ", "_")
        plot_trajectory_comparison(
            real_target, real_actual, sim_actual, metrics, joint_names,
            title=f"Real vs Sim (default PD) — Trajectory {name}",
            out_path=os.path.join(out_dir, f"timeseries_{slug}.png"),
        )

    # Combined bar chart
    plot_bars(metrics_by_traj, joint_names, os.path.join(out_dir, "rmse_correlation_bars.png"))

    # Save metrics JSON
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=2, default=float)
    print(f"\nMetrics JSON: {os.path.join(out_dir, 'metrics.json')}")

    # Summary table
    print(f"\n{'='*60}")
    print(f"  Summary: Real vs Sim (Default PD, Kp=3.0 Kd=0.1)")
    print(f"{'='*60}")
    print(f"  {'Trajectory':<12} {'Mean RMSE':>12} {'Mean Corr':>12}")
    for name, s in summary.items():
        print(f"  {name:<12} {s['mean_rmse_deg']:10.3f}° {s['mean_corr']:12.4f}")


if __name__ == "__main__":
    main()

"""
Time-aligned Real vs Sim comparison (A step + C multi, default PD vs calibrated).

Critical fix over compare_real_sim_full.py:
  - Real HDF5 frames are sampled at ~60 Hz (recv_time tells us).
  - Sim HDF5 frames are at sim control rate (default 100 Hz).
  - Direct frame-index comparison is INVALID because physical time per frame differs.
  - This script resamples both onto a common 60 Hz time grid using linear interpolation.

Usage:
    python scripts/compare_real_sim_aligned.py --output_dir output/0415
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


# ─── Constants ────────────────────────────────────────────────────────
COMMON_RATE_HZ = 60.0   # resample both real and sim to this rate
MOVE_THRESHOLD_RAD = np.radians(0.5)  # joint is "moving" if target std > this


def load_config(path="config/robot_config.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)["robot_config"]


def load_real_with_time(path):
    """Return (target, actual, timestamps) with real robot timing (recv_time based)."""
    with h5py.File(path, "r") as f:
        order = f.attrs.get("joint_order", "unknown")
        if isinstance(order, bytes):
            order = order.decode()
        assert order == "config", f"real data joint_order={order}"

        # Use trial_0 for timing (mean trial has no recv_time)
        recv_time = f["trial_0/recv_time"][:]
        t_rel = recv_time - recv_time[0]

        if "mean" in f:
            target = f["mean/target_position"][:]
            actual = f["mean/actual_position"][:]
            # mean may have fewer frames than trial_0 — align by truncation
            n = min(len(target), len(t_rel))
            target, actual, t_rel = target[:n], actual[:n], t_rel[:n]
        else:
            target = f["trial_0/target_position"][:]
            actual = f["trial_0/actual_position"][:]

    return target, actual, t_rel


def load_sim_with_time(path, control_dt=None):
    """Return (target, actual, timestamps) with sim timing."""
    with h5py.File(path, "r") as f:
        target = f["target_position"][:]
        actual = f["actual_position"][:]
        # Derive control_dt from attrs if available
        if control_dt is None:
            dur = f.attrs.get("trajectory_duration_s", None)
            n = len(target)
            if dur is not None:
                control_dt = float(dur) / n
            else:
                control_dt = 0.01  # fallback
    t_rel = np.arange(len(target)) * control_dt
    return target, actual, t_rel


def resample_to_rate(t_src, data_src, rate_hz, t_max=None):
    """Linear-interpolate data[T x J] to uniform grid at rate_hz starting at t=0."""
    if t_max is None:
        t_max = t_src[-1]
    dt = 1.0 / rate_hz
    t_new = np.arange(0, t_max + dt / 2, dt)
    n_joints = data_src.shape[1]
    out = np.zeros((len(t_new), n_joints), dtype=np.float32)
    for j in range(n_joints):
        out[:, j] = np.interp(t_new, t_src, data_src[:, j])
    return t_new, out


def align_real_sim(real_target, real_actual, t_real,
                   sim_target, sim_actual, t_sim,
                   rate_hz=COMMON_RATE_HZ):
    """Resample real+sim to common rate. Returns same signals on shared time axis."""
    # Use the shorter real time as the comparison window
    t_max = min(t_real[-1], t_sim[-1])
    t_new, real_tgt = resample_to_rate(t_real, real_target, rate_hz, t_max)
    _, real_act = resample_to_rate(t_real, real_actual, rate_hz, t_max)
    _, sim_tgt = resample_to_rate(t_sim, sim_target, rate_hz, t_max)
    _, sim_act = resample_to_rate(t_sim, sim_actual, rate_hz, t_max)
    return t_new, real_tgt, real_act, sim_tgt, sim_act


def compute_metrics(real_actual, sim_actual, target, n_joints):
    """Per-joint RMSE, correlation. Joints with target std < threshold: moved=False."""
    out = []
    for j in range(n_joints):
        if target[:, j].std() < MOVE_THRESHOLD_RAD:
            out.append({"rmse_deg": None, "corr": None, "moved": False})
            continue
        diff = real_actual[:, j] - sim_actual[:, j]
        rmse = float(np.sqrt(np.mean(diff ** 2)))
        std_r, std_s = np.std(real_actual[:, j]), np.std(sim_actual[:, j])
        corr = float(np.corrcoef(real_actual[:, j], sim_actual[:, j])[0, 1]) if std_r > 1e-8 and std_s > 1e-8 else 0.0
        out.append({"rmse_deg": float(np.degrees(rmse)), "corr": corr, "moved": True})
    return out


def plot_bars(metrics_by_pair, joint_names, out_path, title):
    """Bar chart: per-trajectory per-joint RMSE, comparing pairs of configs."""
    n_joints = len(joint_names)
    short = [n.replace("_joint_", "_j") for n in joint_names]
    x = np.arange(n_joints)
    n_subplots = len(metrics_by_pair)
    fig, axes = plt.subplots(n_subplots, 1, figsize=(16, 5 * n_subplots))
    if n_subplots == 1:
        axes = [axes]
    fig.suptitle(title, fontsize=13, fontweight="bold")

    for ax, (name, (label_a, met_a, label_b, met_b)) in zip(axes, metrics_by_pair.items()):
        rmse_a = [m["rmse_deg"] if m["moved"] else 0 for m in met_a]
        rmse_b = [m["rmse_deg"] if m["moved"] else 0 for m in met_b]
        valid_a = [m["rmse_deg"] for m in met_a if m["moved"]]
        valid_b = [m["rmse_deg"] for m in met_b if m["moved"]]
        mean_a = np.mean(valid_a) if valid_a else 0
        mean_b = np.mean(valid_b) if valid_b else 0
        delta = (mean_b - mean_a) / mean_a * 100 if mean_a > 0 else 0
        n_moved = sum(1 for m in met_a if m["moved"])

        ax.bar(x - 0.2, rmse_a, 0.38, color="#e74c3c", alpha=0.85,
               label=f"{label_a} — mean {mean_a:.2f}° (n={n_moved})")
        ax.bar(x + 0.2, rmse_b, 0.38, color="#2ecc71", alpha=0.85,
               label=f"{label_b} — mean {mean_b:.2f}° ({delta:+.1f}%)")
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
    parser.add_argument("--rate_hz", type=float, default=COMMON_RATE_HZ)
    args = parser.parse_args()

    cfg = load_config()
    n_joints = cfg["n_joints"]
    joint_names = [j["name"] for j in cfg["joints"]]

    os.makedirs(args.output_dir, exist_ok=True)

    datasets = [
        ("A step",
         "data/real/trajectory_a_step_real_20260413_230858.hdf5",
         "data/sim/trajectory_a_default.hdf5",
         "data/sim/trajectory_a_cmaes.hdf5"),
        ("C multi",
         "data/real/trajectory_c_multi_real_20260413_235405.hdf5",
         "data/sim/trajectory_c_default.hdf5",
         "data/sim/trajectory_c_cmaes.hdf5"),
    ]

    default_summary = {}
    cmaes_summary = {}
    for name, rp, dp, cp in datasets:
        print(f"\n{'=' * 72}\n  {name}\n{'=' * 72}")
        real_tgt_raw, real_act_raw, t_real = load_real_with_time(rp)
        sim_tgt_d_raw, sim_act_d_raw, t_sim_d = load_sim_with_time(dp)
        sim_tgt_c_raw, sim_act_c_raw, t_sim_c = load_sim_with_time(cp)

        print(f"  Real:          {len(t_real):5d} frames over {t_real[-1]:6.2f}s → {len(t_real)/t_real[-1]:5.2f} Hz")
        print(f"  Sim (default): {len(t_sim_d):5d} frames over {t_sim_d[-1]:6.2f}s → {len(t_sim_d)/t_sim_d[-1]:5.2f} Hz")

        # Align real vs default sim
        t_new, real_tgt_d, real_act_d, sim_tgt_d, sim_act_d = align_real_sim(
            real_tgt_raw, real_act_raw, t_real,
            sim_tgt_d_raw, sim_act_d_raw, t_sim_d, args.rate_hz)

        # Align real vs cmaes sim
        _, _, real_act_c, _, sim_act_c = align_real_sim(
            real_tgt_raw, real_act_raw, t_real,
            sim_tgt_c_raw, sim_act_c_raw, t_sim_c, args.rate_hz)

        print(f"  Aligned: {len(t_new)} frames at {args.rate_hz} Hz")

        # Metrics using target from real (same for both sims after resample)
        met_def = compute_metrics(real_act_d, sim_act_d, real_tgt_d, n_joints)
        met_cma = compute_metrics(real_act_c, sim_act_c, real_tgt_d, n_joints)

        print(f"\n  {'Joint':<20} {'RMSE_def':>9} {'RMSE_cma':>9} {'Δ':>7}")
        print(f"  {'-'*50}")
        for j in range(n_joints):
            if met_def[j]["moved"]:
                rd = met_def[j]["rmse_deg"]
                rc = met_cma[j]["rmse_deg"]
                d = (rc - rd) / rd * 100 if rd > 0 else 0
                mark = " *" if rc < rd else ""
                print(f"  {joint_names[j]:<20} {rd:9.3f} {rc:9.3f} {d:+6.1f}%{mark}")
        valid_d = [m["rmse_deg"] for m in met_def if m["moved"]]
        valid_c = [m["rmse_deg"] for m in met_cma if m["moved"]]
        mean_d = np.mean(valid_d)
        mean_c = np.mean(valid_c)
        print(f"  {'-'*50}")
        print(f"  {'MEAN (moving)':<20} {mean_d:9.3f} {mean_c:9.3f} {(mean_c-mean_d)/mean_d*100:+6.1f}%")

        default_summary[name] = met_def
        cmaes_summary[name] = met_cma

    # Bar chart
    pairs = {name: ("Default PD", default_summary[name], "CMA-ES PD", cmaes_summary[name])
             for name in default_summary}
    plot_bars(pairs, joint_names,
              os.path.join(args.output_dir, "rmse_aligned_default_vs_cmaes.png"),
              f"Rate-aligned @ {args.rate_hz} Hz: Default PD vs CMA-ES PD (moving joints)")

    # JSON
    out_json = {}
    for name in default_summary:
        valid_d = [m["rmse_deg"] for m in default_summary[name] if m["moved"]]
        valid_c = [m["rmse_deg"] for m in cmaes_summary[name] if m["moved"]]
        out_json[name] = {
            "default": {"mean_rmse_deg": float(np.mean(valid_d)), "per_joint": default_summary[name]},
            "cmaes": {"mean_rmse_deg": float(np.mean(valid_c)), "per_joint": cmaes_summary[name]},
            "rate_hz": args.rate_hz,
        }
    with open(os.path.join(args.output_dir, "metrics_aligned.json"), "w") as f:
        json.dump(out_json, f, indent=2, default=float)

    print(f"\n{'='*60}\n  Final (rate-aligned @ {args.rate_hz} Hz)\n{'='*60}")
    for name in default_summary:
        valid_d = [m["rmse_deg"] for m in default_summary[name] if m["moved"]]
        valid_c = [m["rmse_deg"] for m in cmaes_summary[name] if m["moved"]]
        md, mc = np.mean(valid_d), np.mean(valid_c)
        print(f"  {name:<10} {md:8.3f}° → {mc:8.3f}° ({(mc-md)/md*100:+.1f}%)")

    print(f"\nSaved: {args.output_dir}/rmse_aligned_default_vs_cmaes.png")
    print(f"Saved: {args.output_dir}/metrics_aligned.json")


if __name__ == "__main__":
    main()

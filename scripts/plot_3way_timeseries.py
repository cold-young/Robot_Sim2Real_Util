"""
3-way trajectory timeseries: Real / Target / Sim (kistar.py values).

For each trajectory (A/B/C), generate 4x4 grid PNG showing:
  - Blue: Real robot actual position
  - Gray dotted: Target command
  - Green: Simulation actual position (with current kistar.py PD)

Both real and sim are at 60 Hz. Comparison is by frame index.

Usage:
    python scripts/plot_3way_timeseries.py --output_dir output/0415
"""
import argparse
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


def load_real(path):
    with h5py.File(path, "r") as f:
        if "mean" in f:
            return f["mean/target_position"][:], f["mean/actual_position"][:]
        return f["trial_0/target_position"][:], f["trial_0/actual_position"][:]


def load_sim(path):
    with h5py.File(path, "r") as f:
        return f["target_position"][:], f["actual_position"][:]


def plot_one(name, real_target, real_actual, sim_actual, joint_names, out_path,
             rate_hz=60.0, title_extra=""):
    n = min(len(real_target), len(real_actual), len(sim_actual))
    n_joints = len(joint_names)
    t_sec = np.arange(n) / rate_hz

    fig, axes = plt.subplots(4, 4, figsize=(22, 16))
    fig.suptitle(f"{name} — Real vs Target vs Sim (kistar.py){title_extra}\n"
                 f"Blue=Real, Gray dotted=Target, Green=Sim (CMA-ES v2 PD + armature)",
                 fontsize=13, fontweight="bold")

    for j in range(n_joints):
        row, col = divmod(j, 4)
        ax = axes[row, col]
        ax.plot(t_sec, np.degrees(real_actual[:n, j]), "b-", lw=1.1, alpha=0.9, label="Real")
        ax.plot(t_sec, np.degrees(real_target[:n, j]), "k:", lw=0.8, alpha=0.6, label="Target")
        ax.plot(t_sec, np.degrees(sim_actual[:n, j]), "g-", lw=1.0, alpha=0.85, label="Sim")

        # RMSE of real vs sim
        diff = real_actual[:n, j] - sim_actual[:n, j]
        rmse = np.degrees(np.sqrt(np.mean(diff ** 2)))
        ax.set_title(f"{joint_names[j]}  RMSE(real,sim)={rmse:.2f}°", fontsize=9)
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default="output/0415")
    args = parser.parse_args()

    cfg = load_config()
    joint_names = [j["name"] for j in cfg["joints"]]
    os.makedirs(args.output_dir, exist_ok=True)

    datasets = [
        ("Trajectory A (step response)",
         "data/real/trajectory_a_step_real_20260415_174258.hdf5",
         "data/sim/trajectory_a_v2.hdf5",
         "kistar_trajectory_a.png"),
        ("Trajectory B (sine sweep)",
         "data/real/trajectory_b_sine_real_20260415_173437.hdf5",
         "data/sim/trajectory_b_v2.hdf5",
         "kistar_trajectory_b.png"),
        ("Trajectory C (multi-joint)",
         "data/real/trajectory_c_multi_real_20260415_175217.hdf5",
         "data/sim/trajectory_c_v2.hdf5",
         "kistar_trajectory_c.png"),
    ]

    for name, rp, sp, out_name in datasets:
        print(f"\n{name}")
        real_target, real_actual = load_real(rp)
        sim_target, sim_actual = load_sim(sp)
        print(f"  Real: {real_actual.shape}, Sim: {sim_actual.shape}")
        # Sanity check: targets should match
        nmin = min(len(real_target), len(sim_target))
        if not np.allclose(real_target[:nmin], sim_target[:nmin], atol=1e-3):
            print(f"  [WARNING] target mismatch — max diff {np.max(np.abs(real_target[:nmin] - sim_target[:nmin])):.4f} rad")

        out_path = os.path.join(args.output_dir, out_name)
        plot_one(name, real_target, real_actual, sim_actual, joint_names, out_path)


if __name__ == "__main__":
    main()

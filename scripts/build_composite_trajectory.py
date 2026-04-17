"""
Build a composite trajectory from trajectory A by concatenating each joint's
active step-response region (300 frames per joint).

Output HDF5 mirrors the trajectory_a_step.hdf5 structure but has 4800 frames
covering all 16 joints' step responses.

Usage:
    python scripts/build_composite_trajectory.py \
        --real data/real/trajectory_a_step_real_20260413_230858.hdf5 \
        --out_traj data/trajectories/trajectory_a_composite.hdf5 \
        --out_real data/real/trajectory_a_composite_real.hdf5 \
        --frames_per_joint 300
"""
import argparse
import json
import os
import numpy as np
import h5py
import yaml


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--traj", default="data/trajectories/trajectory_a_step.hdf5",
                        help="Source trajectory HDF5 (target positions)")
    parser.add_argument("--real", required=True,
                        help="Real data HDF5 matching --traj (for real_actual extraction)")
    parser.add_argument("--out_traj", default="data/trajectories/trajectory_a_composite.hdf5")
    parser.add_argument("--out_real", default="data/real/trajectory_a_composite_real.hdf5")
    parser.add_argument("--config", default="config/robot_config.yaml")
    parser.add_argument("--frames_per_joint", type=int, default=300)
    parser.add_argument("--pre_settle", type=int, default=50,
                        help="Frames before step onset to include (for init condition)")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)["robot_config"]
    n_joints = cfg["n_joints"]
    joint_names = [j["name"] for j in cfg["joints"]]

    # Load source trajectory
    with h5py.File(args.traj, "r") as f:
        src_target = f["target_position"][:]
        src_meta_json = f.attrs.get("metadata_json", "{}")

    # Load real data
    with h5py.File(args.real, "r") as f:
        if "mean" in f:
            real_target = f["mean/target_position"][:]
            real_actual = f["mean/actual_position"][:]
        elif "trial_0" in f:
            real_target = f["trial_0/target_position"][:]
            real_actual = f["trial_0/actual_position"][:]
        else:
            real_target = f["target_position"][:]
            real_actual = f["actual_position"][:]
        real_attrs = dict(f.attrs)

    # Sanity: real and src_target should align at the frame level
    n_frames = min(len(src_target), len(real_target))
    assert np.allclose(src_target[:n_frames], real_target[:n_frames], atol=1e-3), \
        "Trajectory HDF5 and real data targets don't match!"

    print(f"Source trajectory: {src_target.shape}")
    print(f"Real actual: {real_actual.shape}")

    # For each joint, find its active region
    segments = []
    real_segments = []
    metadata = {"type": "composite_step", "frames_per_joint": args.frames_per_joint,
                "source_trajectory": args.traj, "source_real": args.real,
                "segments": []}

    for ji in range(n_joints):
        traj_j = src_target[:, ji]
        home = traj_j[0]
        active = np.where(np.abs(traj_j - home) > 0.005)[0]
        if len(active) == 0:
            print(f"  [WARN] joint {ji} ({joint_names[ji]}) has no active region, skipping")
            continue

        # Start a bit before first active frame (for settle)
        start = max(0, active[0] - args.pre_settle)
        end = min(len(src_target), start + args.frames_per_joint)
        # Adjust start backwards if not enough frames
        if end - start < args.frames_per_joint:
            start = max(0, end - args.frames_per_joint)

        seg_tgt = src_target[start:end]
        seg_real = real_actual[start:end]

        print(f"  joint {ji:2d} {joint_names[ji]:<20}: frames [{start:5d}..{end:5d}] ({end - start} frames)")

        metadata["segments"].append({
            "joint_idx": ji, "joint_name": joint_names[ji],
            "src_start": int(start), "src_end": int(end), "n_frames": int(end - start),
        })
        segments.append(seg_tgt)
        real_segments.append(seg_real)

    composite_target = np.concatenate(segments, axis=0).astype(np.float32)
    composite_actual = np.concatenate(real_segments, axis=0).astype(np.float32)

    print(f"\nComposite shape: {composite_target.shape}")

    # Save composite trajectory
    os.makedirs(os.path.dirname(args.out_traj), exist_ok=True)
    with h5py.File(args.out_traj, "w") as f:
        f.create_dataset("target_position", data=composite_target)
        rate_hz = cfg.get("recording_rate_hz", 100)
        f.create_dataset("timestamps",
                         data=np.arange(len(composite_target), dtype=np.float64) / rate_hz)
        f.attrs["type"] = "composite_step"
        f.attrs["n_joints"] = n_joints
        f.attrs["n_frames"] = len(composite_target)
        f.attrs["rate_hz"] = rate_hz
        f.attrs["duration_s"] = float(len(composite_target) / rate_hz)
        f.attrs["joint_names"] = [n for n in joint_names]
        f.attrs["metadata_json"] = json.dumps(metadata, indent=2)
    print(f"Saved composite trajectory: {args.out_traj}")

    # Save composite real data
    os.makedirs(os.path.dirname(args.out_real), exist_ok=True)
    with h5py.File(args.out_real, "w") as f:
        f.attrs["joint_order"] = "config"
        f.attrs["joint_names"] = [n for n in joint_names]
        f.attrs["n_trials"] = 1
        f.attrs["source_real"] = args.real
        f.attrs["composite_metadata_json"] = json.dumps(metadata, indent=2)
        grp = f.create_group("trial_0")
        grp.create_dataset("target_position", data=composite_target)
        grp.create_dataset("actual_position", data=composite_actual)
        # Fake timestamps at 60 Hz (approximate real rate)
        grp.create_dataset("recv_time", data=np.arange(len(composite_target)) * (1.0 / 60.0))
    print(f"Saved composite real data: {args.out_real}")


if __name__ == "__main__":
    main()

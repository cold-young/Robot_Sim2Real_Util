"""
Real Robot Data Collection for PD Calibration.

Sends calibration trajectories to the real KISTAR hand via UDP,
collects response data (joint_angle, joint_current, etc.) and saves to HDF5.

Protocol (matching real_robot_move.cpp):
  - Send: int16 joint values (16) + "1,1\\n" via UDP
  - Receive: float CSV (111+ values) = joint_angle(16) + joint_current(16)
             + FT(12) + contact(60) + obj_pose(7) + tip_pos(12) + tip_quat(16)

Usage:
    python scripts/collect_real_data.py --trajectory data/trajectories/trajectory_a_step.hdf5
    python scripts/collect_real_data.py --trajectory data/trajectories/trajectory_a_step.hdf5 --repeat 3
"""

from __future__ import annotations

import argparse
import os
import sys
import socket
import struct
import time
import yaml
import numpy as np
import h5py
from pathlib import Path
from datetime import datetime

# Force unbuffered output for background execution
sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)


def load_robot_config(config_path: str) -> dict:
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    return cfg["robot_config"]


def load_trajectory(hdf5_path: str) -> tuple[np.ndarray, dict]:
    """Load target trajectory from HDF5."""
    with h5py.File(hdf5_path, "r") as f:
        target_pos = f["target_position"][20000:]
        metadata = {}
        for k, v in f.attrs.items():
            metadata[k] = v
    return target_pos, metadata


def rad_to_encoder(rad_values: np.ndarray, scale1: float) -> np.ndarray:
    """Convert radians to encoder int16 values (matching real_robot_move.cpp)."""
    # processed_data = (raw_data * SCALE_FACTOR * SCALE_FACTOR2 * SCALE_FACTOR3) / PI
    return (rad_values * scale1 / np.pi).astype(np.int16)


def encoder_to_rad(encoder_values: np.ndarray, joint_angle_scale: float) -> np.ndarray:
    """Convert raw encoder values to radians."""
    return encoder_values * joint_angle_scale


def remap_config_to_real(config_joints: np.ndarray, c2r: list[int]) -> np.ndarray:
    """Remap joint order from config/YAML order to real robot firmware order.
    real_data[..., i] = config_data[..., c2r[i]]
    """
    return config_joints[..., c2r]


def remap_real_to_config(real_joints: np.ndarray, r2c: list[int]) -> np.ndarray:
    """Remap joint order from real robot firmware order to config/YAML order.
    config_data[..., i] = real_data[..., r2c[i]]
    """
    return real_joints[..., r2c]


def collect_single_trial(
    target_trajectory: np.ndarray,
    robot_cfg: dict,
    trial_idx: int,
    verbose: bool = True,
) -> dict | None:
    """
    Send trajectory to real robot and collect response data for one trial.

    Returns dict with collected data arrays, or None on failure.
    """
    n_frames, n_joints = target_trajectory.shape
    server_ip = robot_cfg["real_robot"]["server_ip"]
    udp_port = robot_cfg["real_robot"]["udp_port"]
    frame_interval_ms = robot_cfg["real_robot"]["frame_interval_ms"]
    scale1 = robot_cfg["real_robot"]["encoder_scale_factor"]
    c2r = robot_cfg["joint_remapping"]["c2r"]
    r2c = robot_cfg["joint_remapping"]["r2c"]
    ja_scale = robot_cfg["real_robot"]["joint_angle_scale"]

    # Trajectory HDF5 is in **config** order. Remap to real firmware order
    # before encoding into the UDP message.
    target_real_order = remap_config_to_real(target_trajectory, c2r)

    # Convert to encoder values
    target_encoder = rad_to_encoder(target_real_order, scale1)

    # Setup UDP socket
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.settimeout(2.0)

    try:
        sock.bind(("", udp_port))
    except OSError as e:
        print(f"[ERROR] Cannot bind to port {udp_port}: {e}")
        print("  Another process may be using this port. Try closing it first.")
        sock.close()
        return None

    server_addr = (server_ip, udp_port)

    # Storage
    received_joint_angle = []
    received_joint_current = []
    received_ft = []
    received_contact = []
    received_obj_pose = []
    received_tip_pos = []
    received_tip_quat = []
    send_times = []
    recv_times = []
    target_positions_sent = []

    print(f"\n[Trial {trial_idx + 1}] Sending {n_frames} frames to {server_ip}:{udp_port}...")

    for i in range(n_frames):
        # Build message: int16 values as comma-separated string + "1,1\n"
        values = target_encoder[i]
        message = ",".join(str(int(v)) for v in values) + ",1,1\n"

        send_time = time.time()
        try:
            sock.sendto(message.encode(), server_addr)
        except Exception as e:
            print(f"[ERROR] Send failed at frame {i}: {e}")
            break

        try:
            data, addr = sock.recvfrom(2048)
            recv_time = time.time()
        except socket.timeout:
            print(f"[WARNING] Timeout at frame {i}, skipping")
            continue

        # Parse received CSV data
        tokens = data.decode().strip().split(",")
        try:
            row = [float(t) for t in tokens if t.strip()]
        except ValueError:
            print(f"[WARNING] Parse error at frame {i}")
            continue

        if len(row) < 111:
            print(f"[WARNING] Short response at frame {i}: {len(row)} values")
            continue

        # Extract fields (matching real_robot_move.cpp layout)
        ja = np.array(row[0:16], dtype=np.float32)
        jc = np.array(row[16:32], dtype=np.float32)
        ft = np.array(row[32:44], dtype=np.float32)
        ct = np.array(row[44:104], dtype=np.float32)
        op = np.array(row[104:111], dtype=np.float32)

        # tip_pos and tip_quat may not be present in all firmware versions
        tp = np.array(row[111:123], dtype=np.float32) if len(row) >= 123 else np.zeros(12, dtype=np.float32)
        tq = np.array(row[123:139], dtype=np.float32) if len(row) >= 139 else np.zeros(16, dtype=np.float32)

        # Firmware returns joint_angle as raw encoder counts. Scale to radians.
        ja_rad = encoder_to_rad(ja, ja_scale)

        # Remap joint_angle / joint_current from real firmware order back to
        # config order so everything saved in the HDF5 is in config order.
        ja_config = remap_real_to_config(ja_rad, r2c)
        jc_config = remap_real_to_config(jc, r2c)

        received_joint_angle.append(ja_config)
        received_joint_current.append(jc_config)
        received_ft.append(ft)
        received_contact.append(ct)
        received_obj_pose.append(op)
        received_tip_pos.append(tp)
        received_tip_quat.append(tq)
        send_times.append(send_time)
        recv_times.append(recv_time)
        target_positions_sent.append(target_trajectory[i])  # in config order

        if verbose and (i % 500 == 0 or i == n_frames - 1):
            elapsed = recv_time - send_time
            print(f"  Frame {i + 1}/{n_frames} (latency: {elapsed * 1000:.1f}ms)")

        time.sleep(frame_interval_ms / 1000.0)

    sock.close()

    n_collected = len(received_joint_angle)
    if n_collected == 0:
        print(f"[ERROR] No data collected in trial {trial_idx + 1}")
        return None

    print(f"  Collected {n_collected}/{n_frames} frames")

    return {
        "target_position": np.array(target_positions_sent),
        "actual_position": np.array(received_joint_angle),
        "actual_current": np.array(received_joint_current),
        "ft_sensor": np.array(received_ft),
        "contact": np.array(received_contact),
        "obj_pose": np.array(received_obj_pose),
        "tip_pos": np.array(received_tip_pos),
        "tip_quat": np.array(received_tip_quat),
        "send_time": np.array(send_times),
        "recv_time": np.array(recv_times),
    }


def save_collected_data(
    filepath: str,
    trials: list[dict],
    trajectory_metadata: dict,
    robot_cfg: dict,
):
    """Save all trial data to HDF5."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)

    with h5py.File(filepath, "w") as f:
        f.attrs["collection_time"] = datetime.now().isoformat()
        f.attrs["n_trials"] = len(trials)
        f.attrs["joint_order"] = "config"  # target/actual in robot_config.yaml joints order
        f.attrs["joint_names"] = [j["name"] for j in robot_cfg["joints"]]
        for k, v in trajectory_metadata.items():
            try:
                f.attrs[f"trajectory_{k}"] = v
            except TypeError:
                pass

        for ti, trial in enumerate(trials):
            grp = f.create_group(f"trial_{ti}")
            for key, data in trial.items():
                grp.create_dataset(key, data=data)
            grp.attrs["n_frames"] = trial["target_position"].shape[0]

        # Compute and save mean across trials (for optimization)
        if len(trials) > 1:
            min_frames = min(t["target_position"].shape[0] for t in trials)
            mean_grp = f.create_group("mean")
            mean_grp.create_dataset(
                "target_position",
                data=np.mean(
                    [t["target_position"][:min_frames] for t in trials], axis=0
                ),
            )
            mean_grp.create_dataset(
                "actual_position",
                data=np.mean(
                    [t["actual_position"][:min_frames] for t in trials], axis=0
                ),
            )
            mean_grp.attrs["n_frames"] = min_frames
            print(f"  Mean trajectory computed from {len(trials)} trials ({min_frames} frames)")

    print(f"Saved: {filepath}")


def main():
    parser = argparse.ArgumentParser(description="Real Robot Data Collection")
    parser.add_argument(
        "--trajectory",
        type=str,
        required=True,
        help="Path to trajectory HDF5 file",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/robot_config.yaml",
        help="Path to robot config",
    )
    parser.add_argument(
        "--repeat",
        type=int,
        default=3,
        help="Number of trial repetitions (default: 3)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output HDF5 path (auto-generated if not specified)",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Generate output structure without sending to robot",
    )
    args = parser.parse_args()

    robot_cfg = load_robot_config(args.config)
    target_traj, traj_meta = load_trajectory(args.trajectory)
    print(f"Loaded trajectory: {args.trajectory}")
    print(f"  Type: {traj_meta.get('type', 'unknown')}")
    print(f"  Shape: {target_traj.shape}")
    print(f"  Duration: {traj_meta.get('duration_s', '?')}s")

    # Auto-generate output filename
    if args.output is None:
        traj_name = Path(args.trajectory).stem
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.output = f"data/real/{traj_name}_real_{timestamp}.hdf5"

    if args.dry_run:
        print("\n[DRY RUN] Generating synthetic data for testing...")
        trials = []
        for ti in range(args.repeat):
            n = target_traj.shape[0]
            # Simulate noisy response
            noise = np.random.randn(n, 16).astype(np.float32) * 0.01
            trial = {
                "target_position": target_traj.copy(),
                "actual_position": (target_traj + noise).astype(np.float32),
                "actual_current": np.random.randn(n, 16).astype(np.float32) * 0.1,
                "ft_sensor": np.zeros((n, 12), dtype=np.float32),
                "contact": np.zeros((n, 60), dtype=np.float32),
                "obj_pose": np.zeros((n, 7), dtype=np.float32),
                "tip_pos": np.zeros((n, 12), dtype=np.float32),
                "tip_quat": np.zeros((n, 16), dtype=np.float32),
                "send_time": np.arange(n, dtype=np.float64) * 0.015,
                "recv_time": np.arange(n, dtype=np.float64) * 0.015 + 0.001,
            }
            trials.append(trial)
            print(f"  Trial {ti + 1}: {n} frames (synthetic)")
    else:
        trials = []
        for ti in range(args.repeat):
            trial = collect_single_trial(target_traj, robot_cfg, ti)
            if trial is not None:
                trials.append(trial)
            else:
                print(f"[WARNING] Trial {ti + 1} failed, skipping")

            # Wait between trials
            if ti < args.repeat - 1:
                print("  Waiting 3s before next trial...")
                time.sleep(3.0)

    if trials:
        save_collected_data(args.output, trials, traj_meta, robot_cfg)
    else:
        print("[ERROR] No trials collected successfully")
        sys.exit(1)


if __name__ == "__main__":
    main()

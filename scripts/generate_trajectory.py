"""
Calibration Trajectory Generator for KISTAR Hand PD Gain Tuning.

Generates three types of trajectories:
  A) Single Joint Step Response
  B) Single Joint Sinusoidal Sweep
  C) Multi-Joint Coordinated Motion

Usage:
    python scripts/generate_trajectory.py --type all --config config/robot_config.yaml
    python scripts/generate_trajectory.py --type step --joints 0 1 2
    python scripts/generate_trajectory.py --type sine --joints 0
    python scripts/generate_trajectory.py --type multi
"""

from __future__ import annotations

import argparse
import os
import sys
import yaml
import numpy as np
import h5py
from pathlib import Path
from dataclasses import dataclass, field


@dataclass
class JointConfig:
    name: str
    home_rad: float
    rom_min: float
    rom_max: float
    kp_range: tuple[float, float]
    kd_range: tuple[float, float]

    @property
    def rom(self) -> float:
        return self.rom_max - self.rom_min

    @property
    def rom_center(self) -> float:
        return (self.rom_max + self.rom_min) / 2.0


@dataclass
class TrajectoryParams:
    step_large_ratio: float = 0.4
    step_small_ratio: float = 0.15
    sine_amplitude_ratio: float = 0.2
    sine_frequencies_hz: list[float] = field(
        default_factory=lambda: [0.25, 0.5, 1.0, 2.0, 3.0, 5.0]
    )
    hold_time_s: float = 3.0
    settle_time_s: float = 2.0
    step_repeat: int = 3
    min_sine_cycles: int = 5
    min_sine_duration_s: float = 3.0
    multi_joint_transition_s: float = 2.0
    multi_joint_hold_s: float = 1.0
    multi_joint_n_random_poses: int = 10


def load_config(config_path: str) -> tuple[list[JointConfig], TrajectoryParams, float]:
    """Load robot and trajectory configuration from YAML."""
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    rc = cfg["robot_config"]
    joints = []
    for j in rc["joints"]:
        joints.append(
            JointConfig(
                name=j["name"],
                home_rad=j["home_position_rad"],
                rom_min=j["rom_min_rad"],
                rom_max=j["rom_max_rad"],
                kp_range=tuple(j["Kp_search_range"]),
                kd_range=tuple(j["Kd_search_range"]),
            )
        )

    tp_cfg = rc["trajectory_params"]
    tparams = TrajectoryParams(
        step_large_ratio=tp_cfg["step_large_ratio"],
        step_small_ratio=tp_cfg["step_small_ratio"],
        sine_amplitude_ratio=tp_cfg["sine_amplitude_ratio"],
        sine_frequencies_hz=tp_cfg["sine_frequencies_hz"],
        hold_time_s=tp_cfg["hold_time_s"],
        settle_time_s=tp_cfg["settle_time_s"],
        step_repeat=tp_cfg["step_repeat"],
        min_sine_cycles=tp_cfg["min_sine_cycles"],
        min_sine_duration_s=tp_cfg["min_sine_duration_s"],
        multi_joint_transition_s=tp_cfg["multi_joint_transition_s"],
        multi_joint_hold_s=tp_cfg["multi_joint_hold_s"],
        multi_joint_n_random_poses=tp_cfg["multi_joint_n_random_poses"],
    )

    rate = rc.get("recording_rate_hz", 100)
    return joints, tparams, rate


def clamp_to_rom(value: float, jcfg: JointConfig) -> float:
    """Clamp a joint value to its ROM."""
    return np.clip(value, jcfg.rom_min, jcfg.rom_max)


# ═══════════════════════════════════════════════════════════════════════
# Trajectory Type A: Single Joint Step Response
# ═══════════════════════════════════════════════════════════════════════


def generate_step_trajectory(
    joints: list[JointConfig],
    params: TrajectoryParams,
    rate_hz: float,
    joint_indices: list[int] | None = None,
) -> tuple[np.ndarray, dict]:
    """
    Generate single-joint step response trajectory.

    For each joint:
      1. Hold at home (settle)
      2. Step up large, hold
      3. Step down large (below home), hold
      4. Step up small, hold
      5. Return to home, settle
    Repeat `step_repeat` times.
    """
    dt = 1.0 / rate_hz
    n_joints = len(joints)

    if joint_indices is None:
        joint_indices = list(range(n_joints))

    home = np.array([j.home_rad for j in joints])
    segments = []
    metadata = {
        "type": "step_response",
        "joints_tested": [],
        "segments": [],
    }

    for ji in joint_indices:
        jcfg = joints[ji]
        delta_large = jcfg.rom * params.step_large_ratio
        delta_small = jcfg.rom * params.step_small_ratio

        target_up_large = clamp_to_rom(jcfg.home_rad + delta_large, jcfg)
        target_down_large = clamp_to_rom(jcfg.home_rad - delta_large, jcfg)
        target_up_small = clamp_to_rom(jcfg.home_rad + delta_small, jcfg)

        metadata["joints_tested"].append(
            {
                "index": ji,
                "name": jcfg.name,
                "delta_large_rad": float(delta_large),
                "delta_small_rad": float(delta_small),
                "target_up_large": float(target_up_large),
                "target_down_large": float(target_down_large),
                "target_up_small": float(target_up_small),
            }
        )

        for rep in range(params.step_repeat):
            # Initial settle at home
            n_settle = int(params.settle_time_s * rate_hz)
            settle = np.tile(home, (n_settle, 1))
            segments.append(settle)
            metadata["segments"].append(
                {"joint": ji, "rep": rep, "phase": "settle_home", "frames": n_settle}
            )

            # Step up large
            n_hold = int(params.hold_time_s * rate_hz)
            step_up = np.tile(home, (n_hold, 1))
            step_up[:, ji] = target_up_large
            segments.append(step_up)
            metadata["segments"].append(
                {"joint": ji, "rep": rep, "phase": "step_up_large", "frames": n_hold}
            )

            # Step down large
            step_down = np.tile(home, (n_hold, 1))
            step_down[:, ji] = target_down_large
            segments.append(step_down)
            metadata["segments"].append(
                {"joint": ji, "rep": rep, "phase": "step_down_large", "frames": n_hold}
            )

            # Step up small
            step_small = np.tile(home, (n_hold, 1))
            step_small[:, ji] = target_up_small
            segments.append(step_small)
            metadata["segments"].append(
                {"joint": ji, "rep": rep, "phase": "step_up_small", "frames": n_hold}
            )

            # Return to home + settle
            settle_end = np.tile(home, (n_settle, 1))
            segments.append(settle_end)
            metadata["segments"].append(
                {"joint": ji, "rep": rep, "phase": "return_home", "frames": n_settle}
            )

    trajectory = np.concatenate(segments, axis=0)
    return trajectory, metadata


# ═══════════════════════════════════════════════════════════════════════
# Trajectory Type B: Single Joint Sinusoidal Sweep
# ═══════════════════════════════════════════════════════════════════════


def generate_sine_trajectory(
    joints: list[JointConfig],
    params: TrajectoryParams,
    rate_hz: float,
    joint_indices: list[int] | None = None,
) -> tuple[np.ndarray, dict]:
    """
    Generate single-joint sinusoidal sweep trajectory.

    For each joint, the sine oscillates around **ROM center** (not home),
    so all joints (including flexion joints with home=rom_min) actually move.
    A smooth ramp transitions home → center before the sine, and center → home
    after all frequencies are swept.

      center  = (rom_min + rom_max) / 2
      amp     = min(ROM * sine_amplitude_ratio, rom_max - center, center - rom_min)
      sine(t) = center + amp * sin(2*pi*f*t)
    """
    dt = 1.0 / rate_hz
    n_joints = len(joints)

    if joint_indices is None:
        joint_indices = list(range(n_joints))

    home = np.array([j.home_rad for j in joints])
    segments = []
    metadata = {
        "type": "sine_sweep",
        "joints_tested": [],
        "segments": [],
    }

    n_settle = int(params.settle_time_s * rate_hz)
    n_ramp = n_settle  # reuse settle_time as ramp duration

    for ji in joint_indices:
        jcfg = joints[ji]
        # Sine centered at ROM middle so flexion joints can oscillate
        center = (jcfg.rom_min + jcfg.rom_max) / 2.0
        max_amp = min(jcfg.rom_max - center, center - jcfg.rom_min)
        amplitude = min(jcfg.rom * params.sine_amplitude_ratio, max_amp)

        metadata["joints_tested"].append({
            "index": ji, "name": jcfg.name,
            "center_rad": float(center),
            "amplitude_rad": float(amplitude),
        })

        # 1. Initial settle at home
        settle = np.tile(home, (n_settle, 1))
        segments.append(settle)
        metadata["segments"].append(
            {"joint": ji, "freq": 0, "phase": "initial_settle", "frames": n_settle})

        # 2. Ramp home → center for this joint (others stay at home)
        ramp = np.tile(home, (n_ramp, 1))
        ramp[:, ji] = np.linspace(jcfg.home_rad, center, n_ramp)
        segments.append(ramp)
        metadata["segments"].append(
            {"joint": ji, "freq": 0, "phase": "ramp_to_center", "frames": n_ramp})

        # 3. Sine sweep at each frequency (all other joints stay at home)
        for freq in params.sine_frequencies_hz:
            duration = max(params.min_sine_cycles / freq, params.min_sine_duration_s)
            n_frames = int(duration * rate_hz)
            t = np.arange(n_frames) * dt

            sine_seg = np.tile(home, (n_frames, 1))
            sine_seg[:, ji] = center + amplitude * np.sin(2 * np.pi * freq * t)

            segments.append(sine_seg)
            metadata["segments"].append({
                "joint": ji, "freq": freq, "phase": "sine",
                "frames": n_frames, "duration_s": float(duration),
            })

            # Rest at center (not home — avoid repeated jumps)
            rest = np.tile(home, (n_settle, 1))
            rest[:, ji] = center
            segments.append(rest)
            metadata["segments"].append(
                {"joint": ji, "freq": freq, "phase": "rest_at_center", "frames": n_settle})

        # 4. Ramp center → home
        ramp_back = np.tile(home, (n_ramp, 1))
        ramp_back[:, ji] = np.linspace(center, jcfg.home_rad, n_ramp)
        segments.append(ramp_back)
        metadata["segments"].append(
            {"joint": ji, "freq": 0, "phase": "ramp_to_home", "frames": n_ramp})

    trajectory = np.concatenate(segments, axis=0)
    return trajectory, metadata


# ═══════════════════════════════════════════════════════════════════════
# Trajectory Type C: Multi-Joint Coordinated Motion
# ═══════════════════════════════════════════════════════════════════════


def linear_interpolation(
    start: np.ndarray, end: np.ndarray, n_frames: int
) -> np.ndarray:
    """Linearly interpolate between two joint poses."""
    alpha = np.linspace(0, 1, n_frames).reshape(-1, 1)
    return start + alpha * (end - start)


def generate_multi_joint_trajectory(
    joints: list[JointConfig],
    params: TrajectoryParams,
    rate_hz: float,
    seed: int = 42,
) -> tuple[np.ndarray, dict]:
    """
    Generate multi-joint coordinated motion trajectory.

    Sequences:
      1. Grasp cycle: open → close → open
      2. Finger wave: sequential finger flexion/extension
      3. Random poses: 10 random poses within ROM
    """
    n_joints = len(joints)
    home = np.array([j.home_rad for j in joints])
    rng = np.random.RandomState(seed)

    n_trans = int(params.multi_joint_transition_s * rate_hz)
    n_hold = int(params.multi_joint_hold_s * rate_hz)
    n_settle = int(params.settle_time_s * rate_hz)

    segments = []
    metadata = {
        "type": "multi_joint_coordinated",
        "sequences": [],
        "segments": [],
    }

    def add_pose_transition(start_pose, end_pose, seq_name, pose_name):
        """Add transition + hold for a target pose."""
        trans = linear_interpolation(start_pose, end_pose, n_trans)
        segments.append(trans)
        metadata["segments"].append(
            {"seq": seq_name, "pose": pose_name, "phase": "transition", "frames": n_trans}
        )
        hold = np.tile(end_pose, (n_hold, 1))
        segments.append(hold)
        metadata["segments"].append(
            {"seq": seq_name, "pose": pose_name, "phase": "hold", "frames": n_hold}
        )

    # === Sequence 1: Grasp cycle ===
    # open_hand: all joints at max extension (rom_min or home, whichever is more extended)
    open_pose = np.array([j.rom_min for j in joints])
    # close_grasp: all flexion joints at 70% max flexion
    close_pose = np.array([j.rom_min + 0.7 * j.rom for j in joints])

    settle = np.tile(home, (n_settle, 1))
    segments.append(settle)
    metadata["segments"].append(
        {"seq": "grasp_cycle", "pose": "initial", "phase": "settle", "frames": n_settle}
    )

    current = home.copy()
    for pose, name in [
        (open_pose, "open_hand"),
        (close_pose, "close_grasp"),
        (open_pose, "open_hand_2"),
    ]:
        add_pose_transition(current, pose, "grasp_cycle", name)
        current = pose.copy()
    add_pose_transition(current, home, "grasp_cycle", "return_home")
    metadata["sequences"].append("grasp_cycle")

    # === Sequence 2: Finger wave ===
    # Sequential finger flexion: thumb → index → middle → ring
    finger_groups = [
        ("thumb", [12, 13, 14, 15]),
        ("index", [0, 1, 2, 3]),
        ("middle", [4, 5, 6, 7]),
        ("ring", [8, 9, 10, 11]),
    ]

    settle = np.tile(home, (n_settle, 1))
    segments.append(settle)
    metadata["segments"].append(
        {"seq": "finger_wave", "pose": "initial", "phase": "settle", "frames": n_settle}
    )

    current = home.copy()
    for finger_name, finger_joints in finger_groups:
        # Flex this finger
        flex_pose = current.copy()
        for ji in finger_joints:
            flex_pose[ji] = joints[ji].rom_min + 0.6 * joints[ji].rom
        add_pose_transition(current, flex_pose, "finger_wave", f"{finger_name}_flex")
        current = flex_pose.copy()

        # Extend this finger back
        extend_pose = current.copy()
        for ji in finger_joints:
            extend_pose[ji] = joints[ji].home_rad
        add_pose_transition(current, extend_pose, "finger_wave", f"{finger_name}_extend")
        current = extend_pose.copy()

    add_pose_transition(current, home, "finger_wave", "return_home")
    metadata["sequences"].append("finger_wave")

    # === Sequence 3: Random poses ===
    settle = np.tile(home, (n_settle, 1))
    segments.append(settle)
    metadata["segments"].append(
        {"seq": "random_poses", "pose": "initial", "phase": "settle", "frames": n_settle}
    )

    current = home.copy()
    for pi in range(params.multi_joint_n_random_poses):
        random_pose = np.array(
            [j.rom_min + rng.uniform(0.1, 0.9) * j.rom for j in joints]
        )
        add_pose_transition(current, random_pose, "random_poses", f"random_{pi}")
        current = random_pose.copy()

    add_pose_transition(current, home, "random_poses", "return_home")
    metadata["sequences"].append("random_poses")

    trajectory = np.concatenate(segments, axis=0)
    return trajectory, metadata


# ═══════════════════════════════════════════════════════════════════════
# Save / Visualize
# ═══════════════════════════════════════════════════════════════════════


def save_trajectory_hdf5(
    filepath: str,
    trajectory: np.ndarray,
    metadata: dict,
    rate_hz: float,
    joints: list[JointConfig],
):
    """Save trajectory to HDF5 file."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with h5py.File(filepath, "w") as f:
        f.create_dataset("target_position", data=trajectory.astype(np.float32))

        n_frames = trajectory.shape[0]
        timestamps = np.arange(n_frames) / rate_hz
        f.create_dataset("timestamps", data=timestamps.astype(np.float64))

        f.attrs["type"] = metadata["type"]
        f.attrs["n_joints"] = len(joints)
        f.attrs["n_frames"] = n_frames
        f.attrs["rate_hz"] = rate_hz
        f.attrs["duration_s"] = float(n_frames / rate_hz)
        f.attrs["joint_names"] = [j.name for j in joints]

        import json

        f.attrs["metadata_json"] = json.dumps(metadata, indent=2)

    print(f"Saved: {filepath}")
    print(f"  Type: {metadata['type']}")
    print(f"  Frames: {n_frames}, Duration: {n_frames / rate_hz:.1f}s")
    print(f"  Shape: {trajectory.shape}")


def plot_trajectory(trajectory: np.ndarray, rate_hz: float, joints: list[JointConfig], title: str, save_path: str | None = None):
    """Plot trajectory for visual inspection."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[WARNING] matplotlib not available, skipping plot")
        return

    n_frames, n_joints = trajectory.shape
    t = np.arange(n_frames) / rate_hz

    # Group by finger
    finger_groups = {
        "Index": [0, 1, 2, 3],
        "Middle": [4, 5, 6, 7],
        "Ring": [8, 9, 10, 11],
        "Thumb": [12, 13, 14, 15],
    }

    fig, axes = plt.subplots(4, 1, figsize=(16, 12), sharex=True)
    fig.suptitle(title, fontsize=14)

    for ax, (finger_name, joint_ids) in zip(axes, finger_groups.items()):
        for ji in joint_ids:
            label = joints[ji].name.replace("_joint_", "_j")
            ax.plot(t, np.degrees(trajectory[:, ji]), label=label, linewidth=0.8)
        ax.set_ylabel(f"{finger_name} (deg)")
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Time (s)")
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150)
        print(f"Plot saved: {save_path}")
    plt.close()


# ═══════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════


def main():
    parser = argparse.ArgumentParser(description="Calibration Trajectory Generator")
    parser.add_argument(
        "--config",
        type=str,
        default="config/robot_config.yaml",
        help="Path to robot config YAML",
    )
    parser.add_argument(
        "--type",
        type=str,
        choices=["step", "sine", "multi", "all"],
        default="all",
        help="Trajectory type to generate",
    )
    parser.add_argument(
        "--joints",
        type=int,
        nargs="*",
        default=None,
        help="Joint indices to test (default: all). Only for step/sine.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="data/trajectories",
        help="Output directory for trajectory files",
    )
    parser.add_argument("--plot", action="store_true", help="Generate plots")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for multi-joint")
    args = parser.parse_args()

    joints, tparams, rate_hz = load_config(args.config)
    print(f"Loaded config: {len(joints)} joints, rate={rate_hz}Hz")

    types_to_generate = (
        ["step", "sine", "multi"] if args.type == "all" else [args.type]
    )

    for ttype in types_to_generate:
        print(f"\n{'='*60}")
        print(f"Generating Trajectory Type: {ttype.upper()}")
        print(f"{'='*60}")

        if ttype == "step":
            traj, meta = generate_step_trajectory(
                joints, tparams, rate_hz, args.joints
            )
            filename = "trajectory_a_step.hdf5"
            plot_title = "Trajectory A: Single Joint Step Response"

        elif ttype == "sine":
            traj, meta = generate_sine_trajectory(
                joints, tparams, rate_hz, args.joints
            )
            filename = "trajectory_b_sine.hdf5"
            plot_title = "Trajectory B: Single Joint Sinusoidal Sweep"

        elif ttype == "multi":
            traj, meta = generate_multi_joint_trajectory(
                joints, tparams, rate_hz, args.seed
            )
            filename = "trajectory_c_multi.hdf5"
            plot_title = "Trajectory C: Multi-Joint Coordinated Motion"

        filepath = os.path.join(args.output_dir, filename)
        save_trajectory_hdf5(filepath, traj, meta, rate_hz, joints)

        if args.plot:
            plot_path = os.path.join(
                args.output_dir, filename.replace(".hdf5", ".png")
            )
            plot_trajectory(traj, rate_hz, joints, plot_title, plot_path)


if __name__ == "__main__":
    main()

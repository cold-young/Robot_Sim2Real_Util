"""
Isaac Sim Data Collection for PD Calibration.

Replays calibration trajectories in Isaac Sim with configurable PD gains,
records simulated joint responses, and saves to HDF5.

Usage:
    # Run from the isaac_ws/dex_sodering directory (or wherever isaaclab is set up)
    python scripts/collect_sim_data.py --trajectory data/trajectories/trajectory_a_step.hdf5
    python scripts/collect_sim_data.py --trajectory data/trajectories/trajectory_a_step.hdf5 \
        --kp 5.0 --kd 0.2 --headless
    python scripts/collect_sim_data.py --trajectory data/trajectories/trajectory_a_step.hdf5 \
        --pd_json data/results/stage1_pd.json --headless

PD Gain Injection:
    --kp / --kd: Uniform PD for all joints
    --kp_per_joint / --kd_per_joint: Per-joint PD (16 values)
    --pd_json: JSON file with per-joint Kp/Kd arrays
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import yaml
import numpy as np
from pathlib import Path

# ── Isaac Sim bootstrap ──────────────────────────────────────────────
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Isaac Sim Data Collection for PD Calibration")
parser.add_argument("--trajectory", type=str, required=True, help="Path to trajectory HDF5")
parser.add_argument("--config", type=str, default="config/robot_config.yaml", help="Robot config YAML")
parser.add_argument("--output", type=str, default=None, help="Output HDF5 path")
parser.add_argument("--kp", type=float, default=None, help="Uniform Kp for all joints")
parser.add_argument("--kd", type=float, default=None, help="Uniform Kd for all joints")
parser.add_argument("--kp_per_joint", type=float, nargs=16, default=None, help="Per-joint Kp (16 values)")
parser.add_argument("--kd_per_joint", type=float, nargs=16, default=None, help="Per-joint Kd (16 values)")
parser.add_argument("--pd_json", type=str, default=None, help="JSON file with Kp/Kd arrays")
parser.add_argument("--friction", type=float, default=None, help="Joint friction")
parser.add_argument("--effort_limit", type=float, default=None, help="Effort limit")
parser.add_argument("--velocity_limit", type=float, default=None, help="Velocity limit")
parser.add_argument("--armature_per_joint", type=float, nargs=16, default=None,
                    help="Per-joint armature (16 values, config order)")
parser.add_argument("--sim_dt", type=float, default=1.0 / 120.0, help="Simulation dt")
parser.add_argument("--control_dt", type=float, default=1.0 / 60.0,
                    help="Control dt (target update interval). Default 1/60s to match real robot rate.")

AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.num_envs = 1

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# ── Isaac Lab imports ────────────────────────────────────────────────
import torch
import h5py
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sim import SimulationCfg, PhysxCfg
from isaaclab.sim.spawners.from_files import GroundPlaneCfg
from isaaclab.sim.spawners.materials.physics_materials_cfg import RigidBodyMaterialCfg
from isaaclab.utils import configclass
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import AssetBaseCfg
from isaaclab.utils.assets import ISAACLAB_ASSETS_PRIME_DIR


# ═══════════════════════════════════════════════════════════════════════
# PD Gain Resolution
# ═══════════════════════════════════════════════════════════════════════


def resolve_pd_gains(args, robot_cfg: dict) -> tuple[list[float], list[float], float, float, float]:
    """
    Resolve PD gains from command-line arguments.
    Priority: pd_json > per_joint > uniform > config default
    """
    n = robot_cfg["n_joints"]
    default_pd = robot_cfg["current_sim_pd"]
    default_kp = default_pd["stiffness"]
    default_kd = default_pd["damping"]
    default_friction = default_pd["friction"]
    default_effort = default_pd["effort_limit"]
    default_vel = default_pd["velocity_limit"]

    if args.pd_json:
        with open(args.pd_json) as f:
            pd_data = json.load(f)
        kp_list = pd_data["Kp"]
        kd_list = pd_data["Kd"]
        friction = pd_data.get("friction", default_friction)
        effort = pd_data.get("effort_limit", default_effort)
        vel = pd_data.get("velocity_limit", default_vel)
    elif args.kp_per_joint is not None:
        kp_list = args.kp_per_joint
        kd_list = args.kd_per_joint if args.kd_per_joint else [default_kd] * n
        friction = args.friction if args.friction else default_friction
        effort = args.effort_limit if args.effort_limit else default_effort
        vel = args.velocity_limit if args.velocity_limit else default_vel
    elif args.kp is not None:
        kp_list = [args.kp] * n
        kd_list = [args.kd if args.kd else default_kd] * n
        friction = args.friction if args.friction else default_friction
        effort = args.effort_limit if args.effort_limit else default_effort
        vel = args.velocity_limit if args.velocity_limit else default_vel
    else:
        kp_list = [default_kp] * n
        kd_list = [default_kd] * n
        friction = default_friction
        effort = default_effort
        vel = default_vel

    return kp_list, kd_list, friction, effort, vel


# ═══════════════════════════════════════════════════════════════════════
# Scene Configuration
# ═══════════════════════════════════════════════════════════════════════


def build_hand_cfg(kp_list, kd_list, friction, effort, vel):
    """Build ArticulationCfg with specified PD gains."""
    # For per-joint PD, we need to create per-joint actuator configs
    # Isaac Lab ImplicitActuatorCfg supports scalar stiffness/damping
    # For per-joint values, we set them after scene creation via the API
    # Use mean as initial config
    mean_kp = float(np.mean(kp_list))
    mean_kd = float(np.mean(kd_list))

    hand_cfg = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"{ISAACLAB_ASSETS_PRIME_DIR}/kistar_hand/kistar_hand.usd",
            activate_contact_sensors=False,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=True,
                retain_accelerations=False,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False,
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=0,
            ),
            collision_props=sim_utils.CollisionPropertiesCfg(
                collision_enabled=False,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.5),
            rot=(0.5, 0.5, -0.5, 0.5),
            joint_pos={".*": 0.0},
        ),
        actuators={
            "fingers": ImplicitActuatorCfg(
                joint_names_expr=[".*"],
                effort_limit_sim=effort,
                velocity_limit_sim=vel,
                stiffness=mean_kp,
                damping=mean_kd,
                friction=friction,
            ),
        },
        soft_joint_pos_limit_factor=1.0,
    )
    return hand_cfg


@configclass
class CalibSceneCfg(InteractiveSceneCfg):
    """Minimal scene for PD calibration data collection."""
    ground = AssetBaseCfg(
        prim_path="/World/defaultGroundPlane",
        spawn=GroundPlaneCfg(),
    )
    dome_light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(intensity=1000.0, color=(0.75, 0.75, 0.75)),
    )


# ═══════════════════════════════════════════════════════════════════════
# Main Simulation Loop
# ═══════════════════════════════════════════════════════════════════════


def build_joint_mapping(config_joint_names: list[str], sim_joint_names: list[str]):
    """Build mapping between config joint order and sim joint order.

    Config order: index_0~3, middle_0~3, ring_0~3, thumb_0~3 (finger-grouped)
    Sim order:    may differ (joint-number-grouped)
    """
    config_to_sim = []
    for name in config_joint_names:
        if name in sim_joint_names:
            config_to_sim.append(sim_joint_names.index(name))
        else:
            raise ValueError(f"Config joint '{name}' not found in sim: {sim_joint_names}")
    sim_to_config = []
    for name in sim_joint_names:
        if name in config_joint_names:
            sim_to_config.append(config_joint_names.index(name))
        else:
            raise ValueError(f"Sim joint '{name}' not found in config: {config_joint_names}")
    return config_to_sim, sim_to_config


def remap_to_order(data: np.ndarray, mapping: list[int]) -> np.ndarray:
    """Remap joint data using index mapping. mapping[src_idx] = dst_idx."""
    result = np.zeros_like(data)
    if data.ndim == 1:
        for src, dst in enumerate(mapping):
            result[dst] = data[src]
    else:
        for src, dst in enumerate(mapping):
            result[:, dst] = data[:, src]
    return result


def run_simulation(
    trajectory: np.ndarray,
    kp_list: list[float],
    kd_list: list[float],
    friction: float,
    effort: float,
    vel: float,
    sim_dt: float,
    control_dt: float,
    device: str,
    config_joint_names: list[str] | None = None,
    armature_list: list[float] | None = None,
) -> dict:
    """
    Run simulation with given trajectory and PD gains.
    trajectory and kp/kd are in config order; remapped to sim order internally.
    Returns dict with recorded data in config order.
    """
    n_frames, n_joints = trajectory.shape
    steps_per_control = max(1, int(control_dt / sim_dt))

    # Build scene
    hand_cfg = build_hand_cfg(kp_list, kd_list, friction, effort, vel)

    sim_cfg = SimulationCfg(
        dt=sim_dt,
        render_interval=max(1, int(0.02 / sim_dt)),  # ~50fps render
        physics_material=RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0),
        physx=PhysxCfg(bounce_threshold_velocity=0.2),
    )
    sim = sim_utils.SimulationContext(sim_cfg)

    scene_cfg = CalibSceneCfg(num_envs=1, env_spacing=2.0)
    scene_cfg.hand = hand_cfg
    scene = InteractiveScene(scene_cfg)

    hand: Articulation = scene["hand"]

    sim.reset()
    scene.reset()

    # Build joint mapping (config order <-> sim order)
    sim_joint_names = list(hand.joint_names)
    if config_joint_names is None:
        config_joint_names = sim_joint_names
    config_to_sim, sim_to_config = build_joint_mapping(config_joint_names, sim_joint_names)
    needs_remap = config_to_sim != list(range(n_joints))

    print(f"[sim] Sim joint names:    {sim_joint_names}")
    print(f"[sim] Config joint names: {config_joint_names}")
    print(f"[sim] Needs remapping:    {needs_remap}")
    if needs_remap:
        print(f"[sim] config_to_sim: {config_to_sim}")

    # Remap trajectory and PD gains from config order to sim order
    if needs_remap:
        traj_sim = remap_to_order(trajectory, config_to_sim)
        kp_sim = [0.0] * n_joints
        kd_sim = [0.0] * n_joints
        for ci, si in enumerate(config_to_sim):
            kp_sim[si] = kp_list[ci]
            kd_sim[si] = kd_list[ci]
    else:
        traj_sim = trajectory
        kp_sim = list(kp_list)
        kd_sim = list(kd_list)

    # Set per-joint PD gains directly into PhysX (not just actuator buffers)
    kp_tensor = torch.tensor([kp_sim], dtype=torch.float32, device=device)
    kd_tensor = torch.tensor([kd_sim], dtype=torch.float32, device=device)
    hand.write_joint_stiffness_to_sim(kp_tensor)
    hand.write_joint_damping_to_sim(kd_tensor)

    # Armature (if specified) — remap config→sim
    if armature_list is not None:
        if needs_remap:
            arm_sim = [0.0] * n_joints
            for ci, si in enumerate(config_to_sim):
                arm_sim[si] = armature_list[ci]
        else:
            arm_sim = list(armature_list)
        try:
            hand.write_joint_armature_to_sim(
                torch.tensor([arm_sim], dtype=torch.float32, device=device))
            print(f"[sim] Armature (sim order): {arm_sim}")
        except Exception as e:
            print(f"[sim] [WARN] armature write failed: {e}")

    print(f"[sim] Kp (sim order): {kp_sim}")
    print(f"[sim] Kd (sim order): {kd_sim}")
    print(f"[sim] Steps per control: {steps_per_control}")
    print(f"[sim] Total frames: {n_frames}")

    # Storage (sim order)
    recorded_target = np.zeros((n_frames, n_joints), dtype=np.float32)
    recorded_actual_pos = np.zeros((n_frames, n_joints), dtype=np.float32)
    recorded_actual_vel = np.zeros((n_frames, n_joints), dtype=np.float32)
    recorded_actual_torque = np.zeros((n_frames, n_joints), dtype=np.float32)

    # Simulation loop
    for fi in range(n_frames):
        target = torch.tensor(
            traj_sim[fi].reshape(1, -1), dtype=torch.float32, device=device
        )
        hand.set_joint_position_target(target)

        for _ in range(steps_per_control):
            scene.write_data_to_sim()
            sim.step()
            scene.update(sim_dt)

        hand.update(sim_dt)
        recorded_target[fi] = traj_sim[fi]
        recorded_actual_pos[fi] = hand.data.joint_pos[0].cpu().numpy()
        recorded_actual_vel[fi] = hand.data.joint_vel[0].cpu().numpy()
        if hand.data.applied_torque is not None:
            recorded_actual_torque[fi] = hand.data.applied_torque[0].cpu().numpy()

        if fi % 1000 == 0 or fi == n_frames - 1:
            pos_err = np.abs(recorded_actual_pos[fi] - recorded_target[fi])
            print(
                f"  Frame {fi + 1}/{n_frames} | "
                f"max_err={np.degrees(pos_err.max()):.2f}deg | "
                f"mean_err={np.degrees(pos_err.mean()):.2f}deg"
            )

    # Remap output back to config order
    if needs_remap:
        recorded_target = remap_to_order(recorded_target, sim_to_config)
        recorded_actual_pos = remap_to_order(recorded_actual_pos, sim_to_config)
        recorded_actual_vel = remap_to_order(recorded_actual_vel, sim_to_config)
        recorded_actual_torque = remap_to_order(recorded_actual_torque, sim_to_config)

    return {
        "target_position": recorded_target,
        "actual_position": recorded_actual_pos,
        "actual_velocity": recorded_actual_vel,
        "actual_torque": recorded_actual_torque,
    }


def save_sim_data(
    filepath: str,
    sim_data: dict,
    kp_list: list[float],
    kd_list: list[float],
    friction: float,
    effort: float,
    vel: float,
    trajectory_metadata: dict,
):
    """Save simulation data to HDF5."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    from datetime import datetime

    with h5py.File(filepath, "w") as f:
        for key, data in sim_data.items():
            f.create_dataset(key, data=data)

        f.attrs["collection_time"] = datetime.now().isoformat()
        f.attrs["source"] = "isaac_sim"
        f.attrs["Kp"] = kp_list
        f.attrs["Kd"] = kd_list
        f.attrs["friction"] = friction
        f.attrs["effort_limit"] = effort
        f.attrs["velocity_limit"] = vel
        f.attrs["n_frames"] = sim_data["target_position"].shape[0]
        f.attrs["n_joints"] = sim_data["target_position"].shape[1]

        for k, v in trajectory_metadata.items():
            try:
                f.attrs[f"trajectory_{k}"] = v
            except TypeError:
                pass

    print(f"Saved: {filepath}")


def main():
    # Load config
    with open(args_cli.config) as f:
        cfg = yaml.safe_load(f)
    robot_cfg = cfg["robot_config"]

    # Load trajectory
    with h5py.File(args_cli.trajectory, "r") as f:
        trajectory = f["target_position"][:]
        traj_meta = {k: v for k, v in f.attrs.items()}

    print(f"Loaded trajectory: {args_cli.trajectory}")
    print(f"  Shape: {trajectory.shape}, Duration: {traj_meta.get('duration_s', '?')}s")

    # Resolve PD gains
    kp_list, kd_list, friction, effort, vel = resolve_pd_gains(args_cli, robot_cfg)
    print(f"\nPD Gains:")
    print(f"  Kp: {kp_list}")
    print(f"  Kd: {kd_list}")
    print(f"  friction={friction}, effort={effort}, vel={vel}")

    # Run simulation
    device = args_cli.device or "cuda:0"
    config_joint_names = [j["name"] for j in robot_cfg["joints"]]
    arm_list = list(args_cli.armature_per_joint) if args_cli.armature_per_joint else None
    sim_data = run_simulation(
        trajectory, kp_list, kd_list, friction, effort, vel,
        args_cli.sim_dt, args_cli.control_dt, device,
        config_joint_names=config_joint_names,
        armature_list=arm_list,
    )

    # Save
    if args_cli.output is None:
        traj_name = Path(args_cli.trajectory).stem
        from datetime import datetime
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        args_cli.output = f"data/sim/{traj_name}_sim_{timestamp}.hdf5"

    save_sim_data(
        args_cli.output, sim_data,
        kp_list, kd_list, friction, effort, vel,
        traj_meta,
    )


if __name__ == "__main__":
    main()
    # simulation_app.close() is known to hang — force exit instead so
    # sequential pipelines can move on to the next sim.
    import os as _os
    _os.sync()
    _os._exit(0)

"""
Stage 1 Optimizer: Grid Search inside Isaac Sim.

Runs Isaac Sim ONCE, then iterates through (Kp, Kd) combinations per joint,
changing actuator gains on-the-fly. Much faster than subprocess per evaluation.

Usage:
    cd ~/isaac_ws/pd-settings
    bash scripts/run_sim.sh --trajectory data/trajectories/trajectory_a_step.hdf5 \
        --real_data data/real/trajectory_a_step_real.hdf5 \
        --output data/results/stage1_pd.json \
        --n_grid 10 --headless

Note: This script is run via run_sim.sh, not directly with python.
      The --trajectory argument is required by collect_sim_data's arg parser but
      we override the logic here.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import yaml
import numpy as np
from pathlib import Path
from datetime import datetime

# Force unbuffered output
sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

# ── Isaac Sim bootstrap ──────────────────────────────────────────────
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Stage 1: Grid Search in Isaac Sim")
parser.add_argument("--real_data", type=str, required=True, help="Real robot data HDF5")
parser.add_argument("--config", type=str, default="config/robot_config.yaml")
parser.add_argument("--output", type=str, default="data/results/stage1_pd.json")
parser.add_argument("--n_grid", type=int, default=10, help="Grid resolution per axis")
parser.add_argument("--max_seg_frames", type=int, default=500, help="Max frames per segment")
parser.add_argument("--joints", type=int, nargs="*", default=None)
parser.add_argument("--sim_dt", type=float, default=1.0 / 120.0)
parser.add_argument("--control_dt", type=float, default=1.0 / 60.0,
                    help="Control dt (match real robot rate: ~16.67ms)")

AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.num_envs = 1

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# ── Post-bootstrap imports ───────────────────────────────────────────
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
# Config & Data Loading
# ═══════════════════════════════════════════════════════════════════════

def load_config(config_path):
    with open(config_path) as f:
        return yaml.safe_load(f)["robot_config"]

def build_joint_mapping(config_joint_names: list[str], sim_joint_names: list[str]):
    """
    Build mapping between config joint order and sim joint order.
    Config order: thumb_0~3, index_0~3, middle_0~3, ring_0~3  (finger-grouped)
    Sim order:    index_0, middle_0, ring_0, thumb_0, index_1, ... (joint-number-grouped)
    Returns:
        config_to_sim: config[i] -> sim[config_to_sim[i]]
        sim_to_config: sim[i] -> config[sim_to_config[i]]
    """
    config_to_sim = []
    for name in config_joint_names:
        if name in sim_joint_names:
            config_to_sim.append(sim_joint_names.index(name))
        else:
            raise ValueError(f"Config joint '{name}' not found in sim joints: {sim_joint_names}")

    sim_to_config = []
    for name in sim_joint_names:
        if name in config_joint_names:
            sim_to_config.append(config_joint_names.index(name))
        else:
            raise ValueError(f"Sim joint '{name}' not found in config joints: {config_joint_names}")

    return config_to_sim, sim_to_config

def remap_config_to_sim(data: np.ndarray, config_to_sim: list[int]) -> np.ndarray:
    """Remap joint data from config order to sim order."""
    if data.ndim == 1:
        result = np.zeros_like(data)
        for ci, si in enumerate(config_to_sim):
            result[si] = data[ci]
        return result
    else:
        result = np.zeros_like(data)
        for ci, si in enumerate(config_to_sim):
            result[:, si] = data[:, ci]
        return result

def remap_sim_to_config(data: np.ndarray, sim_to_config: list[int]) -> np.ndarray:
    """Remap joint data from sim order to config order."""
    if data.ndim == 1:
        result = np.zeros_like(data)
        for si, ci in enumerate(sim_to_config):
            result[ci] = data[si]
        return result
    else:
        result = np.zeros_like(data)
        for si, ci in enumerate(sim_to_config):
            result[:, ci] = data[:, si]
        return result

def load_real_data(hdf5_path):
    """Load real-robot data. After collect_real_data.py's joint-order fix the
    HDF5 target/actual are both saved in **config order**; warn otherwise."""
    with h5py.File(hdf5_path, "r") as f:
        joint_order = f.attrs.get("joint_order", "unknown")
        if isinstance(joint_order, bytes):
            joint_order = joint_order.decode()
        if joint_order != "config":
            print(f"[WARNING] real_data joint_order='{joint_order}' (expected 'config'). "
                  f"Re-collect with updated collect_real_data.py if old data.")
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

def extract_joint_segments(target, joint_idx, settle_frames=100, min_segment_len=100):
    """Extract step response segment for a specific joint from the TARGET trajectory.

    Finds where this joint's target deviates from home, including settle frames before
    the first step for initial condition context.
    """
    joint_traj = target[:, joint_idx]
    home = joint_traj[0]

    # Find first and last frame where target deviates from home
    active = np.where(np.abs(joint_traj - home) > 0.005)[0]

    if len(active) == 0:
        return [(0, min(500, len(joint_traj)))]

    first_active = active[0]
    last_active = active[-1]

    # Include settle_frames before first step, and after last step
    start = max(0, first_active - settle_frames)
    end = min(len(joint_traj), last_active + settle_frames)

    return [(start, end)]


# ═══════════════════════════════════════════════════════════════════════
# Scene
# ═══════════════════════════════════════════════════════════════════════

@configclass
class Stage1SceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/defaultGroundPlane", spawn=GroundPlaneCfg())
    dome_light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(intensity=1000.0, color=(0.75, 0.75, 0.75)),
    )
    hand: ArticulationCfg = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"{ISAACLAB_ASSETS_PRIME_DIR}/kistar_hand/kistar_hand.usd",
            activate_contact_sensors=False,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=True, retain_accelerations=False,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False,
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=0,
            ),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.5), rot=(0.5, 0.5, -0.5, 0.5),
            joint_pos={".*": 0.0},
        ),
        actuators={
            "fingers": ImplicitActuatorCfg(
                joint_names_expr=[".*"],
                effort_limit_sim=5.0, velocity_limit_sim=4.0,
                stiffness=3.0, damping=0.1, friction=0.01,
            ),
        },
        soft_joint_pos_limit_factor=1.0,
    )


# ═══════════════════════════════════════════════════════════════════════
# Core Simulation
# ═══════════════════════════════════════════════════════════════════════

def run_trajectory_segment(
    hand: Articulation,
    scene: InteractiveScene,
    sim,
    target_segment: np.ndarray,
    device: str,
    sim_dt: float,
    steps_per_control: int,
) -> np.ndarray:
    """Run a trajectory segment and return actual positions."""
    n_frames, n_joints = target_segment.shape
    result = np.zeros_like(target_segment)

    # Reset to initial pose
    init_pos = torch.tensor(target_segment[0].reshape(1, -1), dtype=torch.float32, device=device)
    init_vel = torch.zeros_like(init_pos)
    hand.write_joint_state_to_sim(init_pos, init_vel)

    # Let it settle
    for _ in range(10):
        hand.set_joint_position_target(init_pos)
        scene.write_data_to_sim()
        sim.step()
        scene.update(sim_dt)

    # Run trajectory
    for fi in range(n_frames):
        target = torch.tensor(
            target_segment[fi].reshape(1, -1), dtype=torch.float32, device=device
        )
        hand.set_joint_position_target(target)

        for _ in range(steps_per_control):
            scene.write_data_to_sim()
            sim.step()
            scene.update(sim_dt)

        hand.update(sim_dt)
        result[fi] = hand.data.joint_pos[0].cpu().numpy()

    return result


def set_pd_gains(hand: Articulation, kp_all: list[float], kd_all: list[float], device: str):
    """Set per-joint PD gains directly into PhysX simulation."""
    kp_tensor = torch.tensor([kp_all], dtype=torch.float32, device=device)
    kd_tensor = torch.tensor([kd_all], dtype=torch.float32, device=device)

    # Write directly to PhysX (not just internal buffers)
    hand.write_joint_stiffness_to_sim(kp_tensor)
    hand.write_joint_damping_to_sim(kd_tensor)


def compute_loss(real_actual, sim_actual, joint_idx):
    """Position MSE + velocity MSE for a specific joint."""
    min_len = min(len(real_actual), len(sim_actual))
    r = real_actual[:min_len, joint_idx]
    s = sim_actual[:min_len, joint_idx]

    pos_mse = float(np.mean((r - s) ** 2))
    r_vel = np.diff(r)
    s_vel = np.diff(s)
    vel_mse = float(np.mean((r_vel - s_vel) ** 2))

    return pos_mse + 0.1 * vel_mse


# ═══════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════

def main():
    robot_cfg = load_config(args_cli.config)
    real_target, real_actual = load_real_data(args_cli.real_data)
    n_joints = robot_cfg["n_joints"]
    device = args_cli.device or "cuda:0"
    n_grid = args_cli.n_grid
    sim_dt = args_cli.sim_dt
    steps_per_control = max(1, int(args_cli.control_dt / sim_dt))

    print(f"Real data: target={real_target.shape}, actual={real_actual.shape}")
    print(f"Grid: {n_grid}x{n_grid}, sim_dt={sim_dt}, steps/ctrl={steps_per_control}")

    # Setup simulation
    sim_cfg = SimulationCfg(
        dt=sim_dt, render_interval=max(1, int(0.1 / sim_dt)),
        physics_material=RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0),
        physx=PhysxCfg(bounce_threshold_velocity=0.2),
    )
    sim = sim_utils.SimulationContext(sim_cfg)
    scene_cfg = Stage1SceneCfg(num_envs=1, env_spacing=2.0)
    scene = InteractiveScene(scene_cfg)
    hand: Articulation = scene["hand"]

    sim.reset()
    scene.reset()

    sim_joint_names = list(hand.joint_names)
    config_joint_names = [j["name"] for j in robot_cfg["joints"]]

    print(f"Sim joint names:    {sim_joint_names}")
    print(f"Config joint names: {config_joint_names}")
    print(f"Actuator keys: {list(hand.actuators.keys())}")

    # Build joint order mapping
    config_to_sim, sim_to_config = build_joint_mapping(config_joint_names, sim_joint_names)
    print(f"config_to_sim: {config_to_sim}")
    print(f"sim_to_config: {sim_to_config}")

    # Both real_target and real_actual are in CONFIG order (per
    # collect_real_data.py convention). Remap both to sim order so we can
    # compare directly against simulation output on a per-sim-joint basis.
    real_target_sim = remap_config_to_sim(real_target, config_to_sim)
    real_actual_sim = remap_config_to_sim(real_actual, config_to_sim)
    print(f"Remapped real data (config→sim joint order)")

    # Default PD gains
    default_kp = robot_cfg["current_sim_pd"]["stiffness"]
    default_kd = robot_cfg["current_sim_pd"]["damping"]

    joint_indices = args_cli.joints if args_cli.joints else list(range(n_joints))
    results = []

    for ji in joint_indices:
        jcfg = robot_cfg["joints"][ji]
        joint_name = jcfg["name"]
        sim_ji = config_to_sim[ji]  # Corresponding sim joint index
        kp_min, kp_max = jcfg["Kp_search_range"]
        kd_min, kd_max = jcfg["Kd_search_range"]

        kp_values = np.linspace(kp_min, kp_max, n_grid)
        kd_values = np.linspace(kd_min, kd_max, n_grid)

        # Extract relevant segments for this joint (in config order)
        segments = extract_joint_segments(real_target, ji)
        # Use the first segment (first repetition) for speed
        seg_start, seg_end = segments[0] if segments else (0, min(3000, len(real_target)))
        # Limit segment length for speed
        max_frames = args_cli.max_seg_frames
        if seg_end - seg_start > max_frames:
            seg_end = seg_start + max_frames
        # Use sim-order data for the segment
        target_seg = real_target_sim[seg_start:seg_end]
        real_seg = real_actual_sim[seg_start:seg_end]

        print(f"\n{'='*60}")
        print(f"[Config joint {ji}: {joint_name} -> Sim joint {sim_ji}]")
        print(f"  Kp: [{kp_min:.2f}, {kp_max:.2f}], Kd: [{kd_min:.4f}, {kd_max:.4f}]")
        print(f"  Segment: frames {seg_start}-{seg_end} ({seg_end - seg_start} frames)")
        print(f"  Grid: {n_grid}x{n_grid} = {n_grid**2} evaluations")

        best_loss = float("inf")
        best_kp = default_kp
        best_kd = default_kd
        loss_grid = np.full((n_grid, n_grid), float("inf"))

        for ki, kp in enumerate(kp_values):
            for di, kd in enumerate(kd_values):
                # Set PD gains in SIM order: this joint gets kp/kd, others get default
                kp_all = [default_kp] * n_joints
                kd_all = [default_kd] * n_joints
                kp_all[sim_ji] = kp  # Use sim joint index
                kd_all[sim_ji] = kd

                set_pd_gains(hand, kp_all, kd_all, device)

                # Run simulation (target_seg is already in sim order)
                sim_actual = run_trajectory_segment(
                    hand, scene, sim, target_seg, device, sim_dt, steps_per_control
                )

                # Compare at sim joint index (both real_seg and sim_actual are in sim order)
                loss = compute_loss(real_seg, sim_actual, sim_ji)
                loss_grid[ki, di] = loss

                if loss < best_loss:
                    best_loss = loss
                    best_kp = kp
                    best_kd = kd

            if (ki + 1) % max(1, n_grid // 4) == 0:
                print(f"  Progress: {ki+1}/{n_grid} | best: Kp={best_kp:.3f}, Kd={best_kd:.4f}, loss={best_loss:.6f}")

        print(f"  BEST: Kp={best_kp:.3f}, Kd={best_kd:.4f}, loss={best_loss:.6f}")

        results.append({
            "joint_idx": ji,
            "joint_name": joint_name,
            "best_Kp": float(best_kp),
            "best_Kd": float(best_kd),
            "best_loss": float(best_loss),
            "Kp_range": [float(kp_min), float(kp_max)],
            "Kd_range": [float(kd_min), float(kd_max)],
            "loss_grid": loss_grid.tolist(),
        })

    # Fill in defaults for non-optimized joints
    if args_cli.joints and len(results) < n_joints:
        result_map = {r["joint_idx"]: r for r in results}
        full_results = []
        for ji in range(n_joints):
            if ji in result_map:
                full_results.append(result_map[ji])
            else:
                full_results.append({
                    "joint_idx": ji,
                    "joint_name": robot_cfg["joints"][ji]["name"],
                    "best_Kp": default_kp,
                    "best_Kd": default_kd,
                    "best_loss": float("inf"),
                    "Kp_range": robot_cfg["joints"][ji]["Kp_search_range"],
                    "Kd_range": robot_cfg["joints"][ji]["Kd_search_range"],
                    "loss_grid": [],
                })
        results = full_results

    # Save results
    os.makedirs(os.path.dirname(args_cli.output), exist_ok=True)
    output = {
        "stage": 1,
        "method": "grid_search_isaac_sim",
        "timestamp": datetime.now().isoformat(),
        "n_joints": n_joints,
        "Kp": [r["best_Kp"] for r in results],
        "Kd": [r["best_Kd"] for r in results],
        "per_joint": results,
    }
    with open(args_cli.output, "w") as f:
        json.dump(output, f, indent=2)

    print(f"\nSaved: {args_cli.output}")
    print(f"\nStage 1 Results:")
    print(f"{'Joint':<20} {'Kp':>8} {'Kd':>8} {'Loss':>12}")
    print("-" * 50)
    for r in results:
        print(f"{r['joint_name']:<20} {r['best_Kp']:8.3f} {r['best_Kd']:8.4f} {r['best_loss']:12.6f}")

    # Force exit to avoid Isaac Sim hang on close
    os._exit(0)


if __name__ == "__main__":
    main()

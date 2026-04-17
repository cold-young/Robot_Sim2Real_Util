"""
Bayesian Optimization of PD + Physics params using Optuna inside Isaac Sim.

Grouped parameters (11-dim):
  - Kp/Kd for 4 joint groups: abduction, flexion, DIP, thumb
  - friction, effort_limit, velocity_limit

Usage:
    bash scripts/run_bayesian.sh --real_data data/real/trajectory_a_step_real_20260413_230858.hdf5 \
        --n_trials 300 --headless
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

sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

# ── Isaac Sim bootstrap ──────────────────────────────────────────────
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Bayesian PD Optimization in Isaac Sim")
parser.add_argument("--real_data", type=str, required=True)
parser.add_argument("--config", type=str, default="config/robot_config.yaml")
parser.add_argument("--output", type=str, default="data/results/bayesian_pd.json")
parser.add_argument("--n_trials", type=int, default=300)
parser.add_argument("--max_frames", type=int, default=0, help="Max frames per eval (0=all)")
parser.add_argument("--sim_dt", type=float, default=1.0 / 120.0)
parser.add_argument("--control_dt", type=float, default=1.0 / 60.0,
                    help="Control dt (match real robot rate: ~16.67ms)")
parser.add_argument("--mode", choices=["grouped", "per_joint"], default="grouped",
                    help="Parameter mode: grouped (11-dim) or per_joint (35-dim)")
parser.add_argument("--init_default", action="store_true",
                    help="Initialize CMA-ES mean at default PD values (Kp=3.0, Kd=0.1)")
parser.add_argument("--exclude_joints", type=str, default="",
                    help="Comma-separated config-order joint indices to exclude from "
                         "optimization AND loss (e.g. '12,13,14,15' for thumb). "
                         "These joints stay at default PD (3.0, 0.1) during sim.")
parser.add_argument("--include_armature", action="store_true",
                    help="Add 4 grouped armature params (abd, flex, dip, thumb) to search.")
parser.add_argument("--stuck_threshold_deg", type=float, default=10.0,
                    help="Frames where |target - real_actual| > this AND target is steady "
                         "are excluded from loss (real motor stuck/collision).")
parser.add_argument("--stuck_target_window", type=int, default=10,
                    help="Number of frames to check that target hasn't changed for stuck detection.")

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
# Joint Groups
# ═══════════════════════════════════════════════════════════════════════

# Config order indices
GROUPS = {
    "abd":   [0, 4, 8],          # index/middle/ring abduction (j0)
    "flex":  [1, 2, 5, 6, 9, 10], # index/middle/ring MCP+PIP flexion (j1, j2)
    "dip":   [3, 7, 11, 15],     # all DIP (j3)
    "thumb": [12, 13, 14],       # thumb j0, j1, j2
}

def expand_grouped_params(kp_abd, kp_flex, kp_dip, kp_thumb,
                          kd_abd, kd_flex, kd_dip, kd_thumb):
    """Expand grouped params to per-joint arrays (16 elements, config order)."""
    kp = np.zeros(16)
    kd = np.zeros(16)
    for idx in GROUPS["abd"]:
        kp[idx] = kp_abd; kd[idx] = kd_abd
    for idx in GROUPS["flex"]:
        kp[idx] = kp_flex; kd[idx] = kd_flex
    for idx in GROUPS["dip"]:
        kp[idx] = kp_dip; kd[idx] = kd_dip
    for idx in GROUPS["thumb"]:
        kp[idx] = kp_thumb; kd[idx] = kd_thumb
    return kp.tolist(), kd.tolist()


# ═══════════════════════════════════════════════════════════════════════
# Config & Data
# ═══════════════════════════════════════════════════════════════════════

def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)["robot_config"]

def build_joint_mapping(config_joint_names, sim_joint_names):
    config_to_sim = [sim_joint_names.index(n) for n in config_joint_names]
    sim_to_config = [config_joint_names.index(n) for n in sim_joint_names]
    return config_to_sim, sim_to_config

def remap_config_to_sim(data, config_to_sim):
    if data.ndim == 1:
        result = np.zeros_like(data)
        for ci, si in enumerate(config_to_sim):
            result[si] = data[ci]
        return result
    result = np.zeros_like(data)
    for ci, si in enumerate(config_to_sim):
        result[:, si] = data[:, ci]
    return result

def load_real_data(hdf5_path):
    with h5py.File(hdf5_path, "r") as f:
        joint_order = f.attrs.get("joint_order", "unknown")
        if isinstance(joint_order, bytes):
            joint_order = joint_order.decode()
        if joint_order != "config":
            print(f"[WARNING] joint_order={joint_order}")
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


# ═══════════════════════════════════════════════════════════════════════
# Scene
# ═══════════════════════════════════════════════════════════════════════

@configclass
class BayesSceneCfg(InteractiveSceneCfg):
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
# Simulation helpers
# ═══════════════════════════════════════════════════════════════════════

def set_all_params(hand, kp_sim, kd_sim, friction, effort, velocity, device, armature_sim=None):
    """Set PD + physics params into PhysX. All arrays in SIM joint order."""
    n = len(kp_sim)
    hand.write_joint_stiffness_to_sim(
        torch.tensor([kp_sim], dtype=torch.float32, device=device))
    hand.write_joint_damping_to_sim(
        torch.tensor([kd_sim], dtype=torch.float32, device=device))
    hand.write_joint_friction_to_sim(
        torch.tensor([[friction] * n], dtype=torch.float32, device=device))
    hand.write_joint_effort_limit_to_sim(
        torch.tensor([[effort] * n], dtype=torch.float32, device=device))
    if armature_sim is not None:
        try:
            hand.write_joint_armature_to_sim(
                torch.tensor([armature_sim], dtype=torch.float32, device=device))
        except Exception as e:
            print(f"  [WARN] armature write failed: {e}")
    # velocity limit: write via root_physx_view if available
    try:
        hand.root_physx_view.set_dof_max_velocities(
            torch.tensor([[velocity] * n], dtype=torch.float32, device=device))
    except Exception:
        pass


def run_eval(hand, scene, sim, target_sim, device, sim_dt, steps_per_control, max_frames=0):
    """Run trajectory and return actual positions (sim order)."""
    n_total = target_sim.shape[0]
    if max_frames > 0:
        n_total = min(n_total, max_frames)
    n_joints = target_sim.shape[1]
    result = np.zeros((n_total, n_joints))

    # Reset to first target
    init_pos = torch.tensor(target_sim[0].reshape(1, -1), dtype=torch.float32, device=device)
    init_vel = torch.zeros_like(init_pos)
    hand.write_joint_state_to_sim(init_pos, init_vel)

    for _ in range(10):
        hand.set_joint_position_target(init_pos)
        scene.write_data_to_sim()
        sim.step()
        scene.update(sim_dt)

    for fi in range(n_total):
        target = torch.tensor(
            target_sim[fi].reshape(1, -1), dtype=torch.float32, device=device)
        hand.set_joint_position_target(target)
        for _ in range(steps_per_control):
            scene.write_data_to_sim()
            sim.step()
            scene.update(sim_dt)
        hand.update(sim_dt)
        result[fi] = hand.data.joint_pos[0].cpu().numpy()

    return result


def build_stuck_mask(target_sim, real_actual_sim, threshold_rad, target_window=10):
    """Return boolean mask [T, J] where True = frame is "stuck" (excluded).

    Stuck = (|target - real_actual| > threshold) AND (target steady for last `target_window` frames).
    Transient frames (target changing) are kept even if residual is large.
    """
    n, nj = target_sim.shape
    residual = np.abs(target_sim - real_actual_sim)  # [T, J]
    # Target steady = max change over last window < small
    steady = np.zeros((n, nj), dtype=bool)
    for t in range(target_window, n):
        steady[t] = (target_sim[t-target_window:t+1].max(axis=0)
                     - target_sim[t-target_window:t+1].min(axis=0)) < 0.01
    stuck = (residual > threshold_rad) & steady
    return stuck


def compute_total_loss(real_actual_sim, sim_actual, n_joints,
                       target_sim=None, move_threshold_rad=0.01,
                       exclude_sim_joints=None, stuck_mask=None):
    """Sum of per-joint RMSE (rad) + velocity RMSE.

    Filters:
      - target_sim std < move_threshold_rad: joint not moving → exclude
      - exclude_sim_joints: hard-excluded joints
      - stuck_mask[T, J]: per-frame stuck mask (real failed to reach target)
    """
    n = min(len(real_actual_sim), len(sim_actual))
    r = real_actual_sim[:n]
    s = sim_actual[:n]
    excluded = set(exclude_sim_joints) if exclude_sim_joints else set()

    if target_sim is not None:
        target_std = target_sim[:n].std(axis=0)
        active_joints = [j for j in range(n_joints)
                         if target_std[j] > move_threshold_rad and j not in excluded]
    else:
        active_joints = [j for j in range(n_joints) if j not in excluded]

    if not active_joints:
        return float("inf")

    total = 0.0
    for j in active_joints:
        diff = r[:, j] - s[:, j]
        if stuck_mask is not None:
            valid = ~stuck_mask[:n, j]
            if valid.sum() < 10:
                continue  # too few valid frames
            diff = diff[valid]
        pos_rmse = float(np.sqrt(np.mean(diff ** 2)))
        # Velocity (no stuck filter on diff — keep it simple)
        rv = np.diff(r[:n, j])
        sv = np.diff(s[:n, j])
        vel_rmse = float(np.sqrt(np.mean((rv - sv) ** 2)))
        total += pos_rmse + 0.1 * vel_rmse
    return total / len(active_joints)


# ═══════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════

def main():
    robot_cfg = load_config(args_cli.config)
    real_target, real_actual = load_real_data(args_cli.real_data)
    n_joints = robot_cfg["n_joints"]
    device = args_cli.device or "cuda:0"
    sim_dt = args_cli.sim_dt
    steps_per_control = max(1, int(args_cli.control_dt / sim_dt))
    max_frames = args_cli.max_frames

    print(f"Real data: target={real_target.shape}, actual={real_actual.shape}")
    print(f"Bayesian optimization: {args_cli.n_trials} trials")

    # Parse excluded joints (config-order indices)
    if args_cli.exclude_joints.strip():
        excluded_config = sorted(set(int(x) for x in args_cli.exclude_joints.split(",")))
    else:
        excluded_config = []
    optimized_config = [j for j in range(n_joints) if j not in excluded_config]
    print(f"Excluded joints (config idx): {excluded_config}")
    print(f"Optimized joints (config idx): {optimized_config}")

    # Compensate home offset: subtract mean of first 50 frames
    home_offset = real_actual[:50].mean(axis=0)
    real_actual_corrected = real_actual - home_offset
    print(f"Home offset (deg): {np.degrees(home_offset).round(2).tolist()}")

    # Setup sim
    sim_cfg = SimulationCfg(
        dt=sim_dt, render_interval=max(1, int(0.1 / sim_dt)),
        physics_material=RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0),
        physx=PhysxCfg(bounce_threshold_velocity=0.2),
    )
    sim = sim_utils.SimulationContext(sim_cfg)
    scene_cfg = BayesSceneCfg(num_envs=1, env_spacing=2.0)
    scene = InteractiveScene(scene_cfg)
    hand: Articulation = scene["hand"]
    sim.reset()
    scene.reset()

    sim_joint_names = list(hand.joint_names)
    config_joint_names = [j["name"] for j in robot_cfg["joints"]]
    config_to_sim, sim_to_config = build_joint_mapping(config_joint_names, sim_joint_names)
    print(f"config_to_sim: {config_to_sim}")

    # Remap real data to sim order
    target_sim = remap_config_to_sim(real_target, config_to_sim)
    actual_sim = remap_config_to_sim(real_actual_corrected, config_to_sim)

    # Excluded joints in sim order (for loss filtering)
    excluded_sim = set(config_to_sim[j] for j in excluded_config)

    # Pre-compute stuck mask in sim order using full real trajectory
    stuck_threshold_rad = np.radians(args_cli.stuck_threshold_deg)
    stuck_mask_full = build_stuck_mask(target_sim, actual_sim, stuck_threshold_rad,
                                        target_window=args_cli.stuck_target_window)
    n_stuck = stuck_mask_full.sum()
    pct_stuck = 100.0 * n_stuck / stuck_mask_full.size
    print(f"Stuck filter: threshold={args_cli.stuck_threshold_deg}° → "
          f"{n_stuck} frames stuck ({pct_stuck:.2f}% of total), "
          f"per-joint: {stuck_mask_full.sum(axis=0).tolist()}")

    # ── CMA-ES parameter setup ───────────────────────────────────────
    if args_cli.mode == "grouped":
        # 11-dim grouped: [kp_abd, kp_flex, kp_dip, kp_thumb,
        #                  kd_abd, kd_flex, kd_dip, kd_thumb,
        #                  log_friction, effort_limit, velocity_limit]
        PARAM_NAMES = ["kp_abd", "kp_flex", "kp_dip", "kp_thumb",
                       "kd_abd", "kd_flex", "kd_dip", "kd_thumb",
                       "log_friction", "effort_limit", "velocity_limit"]
        BOUNDS = np.array([
            [1.0, 10.0], [1.0, 10.0], [5.0, 40.0], [1.0, 15.0],
            [0.01, 0.5], [0.01, 0.5], [0.01, 2.0], [0.01, 0.5],
            [-3.0, -1.0], [1.0, 10.0], [2.0, 8.0],
        ])
        if args_cli.init_default:
            x0 = np.array([3.0, 3.0, 3.0, 3.0,    # Kp all 3.0
                           0.1, 0.1, 0.1, 0.1,      # Kd all 0.1
                           -2.0, 5.0, 4.0])           # log_fric, effort, vel
        else:
            x0 = np.array([3.0, 3.0, 15.0, 3.0,
                           0.1, 0.1, 0.5, 0.1,
                           -2.0, 5.0, 4.0])
    else:  # per_joint
        # Only optimize non-excluded joints. Excluded joints stay at default (3.0, 0.1).
        n_opt = len(optimized_config)
        is_dip_all = np.zeros(16, dtype=bool)
        for j_idx in [3, 7, 11, 15]:  # DIP indices in config order
            is_dip_all[j_idx] = True
        is_dip_opt = np.array([is_dip_all[j] for j in optimized_config])

        # ── Updated bounds based on previous CMA-ES findings:
        #   - Many joints hit Kd=0.01 lower bound (catastrophic underdamping in C multi)
        #     → raise Kd lower bound to 0.05 for non-DIP
        #   - Some joints hit Kp=0.5 lower bound (ring_joint_2 +96% on C)
        #     → raise Kp lower bound to 1.5 for non-DIP
        #   - DIP optimal Kp ~10-13 → tighten to [5, 30] (was 5-40)
        #   - DIP Kd was at upper bound (2.0) for ring_j3 — keep at 2.0
        kp_bounds = np.array([[5.0, 30.0] if is_dip_opt[i] else [1.5, 12.0] for i in range(n_opt)])
        kd_bounds = np.array([[0.01, 2.0] if is_dip_opt[i] else [0.05, 1.0] for i in range(n_opt)])

        param_kp = [f"kp_{config_joint_names[j]}" for j in optimized_config]
        param_kd = [f"kd_{config_joint_names[j]}" for j in optimized_config]
        PARAM_NAMES = param_kp + param_kd + ["log_friction", "effort_limit", "velocity_limit"]
        BOUNDS = np.vstack([kp_bounds, kd_bounds,
                            [[-3.0, -1.0]], [[1.0, 10.0]], [[2.0, 8.0]]])

        kp_init = np.array([10.0 if is_dip_opt[i] else 3.0 for i in range(n_opt)])
        kd_init = np.array([0.5 if is_dip_opt[i] else 0.1 for i in range(n_opt)])
        x0 = np.concatenate([kp_init, kd_init, [-2.0, 5.0, 4.0]])

        # Optionally append armature group dims
        if args_cli.include_armature:
            # 4 grouped armature: abd, flex, dip, thumb
            arm_param_names = ["arm_abd", "arm_flex", "arm_dip", "arm_thumb"]
            arm_bounds = np.array([
                [0.0, 0.02],    # abd: small (different actuator)
                [0.0, 0.05],    # flex: most reflected inertia expected
                [0.0, 0.03],    # dip: distal, smaller
                [0.0, 0.05],    # thumb: opposition has high reflected
            ])
            PARAM_NAMES = PARAM_NAMES + arm_param_names
            BOUNDS = np.vstack([BOUNDS, arm_bounds])
            arm_init = np.array([0.005, 0.01, 0.005, 0.01])
            x0 = np.concatenate([x0, arm_init])

    NDIM = len(PARAM_NAMES)
    print(f"Mode: {args_cli.mode}, NDIM={NDIM}")

    def decode_params(x):
        """Clamp to bounds and decode."""
        xc = np.clip(x, BOUNDS[:, 0], BOUNDS[:, 1])
        if args_cli.mode == "grouped":
            return {
                "kp_abd": xc[0], "kp_flex": xc[1], "kp_dip": xc[2], "kp_thumb": xc[3],
                "kd_abd": xc[4], "kd_flex": xc[5], "kd_dip": xc[6], "kd_thumb": xc[7],
                "friction": 10 ** xc[8],
                "effort_limit": xc[9], "velocity_limit": xc[10],
            }
        else:
            n_opt_local = len(optimized_config)
            base_dim = 2 * n_opt_local + 3
            out = {
                "kp_per_joint_opt": xc[0:n_opt_local].tolist(),
                "kd_per_joint_opt": xc[n_opt_local:2*n_opt_local].tolist(),
                "friction": 10 ** xc[2*n_opt_local],
                "effort_limit": xc[2*n_opt_local + 1],
                "velocity_limit": xc[2*n_opt_local + 2],
            }
            if args_cli.include_armature:
                out["arm_abd"] = xc[base_dim]
                out["arm_flex"] = xc[base_dim + 1]
                out["arm_dip"] = xc[base_dim + 2]
                out["arm_thumb"] = xc[base_dim + 3]
            return out

    def expand_per_joint_with_excluded(kp_opt, kd_opt):
        """Build full 16-element kp/kd arrays. Excluded joints get defaults."""
        kp_full = [3.0] * n_joints
        kd_full = [0.1] * n_joints
        for i, j in enumerate(optimized_config):
            kp_full[j] = kp_opt[i]
            kd_full[j] = kd_opt[i]
        return kp_full, kd_full

    def evaluate(x):
        """Run sim with given params, return loss (moving + non-stuck joints)."""
        p = decode_params(x)
        if args_cli.mode == "grouped":
            kp_config, kd_config = expand_grouped_params(
                p["kp_abd"], p["kp_flex"], p["kp_dip"], p["kp_thumb"],
                p["kd_abd"], p["kd_flex"], p["kd_dip"], p["kd_thumb"])
        else:
            kp_config, kd_config = expand_per_joint_with_excluded(
                p["kp_per_joint_opt"], p["kd_per_joint_opt"])

        kp_sim = remap_config_to_sim(np.array(kp_config), config_to_sim).tolist()
        kd_sim = remap_config_to_sim(np.array(kd_config), config_to_sim).tolist()

        # Build armature array if applicable
        armature_sim = None
        if args_cli.include_armature and args_cli.mode == "per_joint":
            arm_config = [0.0] * n_joints
            for j_idx in [0, 4, 8]:  # abd
                arm_config[j_idx] = p["arm_abd"]
            for j_idx in [1, 2, 5, 6, 9, 10]:  # flex
                arm_config[j_idx] = p["arm_flex"]
            for j_idx in [3, 7, 11, 15]:  # dip
                arm_config[j_idx] = p["arm_dip"]
            for j_idx in [12, 13, 14]:  # thumb (not DIP)
                arm_config[j_idx] = p["arm_thumb"]
            armature_sim = remap_config_to_sim(np.array(arm_config), config_to_sim).tolist()

        set_all_params(hand, kp_sim, kd_sim, p["friction"], p["effort_limit"],
                       p["velocity_limit"], device, armature_sim=armature_sim)
        sim_result = run_eval(hand, scene, sim, target_sim, device,
                              sim_dt, steps_per_control, max_frames)
        eval_n = sim_result.shape[0]
        return compute_total_loss(actual_sim[:eval_n], sim_result, n_joints,
                                  target_sim=target_sim[:eval_n],
                                  exclude_sim_joints=excluded_sim,
                                  stuck_mask=stuck_mask_full[:eval_n])

    # ── Simple CMA-ES (Hansen 2001) ─────────────────────────────────
    n_trials = args_cli.n_trials
    lam = max(8, 4 + int(3 * np.log(NDIM)))  # population size
    mu = lam // 2                              # parents
    weights = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    weights /= weights.sum()
    mueff = 1.0 / (weights ** 2).sum()

    # Step-size and covariance adaptation
    sigma = 0.3 * np.mean(BOUNDS[:, 1] - BOUNDS[:, 0])
    cc = (4 + mueff / NDIM) / (NDIM + 4 + 2 * mueff / NDIM)
    cs = (mueff + 2) / (NDIM + mueff + 5)
    c1 = 2 / ((NDIM + 1.3) ** 2 + mueff)
    cmu_ = min(1 - c1, 2 * (mueff - 2 + 1 / mueff) / ((NDIM + 2) ** 2 + mueff))
    damps = 1 + 2 * max(0, np.sqrt((mueff - 1) / (NDIM + 1)) - 1) + cs
    chi_n = np.sqrt(NDIM) * (1 - 1 / (4 * NDIM) + 1 / (21 * NDIM ** 2))

    mean = x0.copy()
    C = np.eye(NDIM)
    pc = np.zeros(NDIM)
    ps = np.zeros(NDIM)

    best_loss = float("inf")
    best_x = x0.copy()
    n_evals = 0

    print(f"\nCMA-ES: dim={NDIM}, pop={lam}, parents={mu}, sigma0={sigma:.2f}")
    print(f"Target evaluations: {n_trials}")

    while n_evals < n_trials:
        # Sample population
        try:
            eigvals, eigvecs = np.linalg.eigh(C)
            eigvals = np.maximum(eigvals, 1e-20)
            sqrtC = eigvecs @ np.diag(np.sqrt(eigvals)) @ eigvecs.T
        except np.linalg.LinAlgError:
            C = np.eye(NDIM)
            sqrtC = np.eye(NDIM)

        pop = np.array([mean + sigma * sqrtC @ np.random.randn(NDIM) for _ in range(lam)])
        # Clamp to bounds
        pop = np.clip(pop, BOUNDS[:, 0], BOUNDS[:, 1])

        # Evaluate
        losses = []
        for i in range(lam):
            loss = evaluate(pop[i])
            losses.append(loss)
            n_evals += 1
            if loss < best_loss:
                best_loss = loss
                best_x = pop[i].copy()
                p = decode_params(best_x)
                if args_cli.mode == "grouped":
                    print(f"  [Eval {n_evals}] NEW BEST loss={loss:.6f} | "
                          f"Kp=[{p['kp_abd']:.2f},{p['kp_flex']:.2f},{p['kp_dip']:.2f},{p['kp_thumb']:.2f}] "
                          f"Kd=[{p['kd_abd']:.3f},{p['kd_flex']:.3f},{p['kd_dip']:.3f},{p['kd_thumb']:.3f}] "
                          f"fric={p['friction']:.4f} eff={p['effort_limit']:.1f} vel={p['velocity_limit']:.1f}")
                else:
                    kp_mean = np.mean(p['kp_per_joint_opt'])
                    kd_mean = np.mean(p['kd_per_joint_opt'])
                    print(f"  [Eval {n_evals}] NEW BEST loss={loss:.6f} | "
                          f"Kp_mean={kp_mean:.2f} Kd_mean={kd_mean:.3f} "
                          f"fric={p['friction']:.4f} eff={p['effort_limit']:.1f} vel={p['velocity_limit']:.1f}")
            if n_evals >= n_trials:
                break

        # Truncate pop to whatever was actually evaluated (partial last gen OK)
        pop_eval = pop[:len(losses)]
        losses = np.array(losses)

        # If we evaluated fewer than mu individuals, we can't update
        if len(losses) < 2:
            break
        idx = np.argsort(losses)
        pop_sorted = pop_eval[idx]
        # Effective parents: min(mu, len(pop))
        mu_eff = min(mu, len(pop_sorted))
        w_eff = weights[:mu_eff]
        w_eff = w_eff / w_eff.sum()

        # Update mean
        old_mean = mean.copy()
        mean = w_eff @ pop_sorted[:mu_eff]

        # Update evolution paths
        invsqrtC = eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T
        mueff_eff = 1.0 / (w_eff ** 2).sum()
        ps = (1 - cs) * ps + np.sqrt(cs * (2 - cs) * mueff_eff) * invsqrtC @ (mean - old_mean) / sigma
        hs = int(np.linalg.norm(ps) / np.sqrt(1 - (1 - cs) ** (2 * n_evals / lam)) < (1.4 + 2 / (NDIM + 1)) * chi_n)
        pc = (1 - cc) * pc + hs * np.sqrt(cc * (2 - cc) * mueff_eff) * (mean - old_mean) / sigma

        # Update covariance
        artmp = (pop_sorted[:mu_eff] - old_mean) / sigma
        C = ((1 - c1 - cmu_) * C
             + c1 * (np.outer(pc, pc) + (1 - hs) * cc * (2 - cc) * C)
             + cmu_ * (artmp.T @ np.diag(w_eff) @ artmp))

        # Update step size
        sigma *= np.exp((cs / damps) * (np.linalg.norm(ps) / chi_n - 1))
        sigma = min(sigma, 10.0)  # cap

        gen = n_evals // lam
        if gen % 5 == 0:
            print(f"  Gen {gen}: evals={n_evals}/{n_trials}, best_loss={best_loss:.6f}, sigma={sigma:.4f}")

    # ── Results ──────────────────────────────────────────────────────
    best_params = decode_params(best_x)
    print(f"\n{'='*60}")
    print(f"  CMA-ES complete: {n_evals} evaluations, best_loss={best_loss:.6f}")
    print(f"{'='*60}")
    for k, v in best_params.items():
        print(f"  {k}: {v}")

    if args_cli.mode == "grouped":
        kp_config, kd_config = expand_grouped_params(
            best_params["kp_abd"], best_params["kp_flex"],
            best_params["kp_dip"], best_params["kp_thumb"],
            best_params["kd_abd"], best_params["kd_flex"],
            best_params["kd_dip"], best_params["kd_thumb"])
        extra_params = best_params
    else:
        kp_config, kd_config = expand_per_joint_with_excluded(
            best_params["kp_per_joint_opt"], best_params["kd_per_joint_opt"])
        extra_params = {"friction": best_params["friction"],
                        "effort_limit": best_params["effort_limit"],
                        "velocity_limit": best_params["velocity_limit"]}

    # Save
    os.makedirs(os.path.dirname(args_cli.output), exist_ok=True)
    output = {
        "stage": "bayesian",
        "method": f"cma_es_{args_cli.mode}",
        "mode": args_cli.mode,
        "timestamp": datetime.now().isoformat(),
        "n_trials": n_evals,
        "best_loss": float(best_loss),
        "params": best_params,
        "n_joints": n_joints,
        "excluded_joints": excluded_config,
        "optimized_joints": optimized_config,
        "Kp": kp_config,
        "Kd": kd_config,
        "friction": best_params["friction"],
        "effort_limit": best_params["effort_limit"],
        "velocity_limit": best_params["velocity_limit"],
        "home_offset_rad": home_offset.tolist(),
        "joint_names": config_joint_names,
        "per_joint": [
            {"name": config_joint_names[j], "Kp": float(kp_config[j]), "Kd": float(kd_config[j]),
             "optimized": j not in excluded_config}
            for j in range(n_joints)
        ],
    }
    with open(args_cli.output, "w") as f:
        json.dump(output, f, indent=2, default=float)
    print(f"\nSaved: {args_cli.output}")

    print(f"\nPer-joint results:")
    print(f"{'Joint':<20} {'Kp':>8} {'Kd':>8}")
    print("-" * 40)
    for j in range(n_joints):
        print(f"{config_joint_names[j]:<20} {kp_config[j]:8.3f} {kd_config[j]:8.4f}")
    print(f"\nfriction={best_params['friction']:.5f}, "
          f"effort_limit={best_params['effort_limit']:.2f}, "
          f"velocity_limit={best_params['velocity_limit']:.2f}")

    os._exit(0)


if __name__ == "__main__":
    main()

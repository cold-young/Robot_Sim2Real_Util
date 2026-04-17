"""
CMA-ES for thumb joints ONLY (config indices 12-15).
Non-thumb joints are fixed at v2 calibrated values.

Usage:
    bash scripts/run_bayesian.sh --real_data ... (this script replaces optimize_bayesian_sim.py)

Note: This is a simplified standalone script to avoid modifying the complex optimizer further.
      Run via run_bayesian.sh but swap the script name, or copy logic into a shell wrapper.
"""
from __future__ import annotations
import argparse, json, os, sys, yaml
import numpy as np
from datetime import datetime

sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Thumb-only CMA-ES")
parser.add_argument("--real_data", type=str, required=True)
parser.add_argument("--v2_json", type=str, default="data/results/bayesian_pd_v2.json",
                    help="v2 PD JSON for non-thumb joints")
parser.add_argument("--config", type=str, default="config/robot_config.yaml")
parser.add_argument("--output", type=str, default="data/results/thumb_pd.json")
parser.add_argument("--n_trials", type=int, default=80)
parser.add_argument("--max_frames", type=int, default=0)
parser.add_argument("--sim_dt", type=float, default=1.0 / 120.0)
parser.add_argument("--control_dt", type=float, default=1.0 / 60.0)

AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.num_envs = 1
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch, h5py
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

THUMB_CONFIG = [12, 13, 14, 15]  # config-order indices

def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)["robot_config"]

def build_joint_mapping(cfg_names, sim_names):
    c2s = [sim_names.index(n) for n in cfg_names]
    s2c = [cfg_names.index(n) for n in sim_names]
    return c2s, s2c

def remap_c2s(data, c2s):
    if data.ndim == 1:
        r = np.zeros_like(data)
        for ci, si in enumerate(c2s): r[si] = data[ci]
        return r
    r = np.zeros_like(data)
    for ci, si in enumerate(c2s): r[:, si] = data[:, ci]
    return r

def load_real(path):
    with h5py.File(path, "r") as f:
        if "mean" in f:
            return f["mean/target_position"][:], f["mean/actual_position"][:]
        return f["trial_0/target_position"][:], f["trial_0/actual_position"][:]

@configclass
class ThumbSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/defaultGroundPlane", spawn=GroundPlaneCfg())
    dome_light = AssetBaseCfg(prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(intensity=1000.0, color=(0.75, 0.75, 0.75)))
    hand: ArticulationCfg = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"{ISAACLAB_ASSETS_PRIME_DIR}/kistar_hand/kistar_hand.usd",
            activate_contact_sensors=False,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True, retain_accelerations=False),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False, solver_position_iteration_count=8, solver_velocity_iteration_count=0),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.5), rot=(0.5, 0.5, -0.5, 0.5), joint_pos={".*": 0.0}),
        actuators={"fingers": ImplicitActuatorCfg(
            joint_names_expr=[".*"], effort_limit_sim=5.0, velocity_limit_sim=4.0,
            stiffness=3.0, damping=0.1, friction=0.01)},
        soft_joint_pos_limit_factor=1.0,
    )

def main():
    robot_cfg = load_config(args_cli.config)
    v2 = json.load(open(args_cli.v2_json))
    real_target, real_actual = load_real(args_cli.real_data)
    n_joints = 16
    device = args_cli.device or "cuda:0"
    sim_dt = args_cli.sim_dt
    spc = max(1, int(args_cli.control_dt / sim_dt))
    max_frames = args_cli.max_frames

    # Home offset
    home_offset = real_actual[:50].mean(axis=0)
    real_actual_c = real_actual - home_offset

    # Setup sim
    sim_cfg = SimulationCfg(dt=sim_dt, render_interval=max(1, int(0.1/sim_dt)),
        physics_material=RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0),
        physx=PhysxCfg(bounce_threshold_velocity=0.2))
    sim = sim_utils.SimulationContext(sim_cfg)
    scene = InteractiveScene(ThumbSceneCfg(num_envs=1, env_spacing=2.0))
    hand = scene["hand"]
    sim.reset(); scene.reset()

    sim_jn = list(hand.joint_names)
    cfg_jn = [j["name"] for j in robot_cfg["joints"]]
    c2s, s2c = build_joint_mapping(cfg_jn, sim_jn)

    target_sim = remap_c2s(real_target, c2s)
    actual_sim = remap_c2s(real_actual_c, c2s)

    # Thumb sim-order indices
    thumb_sim = [c2s[j] for j in THUMB_CONFIG]
    print(f"Thumb config indices: {THUMB_CONFIG}")
    print(f"Thumb sim indices: {thumb_sim}")

    # Fixed v2 values (config order)
    kp_base = list(v2["Kp"])
    kd_base = list(v2["Kd"])
    friction_base = v2["friction"]
    effort_base = v2["effort_limit"]
    vel_base = v2["velocity_limit"]
    # v2 armature
    arm_base = [0.0] * 16
    if "arm_abd" in v2.get("params", {}):
        for i in [0,4,8]: arm_base[i] = v2["params"]["arm_abd"]
        for i in [1,2,5,6,9,10]: arm_base[i] = v2["params"]["arm_flex"]
        for i in [3,7,11,15]: arm_base[i] = v2["params"]["arm_dip"]
        for i in [12,13,14]: arm_base[i] = v2["params"]["arm_thumb"]

    def set_params(kp_thumb4, kd_thumb4, arm_thumb):
        kp = list(kp_base)
        kd = list(kd_base)
        arm = list(arm_base)
        for i, ci in enumerate(THUMB_CONFIG):
            kp[ci] = kp_thumb4[i]
            kd[ci] = kd_thumb4[i]
            arm[ci] = arm_thumb
        kp_s = remap_c2s(np.array(kp), c2s).tolist()
        kd_s = remap_c2s(np.array(kd), c2s).tolist()
        arm_s = remap_c2s(np.array(arm), c2s).tolist()
        hand.write_joint_stiffness_to_sim(torch.tensor([kp_s], dtype=torch.float32, device=device))
        hand.write_joint_damping_to_sim(torch.tensor([kd_s], dtype=torch.float32, device=device))
        hand.write_joint_friction_to_sim(torch.tensor([[friction_base]*16], dtype=torch.float32, device=device))
        hand.write_joint_effort_limit_to_sim(torch.tensor([[effort_base]*16], dtype=torch.float32, device=device))
        try:
            hand.write_joint_armature_to_sim(torch.tensor([arm_s], dtype=torch.float32, device=device))
        except Exception:
            pass

    def run_eval():
        n_total = target_sim.shape[0] if max_frames == 0 else min(max_frames, target_sim.shape[0])
        result = np.zeros((n_total, 16))
        init = torch.tensor(target_sim[0].reshape(1,-1), dtype=torch.float32, device=device)
        hand.write_joint_state_to_sim(init, torch.zeros_like(init))
        for _ in range(10):
            hand.set_joint_position_target(init); scene.write_data_to_sim(); sim.step(); scene.update(sim_dt)
        for fi in range(n_total):
            tgt = torch.tensor(target_sim[fi].reshape(1,-1), dtype=torch.float32, device=device)
            hand.set_joint_position_target(tgt)
            for _ in range(spc): scene.write_data_to_sim(); sim.step(); scene.update(sim_dt)
            hand.update(sim_dt)
            result[fi] = hand.data.joint_pos[0].cpu().numpy()
        return result

    def compute_thumb_loss(sim_result):
        n = min(len(actual_sim), len(sim_result))
        total = 0.0
        for si in thumb_sim:
            diff = actual_sim[:n, si] - sim_result[:n, si]
            pos_rmse = float(np.sqrt(np.mean(diff**2)))
            rv = np.diff(actual_sim[:n, si]); sv = np.diff(sim_result[:n, si])
            vel_rmse = float(np.sqrt(np.mean((rv-sv)**2)))
            total += pos_rmse + 0.1 * vel_rmse
        return total / len(thumb_sim)

    # CMA-ES: 4 Kp + 4 Kd + 1 armature = 9-dim
    # Thumb j0,j2: flexion (Kp [1.5,12], Kd [0.05,1.0])
    # Thumb j1: opposition (Kp [0.5,15], Kd [0.05,1.5]) — wider range
    # Thumb j3: DIP (Kp [5,30], Kd [0.01,2.0])
    BOUNDS = np.array([
        [1.5, 12.0], [0.5, 15.0], [1.5, 12.0], [5.0, 30.0],  # Kp
        [0.05, 1.0], [0.05, 1.5], [0.05, 1.0], [0.01, 2.0],   # Kd
        [0.0, 0.05],                                             # armature
    ])
    NDIM = 9
    x0 = np.array([3.0, 3.0, 3.0, 10.0, 0.1, 0.1, 0.1, 0.5, 0.01])

    print(f"\nThumb CMA-ES: NDIM={NDIM}, {args_cli.n_trials} trials")

    # CMA-ES
    lam = max(8, 4 + int(3 * np.log(NDIM)))
    mu = lam // 2
    weights = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1)); weights /= weights.sum()
    mueff = 1.0 / (weights**2).sum()
    sigma = 0.3 * np.mean(BOUNDS[:,1] - BOUNDS[:,0])
    cc = (4 + mueff/NDIM) / (NDIM + 4 + 2*mueff/NDIM)
    cs = (mueff + 2) / (NDIM + mueff + 5)
    c1 = 2 / ((NDIM+1.3)**2 + mueff)
    cmu_ = min(1 - c1, 2*(mueff - 2 + 1/mueff)/((NDIM+2)**2 + mueff))
    damps = 1 + 2*max(0, np.sqrt((mueff-1)/(NDIM+1)) - 1) + cs
    chi_n = np.sqrt(NDIM)*(1 - 1/(4*NDIM) + 1/(21*NDIM**2))

    mean = x0.copy(); C = np.eye(NDIM); pc = np.zeros(NDIM); ps = np.zeros(NDIM)
    best_loss = float("inf"); best_x = x0.copy(); n_evals = 0

    while n_evals < args_cli.n_trials:
        try:
            eigvals, eigvecs = np.linalg.eigh(C)
            eigvals = np.maximum(eigvals, 1e-20)
            sqrtC = eigvecs @ np.diag(np.sqrt(eigvals)) @ eigvecs.T
        except:
            C = np.eye(NDIM); sqrtC = np.eye(NDIM)

        pop = np.clip(np.array([mean + sigma * sqrtC @ np.random.randn(NDIM) for _ in range(lam)]),
                       BOUNDS[:,0], BOUNDS[:,1])
        losses = []
        for i in range(lam):
            x = pop[i]
            set_params(x[0:4].tolist(), x[4:8].tolist(), x[8])
            sr = run_eval()
            loss = compute_thumb_loss(sr)
            losses.append(loss); n_evals += 1
            if loss < best_loss:
                best_loss = loss; best_x = x.copy()
                print(f"  [Eval {n_evals}] NEW BEST loss={loss:.6f} | "
                      f"Kp=[{x[0]:.2f},{x[1]:.2f},{x[2]:.2f},{x[3]:.2f}] "
                      f"Kd=[{x[4]:.3f},{x[5]:.3f},{x[6]:.3f},{x[7]:.3f}] arm={x[8]:.4f}")
            if n_evals >= args_cli.n_trials: break

        losses = np.array(losses[:len(pop)])
        if len(losses) < 2: break
        idx = np.argsort(losses); pop_sorted = pop[idx]
        mu_eff_local = min(mu, len(pop_sorted))
        w_eff = weights[:mu_eff_local]; w_eff = w_eff / w_eff.sum()
        old_mean = mean.copy()
        mean = w_eff @ pop_sorted[:mu_eff_local]
        invsqrtC = eigvecs @ np.diag(1.0/np.sqrt(eigvals)) @ eigvecs.T
        mueff_eff = 1.0 / (w_eff**2).sum()
        ps = (1-cs)*ps + np.sqrt(cs*(2-cs)*mueff_eff) * invsqrtC @ (mean - old_mean) / sigma
        hs = int(np.linalg.norm(ps) / np.sqrt(1-(1-cs)**(2*n_evals/lam)) < (1.4+2/(NDIM+1))*chi_n)
        pc = (1-cc)*pc + hs*np.sqrt(cc*(2-cc)*mueff_eff) * (mean - old_mean) / sigma
        artmp = (pop_sorted[:mu_eff_local] - old_mean) / sigma
        C = (1-c1-cmu_)*C + c1*(np.outer(pc,pc) + (1-hs)*cc*(2-cc)*C) + cmu_*(artmp.T @ np.diag(w_eff) @ artmp)
        sigma = min(sigma * np.exp((cs/damps)*(np.linalg.norm(ps)/chi_n - 1)), 10.0)
        gen = n_evals // lam
        if gen % 5 == 0:
            print(f"  Gen {gen}: evals={n_evals}/{args_cli.n_trials}, best={best_loss:.6f}, sigma={sigma:.4f}")

    # Results
    x = best_x
    thumb_kp = x[0:4].tolist()
    thumb_kd = x[4:8].tolist()
    thumb_arm = float(x[8])

    # Merge with v2
    kp_full = list(kp_base)
    kd_full = list(kd_base)
    arm_full = list(arm_base)
    for i, ci in enumerate(THUMB_CONFIG):
        kp_full[ci] = thumb_kp[i]
        kd_full[ci] = thumb_kd[i]
        arm_full[ci] = thumb_arm

    print(f"\n{'='*60}")
    print(f"  Thumb CMA-ES complete: {n_evals} evals, best_loss={best_loss:.6f}")
    print(f"{'='*60}")
    print(f"Thumb PD: Kp={thumb_kp}, Kd={thumb_kd}, armature={thumb_arm:.4f}")
    print(f"\nFull 16-joint merged:")
    for j in range(16):
        opt = "THUMB" if j in THUMB_CONFIG else "v2"
        print(f"  {cfg_jn[j]:<20} Kp={kp_full[j]:8.3f}  Kd={kd_full[j]:8.4f}  arm={arm_full[j]:.4f}  [{opt}]")

    os.makedirs(os.path.dirname(args_cli.output), exist_ok=True)
    out = {
        "stage": "thumb_only",
        "method": "cma_es_thumb",
        "timestamp": datetime.now().isoformat(),
        "n_trials": n_evals,
        "best_loss": float(best_loss),
        "thumb_Kp": thumb_kp, "thumb_Kd": thumb_kd, "thumb_armature": thumb_arm,
        "n_joints": 16,
        "Kp": kp_full, "Kd": kd_full,
        "armature": arm_full,
        "friction": friction_base, "effort_limit": effort_base, "velocity_limit": vel_base,
        "joint_names": cfg_jn,
        "per_joint": [
            {"name": cfg_jn[j], "Kp": float(kp_full[j]), "Kd": float(kd_full[j]),
             "armature": float(arm_full[j]), "source": "thumb_cmaes" if j in THUMB_CONFIG else "v2"}
            for j in range(16)
        ],
    }
    with open(args_cli.output, "w") as f:
        json.dump(out, f, indent=2, default=float)
    print(f"\nSaved: {args_cli.output}")
    os._exit(0)

if __name__ == "__main__":
    main()

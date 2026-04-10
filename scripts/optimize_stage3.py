"""
Stage 3 Optimizer: CMA-ES Multi-Joint Simultaneous Optimization.

Optimizes all joint PD gains simultaneously using multi-joint coordinated
motion data (Trajectory C), starting from Stage 2 results.

Objective:
  L(theta) = sum_t sum_i ||q_real_i(t) - q_sim_i(t; theta)||^2
           + lambda_vel * sum_t sum_i ||qdot_real_i(t) - qdot_sim_i(t; theta)||^2

Usage:
    python scripts/optimize_stage3.py \
        --real_data data/real/trajectory_c_multi_real.hdf5 \
        --trajectory data/trajectories/trajectory_c_multi.hdf5 \
        --stage2_result data/results/stage2_pd.json \
        --output data/results/stage3_pd.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import yaml
import numpy as np
import h5py
from pathlib import Path
from datetime import datetime


def load_config(config_path: str) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)["robot_config"]


def load_real_data(hdf5_path: str) -> dict:
    with h5py.File(hdf5_path, "r") as f:
        if "mean" in f:
            target = f["mean/target_position"][:]
            actual = f["mean/actual_position"][:]
        elif "trial_0" in f:
            target = f["trial_0/target_position"][:]
            actual = f["trial_0/actual_position"][:]
        else:
            target = f["target_position"][:]
            actual = f["actual_position"][:]
    return {"target": target, "actual": actual}


def load_stage2_result(json_path: str) -> dict:
    with open(json_path) as f:
        return json.load(f)


def simulate_multi_joint(
    target: np.ndarray,
    kp_all: np.ndarray,
    kd_all: np.ndarray,
    rate_hz: float,
) -> np.ndarray:
    """
    Simulate multi-joint PD response (offline approximation).
    Per-joint independent 2nd order system.

    For actual calibration, this should be replaced with Isaac Sim calls.
    """
    dt = 1.0 / rate_hz
    n_frames, n_joints = target.shape

    result = np.zeros_like(target)
    q = np.zeros(n_joints)
    q_dot = np.zeros(n_joints)

    for i in range(n_frames):
        error = target[i] - q
        torque = kp_all * error - kd_all * q_dot
        q_dot += torque * dt
        q += q_dot * dt
        result[i] = q.copy()

    return result


def objective_function(
    params: np.ndarray,
    real_data: dict,
    rate_hz: float,
    lambda_vel: float = 0.1,
) -> float:
    """
    CMA-ES objective: position MSE + velocity MSE.
    params: [Kp_0, Kd_0, Kp_1, Kd_1, ..., Kp_N, Kd_N]
    """
    n_joints = len(params) // 2
    kp_all = params[0::2]
    kd_all = params[1::2]

    # Reject negative gains
    if np.any(kp_all <= 0) or np.any(kd_all <= 0):
        return 1e10

    target = real_data["target"]
    real_actual = real_data["actual"]

    sim_actual = simulate_multi_joint(target, kp_all, kd_all, rate_hz)

    min_len = min(len(real_actual), len(sim_actual))

    # Position MSE
    pos_diff = real_actual[:min_len] - sim_actual[:min_len]
    pos_loss = float(np.mean(pos_diff ** 2))

    # Velocity MSE
    real_vel = np.diff(real_actual[:min_len], axis=0)
    sim_vel = np.diff(sim_actual[:min_len], axis=0)
    vel_loss = float(np.mean((real_vel - sim_vel) ** 2))

    return pos_loss + lambda_vel * vel_loss


def run_cma_es(
    real_data: dict,
    robot_cfg: dict,
    init_kp: list[float],
    init_kd: list[float],
    max_iter: int = 200,
    sigma0: float = 0.3,
    lambda_vel: float = 0.1,
) -> dict:
    """
    Run CMA-ES optimization for all joints simultaneously.
    """
    try:
        import cma
    except ImportError:
        print("[ERROR] pycma not installed. Install with: pip install cma")
        print("Falling back to scipy.optimize.differential_evolution...")
        return _fallback_scipy(real_data, robot_cfg, init_kp, init_kd, max_iter, lambda_vel)

    n_joints = robot_cfg["n_joints"]
    rate_hz = robot_cfg.get("recording_rate_hz", 100)

    # Build initial guess: [Kp_0, Kd_0, Kp_1, Kd_1, ...]
    x0 = []
    bounds_lower = []
    bounds_upper = []
    for i in range(n_joints):
        x0.extend([init_kp[i], init_kd[i]])
        jcfg = robot_cfg["joints"][i]
        bounds_lower.extend([jcfg["Kp_search_range"][0], jcfg["Kd_search_range"][0]])
        bounds_upper.extend([jcfg["Kp_search_range"][1], jcfg["Kd_search_range"][1]])

    print(f"\nCMA-ES Optimization")
    print(f"  Dimensions: {len(x0)} (2 x {n_joints} joints)")
    print(f"  sigma0: {sigma0}")
    print(f"  max_iter: {max_iter}")
    print(f"  lambda_vel: {lambda_vel}")

    def obj(params):
        return objective_function(params, real_data, rate_hz, lambda_vel)

    # Run CMA-ES
    opts = {
        "bounds": [bounds_lower, bounds_upper],
        "maxiter": max_iter,
        "verbose": 1,
        "verb_disp": 50,
    }

    es = cma.CMAEvolutionStrategy(x0, sigma0, opts)
    loss_history = []

    while not es.stop():
        solutions = es.ask()
        fitness = [obj(s) for s in solutions]
        es.tell(solutions, fitness)
        es.disp()
        loss_history.append(es.result.fbest)

    best_params = es.result.xbest
    best_loss = es.result.fbest

    final_kp = list(best_params[0::2])
    final_kd = list(best_params[1::2])

    print(f"\nCMA-ES Results:")
    print(f"  Best loss: {best_loss:.6f}")
    print(f"  Iterations: {es.result.iterations}")
    print(f"  Evaluations: {es.result.evaluations}")

    return {
        "final_Kp": [float(k) for k in final_kp],
        "final_Kd": [float(k) for k in final_kd],
        "best_loss": float(best_loss),
        "iterations": int(es.result.iterations),
        "evaluations": int(es.result.evaluations),
        "loss_history": [float(l) for l in loss_history],
    }


def _fallback_scipy(
    real_data: dict,
    robot_cfg: dict,
    init_kp: list[float],
    init_kd: list[float],
    max_iter: int,
    lambda_vel: float,
) -> dict:
    """Fallback optimizer using scipy differential_evolution."""
    from scipy.optimize import differential_evolution

    n_joints = robot_cfg["n_joints"]
    rate_hz = robot_cfg.get("recording_rate_hz", 100)

    bounds = []
    for i in range(n_joints):
        jcfg = robot_cfg["joints"][i]
        bounds.append(tuple(jcfg["Kp_search_range"]))
        bounds.append(tuple(jcfg["Kd_search_range"]))

    loss_history = []

    def obj(params):
        loss = objective_function(params, real_data, rate_hz, lambda_vel)
        loss_history.append(loss)
        return loss

    x0 = []
    for i in range(n_joints):
        x0.extend([init_kp[i], init_kd[i]])

    print(f"\nScipy Differential Evolution (fallback)")
    print(f"  Dimensions: {len(x0)}")

    result = differential_evolution(
        obj, bounds, x0=np.array(x0),
        maxiter=max_iter, tol=1e-6,
        seed=42, disp=True,
    )

    final_kp = list(result.x[0::2])
    final_kd = list(result.x[1::2])

    return {
        "final_Kp": [float(k) for k in final_kp],
        "final_Kd": [float(k) for k in final_kd],
        "best_loss": float(result.fun),
        "iterations": int(result.nit),
        "evaluations": int(result.nfev),
        "loss_history": [float(l) for l in loss_history[:max_iter]],
    }


def plot_convergence(loss_history: list[float], save_dir: str):
    """Plot optimization convergence curve."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    os.makedirs(save_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.semilogy(loss_history, "b-", linewidth=1)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Best Loss (log scale)")
    ax.set_title("Stage 3: CMA-ES Convergence")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    save_path = os.path.join(save_dir, "stage3_convergence.png")
    plt.savefig(save_path, dpi=150)
    print(f"Plot saved: {save_path}")
    plt.close()


def plot_pd_comparison(init_kp, init_kd, final_kp, final_kd, joint_names, save_dir):
    """Plot PD gain comparison: Stage 2 vs Stage 3."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    os.makedirs(save_dir, exist_ok=True)
    n = len(joint_names)
    x = np.arange(n)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8))
    fig.suptitle("PD Gain Comparison: Stage 2 (init) vs Stage 3 (final)", fontsize=13)

    ax1.bar(x - 0.2, init_kp, 0.4, label="Stage 2 (init)", alpha=0.7)
    ax1.bar(x + 0.2, final_kp, 0.4, label="Stage 3 (final)", alpha=0.7)
    ax1.set_ylabel("Kp (Stiffness)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([n.replace("_joint_", "_j") for n in joint_names], rotation=45, fontsize=8)
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.bar(x - 0.2, init_kd, 0.4, label="Stage 2 (init)", alpha=0.7)
    ax2.bar(x + 0.2, final_kd, 0.4, label="Stage 3 (final)", alpha=0.7)
    ax2.set_ylabel("Kd (Damping)")
    ax2.set_xticks(x)
    ax2.set_xticklabels([n.replace("_joint_", "_j") for n in joint_names], rotation=45, fontsize=8)
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(save_dir, "stage3_pd_comparison.png")
    plt.savefig(save_path, dpi=150)
    print(f"Plot saved: {save_path}")
    plt.close()


def save_results(filepath: str, opt_result: dict, robot_cfg: dict, init_kp, init_kd):
    os.makedirs(os.path.dirname(filepath), exist_ok=True)

    output = {
        "stage": 3,
        "method": "cma_es",
        "timestamp": datetime.now().isoformat(),
        "n_joints": robot_cfg["n_joints"],
        "Kp": opt_result["final_Kp"],
        "Kd": opt_result["final_Kd"],
        "best_loss": opt_result["best_loss"],
        "iterations": opt_result["iterations"],
        "evaluations": opt_result["evaluations"],
        "init_Kp": [float(k) for k in init_kp],
        "init_Kd": [float(k) for k in init_kd],
        "loss_history": opt_result["loss_history"],
    }

    with open(filepath, "w") as f:
        json.dump(output, f, indent=2)

    print(f"\nSaved: {filepath}")
    print(f"\nStage 3 Final PD Gains:")
    print(f"{'Joint':<20} {'Kp_s2':>8} {'Kp_s3':>8} {'Kd_s2':>8} {'Kd_s3':>8}")
    print("-" * 60)
    joint_names = [j["name"] for j in robot_cfg["joints"]]
    for i in range(robot_cfg["n_joints"]):
        print(f"{joint_names[i]:<20} {init_kp[i]:8.3f} {opt_result['final_Kp'][i]:8.3f} "
              f"{init_kd[i]:8.4f} {opt_result['final_Kd'][i]:8.4f}")


def main():
    parser = argparse.ArgumentParser(description="Stage 3: CMA-ES Multi-Joint Optimizer")
    parser.add_argument("--real_data", type=str, required=True)
    parser.add_argument("--trajectory", type=str, required=True)
    parser.add_argument("--stage2_result", type=str, required=True)
    parser.add_argument("--config", type=str, default="config/robot_config.yaml")
    parser.add_argument("--output", type=str, default="data/results/stage3_pd.json")
    parser.add_argument("--max_iter", type=int, default=200)
    parser.add_argument("--sigma0", type=float, default=0.3)
    parser.add_argument("--lambda_vel", type=float, default=0.1)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()

    robot_cfg = load_config(args.config)
    real_data = load_real_data(args.real_data)
    stage2 = load_stage2_result(args.stage2_result)

    init_kp = stage2["Kp"]
    init_kd = stage2["Kd"]

    print(f"Real data: {real_data['target'].shape}")
    print(f"Stage 2 Kp: {init_kp}")
    print(f"Stage 2 Kd: {init_kd}")

    opt_result = run_cma_es(
        real_data, robot_cfg, init_kp, init_kd,
        args.max_iter, args.sigma0, args.lambda_vel,
    )

    joint_names = [j["name"] for j in robot_cfg["joints"]]
    save_results(args.output, opt_result, robot_cfg, init_kp, init_kd)

    if args.plot:
        plot_convergence(opt_result["loss_history"], "data/results")
        plot_pd_comparison(init_kp, init_kd, opt_result["final_Kp"], opt_result["final_Kd"],
                          joint_names, "data/results")


if __name__ == "__main__":
    main()

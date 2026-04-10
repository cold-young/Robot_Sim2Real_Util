"""
Stage 2 Optimizer: Sine Sweep Nelder-Mead.

Refines per-joint PD gains from Stage 1 using frequency response matching
on sinusoidal sweep data (Trajectory B).

For each joint, minimizes:
  L_freq = sum_f [ alpha * (gain_ratio_f - 1)^2 + beta * phase_lag_f^2 ]

Usage:
    python scripts/optimize_stage2.py \
        --real_data data/real/trajectory_b_sine_real.hdf5 \
        --trajectory data/trajectories/trajectory_b_sine.hdf5 \
        --stage1_result data/results/stage1_pd.json \
        --output data/results/stage2_pd.json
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
from scipy.optimize import minimize
from scipy.signal import hilbert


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


def load_stage1_result(json_path: str) -> dict:
    with open(json_path) as f:
        return json.load(f)


def extract_sine_segments(
    trajectory: np.ndarray,
    joint_idx: int,
    rate_hz: float,
    frequencies: list[float],
    metadata_json: str | None = None,
) -> list[dict]:
    """
    Extract sinusoidal segments for a specific joint.
    Detects sine regions by looking for oscillating patterns.
    """
    joint_traj = trajectory[:, joint_idx]
    n_frames = len(joint_traj)

    segments = []
    # Simple approach: find regions where the joint is oscillating
    # (not at home position for extended periods)
    home = joint_traj[0]
    threshold = 0.005  # 5mm rad threshold

    in_sine = False
    start = 0
    for i in range(1, n_frames):
        deviation = abs(joint_traj[i] - home)
        if not in_sine and deviation > threshold:
            start = i
            in_sine = True
        elif in_sine and deviation < threshold:
            # Check if this is a rest period (sustained near-home)
            rest_check = min(i + int(rate_hz * 0.5), n_frames)
            if all(abs(joint_traj[j] - home) < threshold for j in range(i, rest_check)):
                if i - start > int(rate_hz * 0.5):  # At least 0.5s
                    segments.append({"start": start, "end": i})
                in_sine = False

    if in_sine and n_frames - start > int(rate_hz * 0.5):
        segments.append({"start": start, "end": n_frames})

    return segments


def compute_freq_response(
    target_seg: np.ndarray,
    actual_seg: np.ndarray,
    rate_hz: float,
    expected_freq: float,
) -> tuple[float, float]:
    """
    Compute gain ratio and phase lag for a sinusoidal segment.

    Returns:
        gain_ratio: amplitude_actual / amplitude_target
        phase_lag: phase difference in radians
    """
    n = len(target_seg)
    if n < 10:
        return 1.0, 0.0

    # Remove DC offset
    target_ac = target_seg - target_seg.mean()
    actual_ac = actual_seg - actual_seg.mean()

    # Amplitude via RMS
    target_amp = np.sqrt(2) * np.std(target_ac)
    actual_amp = np.sqrt(2) * np.std(actual_ac)

    if target_amp < 1e-6:
        return 1.0, 0.0

    gain_ratio = actual_amp / target_amp

    # Phase lag via cross-correlation
    t = np.arange(n) / rate_hz
    # Use FFT-based cross-correlation for the expected frequency
    fft_target = np.fft.fft(target_ac)
    fft_actual = np.fft.fft(actual_ac)
    freqs = np.fft.fftfreq(n, 1.0 / rate_hz)

    # Find the bin closest to expected frequency
    freq_idx = np.argmin(np.abs(freqs[:n // 2] - expected_freq))

    if abs(fft_target[freq_idx]) < 1e-10:
        return gain_ratio, 0.0

    # Phase difference at the dominant frequency
    phase_target = np.angle(fft_target[freq_idx])
    phase_actual = np.angle(fft_actual[freq_idx])
    phase_lag = phase_actual - phase_target

    # Wrap to [-pi, pi]
    phase_lag = (phase_lag + np.pi) % (2 * np.pi) - np.pi

    return float(gain_ratio), float(phase_lag)


def simulate_sine_response(
    target: np.ndarray,
    kp: float,
    kd: float,
    joint_idx: int,
    rate_hz: float,
) -> np.ndarray:
    """
    Approximate PD sine response (offline mode).
    Simple 2nd order system: m*q_ddot + kd*q_dot + kp*(q - target) = 0
    """
    dt = 1.0 / rate_hz
    n_frames = target.shape[0]
    n_joints = target.shape[1]

    result = np.zeros_like(target)
    q = np.zeros(n_joints)
    q_dot = np.zeros(n_joints)

    for i in range(n_frames):
        error = target[i] - q
        torque = kp * error - kd * q_dot
        q_dot += torque * dt
        q += q_dot * dt
        result[i] = q.copy()

    return result


def optimize_joint_stage2(
    joint_idx: int,
    joint_name: str,
    real_data: dict,
    robot_cfg: dict,
    init_kp: float,
    init_kd: float,
    frequencies: list[float],
    alpha: float = 1.0,
    beta: float = 0.5,
) -> dict:
    """
    Optimize (Kp, Kd) for a single joint using Nelder-Mead
    on frequency response matching.
    """
    joint_cfg = robot_cfg["joints"][joint_idx]
    kp_min, kp_max = joint_cfg["Kp_search_range"]
    kd_min, kd_max = joint_cfg["Kd_search_range"]
    rate_hz = robot_cfg.get("recording_rate_hz", 100)

    real_target = real_data["target"]
    real_actual = real_data["actual"]

    # Extract sine segments for this joint
    segments = extract_sine_segments(real_target, joint_idx, rate_hz, frequencies)

    # Assign frequencies to segments (approximate matching)
    freq_segments = []
    for si, seg in enumerate(segments):
        if si < len(frequencies):
            freq_segments.append((frequencies[si % len(frequencies)], seg))

    print(f"\n[Joint {joint_idx}: {joint_name}]")
    print(f"  Init: Kp={init_kp:.3f}, Kd={init_kd:.4f}")
    print(f"  Found {len(freq_segments)} sine segments")

    # Compute real frequency response
    real_freq_response = []
    for freq, seg in freq_segments:
        r_target = real_target[seg["start"]:seg["end"], joint_idx]
        r_actual = real_actual[seg["start"]:seg["end"], joint_idx]
        gain, phase = compute_freq_response(r_target, r_actual, rate_hz, freq)
        real_freq_response.append({"freq": freq, "gain": gain, "phase": phase})
        print(f"  Real @ {freq:.2f}Hz: gain={gain:.3f}, phase={np.degrees(phase):.1f}deg")

    eval_count = [0]

    def objective(params):
        kp, kd = params
        if kp < kp_min or kp > kp_max or kd < kd_min or kd > kd_max:
            return 1e6

        # Simulate with these PD gains
        sim_actual = simulate_sine_response(real_target, kp, kd, joint_idx, rate_hz)

        total_loss = 0.0
        for fi, (freq, seg) in enumerate(freq_segments):
            s_target = real_target[seg["start"]:seg["end"], joint_idx]
            s_actual = sim_actual[seg["start"]:seg["end"], joint_idx]
            sim_gain, sim_phase = compute_freq_response(s_target, s_actual, rate_hz, freq)

            real_gain = real_freq_response[fi]["gain"]
            real_phase = real_freq_response[fi]["phase"]

            gain_err = (sim_gain / real_gain - 1) ** 2 if real_gain > 0.01 else 0
            phase_err = (sim_phase - real_phase) ** 2

            # Higher weight for higher frequencies
            freq_weight = 1.0 + freq / max(frequencies)
            total_loss += freq_weight * (alpha * gain_err + beta * phase_err)

        eval_count[0] += 1
        return total_loss

    x0 = [init_kp, init_kd]
    result = minimize(
        objective, x0, method="Nelder-Mead",
        options={"maxiter": 500, "xatol": 0.01, "fatol": 1e-6},
    )

    refined_kp, refined_kd = result.x
    refined_kp = float(np.clip(refined_kp, kp_min, kp_max))
    refined_kd = float(np.clip(refined_kd, kd_min, kd_max))

    # Compute final frequency response with refined PD
    sim_final = simulate_sine_response(real_target, refined_kp, refined_kd, joint_idx, rate_hz)
    sim_freq_response = []
    for freq, seg in freq_segments:
        s_target = real_target[seg["start"]:seg["end"], joint_idx]
        s_actual = sim_final[seg["start"]:seg["end"], joint_idx]
        gain, phase = compute_freq_response(s_target, s_actual, rate_hz, freq)
        sim_freq_response.append({"freq": freq, "gain": gain, "phase": phase})

    print(f"  Refined: Kp={refined_kp:.3f}, Kd={refined_kd:.4f} (loss={result.fun:.6f}, evals={eval_count[0]})")

    return {
        "joint_idx": joint_idx,
        "joint_name": joint_name,
        "init_Kp": float(init_kp),
        "init_Kd": float(init_kd),
        "refined_Kp": refined_kp,
        "refined_Kd": refined_kd,
        "final_loss": float(result.fun),
        "n_evals": eval_count[0],
        "real_freq_response": real_freq_response,
        "sim_freq_response": sim_freq_response,
    }


def plot_bode(results: list[dict], save_dir: str):
    """Generate Bode-style plots comparing real vs sim frequency response."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[WARNING] matplotlib not available, skipping plots")
        return

    os.makedirs(save_dir, exist_ok=True)
    n_joints = len(results)

    fig, axes = plt.subplots(n_joints, 2, figsize=(14, 3 * n_joints))
    if n_joints == 1:
        axes = axes.reshape(1, -1)
    fig.suptitle("Stage 2: Frequency Response — Real vs Sim", fontsize=14)

    for idx, r in enumerate(results):
        if not r.get("real_freq_response"):
            continue

        freqs = [fr["freq"] for fr in r["real_freq_response"]]
        real_gains = [fr["gain"] for fr in r["real_freq_response"]]
        real_phases = [np.degrees(fr["phase"]) for fr in r["real_freq_response"]]

        sim_gains = [fr["gain"] for fr in r.get("sim_freq_response", r["real_freq_response"])]
        sim_phases = [np.degrees(fr["phase"]) for fr in r.get("sim_freq_response", r["real_freq_response"])]

        # Gain plot
        ax_gain = axes[idx, 0]
        ax_gain.semilogx(freqs, real_gains, "b-o", label="Real", markersize=4)
        ax_gain.semilogx(freqs, sim_gains, "r--s", label="Sim", markersize=4)
        ax_gain.axhline(1.0, color="gray", linestyle=":", alpha=0.5)
        ax_gain.set_ylabel("Gain Ratio")
        ax_gain.set_title(f"{r['joint_name']} — Gain", fontsize=9)
        ax_gain.legend(fontsize=7)
        ax_gain.grid(True, alpha=0.3)

        # Phase plot
        ax_phase = axes[idx, 1]
        ax_phase.semilogx(freqs, real_phases, "b-o", label="Real", markersize=4)
        ax_phase.semilogx(freqs, sim_phases, "r--s", label="Sim", markersize=4)
        ax_phase.axhline(0, color="gray", linestyle=":", alpha=0.5)
        ax_phase.set_ylabel("Phase (deg)")
        ax_phase.set_title(f"{r['joint_name']} — Phase", fontsize=9)
        ax_phase.legend(fontsize=7)
        ax_phase.grid(True, alpha=0.3)

    axes[-1, 0].set_xlabel("Frequency (Hz)")
    axes[-1, 1].set_xlabel("Frequency (Hz)")
    plt.tight_layout()

    save_path = os.path.join(save_dir, "stage2_bode_plot.png")
    plt.savefig(save_path, dpi=150)
    print(f"Plot saved: {save_path}")
    plt.close()


def save_results(filepath: str, results: list[dict], robot_cfg: dict):
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    output = {
        "stage": 2,
        "method": "nelder_mead_freq_response",
        "timestamp": datetime.now().isoformat(),
        "n_joints": robot_cfg["n_joints"],
        "Kp": [r["refined_Kp"] for r in results],
        "Kd": [r["refined_Kd"] for r in results],
        "per_joint": results,
    }
    with open(filepath, "w") as f:
        json.dump(output, f, indent=2)

    print(f"\nSaved: {filepath}")
    print("\nStage 2 Results Summary:")
    print(f"{'Joint':<20} {'Kp_init':>8} {'Kp_ref':>8} {'Kd_init':>8} {'Kd_ref':>8} {'Loss':>10}")
    print("-" * 70)
    for r in results:
        print(f"{r['joint_name']:<20} {r['init_Kp']:8.3f} {r['refined_Kp']:8.3f} "
              f"{r['init_Kd']:8.4f} {r['refined_Kd']:8.4f} {r['final_loss']:10.6f}")


def main():
    parser = argparse.ArgumentParser(description="Stage 2: Sine Sweep Nelder-Mead")
    parser.add_argument("--real_data", type=str, required=True)
    parser.add_argument("--trajectory", type=str, required=True)
    parser.add_argument("--stage1_result", type=str, required=True)
    parser.add_argument("--config", type=str, default="config/robot_config.yaml")
    parser.add_argument("--output", type=str, default="data/results/stage2_pd.json")
    parser.add_argument("--joints", type=int, nargs="*", default=None)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()

    robot_cfg = load_config(args.config)
    real_data = load_real_data(args.real_data)
    stage1 = load_stage1_result(args.stage1_result)
    frequencies = robot_cfg["trajectory_params"]["sine_frequencies_hz"]

    print(f"Real data: {real_data['target'].shape}")
    print(f"Stage 1 Kp: {stage1['Kp']}")
    print(f"Stage 1 Kd: {stage1['Kd']}")
    print(f"Frequencies: {frequencies}")

    joint_indices = args.joints if args.joints else list(range(robot_cfg["n_joints"]))

    results = []
    for ji in joint_indices:
        joint_name = robot_cfg["joints"][ji]["name"]
        result = optimize_joint_stage2(
            ji, joint_name, real_data, robot_cfg,
            stage1["Kp"][ji], stage1["Kd"][ji],
            frequencies,
        )
        results.append(result)

    # Fill defaults for non-optimized joints
    if args.joints and len(results) < robot_cfg["n_joints"]:
        full_results = []
        result_map = {r["joint_idx"]: r for r in results}
        for ji in range(robot_cfg["n_joints"]):
            if ji in result_map:
                full_results.append(result_map[ji])
            else:
                full_results.append({
                    "joint_idx": ji,
                    "joint_name": robot_cfg["joints"][ji]["name"],
                    "init_Kp": stage1["Kp"][ji],
                    "init_Kd": stage1["Kd"][ji],
                    "refined_Kp": stage1["Kp"][ji],
                    "refined_Kd": stage1["Kd"][ji],
                    "final_loss": float("inf"),
                    "n_evals": 0,
                    "real_freq_response": [],
                    "sim_freq_response": [],
                })
        results = full_results

    save_results(args.output, results, robot_cfg)

    if args.plot:
        plot_bode(results, "data/results")


if __name__ == "__main__":
    main()

# PD Gain Calibration for Robotic Hand

A systematic PD gain calibration pipeline that tunes per-joint Kp/Kd parameters in **Isaac Sim** so that simulated joint responses closely match the real **KISTAR Hand** (16-DOF dexterous hand, Prime Lab @ KIST).

## Overview

The default simulation PD gains (Kp=3.0, Kd=0.1) produce trajectories that diverge significantly from the real robot. This project runs a 3-stage optimization pipeline — grid search, frequency-response refinement, and multi-joint evolutionary optimization — to find PD gains that minimize the sim-to-real gap.

**Target quality**: RMSE < 1.5 deg and Pearson correlation > 0.95 per joint.

## Project Structure

```
pd-settings/
├── config/
│   └── robot_config.yaml          # Joint specs, ROM, PD search ranges, UDP params
├── scripts/
│   ├── generate_trajectory.py     # Generate 3 types of test trajectories
│   ├── collect_real_data.py       # Collect data from real robot via UDP
│   ├── collect_sim_data.py        # Run Isaac Sim with specific PD gains
│   ├── optimize_stage1.py         # Stage 1: Grid search (step response)
│   ├── optimize_stage1_sim.py     # Stage 1: Isaac Sim integrated wrapper
│   ├── optimize_stage2.py         # Stage 2: Nelder-Mead (frequency response)
│   ├── optimize_stage3.py         # Stage 3: CMA-ES (multi-joint coupling)
│   ├── generate_report.py         # Validation report & calibrated config
│   ├── test_udp.py                # UDP communication test utility
│   ├── run_sim.sh                 # Shell wrapper for Isaac Sim python env
│   └── run_stage1.sh              # Shell wrapper for Stage 1 in Isaac Sim
├── reference_code/                # Reference configs, C++ UDP client, visualizer
├── data/
│   ├── trajectories/              # Generated HDF5 trajectories + plots
│   ├── real/                      # Collected real robot responses
│   ├── sim/                       # Simulated responses
│   └── results/                   # Optimization outputs (JSON + plots)
├── output/
│   └── report/                    # Final validation reports
└── guide/
    ├── calibration_plan.md        # Detailed calibration methodology
    └── status.md                  # Progress tracker
```

## Prerequisites

- **Isaac Sim** with **Isaac Lab** installed
- Python 3.10+
- Python packages: `numpy`, `h5py`, `scipy`, `matplotlib`, `pyyaml`, `cma`
- Network access to the real KISTAR Hand robot (UDP, `IP:PORT`) for real data collection

## Setup

> **Important:** Several scripts and shell wrappers contain **hardcoded paths** (e.g., Isaac Sim directory, Isaac Lab source paths). You **must** update these to match your local environment before running anything.

Files to check and update:

| File | What to update |
|------|---------------|
| `scripts/run_sim.sh` | `ISAAC_DIR` — path to your Isaac Lab / Isaac Sim workspace |
| `scripts/run_stage1.sh` | `ISAAC_DIR` — same as above |
| `scripts/collect_sim_data.py` | Isaac Lab import paths and USD asset path if different |
| `config/robot_config.yaml` | `robot_ip` / `robot_port` if your robot network differs |

For example, in the shell wrappers, change:
```bash
ISAAC_DIR="/home/chanyoung/isaac_ws/dex_sodering"   # <-- Update this
```

## Pipeline

### 1. Generate Trajectories

Generates three types of calibration trajectories as HDF5 files:

- **Type A (Step)** — Single-joint step inputs to measure rise time, overshoot, settling
- **Type B (Sine Sweep)** — Sinusoidal inputs at 0.25–5.0 Hz to measure frequency response
- **Type C (Multi-Joint)** — Coordinated multi-joint motions to capture coupling effects

```bash
python scripts/generate_trajectory.py --type all --config config/robot_config.yaml --plot
```

### 2. Collect Real Robot Data

Sends each trajectory to the real robot via UDP and records joint responses (3 trials, averaged).

```bash
python scripts/collect_real_data.py \
  --trajectory data/trajectories/trajectory_a_step.hdf5 --repeat 3
```

Repeat for trajectories B and C.

### 3. Stage 1 — Grid Search (Step Response)

Per-joint grid search over Kp/Kd space using step response data. Provides a coarse initial estimate.

```bash
# Standalone (without Isaac Sim):
python scripts/optimize_stage1.py \
  --real_data data/real/trajectory_a_step_real.hdf5 \
  --trajectory data/trajectories/trajectory_a_step.hdf5 \
  --output data/results/stage1_pd.json --plot

# With Isaac Sim integration:
bash scripts/run_stage1.sh \
  --real_data data/real/trajectory_a_step_real.hdf5 \
  --trajectory data/trajectories/trajectory_a_step.hdf5 \
  --output data/results/stage1_pd.json --plot
```

### 4. Stage 2 — Nelder-Mead (Frequency Response)

Refines Stage 1 results using sine sweep data. Matches gain ratio and phase lag per joint.

```bash
python scripts/optimize_stage2.py \
  --real_data data/real/trajectory_b_sine_real.hdf5 \
  --trajectory data/trajectories/trajectory_b_sine.hdf5 \
  --stage1_result data/results/stage1_pd.json \
  --output data/results/stage2_pd.json --plot
```

### 5. Stage 3 — CMA-ES (Multi-Joint)

Simultaneously optimizes all 32 parameters (16 joints x Kp, Kd) using multi-joint trajectory data.

```bash
python scripts/optimize_stage3.py \
  --real_data data/real/trajectory_c_multi_real.hdf5 \
  --trajectory data/trajectories/trajectory_c_multi.hdf5 \
  --stage2_result data/results/stage2_pd.json \
  --output data/results/stage3_pd.json --plot
```

### 6. Validate & Generate Report

Produces overlay plots, error distributions, per-joint metrics, and an auto-generated `calibrated_pd.py`.

```bash
python scripts/generate_report.py \
  --real_data data/real/trajectory_a_step_real.hdf5 \
  --pd_json data/results/stage3_pd.json \
  --output_dir output/report
```

## Simulation Data Collection

To run a single simulation with specific PD gains (e.g., for manual testing):

```bash
# Uniform gains
bash scripts/run_sim.sh --trajectory data/trajectories/trajectory_a_step.hdf5 \
  --kp 5.0 --kd 0.2 --headless

# Per-joint gains from optimization result
bash scripts/run_sim.sh --trajectory data/trajectories/trajectory_a_step.hdf5 \
  --pd_json data/results/stage1_pd.json --headless
```

## Robot Specifications

| Property | Value |
|----------|-------|
| Joints | 16 (4 fingers x 4 DOF) |
| Fingers | Index, Middle, Ring, Thumb |
| DOF per finger | Abduction/Adduction + 3 Flexion |
| Communication | UDP (`IP:PORT`) |
| Control frequency | ~67 Hz (real), 120 Hz physics (sim) |
| Default PD | Kp=3.0, Kd=0.1 |
| Kp search range | [0.5, 20.0] |
| Kd search range | [0.01, 2.0] |

## Testing UDP Connection

Before collecting real data, verify communication with the robot:

```bash
python scripts/test_udp.py
```

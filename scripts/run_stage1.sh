#!/bin/bash
# Run Stage 1 Grid Search optimizer inside Isaac Sim
# Usage: bash scripts/run_stage1.sh [args...]

ISAAC_DIR="/home/chanyoung/isaac_ws/dex_sodering"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

export ISAACLAB_PATH="$ISAAC_DIR"
export PYTHONPATH="${PROJECT_DIR}/scripts:${ISAAC_DIR}/source/isaaclab:${ISAAC_DIR}/source/isaaclab_assets:${ISAAC_DIR}/source/isaaclab_tasks:${PYTHONPATH}"

cd "$PROJECT_DIR"
exec "$ISAAC_DIR/_isaac_sim/python.sh" -u "$SCRIPT_DIR/optimize_stage1_sim.py" "$@"

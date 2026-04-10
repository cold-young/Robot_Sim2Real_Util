#!/bin/bash
# Wrapper to run collect_sim_data.py through Isaac Sim's Python environment
# Usage: ./scripts/run_sim.sh [collect_sim_data.py args...]

ISAAC_DIR="/home/chanyoung/isaac_ws/dex_sodering"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

# Deactivate conda if active
conda deactivate 2>/dev/null || true

# Set up Isaac Lab paths
export ISAACLAB_PATH="$ISAAC_DIR"
export PYTHONPATH="${PROJECT_DIR}/scripts:${ISAAC_DIR}/source/isaaclab:${ISAAC_DIR}/source/isaaclab_assets:${ISAAC_DIR}/source/isaaclab_tasks:${PYTHONPATH}"

# Run through Isaac Sim's python
cd "$PROJECT_DIR"
exec "$ISAAC_DIR/_isaac_sim/python.sh" "$SCRIPT_DIR/collect_sim_data.py" "$@"

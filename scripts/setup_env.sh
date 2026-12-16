#!/usr/bin/env bash
set -euo pipefail

ENV_NAME="${1:-reactive_grasp_wh}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"

source "$(conda info --base)/etc/profile.d/conda.sh"

if ! conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
  echo "[setup] Creating conda environment '${ENV_NAME}' (Python 3.10)..."
  conda create -y -n "${ENV_NAME}" python=3.10 || CONDA_SOLVER=classic conda create -y -n "${ENV_NAME}" python=3.10
fi

conda activate "${ENV_NAME}"
PYTHONNOUSERSITE=1 pip install -r "${REPO_ROOT}/requirements.txt"

echo "[setup] Done. Activate with: conda activate ${ENV_NAME}"

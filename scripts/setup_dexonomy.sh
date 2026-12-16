#!/usr/bin/env bash
# Optional installer for upstream Dexonomy (https://github.com/JYChen18/Dexonomy).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET="${REPO_ROOT}/third_party/dexonomy"

mkdir -p "${REPO_ROOT}/third_party"

if [[ -d "${TARGET}/.git" ]]; then
  echo "[setup_dexonomy] Found existing checkout at ${TARGET}"
else
  echo "[setup_dexonomy] Cloning JYChen18/Dexonomy into ${TARGET}..."
  git clone --depth 1 https://github.com/JYChen18/Dexonomy.git "${TARGET}"
fi

echo "[setup_dexonomy] Installing Dexonomy in editable mode..."
PYTHONNOUSERSITE=1 pip install -e "${TARGET}"

echo ""
echo "[setup_dexonomy] Done!"
echo "Next steps for custom objects:"
echo "  1. Export the standalone HX5-D20 hand MuJoCo XML for Dexonomy:"
echo "       python scripts/convert_dexonomy_grasps.py \\"
echo "         --export-hand-xml third_party/dexonomy/assets/hand/hx5_d20/hx5_d20.xml"
echo "  2. Synthesize grasps with Dexonomy, then convert + generate pregrasp offsets:"
echo "       python scripts/convert_dexonomy_grasps.py \\"
echo "         --input <dexonomy_output.npy_or_dir> \\"
echo "         --mesh <object_mesh.obj> \\"
echo "         --output-dir assets/objects/<my_object>/grasp_predictions"

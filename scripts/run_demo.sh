#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"

OBJECT="${1:-mustard}"
METHOD="${2:-reactive}"
shift $(( $# >= 2 ? 2 : $# ))

python "${REPO_ROOT}/demos/run_arm_hand_demo.py" \
  --object "${OBJECT}" \
  --method "${METHOD}" \
  "$@"

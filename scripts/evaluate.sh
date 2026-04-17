#!/bin/bash
# Evaluate saved predictions and write scoring/scores.json.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export PYTHONPATH="$ROOT:$ROOT/data:$ROOT/eval:${PYTHONPATH:-}"

args=(
  --predictions "${PREDICTIONS:-checkpoints/synthetic_predictions.json}" \
  --output "${SCORES:-scoring/scores.json}" \
  --experiment-name "${EXPERIMENT_NAME:-synthetic_pose_uncertainty_alpha01}"
)

if [ "${APPEND_SCORES:-0}" = "1" ]; then
  args+=(--append)
fi

python3 eval/evaluate.py "${args[@]}"

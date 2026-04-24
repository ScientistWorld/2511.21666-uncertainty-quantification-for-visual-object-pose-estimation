#!/bin/bash
# Evaluate the held-out test slice of saved predictions.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export PYTHONPATH="$ROOT:$ROOT/data:$ROOT/eval:${PYTHONPATH:-}"

args=(
  --predictions "${PREDICTIONS:-checkpoints/synthetic_predictions.json}" \
  --output "${SCORES:-scoring/scores_test.json}" \
  --experiment-name "${EXPERIMENT_NAME:-synthetic_pose_uncertainty_alpha01_hidden}"
)

if [ "${APPEND_SCORES:-0}" = "1" ]; then
  args+=(--append)
fi

if [ -n "${INCLUDE_METHODS:-}" ]; then
  IFS=',' read -r -a methods <<< "${INCLUDE_METHODS}"
  for method in "${methods[@]}"; do
    args+=(--include-method "$method")
  done
fi

python3 eval/test/evaluate.py "${args[@]}"

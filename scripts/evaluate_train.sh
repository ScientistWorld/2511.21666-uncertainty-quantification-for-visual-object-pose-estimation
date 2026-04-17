#!/bin/bash
# Evaluate the visible train slice of saved predictions.
set -euo pipefail
cd /home/user

export PYTHONPATH="/home/user:/home/user/data:/home/user/eval:${PYTHONPATH:-}"

args=(
  --predictions "${PREDICTIONS:-checkpoints/synthetic_predictions.json}" \
  --output "${SCORES:-scoring/scores_train.json}" \
  --experiment-name "${EXPERIMENT_NAME:-synthetic_pose_uncertainty_alpha01}"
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

python3 eval/train/evaluate.py "${args[@]}"

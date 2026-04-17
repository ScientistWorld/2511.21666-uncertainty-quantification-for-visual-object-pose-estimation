#!/bin/bash
# Evaluate saved predictions and write scoring/scores.json.
set -euo pipefail
cd /home/user

export PYTHONPATH="/home/user:/home/user/data:/home/user/eval:${PYTHONPATH:-}"

args=(
  --predictions "${PREDICTIONS:-checkpoints/synthetic_predictions.json}" \
  --output "${SCORES:-scoring/scores.json}" \
  --experiment-name "${EXPERIMENT_NAME:-synthetic_pose_uncertainty_alpha01}"
)

if [ "${APPEND_SCORES:-0}" = "1" ]; then
  args+=(--append)
fi

python3 eval/evaluate.py "${args[@]}"

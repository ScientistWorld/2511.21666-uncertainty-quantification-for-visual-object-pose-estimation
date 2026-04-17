#!/bin/bash
# Evaluate saved predictions and write scoring/scores.json.
set -euo pipefail
cd /home/user

export PYTHONPATH="/home/user:/home/user/data:/home/user/eval:${PYTHONPATH:-}"

python3 eval/evaluate.py \
  --predictions "${PREDICTIONS:-checkpoints/synthetic_predictions.json}" \
  --output "${SCORES:-scoring/scores.json}"

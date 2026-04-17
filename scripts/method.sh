#!/bin/bash
# Run the paper's first-order SLUE method on the synthetic pose benchmark.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export PYTHONPATH="$ROOT:$ROOT/data:$ROOT/method:${PYTHONPATH:-}"

extra_args=()
if [ "${BACKPROJECTION_PRODUCTS:-0}" = "1" ]; then
  extra_args+=(--backprojection-products)
fi
if [ "${RUN_SPLIT:-0}" = "1" ]; then
  extra_args+=(--run-split)
fi

python3 method/run_synthetic.py \
  --output "${PREDICTIONS:-checkpoints/synthetic_predictions.json}" \
  --n-problems "${N_PROBLEMS:-12}" \
  --num-keypoints "${NUM_KEYPOINTS:-8}" \
  --noise-std "${NOISE_STD:-5.0}" \
  --center-noise-std "${CENTER_NOISE_STD:-0.05}" \
  --object-scale "${OBJECT_SCALE:-0.12}" \
  --alpha "${ALPHA:-0.1}" \
  --n-calibration "${N_CALIBRATION:-200}" \
  --calibration-seed "${CALIBRATION_SEED:-1000}" \
  --eval-seed "${EVAL_SEED:-2000}" \
  --tbound "${TBOUND:-4.0}" \
  "${extra_args[@]}"

#!/bin/bash
# Run the fixed-shape spherical S-lemma baseline on the same benchmark.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export PYTHONPATH="$ROOT:$ROOT/data:$ROOT/baseline:${PYTHONPATH:-}"

extra_args=()
if [ "${BACKPROJECTION_PRODUCTS:-0}" = "1" ]; then
  extra_args+=(--backprojection-products)
fi

python3 baseline/run_spherical_synthetic.py \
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
  --method-name "${METHOD_NAME:-spherical_baseline}" \
  "${extra_args[@]}"

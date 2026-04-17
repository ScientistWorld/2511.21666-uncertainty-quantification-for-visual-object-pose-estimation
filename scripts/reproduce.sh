#!/bin/bash
# End-to-end reproduction of the SLUE core claim and relaxation hierarchy.
set -euo pipefail
cd /home/user

echo "=== SLUE full reproduction ==="
bash scripts/download.sh

# Run first-order + split + SOS2 + baseline
export PREDICTIONS="checkpoints/synthetic_predictions.json"
export SCORES="scoring/scores.json"
export N_PROBLEMS="12"
export N_CALIBRATION="200"
export NOISE_STD="5.0"
export OBJECT_SCALE="0.12"
export ALPHA="0.1"
export TBOUND="4.0"
export RUN_SPLIT="1"

bash scripts/method.sh

# Append SOS2 results
python3 method/run_synthetic.py \
  --output "${PREDICTIONS}" \
  --n-problems "${N_PROBLEMS}" \
  --num-keypoints "8" \
  --noise-std "${NOISE_STD}" \
  --center-noise-std "0.05" \
  --object-scale "${OBJECT_SCALE}" \
  --alpha "${ALPHA}" \
  --n-calibration "${N_CALIBRATION}" \
  --calibration-seed "1000" \
  --eval-seed "2000" \
  --tbound "${TBOUND}" \
  --sos2-only \
  --run-sos2

bash scripts/baseline.sh
bash scripts/evaluate.sh
python3 validate.py --compare

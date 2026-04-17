#!/bin/bash
set -euo pipefail
cd /home/user

echo "=== SLUE reproduction: first-order + split + second-order SOS ==="
python3 --version
python3 - <<'PY'
import numpy, scipy, cvxpy, clarabel
print("numpy", numpy.__version__)
print("scipy", scipy.__version__)
print("cvxpy", cvxpy.__version__)
print("clarabel", clarabel.__version__)
PY

export PYTHONPATH="/home/user:/home/user/data:/home/user/method:/home/user/eval:${PYTHONPATH:-}"

# --- Experiment 1: α=0.1, first-order + split + SOS2 ---
export PREDICTIONS="checkpoints/synthetic_predictions.json"
export SCORES="scoring/scores.json"
export N_PROBLEMS="${N_PROBLEMS:-12}"
export N_CALIBRATION="${N_CALIBRATION:-200}"
export NOISE_STD="${NOISE_STD:-5.0}"
export OBJECT_SCALE="${OBJECT_SCALE:-0.12}"
export ALPHA="${ALPHA:-0.1}"
export TBOUND="${TBOUND:-4.0}"
export BACKPROJECTION_PRODUCTS="0"
export RUN_SPLIT="1"

rm -f "$PREDICTIONS" "$SCORES"

echo "--- Running first-order SLUE (rotation matrix) + split ablation ---"
bash scripts/method.sh

echo "--- Running second-order SOS SLUE (quaternion) ---"
# Run SOS2 as a separate step appended to the same predictions file
python3 method/run_synthetic.py \
  --output "${PREDICTIONS}" \
  --n-problems "${N_PROBLEMS}" \
  --num-keypoints "${NUM_KEYPOINTS:-8}" \
  --noise-std "${NOISE_STD}" \
  --center-noise-std "${CENTER_NOISE_STD:-0.05}" \
  --object-scale "${OBJECT_SCALE}" \
  --alpha "${ALPHA}" \
  --n-calibration "${N_CALIBRATION}" \
  --calibration-seed "${CALIBRATION_SEED:-1000}" \
  --eval-seed "${EVAL_SEED:-2000}" \
  --tbound "${TBOUND}" \
  --sos2-only \
  --run-sos2

echo "--- Running spherical baseline ---"
bash scripts/baseline.sh

echo "--- Evaluation ---"
bash scripts/evaluate.sh

echo "--- Validation ---"
python3 validate.py --compare

echo "=== Experiment 1 (α=0.1) complete ==="

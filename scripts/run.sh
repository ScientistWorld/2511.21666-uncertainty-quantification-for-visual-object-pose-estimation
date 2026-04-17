#!/bin/bash
set -euo pipefail
cd /home/user

echo "=== SLUE first-order synthetic reproduction job with joint-shape diagnostics ==="
python3 --version
python3 - <<'PY'
import numpy, scipy, cvxpy, clarabel
print("numpy", numpy.__version__)
print("scipy", scipy.__version__)
print("cvxpy", cvxpy.__version__)
print("clarabel", clarabel.__version__)
PY

export PREDICTIONS="${PREDICTIONS:-checkpoints/synthetic_predictions.json}"
export SCORES="${SCORES:-scoring/scores.json}"
export N_PROBLEMS="${N_PROBLEMS:-24}"
export N_CALIBRATION="${N_CALIBRATION:-200}"
export NOISE_STD="${NOISE_STD:-5.0}"
export OBJECT_SCALE="${OBJECT_SCALE:-0.12}"
export BACKPROJECTION_PRODUCTS="${BACKPROJECTION_PRODUCTS:-0}"
export RUN_SPLIT="${RUN_SPLIT:-1}"
export ALPHA="${ALPHA:-0.1}"
export TBOUND="${TBOUND:-4.0}"

rm -f "$PREDICTIONS" "$SCORES"
bash scripts/method.sh
bash scripts/baseline.sh
bash scripts/evaluate.sh
python3 validate.py --compare

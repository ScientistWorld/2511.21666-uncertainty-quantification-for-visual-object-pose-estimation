#!/bin/bash
set -euo pipefail
cd /home/user

echo "=== SLUE reproduction: alpha sweep with SOS2 smoke test ==="
python3 --version
python3 - <<'PY'
import numpy, scipy, cvxpy, clarabel, scs
print("numpy", numpy.__version__)
print("scipy", scipy.__version__)
print("cvxpy", cvxpy.__version__)
print("clarabel", clarabel.__version__)
print("scs", scs.__version__)
PY

export PYTHONPATH="/home/user:/home/user/data:/home/user/method:/home/user/eval:${PYTHONPATH:-}"
export SCORES="scoring/scores.json"
export N_PROBLEMS="${N_PROBLEMS:-12}"
export N_CALIBRATION="${N_CALIBRATION:-200}"
export NOISE_STD="${NOISE_STD:-5.0}"
export OBJECT_SCALE="${OBJECT_SCALE:-0.12}"
export TBOUND="${TBOUND:-4.0}"
export NUM_KEYPOINTS="${NUM_KEYPOINTS:-8}"
export CENTER_NOISE_STD="${CENTER_NOISE_STD:-0.05}"
export CALIBRATION_SEED="${CALIBRATION_SEED:-1000}"
export EVAL_SEED="${EVAL_SEED:-2000}"
export BACKPROJECTION_PRODUCTS="${BACKPROJECTION_PRODUCTS:-0}"
export RUN_SPLIT="1"

rm -f "$SCORES"

run_alpha_experiment() {
  local alpha="$1"
  local label="$2"
  local run_sos2="$3"
  local append_scores="$4"

  export ALPHA="$alpha"
  export PREDICTIONS="checkpoints/${label}_predictions.json"
  export EXPERIMENT_NAME="synthetic_pose_uncertainty_${label}"
  export APPEND_SCORES="$append_scores"
  rm -f "$PREDICTIONS"

  echo "--- ${EXPERIMENT_NAME}: first-order SLUE + split ablation ---"
  bash scripts/method.sh

  if [ "$run_sos2" = "1" ]; then
    echo "--- ${EXPERIMENT_NAME}: second-order SOS SLUE append ---"
    python3 method/run_synthetic.py \
      --output "${PREDICTIONS}" \
      --n-problems "${N_PROBLEMS}" \
      --num-keypoints "${NUM_KEYPOINTS}" \
      --noise-std "${NOISE_STD}" \
      --center-noise-std "${CENTER_NOISE_STD}" \
      --object-scale "${OBJECT_SCALE}" \
      --alpha "${ALPHA}" \
      --n-calibration "${N_CALIBRATION}" \
      --calibration-seed "${CALIBRATION_SEED}" \
      --eval-seed "${EVAL_SEED}" \
      --tbound "${TBOUND}" \
      --sos2-only \
      --run-sos2
  fi

  echo "--- ${EXPERIMENT_NAME}: spherical baseline ---"
  bash scripts/baseline.sh

  echo "--- ${EXPERIMENT_NAME}: evaluation ---"
  bash scripts/evaluate.sh

  if [ "$label" = "alpha04" ]; then
    echo "--- ${EXPERIMENT_NAME}: keep paper-comparable first-order score ---"
    python3 - <<'PY'
import json
from pathlib import Path

scores_path = Path("scoring/scores.json")
scores = json.loads(scores_path.read_text())
exp = scores["experiments"]["synthetic_pose_uncertainty_alpha04"]
exp["results"] = {
    "slue_rm_order1": exp["results"]["slue_rm_order1"],
}
if "_diagnostics" in exp:
    exp["_diagnostics"] = {
        "slue_rm_order1": exp["_diagnostics"]["slue_rm_order1"],
    }
scores_path.write_text(json.dumps(scores, indent=2) + "\n")
PY
  fi
}

run_alpha_experiment "0.1" "alpha01" "1" "0"
run_alpha_experiment "0.4" "alpha04" "0" "1"

echo "--- Validation ---"
python3 validate.py --compare

echo "=== SLUE alpha sweep complete ==="

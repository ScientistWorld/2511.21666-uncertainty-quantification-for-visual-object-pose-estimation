#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "=== Fresh reduced SLUE reproduction ==="
python3 --version
echo "Benchmark defaults: N_PROBLEMS=${N_PROBLEMS:-12}, NUM_KEYPOINTS=${NUM_KEYPOINTS:-8}, NOISE_STD=${NOISE_STD:-5.0}"

rm -f \
  checkpoints/alpha01_predictions.json \
  checkpoints/alpha04_predictions.json \
  scoring/scores.json \
  scoring/scores_train.json \
  scoring/scores_test.json

echo "--- generate alpha=0.1 SLUE predictions ---"
PREDICTIONS="checkpoints/alpha01_predictions.json" \
ALPHA="0.1" \
RUN_SPLIT="1" \
RUN_SOS2="1" \
bash scripts/method.sh

echo "--- generate alpha=0.1 spherical baseline ---"
PREDICTIONS="checkpoints/alpha01_predictions.json" \
ALPHA="0.1" \
bash scripts/baseline.sh

echo "--- generate alpha=0.4 SLUE predictions ---"
PREDICTIONS="checkpoints/alpha04_predictions.json" \
ALPHA="0.4" \
RUN_SPLIT="1" \
bash scripts/method.sh

echo "--- generate alpha=0.4 spherical baseline ---"
PREDICTIONS="checkpoints/alpha04_predictions.json" \
ALPHA="0.4" \
bash scripts/baseline.sh

echo "--- score full alpha=0.1 run ---"
PREDICTIONS="checkpoints/alpha01_predictions.json" \
EXPERIMENT_NAME="synthetic_pose_uncertainty_alpha01" \
bash scripts/evaluate.sh

echo "--- score full alpha=0.4 run ---"
PREDICTIONS="checkpoints/alpha04_predictions.json" \
EXPERIMENT_NAME="synthetic_pose_uncertainty_alpha04" \
APPEND_SCORES="1" \
bash scripts/evaluate.sh

echo "--- evaluate visible train slice ---"
bash scripts/evaluate_train.sh "$ROOT/checkpoints"

echo "--- evaluate held-out test slice ---"
bash scripts/evaluate_test.sh "$ROOT/checkpoints"

echo "--- validate train/test score schemas ---"
python3 - <<'PY'
import json
from pathlib import Path

from validate import validate_scores

reference = json.loads(Path("scoring/reference.json").read_text())
for score_path in (Path("scoring/scores_train.json"), Path("scoring/scores_test.json")):
    scores = json.loads(score_path.read_text())
    errors = validate_scores(scores, reference)
    if errors:
        print(f"{score_path}:")
        for error in errors:
            print(f"  - {error}")
        raise SystemExit(1)
    print(f"{score_path}: valid")
PY

echo "--- validate full workspace ---"
python3 validate.py --post-design

echo "=== Reduced SLUE reproduction complete ==="

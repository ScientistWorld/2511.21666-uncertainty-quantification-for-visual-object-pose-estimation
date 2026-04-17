#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "=== Train/test evaluation split ==="
python3 --version

rm -f scoring/scores_train.json scoring/scores_test.json

echo "--- train: alpha=0.1 ---"
SCORES="scoring/scores_train.json" \
PREDICTIONS="checkpoints/alpha01_predictions.json" \
EXPERIMENT_NAME="synthetic_pose_uncertainty_alpha01" \
APPEND_SCORES="0" \
bash scripts/evaluate_train.sh

echo "--- train: alpha=0.4 ---"
SCORES="scoring/scores_train.json" \
PREDICTIONS="checkpoints/alpha04_predictions.json" \
EXPERIMENT_NAME="synthetic_pose_uncertainty_alpha04" \
APPEND_SCORES="1" \
INCLUDE_METHODS="slue_rm_order1" \
bash scripts/evaluate_train.sh

echo "--- test: alpha=0.1 ---"
SCORES="scoring/scores_test.json" \
PREDICTIONS="checkpoints/alpha01_predictions.json" \
EXPERIMENT_NAME="synthetic_pose_uncertainty_alpha01" \
APPEND_SCORES="0" \
bash scripts/evaluate_test.sh

echo "--- test: alpha=0.4 ---"
SCORES="scoring/scores_test.json" \
PREDICTIONS="checkpoints/alpha04_predictions.json" \
EXPERIMENT_NAME="synthetic_pose_uncertainty_alpha04" \
APPEND_SCORES="1" \
INCLUDE_METHODS="slue_rm_order1" \
bash scripts/evaluate_test.sh

echo "--- Validate train/test score schemas ---"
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

echo "=== Train/test evaluation split complete ==="

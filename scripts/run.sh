#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "=== Score existing final predictions on train/test split ==="
python3 --version

rm -f scoring/scores_train.json scoring/scores_test.json

echo "--- evaluate visible train slice ---"
bash scripts/evaluate_train.sh /home/user/checkpoints

echo "--- evaluate held-out test slice ---"
bash scripts/evaluate_test.sh /home/user/checkpoints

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

echo "--- validate workspace post-design checks ---"
python3 validate.py --post-design

echo "=== Train/test split scoring complete ==="

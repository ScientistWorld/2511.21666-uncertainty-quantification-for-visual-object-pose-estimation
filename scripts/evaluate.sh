#!/bin/bash
# Full evaluation: train slice, hidden test, merged into scoring/scores.json.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
bash scripts/merge_scores.sh

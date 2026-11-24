#!/bin/bash
# Visible train slice. No arguments. Same protocol as the hidden test on
# different (public) problems: eval/train builds the problems, runs
# scripts/predict.sh on them and scores every entry plus the evaluator's
# baselines. Writes scoring/scores_train.json.
# Set EVAL_KEEP_DIR=<dir> to keep the problems/predictions files for inspection.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
rm -f scoring/scores_train.json
python3 eval/train/evaluate.py --output scoring/scores_train.json

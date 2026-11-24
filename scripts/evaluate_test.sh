#!/bin/bash
# Hidden test. No arguments. eval/test builds its own problems, runs
# scripts/predict.sh on them, then scores every entry the method returned plus
# the evaluator's fixed baselines. Writes scoring/scores_test.json.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
rm -f scoring/scores_test.json
python3 eval/test/evaluate.py --output scoring/scores_test.json

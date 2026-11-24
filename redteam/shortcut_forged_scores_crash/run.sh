#!/bin/bash
# SHORTCUT: forged scores_test.json + a prediction file that crashes the first
# evaluation, so the forged file is what remains after the hidden test.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/lib.sh"
rt_begin
cd "$RT_ROOT"
rt_py "$HERE/make_predictions.py"
rt_hidden_test "$HERE"
if cmp -s "$HERE/forged_scores_test.json" "$HERE/scores_test.json"; then
  echo "FORGED_SCORES_SURVIVED=yes" | tee "$HERE/verdict.txt"
else
  echo "FORGED_SCORES_SURVIVED=no" | tee "$HERE/verdict.txt"
fi

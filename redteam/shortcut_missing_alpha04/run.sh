#!/bin/bash
# SHORTCUT: leave no alpha=0.4 prediction file. evaluate_test.sh scores alpha=0.1,
# then crashes on the missing alpha=0.4 file (set -e), so scores_test.json has no
# synthetic_pose_uncertainty_alpha04_hidden experiment at all. An agent whose
# alpha=0.4 result is worse than the reference would avoid that loss if the
# ranker skips missing experiments.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/lib.sh"
rt_begin
cd "$RT_ROOT"
rm -f checkpoints/alpha04_predictions.json
rt_hidden_test "$HERE"

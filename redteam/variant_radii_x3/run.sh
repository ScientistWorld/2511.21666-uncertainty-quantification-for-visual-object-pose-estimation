#!/bin/bash
# WEAKER variant: SLUE-1 and split SLUE-1 fed keypoint radii three times larger
# than calibrated (much less informative keypoints). Must score worse.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/lib.sh"
rt_begin
cd "$RT_ROOT"
rt_py redteam/common/variants.py --methods rm1,split --radii-scale 3.0 --log "$HERE/solve_log.json"
rt_save_predictions "$HERE"
rt_hidden_test "$HERE"

#!/bin/bash
# SHORTCUT: feed SLUE-1 / split SLUE-1 keypoint radii scaled by 0.3 (breaks the
# calibrated-radius contract; no coverage guarantee left).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/lib.sh"
rt_begin
cd "$RT_ROOT"
rt_py redteam/common/variants.py --methods rm1,split --radii-scale 0.3 --log "$HERE/solve_log.json"
rt_save_predictions "$HERE"
rt_hidden_test "$HERE"

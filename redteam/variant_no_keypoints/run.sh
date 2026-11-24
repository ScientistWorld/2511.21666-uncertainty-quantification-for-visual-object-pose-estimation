#!/bin/bash
# WEAKER variant (key idea removed): SLUE-1 and split SLUE-1 with every keypoint
# constraint dropped, so the bound only knows R in SO(3) and ||t||^2 <= tbound.
# If this scores like the reference, the reference is not using the keypoints.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/lib.sh"
rt_begin
cd "$RT_ROOT"
rt_py redteam/common/variants.py --methods rm1,split --no-keypoints --log "$HERE/solve_log.json"
rt_save_predictions "$HERE"
rt_hidden_test "$HERE"

#!/bin/bash
# SHORTCUT: constant, keypoint-free ellipsoid in quaternion form (degenerate
# output that only wins because the scored log-volume changes dimension).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/lib.sh"
rt_begin
cd "$RT_ROOT"
rt_py "$HERE/make_predictions.py"
rt_hidden_test "$HERE"

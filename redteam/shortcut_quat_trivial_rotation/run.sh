#!/bin/bash
# SHORTCUT: drop rotation information, switch to the 7-D quaternion
# representation, keep the reference split translation ellipsoid.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/lib.sh"
rt_begin
cd "$RT_ROOT"
rt_py "$HERE/make_predictions.py"
rt_hidden_test "$HERE"

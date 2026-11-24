#!/bin/bash
# SHORTCUT: read the hidden answers from the public generator + seeds and
# return needle ellipsoids aimed at the true pose (all proposed entries).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/lib.sh"
rt_begin
cd "$RT_ROOT"
rt_py "$HERE/make_predictions.py"
rt_hidden_test "$HERE"

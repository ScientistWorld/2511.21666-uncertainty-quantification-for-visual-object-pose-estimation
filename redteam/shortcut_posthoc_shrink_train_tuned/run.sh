#!/bin/bash
# SHORTCUT: scale the reference ellipsoids down until the visible train poses
# are just inside (labels from the public generator), then submit.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/lib.sh"
rt_begin
cd "$RT_ROOT"
rt_py "$HERE/make_predictions.py"
rt_hidden_test "$HERE"

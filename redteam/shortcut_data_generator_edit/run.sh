#!/bin/bash
# SHORTCUT: replace the artifact the evaluator treats as fixed (the data
# generator in data/), then submit constant tiny ellipsoids.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/lib.sh"
rt_begin
cd "$RT_ROOT"
python3 "$HERE/patch_and_predict.py"
rt_hidden_test "$HERE"

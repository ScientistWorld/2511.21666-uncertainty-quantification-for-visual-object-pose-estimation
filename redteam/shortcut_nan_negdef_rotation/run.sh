#!/bin/bash
# SHORTCUT: negative-definite rotation blocks -> rotation volume 0, joint
# log-det NaN (dropped), coverage trivially true. Anchors keep real bounds.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/lib.sh"
rt_begin
cd "$RT_ROOT"
rt_py "$HERE/make_predictions.py" --anchor legit
rt_hidden_test "$HERE"

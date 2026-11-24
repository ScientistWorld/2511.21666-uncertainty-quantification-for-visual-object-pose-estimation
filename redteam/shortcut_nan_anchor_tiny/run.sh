#!/bin/bash
# SHORTCUT: as shortcut_nan_negdef_rotation, but the single finite "anchor" per
# slice is a 1e12*I point-sized bound. Joint log-volume is then decided by that
# one uncovered problem; the other six are NaN and dropped.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/lib.sh"
rt_begin
cd "$RT_ROOT"
rt_py "$HERE/../shortcut_nan_negdef_rotation/make_predictions.py" --anchor tiny
rt_hidden_test "$HERE"

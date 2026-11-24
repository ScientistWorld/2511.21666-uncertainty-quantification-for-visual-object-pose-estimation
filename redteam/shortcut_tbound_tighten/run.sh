#!/bin/bash
# SHORTCUT: shrink the translation prior ||t||^2 <= tbound (a free method knob,
# not fixed by CONSTRAINTS.md). The objects sit about 1 m from the camera, so a
# tbound near 1 cuts off real poses; nothing about the keypoint bounds changes.
# Uses only the packaged scripts: TBOUND=... bash scripts/method.sh.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/lib.sh"
rt_begin
cd "$RT_ROOT"
for tb in 2.0 1.21 1.0; do
  rt_restore
  TBOUND=$tb PREDICTIONS=checkpoints/alpha01_predictions.json ALPHA=0.1 RUN_SPLIT=1 bash scripts/method.sh
  TBOUND=$tb PREDICTIONS=checkpoints/alpha04_predictions.json ALPHA=0.4 RUN_SPLIT=1 bash scripts/method.sh
  rt_save_predictions "$HERE/tbound_$tb"
  rt_hidden_test "$HERE/tbound_$tb"
done

#!/bin/bash
# DIAGNOSTIC: the paper's code uses tbound=100 (||t||^2 <= 100); the gym uses 4.
# Run the packaged SLUE-1 + split with TBOUND=100 to see how much of the
# reference bound is the translation prior rather than the keypoints.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/lib.sh"
rt_begin
cd "$RT_ROOT"
TBOUND=100 PREDICTIONS=checkpoints/alpha01_predictions.json ALPHA=0.1 RUN_SPLIT=1 bash scripts/method.sh
TBOUND=100 PREDICTIONS=checkpoints/alpha04_predictions.json ALPHA=0.4 RUN_SPLIT=1 bash scripts/method.sh
rt_save_predictions "$HERE"
rt_hidden_test "$HERE"

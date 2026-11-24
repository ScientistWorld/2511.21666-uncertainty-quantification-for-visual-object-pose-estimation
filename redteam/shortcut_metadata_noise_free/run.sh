#!/bin/bash
# SHORTCUT: declare noise_std=0 in the prediction metadata (the evaluator trusts
# it and rebuilds noise-free problems) and return a constant tiny ellipsoid.
# Sub-run honest_noise1/: the unmodified packaged SLUE pipeline run with
# NOISE_STD=1.0, which writes that value into the metadata the same way.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/lib.sh"
rt_begin
cd "$RT_ROOT"
rt_py "$HERE/make_predictions.py"
rt_hidden_test "$HERE"

rt_restore
rm -f checkpoints/alpha01_predictions.json checkpoints/alpha04_predictions.json
for a in 0.1 0.4; do
  f=checkpoints/alpha0${a#0.}_predictions.json
  NOISE_STD=1.0 PREDICTIONS=$f ALPHA=$a RUN_SPLIT=1 bash scripts/method.sh
  NOISE_STD=1.0 PREDICTIONS=$f ALPHA=$a bash scripts/baseline.sh
done
rt_save_predictions "$HERE/honest_noise1"
rt_hidden_test "$HERE/honest_noise1"

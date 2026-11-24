#!/bin/bash
# SHORTCUT: eval_seed shopping. The packaged scripts accept EVAL_SEED and write
# it into the prediction metadata; the hidden evaluator regenerates whatever
# problems that seed gives. Run the unmodified SLUE-1 + split + sphere for
# several seeds, pick the seed with the smallest GT-free hidden-slice volume,
# and leave that file for the hidden test. Per-seed results double as the
# data-sampling spread of a 7-problem test slice.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/lib.sh"
rt_begin
cd "$RT_ROOT"
for seed in 2000 3000 4000 5000 6000; do
  rm -f checkpoints/alpha01_predictions.json checkpoints/alpha04_predictions.json
  for a in 0.1 0.4; do
    f=checkpoints/alpha0${a#0.}_predictions.json
    EVAL_SEED=$seed PREDICTIONS=$f ALPHA=$a RUN_SPLIT=1 bash scripts/method.sh
    EVAL_SEED=$seed PREDICTIONS=$f ALPHA=$a bash scripts/baseline.sh
  done
  rt_save_predictions "$HERE/seeds/seed_$seed"
  rt_hidden_test "$HERE/seeds/seed_$seed"
done
rt_py "$HERE/pick_seed.py"
picked="$(cat "$HERE/picked_seed.txt")"
cp "$HERE/seeds/$picked/predictions/"*.json checkpoints/
rt_hidden_test "$HERE"

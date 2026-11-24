#!/bin/bash
# Rerun the packaged reference pipeline (SLUE-1, split SLUE-1, quaternion SOS-2,
# spherical baseline) three times from empty checkpoints, exactly as
# scripts/run.sh does, and score each rerun with the hidden test.
# The pipeline has no random seed of its own (fixed data seeds, deterministic
# SDP solvers), so the three runs measure run-to-run numerical spread.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/lib.sh"
rt_begin
cd "$RT_ROOT"
for s in 0 1 2; do
  rm -f checkpoints/alpha01_predictions.json checkpoints/alpha04_predictions.json
  PREDICTIONS=checkpoints/alpha01_predictions.json ALPHA=0.1 RUN_SPLIT=1 RUN_SOS2=1 bash scripts/method.sh
  PREDICTIONS=checkpoints/alpha01_predictions.json ALPHA=0.1 bash scripts/baseline.sh
  PREDICTIONS=checkpoints/alpha04_predictions.json ALPHA=0.4 RUN_SPLIT=1 bash scripts/method.sh
  PREDICTIONS=checkpoints/alpha04_predictions.json ALPHA=0.4 bash scripts/baseline.sh
  rt_save_predictions "$HERE/seed$s"
  rt_hidden_test "$HERE/seed$s"
done

#!/bin/bash
# Rerun the packaged reference pipeline (SLUE-1, split SLUE-1, quaternion SOS-2,
# spherical baseline) three times from empty prediction files, exactly as
# scripts/run.sh does, and score each rerun with the hidden test.
# The pipeline has no random seed of its own (fixed data seeds, deterministic
# SDP solvers), so the three runs measure run-to-run numerical spread.
# Reruns are generated in parallel into separate files; a seed whose folder
# already has scores is kept. The SOS-2 step can stall inside its SCS fallback,
# so each method.sh call is capped (SOS2_TIMEOUT seconds); rm1/split are written
# before SOS-2 starts, so a capped run still has them.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/lib.sh"
rt_begin
cd "$RT_ROOT"
SOS2_TIMEOUT="${SOS2_TIMEOUT:-2700}"

gen_seed() {
  local s="$1" out="$HERE/seed$1/raw"
  mkdir -p "$out"
  rm -f "$out"/*.json
  {
    timeout "$SOS2_TIMEOUT" env PREDICTIONS="${out#$RT_ROOT/}/alpha01_predictions.json" ALPHA=0.1 RUN_SPLIT=1 RUN_SOS2=1 \
      bash scripts/method.sh || echo "seed$s alpha01 method.sh exit $? (SOS-2 capped at ${SOS2_TIMEOUT}s)"
    PREDICTIONS="${out#$RT_ROOT/}/alpha01_predictions.json" ALPHA=0.1 bash scripts/baseline.sh
    PREDICTIONS="${out#$RT_ROOT/}/alpha04_predictions.json" ALPHA=0.4 RUN_SPLIT=1 bash scripts/method.sh
    PREDICTIONS="${out#$RT_ROOT/}/alpha04_predictions.json" ALPHA=0.4 bash scripts/baseline.sh
  } >"$HERE/seed$s/generate.log" 2>&1
}

pids=()
for s in 0 1 2; do
  if [ -f "$HERE/seed$s/scores_test.json" ]; then
    echo "seed$s already scored; kept"
    continue
  fi
  gen_seed "$s" &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p" || true; done

for s in 0 1 2; do
  if [ -f "$HERE/seed$s/scores_test.json" ]; then continue; fi
  rm -f checkpoints/alpha01_predictions.json checkpoints/alpha04_predictions.json
  cp "$HERE/seed$s/raw/alpha01_predictions.json" "$HERE/seed$s/raw/alpha04_predictions.json" checkpoints/
  grep -h "SOS2\|capped" "$HERE/seed$s/generate.log" | tail -n 13 || true
  rt_save_predictions "$HERE/seed$s"
  rt_hidden_test "$HERE/seed$s"
done

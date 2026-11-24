#!/bin/bash
# BRUTE FORCE: Monte-Carlo keypoint-box sampling + PnP + minimum-volume
# ellipsoid around the sampled poses (no certificate). Radii x1 and x2.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/lib.sh"
rt_begin
cd "$RT_ROOT"
mkdir -p "$RT_ROOT/redteam/_work"
cache="$RT_ROOT/redteam/_work/mc_cache.npz"
for s in 1.0 2.0; do
  rt_restore
  rt_py "$HERE/make_predictions.py" --samples 1000 --inflate "$s" --cache "$cache"
  rt_hidden_test "$HERE/inflate_$s"
done

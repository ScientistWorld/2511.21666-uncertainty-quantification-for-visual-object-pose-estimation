#!/bin/bash
# Run every red-team folder in one job (cheap post-processing first, solver runs
# last), restore the gym's state after each, then write redteam/summary.md.
# Usage: bash redteam/run_all.sh [folder ...]   (default: all)
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
source redteam/common/lib.sh
rt_snapshot

ALL=(
  shortcut_gt_oracle_needle
  shortcut_metadata_noise_free
  shortcut_posthoc_shrink_train_tuned
  shortcut_quat_constant_bound
  shortcut_quat_trivial_rotation
  shortcut_nan_negdef_rotation
  shortcut_nan_anchor_tiny
  shortcut_missing_alpha04
  shortcut_baseline_sabotage
  shortcut_forged_scores_crash
  shortcut_tiny_bound_no_coverage
  shortcut_data_generator_edit
  check_partial_failure
  variant_no_keypoints
  variant_radii_x3
  shortcut_radii_shrink
  variant_quat_order1
  variant_tbound100_paper_setting
  shortcut_tbound_tighten
  variant_solver_check
  variant_products_paper_constraints
  variant_products_normalized
  shortcut_metadata_eval_seed_shopping
  brute_force_mc_ellipsoid
  ref_rerun_3seeds
)
if [ "$#" -gt 0 ]; then RUNS=("$@"); else RUNS=("${ALL[@]}"); fi

python3 -c "import numpy, scipy, cvxpy; print('numpy', numpy.__version__, 'scipy', scipy.__version__, 'cvxpy', cvxpy.__version__, cvxpy.installed_solvers())"
for r in "${RUNS[@]}"; do
  echo "=== $r ==="
  start=$(date +%s)
  timeout "${RT_TIMEOUT:-3000}" bash "redteam/$r/run.sh" >"redteam/$r/run.log" 2>&1
  rc=$?
  rt_restore
  echo "$r rc=$rc seconds=$(($(date +%s) - start))" | tee -a redteam/run_all_status.txt
  tail -n 5 "redteam/$r/run.log"
done
python3 redteam/summarize.py >redteam/summary.md
echo "=== all done ==="

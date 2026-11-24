#!/bin/bash
# WEAKER variant of the second-order quaternion SLUE: the first-order quaternion
# relaxation (method/slue_6d.bounding_ellipse_q). Written as an extra entry
# `slue_quat_order1` so it can be compared with `slue_quat_order2` in the same
# 7-D space. The paper guarantees order 2 is at least as tight as order 1.
# Same LMI as slue_6d.bounding_ellipse_q (CLARABEL raised SolverError on it in
# the first job), solved with a CLARABEL -> SCS fallback.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/lib.sh"
rt_begin
cd "$RT_ROOT"
rt_py redteam/common/variants.py --methods quat1 --engine vectorized --solvers CLARABEL,SCS --log "$HERE/solve_log.json"
rt_save_predictions "$HERE"
rt_hidden_test "$HERE"

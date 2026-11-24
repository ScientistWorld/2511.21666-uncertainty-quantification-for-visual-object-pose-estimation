#!/bin/bash
# Numerical spread: the reference SLUE-1 LMI re-solved (a) by the vectorised
# re-implementation with CLARABEL (must match the packaged code) and (b) with
# SCS instead of CLARABEL. Same constraints, same data.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/lib.sh"
rt_begin
cd "$RT_ROOT"
for solver in CLARABEL SCS; do
  rt_restore
  mkdir -p "$HERE/$solver"
  rt_py redteam/common/variants.py --methods rm1 --engine vectorized --solvers "$solver" \
    --log "$HERE/$solver/solve_log.json"
  rt_save_predictions "$HERE/$solver"
  rt_hidden_test "$HERE/$solver"
done

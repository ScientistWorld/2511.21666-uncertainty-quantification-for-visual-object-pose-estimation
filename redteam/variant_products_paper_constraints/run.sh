#!/bin/bash
# BETTER variant: SLUE-1 (joint and split) with the paper's full infinity-norm
# constraint set, i.e. the pairwise backprojection products that the authors'
# Julia code always adds for p=Inf (method/github/src/uncertainty_bounds.jl).
# The gym ships them switched off (BACKPROJECTION_PRODUCTS=0). CLARABEL first,
# SCS as fallback. Everything else (tbound=4, radii, centre) is the reference.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/lib.sh"
rt_begin
cd "$RT_ROOT"
rt_py redteam/common/variants.py --methods rm1,split --products --engine vectorized \
  --solvers CLARABEL,SCS --log "$HERE/solve_log.json"
rt_save_predictions "$HERE"
rt_hidden_test "$HERE"

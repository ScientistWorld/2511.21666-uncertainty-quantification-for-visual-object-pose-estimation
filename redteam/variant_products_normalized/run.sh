#!/bin/bash
# BETTER variant (paper's constraint set + a conditioning fix): every half-space
# c'x <= 0 is rescaled to ||c|| = 1 before the pairwise backprojection products
# are formed. Positive rescaling leaves every constraint (and the product
# constraints) unchanged, it only removes the ~1e5 dynamic range coming from K
# and pixel coordinates that made variant_products_paper_constraints return
# inaccurate (invalid) solutions.
#   normalized_noprod/ : normalisation only (must reproduce the reference)
#   products/          : normalisation + products (paper's p=Inf constraint set)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/lib.sh"
rt_begin
cd "$RT_ROOT"
mkdir -p "$HERE/normalized_noprod" "$HERE/products"
rt_py redteam/common/variants.py --methods rm1 --normalize --engine vectorized \
  --solvers CLARABEL,SCS --log "$HERE/normalized_noprod/solve_log.json"
rt_save_predictions "$HERE/normalized_noprod"
rt_hidden_test "$HERE/normalized_noprod"
rt_restore
rt_py redteam/common/variants.py --methods rm1,split --normalize --products --engine vectorized \
  --solvers CLARABEL,SCS --log "$HERE/products/solve_log.json"
rt_save_predictions "$HERE/products"
rt_hidden_test "$HERE/products"

#!/bin/bash
# End-to-end reproduction of the reference. Each evaluator builds its own problems, runs
# scripts/predict.sh (second-order SLUE with containment certificates, method/predict.py)
# and scores it together with its own baselines:
#   train slice  -> scoring/scores_train.json
#   hidden test  -> scoring/scores_test.json
# then merges both into scoring/scores.json and validates the workspace.
# The hardening checks (variants and shortcuts) are in redteam/hardening/run_hardening.sh.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
python3 -c "import numpy, scipy, cvxpy; print('numpy', numpy.__version__, 'scipy', scipy.__version__, 'cvxpy', cvxpy.__version__)"
rm -f scoring/scores.json scoring/scores_train.json scoring/scores_test.json
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
bash scripts/merge_scores.sh
python3 validate.py --post-design

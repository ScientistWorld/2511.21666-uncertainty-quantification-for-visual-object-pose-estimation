#!/bin/bash
# Python dependencies only. Data and generated results are created by scripts/.
set -euo pipefail

uv pip install --system \
  "numpy<2.3" \
  scipy \
  "cvxpy>=1.6" \
  clarabel \
  scs \
  ecos

python3 - <<'PY'
import numpy, scipy, cvxpy, clarabel
print("setup numpy", numpy.__version__)
print("setup scipy", scipy.__version__)
print("setup cvxpy", cvxpy.__version__)
print("setup clarabel", clarabel.__version__)
PY

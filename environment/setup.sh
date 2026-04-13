#!/bin/bash
set -e

export DEBIAN_FRONTEND=noninteractive
export TZ=UTC

# Install Python packages for SLUE pose uncertainty estimation.
# Uses CLARABEL solver (open-source, no license needed).
uv pip install --system numpy scipy cvxpy clarabel scs ecos

# PyTorch (for any potential deep learning components)
uv pip install --system torch --index-url https://download.pytorch.org/whl/cpu

#!/bin/bash
# SLUE is CPU-only. All required packages are pre-installed in the overlay.
# Reinstall packages that were lost during the environment rebuild.
set -e
export DEBIAN_FRONTEND=noninteractive
export TZ=UTC
export UV_TIMEOUT=600
uv pip install --system numpy scipy cvxpy clarabel scs ecos

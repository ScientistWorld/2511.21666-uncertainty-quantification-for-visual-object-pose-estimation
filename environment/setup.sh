#!/bin/bash
# Install Python packages into the container.
#
# This script is run by the system on the login node (which has internet)
# inside the container with a persistent overlay. Changes persist across
# job submissions without rebuilding the container.
#
# Put ALL pip installs here, NOT in container.def.
# Only use container.def for the base Docker image and apt-get packages.
#
# IMPORTANT: Install into the SYSTEM Python, not a virtual environment.
# The overlay may be recreated on container rebuilds — a venv inside
# it will be lost and all subsequent jobs will fail.
# Use: uv pip install --system <packages>
# Do NOT create a venv (python -m venv, virtualenv, etc.).

set -e

# Use uv for fast installation
pip install --break-system-packages uv 2>/dev/null || true
export UV_SYSTEM_PYTHON=1 UV_BREAK_SYSTEM_PACKAGES=1

# Install compatible versions
# numpy 2.x has issues with some packages; use 1.26.x
uv pip install --system numpy scipy cvxpy clarabel scs osqp

# Install numpy 1.26.4 explicitly (compatible with cvxpy 1.7.x)
uv pip install --system 'numpy>=1.26,<2' 'scipy>=1.11,<1.17' 'cvxpy>=1.5,<1.8'

#!/bin/bash
set -e

uv pip install --system numpy==1.26.4 scipy cvxpy clarabel scs ecos mosek

# Download any models or data (on login node, before job)

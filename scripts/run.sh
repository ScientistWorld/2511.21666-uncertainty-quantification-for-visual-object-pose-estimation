#!/bin/bash
# TEMPORARY (red-team audit job): run every redteam/<name>/run.sh in one job.
# Restored to the gym's own scripts/run.sh after the audit.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
bash redteam/run_all.sh "$@"

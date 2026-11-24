#!/bin/bash
# TEMPORARY (red-team audit job): run redteam/<name>/run.sh folders in one job.
# Restored to the gym's own scripts/run.sh after the audit.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
RT_TIMEOUT=4500 bash redteam/run_all.sh variant_quat_order1 variant_products_normalized ref_rerun_3seeds

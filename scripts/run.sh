#!/bin/bash
# Hardening job: unit tests, smoke gate, the reference method alone through the train slice
# and the hidden test, then variants and shortcuts through the hidden test
# (redteam/hardening/run_hardening.sh). Results: redteam/hardening/results/.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
bash redteam/hardening/run_hardening.sh

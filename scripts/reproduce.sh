#!/bin/bash
# End-to-end reproduction: fetch reference material, then run the reference
# method through the train slice and the hidden test.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
bash scripts/download.sh
bash scripts/run.sh

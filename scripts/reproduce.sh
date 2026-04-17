#!/bin/bash
# End-to-end reduced reproduction of the SLUE core claim and one extra alpha setting.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

bash scripts/download.sh
bash scripts/run.sh

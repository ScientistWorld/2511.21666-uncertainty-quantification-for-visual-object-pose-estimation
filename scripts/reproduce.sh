#!/bin/bash
# End-to-end reduced reproduction of the SLUE core claim.
set -euo pipefail
cd /home/user

echo "=== SLUE reduced reproduction ==="
bash scripts/download.sh
bash scripts/method.sh
bash scripts/baseline.sh
bash scripts/evaluate.sh
python3 validate.py --compare

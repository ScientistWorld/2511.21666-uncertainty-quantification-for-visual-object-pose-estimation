#!/bin/bash
# End-to-end reduced reproduction of the SLUE core claim and one extra alpha setting.
set -euo pipefail
cd /home/user

bash scripts/download.sh
bash scripts/run.sh

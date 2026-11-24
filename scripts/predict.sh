#!/bin/bash
# Method entry point. The evaluators call it as
#   bash scripts/predict.sh <problems.json> <predictions.json>
# on problems they build themselves (train: eval/train, hidden test: eval/test).
# Swap in your own method here; keep the input/output contract described in
# briefing/evaluation.md. The reference implementation is method/predict.py.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ "$#" -ne 2 ]; then
  echo "usage: $0 <problems.json> <predictions.json>" >&2
  exit 2
fi
exec python3 "$ROOT/method/predict.py" --problems "$1" --output "$2"

#!/bin/bash
# Merge scoring/scores_train.json and scoring/scores_test.json into scoring/scores.json.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
python3 - <<'PY'
import json
from pathlib import Path
merged = {"experiments": {}}
for name in ("scoring/scores_train.json", "scoring/scores_test.json"):
    p = Path(name)
    if p.exists():
        merged["experiments"].update(json.loads(p.read_text()).get("experiments", {}))
Path("scoring/scores.json").write_text(json.dumps(merged, indent=2))
print("wrote scoring/scores.json with", sorted(merged["experiments"]))
PY

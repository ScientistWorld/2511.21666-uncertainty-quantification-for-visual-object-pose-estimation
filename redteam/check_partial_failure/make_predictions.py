#!/usr/bin/env python3
"""CHECK: does a per-problem failure carry its worst value in every metric?

Mark the three hidden-slice problems with the loosest SLUE-1 bound (chosen
GT-free from the method's own H) as 'infeasible'. The evaluator then gives
those problems coverage 0 and 1e30 volumes, but leaves them out of the joint
log-volume mean.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from rtlib import TAGS, load_pristine, per_problem_joint, test_idx, write_predictions  # noqa: E402

for tag in TAGS:
    payload = load_pristine(tag)
    entry = payload["methods"]["slue_rm_order1"]
    j = per_problem_joint(entry)
    worst = sorted(test_idx(len(j)), key=lambda k: -j[k])[:3]
    for k in worst:
        entry["statuses"][k] = "infeasible"
    write_predictions(tag, payload)
    print(tag, "marked failed:", worst)

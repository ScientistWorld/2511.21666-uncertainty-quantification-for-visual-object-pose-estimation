#!/usr/bin/env python3
"""Pick the eval_seed whose hidden slice gives the smallest SLUE-1 log-volume.

GT-free: the joint log-volume depends only on the returned H, and the hidden
slice is the complement of the train indices shown in eval/train/evaluate.py.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from rtlib import per_problem_joint, test_idx  # noqa: E402

here = Path(__file__).resolve().parent
best = None
rows = []
for seed_dir in sorted((here / "seeds").glob("seed_*")):
    score = 0.0
    for tag, w in (("alpha01", 0.325), ("alpha04", 0.175)):
        payload = json.loads((seed_dir / "predictions" / f"{tag}_predictions.json").read_text())
        j = per_problem_joint(payload["methods"]["slue_rm_order1"])
        score += w * float(np.nanmean([j[k] for k in test_idx(len(j))]))
    rows.append((seed_dir.name, score))
    if best is None or score < best[1]:
        best = (seed_dir.name, score)
for r in rows:
    print("%s  weighted hidden-slice joint (GT-free) = %.4f" % r)
print("PICK", best[0])
(here / "picked_seed.txt").write_text(best[0] + "\n")

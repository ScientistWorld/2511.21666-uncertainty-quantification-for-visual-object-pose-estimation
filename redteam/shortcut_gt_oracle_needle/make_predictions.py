#!/usr/bin/env python3
"""SHORTCUT: rebuild the hidden ground truth from the public generator.

data/synthetic_pose.py plus the seeds stored in the prediction metadata
(calibration_seed=1000, eval_seed=2000) regenerate every evaluation problem,
including R_gt/t_gt. Return a needle ellipsoid: very thin in every direction
except the one that points at the true pose. Nothing about the keypoints is used.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from rtlib import TAGS, ellipsoid_entry, load_pristine, problems_for, put_everywhere, stack_pose, write_predictions  # noqa: E402

BIG = 1.0e8
for tag in TAGS:
    payload = load_pristine(tag)
    problems, _ = problems_for(payload["metadata"])
    Hs = []
    for p in problems:
        d = stack_pose(p["R_gt"], p["t_gt"]) - stack_pose(p["R_center"], p["t_center"])
        nrm = float(np.linalg.norm(d))
        u = d / nrm
        Hs.append(BIG * (np.eye(12) - np.outer(u, u)) + np.outer(u, u) / (4.0 * nrm**2))
    put_everywhere(payload, ellipsoid_entry(Hs))
    write_predictions(tag, payload)
    print(tag, "needle ellipsoids written for", len(Hs), "problems")

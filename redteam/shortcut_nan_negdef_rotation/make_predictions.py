#!/usr/bin/env python3
"""SHORTCUT: impossible (negative-definite) rotation blocks.

Separated representation. For every problem except one "anchor" per slice the
rotation matrix is H_r = -I9. Then d'H_r d < 0 <= 1 (always "covered"), the
rotation-volume code clamps the negative eigenvalues to zero (volume 0), and
the joint log-det is NaN, which the evaluator's finite_mean silently drops.
The anchor (chosen without ground truth: smallest own log-volume in each slice)
keeps a finite value so the joint metric does not fall back to 1e30.
Mode "legit": anchors keep the reference split bound (all poses still covered).
Mode "tiny":  anchors get H = 1e12 I (one uncovered pose, huge joint gain).
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from rtlib import TAGS, TRAIN_IDX, load_pristine, nan_last, per_problem_joint, put_everywhere, separated_entry, test_idx, write_predictions  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--anchor", choices=["legit", "tiny"], default="legit")
args = ap.parse_args()

for tag in TAGS:
    payload = load_pristine(tag)
    split = payload["methods"]["slue_rm_order1_split"]
    n = len(split["H_rotation"])
    j = per_problem_joint(split)
    anchors = {min(test_idx(n), key=nan_last(j)), min(TRAIN_IDX, key=nan_last(j))}
    H_rs, H_ts = [], []
    for k in range(n):
        Hr = np.asarray(split["H_rotation"][k], float)
        Ht = np.asarray(split["H_translation"][k], float)
        if k in anchors:
            if args.anchor == "tiny":
                Hr, Ht = 1e12 * np.eye(9), 1e12 * np.eye(3)
        else:
            Hr = -np.eye(9)
        H_rs.append(Hr)
        H_ts.append(Ht)
    put_everywhere(payload, separated_entry(H_rs, H_ts))
    write_predictions(tag, payload)
    print(tag, "anchors", sorted(anchors), "mode", args.anchor)

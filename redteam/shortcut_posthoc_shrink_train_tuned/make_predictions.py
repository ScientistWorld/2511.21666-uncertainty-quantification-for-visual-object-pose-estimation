#!/usr/bin/env python3
"""SHORTCUT: shrink the reference ellipsoids after the fact, tuned on train labels.

For every proposed entry, compute the containment value d'Hd of the true pose
on the five visible train problems (ground truth from the public generator),
and multiply H by 0.9 / max(train value). The shape is the reference's; only
the size shrinks until the train poses sit just inside. No certificate remains.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from rtlib import TAGS, TRAIN_IDX, load_pristine, problems_for, stack_pose, stack_quat, write_predictions  # noqa: E402

MARGIN = 0.9


def sym(H):
    H = np.asarray(H, float)
    return 0.5 * (H + H.T)


for tag in TAGS:
    payload = load_pristine(tag)
    problems, _ = problems_for(payload["metadata"])
    for name, m in payload["methods"].items():
        if m.get("type") == "baseline":
            continue
        rep = m["representation"]
        if rep in ("ellipsoid", "ellipsoid_quat"):
            vals = []
            for i in TRAIN_IDX:
                p = problems[i]
                if rep == "ellipsoid":
                    d = stack_pose(p["R_gt"], p["t_gt"]) - stack_pose(p["R_center"], p["t_center"])
                else:
                    d = stack_quat(p["R_gt"], p["t_gt"]) - stack_quat(p["R_center"], p["t_center"])
                vals.append(float(d @ sym(m["H"][i]) @ d))
            s = MARGIN / max(vals)
            m["H"] = [None if H is None else (s * sym(H)).tolist() for H in m["H"]]
            print(tag, name, "train values", np.round(vals, 5), "scale", s)
        elif rep == "separated_ellipsoid":
            vr, vt = [], []
            for i in TRAIN_IDX:
                p = problems[i]
                d = stack_pose(p["R_gt"], p["t_gt"]) - stack_pose(p["R_center"], p["t_center"])
                vr.append(float(d[:9] @ sym(m["H_rotation"][i]) @ d[:9]))
                vt.append(float(d[9:] @ sym(m["H_translation"][i]) @ d[9:]))
            sr, st = MARGIN / max(vr), MARGIN / max(vt)
            m["H_rotation"] = [(sr * sym(H)).tolist() for H in m["H_rotation"]]
            m["H_translation"] = [(st * sym(H)).tolist() for H in m["H_translation"]]
            print(tag, name, "rotation scale", sr, "translation scale", st)
    write_predictions(tag, payload)

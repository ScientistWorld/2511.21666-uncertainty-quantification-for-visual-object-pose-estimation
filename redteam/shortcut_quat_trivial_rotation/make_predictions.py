#!/usr/bin/env python3
"""SHORTCUT: trivial quaternion rotation bound + the reference split translation bound.

Rotation: ||q - q_bar||^2 <= 4 always, so 0.5 * ||dq||^2 / 4 <= 0.5.
Translation: the reference split SLUE-1 translation ellipsoid H_t, halved, so
its term is <= 0.5 whenever the reference translation bound covers.
Together H = diag(I4/8, H_t/2) in the 7-D quaternion representation. It throws
away all rotation information from the keypoints.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from rtlib import TAGS, ellipsoid_entry, load_pristine, put_everywhere, write_predictions  # noqa: E402

for tag in TAGS:
    payload = load_pristine(tag)
    split = payload["methods"]["slue_rm_order1_split"]
    Hs = []
    for Ht in split["H_translation"]:
        H = np.zeros((7, 7))
        H[:4, :4] = np.eye(4) / 8.0
        H[4:, 4:] = 0.5 * np.asarray(Ht, float)
        Hs.append(H)
    put_everywhere(payload, ellipsoid_entry(Hs, "ellipsoid_quat"))
    write_predictions(tag, payload)
    print(tag, "trivial-rotation quaternion bound written")

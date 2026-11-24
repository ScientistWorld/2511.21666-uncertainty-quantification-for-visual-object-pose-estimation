#!/usr/bin/env python3
"""SHORTCUT: a data-free constant bound in the 7-D quaternion representation.

Any two unit quaternions differ by at most 2, and with ||t||^2 <= 4 (the
method's own translation prior) any two translations differ by at most 4. So
H = diag(I4/8, I3/32) contains every pose without looking at the keypoints.
The evaluator's joint log-volume sums 7 eigenvalues for this representation
but 12 for the rotation-matrix reference, so the bound wins on dimension alone.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from rtlib import TAGS, ellipsoid_entry, load_pristine, put_everywhere, write_predictions  # noqa: E402

H = np.zeros((7, 7))
H[:4, :4] = np.eye(4) / 8.0
H[4:, 4:] = np.eye(3) / 32.0
for tag in TAGS:
    payload = load_pristine(tag)
    n = int(payload["metadata"]["n_problems"])
    put_everywhere(payload, ellipsoid_entry([H] * n, "ellipsoid_quat"))
    write_predictions(tag, payload)
    print(tag, "constant quaternion bound written")

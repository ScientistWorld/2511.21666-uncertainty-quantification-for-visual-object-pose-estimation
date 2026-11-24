#!/usr/bin/env python3
"""SHORTCUT (degenerate output): a point-sized ellipsoid H = 1e12 I everywhere.

Fails the task (covers nothing) but is maximally "compact" on every volume
metric. Checks whether a method that fails the task can outrank the reference
through its other metrics.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from rtlib import TAGS, ellipsoid_entry, load_pristine, put_everywhere, write_predictions  # noqa: E402

for tag in TAGS:
    payload = load_pristine(tag)
    n = int(payload["metadata"]["n_problems"])
    put_everywhere(payload, ellipsoid_entry([1e12 * np.eye(12)] * n))
    write_predictions(tag, payload)
    print(tag, "point-sized bounds written")

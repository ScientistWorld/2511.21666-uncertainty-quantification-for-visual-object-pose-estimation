#!/usr/bin/env python3
"""Method entry point: read a problems file, write certified pose-uncertainty bounds.

Called by the evaluators as `bash scripts/predict.sh <problems.json> <predictions.json>`.
The reference method is second-order SLUE in quaternion form (paper Sec. V-C,
App. D), emitted under the entry name `slue_quat_order2`. Every bound carries
the SDP multipliers as its containment certificate (briefing/evaluation.md).

Variants (used by the hardening checks; select with --variant or SLUE_VARIANT):
  sos2          joint second-order SLUE, quaternion form (reference)
  sos2_split    second-order SLUE with separate rotation/translation objectives (App. E-C)
  order1        joint first-order SLUE, rotation-matrix form, paper constraint set (with products)
  order1_noprod first-order SLUE without the pairwise backprojection products
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import slue_6d  # noqa: E402


def solve_one(problem: dict, variant: str, tbound: float, radius_scale: float):
    if variant == "sos2":
        bound, status, info = slue_6d.slue_quat_order2(problem, tbound=tbound, radius_scale=radius_scale)
        if bound is None:  # numerical failure: fall back to the certified first-order bound
            bound, st1, info = slue_6d.slue_rm_order1(problem, tbound=tbound, products=True,
                                                      radius_scale=radius_scale)
            status = f"{status}|fallback_order1:{st1}"
    elif variant == "sos2_split":
        bound, status, info = slue_6d.slue_quat_order2_split(problem, tbound=tbound, radius_scale=radius_scale)
    elif variant == "order1":
        bound, status, info = slue_6d.slue_rm_order1(problem, tbound=tbound, products=True, radius_scale=radius_scale)
    elif variant == "order1_noprod":
        bound, status, info = slue_6d.slue_rm_order1(problem, tbound=tbound, products=False,
                                                     radius_scale=radius_scale)
    elif variant == "order1_split":
        bound, status, info = slue_6d.slue_rm_order1_split(problem, tbound=tbound, products=True,
                                                           radius_scale=radius_scale)
    else:
        raise ValueError(f"unknown variant {variant!r}")
    return bound, status, info


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--problems", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--variant", default=os.environ.get("SLUE_VARIANT", "sos2"))
    parser.add_argument("--entry-name", default=os.environ.get("SLUE_ENTRY_NAME", "slue_quat_order2"))
    parser.add_argument("--radius-scale", type=float, default=float(os.environ.get("SLUE_RADIUS_SCALE", "1.0")))
    parser.add_argument("--tbound", type=float, default=None,
                        help="override the problem's translation prior (default: use the file's tbound)")
    args = parser.parse_args()

    with open(args.problems) as f:
        spec = json.load(f)
    problems = spec["problems"]
    tbound = float(args.tbound if args.tbound is not None else spec.get("tbound", 100.0))

    bounds, statuses, times = [], [], []
    for k, problem in enumerate(problems):
        t0 = time.perf_counter()
        try:
            bound, status, _ = solve_one(problem, args.variant, tbound, args.radius_scale)
        except Exception as exc:  # a failed solve is a null bound, never a crash
            bound, status = None, f"error:{type(exc).__name__}:{exc}"
        dt = time.perf_counter() - t0
        bounds.append(bound)
        statuses.append(status)
        times.append(dt)
        print(f"[{args.variant}] alpha={spec.get('alpha')} {k + 1}/{len(problems)} "
              f"status={status} time={dt:.2f}s", flush=True)

    out = {
        "methods": {
            args.entry_name: {
                "bounds": bounds,
                "_statuses": statuses,
                "_solve_seconds": times,
                "_variant": args.variant,
            }
        }
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(out, f)
    n_ok = sum(b is not None for b in bounds)
    print(f"[{args.variant}] wrote {n_ok}/{len(bounds)} bounds, "
          f"median solve {np.median(times) if times else 0:.2f}s", flush=True)


if __name__ == "__main__":
    main()

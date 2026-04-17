#!/usr/bin/env python3
"""Run first-order SLUE on the synthetic pose benchmark and save predictions."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data"))
sys.path.insert(0, str(ROOT / "method"))

import slue_6d
import synthetic_pose


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="checkpoints/synthetic_predictions.json")
    parser.add_argument("--n-problems", type=int, default=12)
    parser.add_argument("--num-keypoints", type=int, default=8)
    parser.add_argument("--noise-std", type=float, default=5.0)
    parser.add_argument("--center-noise-std", type=float, default=0.05)
    parser.add_argument("--object-scale", type=float, default=0.12)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--n-calibration", type=int, default=200)
    parser.add_argument("--calibration-seed", type=int, default=1000)
    parser.add_argument("--eval-seed", type=int, default=2000)
    parser.add_argument("--tbound", type=float, default=4.0)
    parser.add_argument("--method-name", default="slue_rm_order1")
    parser.add_argument("--split-method-name", default="slue_rm_order1_split")
    parser.add_argument("--backprojection-products", action="store_true")
    parser.add_argument("--run-split", action="store_true")
    parser.add_argument("--run-sos2", action="store_true")
    parser.add_argument(
        "--sos2-only",
        action="store_true",
        help="Append only the SOS2 result, leaving existing first-order predictions intact.",
    )
    return parser.parse_args()


def metadata(args: argparse.Namespace) -> dict:
    return {
        "n_problems": args.n_problems,
        "num_keypoints": args.num_keypoints,
        "noise_std": args.noise_std,
        "center_noise_std": args.center_noise_std,
        "object_scale": args.object_scale,
        "alpha": args.alpha,
        "n_calibration": args.n_calibration,
        "calibration_seed": args.calibration_seed,
        "eval_seed": args.eval_seed,
        "tbound": args.tbound,
        "backprojection_products": bool(args.backprojection_products),
    }


def load_existing(path: Path) -> dict:
    if path.exists():
        with path.open() as f:
            return json.load(f)
    return {"metadata": {}, "methods": {}}


def main() -> None:
    args = parse_args()
    if args.sos2_only and not args.run_sos2:
        raise ValueError("--sos2-only requires --run-sos2")

    out_path = ROOT / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Generating {args.n_problems} conformal synthetic problems...")
    problems, radii = synthetic_pose.create_conformal_dataset(
        n_problems=args.n_problems,
        num_keypoints=args.num_keypoints,
        noise_std=args.noise_std,
        center_noise_std=args.center_noise_std,
        object_scale=args.object_scale,
        alpha=args.alpha,
        n_calibration=args.n_calibration,
        calibration_seed=args.calibration_seed,
        eval_seed=args.eval_seed,
    )
    print("Calibrated radii:", np.array2string(radii, precision=3))

    payload = load_existing(out_path)
    payload["metadata"] = metadata(args)

    if not args.sos2_only:
        statuses: list[str] = []
        solve_times: list[float] = []
        hs: list[list[list[float]] | None] = []

        for idx, problem in enumerate(problems, start=1):
            t0 = time.perf_counter()
            try:
                H, status = slue_6d.bounding_ellipse_R_wrapper(
                    problem["center_rm"],
                    problem["y_homog"],
                    problem["r"],
                    problem["b"],
                    problem["K"],
                    tbound=args.tbound,
                    silent=True,
                    include_backprojection_products=args.backprojection_products,
                )
            except Exception as exc:
                H, status = None, f"error:{type(exc).__name__}:{exc}"
            elapsed = time.perf_counter() - t0

            statuses.append(str(status))
            solve_times.append(float(elapsed))
            hs.append(np.asarray(H, dtype=float).tolist() if H is not None else None)
            print(f"SLUE {idx}/{len(problems)} status={status} time={elapsed:.3f}s", flush=True)

        payload.setdefault("methods", {})[args.method_name] = {
            "type": "proposed",
            "representation": "ellipsoid",
            "statuses": statuses,
            "solve_times": solve_times,
            "H": hs,
        }

        if args.run_split:
            rot_statuses: list[str] = []
            trans_statuses: list[str] = []
            split_times: list[float] = []
            h_rot: list[list[list[float]] | None] = []
            h_trans: list[list[list[float]] | None] = []

            for idx, problem in enumerate(problems, start=1):
                t0 = time.perf_counter()
                try:
                    H_r, H_t, status_r, status_t = slue_6d.bounding_ellipse_R_separated_wrapper(
                        problem["center_rm"],
                        problem["y_homog"],
                        problem["r"],
                        problem["b"],
                        problem["K"],
                        tbound=args.tbound,
                        silent=True,
                        include_backprojection_products=args.backprojection_products,
                    )
                except Exception as exc:
                    H_r, H_t = None, None
                    status_r = status_t = f"error:{type(exc).__name__}:{exc}"
                elapsed = time.perf_counter() - t0

                rot_statuses.append(str(status_r))
                trans_statuses.append(str(status_t))
                split_times.append(float(elapsed))
                h_rot.append(np.asarray(H_r, dtype=float).tolist() if H_r is not None else None)
                h_trans.append(np.asarray(H_t, dtype=float).tolist() if H_t is not None else None)
                print(
                    f"SLUE split {idx}/{len(problems)} "
                    f"rotation={status_r} translation={status_t} time={elapsed:.3f}s",
                    flush=True,
                )

            payload["methods"][args.split_method_name] = {
                "type": "proposed",
                "representation": "separated_ellipsoid",
                "rotation_statuses": rot_statuses,
                "translation_statuses": trans_statuses,
                "solve_times": split_times,
                "H_rotation": h_rot,
                "H_translation": h_trans,
            }

        with out_path.open("w") as f:
            json.dump(payload, f, indent=2)
        print(f"Wrote {out_path}")

    # --- Second-order quaternion SOS relaxation (optional) ---
    if args.run_sos2:
        sos2_name = "slue_quat_order2"
        sos2_statuses: list[str] = []
        sos2_times: list[float] = []
        sos2_hs: list[list[list[float]] | None] = []

        for idx, problem in enumerate(problems, start=1):
            t0 = time.perf_counter()
            try:
                H2, status2 = slue_6d.bounding_ellipse_q_sos2_wrapper(
                    problem["center_q"],
                    problem["y_homog"],
                    problem["r"],
                    problem["b"],
                    problem["K"],
                    tbound=args.tbound,
                    silent=True,
                )
            except Exception as exc:
                H2, status2 = None, f"error:{type(exc).__name__}:{exc}"
            elapsed = time.perf_counter() - t0

            sos2_statuses.append(str(status2))
            sos2_times.append(float(elapsed))
            sos2_hs.append(np.asarray(H2, dtype=float).tolist() if H2 is not None else None)
            print(
                f"SLUE-SOS2 {idx}/{len(problems)} status={status2} time={elapsed:.3f}s",
                flush=True,
            )

        payload = load_existing(out_path)
        payload["metadata"] = metadata(args)
        payload.setdefault("methods", {})[sos2_name] = {
            "type": "proposed",
            "representation": "ellipsoid_quat",
            "statuses": sos2_statuses,
            "solve_times": sos2_times,
            "H": sos2_hs,
        }
        with out_path.open("w") as f:
            json.dump(payload, f, indent=2)
        print(f"Updated {out_path} with {sos2_name}")


if __name__ == "__main__":
    main()

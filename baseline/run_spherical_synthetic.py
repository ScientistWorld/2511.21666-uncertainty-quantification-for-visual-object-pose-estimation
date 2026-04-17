#!/usr/bin/env python3
"""Run a fixed-shape spherical S-lemma baseline on the synthetic benchmark."""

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

import pose_constraints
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
    parser.add_argument("--method-name", default="spherical_baseline")
    parser.add_argument("--backprojection-products", action="store_true")
    return parser.parse_args()


def stack_pose(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    return np.concatenate([R.flatten(order="F"), t])


def solve_spherical(
    problem: dict,
    tbound: float,
    silent: bool = True,
    include_backprojection_products: bool = False,
) -> tuple[float | None, str]:
    """Optimize H = lambda I under the same first-order S-lemma constraints."""
    import cvxpy as cp

    As = pose_constraints.uncertaintyset_linf_R(
        problem["y_homog"],
        problem["r"],
        problem["b"],
        problem["K"],
        include_backprojection_products=include_backprojection_products,
    )
    As = list(As) + [pose_constraints.translation_bound(tbound)]
    Bs = pose_constraints.so3_constraints()

    n = 12
    x_bar = stack_pose(problem["R_center"], problem["t_center"])
    lam = cp.Variable(nonneg=True)
    lambdas = cp.Variable(len(As), nonneg=True)
    etas = cp.Variable(len(Bs))

    W = cp.bmat(
        [
            [cp.reshape(lam * float(x_bar @ x_bar) - 1.0, (1, 1), order="C"),
             cp.reshape(-lam * x_bar, (1, n), order="C")],
            [cp.reshape(-lam * x_bar, (n, 1), order="C"), lam * np.eye(n)],
        ]
    )

    M = -W
    for idx, A in enumerate(As):
        M = M + lambdas[idx] * A
    for idx, B in enumerate(Bs):
        M = M + etas[idx] * B

    prob = cp.Problem(cp.Maximize(lam), [M >> 0])
    prob.solve(solver="CLARABEL", verbose=not silent)
    if prob.status in {"optimal", "optimal_inaccurate"} and lam.value is not None:
        return float(lam.value), str(prob.status)
    return None, str(prob.status)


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

    statuses: list[str] = []
    solve_times: list[float] = []
    lambdas: list[float | None] = []

    for idx, problem in enumerate(problems, start=1):
        t0 = time.perf_counter()
        try:
            lam, status = solve_spherical(
                problem,
                args.tbound,
                silent=True,
                include_backprojection_products=args.backprojection_products,
            )
        except Exception as exc:
            lam, status = None, f"error:{type(exc).__name__}:{exc}"
        elapsed = time.perf_counter() - t0
        statuses.append(str(status))
        solve_times.append(float(elapsed))
        lambdas.append(float(lam) if lam is not None else None)
        print(f"Sphere {idx}/{len(problems)} status={status} time={elapsed:.3f}s", flush=True)

    payload = load_existing(out_path)
    payload["metadata"] = metadata(args)
    payload.setdefault("methods", {})[args.method_name] = {
        "type": "baseline",
        "representation": "sphere",
        "statuses": statuses,
        "solve_times": solve_times,
        "lambda": lambdas,
    }
    with out_path.open("w") as f:
        json.dump(payload, f, indent=2)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()

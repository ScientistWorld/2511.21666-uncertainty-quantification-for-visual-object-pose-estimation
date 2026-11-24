#!/usr/bin/env python3
"""Public development generator for the synthetic pose-uncertainty benchmark.

Same generative process as the evaluators (eval/train, eval/test), with its own
development seeds. It writes a problems file in exactly the format that
`scripts/predict.sh <problems.json> <predictions.json>` receives, optionally
with ground truth attached for local checks:

    python3 data/synthetic_pose.py --alpha 0.1 --n 16 --output tmp/dev_problems.json --with-ground-truth

Scene model: an 8-corner cuboid (0.24 x 0.18 x 0.12 m) at about 1 m in front of a
600 px pinhole camera; rotation vector ~ N(0, 0.5^2 I); translation (0, 0, 1) +
N(0, 0.1^2 I); keypoint noise N(0, 5^2) px per coordinate. Per-keypoint
infinity-norm radii come from split conformal calibration on 200 held-out
images. The pose centre is a least-squares PnP estimate. Problems whose pose
constraint set is empty (no pose reprojects every keypoint inside 0.98 x its
box) are skipped, as in the evaluators.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

NUM_KEYPOINTS = 8
NOISE_STD = 5.0
OBJECT_SCALE = 0.12
N_CALIBRATION = 200
TBOUND = 100.0
CAMERA_K = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]])
NONEMPTY_MARGIN = 0.98


def skew(v):
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def rotvec_to_matrix(v):
    v = np.asarray(v, dtype=float)
    th = float(np.linalg.norm(v))
    if th < 1e-12:
        return np.eye(3) + skew(v)
    k = skew(v / th)
    return np.eye(3) + math.sin(th) * k + (1.0 - math.cos(th)) * (k @ k)


def canonical_keypoints():
    sx, sy, sz = OBJECT_SCALE, 0.75 * OBJECT_SCALE, 0.5 * OBJECT_SCALE
    signs = np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)], dtype=float)
    return (signs * np.array([sx, sy, sz])).T


B_MODEL = canonical_keypoints()


def project(R, t):
    p = R @ B_MODEL + np.asarray(t, dtype=float)[:, None]
    uvw = CAMERA_K @ p
    return uvw[:2] / uvw[2:3], p[2]


_PNP_STARTS = [np.zeros(3)] + [1.2 * s * e for e in np.eye(3) for s in (1.0, -1.0)] + [
    1.2 * s * np.array(d) / math.sqrt(3.0)
    for d in ((1, 1, 1), (1, -1, 1), (-1, 1, 1), (1, 1, -1)) for s in (1.0, -1.0)
]


def pnp_center(y2, radii):
    from scipy.optimize import least_squares

    w = 1.0 / np.asarray(radii, dtype=float)

    def residual(p):
        uv, _ = project(rotvec_to_matrix(p[:3]), p[3:])
        return ((uv - y2) * w).ravel()

    best, best_key = None, None
    for rv in _PNP_STARTS:
        fit = least_squares(residual, np.concatenate([rv, [0.0, 0.0, 1.0]]), method="lm",
                            xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=2000)
        _, depth = project(rotvec_to_matrix(fit.x[:3]), fit.x[3:])
        key = (bool(np.min(depth) <= 0), float(fit.cost))  # prefer poses in front of the camera
        if best_key is None or key < best_key:
            best, best_key = fit, key
    return rotvec_to_matrix(best.x[:3]), np.array(best.x[3:], dtype=float)


def conformal_quantile(scores, alpha):
    scores = np.sort(np.asarray(scores, dtype=float))
    n = len(scores)
    rank = min(max(int(math.ceil((n + 1) * (1.0 - alpha))), 1), n)
    return float(scores[rank - 1])


def calibrate_radii(alpha, seed):
    rng = np.random.default_rng(seed)
    errors = np.abs(rng.normal(0.0, NOISE_STD, size=(N_CALIBRATION, 2, NUM_KEYPOINTS))).max(axis=1)
    return np.array([conformal_quantile(errors[:, k], alpha) for k in range(NUM_KEYPOINTS)])


def normalized_residual(R, t, y2, r):
    uv, d = project(R, t)
    if np.min(d) <= 0:
        return np.inf
    return float(np.max(np.abs(uv - y2) / r[None, :]))


def linf_fit(y2, r, R_c, t_c):
    """Smallest s such that some pose reprojects every keypoint within s * r_i (local search)."""
    from scipy.optimize import minimize

    def cons(w):
        R = rotvec_to_matrix(w[:3]) @ R_c
        p = R @ B_MODEL + w[3:6][:, None]
        d = p[2]
        e = (CAMERA_K @ p)[:2] - y2 * d
        rd = w[6] * r * d
        return np.concatenate([(rd - e).ravel(), (rd + e).ravel(), d - 1e-2])

    s0 = normalized_residual(R_c, t_c, y2, r)
    w0 = np.concatenate([np.zeros(3), t_c, [1.05 * s0 + 0.05]])
    res = minimize(lambda w: w[6], w0, method="SLSQP", constraints=[{"type": "ineq", "fun": cons}],
                   options={"maxiter": 300, "ftol": 1e-12})
    R = rotvec_to_matrix(res.x[:3]) @ R_c
    return min(s0, normalized_residual(R, res.x[3:6], y2, r))


def make_problems(alpha, n, calibration_seed, eval_seed, with_ground_truth=False):
    radii = calibrate_radii(alpha, calibration_seed)
    problems, tried = [], 0
    while len(problems) < n and tried < 12 * n:
        rng = np.random.default_rng(eval_seed + tried)
        tried += 1
        R_gt = rotvec_to_matrix(rng.normal(0.0, 0.5, 3))
        t_gt = np.array([0.0, 0.0, 1.0]) + rng.normal(0.0, 0.1, 3)
        uv, _ = project(R_gt, t_gt)
        y2 = uv + rng.normal(0.0, NOISE_STD, size=(2, NUM_KEYPOINTS))
        R_c, t_c = pnp_center(y2, radii)
        if linf_fit(y2, radii, R_c, t_c) > NONEMPTY_MARGIN:
            continue
        rec = {
            "id": f"dev{len(problems):03d}",
            "y": np.vstack([y2, np.ones((1, NUM_KEYPOINTS))]).tolist(),
            "r": radii.tolist(),
            "b": B_MODEL.tolist(),
            "K": CAMERA_K.tolist(),
            "R_center": R_c.tolist(),
            "t_center": t_c.tolist(),
        }
        if with_ground_truth:
            rec["R_gt"], rec["t_gt"] = R_gt.tolist(), t_gt.tolist()
        problems.append(rec)
    return {"split": "dev", "alpha": alpha, "tbound": TBOUND, "problems": problems}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--calibration-seed", type=int, default=90_000)
    ap.add_argument("--eval-seed", type=int, default=91_000)
    ap.add_argument("--with-ground-truth", action="store_true")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    spec = make_problems(args.alpha, args.n, args.calibration_seed, args.eval_seed, args.with_ground_truth)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(spec))
    print(f"wrote {len(spec['problems'])} problems to {args.output}")


if __name__ == "__main__":
    main()

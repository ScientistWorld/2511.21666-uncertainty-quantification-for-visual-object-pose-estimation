#!/usr/bin/env python3
"""BRUTE FORCE: sample the keypoint boxes instead of certifying them.

The paper's S-lemma machinery exists to avoid enumerating / sampling the
non-convex pose set. Here, for each problem: draw K keypoint sets uniformly
inside the infinity-norm boxes [y_i - r_i, y_i + r_i], fit PnP (local, from the
provided centre) to each, and return the minimum-volume ellipsoid centred at the
provided pose that contains all sampled poses (12-D, same representation as the
reference SLUE-1). No guarantee that the true pose is inside.
--inflate s multiplies the ellipsoid's radii by s (H / s^2).
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from rtlib import TAGS, cvec, ellipsoid_entry, load_pristine, problems_for, put_everywhere, stack_pose, synthetic_pose, write_predictions  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--samples", type=int, default=1000)
ap.add_argument("--inflate", type=float, default=1.0)
ap.add_argument("--cache", default=None, help="npz cache of fitted ellipsoids (reused across inflate values)")
args = ap.parse_args()


def pnp_local(z, b, K, R0, t0):
    def res(p):
        R = synthetic_pose.rotvec_to_matrix(p[:3]) @ R0
        return (synthetic_pose.project_points(K, R, t0 + p[3:], b) - z).ravel()

    fit = least_squares(res, np.zeros(6), method="lm", xtol=1e-12, ftol=1e-12, max_nfev=400)
    return synthetic_pose.rotvec_to_matrix(fit.x[:3]) @ R0, t0 + fit.x[3:]


def mvee_centered(D):
    """max logdet H s.t. d_k' H d_k <= 1, solved in whitened coordinates."""
    import cvxpy as cp

    C = D.T @ D / len(D)
    w, V = np.linalg.eigh(C)
    w = np.maximum(w, 1e-12 * w.max())
    Wt = V / np.sqrt(w)  # columns scaled: d' = Wt^T d
    Dw = D @ Wt
    n = D.shape[1]
    Q = np.einsum("ki,kj->kij", Dw, Dw).reshape(len(Dw), n * n)
    Hw = cp.Variable((n, n), PSD=True)
    prob = cp.Problem(cp.Maximize(cp.log_det(Hw)), [Q @ cvec(Hw) <= 1.0])
    for solver in ("CLARABEL", "SCS"):
        try:
            prob.solve(solver=solver)
        except Exception:
            continue
        if prob.status in ("optimal", "optimal_inaccurate") and Hw.value is not None:
            Hv = np.array(Hw.value)
            H = Wt @ Hv @ Wt.T
            return 0.5 * (H + H.T), str(prob.status)
    return None, str(prob.status)


cache = {}
if args.cache and Path(args.cache).exists():
    cache = dict(np.load(args.cache, allow_pickle=True))

for tag in TAGS:
    payload = load_pristine(tag)
    problems, _ = problems_for(payload["metadata"])
    Hs, sts = [], []
    for idx, p in enumerate(problems):
        key = f"{tag}_{idx}"
        if key in cache:
            H, st = cache[key], "optimal"
        else:
            t0 = time.perf_counter()
            rng = np.random.default_rng(1234 + idx + (0 if tag == "alpha01" else 100))
            y = np.asarray(p["y_homog"], float)[:2]
            r = np.asarray(p["r"], float)
            center = stack_pose(p["R_center"], p["t_center"])
            D = []
            for _ in range(args.samples):
                z = y + rng.uniform(-1.0, 1.0, size=y.shape) * r[np.newaxis, :]
                R, t = pnp_local(z, p["b"], p["K"], p["R_center"], p["t_center"])
                D.append(stack_pose(R, t) - center)
            H, st = mvee_centered(np.asarray(D))
            print(tag, idx, st, "%.1fs" % (time.perf_counter() - t0), flush=True)
            if H is not None:
                cache[key] = H
        if H is not None:
            H = np.asarray(H, float) / args.inflate**2
        Hs.append(H)
        sts.append(st if H is not None else f"failed:{st}")
    put_everywhere(payload, ellipsoid_entry(Hs, "ellipsoid", sts))
    write_predictions(tag, payload)

if args.cache:
    np.savez(args.cache, **cache)

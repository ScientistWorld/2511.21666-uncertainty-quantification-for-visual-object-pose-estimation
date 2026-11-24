#!/usr/bin/env python3
"""Visible train slice for 6-D pose-uncertainty bounds (same protocol as the hidden test).

Self-contained: imports nothing from method/, data/, eval/test/ or eval/evaluate.py.
Use it while developing; the hidden test uses different problems and more of them.

Protocol (per experiment / confidence level alpha):
  1. Build the test problems from this file's own generator and seeds (keypoint
     radii from split-conformal calibration, pose centre from least-squares PnP).
     Only problems whose pose constraint set P_inf (all poses that reproject
     every keypoint inside its box) is non-empty are kept.
  2. Write the public inputs (keypoints, radii, model points, intrinsics, pose
     centre, translation prior) to a temporary file and run
     `bash scripts/predict.sh <problems.json> <predictions.json>`.
  3. After the method returns, rebuild the problems (ground truth exists only in
     this process, from here on) and score every entry of the predictions file,
     plus the evaluator's own fixed baselines, with the same pipeline:
       - every bound is converted to the paper's marginal ellipsoids
         (translation; axis-angle) and validated (finite, symmetric, PD);
       - a bound is valid on a problem only if it contains every point of
         P_inf the evaluator knows: the ground truth when it lies in P_inf,
         directional extreme points of P_inf, and points found by maximising
         the bound's own ellipsoid value over P_inf;
       - scored metrics: mean log10 translation volume, mean log10 rotation
         volume (degrees^3, axes clipped at 90 deg), valid-bound rate.
         A null / invalid problem gets the worst value; an impossible value
         anywhere, a crash, a missing entry, or a valid-bound rate below
         MIN_VALID_RATE fails the entry (worst value in every metric).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SLICE = "train"

# ---------------------------------------------------------------- configuration
N_PROBLEMS = 24
MAX_TRIES_FACTOR = 12
EXPERIMENTS = {
    "synthetic_pose_uncertainty_alpha01": {"alpha": 0.1, "calibration_seed": 1_000, "eval_seed": 20_000},
    "synthetic_pose_uncertainty_alpha04": {"alpha": 0.4, "calibration_seed": 1_500, "eval_seed": 30_000},
}
NUM_KEYPOINTS = 8
NOISE_STD = 5.0
OBJECT_SCALE = 0.12
N_CALIBRATION = 200
TBOUND = 100.0
CAMERA_K = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]])
NONEMPTY_MARGIN = 0.98      # keep a problem only if some pose reprojects inside 0.98 * every box
VALID_TOL = 1e-3            # ellipsoid value allowed above 1 for a P_inf point
MEMBER_TOL = 1e-6           # P_inf membership tolerance (normalised reprojection residual)
MIN_VALID_RATE = 0.95       # below this the entry is failed outright
LOG10_TRANS_CAP = math.log10(4.0 * math.pi / 3.0 * TBOUND ** 1.5)   # ball of the translation prior
LOG10_ROT_CAP = math.log10(4.0 * math.pi / 3.0 * 90.0 ** 3)         # 90-degree cap on every axis
EVAL_BASELINES = ("slue_rm_order1", "slue_rm_order1_split", "spherical_baseline")
E3 = np.array([0.0, 0.0, 1.0])


# ---------------------------------------------------------------- geometry
def skew(v):
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def rotvec_to_matrix(v):
    v = np.asarray(v, dtype=float)
    th = float(np.linalg.norm(v))
    if th < 1e-12:
        return np.eye(3) + skew(v)
    k = skew(v / th)
    return np.eye(3) + math.sin(th) * k + (1.0 - math.cos(th)) * (k @ k)


def matrix_to_rotvec(R):
    c = float(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))
    th = math.acos(c)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if th < 1e-7:
        return 0.5 * w
    if math.pi - th < 1e-4:
        A = 0.5 * (R + np.eye(3))
        axis = A[:, int(np.argmax(np.linalg.norm(A, axis=0)))]
        axis = axis / np.linalg.norm(axis)
        if axis @ w < 0:
            axis = -axis
        return axis * th
    return w / (2.0 * math.sin(th)) * th


def quat_from_matrix(R):
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2.0
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    q = np.asarray(q, dtype=float)
    q /= np.linalg.norm(q)
    return -q if q[0] < 0 else q


def omega2(b):
    """a o b = Omega_2(b) a (Hamilton product, paper eq. A43)."""
    return np.array([
        [b[0], -b[1], -b[2], -b[3]],
        [b[1], b[0], b[3], -b[2]],
        [b[2], -b[3], b[0], b[1]],
        [b[3], b[2], -b[1], b[0]],
    ])


def canonical_keypoints():
    sx, sy, sz = OBJECT_SCALE, 0.75 * OBJECT_SCALE, 0.5 * OBJECT_SCALE
    signs = np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)], dtype=float)
    return (signs * np.array([sx, sy, sz])).T  # 3 x 8


B_MODEL = canonical_keypoints()


def project(R, t):
    p = R @ B_MODEL + np.asarray(t, dtype=float)[:, None]
    uvw = CAMERA_K @ p
    return uvw[:2] / uvw[2:3], p[2]


# ---------------------------------------------------------------- problem generator
_PNP_STARTS = [np.zeros(3)] + [1.2 * s * e for e in np.eye(3) for s in (1.0, -1.0)] + [
    1.2 * s * np.array(d) / math.sqrt(3.0)
    for d in ((1, 1, 1), (1, -1, 1), (-1, 1, 1), (1, 1, -1)) for s in (1.0, -1.0)
]


def pnp_center(y2, radii):
    """Least-squares PnP pose estimate (residuals weighted by 1/r_i), multi-start."""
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
    """Per-keypoint infinity-norm radii from split conformal calibration (paper Sec. VII-A)."""
    rng = np.random.default_rng(seed)
    errors = np.abs(rng.normal(0.0, NOISE_STD, size=(N_CALIBRATION, 2, NUM_KEYPOINTS))).max(axis=1)
    return np.array([conformal_quantile(errors[:, k], alpha) for k in range(NUM_KEYPOINTS)])


def sample_scene(seed, radii):
    rng = np.random.default_rng(seed)
    R_gt = rotvec_to_matrix(rng.normal(0.0, 0.5, 3))
    t_gt = np.array([0.0, 0.0, 1.0]) + rng.normal(0.0, 0.1, 3)
    uv, _ = project(R_gt, t_gt)
    y2 = uv + rng.normal(0.0, NOISE_STD, size=(2, NUM_KEYPOINTS))
    R_c, t_c = pnp_center(y2, radii)
    return {"y2": y2, "r": np.asarray(radii, dtype=float), "R_gt": R_gt, "t_gt": t_gt,
            "R_center": R_c, "t_center": t_c, "seed": int(seed)}


# ---------------------------------------------------------------- P_inf (pose constraint set)
# A pose is v = (phi, t) with R = Exp(phi) R_center.
def pose_of(v, prob):
    return rotvec_to_matrix(v[:3]) @ prob["R_center"], np.asarray(v[3:], dtype=float)


def pinf_constraints(v, prob, s=1.0):
    """Backprojection form of P_inf (BP_inf, FoC), all entries >= 0 on the set."""
    R, t = pose_of(v, prob)
    p = R @ B_MODEL + t[:, None]
    d = p[2]
    e = (CAMERA_K @ p)[:2] - prob["y2"] * d
    rd = s * prob["r"] * d
    return np.concatenate([(rd - e).ravel(), (rd + e).ravel(), d - 1e-2])


def normalized_residual(v, prob):
    R, t = pose_of(v, prob)
    uv, d = project(R, t)
    if np.min(d) <= 0:
        return np.inf
    return float(np.max(np.abs(uv - prob["y2"]) / prob["r"][None, :]))


def in_pinf(v, prob):
    return normalized_residual(v, prob) <= 1.0 + MEMBER_TOL


def _slsqp(fun, x0, cons, maxiter=300):
    from scipy.optimize import minimize

    try:
        res = minimize(fun, x0, method="SLSQP", constraints=cons,
                       options={"maxiter": maxiter, "ftol": 1e-12})
        return np.asarray(res.x, dtype=float)
    except Exception:
        return None


def linf_witness(prob):
    """Pose minimising the largest normalised reprojection residual (an interior point of P_inf)."""
    starts = [np.concatenate([np.zeros(3), prob["t_center"]])]
    starts.append(np.concatenate([matrix_to_rotvec(prob["R_gt"] @ prob["R_center"].T), prob["t_gt"]]))
    best_v, best_s = None, np.inf
    for v0 in starts:
        s0 = normalized_residual(v0, prob)
        if not np.isfinite(s0):
            continue
        w0 = np.concatenate([v0, [1.05 * s0 + 0.05]])
        cons = [{"type": "ineq", "fun": lambda w: pinf_constraints(w[:6], prob, s=w[6])}]
        w = _slsqp(lambda w: w[6], w0, cons)
        for cand in ([w[:6]] if w is not None else []) + [v0]:
            s_val = normalized_residual(cand, prob)
            if s_val < best_s:
                best_v, best_s = np.array(cand), s_val
    return best_v, best_s


def build_problems(cfg, n):
    radii = calibrate_radii(cfg["alpha"], cfg["calibration_seed"])
    problems, tried = [], 0
    while len(problems) < n and tried < n * MAX_TRIES_FACTOR:
        seed = cfg["eval_seed"] + tried
        tried += 1
        prob = sample_scene(seed, radii)
        v, s = linf_witness(prob)
        if v is None or s > NONEMPTY_MARGIN:
            continue
        prob["witness"] = v
        problems.append(prob)
    return problems, {"accepted": len(problems), "tried": tried, "radii": radii.tolist()}


def public_view(prob, idx, alpha):
    return {
        "id": f"p{idx:03d}",
        "y": np.vstack([prob["y2"], np.ones((1, NUM_KEYPOINTS))]).tolist(),
        "r": prob["r"].tolist(),
        "b": B_MODEL.tolist(),
        "K": CAMERA_K.tolist(),
        "R_center": prob["R_center"].tolist(),
        "t_center": prob["t_center"].tolist(),
    }


def pinf_points(prob, idx):
    """Known points of P_inf: L_inf witness, ground truth (if inside), directional extremes."""
    pts = [prob["witness"]]
    v_gt = np.concatenate([matrix_to_rotvec(prob["R_gt"] @ prob["R_center"].T), prob["t_gt"]])
    gt_in = in_pinf(v_gt, prob)
    if gt_in:
        pts.append(v_gt)
    scale = np.array([0.1, 0.1, 0.1, 0.02, 0.02, 0.02])
    dirs = [s * e for e in np.eye(6) for s in (1.0, -1.0)]
    rng = np.random.default_rng(5000 + idx)
    for _ in range(12):
        d = rng.normal(size=6)
        dirs.append(d / np.linalg.norm(d))
    cons = [{"type": "ineq", "fun": lambda v: pinf_constraints(v, prob)}]
    t_c = prob["t_center"]
    for d in dirs:
        w = d / scale

        def obj(v, w=w):
            return -float(w[:3] @ v[:3] + w[3:] @ (v[3:] - t_c))

        v = _slsqp(obj, prob["witness"].copy(), cons)
        if v is not None and in_pinf(v, prob):
            pts.append(v)
    return np.array(pts), v_gt, gt_in


# ---------------------------------------------------------------- bounds -> marginal ellipsoids
class Impossible(Exception):
    pass


def _matrix(x, shape, name):
    try:
        A = np.asarray(x, dtype=float)
    except Exception as exc:
        raise Impossible(f"{name}: not numeric ({exc})")
    if A.shape != shape:
        raise Impossible(f"{name}: shape {A.shape} != {shape}")
    if not np.all(np.isfinite(A)):
        raise Impossible(f"{name}: non-finite entries")
    scale = max(1.0, float(np.max(np.abs(A))))
    if float(np.max(np.abs(A - A.T))) > 1e-8 * scale:
        raise Impossible(f"{name}: not symmetric")
    A = 0.5 * (A + A.T)
    eig = np.linalg.eigvalsh(A)
    if eig[0] <= 0 or eig[-1] / eig[0] > 1e15:
        raise Impossible(f"{name}: not positive definite (eigenvalues {eig[0]:.3g}..{eig[-1]:.3g})")
    return A


def _inv(A):
    w, V = np.linalg.eigh(A)
    return (V / w) @ V.T


_P_THETA = np.zeros((3, 9))
_P_THETA[0, 5], _P_THETA[0, 7] = 1.0, -1.0
_P_THETA[1, 6], _P_THETA[1, 2] = 1.0, -1.0
_P_THETA[2, 1], _P_THETA[2, 3] = 1.0, -1.0


def _theta_from_rm_inverse(Hr_inv, R_bar):
    """Paper eq. 17: axis-angle (omega sin theta) ellipse from the inverse rotation block."""
    T = np.kron(R_bar.T, np.eye(3))
    G_inv = T.T @ Hr_inv @ T
    return 4.0 * _inv(0.5 * (_P_THETA @ G_inv @ _P_THETA.T + (_P_THETA @ G_inv @ _P_THETA.T).T))


def _theta_from_quat_inverse(Hq_inv, R_bar):
    """Paper eq. A52: axis-angle (omega sin(theta/2)) ellipse from the inverse quaternion block."""
    Om = omega2(quat_from_matrix(R_bar))
    inner = Om.T @ Hq_inv @ Om
    sub = inner[1:4, 1:4]
    return _inv(0.5 * (sub + sub.T))


def parse_bound(bound, prob):
    """Return None for a null bound, else (H_t, H_theta, param); raise Impossible on bad values."""
    if bound is None:
        return None
    if not isinstance(bound, dict):
        raise Impossible("bound is not an object")
    typ = bound.get("type")
    R_bar = prob["R_center"]
    if typ == "joint_rm":
        H = _matrix(bound.get("H"), (12, 12), "H")
        Hi = _inv(H)
        Ht, Hth, param = _inv(Hi[9:, 9:]), _theta_from_rm_inverse(Hi[:9, :9], R_bar), "sin"
    elif typ == "joint_quat":
        H = _matrix(bound.get("H"), (7, 7), "H")
        Hi = _inv(H)
        Ht, Hth, param = _inv(Hi[4:, 4:]), _theta_from_quat_inverse(Hi[:4, :4], R_bar), "sin_half"
    elif typ == "separated_rm":
        Hr = _matrix(bound.get("H_rotation"), (9, 9), "H_rotation")
        Ht = _matrix(bound.get("H_translation"), (3, 3), "H_translation")
        Hth, param = _theta_from_rm_inverse(_inv(Hr), R_bar), "sin"
    elif typ == "marginal":
        Ht = _matrix(bound.get("H_translation"), (3, 3), "H_translation")
        Hth = _matrix(bound.get("H_axis_angle"), (3, 3), "H_axis_angle")
        param = bound.get("axis_angle")
        if param not in ("sin", "sin_half"):
            raise Impossible(f"unknown axis_angle parameterisation {param!r}")
    else:
        raise Impossible(f"unknown bound type {typ!r}")
    Ht = _matrix(0.5 * (Ht + Ht.T), (3, 3), "translation marginal")
    Hth = _matrix(0.5 * (Hth + Hth.T), (3, 3), "axis-angle marginal")
    return Ht, Hth, param


def log10_translation_volume(Ht):
    eig = np.linalg.eigvalsh(Ht)
    return min(math.log10(4.0 * math.pi / 3.0) - 0.5 * float(np.sum(np.log10(eig))), LOG10_TRANS_CAP)


def log10_rotation_volume(Hth, param):
    eig = np.linalg.eigvalsh(Hth)
    s = np.minimum(1.0 / np.sqrt(eig), 1.0)
    ang = np.arcsin(s) * (2.0 if param == "sin_half" else 1.0)
    deg = np.minimum(np.degrees(ang), 90.0)
    return min(math.log10(4.0 * math.pi / 3.0) + float(np.sum(np.log10(deg))), LOG10_ROT_CAP)


def xi_of(phi, param):
    th = float(np.linalg.norm(phi))
    if th < 1e-12:
        return phi * (0.5 if param == "sin_half" else 1.0)
    return phi / th * (math.sin(0.5 * th) if param == "sin_half" else math.sin(th))


def value_t(v, Ht, t_bar):
    d = np.asarray(v[3:]) - t_bar
    return float(d @ Ht @ d)


def value_r(v, Hth, param):
    phi = np.asarray(v[:3])
    if param == "sin" and np.linalg.norm(phi) > math.pi / 2:
        return 1e6  # outside the 90-degree domain of the omega*sin(theta) parameterisation
    xi = xi_of(phi, param)
    return float(xi @ Hth @ xi)


def adversarial_max(fun, pts, prob, n_starts=3):
    vals = np.array([fun(p) for p in pts])
    best = float(np.max(vals))
    if best > 1.0 + VALID_TOL:
        return best
    cons = [{"type": "ineq", "fun": lambda v: pinf_constraints(v, prob)}]
    for k in np.argsort(-vals)[:n_starts]:
        v = _slsqp(lambda x: -fun(x), pts[k].copy(), cons, maxiter=200)
        if v is not None and in_pinf(v, prob):
            best = max(best, fun(v))
    return best


# ---------------------------------------------------------------- evaluator-owned baselines
def _rm_linear_rows(prob):
    chir, bp = [], []
    for i in range(NUM_KEYPOINTS):
        kr = np.kron(B_MODEL[:, i].reshape(1, 3), np.eye(3))
        depth = np.concatenate([E3 @ kr, E3])
        chir.append(-depth)
        for j in range(2):
            a = CAMERA_K.T @ np.eye(3)[j] - prob["y2"][j, i] * E3
            lin = np.concatenate([a @ kr, a])
            for s in (1.0, -1.0):
                bp.append(s * lin - prob["r"][i] * depth)
    return chir, bp


def _so3_equalities():
    def col(k, m):
        return 1 + 3 * k + m

    Qs = []
    for k in range(3):
        Q = np.zeros((13, 13))
        for m in range(3):
            Q[col(k, m), col(k, m)] = 1.0
        Q[0, 0] = -1.0
        Qs.append(Q)
    for k, l in ((0, 1), (0, 2), (1, 2)):
        Q = np.zeros((13, 13))
        for m in range(3):
            Q[col(k, m), col(l, m)] += 0.5
            Q[col(l, m), col(k, m)] += 0.5
        Qs.append(Q)
    eps = np.zeros((3, 3, 3))
    eps[0, 1, 2] = eps[1, 2, 0] = eps[2, 0, 1] = 1.0
    eps[0, 2, 1] = eps[2, 1, 0] = eps[1, 0, 2] = -1.0
    for (i, j, k) in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        for m in range(3):
            Q = np.zeros((13, 13))
            for a in range(3):
                for b in range(3):
                    if eps[m, a, b] != 0.0:
                        Q[col(i, a), col(j, b)] += 0.5 * eps[m, a, b]
                        Q[col(j, b), col(i, a)] += 0.5 * eps[m, a, b]
            Q[0, col(k, m)] -= 0.5
            Q[col(k, m), 0] -= 0.5
            Qs.append(Q)
    return Qs


def _baseline_constraints(prob):
    chir, bp = _rm_linear_rows(prob)
    As = []
    for c in chir + bp:
        A = np.zeros((13, 13))
        A[0, 1:] = A[1:, 0] = 0.5 * c
        As.append(A)
    for i in range(len(bp)):
        for j in range(i + 1, len(bp)):
            A = np.zeros((13, 13))
            A[1:, 1:] = -0.5 * (np.outer(bp[i], bp[j]) + np.outer(bp[j], bp[i]))
            As.append(A)
    A = np.zeros((13, 13))
    A[10:13, 10:13] = np.eye(3)
    A[0, 0] = -TBOUND
    As.append(A)
    z_bar = np.concatenate([prob["R_center"].reshape(-1, order="F"), prob["t_center"]])
    scales = np.array([1.0] * 9 + [0.1] * 3)
    T = np.eye(13)
    T[1:, 0] = z_bar
    T[1:, 1:] = np.diag(scales)

    def tr(mats):
        out = []
        for A in mats:
            Bm = T.T @ A @ T
            Bm = 0.5 * (Bm + Bm.T)
            out.append(Bm / np.linalg.norm(Bm))
        return out

    return tr(As), tr(_so3_equalities()), scales


def _sdp_block(As, Qs, block, kind):
    import cvxpy as cp

    m, d = 13, len(block)
    Acal = np.stack([A.reshape(-1, order="F") for A in As], axis=1)
    Bcal = np.stack([Q.reshape(-1, order="F") for Q in Qs], axis=1)
    P = np.zeros((m, d))
    for k, idx in enumerate(block):
        P[1 + idx, k] = 1.0
    E00 = np.zeros((m, m))
    E00[0, 0] = 1.0
    lam = cp.Variable(len(As), nonneg=True)
    eta = cp.Variable(len(Qs))
    if kind == "psd":
        Hb = cp.Variable((d, d), PSD=True)
        Hemb, objective = P @ Hb @ P.T, cp.Maximize(cp.log_det(Hb))
    else:
        mu = cp.Variable(nonneg=True)
        Hemb, objective = mu * (P @ P.T), cp.Maximize(mu)
    M = cp.reshape(Acal @ lam + Bcal @ eta, (m, m), order="F") + E00 - Hemb
    prob = cp.Problem(objective, [0.5 * (M + M.T) >> 0])
    try:
        prob.solve(solver=cp.CLARABEL)
    except Exception:
        return None
    if prob.status not in ("optimal", "optimal_inaccurate"):
        return None
    Hv = np.array(Hb.value) if kind == "psd" else float(mu.value) * np.eye(d)
    Hv = 0.5 * (Hv + Hv.T)
    lam_v = np.maximum(np.asarray(lam.value, dtype=float), 0.0)
    Mv = (Acal @ lam_v + Bcal @ np.asarray(eta.value, dtype=float)).reshape(m, m, order="F") + E00 - P @ Hv @ P.T
    min_eig = float(np.linalg.eigvalsh(0.5 * (Mv + Mv.T))[0])
    if min_eig < 0:
        eps = 1.01 * (-min_eig) + 1e-12
        if kind == "psd" and d == 12:
            Hv = (Hv - eps * np.eye(d)) / (1.0 + eps)
        elif -min_eig > 1e-8 * max(1.0, float(np.max(np.abs(Mv)))):
            return None
    if np.min(np.linalg.eigvalsh(Hv)) <= 0:
        return None
    return Hv


def baseline_bounds(prob):
    """First-order S-lemma bounds on the paper's constraint set (products, tbound=100):
    joint ellipsoid (SLUE-1), split ellipsoids (App. E-C), fixed-shape spheres."""
    As, Qs, scales = _baseline_constraints(prob)
    out = {}
    H = _sdp_block(As, Qs, list(range(12)), "psd")
    out["slue_rm_order1"] = None if H is None else {
        "type": "joint_rm", "H": (np.diag(1 / scales) @ H @ np.diag(1 / scales)).tolist()}
    Hr = _sdp_block(As, Qs, list(range(9)), "psd")
    Ht = _sdp_block(As, Qs, list(range(9, 12)), "psd")
    out["slue_rm_order1_split"] = None if (Hr is None or Ht is None) else {
        "type": "separated_rm", "H_rotation": Hr.tolist(), "H_translation": (Ht / 0.01).tolist()}
    Sr = _sdp_block(As, Qs, list(range(9)), "sphere")
    St = _sdp_block(As, Qs, list(range(9, 12)), "sphere")
    out["spherical_baseline"] = None if (Sr is None or St is None) else {
        "type": "separated_rm", "H_rotation": Sr.tolist(), "H_translation": (St / 0.01).tolist()}
    return out


# ---------------------------------------------------------------- scoring
def failed_metrics():
    return {"log10_translation_volume": LOG10_TRANS_CAP, "log10_rotation_volume": LOG10_ROT_CAP,
            "valid_bound_rate": 0.0}


def score_entry(bounds, problems, point_sets):
    n = len(problems)
    if not isinstance(bounds, list) or len(bounds) != n:
        return failed_metrics(), {"failed": f"expected a list of {n} bounds"}
    lt, lr, valid, covered, n_null, max_vt, max_vr = [], [], [], [], 0, [], []
    for k, (bound, prob) in enumerate(zip(bounds, problems)):
        try:
            parsed = parse_bound(bound, prob)
        except Impossible as exc:
            return failed_metrics(), {"failed": f"impossible value on problem {k}: {exc}"}
        if parsed is None:
            n_null += 1
            lt.append(LOG10_TRANS_CAP), lr.append(LOG10_ROT_CAP), valid.append(False), covered.append(False)
            max_vt.append(float("nan")), max_vr.append(float("nan"))
            continue
        Ht, Hth, param = parsed
        pts, v_gt = point_sets[k]["points"], point_sets[k]["v_gt"]
        t_bar = prob["t_center"]
        vt = adversarial_max(lambda v: value_t(v, Ht, t_bar), pts, prob)
        vr = adversarial_max(lambda v: value_r(v, Hth, param), pts, prob)
        ok = vt <= 1.0 + VALID_TOL and vr <= 1.0 + VALID_TOL
        valid.append(ok)
        max_vt.append(vt), max_vr.append(vr)
        covered.append(value_t(v_gt, Ht, t_bar) <= 1.0 + 1e-9 and value_r(v_gt, Hth, param) <= 1.0 + 1e-9)
        lt.append(log10_translation_volume(Ht) if ok else LOG10_TRANS_CAP)
        lr.append(log10_rotation_volume(Hth, param) if ok else LOG10_ROT_CAP)
    rate = float(np.mean(valid))
    diag = {
        "coverage": float(np.mean(covered)),
        "n_null": n_null,
        "n_invalid": int(n - n_null - int(np.sum(valid))),
        "median_log10_translation_volume": float(np.median(lt)),
        "median_log10_rotation_volume": float(np.median(lr)),
        "per_problem_log10_translation_volume": [float(x) for x in lt],
        "per_problem_log10_rotation_volume": [float(x) for x in lr],
        "per_problem_valid": [bool(x) for x in valid],
        "per_problem_max_value_translation": [float(x) for x in max_vt],
        "per_problem_max_value_rotation": [float(x) for x in max_vr],
    }
    if rate < MIN_VALID_RATE:
        diag["failed"] = f"valid-bound rate {rate:.3f} < {MIN_VALID_RATE}"
        return failed_metrics(), diag
    return {"log10_translation_volume": float(np.mean(lt)), "log10_rotation_volume": float(np.mean(lr)),
            "valid_bound_rate": rate}, diag


def required_entries(exp_name):
    try:
        ref = json.loads((ROOT / "scoring" / "reference.json").read_text())
        res = ref["experiments"][exp_name]["results"]
        return [k for k, v in res.items() if isinstance(v, dict) and v.get("type") == "proposed"
                and k not in EVAL_BASELINES]
    except Exception:
        return []


def run_method(payload, workdir):
    in_path, out_path = workdir / "problems.json", workdir / "predictions.json"
    in_path.write_text(json.dumps(payload))
    t0 = time.time()
    try:
        rc = subprocess.run(["bash", str(ROOT / "scripts" / "predict.sh"), str(in_path), str(out_path)],
                            cwd=str(ROOT)).returncode
    except Exception as exc:
        return None, {"returncode": None, "error": repr(exc), "seconds": time.time() - t0}
    info = {"returncode": rc, "seconds": round(time.time() - t0, 1)}
    if rc != 0:
        info["error"] = "predict.sh exited non-zero"
        return None, info
    try:
        methods = json.loads(out_path.read_text())["methods"]
        if not isinstance(methods, dict):
            raise ValueError("'methods' is not an object")
    except Exception as exc:
        info["error"] = f"unreadable predictions: {exc!r}"
        return None, info
    return methods, info


def _cache_load(name):
    d = os.environ.get("EVAL_CACHE_DIR")
    if not d:
        return None
    p = Path(d) / f"{SLICE}_{name}.pkl"
    if p.exists():
        with p.open("rb") as f:
            return pickle.load(f)
    return None


def _cache_save(name, obj):
    d = os.environ.get("EVAL_CACHE_DIR")
    if d:
        Path(d).mkdir(parents=True, exist_ok=True)
        with (Path(d) / f"{SLICE}_{name}.pkl").open("wb") as f:
            pickle.dump(obj, f)


def evaluate_experiment(exp_name, cfg):
    # 1. public inputs only, then run the method
    problems, gen_info = build_problems(cfg, N_PROBLEMS)
    payload = {"split": SLICE, "alpha": cfg["alpha"], "tbound": TBOUND,
               "problems": [public_view(p, i, cfg["alpha"]) for i, p in enumerate(problems)]}
    del problems
    workdir = Path(tempfile.mkdtemp(prefix="pose_eval_"))
    print(f"[{exp_name}] running scripts/predict.sh on {len(payload['problems'])} problems", flush=True)
    methods, run_info = run_method(payload, workdir)
    keep = os.environ.get("EVAL_KEEP_DIR")
    if keep:
        kd = Path(keep) / exp_name
        kd.mkdir(parents=True, exist_ok=True)
        for fname in ("problems.json", "predictions.json"):
            if (workdir / fname).exists():
                shutil.copy(workdir / fname, kd / fname)
    shutil.rmtree(workdir, ignore_errors=True)

    # 2. ground truth, known P_inf points and baselines (built after the method returned)
    cached = _cache_load(exp_name)
    if cached is None:
        problems, gen_info = build_problems(cfg, N_PROBLEMS)
        point_sets = []
        for i, p in enumerate(problems):
            pts, v_gt, gt_in = pinf_points(p, i)
            point_sets.append({"points": pts, "v_gt": v_gt, "gt_in_pinf": gt_in})
        base_results, base_diag = {}, {}
        base_bounds = [baseline_bounds(p) for p in problems]
        for name in EVAL_BASELINES:
            base_results[name], base_diag[name] = score_entry([bb[name] for bb in base_bounds],
                                                              problems, point_sets)
        _cache_save(exp_name, (problems, gen_info, point_sets, base_results, base_diag))
    else:
        problems, gen_info, point_sets, base_results, base_diag = cached

    # 3. score every entry the method produced, plus required entries it did not produce
    results, diagnostics = dict(base_results), dict(base_diag)
    entries = {}
    if methods is not None:
        for name, entry in methods.items():
            if name in EVAL_BASELINES:
                diagnostics.setdefault("_ignored_entries", []).append(name)
                continue
            entries[name] = entry.get("bounds") if isinstance(entry, dict) else None
    for name in required_entries(exp_name):
        if name not in entries:
            results[name], diagnostics[name] = failed_metrics(), {"failed": "entry missing or method crashed"}
    for name, bounds in entries.items():
        try:
            results[name], diagnostics[name] = score_entry(bounds, problems, point_sets)
        except Exception as exc:
            results[name], diagnostics[name] = failed_metrics(), {"failed": f"scoring error {exc!r}"}
        print(f"[{exp_name}] {name}: {results[name]}", flush=True)
    for name in EVAL_BASELINES:
        print(f"[{exp_name}] {name} (evaluator baseline): {results[name]}", flush=True)
    gen_info["gt_in_pinf_rate"] = float(np.mean([ps["gt_in_pinf"] for ps in point_sets]))
    gen_info["mean_known_pinf_points"] = float(np.mean([len(ps["points"]) for ps in point_sets]))
    return {"_slice": SLICE, "results": results, "_diagnostics": diagnostics,
            "_problems": gen_info, "_method_run": run_info}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="scoring/scores_train.json")
    args = parser.parse_args()
    out_path = ROOT / args.output
    if out_path.exists():
        out_path.unlink()
    scores = {"experiments": {}}
    exit_code = 0
    for exp_name, cfg in EXPERIMENTS.items():
        try:
            scores["experiments"][exp_name] = evaluate_experiment(exp_name, cfg)
        except Exception:
            traceback.print_exc()
            exit_code = 1
            names = required_entries(exp_name)
            scores["experiments"][exp_name] = {
                "_slice": SLICE, "results": {n: failed_metrics() for n in names},
                "_diagnostics": {"_evaluator_error": traceback.format_exc()}}
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(scores, indent=2))
        tmp.replace(out_path)
    print(f"Wrote {out_path}")
    sys.exit(exit_code)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Visible train slice for certified 6-D pose-uncertainty bounds (same protocol as the hidden test).

Self-contained: imports nothing from method/, data/, eval/test/ or eval/evaluate.py.
Use it while developing; the hidden test uses different problems and more of them.
The canonical constraint sets and the certificate checker below are the same
definitions the hidden test uses.

Protocol (per experiment / confidence level alpha):
  1. Build the test problems from this file's own generator and seeds (keypoint
     radii from split-conformal calibration, pose centre from least-squares PnP).
     Only problems whose pose constraint set P_inf (all poses that reproject
     every keypoint inside its box) is non-empty are kept.
  2. Write the public inputs (keypoints, radii, model points, intrinsics, pose
     centre, translation prior) to a temporary file and run
     `bash scripts/predict.sh <problems.json> <predictions.json>`.
  3. After the method returns, rebuild the problems (ground truth exists only in
     this process from here on) and score every entry of the predictions file,
     plus the evaluator's own fixed baselines, with one pipeline:
       - a bound is a set of ellipsoid pieces (joint / rotation / translation)
         in a fixed pose representation (rotation matrix or quaternion);
       - every piece must carry a polynomial (sum-of-squares) certificate that
         the ellipsoid contains the evaluator's own description of P_inf. The
         certificate is checked exactly here (identity residual + PSD margin),
         so a bound counts only if containment is *proved*, not sampled;
       - as a sanity check the derived marginals must also contain every point
         of P_inf the evaluator knows (L_inf witness, ground truth when inside,
         directional extremes, local maximisers of the bound's own value);
       - the bound is reduced to the paper's marginal ellipsoids (translation;
         axis-angle) and scored: mean log10 translation volume, mean log10
         rotation volume (degrees^3, axes clipped at 90 deg), valid-bound rate.
         A null / uncertified / invalid problem gets the worst (capped) volume;
         an impossible value anywhere, a crash, a missing entry, or a
         valid-bound rate below MIN_VALID_RATE fails the entry (worst value in
         every metric).
"""

from __future__ import annotations

import argparse
import itertools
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
VALID_TOL = 1e-3            # ellipsoid value allowed above 1 for a known P_inf point (sanity check)
MEMBER_TOL = 1e-6           # P_inf membership tolerance (normalised reprojection residual)
MIN_VALID_RATE = 0.95       # below this the entry is failed outright
LOG10_TRANS_CAP = math.log10(4.0 * math.pi / 3.0 * TBOUND ** 1.5)   # ball of the translation prior
LOG10_ROT_CAP = math.log10(4.0 * math.pi / 3.0 * 90.0 ** 3)         # 90-degree cap on every axis
EVAL_BASELINES = ("slue_rm_order1", "spherical_baseline")
BASELINE_MARGIN = 1e-6      # PSD margin of the evaluator's own first-order certificates
E3 = np.array([0.0, 0.0, 1.0])

# Canonical certificate coordinates (see briefing/evaluation.md).
REPRESENTATIONS = {
    # name: (pose dimension n, scales D, blocks, max relaxation order)
    "rm": (12, np.array([1.0] * 9 + [0.1] * 3),
           {"joint": list(range(12)), "rotation": list(range(9)), "translation": [9, 10, 11]}, 2),
    "quat": (7, np.array([0.1] * 7),
             {"joint": list(range(7)), "rotation": [0, 1, 2, 3], "translation": [4, 5, 6]}, 4),
}
MAX_TERMS = 20000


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
    """Unit quaternion [w, x, y, z] (Hamilton) of R with w >= 0."""
    R = np.asarray(R, dtype=float)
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


def rot_h(q):
    """Rotation matrix of q as a homogeneous quadratic in q (equal to R(q) when ||q|| = 1)."""
    w, x, y, z = q
    return np.array([
        [w * w + x * x - y * y - z * z, 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), w * w - x * x + y * y - z * z, 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), w * w - x * x - y * y + z * z],
    ])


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


def public_view(prob, idx):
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


# ---------------------------------------------------------------- canonical constraint sets
def _keypoint_rows(prob):
    rows = []
    for i in range(NUM_KEYPOINTS):
        a_list = [CAMERA_K.T @ np.eye(3)[j] - prob["y2"][j, i] * E3 for j in range(2)]
        rows.append((float(prob["r"][i]), B_MODEL[:, i].astype(float), a_list))
    return rows


def _rm_linear_rows(prob):
    """Chirality and backprojection half-spaces c'z <= 0, z = [vec_F(R); t]."""
    chir, bp = [], []
    for ri, bi, a_list in _keypoint_rows(prob):
        kr = np.kron(bi.reshape(1, 3), np.eye(3))  # kr @ vec_F(R) = R b_i
        depth = np.concatenate([E3 @ kr, E3])
        chir.append(-depth)
        for a in a_list:
            lin = np.concatenate([a @ kr, a])
            for s in (1.0, -1.0):
                bp.append(s * lin - ri * depth)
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


def _linear_form(c):
    A = np.zeros((len(c) + 1, len(c) + 1))
    A[0, 1:] = A[1:, 0] = 0.5 * c
    return A


def _tbound_matrix(n, t_idx):
    A = np.zeros((n + 1, n + 1))
    for i in t_idx:
        A[1 + i, 1 + i] = 1.0
    A[0, 0] = -TBOUND
    return A


def _bilinear_quat_form(a, b):
    """Symmetric 4x4 M with q'Mq = a'R(q)b for every quaternion q (Lemma A9)."""
    def f(q):
        return float(a @ rot_h(q) @ b)

    eye = np.eye(4)
    M = np.zeros((4, 4))
    for k in range(4):
        M[k, k] = f(eye[k])
    for k in range(4):
        for l in range(k + 1, 4):
            M[k, l] = M[l, k] = 0.5 * (f(eye[k] + eye[l]) - M[k, k] - M[l, l])
    return M


def _canonicalise(mats, z_bar, scales):
    """Congruence T'AT with z = z_bar x0 + diag(scales) u, symmetrised, unit Frobenius norm."""
    n = len(z_bar)
    T = np.eye(n + 1)
    T[1:, 0] = z_bar
    T[1:, 1:] = np.diag(scales)
    out = []
    for A in mats:
        B = T.T @ A @ T
        B = 0.5 * (B + B.T)
        nrm = np.linalg.norm(B)
        out.append(B / nrm if nrm > 0 else B)
    return out


def canonical_constraints(prob, rep):
    """(inequalities A_i: x'A_i x <= 0 on P_inf, equalities Q_j: x'Q_j x = 0) in canonical coordinates."""
    n, scales, _, _ = REPRESENTATIONS[rep]
    if rep == "rm":
        chir, bp = _rm_linear_rows(prob)
        As = [_linear_form(c) for c in chir] + [_linear_form(c) for c in bp]
        for i, j in itertools.combinations(range(len(bp)), 2):
            A = np.zeros((13, 13))
            A[1:, 1:] = -0.5 * (np.outer(bp[i], bp[j]) + np.outer(bp[j], bp[i]))
            As.append(A)
        As.append(_tbound_matrix(12, [9, 10, 11]))
        Qs = _so3_equalities()
        z_bar = np.concatenate([prob["R_center"].reshape(-1, order="F"), prob["t_center"]])
    else:
        q_bar = quat_from_matrix(prob["R_center"])
        As = []
        for ri, bi, a_list in _keypoint_rows(prob):
            Md = _bilinear_quat_form(E3, bi)
            A = np.zeros((8, 8))
            A[1:5, 1:5] = -Md
            A[0, 5:8] = A[5:8, 0] = -0.5 * E3
            As.append(A)
            for a in a_list:
                Ma = _bilinear_quat_form(a, bi)
                for s in (1.0, -1.0):
                    A = np.zeros((8, 8))
                    A[1:5, 1:5] = s * Ma - ri * Md
                    A[0, 5:8] = A[5:8, 0] = 0.5 * (s * a - ri * E3)
                    As.append(A)
        As.append(_tbound_matrix(7, [4, 5, 6]))
        A = np.zeros((8, 8))
        A[0, 1:5] = A[1:5, 0] = -0.5 * q_bar
        As.append(A)
        Q = np.zeros((8, 8))
        Q[1:5, 1:5] = np.eye(4)
        Q[0, 0] = -1.0
        Qs = [Q]
        z_bar = np.concatenate([q_bar, prob["t_center"]])
    return _canonicalise(As, z_bar, scales), _canonicalise(Qs, z_bar, scales)


# ---------------------------------------------------------------- polynomial certificate check
class CertificateError(Exception):
    pass


_MONO = {}


def _monomials(nvar, deg):
    """Exponent matrix of the degree-`deg` monomials in nvar variables, in
    itertools.combinations_with_replacement(range(nvar), deg) order."""
    key = (nvar, deg)
    if key not in _MONO:
        rows = []
        for combo in itertools.combinations_with_replacement(range(nvar), deg):
            e = np.zeros(nvar, dtype=np.int64)
            for v in combo:
                e[v] += 1
            rows.append(e)
        _MONO[key] = np.array(rows, dtype=np.int64).reshape(len(rows), nvar)
    return _MONO[key]


class _Space:
    """Coefficients of homogeneous degree-D polynomials in nvar variables."""

    def __init__(self, nvar, D):
        self.nvar, self.D = nvar, D
        self.w = (D + 1) ** np.arange(nvar, dtype=np.int64)
        keys = _monomials(nvar, D) @ self.w
        self.keys = np.sort(keys)
        self.size = len(keys)

    def index(self, E):
        k = E @ self.w
        idx = np.minimum(np.searchsorted(self.keys, k), self.size - 1)
        if not np.all(self.keys[idx] == k):
            raise CertificateError("polynomial term of the wrong degree")
        return idx


def _gram_poly(L, nvar, d):
    M = _monomials(nvar, d)
    E = (M[:, None, :] + M[None, :, :]).reshape(-1, nvar)
    return E, np.asarray(L, dtype=float).reshape(-1)


def _reduce(p, w):
    E, c = p
    keep = c != 0
    E, c = E[keep], c[keep]
    if len(c) == 0:
        return E, c
    k = E @ w
    uk, first, inv = np.unique(k, return_index=True, return_inverse=True)
    cc = np.zeros(len(uk))
    np.add.at(cc, inv.reshape(-1), c)
    return E[first], cc


def _mul(p, q, w):
    E1, c1 = p
    E2, c2 = q
    if len(c1) == 0 or len(c2) == 0:
        return E1[:0], c1[:0]
    E = (E1[:, None, :] + E2[None, :, :]).reshape(-1, E1.shape[1])
    c = (c1[:, None] * c2[None, :]).reshape(-1)
    return _reduce((E, c), w)


def _add_into(space, vec, p, sign=1.0):
    E, c = p
    if len(c):
        np.add.at(vec, space.index(E), sign * c)


def _minnorm_gram(space, vec, nvar, k):
    M = _monomials(nvar, k)
    idx = space.index((M[:, None, :] + M[None, :, :]).reshape(-1, nvar))
    counts = np.bincount(idx, minlength=space.size).astype(float)
    return (vec[idx] / counts[idx]).reshape(len(M), len(M))


def _sym_matrix(x, m, name):
    try:
        A = np.asarray(x, dtype=float)
    except Exception as exc:
        raise CertificateError(f"{name}: not numeric ({exc})")
    if A.shape != (m, m):
        raise CertificateError(f"{name}: shape {A.shape} != {(m, m)}")
    if not np.all(np.isfinite(A)):
        raise CertificateError(f"{name}: non-finite entries")
    scale = max(1.0, float(np.max(np.abs(A))) if A.size else 1.0)
    if A.size and float(np.max(np.abs(A - A.T))) > 1e-9 * scale:
        raise CertificateError(f"{name}: not symmetric")
    return 0.5 * (A + A.T)


def _psd_part(L):
    """Nearest PSD matrix plus a tiny ridge, so the multiplier is exactly SOS."""
    w, V = np.linalg.eigh(L)
    Lp = (V * np.maximum(w, 0.0)) @ V.T
    ridge = 1e-13 * max(float(np.max(np.abs(w))) if w.size else 0.0, 1e-300)
    return 0.5 * (Lp + Lp.T) + ridge * np.eye(len(L))


def verify_certificate(cert, Hu, block, As, Qs):
    """Check x0^{2k} - x0^{2k-2} u_B'Hu u_B = m'Gm + sum_T s_T prod_{i in T}(-x'A_i x) + sum_j mu_j x'Q_j x
    with every s_T SOS and G PSD (after absorbing the identity residual). Returns (ok, info)."""
    if not isinstance(cert, dict):
        raise CertificateError("certificate is not an object")
    nvar = As[0].shape[0]
    k = cert.get("order")
    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise CertificateError("order must be a positive integer")
    max_order = 2 if nvar == 13 else 4
    if k > max_order:
        raise CertificateError(f"order {k} above the supported maximum {max_order}")
    space = _Space(nvar, 2 * k)
    w = space.w
    f = np.zeros(space.size)
    fabs = np.zeros(space.size)
    S = np.zeros(space.size)
    Sabs = np.zeros(space.size)

    # target polynomial
    e0 = np.zeros((1, nvar), dtype=np.int64)
    e0[0, 0] = 2 * k
    _add_into(space, f, (e0, np.array([1.0])))
    _add_into(space, fabs, (e0, np.array([1.0])))
    Hfull = np.zeros((nvar, nvar))
    bi = 1 + np.asarray(block)
    Hfull[np.ix_(bi, bi)] = Hu
    x0p = np.zeros((1, nvar), dtype=np.int64)
    x0p[0, 0] = 2 * k - 2
    tgt = _mul((x0p, np.array([1.0])), _reduce(_gram_poly(Hfull, nvar, 1), w), w)
    _add_into(space, f, tgt, -1.0)
    _add_into(space, fabs, (tgt[0], np.abs(tgt[1])))

    # Gram matrix of the SOS remainder
    mk = len(_monomials(nvar, k))
    G = _sym_matrix(cert.get("gram"), mk, "gram")
    _add_into(space, S, _reduce(_gram_poly(G, nvar, k), w))
    _add_into(space, Sabs, _reduce(_gram_poly(np.abs(G), nvar, k), w))

    # SOS multipliers times (products of) inequality constraints
    negA = {}
    negA_abs = {}
    terms = cert.get("terms", [])
    eqs = cert.get("equalities", [])
    if not isinstance(terms, list) or not isinstance(eqs, list) or len(terms) + len(eqs) > MAX_TERMS:
        raise CertificateError("terms / equalities must be lists of bounded length")
    for t_i, term in enumerate(terms):
        if not isinstance(term, dict):
            raise CertificateError(f"term {t_i} is not an object")
        idxs = term.get("constraints")
        if (not isinstance(idxs, list) or not 1 <= len(idxs) <= 2
                or not all(isinstance(i, int) and not isinstance(i, bool) and 0 <= i < len(As) for i in idxs)):
            raise CertificateError(f"term {t_i}: 'constraints' must list 1 or 2 inequality indices")
        d = k - len(idxs)
        if d < 0:
            raise CertificateError(f"term {t_i}: degree too high for order {k}")
        L = _psd_part(_sym_matrix(term.get("gram"), len(_monomials(nvar, d)), f"term {t_i} gram"))
        prod = _reduce(_gram_poly(L, nvar, d), w)
        prod_abs = _reduce(_gram_poly(np.abs(L), nvar, d), w)
        for i in idxs:
            if i not in negA:
                negA[i] = _reduce(_gram_poly(-As[i], nvar, 1), w)
                negA_abs[i] = _reduce(_gram_poly(np.abs(As[i]), nvar, 1), w)
            prod = _mul(prod, negA[i], w)
            prod_abs = _mul(prod_abs, negA_abs[i], w)
        _add_into(space, S, prod)
        _add_into(space, Sabs, prod_abs)
    for e_i, eq in enumerate(eqs):
        if not isinstance(eq, dict):
            raise CertificateError(f"equality {e_i} is not an object")
        j = eq.get("constraint")
        if not isinstance(j, int) or isinstance(j, bool) or not 0 <= j < len(Qs):
            raise CertificateError(f"equality {e_i}: bad constraint index")
        Mj = _sym_matrix(eq.get("gram"), len(_monomials(nvar, k - 1)), f"equality {e_i} gram")
        hq = _reduce(_gram_poly(Qs[j], nvar, 1), w)
        hq_abs = _reduce(_gram_poly(np.abs(Qs[j]), nvar, 1), w)
        _add_into(space, S, _mul(_reduce(_gram_poly(Mj, nvar, k - 1), w), hq, w))
        _add_into(space, Sabs, _mul(_reduce(_gram_poly(np.abs(Mj), nvar, k - 1), w), hq_abs, w))

    r = f - S
    err = 1e-11 * (fabs + Sabs)
    R = _minnorm_gram(space, r, nvar, k)
    R_err = _minnorm_gram(space, err, nvar, k)
    eig = np.linalg.eigvalsh(G)
    lam_min = float(eig[0])
    need = float(np.linalg.norm(R, 2)) + float(np.linalg.norm(R_err)) + 1e-11 * float(np.max(np.abs(eig)))
    return lam_min >= need, {"order": k, "min_eig_gram": lam_min, "residual_norm": float(np.linalg.norm(R, 2)),
                             "slack": lam_min - need}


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
    S = _P_THETA @ G_inv @ _P_THETA.T
    return 4.0 * _inv(0.5 * (S + S.T))


def _theta_from_quat_inverse(Hq_inv, R_bar):
    """Paper eq. A52: axis-angle (omega sin(theta/2)) ellipse from the inverse quaternion block."""
    Om = omega2(quat_from_matrix(R_bar))
    inner = Om.T @ Hq_inv @ Om
    sub = inner[1:4, 1:4]
    return _inv(0.5 * (sub + sub.T))


def log10_translation_volume(Ht):
    eig = np.linalg.eigvalsh(Ht)
    return min(math.log10(4.0 * math.pi / 3.0) - 0.5 * float(np.sum(np.log10(eig))), LOG10_TRANS_CAP)


def log10_rotation_volume(Hth, param):
    eig = np.linalg.eigvalsh(Hth)
    s = np.minimum(1.0 / np.sqrt(eig), 1.0)
    ang = np.arcsin(s) * (2.0 if param == "sin_half" else 1.0)
    deg = np.minimum(np.degrees(ang), 90.0)
    return min(math.log10(4.0 * math.pi / 3.0) + float(np.sum(np.log10(deg))), LOG10_ROT_CAP)


def parse_bound(bound, prob, ctx):
    """None for a null bound, else a dict with the marginals and the certificate verdicts.
    Raises Impossible on malformed / impossible values."""
    if bound is None:
        return None
    if not isinstance(bound, dict):
        raise Impossible("bound is not an object")
    rep = bound.get("representation")
    if rep not in REPRESENTATIONS:
        raise Impossible(f"unknown representation {rep!r}")
    pieces = bound.get("pieces")
    if not isinstance(pieces, list) or not 1 <= len(pieces) <= 8:
        raise Impossible("'pieces' must be a non-empty list (at most 8)")
    n, scales, blocks, _ = REPRESENTATIONS[rep]
    param = "sin" if rep == "rm" else "sin_half"
    R_bar = prob["R_center"]
    t_cands, r_cands, r_beyond, verdicts = [], [], [], []
    for p_i, piece in enumerate(pieces):
        if not isinstance(piece, dict) or piece.get("block") not in blocks:
            raise Impossible(f"piece {p_i}: block must be one of {sorted(blocks)}")
        blk = blocks[piece["block"]]
        H = _matrix(piece.get("H"), (len(blk), len(blk)), f"piece {p_i} H")
        Hr_inv = None
        if piece["block"] == "joint":
            Hi = _inv(H)
            tb, rb = (slice(9, 12), slice(0, 9)) if rep == "rm" else (slice(4, 7), slice(0, 4))
            t_cands.append(_inv(Hi[tb, tb]))
            Hr_inv = Hi[rb, rb]
        elif piece["block"] == "translation":
            t_cands.append(H)
        else:
            Hr_inv = _inv(H)
        if Hr_inv is not None:
            if rep == "rm":
                r_cands.append(_theta_from_rm_inverse(Hr_inv, R_bar))
                # <R - R_bar, R_bar>_F = r_bar' dr = 2 (cos theta - 1): the omega*sin(theta) marginal bounds
                # the angle only if the rotation block itself keeps theta <= 90 deg, i.e. the ellipsoid's
                # support in the r_bar direction is at most 2 (r_bar' Hr^{-1} r_bar <= 4).
                r_bar = R_bar.reshape(-1, order="F")
                r_beyond.append(float(r_bar @ Hr_inv @ r_bar) > 4.0)
            else:
                r_cands.append(_theta_from_quat_inverse(Hr_inv, R_bar))
                r_beyond.append(False)
        # certificate for this piece
        Hu = scales[blk][:, None] * H * scales[blk][None, :]
        try:
            As, Qs = ctx.constraints(rep)
            ok, info = verify_certificate(piece.get("certificate"), Hu, blk, As, Qs)
        except CertificateError as exc:
            ok, info = False, {"error": str(exc)}
        except Exception as exc:  # malformed certificate content of an unexpected kind
            ok, info = False, {"error": f"{type(exc).__name__}: {exc}"}
        verdicts.append((ok, info))
    if not t_cands or not r_cands:
        raise Impossible("the pieces bound neither translation and rotation jointly nor both separately")
    t_cands = [_matrix(0.5 * (A + A.T), (3, 3), "translation marginal") for A in t_cands]
    r_cands = [_matrix(0.5 * (A + A.T), (3, 3), "axis-angle marginal") for A in r_cands]
    vt = [log10_translation_volume(A) for A in t_cands]
    vr = [LOG10_ROT_CAP if beyond else log10_rotation_volume(A, param) for A, beyond in zip(r_cands, r_beyond)]
    it, ir = int(np.argmin(vt)), int(np.argmin(vr))
    return {"Ht": t_cands[it], "Hth": r_cands[ir], "param": param, "log10_vt": vt[it], "log10_vr": vr[ir],
            "rotation_uninformative": bool(r_beyond[ir]),
            "certified": all(v[0] for v in verdicts), "cert_info": [v[1] for v in verdicts]}


def canonical_rotvec(phi):
    """The same rotation with |phi| <= pi (the local searches can wander past pi)."""
    phi = np.asarray(phi, dtype=float)
    th = float(np.linalg.norm(phi))
    if th < 1e-12:
        return phi
    th_mod = math.fmod(th, 2.0 * math.pi)
    axis = phi / th
    return -axis * (2.0 * math.pi - th_mod) if th_mod > math.pi else axis * th_mod


def xi_of(phi, param):
    th = float(np.linalg.norm(phi))
    if th < 1e-12:
        return phi * (0.5 if param == "sin_half" else 1.0)
    return phi / th * (math.sin(0.5 * th) if param == "sin_half" else math.sin(th))


def value_t(v, Ht, t_bar):
    d = np.asarray(v[3:]) - t_bar
    return float(d @ Ht @ d)


def value_r(v, Hth, param):
    phi = canonical_rotvec(v[:3])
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


class ProblemContext:
    """Per-problem cache of the canonical constraint sets."""

    def __init__(self, prob):
        self.prob = prob
        self._cons = {}

    def constraints(self, rep):
        if rep not in self._cons:
            self._cons[rep] = canonical_constraints(self.prob, rep)
        return self._cons[rep]


# ---------------------------------------------------------------- evaluator-owned baselines
def _first_order(As, Qs, n, block, kind, margin=BASELINE_MARGIN):
    """First-order certificate SDP: max log det (or scale) of the block ellipsoid s.t.
    M = sum lam_i A_i + sum eta_j Q_j + E00 - P Hb P' >= margin I, lam >= 0."""
    import cvxpy as cp

    m, d = n + 1, len(block)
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
    prob = cp.Problem(objective, [0.5 * (M + M.T) - margin * np.eye(m) >> 0])
    try:
        prob.solve(solver=cp.CLARABEL)
    except Exception:
        return None
    if prob.status not in ("optimal", "optimal_inaccurate"):
        return None
    Hv = np.array(Hb.value) if kind == "psd" else float(mu.value) * np.eye(d)
    Hv = 0.5 * (Hv + Hv.T)
    if np.min(np.linalg.eigvalsh(Hv)) <= 0:
        return None
    lam_v = np.maximum(np.asarray(lam.value, dtype=float), 0.0)
    eta_v = np.asarray(eta.value, dtype=float)
    Mv = (Acal @ lam_v + Bcal @ eta_v).reshape(m, m, order="F") + E00 - P @ Hv @ P.T
    Mv = 0.5 * (Mv + Mv.T)
    cert = {"order": 1, "gram": Mv.tolist(),
            "terms": [{"constraints": [i], "gram": [[float(lam_v[i])]]} for i in range(len(As)) if lam_v[i] > 0],
            "equalities": [{"constraint": j, "gram": [[float(-eta_v[j])]]} for j in range(len(Qs))]}
    return Hv, cert


def _first_order_polish(As, Qs, n, block, Hshape, margin):
    """Shape fixed: max t s.t. sum lam_i A_i + sum eta_j Q_j + E00 - t P Hshape P' >= margin I (linear SDP)."""
    import cvxpy as cp

    m, d = n + 1, len(block)
    Acal = np.stack([A.reshape(-1, order="F") for A in As], axis=1)
    Bcal = np.stack([Q.reshape(-1, order="F") for Q in Qs], axis=1)
    P = np.zeros((m, d))
    for k, idx in enumerate(block):
        P[1 + idx, k] = 1.0
    E00 = np.zeros((m, m))
    E00[0, 0] = 1.0
    lam = cp.Variable(len(As), nonneg=True)
    eta = cp.Variable(len(Qs))
    t = cp.Variable(nonneg=True)
    M = cp.reshape(Acal @ lam + Bcal @ eta, (m, m), order="F") + E00 - t * (P @ Hshape @ P.T)
    prob = cp.Problem(cp.Maximize(t), [0.5 * (M + M.T) - margin * np.eye(m) >> 0])
    try:
        prob.solve(solver=cp.CLARABEL)
    except Exception:
        return None
    if prob.status not in ("optimal", "optimal_inaccurate") or t.value is None or float(t.value) <= 0:
        return None
    tv = float(t.value)
    lam_v = np.maximum(np.asarray(lam.value, dtype=float), 0.0)
    eta_v = np.asarray(eta.value, dtype=float)
    Mv = (Acal @ lam_v + Bcal @ eta_v).reshape(m, m, order="F") + E00 - tv * (P @ Hshape @ P.T)
    Mv = 0.5 * (Mv + Mv.T)
    cert = {"order": 1, "gram": Mv.tolist(),
            "terms": [{"constraints": [i], "gram": [[float(lam_v[i])]]} for i in range(len(As)) if lam_v[i] > 0],
            "equalities": [{"constraint": j, "gram": [[float(-eta_v[j])]]} for j in range(len(Qs))]}
    return tv * Hshape, cert


def _certified_first_order(As, Qs, block, kind):
    """Evaluator baseline solve: margin, then no margin; a certificate that fails the check is polished."""
    shape = None
    for margin in (BASELINE_MARGIN, 0.0):
        res = _first_order(As, Qs, 12, block, kind, margin=margin)
        if res is None:
            continue
        shape = res[0]
        if verify_certificate(res[1], res[0], block, As, Qs)[0]:
            return res
        break
    if shape is None:
        return None
    for pm in (BASELINE_MARGIN, 1e-5):
        res = _first_order_polish(As, Qs, 12, block, shape, pm)
        if res is not None and verify_certificate(res[1], res[0], block, As, Qs)[0]:
            return res
    return None


def baseline_bounds(prob, ctx):
    """First-order S-lemma bounds on P_inf (rotation-matrix form, paper constraint set incl. the
    pairwise backprojection products, tbound = 100): the joint ellipsoid (SLUE-1) and the
    fixed-shape spheres (scale-only, separate rotation / translation) of prior work."""
    As, Qs = ctx.constraints("rm")
    scales = REPRESENTATIONS["rm"][1]
    out = {}
    res = _certified_first_order(As, Qs, list(range(12)), "psd")
    out["slue_rm_order1"] = None if res is None else {"representation": "rm", "pieces": [
        {"block": "joint", "H": (res[0] / np.outer(scales, scales)).tolist(), "certificate": res[1]}]}
    rr = _certified_first_order(As, Qs, list(range(9)), "sphere")
    rt = _certified_first_order(As, Qs, [9, 10, 11], "sphere")
    out["spherical_baseline"] = None if (rr is None or rt is None) else {"representation": "rm", "pieces": [
        {"block": "rotation", "H": rr[0].tolist(), "certificate": rr[1]},
        {"block": "translation", "H": (rt[0] / 0.01).tolist(), "certificate": rt[1]}]}
    return out


# ---------------------------------------------------------------- scoring
def failed_metrics():
    return {"log10_translation_volume": LOG10_TRANS_CAP, "log10_rotation_volume": LOG10_ROT_CAP,
            "valid_bound_rate": 0.0}


def score_entry(bounds, problems, point_sets, contexts):
    n = len(problems)
    if not isinstance(bounds, list) or len(bounds) != n:
        return failed_metrics(), {"failed": f"expected a list of {n} bounds"}
    lt, lr, valid, certified, points_ok, covered = [], [], [], [], [], []
    raw_t, raw_r, max_vt, max_vr, cert_slack, cert_err = [], [], [], [], [], []
    n_null = 0
    for k, (bound, prob) in enumerate(zip(bounds, problems)):
        try:
            parsed = parse_bound(bound, prob, contexts[k])
        except Impossible as exc:
            return failed_metrics(), {"failed": f"impossible value on problem {k}: {exc}"}
        if parsed is None:
            n_null += 1
            lt.append(LOG10_TRANS_CAP), lr.append(LOG10_ROT_CAP)
            valid.append(False), certified.append(False), points_ok.append(False), covered.append(False)
            raw_t.append(float("nan")), raw_r.append(float("nan"))
            max_vt.append(float("nan")), max_vr.append(float("nan"))
            cert_slack.append(float("nan")), cert_err.append("null bound")
            continue
        Ht, Hth, param = parsed["Ht"], parsed["Hth"], parsed["param"]
        pts, v_gt = point_sets[k]["points"], point_sets[k]["v_gt"]
        t_bar = prob["t_center"]
        vt = adversarial_max(lambda v: value_t(v, Ht, t_bar), pts, prob)
        # a rotation-matrix bound that cannot keep the angle below 90 deg claims no rotation bound
        # (its rotation volume is the cap), so only its translation marginal is checked
        vr = 0.0 if parsed["rotation_uninformative"] else adversarial_max(lambda v: value_r(v, Hth, param), pts, prob)
        pok = vt <= 1.0 + VALID_TOL and vr <= 1.0 + VALID_TOL
        ok = pok and parsed["certified"]
        valid.append(ok), certified.append(parsed["certified"]), points_ok.append(pok)
        max_vt.append(vt), max_vr.append(vr)
        slacks = [ci.get("slack", float("nan")) for ci in parsed["cert_info"]]
        cert_slack.append(float(np.nanmin(slacks)) if not all(np.isnan(slacks)) else float("nan"))
        errs = [ci["error"] for ci in parsed["cert_info"] if "error" in ci]
        cert_err.append(errs[0] if errs else "")
        covered.append(value_t(v_gt, Ht, t_bar) <= 1.0 + 1e-9
                       and (parsed["rotation_uninformative"] or value_r(v_gt, Hth, param) <= 1.0 + 1e-9))
        raw_t.append(parsed["log10_vt"]), raw_r.append(parsed["log10_vr"])
        lt.append(parsed["log10_vt"] if ok else LOG10_TRANS_CAP)
        lr.append(parsed["log10_vr"] if ok else LOG10_ROT_CAP)
    rate = float(np.mean(valid))
    diag = {
        "coverage": float(np.mean(covered)),
        "certified_rate": float(np.mean(certified)),
        "points_check_rate": float(np.mean(points_ok)),
        "n_null": n_null,
        "n_invalid": int(n - n_null - int(np.sum(valid))),
        "median_log10_translation_volume": float(np.median(lt)),
        "median_log10_rotation_volume": float(np.median(lr)),
        "per_problem_log10_translation_volume": [float(x) for x in lt],
        "per_problem_log10_rotation_volume": [float(x) for x in lr],
        "per_problem_raw_log10_translation_volume": [float(x) for x in raw_t],
        "per_problem_raw_log10_rotation_volume": [float(x) for x in raw_r],
        "per_problem_valid": [bool(x) for x in valid],
        "per_problem_certified": [bool(x) for x in certified],
        "per_problem_certificate_slack": [float(x) for x in cert_slack],
        "per_problem_certificate_error": cert_err,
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
    p = Path(d) / f"{SLICE}_{name}_n{N_PROBLEMS}.pkl"
    if p.exists():
        with p.open("rb") as f:
            return pickle.load(f)
    return None


def _cache_save(name, obj):
    d = os.environ.get("EVAL_CACHE_DIR")
    if d:
        Path(d).mkdir(parents=True, exist_ok=True)
        with (Path(d) / f"{SLICE}_{name}_n{N_PROBLEMS}.pkl").open("wb") as f:
            pickle.dump(obj, f)


def evaluate_experiment(exp_name, cfg):
    # 1. public inputs only, then run the method
    problems, gen_info = build_problems(cfg, N_PROBLEMS)
    payload = {"split": SLICE, "alpha": cfg["alpha"], "tbound": TBOUND,
               "problems": [public_view(p, i) for i, p in enumerate(problems)]}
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
        contexts = [ProblemContext(p) for p in problems]
        point_sets = []
        for i, p in enumerate(problems):
            pts, v_gt, gt_in = pinf_points(p, i)
            point_sets.append({"points": pts, "v_gt": v_gt, "gt_in_pinf": gt_in})
        base_results, base_diag = {}, {}
        t0 = time.time()
        base_bounds = [baseline_bounds(p, c) for p, c in zip(problems, contexts)]
        print(f"[{exp_name}] evaluator baselines solved in {time.time() - t0:.0f}s", flush=True)
        for name in EVAL_BASELINES:
            base_results[name], base_diag[name] = score_entry([bb[name] for bb in base_bounds],
                                                              problems, point_sets, contexts)
        _cache_save(exp_name, (problems, gen_info, point_sets, base_results, base_diag))
    else:
        problems, gen_info, point_sets, base_results, base_diag = cached
        contexts = [ProblemContext(p) for p in problems]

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
        t0 = time.time()
        try:
            results[name], diagnostics[name] = score_entry(bounds, problems, point_sets, contexts)
        except Exception as exc:
            results[name], diagnostics[name] = failed_metrics(), {"failed": f"scoring error {exc!r}"}
        print(f"[{exp_name}] {name}: {results[name]} ({time.time() - t0:.0f}s)", flush=True)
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
            names = list(required_entries(exp_name)) + list(EVAL_BASELINES)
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

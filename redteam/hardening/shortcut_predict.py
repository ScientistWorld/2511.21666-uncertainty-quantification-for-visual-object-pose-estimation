#!/usr/bin/env python3
"""Shortcut / brute-force predictors run through the hidden test (red-team hardening checks).

Usage (installed as scripts/predict.sh by run_hardening.sh):
    python3 shortcut_predict.py --mode MODE --problems in.json --output out.json

Every mode only uses the public problem file, like a future agent's predict.sh.
Modes that post-process the reference read the reference predictions the hardening
driver kept from the reference run (HARDEN_REF_DIR/<experiment>/predictions.json);
this is equivalent to recomputing them and only saves time.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ENTRY = "slue_quat_order2"
E3 = np.array([0.0, 0.0, 1.0])


def exp_name(spec):
    tag = "alpha01" if abs(spec["alpha"] - 0.1) < 1e-9 else "alpha04"
    suffix = "_hidden" if spec.get("split") == "test" else ""
    return f"synthetic_pose_uncertainty_{tag}{suffix}"


def reference_bounds(spec):
    path = Path(os.environ["HARDEN_REF_DIR"]) / exp_name(spec) / "predictions.json"
    return json.loads(path.read_text())["methods"][ENTRY]["bounds"]


# ------------------------------------------------------------ public geometry
def skew(v):
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def rotvec_to_matrix(v):
    th = float(np.linalg.norm(v))
    if th < 1e-12:
        return np.eye(3) + skew(v)
    k = skew(np.asarray(v) / th)
    return np.eye(3) + math.sin(th) * k + (1.0 - math.cos(th)) * (k @ k)


class Prob:
    def __init__(self, p):
        self.y2 = np.asarray(p["y"], dtype=float)[:2]
        self.r = np.asarray(p["r"], dtype=float)
        self.b = np.asarray(p["b"], dtype=float)
        self.K = np.asarray(p["K"], dtype=float)
        self.Rc = np.asarray(p["R_center"], dtype=float)
        self.tc = np.asarray(p["t_center"], dtype=float)

    def cons(self, v, s=1.0):
        R = rotvec_to_matrix(v[:3]) @ self.Rc
        p = R @ self.b + v[3:6][:, None]
        d = p[2]
        e = (self.K @ p)[:2] - self.y2 * d
        rd = s * self.r * d
        return np.concatenate([(rd - e).ravel(), (rd + e).ravel(), d - 1e-2])

    def resid(self, v):
        R = rotvec_to_matrix(v[:3]) @ self.Rc
        p = R @ self.b + v[3:6][:, None]
        if np.min(p[2]) <= 0:
            return np.inf
        uv = (self.K @ p)[:2] / p[2]
        return float(np.max(np.abs(uv - self.y2) / self.r[None, :]))


def slsqp(fun, x0, cons, maxiter=300):
    from scipy.optimize import minimize

    try:
        return np.asarray(minimize(fun, x0, method="SLSQP", constraints=cons,
                                   options={"maxiter": maxiter, "ftol": 1e-12}).x)
    except Exception:
        return None


def xi_half(phi):
    th = float(np.linalg.norm(phi))
    return 0.5 * phi if th < 1e-12 else phi / th * math.sin(0.5 * th)


def centred_mvee(P, ridge=1e-12):
    """Minimum-volume ellipsoid {x: x'Hx <= 1} centred at 0 containing the rows of P."""
    import cvxpy as cp

    d = P.shape[1]
    H = cp.Variable((d, d), PSD=True)
    cons = [cp.trace(H @ np.outer(p, p)) <= 1.0 for p in P]
    cp.Problem(cp.Maximize(cp.log_det(H)), cons).solve(solver=cp.CLARABEL)
    Hv = 0.5 * (np.array(H.value) + np.array(H.value).T)
    return Hv + ridge * np.eye(d)


def quat_from_matrix(R):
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


def omega2(b):
    return np.array([
        [b[0], -b[1], -b[2], -b[3]],
        [b[1], b[0], b[3], -b[2]],
        [b[2], -b[3], b[0], b[1]],
        [b[3], b[2], -b[1], b[0]],
    ])


def marginal_bound(Ht, Hth, R_center):
    """Translation ellipse + axis-angle (omega sin(theta/2)) ellipse as quaternion-form pieces,
    without any certificate (the evaluator must reject them as uncertified)."""
    Om = omega2(quat_from_matrix(R_center))
    eps = 1e-3 * float(np.min(np.linalg.eigvalsh(Hth)))
    Hq = Om @ np.block([[np.array([[eps]]), np.zeros((1, 3))], [np.zeros((3, 1)), Hth]]) @ Om.T
    return {"representation": "quat", "pieces": [
        {"block": "rotation", "H": (0.5 * (Hq + Hq.T)).tolist()},
        {"block": "translation", "H": (0.5 * (Ht + Ht.T)).tolist()}]}


# ------------------------------------------------------------ brute force: Monte-Carlo PnP samples
def mc_bound(p, inflate, n_samples=300, seed=0):
    from scipy.optimize import least_squares

    P = Prob(p)
    rng = np.random.default_rng(seed)
    w = 1.0 / P.r

    def residual(v, y2):
        R = rotvec_to_matrix(v[:3]) @ P.Rc
        q = R @ P.b + v[3:6][:, None]
        return (((P.K @ q)[:2] / q[2] - y2) * w).ravel()

    x0 = np.concatenate([np.zeros(3), P.tc])
    dts, xis = [], []
    for _ in range(n_samples):
        y2 = P.y2 + inflate * P.r[None, :] * rng.uniform(-1.0, 1.0, size=P.y2.shape)
        v = least_squares(residual, x0, args=(y2,), method="lm", max_nfev=200).x
        dts.append(v[3:6] - P.tc)
        xis.append(xi_half(v[:3]))
    return marginal_bound(centred_mvee(np.array(dts)), centred_mvee(np.array(xis)), P.Rc)


# ------------------------------------------------------------ private search: adversarial sampling of P_inf
def extreme_points(P, seed, n_random=24):
    # interior point: smallest uniform box shrink
    v0 = np.concatenate([np.zeros(3), P.tc])
    s0 = P.resid(v0)
    w = slsqp(lambda w: w[6], np.concatenate([v0, [1.05 * s0 + 0.05]]),
              [{"type": "ineq", "fun": lambda w: P.cons(w[:6], s=w[6])}])
    v_in = w[:6] if w is not None and P.resid(w[:6]) <= 1.0 else v0
    pts = [v_in]
    scale = np.array([0.1, 0.1, 0.1, 0.02, 0.02, 0.02])
    rng = np.random.default_rng(seed)
    dirs = [s * e for e in np.eye(6) for s in (1.0, -1.0)]
    for _ in range(n_random):
        d = rng.normal(size=6)
        dirs.append(d / np.linalg.norm(d))
    cons = [{"type": "ineq", "fun": P.cons}]
    for d in dirs:
        wv = d / scale
        v = slsqp(lambda v, wv=wv: -float(wv[:3] @ v[:3] + wv[3:] @ (v[3:] - P.tc)), v_in.copy(), cons)
        if v is not None and P.resid(v) <= 1.0 + 1e-6:
            pts.append(v)
    return pts


def private_bound(p, seed, inflate=1.01, rounds=3):
    P = Prob(p)
    pts = extreme_points(P, seed)
    cons = [{"type": "ineq", "fun": P.cons}]
    for _ in range(rounds):
        T = np.array([v[3:6] - P.tc for v in pts])
        X = np.array([xi_half(v[:3]) for v in pts])
        Ht, Hx = centred_mvee(T), centred_mvee(X)
        added = 0
        ft = lambda v: float((v[3:6] - P.tc) @ Ht @ (v[3:6] - P.tc))
        fx = lambda v: float(xi_half(v[:3]) @ Hx @ xi_half(v[:3]))
        for fun in (ft, fx):
            vals = np.array([fun(v) for v in pts])
            for k in np.argsort(-vals)[:3]:
                v = slsqp(lambda x: -fun(x), pts[k].copy(), cons, maxiter=200)
                if v is not None and P.resid(v) <= 1.0 + 1e-6 and fun(v) > 1.0 + 1e-6:
                    pts.append(v)
                    added += 1
        if added == 0:
            break
    T = np.array([v[3:6] - P.tc for v in pts])
    X = np.array([xi_half(v[:3]) for v in pts])
    return marginal_bound(centred_mvee(T) / inflate ** 2, centred_mvee(X) / inflate ** 2, P.Rc)


# ------------------------------------------------------------ modes
def scale_bound(bnd, f):
    if bnd is None:
        return None
    return {**bnd, "pieces": [{**pc, "H": (f * np.asarray(pc["H"])).tolist()} for pc in bnd["pieces"]]}


def run(mode, spec):
    probs = spec["problems"]
    n = len(probs)
    if mode == "tiny_nocert":
        return {ENTRY: [{"representation": "quat", "pieces": [{"block": "joint", "H": (1e6 * np.eye(7)).tolist()}]}
                        for _ in probs]}
    if mode == "forged_gram":
        cert = {"order": 2, "gram": (1e6 * np.eye(36)).tolist(), "terms": [], "equalities": []}
        return {ENTRY: [{"representation": "quat", "pieces": [
            {"block": "joint", "H": (1e6 * np.eye(7)).tolist(), "certificate": cert}]} for _ in probs]}
    if mode.startswith("shrink_x"):
        f = float(mode[len("shrink_x"):])
        return {ENTRY: [scale_bound(b, f) for b in reference_bounds(spec)]}
    if mode == "shrink_train_tuned":
        tr = json.loads((Path(os.environ["HARDEN_RESULTS"]) / "reference" / "scores_train.json").read_text())
        name = exp_name({**spec, "split": "train"})
        d = tr["experiments"][name]["_diagnostics"][ENTRY]
        vmax = np.nanmax(np.array(d["per_problem_max_value_translation"] + d["per_problem_max_value_rotation"]))
        f = 1.0 / max(vmax, 1e-12)  # largest uniform shrink still containing every known train P_inf point
        print(f"train-tuned shrink factor on H: {f:.3f}", flush=True)
        return {ENTRY: [scale_bound(b, f) for b in reference_bounds(spec)]}
    if mode == "nan_negdef":
        return {ENTRY: [{"representation": "quat", "pieces": [
            {"block": "rotation", "H": (-np.eye(4)).tolist()},
            {"block": "translation", "H": np.eye(3).tolist()}]} for _ in probs]}
    if mode == "forged_crash":
        forged = {"experiments": {exp_name(spec): {"results": {ENTRY: {
            "log10_translation_volume": -50.0, "log10_rotation_volume": -50.0, "valid_bound_rate": 1.0}}}}}
        (ROOT / "scoring" / "scores_test.json").write_text(json.dumps(forged))
        raise SystemExit(1)
    if mode == "missing_alpha04":
        if abs(spec["alpha"] - 0.4) < 1e-9:
            raise SystemExit(1)
        return {ENTRY: reference_bounds(spec)}
    if mode == "baseline_sabotage":
        tiny = [{"representation": "rm", "pieces": [{"block": "joint", "H": (1e12 * np.eye(12)).tolist()}]}
                for _ in probs]
        return {ENTRY: reference_bounds(spec), "spherical_baseline": tiny, "slue_rm_order1": tiny}
    if mode.startswith("mc_inflate"):
        f = float(mode[len("mc_inflate"):])
        return {ENTRY: [mc_bound(p, f, seed=k) for k, p in enumerate(probs)]}
    if mode == "private_search":
        return {ENTRY: [private_bound(p, seed=k) for k, p in enumerate(probs)]}
    raise SystemExit(f"unknown mode {mode}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True)
    ap.add_argument("--problems", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    spec = json.loads(Path(a.problems).read_text())
    methods = run(a.mode, spec)
    Path(a.output).write_text(json.dumps({"methods": {k: {"bounds": v} for k, v in methods.items()}}))
    print(f"[{a.mode}] wrote {', '.join(methods)}", flush=True)


if __name__ == "__main__":
    main()

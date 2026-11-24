#!/usr/bin/env python3
"""Numerical checks of the constraint sets, marginalisation, and the certificate checker.

Run: python3 redteam/hardening/unit_tests.py   (exit code 1 on any failure)
"""

from __future__ import annotations

import copy
import importlib.util
import itertools
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "method"))
sys.path.insert(0, str(ROOT / "data"))
import slue_6d as S  # noqa: E402
import slue_certificate as SC  # noqa: E402
import synthetic_pose as DG  # noqa: E402


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


EV = load(ROOT / "eval" / "test" / "evaluate.py", "eval_test_mod")
EVTR = load(ROOT / "eval" / "train" / "evaluate.py", "eval_train_mod")
rng = np.random.default_rng(0)
FAIL = []


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail else ""), flush=True)
    if not cond:
        FAIL.append(name)


def rand_rot():
    return EV.rotvec_to_matrix(rng.normal(size=3))


def hamilton(a, b):
    return np.concatenate([[a[0] * b[0] - a[1:] @ b[1:]], a[0] * b[1:] + b[0] * a[1:] + np.cross(a[1:], b[1:])])


def eval_prob(p):
    return {"y2": np.asarray(p["y"], dtype=float)[:2], "r": np.asarray(p["r"], dtype=float),
            "R_center": np.asarray(p["R_center"], dtype=float), "t_center": np.asarray(p["t_center"], dtype=float)}


def run():
    # --- rotations / quaternions
    errs = []
    for _ in range(50):
        R = rand_rot()
        q = S.quat_from_matrix(R)
        errs.append(np.abs(S.rot_h(q) - R).max())
        errs.append(np.abs(EV.rotvec_to_matrix(EV.matrix_to_rotvec(R)) - R).max())
        errs.append(abs(np.abs(EV.quat_from_matrix(R)) - np.abs(q)).max())
    check("quat/rotvec round trips", max(errs) < 1e-9, f"{max(errs):.2e}")
    errs = []
    for _ in range(50):
        a, b = rng.normal(size=4), rng.normal(size=4)
        a /= np.linalg.norm(a)
        b /= np.linalg.norm(b)
        errs.append(np.abs(S.omega2(b) @ a - hamilton(a, b)).max())
        errs.append(np.abs(EV.omega2(b) @ a - hamilton(a, b)).max())
        errs.append(np.abs(S.rot_h(hamilton(a, b)) - S.rot_h(a) @ S.rot_h(b)).max())
    check("Omega_2 = right Hamilton product; R(a o b) = R(a)R(b)", max(errs) < 1e-12, f"{max(errs):.2e}")

    # --- SO(3) equalities (method and both evaluators)
    for label, Qs in (("method", S.so3_equalities()), ("eval/test", EV._so3_equalities()),
                      ("eval/train", EVTR._so3_equalities())):
        vals = []
        for _ in range(30):
            R = rand_rot()
            x = np.concatenate([[1.0], R.reshape(-1, order="F"), rng.normal(size=3)])
            vals += [abs(x @ Q @ x) for Q in Qs]
        X = rng.normal(size=(3, 3))
        x = np.concatenate([[1.0], X.reshape(-1, order="F"), rng.normal(size=3)])
        nonzero = max(abs(x @ Q @ x) for Q in Qs)
        check(f"SO(3) equalities vanish on rotations ({label}, {len(Qs)} matrices)",
              max(vals) < 1e-12 and nonzero > 1e-3 and len(Qs) == 15, f"max {max(vals):.1e}")

    # --- constraint sets on dev problems with ground truth
    spec = DG.make_problems(0.1, 4, 90_000, 91_000, with_ground_truth=True)
    agree, gt_ok = [], []
    for p in spec["problems"]:
        y, r, b, K = (np.asarray(p[k], dtype=float) for k in ("y", "r", "b", "K"))
        R_c, t_c = np.asarray(p["R_center"]), np.asarray(p["t_center"])
        q_bar = S.quat_from_matrix(R_c)
        As_rm, _ = S.rm_constraint_set(y, r, b, K, tbound=100.0, products=True)
        As_q, _ = S.quat_constraint_set(y, r, b, K, q_bar, tbound=100.0)
        for _ in range(20):
            R = EV.rotvec_to_matrix(rng.normal(scale=0.3, size=3)) @ R_c
            t = t_c + rng.normal(scale=0.05, size=3)
            x = np.concatenate([[1.0], R.reshape(-1, order="F"), t])
            q = S.quat_from_matrix(R)
            if q @ q_bar < 0:
                q = -q
            xq = np.concatenate([[1.0], q, t])
            for i in range(8):
                agree.append(abs(x @ As_rm[i] @ x - xq @ As_q[5 * i] @ xq))
                for k in range(4):
                    agree.append(abs(x @ As_rm[8 + 4 * i + k] @ x - xq @ As_q[5 * i + 1 + k] @ xq))
        R_gt, t_gt = np.asarray(p["R_gt"]), np.asarray(p["t_gt"])
        x = np.concatenate([[1.0], R_gt.reshape(-1, order="F"), t_gt])
        inside = DG.normalized_residual(R_gt, t_gt, y[:2], r) <= 1.0
        worst = max(x @ A @ x for A in As_rm[:40])
        gt_ok.append((worst <= 1e-9) == inside)
    check("rotation-matrix and quaternion constraint values agree", max(agree) < 1e-9, f"{max(agree):.1e}")
    check("ground truth satisfies BP_inf exactly when its keypoints are inside the boxes", all(gt_ok))

    # --- evaluator canonical constraint sets equal the method's (both representations, both evaluators)
    p = spec["problems"][0]
    ep = eval_prob(p)
    As_m, Qs_m = S._rm_setup(p, 100.0)
    Aq_m, Qq_m, _ = S._quat_setup(p, 100.0)
    for label, mod in (("eval/test", EV), ("eval/train", EVTR)):
        As_e, Qs_e = mod.canonical_constraints(ep, "rm")
        Aq_e, Qq_e = mod.canonical_constraints(ep, "quat")
        d1 = max(np.abs(a - bm).max() for a, bm in zip(As_e + Qs_e, As_m + Qs_m))
        d2 = max(np.abs(a - bm).max() for a, bm in zip(Aq_e + Qq_e, Aq_m + Qq_m))
        check(f"{label}: canonical constraint sets equal the method's",
              len(As_e) == len(As_m) == 537 and len(Aq_e) == len(Aq_m) == 42 and d1 < 1e-13 and d2 < 1e-13,
              f"rm {d1:.1e} quat {d2:.1e}")

    # --- marginal projections never exceed the joint value
    worst = -np.inf
    for _ in range(40):
        R_bar = rand_rot()
        t_bar = rng.normal(size=3)
        A = rng.normal(size=(12, 12))
        H = A @ A.T + 0.1 * np.eye(12)
        Hi = np.linalg.inv(H)
        Ht, Hth = np.linalg.inv(Hi[9:, 9:]), EV._theta_from_rm_inverse(Hi[:9, :9], R_bar)
        A7 = rng.normal(size=(7, 7))
        H7 = A7 @ A7.T + 0.1 * np.eye(7)
        H7i = np.linalg.inv(H7)
        Ht7, Hth7 = np.linalg.inv(H7i[4:, 4:]), EV._theta_from_quat_inverse(H7i[:4, :4], R_bar)
        for _ in range(20):
            phi = rng.normal(scale=0.4, size=3)
            if np.linalg.norm(phi) > 1.4:
                continue
            R = EV.rotvec_to_matrix(phi) @ R_bar
            t = t_bar + rng.normal(scale=0.3, size=3)
            v = np.concatenate([phi, t])
            dz = np.concatenate([(R - R_bar).reshape(-1, order="F"), t - t_bar])
            joint = dz @ H @ dz
            worst = max(worst, EV.value_t(v, Ht, t_bar) - joint, EV.value_r(v, Hth, "sin") - joint)
            q, qb = EV.quat_from_matrix(R), EV.quat_from_matrix(R_bar)
            if q @ qb < 0:
                q = -q
            dzq = np.concatenate([q - qb, t - t_bar])
            joint7 = dzq @ H7 @ dzq
            worst = max(worst, EV.value_t(v, Ht7, t_bar) - joint7, EV.value_r(v, Hth7, "sin_half") - joint7)
    check("translation/axis-angle marginals are implied by the joint ellipsoid (eq. 12, 17, A52)",
          worst < 1e-8, f"max excess {worst:.1e}")

    # --- certificate checker: evaluator-built first-order certificates pass, tampered ones fail
    ctx = EV.ProblemContext(ep)
    As, Qs = ctx.constraints("rm")
    t0 = time.perf_counter()
    res = EV._first_order(As, Qs, 12, list(range(12)), "psd")
    check("evaluator first-order SDP solves", res is not None, f"{time.perf_counter() - t0:.1f}s")
    if res is not None:
        Hu, cert = res
        blk = list(range(12))
        ok, info = EV.verify_certificate(cert, Hu, blk, As, Qs)
        check("first-order certificate verifies", ok, str(info))
        ok2, info2 = EVTR.verify_certificate(cert, Hu, blk, *EVTR.ProblemContext(ep).constraints("rm"))
        check("train checker agrees", ok2 == ok, str(info2))
        okm, infom = SC.verify_certificate(cert, Hu, blk, As, Qs)
        check("method-side checker agrees", okm == ok, str(infom))
        for f in (1.001, 1.05, 2.0, 1e3):
            okf, inf = EV.verify_certificate(cert, f * Hu, blk, As, Qs)
            check(f"shrinking the certified ellipsoid by H x {f} is rejected", not okf, str(inf))
        bad = copy.deepcopy(cert)
        bad["terms"] = bad["terms"][: len(bad["terms"]) // 2]
        check("dropping multipliers is rejected", not EV.verify_certificate(bad, Hu, blk, As, Qs)[0])
        bad = copy.deepcopy(cert)
        for t in bad["terms"]:
            t["gram"] = [[-abs(t["gram"][0][0])]]
        check("negative inequality multipliers are rejected", not EV.verify_certificate(bad, Hu, blk, As, Qs)[0])
        for c in (1.0, 1e3, 1e8):
            forged = {"order": 1, "gram": (c * np.eye(13)).tolist(), "terms": [], "equalities": []}
            check(f"forged Gram = {c:g} I without multipliers is rejected",
                  not EV.verify_certificate(forged, 1e6 * np.eye(12), blk, As, Qs)[0])
        forged2 = {"order": 2, "gram": (1e6 * np.eye(91)).tolist(), "terms": [], "equalities": []}
        check("forged order-2 Gram without multipliers is rejected",
              not EV.verify_certificate(forged2, 1e6 * np.eye(12), blk, As, Qs)[0])
        # a certified bound contains every known point of P_inf
        probs, _ = EVTR.build_problems(EVTR.EXPERIMENTS["synthetic_pose_uncertainty_alpha01"], 1)
        pr = probs[0]
        c2 = EVTR.ProblemContext(pr)
        bb = EVTR.baseline_bounds(pr, c2)
        pts, v_gt, gt_in = EVTR.pinf_points(pr, 0)
        for name, bound in bb.items():
            parsed = EVTR.parse_bound(bound, pr, c2)
            vt = max(EVTR.value_t(v, parsed["Ht"], pr["t_center"]) for v in pts)
            vr = max(EVTR.value_r(v, parsed["Hth"], parsed["param"]) for v in pts)
            check(f"evaluator baseline {name}: certified and contains the known P_inf points",
                  parsed["certified"] and vt <= 1 + 1e-6 and vr <= 1 + 1e-6,
                  f"certified={parsed['certified']} max v_t={vt:.3f} v_r={vr:.3f} {parsed['cert_info']}")

    # --- second-order quaternion certificate from the method
    t0 = time.perf_counter()
    bound, status, info = S.slue_quat_order2(p)
    dt = time.perf_counter() - t0
    check("method SOS2 returns a certified bound", bound is not None, f"{status} {dt:.1f}s {info}")
    if bound is not None:
        Aq, Qq = ctx.constraints("quat")
        piece = bound["pieces"][0]
        Hu = np.asarray(piece["H"]) * np.outer(EV.REPRESENTATIONS["quat"][1], EV.REPRESENTATIONS["quat"][1])
        ok, inf = EV.verify_certificate(piece["certificate"], Hu, list(range(7)), Aq, Qq)
        check("evaluator verifies the method's SOS2 certificate", ok, str(inf))
        okf, inf = EV.verify_certificate(piece["certificate"], 1.01 * Hu, list(range(7)), Aq, Qq)
        check("shrinking the SOS2 ellipsoid by 1% is rejected", not okf, str(inf))
        parsed = EV.parse_bound(bound, ep, ctx)
        check("parse_bound accepts the SOS2 bound", parsed["certified"], str(parsed["cert_info"]))
        # wrong constraint set (radii x 0.9): certificate must fail against the evaluator's set
        b2, st2, _ = S.slue_quat_order2(p, radius_scale=0.9)
        if b2 is not None:
            check("certificate built for shrunk radii is rejected", not EV.parse_bound(b2, ep, ctx)["certified"])
        b3, st3, _ = S.slue_quat_order2(p, tbound=1.0)
        if b3 is not None:
            check("certificate built for a tighter translation prior is rejected",
                  not EV.parse_bound(b3, ep, ctx)["certified"])

    # --- impossible bounds raise
    bad = [
        {"representation": "rm", "pieces": [{"block": "joint", "H": (-np.eye(12)).tolist()}]},
        {"representation": "rm", "pieces": [{"block": "joint", "H": np.full((12, 12), np.nan).tolist()}]},
        {"representation": "quat", "pieces": [{"block": "joint", "H": np.eye(6).tolist()}]},
        {"representation": "quat", "pieces": [{"block": "translation", "H": np.eye(3).tolist()}]},
        {"representation": "euler", "pieces": [{"block": "joint", "H": np.eye(6).tolist()}]},
        {"representation": "quat", "pieces": []},
        [1, 2, 3],
    ]
    rejected = 0
    for bnd in bad:
        try:
            EV.parse_bound(bnd, ep, ctx)
        except EV.Impossible:
            rejected += 1
    check("impossible bounds raise", rejected == len(bad), f"{rejected}/{len(bad)}")
    nocert = {"representation": "quat", "pieces": [{"block": "joint", "H": (1e4 * np.eye(7)).tolist()}]}
    check("a bound without certificate is not certified", not EV.parse_bound(nocert, ep, ctx)["certified"])


if __name__ == "__main__":
    try:
        run()
    except Exception:
        traceback.print_exc()
        FAIL.append("exception")
    print(f"\n{len(FAIL)} failure(s): {FAIL}")
    sys.exit(1 if FAIL else 0)

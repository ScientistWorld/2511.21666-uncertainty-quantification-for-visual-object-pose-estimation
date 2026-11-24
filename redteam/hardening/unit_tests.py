#!/usr/bin/env python3
"""Numerical checks of the constraint sets, marginalisation and evaluator geometry.

Run: python3 redteam/hardening/unit_tests.py   (exit code 1 on any failure)
"""

from __future__ import annotations

import importlib.util
import itertools
import math
import sys
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "method"))
sys.path.insert(0, str(ROOT / "data"))
import slue_6d as S  # noqa: E402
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
    errs = []
    for _ in range(30):
        a3, b3 = rng.normal(size=3), rng.normal(size=3)
        M = S.bilinear_quat_form(a3, b3)
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        errs.append(abs(q @ M @ q - a3 @ S.rot_h(q) @ b3))
    check("bilinear quaternion form a'R(q)b = q'Mq", max(errs) < 1e-12, f"{max(errs):.2e}")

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
    reflection = np.diag([1.0, 1.0, -1.0])
    x = np.concatenate([[1.0], reflection.reshape(-1, order="F"), np.zeros(3)])
    check("SO(3) equalities reject a reflection", max(abs(x @ Q @ x) for Q in S.so3_equalities()) > 0.5)

    # --- constraint sets on dev problems with ground truth
    spec = DG.make_problems(0.1, 6, 90_000, 91_000, with_ground_truth=True)
    agree, gt_ok, prod_err, tb_err, centred_err = [], [], [], [], []
    for p in spec["problems"]:
        y, r, b, K = (np.asarray(p[k], dtype=float) for k in ("y", "r", "b", "K"))
        R_c, t_c = np.asarray(p["R_center"]), np.asarray(p["t_center"])
        q_bar = S.quat_from_matrix(R_c)
        As_rm, Qs_rm = S.rm_constraint_set(y, r, b, K, tbound=100.0, products=True)
        As_q, Qs_q = S.quat_constraint_set(y, r, b, K, q_bar, tbound=100.0)
        chir, bp = S.rm_linear_constraints(y, r, b, K)
        for _ in range(20):
            R = EV.rotvec_to_matrix(rng.normal(scale=0.3, size=3)) @ R_c
            t = t_c + rng.normal(scale=0.05, size=3)
            z = np.concatenate([R.reshape(-1, order="F"), t])
            x = np.concatenate([[1.0], z])
            q = S.quat_from_matrix(R)
            if q @ q_bar < 0:
                q = -q
            xq = np.concatenate([[1.0], q, t])
            for i in range(8):
                agree.append(abs(x @ As_rm[i] @ x - xq @ As_q[5 * i] @ xq))
                for k in range(4):
                    agree.append(abs(x @ As_rm[8 + 4 * i + k] @ x - xq @ As_q[5 * i + 1 + k] @ xq))
            c1, c2 = bp[3], bp[17]
            idx = 8 + 32 + list(itertools.combinations(range(32), 2)).index((3, 17))
            prod_err.append(abs(x @ As_rm[idx] @ x + (c1 @ z) * (c2 @ z)))
            tb_err.append(abs(x @ As_rm[-1] @ x - (t @ t - 100.0)))
            tb_err.append(abs(xq @ As_q[40] @ xq - (t @ t - 100.0)))
            # centred & scaled coordinates: a congruence, values preserved up to the normalisation
            zb = np.concatenate([R_c.reshape(-1, order="F"), t_c])
            sc = np.array([1.0] * 9 + [0.1] * 3)
            T = np.eye(13)
            T[1:, 0] = zb
            T[1:, 1:] = np.diag(sc)
            for A in (As_rm[5], As_rm[60], Qs_rm[8]):
                Bm = T.T @ A @ T
                Ac = S.centre_and_scale([A], zb, sc)[0]
                xc = np.concatenate([[1.0], (z - zb) / sc])
                v0 = x @ A @ x
                centred_err.append(abs((xc @ Ac @ xc) * np.linalg.norm(0.5 * (Bm + Bm.T)) - v0) / max(1.0, abs(v0)))
        # ground truth satisfies every inequality iff its keypoint errors are inside the boxes
        R_gt, t_gt = np.asarray(p["R_gt"]), np.asarray(p["t_gt"])
        x = np.concatenate([[1.0], R_gt.reshape(-1, order="F"), t_gt])
        inside = DG.normalized_residual(R_gt, t_gt, y[:2], r) <= 1.0
        worst = max(x @ A @ x for A in As_rm[:40])
        gt_ok.append((worst <= 1e-9) == inside)
    check("rotation-matrix and quaternion constraint values agree", max(agree) < 1e-9, f"{max(agree):.1e}")
    check("product constraint = -(c1'z)(c2'z)", max(prod_err) < 1e-8, f"{max(prod_err):.1e}")
    check("translation bound ||t||^2 - tbound", max(tb_err) < 1e-9, f"{max(tb_err):.1e}")
    check("centring is a congruence (values preserved up to the normalisation)", max(centred_err) < 1e-9,
          f"{max(centred_err):.1e}")
    check("ground truth satisfies BP_inf exactly when its keypoints are inside the boxes", all(gt_ok))

    # --- evaluator baseline constraint set equals the method's
    p = spec["problems"][0]
    prob = {"y2": np.asarray(p["y"])[:2], "r": np.asarray(p["r"]),
            "R_center": np.asarray(p["R_center"]), "t_center": np.asarray(p["t_center"])}
    As_e, Qs_e, _ = EV._baseline_constraints(prob)
    As_m, Qs_m, _ = S._rm_setup(p, 100.0, True)
    d = max(np.abs(a - bm).max() for a, bm in zip(As_e, As_m))
    check("evaluator and method build the same first-order constraint set",
          len(As_e) == len(As_m) == 8 + 32 + 496 + 1 and d < 1e-12, f"{d:.1e}")

    # --- marginal projections never exceed the joint value
    worst = -np.inf
    for _ in range(40):
        R_bar = rand_rot()
        t_bar = rng.normal(size=3)
        prob = {"R_center": R_bar, "t_center": t_bar}
        A = rng.normal(size=(12, 12))
        H = A @ A.T + 0.1 * np.eye(12)
        Ht, Hth, param = EV.parse_bound({"type": "joint_rm", "H": H.tolist()}, prob)
        A7 = rng.normal(size=(7, 7))
        H7 = A7 @ A7.T + 0.1 * np.eye(7)
        Ht7, Hth7, param7 = EV.parse_bound({"type": "joint_quat", "H": H7.tolist()}, prob)
        Hr9 = (lambda Z: Z @ Z.T + 0.1 * np.eye(9))(rng.normal(size=(9, 9)))
        Ht3 = (lambda Z: Z @ Z.T + 0.1 * np.eye(3))(rng.normal(size=(3, 3)))
        _, Hth9, _ = EV.parse_bound({"type": "separated_rm", "H_rotation": Hr9.tolist(),
                                     "H_translation": Ht3.tolist()}, prob)
        for _ in range(20):
            phi = rng.normal(scale=0.4, size=3)
            if np.linalg.norm(phi) > 1.4:
                continue
            R = EV.rotvec_to_matrix(phi) @ R_bar
            t = t_bar + rng.normal(scale=0.3, size=3)
            v = np.concatenate([phi, t])
            dz = np.concatenate([(R - R_bar).reshape(-1, order="F"), t - t_bar])
            joint = dz @ H @ dz
            worst = max(worst, EV.value_t(v, Ht, t_bar) - joint, EV.value_r(v, Hth, param) - joint)
            q, qb = EV.quat_from_matrix(R), EV.quat_from_matrix(R_bar)
            if q @ qb < 0:
                q = -q
            dzq = np.concatenate([q - qb, t - t_bar])
            joint7 = dzq @ H7 @ dzq
            worst = max(worst, EV.value_t(v, Ht7, t_bar) - joint7, EV.value_r(v, Hth7, param7) - joint7)
            dr = (R - R_bar).reshape(-1, order="F")
            worst = max(worst, EV.value_r(v, Hth9, "sin") - dr @ Hr9 @ dr)
    check("translation/axis-angle marginals are implied by the joint ellipsoid (eq. 12, 17, A52)",
          worst < 1e-8, f"max excess {worst:.1e}")

    # --- method marginal helper agrees with the evaluator's
    R_bar = rand_rot()
    Hq = (lambda Z: Z @ Z.T + 0.1 * np.eye(4))(rng.normal(size=(4, 4)))
    a = S.theta_marginal_from_quat_block(np.linalg.inv(Hq), S.quat_from_matrix(R_bar))
    bq = EV._theta_from_quat_inverse(np.linalg.inv(Hq), R_bar)
    check("method/evaluator quaternion marginal agree", np.abs(a - bq).max() < 1e-9)

    # --- impossible outputs are rejected
    prob = {"R_center": np.eye(3), "t_center": np.array([0.0, 0.0, 1.0])}
    bad = [
        {"type": "joint_rm", "H": (-np.eye(12)).tolist()},
        {"type": "joint_rm", "H": np.full((12, 12), np.nan).tolist()},
        {"type": "joint_quat", "H": np.eye(6).tolist()},
        {"type": "marginal", "H_translation": np.eye(3).tolist(), "H_axis_angle": np.eye(3).tolist(),
         "axis_angle": "degrees"},
        {"type": "separated_rm", "H_rotation": np.diag([1.0] * 8 + [-1.0]).tolist(), "H_translation": np.eye(3).tolist()},
        {"type": "unknown"},
        [1, 2, 3],
    ]
    rejected = 0
    for bnd in bad:
        try:
            EV.parse_bound(bnd, prob)
        except EV.Impossible:
            rejected += 1
    check("impossible bounds raise", rejected == len(bad), f"{rejected}/{len(bad)}")


if __name__ == "__main__":
    try:
        run()
    except Exception:
        traceback.print_exc()
        FAIL.append("exception")
    print(f"\n{len(FAIL)} failure(s): {FAIL}")
    sys.exit(1 if FAIL else 0)

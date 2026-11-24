#!/usr/bin/env python3
"""Honest SLUE variants (better / weaker / diagnostic) in the gym's prediction contract.

Starts from the reference prediction files and replaces only the entries that
this variant recomputes, so the hidden test scores them exactly like the
reference entries.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from rtlib import (
    TAGS,
    ellipsoid_entry,
    load_pristine,
    problems_for,
    separated_entry,
    slue_order1,
    write_predictions,
)
import slue_6d  # method/ (improve mode)

SOLVER_OPTS = {
    "CLARABEL": {},
    "SCS": {"max_iters": 50000, "eps_abs": 1e-7, "eps_rel": 1e-7},
}


def parse() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", default="rm1", help="comma list of rm1, split, quat1")
    ap.add_argument("--products", action="store_true",
                    help="add the paper's pairwise backprojection products (Julia p=Inf path)")
    ap.add_argument("--no-keypoints", action="store_true",
                    help="drop every keypoint constraint (only SO(3) + translation bound)")
    ap.add_argument("--normalize", action="store_true",
                    help="scale every half-space c'x<=0 to unit ||c|| before building products "
                         "(same constraint set, better conditioning)")
    ap.add_argument("--radii-scale", type=float, default=1.0)
    ap.add_argument("--tbound", type=float, default=4.0)
    ap.add_argument("--engine", choices=["method", "vectorized"], default="method")
    ap.add_argument("--solvers", default="CLARABEL")
    ap.add_argument("--log", default=None)
    return ap.parse_args()


def build_As(p: dict, args) -> list:
    if args.no_keypoints:
        return []
    r = np.asarray(p["r"], float) * args.radii_scale
    y, b, K = p["y_homog"], p["b"], p["K"]
    As = list(slue_6d.uncertaintyset_linf_R(y, r, b, K, include_backprojection_products=False))
    if args.normalize:
        # every base constraint is linear: A = [[0, c'/2], [c/2, 0]]
        As = [A / np.linalg.norm(2.0 * A[0, 1:]) for A in As]
        if args.products:
            N = y.shape[1]
            cs = [2.0 * As[k][0, 1:] for k in range(5 * N) if k % 5 != 0]  # backprojection only
            for i in range(len(cs)):
                for j in range(i, len(cs)):
                    A = np.zeros((13, 13))
                    P = -np.outer(cs[i], cs[j])
                    A[1:, 1:] = P + P.T
                    As.append(A)
        return As
    if args.products:
        N = y.shape[1]
        nb, base = 4 * N, 5 * N
        full = slue_6d.uncertaintyset_linf_R(y, r, b, K, include_backprojection_products=True)
        assert len(full) == base + nb * nb, len(full)
        # A(c_i, c_j) == A(c_j, c_i): keep i <= j (same constraint set as the Julia loop)
        As += [full[base + i * nb + j] for i in range(nb) for j in range(i, nb)]
    return As


def solve_rm(p: dict, As: list, args, block=None):
    Bs = slue_6d.SO3_constraints()
    if args.engine == "method":
        if block is None:
            H, st = slue_6d.bounding_ellipse_R(p["center_rm"], As, Bs, args.tbound, True)
        else:
            H, st = slue_6d._bounding_ellipse_R_block(
                p["center_rm"], As, Bs, tbound=args.tbound, silent=True, block_indices=block
            )
        return H, str(st), "CLARABEL"
    solvers = [(s, SOLVER_OPTS.get(s, {})) for s in args.solvers.split(",")]
    return slue_order1(p["center_rm"], As, Bs, args.tbound, block=block, solvers=solvers)


def solve_quat1(p: dict, args):
    r = np.asarray(p["r"], float) * args.radii_scale
    As = [] if args.no_keypoints else slue_6d.uncertaintyset_linf_q(p["y_homog"], r, p["b"], p["K"])
    if args.engine == "method":
        H, st = slue_6d.bounding_ellipse_q(p["center_q"], As, [slue_6d.qunit_constraint()], args.tbound, True)
        return H, str(st), "CLARABEL"
    # Same LMI as slue_6d.bounding_ellipse_q, including its translation-bound rows
    # (homogeneous indices 4..6, as in the packaged quaternion order-1 and order-2
    # code), with a solver fallback.
    solvers = [(s, SOLVER_OPTS.get(s, {})) for s in args.solvers.split(",")]
    return slue_order1(p["center_q"], As, [slue_6d.qunit_constraint()], args.tbound,
                       solvers=solvers, t_rows=[4, 5, 6])


def main() -> None:
    args = parse()
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    log: dict = {"args": vars(args), "tags": {}}
    for tag in TAGS:
        payload = load_pristine(tag)
        problems, radii = problems_for(payload["metadata"])
        payload["metadata"]["tbound"] = args.tbound
        tlog: dict = {}
        if "rm1" in methods:
            Hs, sts, times, used = [], [], [], []
            for p in problems:
                t0 = time.perf_counter()
                H, st, solver = solve_rm(p, build_As(p, args), args)
                times.append(time.perf_counter() - t0)
                Hs.append(H)
                sts.append(st if H is not None else f"failed:{st}")
                used.append(solver)
            payload["methods"]["slue_rm_order1"] = ellipsoid_entry(Hs, "ellipsoid", sts, times)
            tlog["rm1"] = {"statuses": sts, "solvers": used, "times": times}
            print(tag, "rm1", sts, used, flush=True)
        if "split" in methods:
            Hr_s, Ht_s, st_r, st_t, times = [], [], [], [], []
            for p in problems:
                t0 = time.perf_counter()
                As = build_As(p, args)
                Hr, sr, _ = solve_rm(p, As, args, block=list(range(9)))
                Ht, s_t, _ = solve_rm(p, As, args, block=list(range(9, 12)))
                times.append(time.perf_counter() - t0)
                Hr_s.append(Hr)
                Ht_s.append(Ht)
                st_r.append(sr if Hr is not None else f"failed:{sr}")
                st_t.append(s_t if Ht is not None else f"failed:{s_t}")
            payload["methods"]["slue_rm_order1_split"] = separated_entry(Hr_s, Ht_s, st_r, st_t, times)
            tlog["split"] = {"rotation_statuses": st_r, "translation_statuses": st_t, "times": times}
            print(tag, "split", st_r, st_t, flush=True)
        if "quat1" in methods:
            Hs, sts, times = [], [], []
            for p in problems:
                t0 = time.perf_counter()
                H, st, _ = solve_quat1(p, args)
                times.append(time.perf_counter() - t0)
                Hs.append(H)
                sts.append(st if H is not None else f"failed:{st}")
            entry = ellipsoid_entry(Hs, "ellipsoid_quat", sts, times)
            payload["methods"]["slue_quat_order1"] = entry
            tlog["quat1"] = {"statuses": sts, "times": times}
            print(tag, "quat1", sts, flush=True)
        write_predictions(tag, payload)
        log["tags"][tag] = tlog
    if args.log:
        with open(args.log, "w") as f:
            json.dump(log, f, indent=2)


if __name__ == "__main__":
    main()

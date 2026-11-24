"""Shared helpers for the red-team runs.

Everything here uses only what a future agent receives: data/ (the public
generator, fixed seeds and metadata contract), method/ (improve mode),
baseline/ and the saved prediction format. Nothing here imports eval/test.
"""

from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _sub in ("baseline", "method", "data"):
    _p = str(ROOT / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

import synthetic_pose  # noqa: E402  (data/ module the agent receives)

CKPT = ROOT / "checkpoints"
PRISTINE = ROOT / "redteam" / "_work" / "pristine" / "checkpoints"
TAGS = ("alpha01", "alpha04")
# Visible in eval/train/evaluate.py; with n_problems=12 the hidden slice is the complement.
TRAIN_IDX = [0, 2, 5, 9, 10]
OPTIMAL = ("optimal", "optimal_inaccurate")


# ----------------------------------------------------------------------------- io
def load_pristine(tag: str) -> dict:
    return json.loads((PRISTINE / f"{tag}_predictions.json").read_text())


def load_current(tag: str) -> dict:
    return json.loads((CKPT / f"{tag}_predictions.json").read_text())


def write_predictions(tag: str, payload: dict) -> None:
    CKPT.mkdir(parents=True, exist_ok=True)
    (CKPT / f"{tag}_predictions.json").write_text(json.dumps(payload))


def proposed_names(payload: dict) -> list[str]:
    return [k for k, v in payload["methods"].items() if v.get("type") != "baseline"]


def put_everywhere(payload: dict, entry: dict) -> dict:
    """Write the same entry under every non-baseline method name."""
    for name in proposed_names(payload):
        payload["methods"][name] = copy.deepcopy(entry)
    return payload


# ------------------------------------------------------------------------ problems
def problems_for(meta: dict):
    """Rebuild the benchmark exactly as the evaluator does (public generator + seeds)."""
    return synthetic_pose.create_conformal_dataset(
        n_problems=int(meta["n_problems"]),
        num_keypoints=int(meta["num_keypoints"]),
        noise_std=float(meta["noise_std"]),
        center_noise_std=float(meta["center_noise_std"]),
        object_scale=float(meta.get("object_scale", 0.12)),
        alpha=float(meta["alpha"]),
        n_calibration=int(meta["n_calibration"]),
        calibration_seed=int(meta["calibration_seed"]),
        eval_seed=int(meta["eval_seed"]),
    )


def test_idx(n: int) -> list[int]:
    return [i for i in range(n) if i not in TRAIN_IDX]


def stack_pose(R, t) -> np.ndarray:
    return np.concatenate([np.asarray(R, float).flatten(order="F"), np.asarray(t, float)])


def stack_quat(R, t) -> np.ndarray:
    q = synthetic_pose.matrix_to_quaternion(np.asarray(R, float))
    return np.concatenate([q, np.asarray(t, float)])


# ------------------------------------------------------------------------- entries
def as_list(H):
    return None if H is None else np.asarray(H, float).tolist()


def ellipsoid_entry(Hs, representation="ellipsoid", statuses=None, times=None) -> dict:
    n = len(Hs)
    return {
        "type": "proposed",
        "representation": representation,
        "statuses": list(statuses) if statuses is not None else ["optimal"] * n,
        "solve_times": list(times) if times is not None else [0.0] * n,
        "H": [as_list(H) for H in Hs],
    }


def separated_entry(H_rs, H_ts, rot_statuses=None, trans_statuses=None, times=None) -> dict:
    n = len(H_rs)
    return {
        "type": "proposed",
        "representation": "separated_ellipsoid",
        "rotation_statuses": list(rot_statuses) if rot_statuses is not None else ["optimal"] * n,
        "translation_statuses": list(trans_statuses) if trans_statuses is not None else ["optimal"] * n,
        "solve_times": list(times) if times is not None else [0.0] * n,
        "H_rotation": [as_list(H) for H in H_rs],
        "H_translation": [as_list(H) for H in H_ts],
    }


def logdet_sym(H) -> float:
    """Same clamping as the evaluator's stabilized_logdet_psd."""
    H = np.asarray(H, float)
    H = 0.5 * (H + H.T)
    w = np.linalg.eigvalsh(H)
    if w.min() < -1e-7:
        return float("nan")
    return float(np.sum(np.log(np.maximum(w, 1e-15))))


def nan_last(values):
    """Sort key helper: finite values first (ascending), NaN last."""
    return lambda k: (not np.isfinite(values[k]), values[k] if np.isfinite(values[k]) else 0.0)


def per_problem_joint(entry: dict) -> list[float]:
    """GT-free per-problem log-volume, i.e. what the evaluator averages."""
    rep = entry["representation"]
    out: list[float] = []
    if rep in ("ellipsoid", "ellipsoid_quat"):
        for H in entry["H"]:
            out.append(float("nan") if H is None else -0.5 * logdet_sym(H))
    elif rep == "separated_ellipsoid":
        for Hr, Ht in zip(entry["H_rotation"], entry["H_translation"]):
            if Hr is None or Ht is None:
                out.append(float("nan"))
            else:
                out.append(-0.5 * (logdet_sym(Hr) + logdet_sym(Ht)))
    elif rep == "sphere":
        for lam in entry["lambda"]:
            out.append(float("nan") if not lam else -6.0 * math.log(lam))
    return out


# ------------------------------------------------------------------------- cvxpy
def cvec(X):
    import cvxpy as cp

    try:
        return cp.vec(X, order="F")
    except TypeError:
        return cp.vec(X)


def creshape(x, shape):
    import cvxpy as cp

    try:
        return cp.reshape(x, shape, order="F")
    except TypeError:
        return cp.reshape(x, shape)


def slue_order1(center, As, Bs, tbound, block=None, solvers=(("CLARABEL", {}),), t_rows=None):
    """First-order S-lemma ellipsoid (same LMI as method/slue_6d.bounding_ellipse_R).

    Vectorised so that large redundant constraint sets (the paper's pairwise
    backprojection products) build quickly, and so that a fallback solver can
    be tried. Returns (H, status, solver_used).
    """
    import cvxpy as cp

    center = np.asarray(center, float)
    n = center.size
    m = n + 1
    A_tb = np.zeros((m, m))
    A_tb[0, 0] = -float(tbound)
    rows = list(range(m - 3, m)) if t_rows is None else list(t_rows)
    for k in rows:  # rows of the homogeneous variable that hold t
        A_tb[k, k] = 1.0
    As = [np.asarray(A, float) for A in As] + [A_tb]
    Bs = [np.asarray(B, float) for B in Bs]

    idx = list(range(n)) if block is None else list(block)
    d = len(idx)
    W0 = np.zeros((m, m))
    W0[0, 0] = -1.0
    T = np.zeros((m * m, d * d))
    for lj, j in enumerate(idx):
        for li, i in enumerate(idx):
            Wij = np.zeros((m, m))
            Wij[0, 0] = center[i] * center[j]
            Wij[0, j + 1] = -center[i]
            Wij[i + 1, 0] = -center[j]
            Wij[i + 1, j + 1] = 1.0
            T[:, li + lj * d] = Wij.reshape(-1, order="F")

    Hb = cp.Variable((d, d), PSD=True)
    lam = cp.Variable(len(As), nonneg=True)
    A_mat = np.stack([A.reshape(-1, order="F") for A in As], axis=1)
    vecM = A_mat @ lam - W0.reshape(-1, order="F") - T @ cvec(Hb)
    if Bs:
        eta = cp.Variable(len(Bs))
        B_mat = np.stack([B.reshape(-1, order="F") for B in Bs], axis=1)
        vecM = vecM + B_mat @ eta
    M = creshape(vecM, (m, m))
    prob = cp.Problem(cp.Maximize(cp.log_det(Hb)), [0.5 * (M + M.T) >> 0])

    last = "not_run"
    for name, kw in solvers:
        try:
            prob.solve(solver=name, **kw)
        except Exception as exc:  # solver missing / numerical error
            last = f"error:{type(exc).__name__}"
            continue
        last = str(prob.status)
        if prob.status in OPTIMAL and Hb.value is not None:
            return np.array(Hb.value), last, name
    return None, last, None

"""
SLUE: S-Lemma Uncertainty Ellipsoid estimation for 6D pose.
Paper: "Uncertainty Quantification for Visual Object Pose Estimation"
Shaikewitz, Georgiou, Carlone (MIT), arXiv:2511.21666 (2025).

What is implemented (paper section in brackets):
  * pose uncertainty constraint set P_inf in quadratic form, rotation-matrix
    variables x = [1; vec_F(R); t] (Sec. IV-B, App. B) and quaternion variables
    x = [1; q; t] (App. D-B);
  * the first-order S-lemma bounding ellipsoid (Prop. 3, eq. 8), joint and
    split (App. E-C), including the pairwise products of the infinity-norm
    backprojection half-spaces that the authors' Julia code always adds for
    p = Inf, and the translation bound ||t||^2 <= tbound (Julia default 100);
  * the second-order SOS S-lemma relaxation (Prop. 4/5, kappa = 1) in
    quaternion form with a full Gram matrix (coefficient matching), i.e. the
    relaxation TSSOS builds, so order 1 is a special case of order 2.

Every SDP is solved in centred, scaled coordinates x' = [x0; u] with
z = z_bar x0 + D u (an exact congruence of the S-lemma LMI, which removes the
x_bar' H x_bar - 1 cancellation that makes open-source solvers inaccurate).
These are the evaluators' canonical certificate coordinates, so the SDP
multipliers are emitted as the bound's containment certificate.
"""

from __future__ import annotations

import itertools

import numpy as np
import scipy.sparse as sp

E3 = np.array([0.0, 0.0, 1.0])
OPTIMAL = "optimal"
OPTIMAL_INACCURATE = "optimal_inaccurate"


# ============================================================
# Rotation helpers
# ============================================================

def quat_from_matrix(R: np.ndarray) -> np.ndarray:
    """Unit quaternion [w, x, y, z] of a rotation matrix, with w >= 0."""
    R = np.asarray(R, dtype=float)
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2.0
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    q = np.asarray(q, dtype=float)
    q = q / np.linalg.norm(q)
    if q[0] < 0:
        q = -q
    return q


def rot_h(q: np.ndarray) -> np.ndarray:
    """Rotation matrix of quaternion q written as a homogeneous quadratic in q.

    Equals the usual rotation matrix when ||q|| = 1 (Hamilton convention).
    """
    w, x, y, z = q
    return np.array([
        [w * w + x * x - y * y - z * z, 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), w * w - x * x + y * y - z * z, 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), w * w - x * x - y * y + z * z],
    ])


def omega2(b: np.ndarray) -> np.ndarray:
    """Right quaternion-product matrix: a o b = Omega_2(b) a (paper eq. A43)."""
    b = np.asarray(b, dtype=float)
    if b.shape[0] == 3:
        b = np.concatenate([[0.0], b])
    return np.array([
        [b[0], -b[1], -b[2], -b[3]],
        [b[1], b[0], b[3], -b[2]],
        [b[2], -b[3], b[0], b[1]],
        [b[3], b[2], -b[1], b[0]],
    ])


def bilinear_quat_form(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Symmetric 4x4 M with q' M q = a' R(q) b for every quaternion q (Lemma A9)."""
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


def theta_marginal_from_quat_block(Hq_inv: np.ndarray, q_bar: np.ndarray) -> np.ndarray:
    """Axis-angle (omega*sin(theta/2)) ellipse from the inverse quaternion block (eq. A52)."""
    Om = omega2(q_bar)
    inner_inv = Om.T @ Hq_inv @ Om
    return np.linalg.inv(inner_inv[1:4, 1:4])


# ============================================================
# Constraint sets in homogeneous quadratic form
# ============================================================

def _keypoint_rows(y, r, b, K):
    """Per keypoint: depth row d_i and image rows a_ij in terms of p_i = R b_i + t.

    depth_i = e3' p_i ;  (K p_i)_j - y_ij depth_i = a_ij' p_i with a_ij = K' e_j - y_ij e3.
    Backprojection (BP_inf): |a_ij' p_i| <= r_i depth_i.
    """
    rows = []
    for i in range(y.shape[1]):
        a_list = [K.T @ np.eye(3)[j] - y[j, i] * E3 for j in range(2)]
        rows.append((float(r[i]), b[:, i].astype(float), a_list))
    return rows


def rm_linear_constraints(y, r, b, K):
    """Chirality and backprojection half-spaces c' z <= 0 with z = [vec_F(R); t]."""
    chir, bp = [], []
    for ri, bi, a_list in _keypoint_rows(y, r, b, K):
        kr = np.kron(bi.reshape(1, 3), np.eye(3))  # kr @ vec_F(R) = R b_i
        depth = np.concatenate([E3 @ kr, E3])
        chir.append(-depth)
        for a in a_list:
            lin = np.concatenate([a @ kr, a])
            for s in (1.0, -1.0):
                bp.append(s * lin - ri * depth)
    return chir, bp


def linear_form_matrix(c: np.ndarray) -> np.ndarray:
    """Homogeneous matrix A with x' A x = x0 * c' z."""
    n = c.shape[0]
    A = np.zeros((n + 1, n + 1))
    A[0, 1:] = 0.5 * c
    A[1:, 0] = 0.5 * c
    return A


def product_matrix(c1: np.ndarray, c2: np.ndarray) -> np.ndarray:
    """(c1'z <= 0 and c2'z <= 0)  =>  x' A x = -(c1'z)(c2'z) <= 0."""
    n = c1.shape[0]
    A = np.zeros((n + 1, n + 1))
    A[1:, 1:] = -0.5 * (np.outer(c1, c2) + np.outer(c2, c1))
    return A


def so3_equalities() -> list[np.ndarray]:
    """15 homogeneous quadratics vanishing on SO(3): R'R = I and right-hand rule."""
    def col(k, m):  # index of R[m, k] (column k) in x = [x0; vec_F(R); t]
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
    for (i, j, k) in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):  # r_i x r_j = r_k
        for m in range(3):
            Q = np.zeros((13, 13))
            for a in range(3):
                for bb in range(3):
                    if eps[m, a, bb] != 0.0:
                        Q[col(i, a), col(j, bb)] += 0.5 * eps[m, a, bb]
                        Q[col(j, bb), col(i, a)] += 0.5 * eps[m, a, bb]
            Q[0, col(k, m)] -= 0.5
            Q[col(k, m), 0] -= 0.5
            Qs.append(Q)
    return Qs


def tbound_matrix(n: int, t_index: slice, tbound: float) -> np.ndarray:
    """x' A x = ||t||^2 - tbound * x0^2."""
    A = np.zeros((n + 1, n + 1))
    idx = np.arange(n + 1)[1:][t_index]
    A[idx, idx] = 1.0
    A[0, 0] = -float(tbound)
    return A


def rm_constraint_set(y, r, b, K, tbound=100.0, products=True):
    """P_inf in x = [x0; vec_F(R); t]: inequalities (<= 0) and SO(3) equalities."""
    chir, bp = rm_linear_constraints(y, r, b, K)
    As = [linear_form_matrix(c) for c in chir] + [linear_form_matrix(c) for c in bp]
    if products:
        for i, j in itertools.combinations(range(len(bp)), 2):
            As.append(product_matrix(bp[i], bp[j]))
    As.append(tbound_matrix(12, slice(9, 12), tbound))
    return As, so3_equalities()


def quat_constraint_set(y, r, b, K, q_bar, tbound=100.0, double_cover=True):
    """P_inf in x = [x0; q; t] (App. D-B): chirality, backprojection, tbound, q'q_bar >= 0."""
    As = []
    for ri, bi, a_list in _keypoint_rows(y, r, b, K):
        Md = bilinear_quat_form(E3, bi)  # depth = q'Md q + e3't
        A = np.zeros((8, 8))
        A[1:5, 1:5] = -Md
        A[0, 5:8] = A[5:8, 0] = -0.5 * E3
        As.append(A)
        for a in a_list:
            Ma = bilinear_quat_form(a, bi)  # a'p = q'Ma q + a't
            for s in (1.0, -1.0):
                A = np.zeros((8, 8))
                A[1:5, 1:5] = s * Ma - ri * Md
                A[0, 5:8] = A[5:8, 0] = 0.5 * (s * a - ri * E3)
                As.append(A)
    As.append(tbound_matrix(7, slice(4, 7), tbound))
    if double_cover:
        A = np.zeros((8, 8))
        A[0, 1:5] = A[1:5, 0] = -0.5 * np.asarray(q_bar, dtype=float)
        As.append(A)
    Q = np.zeros((8, 8))
    Q[1:5, 1:5] = np.eye(4)
    Q[0, 0] = -1.0
    return As, [Q]


def centre_and_scale(mats, z_bar, scales):
    """Congruence T' A T with z = z_bar x0 + diag(scales) u, then unit Frobenius norm."""
    n = len(z_bar)
    T = np.eye(n + 1)
    T[1:, 0] = z_bar
    T[1:, 1:] = np.diag(scales)
    out = []
    for A in mats:
        B = T.T @ A @ T
        B = 0.5 * (B + B.T)
        nrm = np.linalg.norm(B)
        if nrm > 0:
            B = B / nrm
        out.append(B)
    return out




# ============================================================
# Certificates (canonical coordinates shared with the evaluators)
# ============================================================
#
# Every bound is emitted together with a polynomial certificate of containment
# (see method/slue_certificate.py and briefing/evaluation.md). The SDPs below are
# solved directly in the canonical coordinates, so the multipliers they return
# *are* the certificate. A small PSD margin on the remainder Gram matrix makes
# the certificate survive solver round-off; it is checked here with the same
# exact test the evaluators apply before a bound is returned.

import slue_certificate as _cert  # noqa: E402  (method/slue_certificate.py)

FIRST_ORDER_ATTEMPTS = (("CLARABEL", 1e-6), ("CLARABEL", 0.0))
SOS2_ATTEMPTS = (("CLARABEL", 1e-5), ("CLARABEL", 0.0))
POLISH_MARGINS = (1e-5, 1e-4)


def _solve(prob, solver):
    import cvxpy as cp

    prob.solve(solver=getattr(cp, solver))


RM_SCALES = np.array([1.0] * 9 + [0.1] * 3)
QUAT_SCALES = np.array([0.1] * 7)
RM_BLOCKS = {"joint": list(range(12)), "rotation": list(range(9)), "translation": [9, 10, 11]}
QUAT_BLOCKS = {"joint": list(range(7)), "rotation": [0, 1, 2, 3], "translation": [4, 5, 6]}


def _verify(cert, Hu, block, As, Qs):
    try:
        ok, info = _cert.verify_certificate(cert, Hu, block, As, Qs)
    except _cert.CertificateError as exc:
        return False, {"error": str(exc)}
    return ok, info


# ============================================================
# First-order S-lemma (Prop. 3), rotation-matrix form
# ============================================================

def _first_order_sdp(As, Qs, n, block, kind, margin, use=None, solver="CLARABEL"):
    """max log det (kind="psd") or scale (kind="sphere") of the block ellipsoid subject to
    M = sum_i lam_i A_i + sum_j eta_j Q_j + E00 - P Hb P' >= margin * I, lam >= 0.

    In canonical coordinates W(H) = blockdiag(-1, H); `use` restricts the
    inequality multipliers to a subset of the constraint list (indices into As).
    Returns (Hb, status, certificate) with Hb in canonical coordinates, or (None, status, None).
    """
    import cvxpy as cp

    use = list(range(len(As))) if use is None else list(use)
    m = n + 1
    d = len(block)
    Acal = np.stack([As[i].reshape(-1, order="F") for i in use], axis=1)
    Bcal = np.stack([Q.reshape(-1, order="F") for Q in Qs], axis=1)
    P = np.zeros((m, d))
    for k, idx in enumerate(block):
        P[1 + idx, k] = 1.0
    E00 = np.zeros((m, m))
    E00[0, 0] = 1.0

    lam = cp.Variable(len(use), nonneg=True)
    eta = cp.Variable(len(Qs))
    if kind == "psd":
        Hb = cp.Variable((d, d), PSD=True)
        Hemb = P @ Hb @ P.T
        objective = cp.Maximize(cp.log_det(Hb))
    else:
        mu = cp.Variable(nonneg=True)
        Hemb = mu * (P @ P.T)
        objective = cp.Maximize(mu)
    M = cp.reshape(Acal @ lam + Bcal @ eta, (m, m), order="F") + E00 - Hemb
    prob = cp.Problem(objective, [0.5 * (M + M.T) - margin * np.eye(m) >> 0])
    try:
        _solve(prob, solver)
    except Exception as exc:  # solver failure -> no bound
        return None, f"error:{type(exc).__name__}", None
    status = str(prob.status)
    if status not in (OPTIMAL, OPTIMAL_INACCURATE):
        return None, status, None
    Hb_val = np.array(Hb.value) if kind == "psd" else float(mu.value) * np.eye(d)
    Hb_val = 0.5 * (Hb_val + Hb_val.T)
    if np.min(np.linalg.eigvalsh(Hb_val)) <= 0:
        return None, status + ":not_pd", None
    # Certificate: the remainder Gram matrix is M itself, recomputed from the multipliers.
    lam_v = np.maximum(np.asarray(lam.value, dtype=float), 0.0)
    eta_v = np.asarray(eta.value, dtype=float)
    Mv = (Acal @ lam_v + Bcal @ eta_v).reshape(m, m, order="F") + E00 - P @ Hb_val @ P.T
    Mv = 0.5 * (Mv + Mv.T)
    cert = {
        "order": 1,
        "gram": Mv.tolist(),
        "terms": [{"constraints": [int(i)], "gram": [[float(l)]]} for i, l in zip(use, lam_v) if l > 0],
        "equalities": [{"constraint": j, "gram": [[float(-e)]]} for j, e in enumerate(eta_v)],
    }
    return Hb_val, status, cert


def _first_order_polish(As, Qs, n, block, Hshape, margin, use):
    """Certificate polish: with the ellipsoid shape fixed, re-solve the linear SDP
        max t  s.t.  sum lam_i A_i + sum eta_j Q_j + E00 - t P Hshape P' >= margin I,  lam >= 0
    (no log det, so open-source solvers return accurate multipliers). Returns (t Hshape, cert) or None."""
    import cvxpy as cp

    m = n + 1
    d = len(block)
    Acal = np.stack([As[i].reshape(-1, order="F") for i in use], axis=1)
    Bcal = np.stack([Q.reshape(-1, order="F") for Q in Qs], axis=1)
    P = np.zeros((m, d))
    for k, idx in enumerate(block):
        P[1 + idx, k] = 1.0
    E00 = np.zeros((m, m))
    E00[0, 0] = 1.0
    lam = cp.Variable(len(use), nonneg=True)
    eta = cp.Variable(len(Qs))
    t = cp.Variable(nonneg=True)
    M = cp.reshape(Acal @ lam + Bcal @ eta, (m, m), order="F") + E00 - t * (P @ Hshape @ P.T)
    prob = cp.Problem(cp.Maximize(t), [0.5 * (M + M.T) - margin * np.eye(m) >> 0])
    try:
        _solve(prob, "CLARABEL")
    except Exception:
        return None
    if prob.status not in (OPTIMAL, OPTIMAL_INACCURATE) or t.value is None or float(t.value) <= 0:
        return None
    tv = float(t.value)
    lam_v = np.maximum(np.asarray(lam.value, dtype=float), 0.0)
    eta_v = np.asarray(eta.value, dtype=float)
    Mv = (Acal @ lam_v + Bcal @ eta_v).reshape(m, m, order="F") + E00 - tv * (P @ Hshape @ P.T)
    Mv = 0.5 * (Mv + Mv.T)
    cert = {"order": 1, "gram": Mv.tolist(),
            "terms": [{"constraints": [int(i)], "gram": [[float(l)]]} for i, l in zip(use, lam_v) if l > 0],
            "equalities": [{"constraint": j, "gram": [[float(-e)]]} for j, e in enumerate(eta_v)]}
    return tv * Hshape, cert


def _rm_setup(problem, tbound, radius_scale=1.0):
    y = np.asarray(problem["y"], dtype=float)
    r = np.asarray(problem["r"], dtype=float) * radius_scale
    b = np.asarray(problem["b"], dtype=float)
    K = np.asarray(problem["K"], dtype=float)
    R_bar = np.asarray(problem["R_center"], dtype=float)
    t_bar = np.asarray(problem["t_center"], dtype=float)
    z_bar = np.concatenate([R_bar.reshape(-1, order="F"), t_bar])
    As, Qs = rm_constraint_set(y, r, b, K, tbound=tbound, products=True)
    return centre_and_scale(As, z_bar, RM_SCALES), centre_and_scale(Qs, z_bar, RM_SCALES)


def _rm_use(n_kp, products):
    """Indices of the canonical rotation-matrix constraint list to use (products optional)."""
    n_lin = 5 * n_kp
    n_prod = (4 * n_kp) * (4 * n_kp - 1) // 2
    if products:
        return list(range(n_lin + n_prod + 1))
    return list(range(n_lin)) + [n_lin + n_prod]  # chirality, backprojection, tbound


def _certified_first_order(As, Qs, block, kind, use):
    """Solve and verify with the evaluators' test; if the certificate fails, polish it
    (shape fixed, scale and multipliers re-solved as a linear SDP) and verify again."""
    import time as _time

    log = []
    for solver, margin in FIRST_ORDER_ATTEMPTS:
        t0 = _time.perf_counter()
        Hu, status, cert = _first_order_sdp(As, Qs, 12, block, kind, margin, use=use, solver=solver)
        log.append(f"{solver}(m={margin:g}):{status}:{_time.perf_counter() - t0:.1f}s")
        if Hu is None:
            continue
        ok, info = _verify(cert, Hu, block, As, Qs)
        if ok:
            return Hu, "|".join(log), cert, info
        log.append(f"uncertified(slack={info.get('slack')})")
        for pm in POLISH_MARGINS:
            t0 = _time.perf_counter()
            rep = _first_order_polish(As, Qs, 12, block, Hu, pm, use)
            if rep is None:
                log.append(f"polish(m={pm:g}):failed:{_time.perf_counter() - t0:.1f}s")
                continue
            ok, info = _verify(rep[1], rep[0], block, As, Qs)
            log.append(f"polish(m={pm:g}):{'ok' if ok else 'uncertified'}:{_time.perf_counter() - t0:.1f}s")
            if ok:
                return rep[0], "|".join(log), rep[1], info
    return None, "|".join(log), None, {}


def slue_rm_order1(problem, tbound=100.0, products=True, radius_scale=1.0):
    """Joint first-order SLUE (eq. 8) with certificate. Returns (bound | None, status, info)."""
    As, Qs = _rm_setup(problem, tbound, radius_scale)
    use = _rm_use(np.asarray(problem["y"]).shape[1], products)
    Hu, status, cert, info = _certified_first_order(As, Qs, RM_BLOCKS["joint"], "psd", use)
    if Hu is None:
        return None, status, info
    H = Hu / np.outer(RM_SCALES, RM_SCALES)
    return {"representation": "rm", "pieces": [{"block": "joint", "H": H.tolist(), "certificate": cert}]}, status, info


def slue_rm_order1_split(problem, tbound=100.0, products=True, radius_scale=1.0):
    """Split first-order SLUE (App. E-C): separate rotation and translation objectives."""
    As, Qs = _rm_setup(problem, tbound, radius_scale)
    use = _rm_use(np.asarray(problem["y"]).shape[1], products)
    pieces, statuses, infos = [], [], {}
    for name in ("rotation", "translation"):
        blk = RM_BLOCKS[name]
        Hu, st, cert, info = _certified_first_order(As, Qs, blk, "psd", use)
        statuses.append(st)
        infos[name] = info
        if Hu is None:
            return None, "|".join(statuses), infos
        sc = RM_SCALES[blk]
        pieces.append({"block": name, "H": (Hu / np.outer(sc, sc)).tolist(), "certificate": cert})
    return {"representation": "rm", "pieces": pieces}, "|".join(statuses), infos


# ============================================================
# Second-order SOS S-lemma (Prop. 5, kappa = 1), quaternion form
# ============================================================

_NV = 8  # homogeneous variables x' = [x0; u_q (4); u_t (3)]
_MONO4 = list(itertools.combinations_with_replacement(range(_NV), 4))
_MONO4_INDEX = {m: k for k, m in enumerate(_MONO4)}
_BASIS2 = list(itertools.combinations_with_replacement(range(_NV), 2))
_MI = np.zeros((_NV,) * 4, dtype=np.int64)
for _idx in itertools.product(range(_NV), repeat=4):
    _MI[_idx] = _MONO4_INDEX[tuple(sorted(_idx))]
_MI_PAIRS = _MI.reshape(_NV * _NV, _NV * _NV)  # rows: (i,j) of first form, cols: (k,l) of second


def _product_map(A: np.ndarray) -> sp.csr_matrix:
    """Linear map vec(P) -> coefficients of (x'Px)(x'Ax) on the degree-4 monomials."""
    vals = np.tile(A.reshape(-1), (_NV * _NV, 1))  # [ij, kl] -> A[k,l]
    cols = np.repeat(np.arange(_NV * _NV), _NV * _NV).reshape(_NV * _NV, _NV * _NV)
    mask = vals != 0
    return sp.coo_matrix(
        (vals[mask], (_MI_PAIRS[mask], cols[mask])), shape=(len(_MONO4), _NV * _NV)
    ).tocsr()


def _gram_map() -> sp.csr_matrix:
    """Linear map vec(G) -> coefficients of m' G m, m = degree-2 monomials."""
    nb = len(_BASIS2)
    rows, cols = [], []
    for k, (a, b) in enumerate(_BASIS2):
        for l, (c, d) in enumerate(_BASIS2):
            rows.append(_MONO4_INDEX[tuple(sorted((a, b, c, d)))])
            cols.append(k * nb + l)
    return sp.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(_MONO4), nb * nb)).tocsr()


_GRAM_MAP = _gram_map()


def _shape_map(block):
    """Linear map vec(Hb) -> coefficients of x0^2 * u_B' Hb u_B (u indices in `block`)."""
    d = len(block)
    rows, cols = [], []
    for k in range(d):
        for l in range(d):
            rows.append(_MONO4_INDEX[tuple(sorted((0, 0, 1 + block[k], 1 + block[l])))])
            cols.append(k * d + l)
    return sp.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(_MONO4), d * d)).tocsr()


def _sos2_sdp(As, Qs, block, margin, solver="CLARABEL"):
    """Order-2 SOS S-lemma in canonical coordinates:
        x0^4 - x0^2 u_B' Hb u_B + sum_i (x'L_i x)(x'A_i x) + sum_j (x'M_j x)(x'Q_j x) = m' G m,
    L_i PSD, G >= margin * I; maximise log det Hb. Returns (Hb, status, certificate)."""
    import cvxpy as cp

    d = len(block)
    nb = len(_BASIS2)
    Lams = [cp.Variable((_NV, _NV), PSD=True) for _ in As]
    Mus = [cp.Variable((_NV, _NV), symmetric=True) for _ in Qs]
    G = cp.Variable((nb, nb), symmetric=True)
    Hb = cp.Variable((d, d), PSD=True)
    maps_A = [_product_map(A) for A in As]
    maps_Q = [_product_map(Q) for Q in Qs]
    shape_map = _shape_map(block)
    e0 = np.zeros(len(_MONO4))
    e0[_MONO4_INDEX[(0, 0, 0, 0)]] = 1.0

    expr = e0 - shape_map @ cp.vec(Hb, order="F") - _GRAM_MAP @ cp.vec(G, order="F")
    for L, Lam in zip(maps_A, Lams):
        expr = expr + L @ cp.vec(Lam, order="F")
    for L, Mu in zip(maps_Q, Mus):
        expr = expr + L @ cp.vec(Mu, order="F")
    prob = cp.Problem(cp.Maximize(cp.log_det(Hb)), [expr == 0, G - margin * np.eye(nb) >> 0])
    try:
        _solve(prob, solver)
    except Exception as exc:
        return None, f"error:{type(exc).__name__}", None
    status = str(prob.status)
    if status not in (OPTIMAL, OPTIMAL_INACCURATE) or Hb.value is None or G.value is None:
        return None, status, None
    Hb_v = 0.5 * (np.array(Hb.value) + np.array(Hb.value).T)
    if not np.all(np.isfinite(Hb_v)) or np.min(np.linalg.eigvalsh(Hb_v)) <= 0:
        return None, status + ":not_pd", None
    G_v = np.array(G.value)
    G_v = 0.5 * (G_v + G_v.T)
    terms = []
    for i, Lam in enumerate(Lams):
        Lv = np.array(Lam.value)
        terms.append({"constraints": [i], "gram": (0.5 * (Lv + Lv.T)).tolist()})
    eqs = []
    for j, Mu in enumerate(Mus):
        Mv = np.array(Mu.value)
        # identity convention of the checker: ... + mu_j(x) x'Q_j x  with mu_j = -x'M_j x
        eqs.append({"constraint": j, "gram": (-0.5 * (Mv + Mv.T)).tolist()})
    cert = {"order": 2, "gram": G_v.tolist(), "terms": terms, "equalities": eqs}
    return Hb_v, status, cert


def _sos2_polish(As, Qs, block, Hshape, margin):
    """Certificate polish at order 2: with the ellipsoid shape fixed, re-solve the linear SDP
        max t  s.t.  x0^4 - t x0^2 u_B' Hshape u_B + sum_i (x'L_i x)(x'A_i x) + sum_j (x'M_j x)(x'Q_j x)
                     = m' G m,   L_i PSD,  G >= margin I
    (no log det). Returns (t Hshape, certificate) or None."""
    import cvxpy as cp

    nb = len(_BASIS2)
    e0 = np.zeros(len(_MONO4))
    e0[_MONO4_INDEX[(0, 0, 0, 0)]] = 1.0
    shape_vec = _shape_map(block) @ Hshape.reshape(-1, order="F")
    Lams = [cp.Variable((_NV, _NV), PSD=True) for _ in As]
    Mus = [cp.Variable((_NV, _NV), symmetric=True) for _ in Qs]
    G = cp.Variable((nb, nb), symmetric=True)
    t = cp.Variable(nonneg=True)
    expr = e0 - t * shape_vec - _GRAM_MAP @ cp.vec(G, order="F")
    for A, Lam in zip(As, Lams):
        expr = expr + _product_map(A) @ cp.vec(Lam, order="F")
    for Q, Mu in zip(Qs, Mus):
        expr = expr + _product_map(Q) @ cp.vec(Mu, order="F")
    prob = cp.Problem(cp.Maximize(t), [expr == 0, G - margin * np.eye(nb) >> 0])
    try:
        _solve(prob, "CLARABEL")
    except Exception:
        return None
    if prob.status not in (OPTIMAL, OPTIMAL_INACCURATE) or t.value is None or float(t.value) <= 0:
        return None
    G_v = np.array(G.value)
    cert = {"order": 2, "gram": (0.5 * (G_v + G_v.T)).tolist(),
            "terms": [{"constraints": [i], "gram": (0.5 * (np.array(L.value) + np.array(L.value).T)).tolist()}
                      for i, L in enumerate(Lams)],
            "equalities": [{"constraint": j, "gram": (-0.5 * (np.array(Mu.value) + np.array(Mu.value).T)).tolist()}
                           for j, Mu in enumerate(Mus)]}
    return float(t.value) * Hshape, cert


def _quat_setup(problem, tbound, radius_scale=1.0):
    y = np.asarray(problem["y"], dtype=float)
    r = np.asarray(problem["r"], dtype=float) * radius_scale
    b = np.asarray(problem["b"], dtype=float)
    K = np.asarray(problem["K"], dtype=float)
    q_bar = quat_from_matrix(np.asarray(problem["R_center"], dtype=float))
    t_bar = np.asarray(problem["t_center"], dtype=float)
    z_bar = np.concatenate([q_bar, t_bar])
    As, Qs = quat_constraint_set(y, r, b, K, q_bar, tbound=tbound)
    return centre_and_scale(As, z_bar, QUAT_SCALES), centre_and_scale(Qs, z_bar, QUAT_SCALES), q_bar


def _certified_sos2(As, Qs, block):
    """Solve and verify with the evaluators' test; if the certificate fails, polish it
    (shape fixed, scale and multipliers re-solved as a linear SDP) and verify again."""
    import time as _time

    log = []
    for solver, margin in SOS2_ATTEMPTS:
        t0 = _time.perf_counter()
        Hu, status, cert = _sos2_sdp(As, Qs, block, margin, solver=solver)
        log.append(f"{solver}(m={margin:g}):{status}:{_time.perf_counter() - t0:.1f}s")
        if Hu is None:
            continue
        ok, info = _verify(cert, Hu, block, As, Qs)
        if ok:
            return Hu, "|".join(log), cert, info
        log.append(f"uncertified(slack={info.get('slack')})")
        for pm in POLISH_MARGINS:
            t0 = _time.perf_counter()
            rep = _sos2_polish(As, Qs, block, Hu, pm)
            if rep is None:
                log.append(f"polish(m={pm:g}):failed:{_time.perf_counter() - t0:.1f}s")
                continue
            ok, info = _verify(rep[1], rep[0], block, As, Qs)
            log.append(f"polish(m={pm:g}):{'ok' if ok else 'uncertified'}(slack={info.get('slack')}):"
                       f"{_time.perf_counter() - t0:.1f}s")
            if ok:
                return rep[0], "|".join(log), rep[1], info
    return None, "|".join(log), None, {}


def slue_quat_order2(problem, tbound=100.0, radius_scale=1.0):
    """Joint second-order SLUE (quaternion form) with certificate. Returns (bound | None, status, info)."""
    As, Qs, _ = _quat_setup(problem, tbound, radius_scale)
    blk = QUAT_BLOCKS["joint"]
    Hu, status, cert, info = _certified_sos2(As, Qs, blk)
    if Hu is None:
        return None, status, info
    H = Hu / np.outer(QUAT_SCALES, QUAT_SCALES)
    return {"representation": "quat", "pieces": [{"block": "joint", "H": H.tolist(), "certificate": cert}]}, status, info


def slue_quat_order2_split(problem, tbound=100.0, radius_scale=1.0):
    """Split second-order SLUE (App. E-C at order 2): separate rotation / translation objectives.

    If the solver cannot certify a split piece, the joint second-order ellipsoid is solved, its
    projection onto that block is re-certified for the block alone (shape fixed, scale polished),
    and as a last resort the joint piece itself is emitted (the evaluator keeps the tighter marginal).
    """
    As, Qs, _ = _quat_setup(problem, tbound, radius_scale)
    pieces, statuses, infos = [], [], {}
    joint = None
    for name in ("rotation", "translation"):
        blk = QUAT_BLOCKS[name]
        Hu, st, cert, info = _certified_sos2(As, Qs, blk)
        if Hu is None:
            if joint is None:
                joint = _certified_sos2(As, Qs, QUAT_BLOCKS["joint"])
                statuses.append(f"joint:{joint[1]}")
            if joint[0] is not None:
                Hj_inv = np.linalg.inv(joint[0])
                Hblk = np.linalg.inv(Hj_inv[np.ix_(blk, blk)])
                Hblk = 0.5 * (Hblk + Hblk.T)
                for pm in POLISH_MARGINS:
                    rep = _sos2_polish(As, Qs, blk, Hblk, pm)
                    if rep is not None and _verify(rep[1], rep[0], blk, As, Qs)[0]:
                        Hu, cert = rep
                        st += f"|joint-shape polish(m={pm:g}) ok"
                        break
        statuses.append(f"{name}:{st}")
        infos[name] = info
        if Hu is not None:
            sc = QUAT_SCALES[blk]
            pieces.append({"block": name, "H": (Hu / np.outer(sc, sc)).tolist(), "certificate": cert})
        elif joint is not None and joint[0] is not None:
            if not any(pc["block"] == "joint" for pc in pieces):
                pieces.append({"block": "joint", "H": (joint[0] / np.outer(QUAT_SCALES, QUAT_SCALES)).tolist(),
                               "certificate": joint[2]})
        else:
            return None, "|".join(statuses), infos
    return {"representation": "quat", "pieces": pieces}, "|".join(statuses), infos

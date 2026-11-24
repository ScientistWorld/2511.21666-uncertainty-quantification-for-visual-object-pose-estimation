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

Numerics: every SDP is solved in centred, scaled coordinates x' = [x0; u] with
z = z_bar + D u.  This is an exact congruence of the S-lemma LMI (it does not
change the feasible set or the optimiser) but removes the x_bar' H x_bar - 1
cancellation that makes open-source solvers return inaccurate certificates.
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
# First-order S-lemma (Prop. 3), rotation-matrix form
# ============================================================

def _first_order_sdp(As, Qs, n, block, kind, accept_inaccurate=True):
    """max log det of an ellipsoid block subject to -W(H) + sum lam A + sum eta Q >= 0.

    In centred coordinates W(H) = blockdiag(-1, H).  `block` lists the
    coordinates the ellipsoid constrains; `kind` is "psd" (free shape) or
    "sphere" (H = mu * I on the block).  Returns (H_block_u, status).
    """
    import cvxpy as cp

    m = n + 1
    d = len(block)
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
        Hemb = P @ Hb @ P.T
        objective = cp.Maximize(cp.log_det(Hb))
    else:
        mu = cp.Variable(nonneg=True)
        Hemb = mu * (P @ P.T)
        objective = cp.Maximize(mu)
    S = cp.reshape(Acal @ lam + Bcal @ eta, (m, m), order="F")
    M = S + E00 - Hemb
    prob = cp.Problem(objective, [0.5 * (M + M.T) >> 0])
    try:
        prob.solve(solver=cp.CLARABEL)
    except Exception as exc:  # solver failure -> no bound
        return None, f"error:{type(exc).__name__}"
    status = str(prob.status)
    if status not in (OPTIMAL, OPTIMAL_INACCURATE) or (status != OPTIMAL and not accept_inaccurate):
        return None, status
    Hb_val = np.array(Hb.value) if kind == "psd" else float(mu.value) * np.eye(d)
    Hb_val = 0.5 * (Hb_val + Hb_val.T)

    # Certificate check with the returned multipliers.
    lam_v = np.maximum(np.asarray(lam.value, dtype=float), 0.0)
    eta_v = np.asarray(eta.value, dtype=float)
    Sv = (Acal @ lam_v + Bcal @ eta_v).reshape(m, m, order="F")
    Mv = Sv + E00 - P @ Hb_val @ P.T
    Mv = 0.5 * (Mv + Mv.T)
    min_eig = float(np.linalg.eigvalsh(Mv)[0])
    if min_eig < 0:
        eps = 1.01 * (-min_eig) + 1e-12
        if kind == "psd" and d == n:
            # Exact repair: (M + eps I)/(1+eps) is a certificate for (H - eps I)/(1+eps).
            Hb_val = (Hb_val - eps * np.eye(d)) / (1.0 + eps)
        elif -min_eig > 1e-8 * max(1.0, float(np.max(np.abs(Mv)))):
            return None, status + ":certificate_violation"
    if np.min(np.linalg.eigvalsh(Hb_val)) <= 0:
        return None, status + ":not_pd"
    return Hb_val, status


def _rm_setup(problem, tbound, products, radius_scale=1.0):
    y = np.asarray(problem["y"], dtype=float)
    r = np.asarray(problem["r"], dtype=float) * radius_scale
    b = np.asarray(problem["b"], dtype=float)
    K = np.asarray(problem["K"], dtype=float)
    R_bar = np.asarray(problem["R_center"], dtype=float)
    t_bar = np.asarray(problem["t_center"], dtype=float)
    z_bar = np.concatenate([R_bar.reshape(-1, order="F"), t_bar])
    scales = np.array([1.0] * 9 + [0.1] * 3)
    As, Qs = rm_constraint_set(y, r, b, K, tbound=tbound, products=products)
    return centre_and_scale(As, z_bar, scales), centre_and_scale(Qs, z_bar, scales), scales


def slue_rm_order1(problem, tbound=100.0, products=True, radius_scale=1.0):
    """Joint first-order SLUE (eq. 8). Returns ({'type': 'joint_rm', 'H': 12x12} | None, status)."""
    As, Qs, scales = _rm_setup(problem, tbound, products, radius_scale)
    Hu, status = _first_order_sdp(As, Qs, 12, list(range(12)), "psd")
    if Hu is None:
        return None, status
    Dinv = np.diag(1.0 / scales)
    return {"type": "joint_rm", "H": (Dinv @ Hu @ Dinv).tolist()}, status


def slue_rm_order1_split(problem, tbound=100.0, products=True, radius_scale=1.0):
    """Split first-order SLUE (App. E-C): separate rotation and translation objectives."""
    As, Qs, scales = _rm_setup(problem, tbound, products, radius_scale)
    Hr, st_r = _first_order_sdp(As, Qs, 12, list(range(9)), "psd")
    Ht, st_t = _first_order_sdp(As, Qs, 12, list(range(9, 12)), "psd")
    status = f"{st_r}|{st_t}"
    if Hr is None or Ht is None:
        return None, status
    Hr = Hr / scales[0] ** 2
    Ht = Ht / scales[9] ** 2
    return {"type": "separated_rm", "H_rotation": Hr.tolist(), "H_translation": Ht.tolist()}, status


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


def _sos2_sdp(As, Qs, block, residual_tol=1e-6):
    """Order-2 SOS S-lemma: sum_i (x'L_i x)(x'A_i x) + sum_j (x'M_j x)(x'Q_j x)
    + x0^4 - x0^2 u_B' Hb u_B = m' G m, with L_i, G PSD; maximise log det Hb."""
    import cvxpy as cp

    d = len(block)
    Lams = [cp.Variable((_NV, _NV), PSD=True) for _ in As]
    Mus = [cp.Variable((_NV, _NV), symmetric=True) for _ in Qs]
    G = cp.Variable((len(_BASIS2), len(_BASIS2)), PSD=True)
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
    prob = cp.Problem(cp.Maximize(cp.log_det(Hb)), [expr == 0])
    try:
        prob.solve(solver=cp.CLARABEL)
    except Exception as exc:
        return None, f"error:{type(exc).__name__}", {}
    status = str(prob.status)
    if status not in (OPTIMAL, OPTIMAL_INACCURATE) or Hb.value is None:
        return None, status, {}

    # Certificate check: coefficient residual and PSD-ness of the Gram/multiplier matrices.
    Hb_v = 0.5 * (np.array(Hb.value) + np.array(Hb.value).T)
    G_v = np.array(G.value)
    res = e0 - shape_map @ Hb_v.reshape(-1, order="F") - _GRAM_MAP @ G_v.reshape(-1, order="F")
    min_lam = np.inf
    for L, Lam in zip(maps_A, Lams):
        Lv = np.array(Lam.value)
        res = res + L @ Lv.reshape(-1, order="F")
        min_lam = min(min_lam, float(np.linalg.eigvalsh(0.5 * (Lv + Lv.T))[0]))
    for L, Mu in zip(maps_Q, Mus):
        res = res + L @ np.array(Mu.value).reshape(-1, order="F")
    info = {
        "max_residual": float(np.max(np.abs(res))),
        "min_eig_gram": float(np.linalg.eigvalsh(0.5 * (G_v + G_v.T))[0]),
        "min_eig_multiplier": float(min_lam),
    }
    bad = (
        info["max_residual"] > residual_tol
        or info["min_eig_gram"] < -residual_tol
        or info["min_eig_multiplier"] < -residual_tol
    )
    if bad or np.min(np.linalg.eigvalsh(Hb_v)) <= 0:
        return None, status + ":certificate_violation", info
    return Hb_v, status, info


def _quat_setup(problem, tbound, radius_scale=1.0):
    y = np.asarray(problem["y"], dtype=float)
    r = np.asarray(problem["r"], dtype=float) * radius_scale
    b = np.asarray(problem["b"], dtype=float)
    K = np.asarray(problem["K"], dtype=float)
    q_bar = quat_from_matrix(np.asarray(problem["R_center"], dtype=float))
    t_bar = np.asarray(problem["t_center"], dtype=float)
    z_bar = np.concatenate([q_bar, t_bar])
    scales = np.array([0.1] * 4 + [0.1] * 3)
    As, Qs = quat_constraint_set(y, r, b, K, q_bar, tbound=tbound)
    return centre_and_scale(As, z_bar, scales), centre_and_scale(Qs, z_bar, scales), scales, q_bar


def slue_quat_order2(problem, tbound=100.0, radius_scale=1.0):
    """Joint second-order SLUE (quaternion form). Returns ({'type': 'joint_quat', 'H': 7x7}|None, status, info)."""
    As, Qs, scales, _ = _quat_setup(problem, tbound, radius_scale)
    Hu, status, info = _sos2_sdp(As, Qs, list(range(7)))
    if Hu is None:
        return None, status, info
    Dinv = np.diag(1.0 / scales)
    return {"type": "joint_quat", "H": (Dinv @ Hu @ Dinv).tolist()}, status, info


def slue_quat_order2_split(problem, tbound=100.0, radius_scale=1.0):
    """Split second-order SLUE (App. E-C at order 2): separate rotation / translation objectives.

    Returned as explicit marginal ellipsoids (translation; axis-angle omega*sin(theta/2)).
    """
    As, Qs, scales, q_bar = _quat_setup(problem, tbound, radius_scale)
    Hq_u, st_q, info_q = _sos2_sdp(As, Qs, [0, 1, 2, 3])
    Ht_u, st_t, info_t = _sos2_sdp(As, Qs, [4, 5, 6])
    status = f"{st_q}|{st_t}"
    info = {"rotation": info_q, "translation": info_t}
    if Hq_u is None or Ht_u is None:
        return None, status, info
    Hq = Hq_u / scales[0] ** 2
    Ht = Ht_u / scales[4] ** 2
    H_theta = theta_marginal_from_quat_block(np.linalg.inv(Hq), q_bar)
    return {
        "type": "marginal",
        "H_translation": Ht.tolist(),
        "H_axis_angle": H_theta.tolist(),
        "axis_angle": "sin_half",
    }, status, info

"""
SLUE: S-Lemma Uncertainty Ellipsoid estimation for 6D pose.
Paper: "Uncertainty Quantification for Visual Object Pose Estimation"
Shaikewitz, Georgiou, Carlone (MIT), arXiv:2511.21666 (2025)

Implements first-order S-lemma bounding ellipsoid (κ=1) in both
rotation-matrix form (12 variables) and quaternion form (7 variables).
"""

import numpy as np

OPTIMAL_STATUSES = {"optimal", "optimal_inaccurate"}


# ============================================================
# SO(3) equality constraints (rotation matrix form)
# ============================================================

def SO3_constraints():
    """
    Returns equality constraint matrices for R ∈ SO(3).
    Variable x = [1; r; t] with r = vec(R) ∈ R^9, t ∈ R^3.
    Indices (1-indexed): 1=[1], 2-4=[r1], 5-7=[r2], 8-10=[r3], 11-13=[t]

    Returns list of 15 matrices, each (13,13) in homogeneous form.
    x^T Q_k x = 0 for each k.
    """
    n = 12
    m = n + 1  # 13

    def make_Q(symmetric_entries, d_val=0.0, c_dict=None):
        Q = np.zeros((m, m))
        Q[0, 0] = d_val
        for (i, j, v) in symmetric_entries:
            Q[i-1, j-1] = v
            Q[j-1, i-1] = v
        if c_dict:
            for col, val in c_dict.items():
                Q[0, col-1] = val
                Q[col-1, 0] = val
        return Q

    Qs = []

    # Q1-Q3: unit norm of columns (r_i^T r_i = 1)
    Qs.append(make_Q([(2,2,1),(3,3,1),(4,4,1)], d_val=-1.0))
    Qs.append(make_Q([(5,5,1),(6,6,1),(7,7,1)], d_val=-1.0))
    Qs.append(make_Q([(8,8,1),(9,9,1),(10,10,1)], d_val=-1.0))

    # Q4-Q6: orthogonal columns (r_i^T r_j = 0)
    Qs.append(make_Q([(2,5,1),(3,6,1),(4,7,1)]))
    Qs.append(make_Q([(2,8,1),(3,9,1),(4,10,1)]))
    Qs.append(make_Q([(5,8,1),(6,9,1),(7,10,1)]))

    # Q7-Q9: r1 × r2 = r3.
    # The quadratic terms are scaled like the Julia reference: x'Qx has
    # coefficient 2 on cross terms and coefficient -2 on the linear term.
    Qs.append(make_Q([(2,7,1.0),(3,6,-1.0)], c_dict={8: -1.0}))
    Qs.append(make_Q([(3,5,1.0),(4,7,-1.0)], c_dict={9: -1.0}))
    Qs.append(make_Q([(2,6,-1.0),(4,5,1.0)], c_dict={10: -1.0}))

    # Q10-Q12: r2 × r3 = r1
    Qs.append(make_Q([(6,10,1.0),(7,9,-1.0)], c_dict={2: -1.0}))
    Qs.append(make_Q([(7,8,1.0),(5,10,-1.0)], c_dict={3: -1.0}))
    Qs.append(make_Q([(5,9,1.0),(6,8,-1.0)], c_dict={4: -1.0}))

    # Q13-Q15: r3 × r1 = r2
    Qs.append(make_Q([(9,4,1.0),(10,3,-1.0)], c_dict={5: -1.0}))
    Qs.append(make_Q([(10,2,1.0),(8,4,-1.0)], c_dict={6: -1.0}))
    Qs.append(make_Q([(8,3,1.0),(9,2,-1.0)], c_dict={7: -1.0}))

    return Qs


# ============================================================
# Quaternion equality constraint
# ============================================================

def qunit_constraint():
    """Unit quaternion constraint: q^T q = 1. Variable x = [1; q; t], n=7."""
    n = 7
    m = n + 1
    Q = np.zeros((m, m))
    Q[0, 0] = -1.0
    Q[1:5, 1:5] = np.eye(4)
    return Q


# ============================================================
# Pose uncertainty constraints (chirality + backprojection)
# ============================================================

def uncertaintyset_linf_R(y, r, b, K, include_backprojection_products=False):
    """
    Generate pose uncertainty set constraints in rotation-matrix form.

    Args:
        y: pixel keypoints [3 x N] in homogeneous form (row 0=u, 1=v, 2=1)
        r: infinity-norm radii [N]
        b: 3D canonical keypoints [3 x N]
        K: camera calibration matrix [3 x 3]
        include_backprojection_products: optionally mirror the Julia p=Inf path by
            adding redundant pairwise products of backprojection half-spaces.
            These tighten the first-order S-lemma relaxation while preserving
            the same feasible pose set. The default is off because CLARABEL can
            become numerically unbounded on this enlarged constraint set; the
            base first-order S-lemma is the stable default in this environment.

    Returns:
        As: list of (13,13) matrices for inequality constraints
            x^T A_i x <= 0 for x = [1; r; t]
    """
    N = y.shape[1]
    n = 12
    m = n + 1

    e3 = np.array([0.0, 0.0, 1.0])

    As = []
    backproj_coeffs = []

    for i in range(N):
        yi = y[:, i]
        ri = r[i]
        bi = b[:, i]

        # Chirality: depth > 0 => -(e3^T R b_i + e3^T t) <= 0
        # Linear constraint: c^T [r; t] <= 0 where
        # c[:9] = e3^T @ kron(b_i', K) (1x9 row vector from 3x9 kr_bK)
        # c[9:] = e3^T @ K (1x3 row vector)
        kr_bK = np.kron(bi.reshape(1, 3), K)  # (3, 9)
        c_vec = np.zeros(n)
        c_vec[:9] = -(e3 @ kr_bK)  # (1, 9) -> (9,) via dot product
        c_vec[9:] = -(e3 @ K)  # (1, 3) -> (3,)

        A = np.zeros((m, m))
        A[0, 1:10] = 0.5 * c_vec[:9]
        A[1:10, 0] = 0.5 * c_vec[:9]
        A[0, 10:13] = 0.5 * c_vec[9:]
        A[10:13, 0] = 0.5 * c_vec[9:]
        As.append(A)

        # Backprojection: for j = 0, 1 (u, v axes), for + and - sign
        iy3 = np.eye(3) - np.outer(yi, e3)  # (3, 3)
        kr_bK = np.kron(bi.reshape(1, 3), K)  # (3, 9) = (1x3) ⊗ (3x3)
        for j in range(2):
            ej = np.zeros(3)
            ej[j] = 1.0

            # From Julia:
            #   + term:  ej'*iy3*kr_bK - r_i*e3'*kr_bK
            #   - term: -ej'*iy3*kr_bK - r_i*e3'*kr_bK
            # The radius term stays negative for both halves of |.| <= r.
            c_pos_rot = ej @ iy3 @ kr_bK - ri * (e3 @ kr_bK)
            c_pos_trans = ej @ iy3 @ K - ri * (e3 @ K)
            c_neg_rot = -ej @ iy3 @ kr_bK - ri * (e3 @ kr_bK)
            c_neg_trans = -ej @ iy3 @ K - ri * (e3 @ K)

            for c_rot, c_trans in [(c_pos_rot, c_pos_trans), (c_neg_rot, c_neg_trans)]:
                c_vec = np.zeros(n)
                c_vec[:9] = c_rot
                c_vec[9:] = c_trans

                A = np.zeros((m, m))
                A[0, 1:10] = 0.5 * c_vec[:9]
                A[1:10, 0] = 0.5 * c_vec[:9]
                A[0, 10:13] = 0.5 * c_vec[9:]
                A[10:13, 0] = 0.5 * c_vec[9:]
                As.append(A)
                backproj_coeffs.append(c_vec.copy())

    if include_backprojection_products:
        for c1 in backproj_coeffs:
            for c2 in backproj_coeffs:
                A = np.zeros((m, m))
                prod = -np.outer(c1, c2)
                A[1:, 1:] = prod + prod.T
                As.append(A)

    return As


def uncertaintyset_linf_q(y, r, b, K):
    """
    Generate pose uncertainty set constraints in quaternion form.
    Variable x = [1; q; t], n=7 (4 quat + 3 trans).

    Args:
        y: pixel keypoints [3 x N] in homogeneous form
        r: infinity-norm radii [N]
        b: 3D canonical keypoints [3 x N]
        K: camera calibration matrix [3 x 3]

    Returns:
        As: list of (8,8) matrices for inequality constraints
        Bs: list of (8,8) matrices for equality constraints (unit quat)
    """
    N = y.shape[1]
    n = 7
    m = n + 1

    e3 = np.array([0.0, 0.0, 1.0])

    def Omega1(a):
        """Quaternion left multiplication matrix Omega_1(a).
        For 3D vectors, implicitly homogenize with leading 0."""
        if len(a) == 3:
            a = np.array([0.0, a[0], a[1], a[2]])
        return np.array([
            [a[0], -a[1], -a[2], -a[3]],
            [a[1],  a[0], -a[3],  a[2]],
            [a[2],  a[3],  a[0], -a[1]],
            [a[3], -a[2],  a[1],  a[0]]
        ])

    def Omega2(b):
        """Quaternion right multiplication matrix Omega_2(b).
        For 3D vectors, implicitly homogenize with leading 0."""
        if len(b) == 3:
            b = np.array([0.0, b[0], b[1], b[2]])
        return np.array([
            [b[0], -b[1], -b[2], -b[3]],
            [b[1],  b[0],  b[3], -b[2]],
            [b[2], -b[3],  b[0],  b[1]],
            [b[3],  b[2], -b[1],  b[0]]
        ])

    As = []

    for i in range(N):
        yi = y[:, i]
        ri = r[i]
        bi = b[:, i]

        # Chirality: -q^T Omega1(e3) Omega2(b_i) q + e3^T t <= 0
        M = Omega1(e3) @ Omega2(bi)
        A = np.zeros((m, m))
        A[1:5, 1:5] = -M * 0.5
        A[0, 5:8] = 0.5 * e3
        A[5:8, 0] = 0.5 * e3
        As.append(A)

        # Backprojection constraints (4 per keypoint)
        iy3 = np.eye(3) - np.outer(yi, e3)
        for j in range(2):
            ej = np.zeros(3)
            ej[j] = 1.0

            KT_ej = K.T @ ej
            iy3_KT_ej = iy3 @ KT_ej

            M_pos = -Omega1(iy3_KT_ej) @ Omega2(bi) - ri * (-Omega1(e3) @ Omega2(bi))
            c_pos = iy3 @ KT_ej - ri * e3
            M_neg = Omega1(iy3_KT_ej) @ Omega2(bi) - ri * (-Omega1(e3) @ Omega2(bi))
            c_neg = -iy3 @ KT_ej - ri * e3

            for M_mat, c_vec in [(M_pos, c_pos), (M_neg, c_neg)]:
                A = np.zeros((m, m))
                A[1:5, 1:5] = M_mat * 0.5
                A[0, 5:8] = 0.5 * c_vec
                A[5:8, 0] = 0.5 * c_vec
                As.append(A)

    return As


# ============================================================
# S-Lemma bounding ellipsoid solvers
# ============================================================

def bounding_ellipse_R(center, As, Bs=None, tbound=100.0, silent=True):
    """
    S-Lemma bounding ellipsoid (rotation matrix form, κ=1).

    Finds the minimum volume ellipsoid (x-center)^T H (x-center) <= 1
    that outer-bounds the set {x: x^T A_i x <= 0, x^T B_j x = 0}.

    Args:
        center: 12-dim vector [vec(R_bar); t_bar]
        As: list of inequality constraint matrices (13,13)
        Bs: list of equality constraint matrices (13,13)
        tbound: translation bound (translation ellipsoid norm <= tbound)
        silent: suppress solver output

    Returns:
        H: 12x12 positive semidefinite matrix defining the ellipsoid
        status: solver status string
    """
    if Bs is None:
        Bs = []
    n = 12
    m = n + 1  # 13

    import cvxpy as cp

    # Add translation bound: ||t||^2 <= tbound, as in the reference code.
    A_tbound = np.zeros((m, m))
    for k in range(3):
        A_tbound[10+k, 10+k] = 1.0
    A_tbound[0, 0] = -tbound
    As = list(As) + [A_tbound]

    # Precompute constant part of W
    W0 = np.zeros((m, m))
    W0[0, 0] = -1.0

    # Coefficient matrices for each H[i,j]
    W_coeffs = {}
    for i in range(n):
        for j in range(n):
            Wij = np.zeros((m, m))
            Wij[0, 0] = center[i] * center[j]
            Wij[0, j+1] = -center[i]
            Wij[i+1, 0] = -center[j]
            Wij[i+1, j+1] = 1.0
            W_coeffs[(i, j)] = Wij

    # Decision variables
    H = cp.Variable((n, n), PSD=True)
    lambdas = cp.Variable(len(As), nonneg=True)
    etas = cp.Variable(len(Bs)) if Bs else None

    # Build W as affine combination
    W = W0.copy()
    for i in range(n):
        for j in range(n):
            W = W + H[i, j] * W_coeffs[(i, j)]

    # S-lemma: -W + sum lambda_i A_i + sum eta_j B_j >= 0
    M = -W
    for k, A in enumerate(As):
        M = M + lambdas[k] * np.array(A)
    for k, B in enumerate(Bs):
        M = M + etas[k] * np.array(B)

    constraints = [M >> 0]
    prob = cp.Problem(cp.Maximize(cp.log_det(H)), constraints)

    if silent:
        prob.solve(solver='CLARABEL')
    else:
        prob.solve(solver='CLARABEL', verbose=True)

    status = prob.status
    H_val = H.value
    if H_val is not None:
        H_val = np.array(H_val)

    return H_val, status


def _bounding_ellipse_R_block(center, As, Bs=None, tbound=100.0, silent=True, block_indices=None):
    """Solve the first-order S-lemma objective for one pose block only."""
    if Bs is None:
        Bs = []
    if block_indices is None:
        block_indices = list(range(12))
    n = 12
    m = n + 1

    import cvxpy as cp

    A_tbound = np.zeros((m, m))
    for k in range(3):
        A_tbound[10 + k, 10 + k] = 1.0
    A_tbound[0, 0] = -tbound
    As = list(As) + [A_tbound]

    W0 = np.zeros((m, m))
    W0[0, 0] = -1.0

    W_coeffs = {}
    for i in range(n):
        for j in range(n):
            Wij = np.zeros((m, m))
            Wij[0, 0] = center[i] * center[j]
            Wij[0, j + 1] = -center[i]
            Wij[i + 1, 0] = -center[j]
            Wij[i + 1, j + 1] = 1.0
            W_coeffs[(i, j)] = Wij

    d = len(block_indices)
    H_block = cp.Variable((d, d), PSD=True)
    lambdas = cp.Variable(len(As), nonneg=True)
    etas = cp.Variable(len(Bs)) if Bs else None

    W = W0.copy()
    for local_i, global_i in enumerate(block_indices):
        for local_j, global_j in enumerate(block_indices):
            W = W + H_block[local_i, local_j] * W_coeffs[(global_i, global_j)]

    M = -W
    for k, A in enumerate(As):
        M = M + lambdas[k] * np.array(A)
    for k, B in enumerate(Bs):
        M = M + etas[k] * np.array(B)

    prob = cp.Problem(cp.Maximize(cp.log_det(H_block)), [M >> 0])
    if silent:
        prob.solve(solver="CLARABEL")
    else:
        prob.solve(solver="CLARABEL", verbose=True)

    H_val = H_block.value
    if H_val is not None:
        H_val = np.array(H_val)
    return H_val, prob.status


def bounding_ellipse_R_separated(center, As, Bs=None, tbound=100.0, silent=True):
    """
    First-order split SLUE ablation from Appendix E-C.

    It solves the same S-lemma relaxation twice: once with a rotation-only
    objective log det(H_r), and once with a translation-only objective
    log det(H_t). The result is not a joint pose ellipsoid; it is a pair of
    independent marginal ellipsoids.
    """
    if Bs is None:
        Bs = []
    H_r, status_r = _bounding_ellipse_R_block(
        center,
        As,
        Bs,
        tbound=tbound,
        silent=silent,
        block_indices=list(range(9)),
    )
    H_t, status_t = _bounding_ellipse_R_block(
        center,
        As,
        Bs,
        tbound=tbound,
        silent=silent,
        block_indices=list(range(9, 12)),
    )
    return H_r, H_t, status_r, status_t


def bounding_ellipse_R_wrapper(
    center,
    y,
    r,
    b,
    K,
    tbound=100.0,
    silent=True,
    include_backprojection_products=False,
):
    """Convenience wrapper: build constraints from problem data and solve."""
    As = uncertaintyset_linf_R(
        y,
        r,
        b,
        K,
        include_backprojection_products=include_backprojection_products,
    )
    Bs = SO3_constraints()
    return bounding_ellipse_R(center, As, Bs, tbound, silent)


def bounding_ellipse_R_separated_wrapper(
    center,
    y,
    r,
    b,
    K,
    tbound=100.0,
    silent=True,
    include_backprojection_products=False,
):
    """Convenience wrapper for the split first-order SLUE ablation."""
    As = uncertaintyset_linf_R(
        y,
        r,
        b,
        K,
        include_backprojection_products=include_backprojection_products,
    )
    Bs = SO3_constraints()
    return bounding_ellipse_R_separated(center, As, Bs, tbound, silent)


def bounding_ellipse_q(center, As, Bs=None, tbound=100.0, silent=True):
    """
    S-Lemma bounding ellipsoid (quaternion form, κ=1).

    Variable x = [1; q; t], n=7 (4 quat + 3 trans).
    Same S-lemma approach but with 7 variables instead of 12.

    Args:
        center: 7-dim vector [q_bar; t_bar]
        As: list of inequality constraint matrices (8,8)
        Bs: list of equality constraint matrices (8,8)
        tbound: translation bound
        silent: suppress output

    Returns:
        H: 7x7 PSD matrix
        status: solver status
    """
    if Bs is None:
        Bs = []
    n = 7
    m = n + 1  # 8

    import cvxpy as cp

    # Add translation bound: ||t||^2 <= tbound.
    A_tbound = np.zeros((m, m))
    for k in range(3):
        A_tbound[4+k, 4+k] = 1.0
    A_tbound[0, 0] = -tbound
    As = list(As) + [A_tbound]

    # Precompute constant part of W
    W0 = np.zeros((m, m))
    W0[0, 0] = -1.0

    # Coefficient matrices
    W_coeffs = {}
    for i in range(n):
        for j in range(n):
            Wij = np.zeros((m, m))
            Wij[0, 0] = center[i] * center[j]
            Wij[0, j+1] = -center[i]
            Wij[i+1, 0] = -center[j]
            Wij[i+1, j+1] = 1.0
            W_coeffs[(i, j)] = Wij

    # Decision variables
    H = cp.Variable((n, n), PSD=True)
    lambdas = cp.Variable(len(As), nonneg=True)
    etas = cp.Variable(len(Bs)) if Bs else None

    # Build W
    W = W0.copy()
    for i in range(n):
        for j in range(n):
            W = W + H[i, j] * W_coeffs[(i, j)]

    # S-lemma
    M = -W
    for k, A in enumerate(As):
        M = M + lambdas[k] * np.array(A)
    for k, B in enumerate(Bs):
        M = M + etas[k] * np.array(B)

    constraints = [M >> 0]
    prob = cp.Problem(cp.Maximize(cp.log_det(H)), constraints)

    if silent:
        prob.solve(solver='CLARABEL')
    else:
        prob.solve(solver='CLARABEL', verbose=True)

    status = prob.status
    H_val = H.value
    if H_val is not None:
        H_val = np.array(H_val)

    return H_val, status


def bounding_ellipse_q_wrapper(center, y, r, b, K, tbound=100.0, silent=True):
    """Convenience wrapper for quaternion form."""
    As = uncertaintyset_linf_q(y, r, b, K)
    Bs = [qunit_constraint()]
    return bounding_ellipse_q(center, As, Bs, tbound, silent)


# ============================================================
# Second-order SOS S-lemma (quaternion form, κ=2)
# ============================================================

def _build_quat_basis():
    """Build monomial basis index pairs for [x]_2 with x ∈ R^8.
    Returns list of (i, j) with 0 <= i <= j < 8, length 36.
    """
    basis = []
    for i in range(8):
        for j in range(i, 8):
            basis.append((i, j))
    return basis


def _sym_to_cv(S, basis):
    """Map symmetric 8×8 matrix to 36-dim coefficient vector in [x]_2 basis."""
    D = len(basis)
    cv = np.zeros(D)
    for k, (i, j) in enumerate(basis):
        if i == j:
            cv[k] = S[i, i]
        else:
            cv[k] = S[i, j] + S[j, i]
    return cv


def _cv_expr(Lambda_var, basis):
    """Build coefficient-vector expression from a cvxpy PSD/symmetric variable."""
    entries = []
    for k, (i, j) in enumerate(basis):
        if i == j:
            entries.append(Lambda_var[i, i])
        else:
            entries.append(Lambda_var[i, j] + Lambda_var[j, i])
    import cvxpy as cp
    return cp.hstack(entries)


def bounding_ellipse_q_sos2(center, y, r, b, K, tbound=100.0, silent=True):
    """
    Second-order SOS S-lemma bounding ellipsoid (quaternion form, relaxation order 2).

    Implements Proposition 5 with κ=1: dual polynomials λ_i(x) are SOS quadratics,
    giving a monomial basis [x]_1 of dimension 8, lifted product matrices of size 36×36.

    Variable x = [1; q; t] ∈ R^8 (homogenized quaternion-translation).
    """
    import cvxpy as cp

    n = 7   # optimization variable dim (4 quat + 3 trans)
    d = 8   # homogenized dim
    basis = _build_quat_basis()
    D = len(basis)  # 36

    # Inequality constraint matrices
    As = list(uncertaintyset_linf_q(y, r, b, K))

    # Translation bound: ||t||^2 <= tbound
    A_tb = np.zeros((d, d))
    for k in range(3):
        A_tb[4 + k, 4 + k] = 1.0
    A_tb[0, 0] = -tbound
    As.append(A_tb)

    # Double coverage: q^T q_bar >= 0 (linear in q, quadratic in x)
    A_dc = np.zeros((d, d))
    A_dc[0, 1:5] = -0.5 * center[:4]
    A_dc[1:5, 0] = -0.5 * center[:4]
    As.append(A_dc)

    # Equality constraint: unit quaternion
    Bs = [qunit_constraint()]

    n_ineq = len(As)
    n_eq = len(Bs)

    # Precompute fixed coefficient vectors for constraints
    cv_As = [_sym_to_cv(A, basis) for A in As]
    cv_Bs = [_sym_to_cv(B, basis) for B in Bs]

    # Decision variables
    H_var = cp.Variable((n, n), PSD=True)
    Lambdas = [cp.Variable((d, d), PSD=True) for _ in range(n_ineq)]
    Mus = [cp.Variable((d, d), symmetric=True) for _ in range(n_eq)]

    # Build the 36×36 PSD constraint: S = Σ_i cv(Λ_i)cv(A_i)^T + Σ_j cv(M_j)cv(Q_j)^T - W_emb(H) ⪰ 0
    S = np.zeros((D, D))

    # Inequality terms
    for i in range(n_ineq):
        cv_li = _cv_expr(Lambdas[i], basis)
        S = S + cp.outer(cv_li, cv_As[i])

    # Equality terms
    for j in range(n_eq):
        cv_mj = _cv_expr(Mus[j], basis)
        S = S + cp.outer(cv_mj, cv_Bs[j])

    # W_emb(H): embedding of x^T W(H) x in the 36×36 space.
    # W(H) = [[center^T H center - 1, -center^T H], [-H center, H]]
    # Only non-zero entries in W_emb are the first row/column.
    # cv_W[k] is the coefficient of [x]_2_k in x^T W x.
    # W_emb[0,0] = cv_W[0], W_emb[0,k] = cv_W[k]/2 for k>0.
    xbar = center  # [q; t], 7-dim

    # Build cv_W as affine expression in H_var
    cv_W_entries = []
    for k, (bi, bj) in enumerate(basis):
        if bi == 0 and bj == 0:
            # Coefficient of 1 = center^T H center - 1
            cv_W_entries.append(xbar @ H_var @ xbar - 1)
        elif bi == 0 and bj > 0:
            # Coefficient of x_{bj} = W[0, bj] + W[bj, 0] = -2(H xbar)_{bj-1}
            cv_W_entries.append(-2.0 * (H_var @ xbar)[bj - 1])
        elif bi == bj:
            # Coefficient of x_{bi}^2 = H[bi-1, bi-1]
            cv_W_entries.append(H_var[bi - 1, bi - 1])
        else:
            # Coefficient of x_{bi} x_{bj} = H[bi-1, bj-1] + H[bj-1, bi-1]
            cv_W_entries.append(H_var[bi - 1, bj - 1] + H_var[bj - 1, bi - 1])

    cv_W = cp.hstack(cv_W_entries)

    # Build W_emb as a 36×36 cvxpy expression.
    # W_emb is sparse: only first row/column are non-zero.
    # W_emb[0,0] = cv_W[0], W_emb[0,k] = W_emb[k,0] = cv_W[k]/2 for k>0.
    W_emb_rows = []
    for row in range(D):
        row_expr = []
        for col in range(D):
            if row == 0 and col == 0:
                row_expr.append(cv_W[0])
            elif row == 0 and col > 0:
                row_expr.append(cv_W[col] / 2.0)
            elif row > 0 and col == 0:
                row_expr.append(cv_W[row] / 2.0)
            else:
                row_expr.append(0.0)
        W_emb_rows.append(row_expr)
    W_emb = cp.bmat(W_emb_rows)

    S = S - W_emb

    constraints = [S >> 0]
    prob = cp.Problem(cp.Maximize(cp.log_det(H_var)), constraints)

    solved = False
    for solver_kwargs in [
        dict(solver=cp.CLARABEL),
        dict(solver=cp.SCS, max_iters=50000, eps=1e-6),
        dict(solver=cp.SCS, max_iters=100000, eps=1e-7),
    ]:
        try:
            if silent:
                prob.solve(**solver_kwargs)
            else:
                prob.solve(**solver_kwargs, verbose=True)
            if prob.status in OPTIMAL_STATUSES:
                solved = True
                break
        except (cp.SolverError, Exception):
            continue

    status = prob.status
    H_val = H_var.value
    if H_val is not None:
        H_val = np.array(H_val)
        H_val = 0.5 * (H_val + H_val.T)

    return H_val, status


def bounding_ellipse_q_sos2_wrapper(center, y, r, b, K, tbound=100.0, silent=True):
    """Convenience wrapper for second-order quaternion SLUE."""
    return bounding_ellipse_q_sos2(center, y, r, b, K, tbound, silent)


# ============================================================
# Utilities: marginalization and volume
# ============================================================

def marginalize_translation(H):
    """
    Project joint ellipsoid to translation marginal.

    Args:
        H: ellipsoid matrix (12x12 or 7x7)

    Returns:
        H_t: 3x3 translation ellipsoid matrix
    """
    if H.shape[0] == 12:
        H_inv = np.linalg.inv(H + 1e-10 * np.eye(12))
        H_inv_t = H_inv[9:12, 9:12]
    elif H.shape[0] == 7:
        H_inv = np.linalg.inv(H + 1e-10 * np.eye(7))
        H_inv_t = H_inv[4:7, 4:7]
    else:
        H_inv = np.linalg.inv(H + 1e-10 * np.eye(H.shape[0]))
        H_inv_t = H_inv[-3:, -3:]
    return np.linalg.inv(H_inv_t + 1e-10 * np.eye(3))


def ellipsoid_volume(H):
    """
    Volume proxy: (4π/3) * log(det(H)).
    For a 3x3 ellipsoid matrix, this is the volume in that space.
    """
    det_H = np.linalg.det(H)
    if det_H <= 0:
        return float('inf')
    return (4.0 * np.pi / 3.0) * np.log(det_H)

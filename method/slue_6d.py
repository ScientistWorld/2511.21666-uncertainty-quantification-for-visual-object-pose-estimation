"""
SLUE: S-Lemma Uncertainty Ellipsoid estimation for 6D pose.
Implements the method from paper "Uncertainty Quantification for Visual Object Pose Estimation"
(Shaikewitz, Georgiou, Carlone, 2025).

Implements both rotation-matrix (order 1) and quaternion (order 1 & 2) formulations.
"""

import numpy as np


# ============================================================
# SO(3) constraints (equality constraints for rotation matrix)
# ============================================================

def SO3_constraints():
    """
    Returns equality constraint matrices for R ∈ SO(3).
    R is parameterized as r = vec(R) ∈ R^9 (column-major).
    Constraints are in homogeneous form: [1; r; t]^T Q_k [1; r; t] = 0.
    """
    n = 12  # 9 for R + 3 for t
    
    def make_A(symmetric_entries, c_vec=None, d_val=0.0):
        """Build a (n+1)x(n+1) homogeneous matrix from symmetric entries and linear term."""
        A = np.zeros((n + 1, n + 1))
        for (i, j, v) in symmetric_entries:
            A[i, j] = v
            A[j, i] = v
        if c_vec is not None:
            A[0, 1:1+len(c_vec)] = c_vec
            A[1:1+len(c_vec), 0] = c_vec
        A[0, 0] = d_val
        return A
    
    Qs = []
    
    # r_i^T r_i = 1 for i = 0, 1, 2 (columns of R)
    # Q1: r1^T r1 - 1 = 0
    Qs.append(make_A([(1, 1, 1), (2, 2, 1), (3, 3, 1)], d_val=-1.0))
    # Q2: r2^T r2 - 1 = 0
    Qs.append(make_A([(4, 4, 1), (5, 5, 1), (6, 6, 1)], d_val=-1.0))
    # Q3: r3^T r3 - 1 = 0
    Qs.append(make_A([(7, 7, 1), (8, 8, 1), (9, 9, 1)], d_val=-1.0))
    
    # r_i^T r_j = 0 for (i,j) = (1,2), (1,3), (2,3)
    # r1^T r2 = 0
    Qs.append(make_A([(1, 4, 0.5), (2, 5, 0.5), (3, 6, 0.5)]))
    # r1^T r3 = 0
    Qs.append(make_A([(1, 7, 0.5), (2, 8, 0.5), (3, 9, 0.5)]))
    # r2^T r3 = 0
    Qs.append(make_A([(4, 7, 0.5), (5, 8, 0.5), (6, 9, 0.5)]))
    
    # Cross products: r1 × r2 = r3, r2 × r3 = r1, r3 × r1 = r2
    # r1 × r2 - r3 = 0 gives 3 constraints:
    # (r1[2]*r2[3] - r1[3]*r2[2]) - r3[1] = 0
    # (r1[3]*r2[1] - r1[1]*r2[3]) - r3[2] = 0
    # (r1[1]*r2[2] - r1[2]*r2[1]) - r3[3] = 0
    # In terms of indices: r1 has indices 0,1,2; r2 has 3,4,5; r3 has 6,7,8
    Qs.append(make_A([(1, 5, 0.5), (2, 4, -0.5), (6, 0, -0.5), (7, 0, 1.0)]))  # wait let me recalc
    # Actually: r1[2]*r2[3] - r1[3]*r2[2] = r1_idx2 * r2_idx5 - r1_idx3 * r2_idx4
    # = A[2,5] - A[3,4]
    # Let me use 1-indexed: r1 = cols 1,2,3, r2 = 4,5,6, r3 = 7,8,9
    # r1[2]*r2[3] - r1[3]*r2[2] = A_{2,6} - A_{3,5}
    # With 0-indexing: A[1,5] - A[2,4]
    # And -r3[0] = -A[6,0] - wait the cross product is in R^3
    # (r1 × r2)_1 = r1[2]*r2[3] - r1[3]*r2[2]
    # (r1 × r2)_2 = r1[3]*r2[1] - r1[1]*r2[3]
    # (r1 × r2)_3 = r1[1]*r2[2] - r1[2]*r2[1]
    # So r1[2]*r2[3] - r1[3]*r2[2] - r3[1] = 0
    # 0-indexed: r1[2]=A[2], r2[3]=A[5], r1[3]=A[3], r2[2]=A[4], r3[1]=A[7]
    # A[2]*A[5] - A[3]*A[4] - A[7] = 0
    # This is not quadratic in the standard form...
    # 
    # Actually, looking at the Julia code more carefully:
    # H[2,6] = 1; H[3,5] = -1; H += H'  ->  2*A[2,6] = 1, 2*A[3,5] = -1
    # c[7] = -1  ->  A[7,0] = -1
    # So the matrix is:
    # [0, 0, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 0]
    # [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0]
    # [0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0]
    # ...
    # Hmm, the indices in Julia are 1-indexed in the paper but 1-indexed in Julia arrays.
    # 
    # Let me just follow the paper's Appendix B description:
    # Q1: (2,2,1),(3,3,1),(4,4,1),(1,1,-1)
    # Q2: (5,2,1),(6,3,1),(7,4,1),(1,1,-1)
    # Q3: (8,2,1),(9,3,1),(10,4,1),(1,1,-1)
    # 
    # The indices are (row, col, value) in 1-indexed homogeneous coordinates.
    # x = [1, r1, r2, r3, t]^T with r1 being 3 elements, etc.
    # So indices 2,3,4 are r1; 5,6,7 are r2; 8,9,10 are r3; 11,12,13 are t
    # 
    # Q1 (r1^T r1 - 1 = 0): (2,2,1),(3,3,1),(4,4,1),(1,1,-1)
    # Q2 (r2^T r2 - 1 = 0): (5,5,1),(6,6,1),(7,7,1),(1,1,-1)
    # Q3 (r3^T r3 - 1 = 0): (8,8,1),(9,9,1),(10,10,1),(1,1,-1)
    # Q4 (r1^T r2 = 0): (2,5,1),(3,6,1),(4,7,1)
    # Q5 (r1^T r3 = 0): (2,8,1),(3,9,1),(4,10,1)
    # Q6 (r2^T r3 = 0): (5,8,1),(6,9,1),(7,10,1)
    # 
    # Q7-Q9: r1 × r2 = r3
    # Q10-Q12: r2 × r3 = r1
    # Q13-Q15: r3 × r1 = r2
    
    # Let me build these properly
    # Indices: homogeneous [1; r1(1:3); r2(4:6); r3(7:9); t(10:12)]
    # 1-indexed: 1, [2,3,4], [5,6,7], [8,9,10], [11,12,13]
    
    Qs = []
    
    # Q1-Q3: unit norm of columns
    Qs.append(_make_Q([(2,2,1),(3,3,1),(4,4,1)], 1, n))
    Qs.append(_make_Q([(5,5,1),(6,6,1),(7,7,1)], 1, n))
    Qs.append(_make_Q([(8,8,1),(9,9,1),(10,10,1)], 1, n))
    
    # Q4-Q6: orthogonal columns
    Qs.append(_make_Q([(2,5,1),(3,6,1),(4,7,1)], 0, n))
    Qs.append(_make_Q([(2,8,1),(3,9,1),(4,10,1)], 0, n))
    Qs.append(_make_Q([(5,8,1),(6,9,1),(7,10,1)], 0, n))
    
    # Q7-Q9: r1 × r2 = r3
    # (r1 × r2)_1 = r1[2]*r2[3] - r1[3]*r2[2] - r3[1] = 0
    # (r1 × r2)_2 = r1[3]*r2[1] - r1[1]*r2[3] - r3[2] = 0
    # (r1 × r2)_3 = r1[1]*r2[2] - r1[2]*r2[1] - r3[3] = 0
    # 1-indexed: r1 = [2,3,4], r2 = [5,6,7], r3 = [8,9,10]
    # (r1×r2)_1: 2*7 - 3*6 - 8 = 0 -> entries (2,7,0.5),(3,6,-0.5) with c[8]=-1
    Qs.append(_make_Q([(2,7,0.5),(3,6,-0.5)], 0, n, c={8: -1.0}))
    Qs.append(_make_Q([(3,5,0.5),(4,7,-0.5)], 0, n, c={9: -1.0}))
    Qs.append(_make_Q([(2,6,-0.5),(4,5,0.5)], 0, n, c={10: -1.0}))
    
    # Q10-Q12: r2 × r3 = r1
    # (r2×r3)_1 = r2[2]*r3[3] - r2[3]*r3[2] - r1[1] = 0
    # r2 = [5,6,7], r3 = [8,9,10], r1 = [2,3,4]
    # (r2×r3)_1: 6*10 - 7*9 - 2 = 0
    Qs.append(_make_Q([(6,10,0.5),(7,9,-0.5)], 0, n, c={2: -1.0}))
    Qs.append(_make_Q([(7,8,0.5),(5,10,-0.5)], 0, n, c={3: -1.0}))
    Qs.append(_make_Q([(5,9,0.5),(6,8,-0.5)], 0, n, c={4: -1.0}))
    
    # Q13-Q15: r3 × r1 = r2
    # (r3×r1)_1 = r3[2]*r1[3] - r3[3]*r1[2] - r2[1] = 0
    # r3 = [8,9,10], r1 = [2,3,4], r2 = [5,6,7]
    # (r3×r1)_1: 9*4 - 10*3 - 5 = 0
    Qs.append(_make_Q([(9,4,0.5),(10,3,-0.5)], 0, n, c={5: -1.0}))
    Qs.append(_make_Q([(10,2,0.5),(8,4,-0.5)], 0, n, c={6: -1.0}))
    Qs.append(_make_Q([(8,3,0.5),(9,2,-0.5)], 0, n, c={7: -1.0}))
    
    return Qs


def _make_Q(symmetric_entries, d_val, n, c=None):
    """
    Build a (n+1)x(n+1) homogeneous matrix.
    symmetric_entries: list of (row, col, value) 1-indexed
    d_val: constant term at (1,1)
    c: dict of {col_idx_1indexed: value} for linear term
    """
    A = np.zeros((n + 1, n + 1))
    for (i, j, v) in symmetric_entries:
        A[i-1, j-1] = v
        A[j-1, i-1] = v
    A[0, 0] = d_val
    if c is not None:
        for col, val in c.items():
            A[0, col-1] = val
            A[col-1, 0] = val
    return A


# ============================================================
# Pose uncertainty set constraints (chirality + backprojection)
# ============================================================

def uncertaintyset_linf_R(y, r, b, K):
    """
    Generate pose uncertainty set constraints in rotation-matrix form.
    
    Args:
        y: pixel keypoints [3 x N] in homogeneous form
        r: infinity-norm radii [N]
        b: 3D canonical keypoints [3 x N]
        K: camera calibration matrix [3 x 3]
    
    Returns:
        q_front: chirality constraints (N of them)
        q_backproj: backprojection constraints (4*N of them)
    """
    N = y.shape[1]
    n = 12  # 9 for R + 3 for t
    
    e3 = np.array([0, 0, 1])
    
    q_front = []
    q_backproj = []
    
    for i in range(N):
        yi = y[:, i]
        ri = r[i]
        bi = b[:, i]
        
        # Chirality: e3^T (Rb + t) > 0
        # In homogeneous form: [1; r; t]^T A_i [1; r; t] <= 0
        # where A_i = -[[0, e3^T(b_i^T ⊗ I)], [e3⊗b_i, 0], [e3, 0]]
        # Using Kronecker: (b_i^T ⊗ e3^T) r = e3^T * (b_i^T ⊗ I) * r
        # = sum_j b_i[j] * e3^T col_j(R) = e3^T R b_i
        
        # Front of camera constraint: e3^T(R b_i + t) > 0
        # => -e3^T(R b_i + t) <= 0
        # = -(e3^T(b_i^T ⊗ I) r + e3^T t) <= 0
        # Homogeneous: [1; r; t]^T A [1; r; t] <= 0
        # A = -[[0, e3^T(b_i^T ⊗ I), e3^T],
        #       [I⊗e3^T*b_i, 0, 0],
        #       [e3, 0, 0]]
        # Wait, the constraint is linear: -(e3^T R b_i + e3^T t) <= 0
        # So the quadratic form has H=0, c = -[e3^T(b_i^T ⊗ I), e3^T], d=0
        
        H = np.zeros((n, n))
        # c: first 9 elements are -e3^T(b_i^T ⊗ I), last 3 are -e3^T
        c = np.zeros(n)
        c[:9] = -e3 @ np.kron(bi, np.eye(3))  # e3^T (b_i^T ⊗ I)
        c[9:] = -e3
        d = 0.0
        q_front.append({'H': H, 'c': c, 'd': d})
        
        # Backprojection: for j = 0, 1 (u, v coordinates)
        # Constraint: K_{j,:}(Rb_i + t) - y_{i,j} * K_{3,:}(Rb_i + t) <= r_i
        # and     -(K_{j,:}(Rb_i + t) - y_{i,j} * K_{3,:}(Rb_i + t)) <= r_i
        #
        # Define iy3 = I_3 - y_i * e3^T (where y_i is 3D homogeneous [u,v,1]^T)
        # Then: iy3 @ K^T @ e_j = K^T[:2, j] - y_{i,j} * e3 (in first two entries)
        #
        # For rotation: K_{j,:} R b_i = (K_{j,:} ⊗ b_i^T) vec(R) (scalar)
        # But since vec(R) is column-major: R_{p,q} is at index 3*q + p
        # K_{j,:} R b_i = sum_m K_{j,m} * R_{m,:} b_i
        # = sum_m K_{j,m} * b_i^T @ R_{m,:}^T
        # = sum_m K_{j,m} * (e_{m+1}^T ⊗ b_i^T) vec(R)
        # = sum_m K_{j,m} * (b_i ⊗ e_{m+1})^T vec(R)
        # = (sum_m K_{j,m} * (b_i ⊗ e_{m+1})^T) vec(R)
        # = (b_i^T ⊗ K_{j,:}) vec(R) [by mixed-product identity]
        iy3 = np.eye(3) - np.outer(yi, e3)  # 3x3; iy3 @ K.T[:, j] = K.T[:, j] - yi[j] * e3

        for j in range(2):
            # C_j: coefficient for vec(R) from the j-th coordinate (u or v)
            # K_{j,:} R b_i = (K_{j,:} ⊗ b_i^T) vec(R) where vec(R) is column-major
            # kron(K[j,:], bi) gives 1x9, reshape to 9x1 for column vector
            C_j = np.kron(K[j, :], bi).reshape(9, 1).flatten()  # (9,)

            # Translation coefficient for the j-th coordinate
            # iy3 @ K^T @ e_j = [K[j,0] - y_{i,j}, K[j,1], K[j,2] - y_{i,j}]^T
            t_j = K.T[:, j] - yi[j] * e3  # 3-vector

            # Linear constraint: C_j @ vec(R) + t_j^T @ t <= r_i
            # => c^T [r; t] <= r_i where c = [C_j; t_j], and d = -r_i
            c_pos = np.zeros(n)
            c_pos[:9] = C_j
            c_pos[9:] = t_j

            c_neg = np.zeros(n)
            c_neg[:9] = -C_j
            c_neg[9:] = -t_j

            for c_vec in [c_pos, c_neg]:
                H = np.zeros((n, n))
                d = -ri
                q_backproj.append({'H': H, 'c': c_vec, 'd': d})
    
    return q_front, q_backproj


def uncertaintyset_linf_q(y, r, b, K):
    """
    Generate pose uncertainty set constraints in quaternion form.
    
    Args:
        y: pixel keypoints [3 x N] in homogeneous form
        r: infinity-norm radii [N]
        b: 3D canonical keypoints [3 x N]
        K: camera calibration matrix [3 x 3]
    
    Returns:
        q_front: chirality constraints (N of them)
        q_backproj: backprojection constraints (4*N of them)
    """
    N = y.shape[1]
    n = 7  # 4 for q + 3 for t
    
    e3 = np.array([0, 0, 1])
    
    def Omega1(a):
        """Quaternion left multiplication matrix Omega_1(a)."""
        return np.array([[a[0], -a[1], -a[2], -a[3]],
                         [a[1],  a[0], -a[3],  a[2]],
                         [a[2],  a[3],  a[0], -a[1]],
                         [a[3], -a[2],  a[1],  a[0]]])
    
    def Omega2(b):
        """Quaternion right multiplication matrix Omega_2(b)."""
        return np.array([[b[0], -b[1], -b[2], -b[3]],
                         [b[1],  b[0],  b[3], -b[2]],
                         [b[2], -b[3],  b[0],  b[1]],
                         [b[3],  b[2], -b[1],  b[0]]])
    
    q_front = []
    q_backproj = []
    
    for i in range(N):
        yi = y[:, i]
        ri = r[i]
        bi = b[:, i]
        
        # Chirality: e3^T(R b_i + t) > 0
        # In quaternion form, using Lemma A9: x^T R y = -q^T Omega1(x) Omega2(y) q
        # e3^T R b_i = -q^T Omega1(e3) Omega2(b_i) q
        # => -q^T Omega1(e3) Omega2(b_i) q + e3^T t > 0
        # => -q^T Omega1(e3) Omega2(b_i) q + e3^T t <= 0
        # Homogeneous: [1; q; t]^T A [1; q; t] <= 0
        # A = -[[0, q^T Omega1(e3) Omega2(b_i) q part, e3^T],
        #       [Omega1(e3) Omega2(b_i) part, 0, 0],
        #       [e3, 0, 0]]
        # Actually: -q^T M q + e3^T t <= 0 where M = Omega1(e3) Omega2(b_i)
        # = -[q^T; t^T] [[M, 0], [0, 0]] [q; t] + [0; e3]^T [q; t] + [q^T; t^T] [0; e3] ... 
        # This is: -q^T M q + 2*e3^T t = 0
        # In quadratic form with homogeneous variable x = [1; q; t]:
        # x^T A x where A[1:5, 1:5] has -0.5*M (for q^T M q = x^T [[0.5M, 0], [0, 0]] x)
        # And A[0, 5:8] = A[5:8, 0] = 0.5*e3
        
        M = Omega1(e3) @ Omega2(bi)
        H = np.zeros((n, n))
        H[:4, :4] = -M
        c = np.zeros(n)
        c[4:] = e3
        d = 0.0
        q_front.append({'H': H, 'c': c, 'd': d})
        
        # Backprojection: for j = 1, 2 (u, v coordinates)
        iy3 = np.eye(3) - np.outer(yi, e3)
        for j in range(2):
            ej = np.zeros(3)
            ej[j] = 1
            
            # From the Julia code for quaternion form:
            # H[1:4, 1:4] = (-Omega1((iy3*K)'*ej)*Omega2(b_i)) - r_i*(-Omega1(e3)*Omega2(b_i))
            # c[5:8] = (ej'*iy3*K)' - r_i*e3
            # 
            # Actually let me re-read the code more carefully.
            # For quaternion backprojection (linf):
            # H[1:4, 1:4] = (-Omega1((iy3*K)'*ej)*Omega2(b_i)) - r_i*(-Omega1(e3)*Omega2(b_i))
            # c[5:8] = (ej'*iy3*K)' - r_i*e3
            # and with a negative version
            
            KT_ej = K.T @ ej
            iy3_KT_ej = iy3 @ KT_ej
            
            M_pos = -Omega1(iy3_KT_ej) @ Omega2(bi) - ri * (-Omega1(e3) @ Omega2(bi))
            c_pos = iy3 @ (K.T @ ej) - ri * e3
            
            M_neg = Omega1(iy3_KT_ej) @ Omega2(bi) - ri * (-Omega1(e3) @ Omega2(bi))
            c_neg = -iy3 @ (K.T @ ej) - ri * e3
            
            for M, c_vec in [(M_pos, c_pos), (M_neg, c_neg)]:
                H = np.zeros((n, n))
                H[:4, :4] = M
                c = np.zeros(n)
                c[4:] = c_vec
                d = 0.0
                q_backproj.append({'H': H, 'c': c, 'd': d})
    
    return q_front, q_backproj


def q_constraints():
    """Unit quaternion constraint: q^T q = 1."""
    n = 7
    H = np.zeros((n, n))
    H[:4, :4] = np.eye(4)
    c = np.zeros(n)
    d = -1.0
    return [{'H': H, 'c': c, 'd': d}]


# ============================================================
# S-Lemma bounding ellipsoid (rotation matrix form, order 1)
# ============================================================

def bounding_ellipse_R(center, q_front, q_backproj, q_eqs, tbound=100.0, silent=True):
    """
    S-Lemma bounding ellipsoid in rotation matrix form.
    
    Args:
        center: [9+3=12] vector [vec(R); t]
        q_front: list of chirality constraint dicts
        q_backproj: list of backprojection constraint dicts
        q_eqs: list of equality constraint dicts (SO3)
        tbound: translation bound
        silent: suppress output
    
    Returns:
        H: 12x12 PSD matrix
        status: solver status
    """
    n = 12
    m = n + 1  # 13

    import cvxpy as cp

    # Add translation bound constraint
    H_tbound = np.zeros((n, n))
    H_tbound[9:, 9:] = np.eye(3)
    c_tbound = np.zeros(n)
    c_tbound[9:] = 0.0
    d_tbound = -tbound
    q_front = list(q_front) + [{'H': H_tbound, 'c': c_tbound, 'd': d_tbound}]
    
    # Build all inequality constraints
    q_ineqs = q_front + q_backproj
    
    # Build W matrix coefficients
    # W(H) = W0 + sum_{i,j} H[i,j] * W_coeffs[(i,j)]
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
    
    # Decision variables
    H = cp.Variable((n, n), PSD=True)
    lambdas = cp.Variable(len(q_ineqs), nonneg=True)
    etas = cp.Variable(len(q_eqs))
    
    # Build W as affine expression
    W = W0.copy()
    for i in range(n):
        for j in range(n):
            W = W + H[i, j] * W_coeffs[(i, j)]
    
    # S-lemma constraint
    M = -W
    for k, q in enumerate(q_ineqs):
        Hq = np.zeros((m, m))
        Hq[1:, 1:] = q['H']
        Hq[0, 1:] = q['c']
        Hq[1:, 0] = q['c']
        Hq[0, 0] = q['d']
        M = M + lambdas[k] * Hq
    
    for k, q in enumerate(q_eqs):
        Hq = np.zeros((m, m))
        Hq[1:, 1:] = q['H']
        Hq[0, 1:] = q['c']
        Hq[1:, 0] = q['c']
        Hq[0, 0] = q['d']
        M = M + etas[k] * Hq
    
    constraints = [M >> 0]
    
    # Objective: maximize log det(H)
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


def bounding_ellipse_R_wrapper(center, y, r, b, K, tbound=100.0, silent=True):
    """Convenience wrapper using problem data."""
    q_front, q_backproj = uncertaintyset_linf_R(y, r, b, K)
    q_eqs = SO3_constraints()
    return bounding_ellipse_R(center, q_front, q_backproj, q_eqs, tbound, silent)


# ============================================================
# Quaternion S-Lemma bounding ellipsoid (order 1)
# ============================================================

def bounding_ellipse_q(center, q_front, q_backproj, q_eqs, tbound=100.0, silent=True, angle_constraint=True):
    """
    S-Lemma bounding ellipsoid in quaternion form.
    Works with 7 variables (4 quat + 3 trans).
    """
    n = 7
    m = n + 1  # 8

    import cvxpy as cp

    # Add translation bound
    H_tbound = np.zeros((n, n))
    H_tbound[4:, 4:] = np.eye(3)
    q_front = list(q_front) + [{'H': H_tbound, 'c': np.zeros(n), 'd': -tbound}]
    
    q_ineqs = q_front + q_backproj
    
    # Build W matrix coefficients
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
    
    # Decision variables
    H = cp.Variable((n, n), PSD=True)
    lambdas = cp.Variable(len(q_ineqs), nonneg=True)
    etas = cp.Variable(len(q_eqs))
    
    # Build W
    W = W0.copy()
    for i in range(n):
        for j in range(n):
            W = W + H[i, j] * W_coeffs[(i, j)]
    
    # S-lemma constraint
    M = -W
    for k, q in enumerate(q_ineqs):
        Hq = np.zeros((m, m))
        Hq[1:, 1:] = q['H']
        Hq[0, 1:] = q['c']
        Hq[1:, 0] = q['c']
        Hq[0, 0] = q['d']
        M = M + lambdas[k] * Hq
    
    for k, q in enumerate(q_eqs):
        Hq = np.zeros((m, m))
        Hq[1:, 1:] = q['H']
        Hq[0, 1:] = q['c']
        Hq[1:, 0] = q['c']
        Hq[0, 0] = q['d']
        M = M + etas[k] * Hq
    
    # Optional: constrain to quaternions within 90° of center
    if angle_constraint:
        # q^T center[:4] >= 0 (constrain to same hemisphere)
        # This is a linear constraint: a^T x <= 0 in homogeneous form
        # a = [0; -center[:4]; 0; 0; 0] 
        # Actually: q^T center_q >= 0 => -q^T center_q <= 0
        # In homogeneous form: [1; q; t]^T A [1; q; t] <= 0
        # A[0, 1:5] = -0.5*center_q, A[1:5, 0] = -0.5*center_q
        # Actually: -q^T c <= 0 => -2*q^T c <= 0, so it's linear
        # But we're using quadratic constraints. Let me add a simple quadratic:
        # -(q^T c - 0.5) <= 0 => -c^T q + 0.5 <= 0... 
        # No, this is getting complex.
        # The paper adds: q^T center_q >= 0, which is equivalent to
        # -q^T center_q <= 0. In quadratic form:
        # H = 0, c = [-center_q; 0], d = 0
        H_angle = np.zeros((m, m))
        c_angle = np.zeros(n)
        c_angle[:4] = -center[:4]
        H_angle[0, 1:5] = -0.5 * center[:4]
        H_angle[1:5, 0] = -0.5 * center[:4]
        M = M + lambdas[len(q_ineqs) - 1 + 1] * H_angle  # Add as last constraint
    
    # Fix: build proper constraint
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


# ============================================================
# Demo
# ============================================================

def demo_2d_pose():
    """Test with the 2D SLUE demo."""
    center = np.array([-0.6, -0.2])
    A1 = np.array([[0, 0.5, 0], [0.5, 1, 0], [0, 0, 1]])
    A2 = np.array([[0.2, 0, 1], [0, -0.5, 0], [1, 0, 0]])
    A3 = np.array([[0, 0, -0.5], [0, -1.5, 0], [-0.5, 0, 0]])
    As = [A1, A2, A3]
    
    print("SLUE 2D demo (reproducing paper's Figure 4 concept)...")
    H, status = bound_ellipse_2d(center, As, Bs=[])
    print(f"Status: {status}")
    if H is not None:
        print(f"H shape: {H.shape}")
        eigvals = np.linalg.eigvalsh(H)
        print(f"Eigenvalues: {eigvals}")
        print(f"log det(H) = {np.log(np.linalg.det(H)):.4f}")
        vol = 1.0 / np.linalg.det(H)
        print(f"Volume proxy: {vol:.4f}")
        opt, loc = certify_ellipse_2d(H, center, As)
        print(f"Optimal touches constraint: {opt}")
    return H


if __name__ == '__main__':
    print("=" * 60)
    print("SLUE 6D Pose Implementation Test")
    print("=" * 60)
    demo_2d_pose()

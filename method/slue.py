"""
SLUE: S-Lemma Uncertainty Ellipsoid Estimation

Core implementation of the paper:
"Uncertainty Quantification for Visual Object Pose Estimation"
(Shaikewitz, Georgiou, Carlone, 2024)
"""

import numpy as np
import cvxpy as cp
from typing import Tuple, Optional, List


def rotation_from_euler(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Create rotation matrix from Euler angles (XYZ convention)."""
    Rx = np.array([
        [1, 0, 0],
        [0, np.cos(roll), -np.sin(roll)],
        [0, np.sin(roll), np.cos(roll)]
    ])
    Ry = np.array([
        [np.cos(pitch), 0, np.sin(pitch)],
        [0, 1, 0],
        [-np.sin(pitch), 0, np.cos(pitch)]
    ])
    Rz = np.array([
        [np.cos(yaw), -np.sin(yaw), 0],
        [np.sin(yaw), np.cos(yaw), 0],
        [0, 0, 1]
    ])
    return Rz @ Ry @ Rx


class SLUE:
    """
    SLUE: Compute ellipsoidal pose uncertainty bounds via S-Lemma.

    Given 2D keypoint detections with infinity-norm uncertainty bounds,
    computes the minimum-volume ellipsoid containing all consistent poses.
    """

    def __init__(self, kappa: int = 0, solver: str = 'CLARABEL'):
        self.kappa = kappa
        self.solver = solver
        self.H_opt = None
        self.dual_vars = None
        self.sol_time = None

    def build_constraint_matrices(
        self,
        keypoints_3d: np.ndarray,       # (N, 3)
        keypoints_2d_det: np.ndarray,   # (N, 2)
        keypoint_radii: np.ndarray,     # (N,)
        K: np.ndarray,                   # (3, 3)
        R_bar: np.ndarray,              # (3, 3)
        t_bar: np.ndarray,              # (3,)
    ) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """Build constraint matrices for the pose uncertainty set."""
        N = keypoints_3d.shape[0]

        A_list = []
        Q_list = []

        # ===== Equality constraint matrices Q_j for SO(3) =====
        # x = [1, r_1..r_9, t_1..t_3]^T ∈ ℝ^13
        # r_1..r_3 = first col of R, r_4..r_6 = second, r_7..r_9 = third

        def make_Q(entries):
            Q = np.zeros((13, 13))
            for i, j, v in entries:
                Q[i-1, j-1] = v
                if i != j:
                    Q[j-1, i-1] = v
            return Q

        Q_list.append(make_Q([(2,2,1),(3,3,1),(4,4,1),(1,1,-1)]))  # Q1
        Q_list.append(make_Q([(5,5,1),(6,6,1),(7,7,1),(1,1,-1)]))  # Q2
        Q_list.append(make_Q([(8,8,1),(9,9,1),(10,10,1),(1,1,-1)]))  # Q3
        Q_list.append(make_Q([(2,5,1),(3,6,1),(4,7,1)]))  # Q4
        Q_list.append(make_Q([(2,8,1),(3,9,1),(4,10,1)]))  # Q5
        Q_list.append(make_Q([(5,8,1),(6,9,1),(7,10,1)]))  # Q6
        # Cross-product constraints: r1 × r2 = r3
        Q_list.append(make_Q([(3,7,1),(4,6,-1),(1,8,-1)]))  # Q7
        Q_list.append(make_Q([(4,5,1),(2,7,-1),(1,9,-1)]))  # Q8
        Q_list.append(make_Q([(2,6,1),(3,5,-1),(1,10,-1)]))  # Q9
        Q_list.append(make_Q([(6,10,1),(7,9,-1),(1,2,-1)]))  # Q10
        Q_list.append(make_Q([(7,8,1),(5,10,-1),(1,3,-1)]))  # Q11
        Q_list.append(make_Q([(5,9,1),(6,8,-1),(1,4,-1)]))  # Q12
        Q_list.append(make_Q([(9,4,1),(10,3,-1),(1,5,-1)]))  # Q13
        Q_list.append(make_Q([(10,2,1),(8,4,-1),(1,6,-1)]))  # Q14
        Q_list.append(make_Q([(8,3,1),(9,2,-1),(1,7,-1)]))  # Q15

        assert len(Q_list) == 15

        # ===== Inequality constraint matrices A_i =====
        e1 = np.zeros(13); e1[0] = 1.0
        e3 = np.array([0.0, 0.0, 1.0])

        def make_linear_constraint(l):
            """Linear constraint l^T x >= 0, encoded as x^T A x >= 0."""
            return 0.5 * (np.outer(l, e1) + np.outer(e1, l))

        for i in range(N):
            b_i = keypoints_3d[i]
            y_u, y_v = keypoints_2d_det[i]
            r_i = keypoint_radii[i]

            # Chirality: depth >= 0  =>  r3 · b_i + t_z >= 0
            # r3 = [x_8, x_9, x_10], t_z = x_12
            # np.kron(e3, b_i) = [0,0,b_x, 0,0,b_y, 0,0,b_z] gives correct [b_x*r3x, b_y*r3y, b_z*r3z]
            l_chir = np.zeros(13)
            l_chir[1:10] = np.kron(e3, b_i)
            l_chir[10:13] = e3
            A_list.append(make_linear_constraint(l_chir))

            # Backprojection constraints
            for j in range(2):
                y_j = y_u if j == 0 else y_v
                M_j = K[j, :] - y_j * e3  # (K_j - y_j*e3^T)

                # Depth term: r3 · b_i = [x_8, x_9, x_10] · [b_x, b_y, b_z]
                # = kron(e3, b_i) @ r_vec, gives [b_x*x_8, b_y*x_9, b_z*x_10]
                # kron(e3, b_i).T = [0,0,b_x, 0,0,b_y, 0,0,b_z] for rotation only
                # Full: [0,0,b_x,...,0,0,b_y,...,0,0,b_z] at positions 2,5,8 of 9-vector
                kron_e3_bi = np.kron(e3, b_i)  # 9-vector: [0,0,b_x, 0,0,b_y, 0,0,b_z]

                # Deviation term: k_j^T (R @ b_i + t) = kron(b_i, M_j) @ vec(R)^T
                # Reshape 3×3 kronecker to row-major: kron(b_i, M_j) = b ⊗ M_j
                # Reshape into 3×3: each ROW a is b_{a+1} * M_j
                # Flatten row-major: [b_x*M_jx, b_x*M_jy, b_x*M_jz, b_y*M_jx, ...]
                kron_bi_Mj = np.kron(b_i, M_j).reshape(3, 3).flatten()  # 9-vector

                # Upper bound: (k_j - y_j*e3)^T (R@b + t) + r_i * (r3^T b + t_z) <= 0
                # => (k_j^T R + r_i * r3^T) @ b + (k_j^T t + r_i * t_z) <= 0
                l_r_upper = kron_bi_Mj + r_i * kron_e3_bi
                l_t_upper = M_j + r_i * e3
                A_list.append(make_linear_constraint(np.concatenate([[0.0], l_r_upper, l_t_upper])))

                # Lower bound: -(k_j - y_j*e3)^T (R@b + t) + r_i * (r3^T b + t_z) <= 0
                l_r_lower = -kron_bi_Mj + r_i * kron_e3_bi
                l_t_lower = -M_j + r_i * e3
                A_list.append(make_linear_constraint(np.concatenate([[0.0], l_r_lower, l_t_lower])))

        return A_list, Q_list

    def solve(
        self,
        keypoints_3d: np.ndarray,
        keypoints_2d_det: np.ndarray,
        keypoint_radii: np.ndarray,
        K: np.ndarray,
        R_bar: np.ndarray,
        t_bar: np.ndarray,
    ) -> dict:
        """Solve the SLUE optimization problem."""
        import time
        t_start = time.time()

        A_list, Q_list = self.build_constraint_matrices(
            keypoints_3d, keypoints_2d_det, keypoint_radii, K, R_bar, t_bar
        )

        N_ineq = len(A_list)
        N_eq = len(Q_list)

        # H is 12×12 PSD
        H = cp.Variable((12, 12), PSD=True)

        # Dual variables
        lambda_vars = [cp.Variable(1, nonneg=True) for _ in range(N_ineq)]
        mu_vars = [cp.Variable(1) for _ in range(N_eq)]

        r_bar = R_bar.flatten()
        x_bar = np.concatenate([r_bar, t_bar])  # ℝ^12

        # Build the LMI: W(H) << sum_i lambda_i * A_i + sum_j mu_j * Q_j
        # W(H) = [[x_bar^T H x_bar - 1, -x_bar^T H],
        #          [-H x_bar,          -H     ]]
        # Constraint W << 0 (W is negative semidefinite) encodes the ellipsoid:
        #   - The quadratic form x^T W x = -(δ - δ_bar)^T H (δ - δ_bar) <= 0
        #     for all x = [1; δ - δ_bar].
        #   - The boundary constraint W[0,0] = 0 enforces x_bar^T H x_bar = 1,
        #     so the ellipsoid passes through x_bar.
        #   - Combined: {x_bar} ⊂ ellipsoid ⊂ {x : x^T W x <= 0}
        # The RHS = sum_i lambda_i * A_i + sum_j mu_j * Q_j must be >= W.

        W = cp.Variable((13, 13), symmetric=True)

        # Constraint: W << 0 (W is PSD-negative)
        constraints = [W << 0]

        # Fix W = W_ellipsoid(H)
        # W[0,0] = x_bar^T H x_bar - 1
        Hx_bar = H @ np.eye(12)  # Just H for indexing
        xHx = cp.quad_form(x_bar, H)

        constraints.append(W[0, 0] == xHx - 1.0)

        # Off-diagonal elements
        for j in range(12):
            # W[0, j+1] = W[j+1, 0] = (H @ x_bar)[j]
            # This makes x^T W x = -(δ - δ_bar)^T H (δ - δ_bar) <= 0
            # => (δ - δ_bar)^T H (δ - δ_bar) >= 1 (ellipsoid boundary)
            # With W << 0, we get (δ - δ_bar)^T H (δ - δ_bar) <= 1 (inside ellipsoid)
            constraints.append(W[0, j+1] == (H @ x_bar)[j])
            constraints.append(W[j+1, 0] == (H @ x_bar)[j])

        # Lower-right block: W[i+1, j+1] = -H[i, j]
        for i in range(12):
            for j in range(12):
                constraints.append(W[i+1, j+1] == -H[i, j])

        # Constraint: W >= sum_i lambda_i * A_i + sum_j mu_j * Q_j
        # (i.e., RHS - W << 0, or W << RHS)
        # cvxpy: we express W + RHS_neg << 0 where RHS_neg = -sum constraints
        # Or equivalently: build M = -W + sum constraints << 0

        # Build M = -W + sum constraints as an expression
        for k in range(N_ineq):
            lam = lambda_vars[k]
            A_k = A_list[k]
            for ii in range(13):
                for jj in range(13):
                    if A_k[ii, jj] != 0:
                        # W[ii, jj] >= lam * A_k[ii, jj]
                        # => W[ii, jj] - lam * A_k[ii, jj] >= 0
                        # => -W[ii, jj] + lam * A_k[ii, jj] <= 0
                        pass  # Will use M << 0 approach

        # Simpler: build M = sum constraints - W, then M << 0
        # Initialize M as sum of constraints
        # M = sum_k lambda_k * A_k + sum_j mu_j * Q_j - W
        # We add this as an expression in the PSD constraint

        # Build RHS_minus_W as a cvxpy expression matrix
        # RHS_minus_W = sum_i lambda_i * A_i + sum_j mu_j * Q_j - W
        # Using cp.bmat for proper cvxpy matrix construction
        expr_matrix = [[None for _ in range(13)] for _ in range(13)]
        for i in range(13):
            for j in range(13):
                expr_matrix[i][j] = -W[i, j]

        # Add inequality constraints
        for k in range(N_ineq):
            lam = lambda_vars[k]
            A_k = A_list[k]
            for ii in range(13):
                for jj in range(13):
                    if A_k[ii, jj] != 0:
                        expr_matrix[ii][jj] = expr_matrix[ii][jj] + lam * A_k[ii, jj]

        # Add equality constraints
        for k in range(N_eq):
            mu = mu_vars[k]
            Q_k = Q_list[k]
            for ii in range(13):
                for jj in range(13):
                    if Q_k[ii, jj] != 0:
                        expr_matrix[ii][jj] = expr_matrix[ii][jj] + mu * Q_k[ii, jj]

        # Convert to cvxpy matrix using cp.bmat
        M = cp.bmat(expr_matrix)
        constraints.append(M >> 0)

        objective = cp.Maximize(cp.log_det(H))

        prob = cp.Problem(objective, constraints)

        try:
            if self.solver == 'SCS':
                result = prob.solve(solver=self.solver, verbose=False, max_iters=5000)
            elif self.solver == 'CLARABEL':
                result = prob.solve(
                    solver=self.solver, verbose=False,
                    tol_gap_abs=5e-3, tol_gap_rel=5e-3, tol_feas=1e-5
                )
            else:
                result = prob.solve(solver=self.solver, verbose=False)
            self.sol_time = time.time() - t_start

            if prob.status in ['optimal', 'optimal_inaccurate']:
                H_val = H.value
                self.H_opt = H_val

                lambda_vals = np.array([lv.value[0] if lv.value is not None else 0.0 for lv in lambda_vars])
                mu_vals = np.array([mv.value[0] if mv.value is not None else 0.0 for mv in mu_vars])
                self.dual_vars = {'lambda': lambda_vals, 'mu': mu_vals}

                trans_vol = self.compute_translation_volume(H_val)
                rot_vol = self.compute_rotation_volume(H_val)

                return {
                    'status': prob.status,
                    'H': H_val,
                    'translation_volume': float(trans_vol),
                    'rotation_volume': float(rot_vol),
                    'solve_time': float(self.sol_time),
                    'dual_vars': self.dual_vars,
                    'objective_value': result,
                }
            else:
                return {
                    'status': prob.status,
                    'H': None,
                    'error': prob.status,
                    'solve_time': time.time() - t_start,
                }
        except Exception as e:
            return {
                'status': 'error',
                'error': str(e),
                'solve_time': time.time() - t_start,
            }

    def compute_translation_volume(self, H: np.ndarray) -> float:
        """Translation ellipsoid volume: (4π/3) * log(det(H_t))."""
        P_t = np.zeros((3, 12))
        P_t[:, 9:12] = np.eye(3)
        H_inv = np.linalg.inv(H + 1e-8 * np.eye(12))
        H_t_proj = P_t @ H_inv @ P_t.T
        H_t = np.linalg.inv(H_t_proj + 1e-8 * np.eye(3))
        det_H_t = max(np.linalg.det(H_t), 1e-10)
        return (4 * np.pi / 3) * np.log(det_H_t)

    def compute_rotation_volume(self, H: np.ndarray) -> float:
        """Rotation ellipsoid volume: (4π/3) * θ_1 * θ_2 * θ_3 (degrees)."""
        P_r = np.zeros((9, 12))
        P_r[:, 0:9] = np.eye(9)
        H_inv = np.linalg.inv(H + 1e-8 * np.eye(12))
        H_r_proj = P_r @ H_inv @ P_r.T
        H_r = np.linalg.inv(H_r_proj + 1e-8 * np.eye(9))
        H_r_inv = np.linalg.inv(H_r + 1e-8 * np.eye(9))
        eigvals = np.linalg.eigvalsh(H_r_inv)
        eigvals = np.maximum(eigvals, 1e-10)
        axes = np.arctan(2 * np.sqrt(eigvals)) * 180.0 / np.pi
        axes = np.clip(axes, 0, 90)
        return (4 * np.pi / 3) * np.prod(axes)

    def is_pose_inside_ellipsoid(self, H, R, t, R_bar, t_bar, tol=1e-4):
        """Check if a pose is inside the ellipsoid."""
        delta_r = (R - R_bar).flatten()
        delta_t = t - t_bar
        delta_x = np.concatenate([delta_r, delta_t])
        return delta_x @ H @ delta_x <= 1.0 + tol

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
        """Build 13x13 constraint matrices for the pose uncertainty set.

        All matrices use homogenized x = [1, vec(R)^T, t^T]^T ∈ ℝ^13.
        x indices: 1=1, 2-4=r1, 5-7=r2, 8-10=r3, 11-13=t.

        Inequality: x^T A_i x >= 0
        Equality: x^T Q_j x = 0
        """
        N = keypoints_3d.shape[0]

        A_list = []
        Q_list = []

        # ===== Equality constraint matrices Q_j for SO(3) =====
        # 12 quadratic equality constraints: 6 orthogonality (r_i^T r_j = δ_ij),
        # 6 cross-product (r1 x r2 = r3, etc.). Each expressed as x^T Q x = 0
        # using the homogenized form Q ∈ ℝ^13×13.

        def make_Q_equality(entries_H, d=0.0, c=None):
            """Make a 13x13 symmetric Q matrix from quadratic entries + constant + optional linear term.

            entries_H: list of (i, j, v) tuples (1-indexed in the 12-vector).
            Q[0, 0] = d, Q[1+i, 1+j] = Q[j+1, i+1] = v for each (i, j, v) in entries_H.
            c: optional 12-vector of linear coefficients c[k] (0-indexed in 12-vector).
               Linear term adds 2 * c[k] * v[k] via Q[0, k+1] = Q[k+1, 0] = c[k].
            """
            Q = np.zeros((13, 13))
            Q[0, 0] = d  # constant term
            for i, j, v in entries_H:
                Q[i, j] = v
                if i != j:
                    Q[j, i] = v
            if c is not None:
                for k in range(12):
                    if c[k] != 0:
                        Q[0, k+1] = c[k]
                        Q[k+1, 0] = c[k]
            return Q

        def make_Q_H_only(entries):
            """Q matrix with only the H block (d=0, no linear term)."""
            return make_Q_equality(entries, d=0.0, c=np.zeros(12))

        # Orthonormal: r_i^T r_i = 1  =>  x^T Q_i x = r_i^T r_i - 1 = 0
        Q_list.append(make_Q_equality([(1,1,1),(2,2,1),(3,3,1)], d=-1.0))  # Q1
        Q_list.append(make_Q_equality([(4,4,1),(5,5,1),(6,6,1)], d=-1.0))  # Q2
        Q_list.append(make_Q_equality([(7,7,1),(8,8,1),(9,9,1)], d=-1.0))  # Q3
        # Orthogonal: r1^T r2 = 0, r1^T r3 = 0, r2^T r3 = 0
        Q_list.append(make_Q_equality([(1,4,1),(2,5,1),(3,6,1)]))  # Q4
        Q_list.append(make_Q_equality([(1,7,1),(2,8,1),(3,9,1)]))  # Q5
        Q_list.append(make_Q_equality([(4,7,1),(5,8,1),(6,9,1)]))  # Q6
        # Cross-product: r1 x r2 = r3
        # r1_y*r2_z - r1_z*r2_y - r3_x = 0  => v1*v5 - v2*v4 - v6 = 0
        # H[1,5]=0.5, H[2,4]=-0.5, c[6]=-0.5
        Q_list.append(make_Q_equality([(2,6,0.5),(3,5,-0.5)], d=0.0,
            c=np.array([0,0,0,0,0,0,-0.5,0,0,0,0,0])))  # Q7
        # r1_z*r2_x - r1_x*r2_z - r3_y = 0  => v2*v3 - v0*v5 - v7 = 0
        # H[2,3]=0.5, H[0,5]=-0.5, c[7]=-0.5
        Q_list.append(make_Q_equality([(3,4,0.5),(1,6,-0.5)], d=0.0,
            c=np.array([0,0,0,0,0,0,0,-0.5,0,0,0,0])))  # Q8
        # r1_x*r2_y - r1_y*r2_x - r3_z = 0  => v0*v4 - v1*v3 - v8 = 0
        # H[0,4]=0.5, H[1,3]=-0.5, c[8]=-0.5
        Q_list.append(make_Q_equality([(1,5,0.5),(2,4,-0.5)], d=0.0,
            c=np.array([0,0,0,0,0,0,0,0,-0.5,0,0,0])))  # Q9
        # Cross-product: r2 x r3 = r1
        # r2_y*r3_z - r2_z*r3_y - r1_x = 0  => v4*v8 - v5*v7 - v0 = 0
        # H[4,8]=0.5, H[5,7]=-0.5, c[0]=-0.5
        Q_list.append(make_Q_equality([(5,9,0.5),(6,8,-0.5)], d=0.0,
            c=np.array([-0.5,0,0,0,0,0,0,0,0,0,0,0])))  # Q10
        # r2_z*r3_x - r2_x*r3_z - r1_y = 0  => v5*v6 - v3*v8 - v1 = 0
        # H[5,6]=0.5, H[3,8]=-0.5, c[1]=-0.5
        Q_list.append(make_Q_equality([(6,7,0.5),(4,9,-0.5)], d=0.0,
            c=np.array([0,-0.5,0,0,0,0,0,0,0,0,0,0])))  # Q11
        # r2_x*r3_y - r2_y*r3_x - r1_z = 0  => v3*v7 - v4*v6 - v2 = 0
        # H[3,7]=0.5, H[4,6]=-0.5, c[2]=-0.5
        Q_list.append(make_Q_equality([(4,8,0.5),(5,7,-0.5)], d=0.0,
            c=np.array([0,0,-0.5,0,0,0,0,0,0,0,0,0])))  # Q12
        # Cross-product: r3 x r1 = r2
        # r3_y*r1_z - r3_z*r1_y - r2_x = 0  => v7*v2 - v8*v1 - v3 = 0
        # H[7,2]=0.5, H[8,1]=-0.5, c[3]=-0.5
        Q_list.append(make_Q_equality([(8,3,0.5),(9,2,-0.5)], d=0.0,
            c=np.array([0,0,0,-0.5,0,0,0,0,0,0,0,0])))  # Q13
        # r3_z*r1_x - r3_x*r1_z - r2_y = 0  => v8*v0 - v6*v2 - v4 = 0
        # H[8,0]=0.5, H[6,2]=-0.5, c[4]=-0.5
        Q_list.append(make_Q_equality([(9,1,0.5),(7,3,-0.5)], d=0.0,
            c=np.array([0,0,0,0,-0.5,0,0,0,0,0,0,0])))  # Q14
        # r3_x*r1_y - r3_y*r1_x - r2_z = 0  => v6*v1 - v7*v0 - v5 = 0
        # H[6,1]=0.5, H[7,0]=-0.5, c[5]=-0.5
        Q_list.append(make_Q_equality([(7,2,0.5),(8,1,-0.5)], d=0.0,
            c=np.array([0,0,0,0,0,-0.5,0,0,0,0,0,0])))  # Q15

        assert len(Q_list) == 15

        # ===== Inequality constraint matrices A_i =====
        e1 = np.zeros(13); e1[0] = 1.0
        e3 = np.array([0.0, 0.0, 1.0])

        def make_rank2(c1, c2):
            """Rank-2 quadratic form: x^T A x >= 0 via (c1^T v) * (c2^T v) >= 0.

            c1, c2 are 12-vectors (non-homogenized variables).
            A = outer([0;c1], [0;c2]) + outer([0;c2], [0;c1]) all divided by 2.
            Then x = [1; v] gives x^T A x = c1^T v * c2^T v.
            """
            v1 = np.concatenate([[0.0], c1])  # homogenized length 13
            v2 = np.concatenate([[0.0], c2])
            A = 0.5 * (np.outer(v1, v2) + np.outer(v2, v1))
            return A

        def make_linear_homogenized(c):
            """Linear constraint c^T v >= 0 as rank-2 quadratic form.

            Encodes (c^T v) * 1 >= 0. Uses c2 = [1, 0, ..., 0] (v[0] = r1_x).
            At x = [1; v]: x^T A x = c^T v * v[0]. For x_bar with v_bar[0] != 0,
            this gives non-trivial values. At GT boundary, c^T v = depth >= 0.
            """
            one_vec = np.zeros(12)
            one_vec[0] = 1.0  # v[0] = r1_x (non-zero at any rotation)
            return make_rank2(c, one_vec)

        for i in range(N):
            b_i = keypoints_3d[i]
            y_u, y_v = keypoints_2d_det[i]
            r_i = keypoint_radii[i]

            # ---- Chirality: depth >= 0  =>  r3 · b_i + t_z >= 0 ----
            c_chir = np.zeros(12)
            c_chir[6:9] = b_i   # r3 · b_i
            c_chir[11] = 1.0     # t_z
            A_list.append(make_linear_homogenized(c_chir))

            # ---- Backprojection: |k_j^T(Rb+t) - y_j| <= r_i * depth ----
            # From paper: (k_j - y_j + r_i*e3)^T(Rb+t) >= 0
            # Decompose: k_j - y_j = K[j,:] - y_j*e3^T
            # k_j - y_j + r_i*e3 = K[j,:] + (r_i - y_j)*e3^T
            # Full quadratic form H_bp = sum over j of:
            #   (iy3_j * kr_bK)^T * (iy3_j * kr_bK)
            # where iy3_j = I - (r_i - y_j) * e3*e3^T
            # kr_bK = kron(b_i, K)  (3, 9) in Python

            kr_bK = np.kron(b_i, K)  # (3, 9)
            e3T_K = e3 @ K          # (1, 3): K[2, :]

            H_bp = np.zeros((12, 12))
            for j in range(2):
                y_j = y_u if j == 0 else y_v
                offset = r_i - y_j  # (r_i - y_u) or (r_i - y_v)
                iy3 = np.eye(3) - offset * np.outer(e3, e3)

                # iy3 * kr_bK  -> (3, 9)
                iy3_kr = iy3 @ kr_bK

                # Compute e3^T * kr_bK with offset factored in
                # e3^T * (I - offset*e3*e3^T) = e3^T - offset*0 = e3^T
                e3T_kr = e3 @ kr_bK  # (1, 9)

                # H[1:9, 1:9] rotation block
                H_rr = iy3_kr.T @ iy3_kr

                # H[10:12, 10:12] translation block
                H_tt = iy3.T @ iy3

                # H[1:9, 10:12] and H[10:12, 1:9] cross block
                H_cross = iy3_kr.T @ iy3

                # Assemble into H_bp
                H_bp[0:9, 0:9] += H_rr
                H_bp[9:12, 9:12] += H_tt
                H_bp[0:9, 9:12] += H_cross
                H_bp[9:12, 0:9] += H_cross.T

            # Assemble 13x13 matrix
            H_full = np.zeros((13, 13))
            H_full[1:13, 1:13] = H_bp
            A_list.append(H_full)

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
        """Solve the SLUE optimization problem.

        SDP formulation (from MIT-SPARK/PoseUncertaintySets):
            M = -W + sum_i lambda_i * A_i + sum_j eta_j * Q_j >> 0
        where W is the Schur complement matrix fixed by H:
            W = [[x_bar^T H x_bar - 1, -H @ x_bar],
                 [-(H @ x_bar)^T,       H     ]]
        and M >> 0 (positive semidefinite) enforces:
            W << sum_i lambda_i * A_i + sum_j eta_j * Q_j
        By S-Lemma: equivalent to the ellipsoid containing all feasible poses.
        """
        import time
        t_start = time.time()

        A_list, Q_list = self.build_constraint_matrices(
            keypoints_3d, keypoints_2d_det, keypoint_radii, K, R_bar, t_bar
        )

        N_ineq = len(A_list)
        N_eq = len(Q_list)

        # H is 12×12 PSD (joint rotation+translation ellipsoid matrix)
        H = cp.Variable((12, 12), PSD=True)

        # Dual variables
        lambda_vars = [cp.Variable(1, nonneg=True) for _ in range(N_ineq)]
        mu_vars = [cp.Variable(1) for _ in range(N_eq)]

        r_bar = R_bar.flatten()
        x_bar = np.concatenate([r_bar, t_bar])  # ℝ^12

        # Build W = Schur complement matrix encoding the ellipsoid
        # W = [[x_bar^T H x_bar - 1, -x_bar^T H],
        #      [-H x_bar,              H     ]]
        # This encodes: (δ - δ_bar)^T H (δ - δ_bar) >= 1 as x^T W x >= 0
        W_00 = x_bar.T @ H @ x_bar - 1.0  # scalar
        W_01 = cp.reshape(-(H @ x_bar).T, (1, 12))  # (1, 12)
        W_10 = cp.reshape(-(H @ x_bar), (12, 1))    # (12, 1)
        W_11 = H                                      # (12, 12)

        W = cp.bmat([
            [cp.reshape(W_00, (1, 1)), W_01],
            [W_10,                     W_11]
        ])

        # Build M = -W + sum_i lambda_i * A_i + sum_j mu_j * Q_j >> 0
        expr_matrix = [[-W[ii, jj] for jj in range(13)] for ii in range(13)]
        for ii in range(13):
            for jj in range(13):
                for k in range(N_ineq):
                    lam = lambda_vars[k]
                    A_k = A_list[k]
                    if A_k[ii, jj] != 0:
                        expr_matrix[ii][jj] = expr_matrix[ii][jj] + lam * A_k[ii, jj]
                for k in range(N_eq):
                    mu = mu_vars[k]
                    Q_k = Q_list[k]
                    if Q_k[ii, jj] != 0:
                        expr_matrix[ii][jj] = expr_matrix[ii][jj] + mu * Q_k[ii, jj]

        M = cp.bmat(expr_matrix)
        constraints = [M >> 0]

        objective = cp.Maximize(cp.log_det(H + 1e-8 * np.eye(12)))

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

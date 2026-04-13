"""
Spherical Baseline for SLUE Pose Estimation.

Implements a naive spherical bound (instead of ellipsoidal) for 6D object
pose uncertainty from keypoint detections with bounded noise.

The spherical baseline fixes the uncertainty ellipsoid shape to H = λ*I
(a sphere in the 12-dimensional pose space) and optimizes for the scalar
radius λ. This is less flexible than SLUE's full ellipsoid but serves
as a comparison baseline.

By fixing H = λ*I, the optimization becomes:
    max  λ  subject to  M(λ) >> 0
where M(λ) uses the same constraint matrices as SLUE.
"""

import numpy as np
import cvxpy as cp
from typing import Tuple, Optional, List
import time as time_module


class SphericalBaseline:
    """
    Compute spherical pose uncertainty bounds.

    Uses the same constraint structure as SLUE but restricts the ellipsoid
    to be spherical: H = λ * I_12. Maximizes λ to find the smallest sphere
    containing all feasible poses.
    """

    def __init__(self, solver: str = 'CLARABEL'):
        self.solver = solver
        self.lam_opt = None
        self.dual_vars = None
        self.sol_time = None

    def build_constraint_matrices(
        self,
        keypoints_3d: np.ndarray,
        keypoints_2d_det: np.ndarray,
        keypoint_radii: np.ndarray,
        K: np.ndarray,
        R_bar: np.ndarray,
        t_bar: np.ndarray,
    ) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """
        Build 13x13 constraint matrices (identical to SLUE).

        All matrices use homogenized x = [1, vec(R)^T, t^T]^T ∈ ℝ^13.
        Inequality: x^T A_i x >= 0
        Equality: x^T Q_j x = 0
        """
        N = keypoints_3d.shape[0]
        A_list = []
        Q_list = []

        def make_Q_equality(entries_H, d=0.0, c=None):
            """Make a 13x13 symmetric Q matrix from quadratic entries + constant + optional linear term."""
            Q = np.zeros((13, 13))
            Q[0, 0] = d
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
            return make_Q_equality(entries, d=0.0, c=np.zeros(12))

        # Orthonormal: r_i^T r_i = 1
        Q_list.append(make_Q_equality([(1,1,1),(2,2,1),(3,3,1)], d=-1.0))
        Q_list.append(make_Q_equality([(4,4,1),(5,5,1),(6,6,1)], d=-1.0))
        Q_list.append(make_Q_equality([(7,7,1),(8,8,1),(9,9,1)], d=-1.0))
        # Orthogonal: r1^T r2 = 0, r1^T r3 = 0, r2^T r3 = 0
        Q_list.append(make_Q_equality([(1,4,1),(2,5,1),(3,6,1)]))
        Q_list.append(make_Q_equality([(1,7,1),(2,8,1),(3,9,1)]))
        Q_list.append(make_Q_equality([(4,7,1),(5,8,1),(6,9,1)]))
        # Cross-product: r1 x r2 = r3
        Q_list.append(make_Q_equality([(2,6,0.5),(3,5,-0.5)], d=0.0,
            c=np.array([0,0,0,0,0,0,-0.5,0,0,0,0,0])))
        Q_list.append(make_Q_equality([(3,4,0.5),(1,6,-0.5)], d=0.0,
            c=np.array([0,0,0,0,0,0,0,-0.5,0,0,0,0])))
        Q_list.append(make_Q_equality([(1,5,0.5),(2,4,-0.5)], d=0.0,
            c=np.array([0,0,0,0,0,0,0,0,-0.5,0,0,0])))
        # Cross-product: r2 x r3 = r1
        Q_list.append(make_Q_equality([(5,9,0.5),(6,8,-0.5)], d=0.0,
            c=np.array([-0.5,0,0,0,0,0,0,0,0,0,0,0])))
        Q_list.append(make_Q_equality([(6,7,0.5),(4,9,-0.5)], d=0.0,
            c=np.array([0,-0.5,0,0,0,0,0,0,0,0,0,0])))
        Q_list.append(make_Q_equality([(4,8,0.5),(5,7,-0.5)], d=0.0,
            c=np.array([0,0,-0.5,0,0,0,0,0,0,0,0,0])))
        # Cross-product: r3 x r1 = r2
        Q_list.append(make_Q_equality([(8,3,0.5),(9,2,-0.5)], d=0.0,
            c=np.array([0,0,0,-0.5,0,0,0,0,0,0,0,0])))
        Q_list.append(make_Q_equality([(9,1,0.5),(7,3,-0.5)], d=0.0,
            c=np.array([0,0,0,0,-0.5,0,0,0,0,0,0,0])))
        Q_list.append(make_Q_equality([(7,2,0.5),(8,1,-0.5)], d=0.0,
            c=np.array([0,0,0,0,0,-0.5,0,0,0,0,0,0])))

        assert len(Q_list) == 15

        e1 = np.zeros(13); e1[0] = 1.0
        e3 = np.array([0.0, 0.0, 1.0])

        def make_rank2(c1, c2):
            v1 = np.concatenate([[0.0], c1])
            v2 = np.concatenate([[0.0], c2])
            A = 0.5 * (np.outer(v1, v2) + np.outer(v2, v1))
            return A

        def make_linear_homogenized(c):
            one_vec = np.zeros(12)
            one_vec[0] = 1.0
            return make_rank2(c, one_vec)

        for i in range(N):
            b_i = keypoints_3d[i]
            y_u, y_v = keypoints_2d_det[i]
            r_i = keypoint_radii[i]

            # Chirality: depth >= 0
            c_chir = np.zeros(12)
            c_chir[6:9] = b_i
            c_chir[11] = 1.0
            A_list.append(make_linear_homogenized(c_chir))

            # Backprojection constraints
            kr_bK = np.kron(b_i, K)
            e3T_K = e3 @ K

            H_bp = np.zeros((12, 12))
            for j in range(2):
                y_j = y_u if j == 0 else y_v
                offset = r_i - y_j
                iy3 = np.eye(3) - offset * np.outer(e3, e3)
                iy3_kr = iy3 @ kr_bK
                e3T_kr = e3 @ kr_bK
                H_rr = iy3_kr.T @ iy3_kr
                H_tt = iy3.T @ iy3
                H_cross = iy3_kr.T @ iy3
                H_bp[0:9, 0:9] += H_rr
                H_bp[9:12, 9:12] += H_tt
                H_bp[0:9, 9:12] += H_cross
                H_bp[9:12, 0:9] += H_cross.T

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
        """
        Solve the spherical baseline optimization.

        Maximizes λ subject to the same constraints as SLUE, but with
        H = λ * I_12 (spherical ellipsoid). The volume of the resulting
        sphere is (4π/3) * (1/λ)^(3/2) in the pose parameter space.

        Args:
            keypoints_3d: (N, 3) 3D model keypoints
            keypoints_2d_det: (N, 2) 2D image detections
            keypoint_radii: (N,) uncertainty radii for each keypoint
            K: (3, 3) camera intrinsics
            R_bar: (3, 3) estimated rotation (center of sphere)
            t_bar: (3,) estimated translation (center of sphere)

        Returns:
            Dictionary with status, lambda value, sphere radius, volumes, and timing.
        """
        t_start = time_module.time.time()

        A_list, Q_list = self.build_constraint_matrices(
            keypoints_3d, keypoints_2d_det, keypoint_radii, K, R_bar, t_bar
        )

        N_ineq = len(A_list)
        N_eq = len(Q_list)

        # Scalar lambda: the sphere radius parameter
        # H = lambda * I_12  =>  ellipsoid: delta^T H delta >= 1
        # => delta^T delta >= 1/lambda  =>  sphere of radius sqrt(1/lambda)
        lam = cp.Variable(1, nonneg=True)

        r_bar = R_bar.flatten()
        x_bar = np.concatenate([r_bar, t_bar])

        # Build W with H = lambda * I
        # W_00 = x_bar^T (lambda*I) x_bar - 1 = lambda * ||x_bar||^2 - 1
        # W_01 = -lambda * x_bar^T
        # W_11 = lambda * I_12
        x_bar_norm_sq = float(np.dot(x_bar, x_bar))

        W_00 = lam * x_bar_norm_sq - 1.0
        W_01 = cp.reshape(-lam * x_bar, (1, 12))
        W_10 = cp.reshape(-lam * x_bar, (12, 1))
        W_11 = lam * np.eye(12)

        W = cp.bmat([
            [cp.reshape(W_00, (1, 1)), W_01],
            [W_10,                     W_11]
        ])

        # Build M = -W + sum_i lambda_i * A_i + sum_j mu_j * Q_j >> 0
        expr_matrix = [[-W[ii, jj] for jj in range(13)] for ii in range(13)]
        for ii in range(13):
            for jj in range(13):
                for k in range(N_ineq):
                    A_k = A_list[k]
                    if A_k[ii, jj] != 0:
                        # Use a fresh scalar variable for each coefficient
                        expr_matrix[ii][jj] = expr_matrix[ii][jj] + A_k[ii, jj]
                for k in range(N_eq):
                    Q_k = Q_list[k]
                    if Q_k[ii, jj] != 0:
                        expr_matrix[ii][jj] = expr_matrix[ii][jj] + Q_k[ii, jj]

        M = cp.bmat(expr_matrix)
        constraints = [M >> 0]

        # Maximize lambda (minimize -lambda = minimize log(1/lambda))
        # Since H = lambda * I, maximizing det(H) = lambda^12 is equivalent
        # But for a sphere, we want the tightest bound: maximize lambda
        # Equivalent to minimizing log(1/lambda)
        objective = cp.Maximize(lam)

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
            self.sol_time = time_module.time.time() - t_start

            if prob.status in ['optimal', 'optimal_inaccurate']:
                lam_val = float(lam.value[0]) if lam.value is not None else 0.0
                self.lam_opt = lam_val

                # Sphere radius: the ellipsoid constraint is delta^T H delta >= 1
                # with H = lambda * I. In the axis-angle representation,
                # sphere radius maps to translation and rotation deviations.
                # Here, radius_r = sqrt(1/lambda) for the normalized space.
                sphere_radius = np.sqrt(1.0 / max(lam_val, 1e-10))

                # Volume of the 12D sphere: V = (pi^6 * r^12) / 6! = pi^6 * r^12 / 720
                # But for practical comparison, we report the translation and rotation
                # marginal volumes separately (same as SLUE).
                trans_vol = self.compute_translation_volume(lam_val)
                rot_vol = self.compute_rotation_volume(lam_val)

                return {
                    'status': prob.status,
                    'lambda': lam_val,
                    'sphere_radius': sphere_radius,
                    'translation_volume': float(trans_vol),
                    'rotation_volume': float(rot_vol),
                    'solve_time': float(self.sol_time),
                    'objective_value': result,
                }
            else:
                return {
                    'status': prob.status,
                    'lambda': None,
                    'sphere_radius': None,
                    'translation_volume': None,
                    'rotation_volume': None,
                    'solve_time': time_module.time.time() - t_start,
                    'error': prob.status,
                }
        except Exception as e:
            return {
                'status': 'error',
                'error': str(e),
                'lambda': None,
                'sphere_radius': None,
                'translation_volume': None,
                'rotation_volume': None,
                'solve_time': time_module.time.time() - t_start,
            }

    def compute_translation_volume(self, lam: float) -> float:
        """
        Translation sphere volume: marginal projection of H = λ*I.

        With H = λ*I, the translation marginal H_t = λ*I_3.
        det(H_t) = λ^3.
        Volume = (4π/3) * log(det(H_t)) = (4π/3) * 3*log(λ) = 4π*log(λ).
        """
        if lam <= 0:
            return float('inf')
        det_H_t = lam ** 3
        return (4.0 * np.pi / 3.0) * np.log(max(det_H_t, 1e-10))

    def compute_rotation_volume(self, lam: float) -> float:
        """
        Rotation sphere volume: marginal projection of H = λ*I.

        With H = λ*I, the rotation marginal H_r = λ*I_9.
        Eigenvalues of H_r_inv = I_9 / λ.
        eig(H_r_inv) = [λ, λ, λ, ... (9 times)].
        theta_i = arctan(2*sqrt(λ)) * 180/pi.
        Volume = (4π/3) * theta^3.
        """
        if lam <= 0:
            return float('inf')
        # With spherical H, all rotation axes have same eigenvalue
        axis_val = np.arctan(2.0 * np.sqrt(lam)) * 180.0 / np.pi
        axis_val = min(axis_val, 90.0)
        return (4.0 * np.pi / 3.0) * (axis_val ** 3)

    def is_pose_inside_sphere(
        self,
        lam: float,
        R: np.ndarray,
        t: np.ndarray,
        R_bar: np.ndarray,
        t_bar: np.ndarray,
        tol: float = 1e-4,
    ) -> bool:
        """
        Check if a pose is inside the sphere.

        The sphere constraint: (δ - x_bar)^T (λ*I) (δ - x_bar) <= 1
        => λ * ||δ - x_bar||^2 <= 1
        => ||δ - x_bar||^2 <= 1/λ
        """
        delta_r = (R - R_bar).flatten()
        delta_t = t - t_bar
        delta_x = np.concatenate([delta_r, delta_t])
        sphere_value = lam * np.dot(delta_x, delta_x)
        return sphere_value <= 1.0 + tol

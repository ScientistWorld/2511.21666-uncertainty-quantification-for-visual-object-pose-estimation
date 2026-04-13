"""
Synthetic data generator for SLUE validation.

Generates synthetic 6D pose estimation problems with known ground truth,
simulating keypoint detections with bounded noise. This lets us validate
that SLUE's uncertainty bounds contain the ground truth with the
claimed probability.
"""

import numpy as np
from typing import Tuple, Optional
import pickle
import time as time_module


def generate_cube_keypoints(size: float = 0.1) -> np.ndarray:
    """Generate 3D keypoints for a cube (8 corners)."""
    s = size / 2
    corners = []
    for x in [-s, s]:
        for y in [-s, s]:
            for z in [-s, s]:
                corners.append([x, y, z])
    return np.array(corners)


def estimate_pose_pnp(
    keypoints_3d: np.ndarray,
    keypoints_2d: np.ndarray,
    K: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Estimate 6D pose (R, t) from 3D-2D point correspondences using PnP.

    Tries OpenCV's cv2.solvePnP with RANSAC first. Falls back to a
    RANSAC + DLT + refinement pipeline if OpenCV is unavailable.

    Args:
        keypoints_3d: (N, 3) 3D model keypoints
        keypoints_2d: (N, 2) 2D image detections
        K: (3, 3) camera intrinsics

    Returns:
        R_est: (3, 3) estimated rotation matrix (orthogonalized)
        t_est: (3,) estimated translation vector
    """
    try:
        import cv2
        has_cv2 = True
    except ImportError:
        has_cv2 = False

    if has_cv2:
        try:
            # Use RANSAC-based PnP for robustness to outliers
            _, rvec, tvec, inliers = cv2.solvePnPRansac(
                keypoints_3d.astype(np.float64),
                keypoints_2d.astype(np.float64),
                K.astype(np.float64),
                distCoeffs=None,
                flags=cv2.SOLVEPNP_ITERATIVE,
                useExtrinsicGuess=False,
                ransacReprojThreshold=10.0,
                iterationsCount=100,
            )
            # Convert rotation vector to rotation matrix
            R_cv, _ = cv2.Rodrigues(rvec)
            return R_cv.astype(np.float64), tvec.flatten().astype(np.float64)
        except Exception:
            pass

    # Fallback: RANSAC + DLT + Gauss-Newton refinement
    return _ransac_dlt_pnp(keypoints_3d, keypoints_2d, K)


def _ransac_dlt_pnp(
    keypoints_3d: np.ndarray,
    keypoints_2d: np.ndarray,
    K: np.ndarray,
    n_iterations: int = 50,
    inlier_threshold: float = 10.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    RANSAC-based PnP using DLT with Gauss-Newton refinement.

    Pipeline:
    1. RANSAC: randomly sample minimal sets, compute pose via DLT
    2. Select best pose by counting inliers
    3. Refine with Gauss-Newton iterative optimization

    This is equivalent to OpenCV's SOLVEPNP_ITERATIVE without RANSAC.
    """
    N = keypoints_3d.shape[0]
    K_inv = np.linalg.inv(K)

    best_pose = None
    best_inlier_count = 0
    best_total_error = float('inf')

    # Precompute normalized 2D points
    pts_2d_norm = np.zeros((N, 3))
    for i in range(N):
        pts_2d_norm[i] = K_inv @ np.append(keypoints_2d[i], 1.0)

    def solve_dlt(indices):
        """Solve PnP using DLT on a subset of points."""
        n = len(indices)
        A = np.zeros((2 * n, 12))

        for row_idx, i in enumerate(indices):
            x = pts_2d_norm[i, 0]
            y = pts_2d_norm[i, 1]
            X, Y, Z = keypoints_3d[i]

            # Constraint 1: (x*P_31 - P_11)*X + (x*P_32 - P_12)*Y + ... = 0
            A[2*row_idx, 0:4] = [-X * x, -Y * x, -Z * x, -1.0]
            A[2*row_idx, 4:8] = [X, Y, Z, 1.0]
            A[2*row_idx, 8:12] = [-x * X, -x * Y, -x * Z, -x]

            # Constraint 2
            A[2*row_idx+1, 0:4] = [-X * y, -Y * y, -Z * y, -1.0]
            A[2*row_idx+1, 4:8] = [-y * X, -y * Y, -y * Z, -y]
            A[2*row_idx+1, 8:12] = [X, Y, Z, 1.0]

        _, _, Vh = np.linalg.svd(A)
        p = Vh[-1]
        return p.reshape(3, 4)

    def compute_errors(R, t):
        """Compute reprojection errors for all points."""
        errors = np.zeros(N)
        for i in range(N):
            p_cam = R @ keypoints_3d[i] + t
            depth = max(p_cam[2], 1e-6)
            proj = np.array([
                K[0, 0] * p_cam[0] / depth + K[0, 2],
                K[1, 1] * p_cam[1] / depth + K[1, 2],
            ])
            errors[i] = np.linalg.norm(proj - keypoints_2d[i])
        return errors

    def make_proper_rotation(R):
        """SVD orthogonalization with reflection fix."""
        U, _, Vh = np.linalg.svd(R)
        R_o = U @ Vh
        if np.linalg.det(R_o) < 0:
            U[:, -1] *= -1
            R_o = U @ Vh
        return R_o

    def rotation_to_axis_angle(R):
        """Convert rotation matrix to axis-angle."""
        cos_angle = (np.trace(R) - 1) / 2
        cos_angle = np.clip(cos_angle, -1, 1)
        angle = np.arccos(cos_angle)
        if abs(angle) < 1e-8:
            return np.zeros(3), 0.0
        axis = np.array([
            R[2, 1] - R[1, 2],
            R[0, 2] - R[2, 0],
            R[1, 0] - R[0, 1],
        ])
        axis = axis / (2 * np.sin(angle) + 1e-10)
        return axis, angle

    def axis_angle_to_rotation(axis, angle):
        """Convert axis-angle to rotation matrix."""
        if angle < 1e-10:
            return np.eye(3)
        axis = axis / np.linalg.norm(axis)
        K_mat = np.array([
            [0, -axis[2], axis[1]],
            [axis[2], 0, -axis[0]],
            [-axis[1], axis[0], 0],
        ])
        return np.eye(3) + np.sin(angle) * K_mat + (1 - np.cos(angle)) * (K_mat @ K_mat)

    def refine_pose(R_init, t_init, max_iter=20, tol=1e-6):
        """Gauss-Newton refinement of pose estimate."""
        R = R_init.copy()
        t = t_init.copy()

        axis, angle = rotation_to_axis_angle(R)
        params = np.concatenate([axis * angle, t])  # 6 parameters

        for iteration in range(max_iter):
            J = np.zeros((2 * N, 6))
            residuals = np.zeros(2 * N)

            for i in range(N):
                p = keypoints_3d[i]
                p_cam = R @ p + t
                depth = max(p_cam[2], 1e-6)
                fx = K[0, 0]
                fy = K[1, 1]
                cx = K[0, 2]
                cy = K[1, 2]

                u = fx * p_cam[0] / depth + cx
                v = fy * p_cam[1] / depth + cy

                residuals[2*i] = u - keypoints_2d[i, 0]
                residuals[2*i+1] = v - keypoints_2d[i, 1]

                # Jacobian of reprojection w.r.t. [axis, angle] and [tx, ty, tz]
                du_dRx = fx / depth * p[0]
                du_dRy = fx / depth * p[1]
                du_dRz = fx / depth * p[2]
                dv_dRx = fy / depth * p[0]
                dv_dRy = fy / depth * p[1]
                dv_dRz = fy / depth * p[2]

                J[2*i, :3] = [du_dRx, du_dRy, du_dRz]
                J[2*i, 3:6] = [fx/depth, 0, -fx*p_cam[0]/(depth**2)]
                J[2*i+1, :3] = [dv_dRx, dv_dRy, dv_dRz]
                J[2*i+1, 3:6] = [0, fy/depth, -fy*p_cam[1]/(depth**2)]

            # Solve normal equations
            delta = np.linalg.lstsq(J, residuals, rcond=None)[0]

            # Update
            axis_update = delta[:3]
            angle_update = np.linalg.norm(axis_update)
            if angle_update > 1e-10:
                axis_unit = axis_update / angle_update
                R_delta = axis_angle_to_rotation(axis_unit, angle_update)
                R = R_delta @ R

            t = t + delta[3:6]
            params = params + delta

            if np.linalg.norm(delta) < tol:
                break

        return make_proper_rotation(R), t

    # RANSAC loop
    min_samples = 4
    for it in range(n_iterations):
        # Randomly sample 4 points
        indices = np.random.choice(N, size=min_samples, replace=False)

        try:
            P_raw = solve_dlt(indices)
            M = K_inv @ P_raw
            R_raw = M[:, :3]
            t_raw = M[:, 3]

            # Scale
            scale = np.power(np.abs(np.linalg.det(R_raw)), 1.0/3.0)
            if scale < 1e-10:
                scale = 1.0
            R_dlt = R_raw / scale
            t_dlt = t_raw / scale

            # Orthogonalize
            R_dlt = make_proper_rotation(R_dlt)

            # Refine with Gauss-Newton
            R_ref, t_ref = refine_pose(R_dlt, t_dlt, max_iter=10)

            # Count inliers
            errors = compute_errors(R_ref, t_ref)
            inliers = errors < inlier_threshold
            n_inliers = np.sum(inliers)

            total_error = np.sum(errors**2)

            if n_inliers > best_inlier_count or \
               (n_inliers == best_inlier_count and total_error < best_total_error):
                best_inlier_count = n_inliers
                best_total_error = total_error
                best_pose = (R_ref, t_ref)

        except (np.linalg.LinAlgError, FloatingPointError):
            continue

    if best_pose is None:
        # Fallback: use centroid alignment
        mean_3d = np.mean(keypoints_3d, axis=0)
        mean_2d = np.mean(keypoints_2d, axis=0)
        mean_2d_norm = K_inv @ np.append(mean_2d, 1.0)
        depth_est = 1.0 / (mean_2d_norm[2] + 1e-10) if abs(mean_2d_norm[2]) > 1e-10 else 1.0
        t_fallback = depth_est * mean_2d_norm
        R_fallback = np.eye(3)
        best_pose = (R_fallback, t_fallback)

    R_final, t_final = best_pose

    # Final refinement using all points
    R_final, t_final = refine_pose(R_final, t_final, max_iter=30)

    return R_final.astype(np.float64), t_final.flatten().astype(np.float64)


def project_keypoint(
    b_3d: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    K: np.ndarray,
) -> np.ndarray:
    """Project a 3D point to 2D pixel coordinates using perspective projection."""
    p_cam = R @ b_3d + t
    if p_cam[2] <= 0:
        raise ValueError("Point is behind camera")
    u = K[0, 0] * p_cam[0] / p_cam[2] + K[0, 2]
    v = K[1, 1] * p_cam[1] / p_cam[2] + K[1, 2]
    return np.array([u, v])


def generate_synthetic_problem(
    keypoints_3d: np.ndarray,
    R_gt: np.ndarray,
    t_gt: np.ndarray,
    K: np.ndarray,
    noise_std: float = 2.0,
    alpha: float = 0.1,
    n_calibration: int = 100,
) -> dict:
    """
    Generate a synthetic problem with ground truth pose and keypoint detections.

    Args:
        keypoints_3d: (N, 3) 3D model keypoints
        R_gt: (3, 3) ground truth rotation
        t_gt: (3,) ground truth translation
        K: (3, 3) camera intrinsics
        noise_std: Standard deviation of Gaussian noise on keypoint detections
        alpha: Confidence level for uncertainty bounds
        n_calibration: Number of calibration images for conformal prediction

    Returns:
        Dictionary with problem data and ground truth
    """
    N = keypoints_3d.shape[0]

    # Project ground truth keypoints
    keypoints_2d_gt = np.array([
        project_keypoint(keypoints_3d[i], R_gt, t_gt, K)
        for i in range(N)
    ])

    # Simulate calibration data for conformal prediction
    # For synthetic data, we know the ground truth, so we can compute
    # exact conformity scores
    calibration_scores = []
    for _ in range(n_calibration):
        # Add noise to detections
        noise = np.random.normal(0, noise_std, (N, 2))
        detections_cal = keypoints_2d_gt + noise

        # Compute conformity scores (confidence-weighted distance)
        scores = np.linalg.norm(noise, ord=2, axis=1)  # L2 distance
        calibration_scores.append(scores)

    calibration_scores = np.array(calibration_scores)  # (n_cal, N)

    # Compute quantile-based uncertainty radii for each keypoint
    # For split conformal prediction with joint coverage across N keypoints:
    # Use Bonferroni correction to ensure (1-alpha) joint coverage
    # Per-keypoint coverage: 1 - alpha/N
    # Quantile: (1 - alpha/N) * (n+1)/n
    n = n_calibration
    quantile_level = (1 - alpha / N) * (n + 1) / n
    quantile_level = min(quantile_level, 1.0)

    keypoint_radii = np.array([
        np.quantile(calibration_scores[:, i], quantile_level)
        for i in range(N)
    ])

    # Add noise for the test detection
    noise = np.random.normal(0, noise_std, (N, 2))
    keypoints_2d_det = keypoints_2d_gt + noise

    # Compute pose estimate from noisy keypoint detections using PnP.
    # This ensures the pose estimate (R_bar, t_bar) is consistent with
    # the keypoint detections and satisfies the backprojection constraints
    # in P∞. Using a perturbed ground truth caused the estimate to violate
    # these constraints, resulting in 0% GT coverage.
    R_bar, t_bar = estimate_pose_pnp(
        keypoints_3d, keypoints_2d_det, K
    )

    return {
        'keypoints_3d': keypoints_3d,
        'keypoints_2d_det': keypoints_2d_det,
        'keypoints_2d_gt': keypoints_2d_gt,
        'keypoint_radii': keypoint_radii,
        'K': K,
        'R_gt': R_gt,
        't_gt': t_gt,
        'R_bar': R_bar,
        't_bar': t_bar,
        'noise_std': noise_std,
        'alpha': alpha,
    }


def generate_standard_camera(fx: float = 600.0, cx: float = 320.0, fy: float = 600.0, cy: float = 240.0) -> np.ndarray:
    """Generate a standard camera intrinsics matrix."""
    return np.array([
        [fx, 0, cx],
        [0, fy, cy],
        [0, 0, 1]
    ])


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


def create_dataset(n_problems: int = 100, noise_std: float = 2.0, alpha: float = 0.1, seed: int = 42) -> list:
    """
    Create a dataset of synthetic pose estimation problems.
    """
    np.random.seed(seed)

    # Standard camera
    K = generate_standard_camera()

    # Cube keypoints
    keypoints_3d = generate_cube_keypoints(size=0.15)

    problems = []
    for i in range(n_problems):
        # Random ground truth pose
        t_gt = np.array([
            np.random.uniform(-0.1, 0.1),
            np.random.uniform(-0.1, 0.1),
            np.random.uniform(0.8, 1.5)
        ])

        roll = np.random.uniform(-0.3, 0.3)
        pitch = np.random.uniform(-0.3, 0.3)
        yaw = np.random.uniform(-0.5, 0.5)
        R_gt = rotation_from_euler(roll, pitch, yaw)

        problem = generate_synthetic_problem(
            keypoints_3d, R_gt, t_gt, K, noise_std=noise_std, alpha=alpha
        )
        problems.append(problem)

    return problems


def validate_coverage(problems: list, slue_solver, n_test: int = 1000) -> dict:
    """
    Validate that SLUE ellipsoids contain the ground truth pose
    with approximately the claimed probability.
    """
    covered = 0
    total = len(problems)

    for problem in problems:
        # Run SLUE
        result = slue_solver.solve(
            problem['keypoints_3d'],
            problem['keypoints_2d_det'],
            problem['keypoint_radii'],
            problem['K'],
            problem['R_bar'],
            problem['t_bar'],
        )

        if result['status'] not in ['optimal', 'optimal_inaccurate']:
            continue

        H = result['H']

        # Check if ground truth is inside the ellipsoid
        # Compute: [vec(R_gt - R_bar); t_gt - t_bar]^T * H * [vec(R_gt - R_bar); t_gt - t_bar]
        r_gt = problem['R_gt'].flatten()
        r_bar = problem['R_bar'].flatten()
        delta_r = r_gt - r_bar
        delta_t = problem['t_gt'] - problem['t_bar']
        delta_x = np.concatenate([delta_r, delta_t])

        ellipsoid_value = delta_x @ H @ delta_x

        if ellipsoid_value <= 1.0 + 1e-4:  # 1e-4 tolerance
            covered += 1

    coverage = covered / total * 100.0
    return {
        'covered': covered,
        'total': total,
        'coverage_pct': coverage,
    }


if __name__ == '__main__':
    # Quick test
    print("Generating synthetic dataset...")
    problems = create_dataset(n_problems=10, noise_std=2.0, alpha=0.1)
    print(f"Generated {len(problems)} problems")

    # Test SLUE on one problem
    from slue import SLUE

    solver = SLUE(kappa=0, solver='SCS')
    result = solver.solve(
        problems[0]['keypoints_3d'],
        problems[0]['keypoints_2d_det'],
        problems[0]['keypoint_radii'],
        problems[0]['K'],
        problems[0]['R_bar'],
        problems[0]['t_bar'],
    )

    print(f"Status: {result.get('status', 'unknown')}")
    if result.get('H') is not None:
        print(f"Translation volume: {result['translation_volume']:.4f}")
        print(f"Rotation volume: {result['rotation_volume']:.4f}")
        print(f"Solve time: {result['solve_time']:.4f}s")
    else:
        print(f"Error: {result.get('error', 'unknown')}")

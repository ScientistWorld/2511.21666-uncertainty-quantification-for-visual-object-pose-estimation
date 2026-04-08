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


def generate_cube_keypoints(size: float = 0.1) -> np.ndarray:
    """Generate 3D keypoints for a cube (8 corners)."""
    s = size / 2
    corners = []
    for x in [-s, s]:
        for y in [-s, s]:
            for z in [-s, s]:
                corners.append([x, y, z])
    return np.array(corners)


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

    # Perturb the pose estimate (the "center" of the ellipsoid)
    # This simulates imperfect pose estimation
    angle_noise = 0.05  # radians
    axis_noise = np.random.randn(3)
    axis_noise = axis_noise / np.linalg.norm(axis_noise)
    theta = angle_noise * np.random.rand()
    K_axis = np.array([
        [0, -axis_noise[2], axis_noise[1]],
        [axis_noise[2], 0, -axis_noise[0]],
        [-axis_noise[1], axis_noise[0], 0]
    ])
    R_noise = np.eye(3) + np.sin(theta) * K_axis + (1 - np.cos(theta)) * (K_axis @ K_axis)

    t_noise = np.random.randn(3) * 0.02
    R_bar = R_noise @ R_gt
    t_bar = t_gt + t_noise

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

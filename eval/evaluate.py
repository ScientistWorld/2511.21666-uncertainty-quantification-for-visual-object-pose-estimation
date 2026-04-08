"""SLUE evaluation module.

Method-agnostic evaluation for the SLUE (S-Lemma Uncertainty Ellipsoid) pose
estimation method. Takes a solver instance and problem dicts.
"""

import numpy as np
import time
from typing import Any


def compute_pose_coverage(
    H: np.ndarray,
    R_gt: np.ndarray,
    t_gt: np.ndarray,
    R_bar: np.ndarray,
    t_bar: np.ndarray,
) -> float:
    """Compute ellipsoid value for a ground truth pose.

    The ellipsoid check is:
        (vec(R_gt - R_bar)^T, (t_gt - t_bar)^T) @ H @
        (vec(R_gt - R_bar)^T, (t_gt - t_bar)^T)^T <= 1

    Uses the full 12x12 H matrix from SLUE where the first 9 elements
    are vec(R) and the last 3 are t.

    Parameters
    ----------
    H : ndarray of shape (12, 12) or (6, 6)
        The SLUE uncertainty ellipsoid matrix.
    R_gt : ndarray of shape (3, 3)
        Ground truth rotation matrix.
    t_gt : ndarray of shape (3,)
        Ground truth translation vector.
    R_bar : ndarray of shape (3, 3)
        Estimated rotation matrix (center of ellipsoid).
    t_bar : ndarray of shape (3,)
        Estimated translation vector (center of ellipsoid).

    Returns
    -------
    float
        Ellipsoid value. Returns 1.0 if inside, value > 1.0 if outside.
    """
    delta_r = (R_gt - R_bar).flatten()
    delta_t = t_gt - t_bar
    delta_x = np.concatenate([delta_r, delta_t])
    return float(delta_x @ H @ delta_x)


def compute_translation_volume(H: np.ndarray) -> float:
    """Compute translational uncertainty ellipsoid volume from 12x12 H.

    Returns (4*pi/3) * log(det(H_t)) where H_t is the 3x3 translation
    marginalization via the Schur complement of the 12x12 ellipsoid matrix.

    H is indexed as: [0:9] = rotation (vec(R)), [9:12] = translation.

    Parameters
    ----------
    H : ndarray of shape (12, 12)
        The SLUE uncertainty ellipsoid matrix.

    Returns
    -------
    float
        Volume of the translational ellipsoid (log-det scale).
    """
    P_t = np.zeros((3, 12))
    P_t[:, 9:12] = np.eye(3)
    H_inv = np.linalg.inv(H + 1e-8 * np.eye(12))
    H_t_proj = P_t @ H_inv @ P_t.T
    H_t = np.linalg.inv(H_t_proj + 1e-8 * np.eye(3))
    det = max(np.linalg.det(H_t), 1e-10)
    return (4.0 * np.pi / 3.0) * np.log(det)


def compute_rotation_volume(H: np.ndarray) -> float:
    """Compute angular uncertainty ellipsoid volume in degrees from 12x12 H.

    Returns (4*pi/3) * theta_1 * theta_2 * theta_3 (in degrees^3) where
    the theta_i are axis-angle deviations. From the paper's Eq. 17:
    theta_i = arctan(2*sqrt(lambda_i)) * 180/pi, clamped to [0, 90] degrees.

    Parameters
    ----------
    H : ndarray of shape (12, 12)
        The SLUE uncertainty ellipsoid matrix.

    Returns
    -------
    float
        Volume of the angular ellipsoid in deg^3.
    """
    P_r = np.zeros((9, 12))
    P_r[:, 0:9] = np.eye(9)
    H_inv = np.linalg.inv(H + 1e-8 * np.eye(12))
    H_r_proj = P_r @ H_inv @ P_r.T
    H_r = np.linalg.inv(H_r_proj + 1e-8 * np.eye(9))
    H_r_inv = np.linalg.inv(H_r + 1e-8 * np.eye(9))
    eigvals = np.linalg.eigvalsh(H_r_inv)
    eigvals = np.maximum(eigvals, 1e-10)
    axes = np.arctan(2.0 * np.sqrt(eigvals)) * 180.0 / np.pi
    axes = np.clip(axes, 0, 90)
    return (4.0 * np.pi / 3.0) * np.prod(axes)


def run_evaluation(problems: list, solver) -> dict:
    """Run evaluation on a list of problems.

    Parameters
    ----------
    problems : list of dict
        Each dict should contain keys:
            - keypoints_3d : ndarray (N, 3)
            - keypoints_2d_det : ndarray (N, 2)
            - keypoint_radii : ndarray (N,)
            - K : ndarray (3, 3)
            - R_bar : ndarray (3, 3)
            - t_bar : ndarray (3,)
            - R_gt : ndarray (3, 3)
            - t_gt : ndarray (3,)
    solver : callable with a .solve() method
        The SLUE solver (or compatible interface).

    Returns
    -------
    dict
        Dictionary containing coverage, volume, and timing metrics.
    """
    coverage_flags = []
    trans_vols = []
    rot_vols = []
    solve_times_s = []
    ellipsoid_values = []

    for i, problem in enumerate(problems):
        start = time.perf_counter()
        result = solver.solve(
            problem["keypoints_3d"],
            problem["keypoints_2d_det"],
            problem["keypoint_radii"],
            problem["K"],
            problem["R_bar"],
            problem["t_bar"],
        )
        elapsed = time.perf_counter() - start
        solve_times_s.append(elapsed)

        H = result["H"]
        ell_val = compute_pose_coverage(
            H,
            problem["R_gt"],
            problem["t_gt"],
            problem["R_bar"],
            problem["t_bar"],
        )
        ellipsoid_values.append(ell_val)
        coverage_flags.append(ell_val <= 1.0)

        t_vol = compute_translation_volume(H)
        trans_vols.append(t_vol)

        r_vol = compute_rotation_volume(H)
        rot_vols.append(r_vol)

    coverage_rate = float(np.mean(coverage_flags))
    mean_trans_vol = float(np.nanmean(trans_vols))
    mean_rot_vol = float(np.nanmean(rot_vols))
    mean_solve_time = float(np.mean(solve_times_s))
    mean_ell_val = float(np.mean(ellipsoid_values))

    return {
        "coverage_rate": coverage_rate,
        "mean_trans_vol": mean_trans_vol,
        "mean_rot_vol": mean_rot_vol,
        "solve_times": solve_times_s,
        "mean_solve_time": mean_solve_time,
        "mean_ellipsoid_value": mean_ell_val,
        "individual_coverage": coverage_flags,
        "individual_trans_vol": trans_vols,
        "individual_rot_vol": rot_vols,
        "individual_ellipsoid_values": ellipsoid_values,
    }

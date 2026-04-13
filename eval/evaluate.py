"""
SLUE evaluation module.

Method-agnostic evaluation for the SLUE (S-Lemma Uncertainty Ellipsoid) pose
estimation method. Handles both SLUE (ellipsoidal) and Spherical baseline.
"""

import numpy as np
import time as time_module
from typing import Any, Optional


def compute_pose_coverage_from_H(
    H: np.ndarray,
    R_gt: np.ndarray,
    t_gt: np.ndarray,
    R_bar: np.ndarray,
    t_bar: np.ndarray,
) -> float:
    """Compute ellipsoid value for a ground truth pose (SLUE version)."""
    delta_r = (R_gt - R_bar).flatten()
    delta_t = t_gt - t_bar
    delta_x = np.concatenate([delta_r, delta_t])
    return float(delta_x @ H @ delta_x)


def compute_pose_coverage_from_lambda(
    lam: float,
    R_gt: np.ndarray,
    t_gt: np.ndarray,
    R_bar: np.ndarray,
    t_bar: np.ndarray,
) -> float:
    """Compute sphere value for a ground truth pose (spherical baseline version).

    The sphere constraint: (delta - x_bar)^T (lambda*I) (delta - x_bar) <= 1
    => lambda * ||delta - x_bar||^2 <= 1
    """
    delta_r = (R_gt - R_bar).flatten()
    delta_t = t_gt - t_bar
    delta_x = np.concatenate([delta_r, delta_t])
    return float(lam * np.dot(delta_x, delta_x))


def compute_translation_volume_from_H(H: np.ndarray) -> float:
    """Compute translational uncertainty ellipsoid volume from 12x12 H.

    Returns (4*pi/3) * log(det(H_t)) where H_t is the 3x3 translation
    marginalization via the Schur complement of the 12x12 ellipsoid matrix.
    """
    P_t = np.zeros((3, 12))
    P_t[:, 9:12] = np.eye(3)
    H_inv = np.linalg.inv(H + 1e-8 * np.eye(12))
    H_t_proj = P_t @ H_inv @ P_t.T
    H_t = np.linalg.inv(H_t_proj + 1e-8 * np.eye(3))
    det = max(np.linalg.det(H_t), 1e-10)
    return (4.0 * np.pi / 3.0) * np.log(det)


def compute_translation_volume_from_lambda(lam: float) -> float:
    """Compute translational uncertainty sphere volume for spherical baseline.

    With H = lambda*I, the translation marginal H_t = lambda*I_3.
    det(H_t) = lambda^3.
    Volume = (4*pi/3) * log(det(H_t)) = 4*pi*log(lambda).
    """
    if lam <= 0:
        return float('inf')
    det_H_t = lam ** 3
    return (4.0 * np.pi / 3.0) * np.log(max(det_H_t, 1e-10))


def compute_rotation_volume_from_H(H: np.ndarray) -> float:
    """Compute angular uncertainty ellipsoid volume in degrees from 12x12 H."""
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


def compute_rotation_volume_from_lambda(lam: float) -> float:
    """Compute angular uncertainty sphere volume for spherical baseline.

    With H = lambda*I, the rotation marginal H_r = lambda*I_9.
    All rotation axes have same eigenvalue.
    theta = arctan(2*sqrt(lambda)) * 180/pi.
    Volume = (4*pi/3) * theta^3.
    """
    if lam <= 0:
        return float('inf')
    axis_val = np.arctan(2.0 * np.sqrt(lam)) * 180.0 / np.pi
    axis_val = min(axis_val, 90.0)
    return (4.0 * np.pi / 3.0) * (axis_val ** 3)


def run_evaluation(problems: list, solver, solver_type: str = 'slue') -> dict:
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
        The SLUE solver or SphericalBaseline.
    solver_type : str
        'slue' for ellipsoidal (returns H), 'spherical' for baseline (returns lambda).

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
        start = time_module.perf_counter()
        result = solver.solve(
            problem["keypoints_3d"],
            problem["keypoints_2d_det"],
            problem["keypoint_radii"],
            problem["K"],
            problem["R_bar"],
            problem["t_bar"],
        )
        elapsed = time_module.perf_counter() - start
        solve_times_s.append(elapsed)

        if solver_type == 'slue':
            H = result["H"]
            if H is None:
                trans_vols.append(np.nan)
                rot_vols.append(np.nan)
                ellipsoid_values.append(np.nan)
                coverage_flags.append(False)
                continue

            ell_val = compute_pose_coverage_from_H(
                H,
                problem["R_gt"],
                problem["t_gt"],
                problem["R_bar"],
                problem["t_bar"],
            )
            t_vol = compute_translation_volume_from_H(H)
            r_vol = compute_rotation_volume_from_H(H)

        elif solver_type == 'spherical':
            lam = result.get("lambda")
            if lam is None or lam <= 0:
                trans_vols.append(np.nan)
                rot_vols.append(np.nan)
                ellipsoid_values.append(np.nan)
                coverage_flags.append(False)
                continue

            ell_val = compute_pose_coverage_from_lambda(
                lam,
                problem["R_gt"],
                problem["t_gt"],
                problem["R_bar"],
                problem["t_bar"],
            )
            t_vol = compute_translation_volume_from_lambda(lam)
            r_vol = compute_rotation_volume_from_lambda(lam)

        ellipsoid_values.append(ell_val)
        coverage_flags.append(ell_val <= 1.0)

        trans_vols.append(t_vol)
        rot_vols.append(r_vol)

    valid_mask = ~np.isnan(trans_vols)
    n_valid = np.sum(valid_mask)

    coverage_rate = float(np.mean([cf for cf, tv in zip(coverage_flags, trans_vols) if not np.isnan(tv)])) if n_valid > 0 else 0.0
    mean_trans_vol = float(np.nanmean(trans_vols))
    mean_rot_vol = float(np.nanmean(rot_vols))
    mean_solve_time = float(np.mean([st for st, tv in zip(solve_times_s, trans_vols) if not np.isnan(tv)])) if n_valid > 0 else 0.0
    mean_ell_val = float(np.nanmean(ellipsoid_values))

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
        "n_valid": n_valid,
        "n_total": len(problems),
    }

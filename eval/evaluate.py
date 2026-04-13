"""
Method-agnostic evaluation for SLUE pose estimation.

This module provides:
1. Generic ellipsoid and sphere coverage tests
2. Translation and rotation volume computation
3. Unified evaluation pipeline that works with any solver returning H or lambda

The evaluation does NOT know about SLUE internals. It only expects solvers
to return either:
  - {'H': np.ndarray, 'status': str} for ellipsoidal methods
  - {'lambda': float, 'status': str} for spherical methods
"""

import numpy as np
from typing import Optional, Dict, Any, List, Tuple, Callable
import time as time_module


# ============================================================
# Pose space representation
# ============================================================

def stack_pose(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Stack rotation and translation into 12-dim deviation vector."""
    return np.concatenate([R.flatten(), t])


def compute_deviation_vector(
    R_a: np.ndarray, t_a: np.ndarray,
    R_b: np.ndarray, t_b: np.ndarray
) -> np.ndarray:
    """delta = vec(R_a - R_b, t_a - t_b). Shape (12,)."""
    return stack_pose(R_a - R_b, t_a - t_b)


# ============================================================
# Coverage: is ground truth inside the ellipsoid?
# ============================================================

def ellipsoid_coverage(
    H: np.ndarray,
    R_center: np.ndarray, t_center: np.ndarray,
    R_gt: np.ndarray, t_gt: np.ndarray,
    tol: float = 1e-4
) -> Tuple[bool, float]:
    """
    Check if ground truth is inside the ellipsoid defined by H.

    The ellipsoid constraint is:
        (delta)^T H (delta) <= 1
    where delta = [vec(R - R_center); t - t_center].
    """
    delta = compute_deviation_vector(R_center, t_center, R_gt, t_gt)
    val = float(delta @ H @ delta)
    return val <= 1.0 + tol, val


def sphere_coverage(
    lam: float,
    R_center: np.ndarray, t_center: np.ndarray,
    R_gt: np.ndarray, t_gt: np.ndarray,
    tol: float = 1e-4
) -> Tuple[bool, float]:
    """Check if ground truth is inside the sphere defined by lambda."""
    delta = compute_deviation_vector(R_center, t_center, R_gt, t_gt)
    val = float(lam * np.dot(delta, delta))
    return val <= 1.0 + tol, val


# ============================================================
# Volume computation
# ============================================================

def translation_ellipsoid_volume(H: np.ndarray) -> float:
    """
    Volume of the translation marginal ellipsoid.
    Marginals H_t by projecting H onto the translation subspace.
    Volume = (4*pi/3) * log(det(H_t))
    """
    P_t = np.zeros((3, 12))
    P_t[:, 9:12] = np.eye(3)

    H_inv = np.linalg.inv(H + 1e-8 * np.eye(12))
    H_t_proj = P_t @ H_inv @ P_t.T
    H_t = np.linalg.inv(H_t_proj + 1e-8 * np.eye(3))
    det_H_t = max(np.linalg.det(H_t), 1e-10)
    return (4.0 * np.pi / 3.0) * np.log(det_H_t)


def translation_sphere_volume(lam: float) -> float:
    """Volume of translation marginal sphere. lam > 0 required."""
    if lam <= 0:
        return float('inf')
    det_H_t = lam ** 3
    return (4.0 * np.pi / 3.0) * np.log(max(det_H_t, 1e-10))


def rotation_ellipsoid_volume(H: np.ndarray) -> float:
    """
    Volume of rotation marginal ellipsoid in angle space.
    Marginalizes H onto 9-dim rotation subspace, maps eigenvalues to angles.
    Volume = (4*pi/3) * theta_1 * theta_2 * theta_3 (degrees^3)
    """
    P_r = np.zeros((9, 12))
    P_r[:, 0:9] = np.eye(9)

    H_inv = np.linalg.inv(H + 1e-8 * np.eye(12))
    H_r_proj = P_r @ H_inv @ P_r.T
    H_r = np.linalg.inv(H_r_proj + 1e-8 * np.eye(9))
    H_r_inv = np.linalg.inv(H_r + 1e-8 * np.eye(9))

    eigvals = np.linalg.eigvalsh(H_r_inv)
    eigvals = np.maximum(eigvals, 1e-10)

    # Map to angular axes (arctan(2*sqrt(eig)) in degrees, clipped to 90)
    axes = np.arctan(2.0 * np.sqrt(eigvals)) * 180.0 / np.pi
    axes = np.clip(axes, 0.0, 90.0)

    return (4.0 * np.pi / 3.0) * np.prod(axes)


def rotation_sphere_volume(lam: float) -> float:
    """Volume of rotation marginal sphere (H = lam * I)."""
    if lam <= 0:
        return float('inf')
    axis_val = np.arctan(2.0 * np.sqrt(lam)) * 180.0 / np.pi
    axis_val = min(axis_val, 90.0)
    return (4.0 * np.pi / 3.0) * (axis_val ** 3)


# ============================================================
# Spherical baseline solver
# ============================================================

def SO3_constraint_matrices(n: int = 12) -> List[np.ndarray]:
    """Build SO(3) equality constraint matrices for rotation matrix parameterization."""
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
    Qs.append(make_Q([(2,2,1),(3,3,1),(4,4,1)], d_val=-1.0))
    Qs.append(make_Q([(5,5,1),(6,6,1),(7,7,1)], d_val=-1.0))
    Qs.append(make_Q([(8,8,1),(9,9,1),(10,10,1)], d_val=-1.0))
    Qs.append(make_Q([(2,5,1),(3,6,1),(4,7,1)]))
    Qs.append(make_Q([(2,8,1),(3,9,1),(4,10,1)]))
    Qs.append(make_Q([(5,8,1),(6,9,1),(7,10,1)]))
    Qs.append(make_Q([(2,7,0.5),(3,6,-0.5)], c_dict={8: -1.0}))
    Qs.append(make_Q([(3,5,0.5),(4,7,-0.5)], c_dict={9: -1.0}))
    Qs.append(make_Q([(2,6,-0.5),(4,5,0.5)], c_dict={10: -1.0}))
    Qs.append(make_Q([(6,10,0.5),(7,9,-0.5)], c_dict={2: -1.0}))
    Qs.append(make_Q([(7,8,0.5),(5,10,-0.5)], c_dict={3: -1.0}))
    Qs.append(make_Q([(5,9,0.5),(6,8,-0.5)], c_dict={4: -1.0}))
    Qs.append(make_Q([(9,4,0.5),(10,3,-0.5)], c_dict={5: -1.0}))
    Qs.append(make_Q([(10,2,0.5),(8,4,-0.5)], c_dict={6: -1.0}))
    Qs.append(make_Q([(8,3,0.5),(9,2,-0.5)], c_dict={7: -1.0}))
    return Qs


def spherical_baseline_solve(
    problem: dict,
    tbound: float = 100.0,
    silent: bool = True,
) -> dict:
    """
    Solve spherical bounding ellipsoid (baseline).
    Fixes H = lambda * I_12 and maximizes lambda.
    Uses the SAME constraint construction as SLUE for fair comparison.
    """
    try:
        import cvxpy as cp
    except ImportError:
        return {'status': 'error', 'error': 'cvxpy not available', 'lambda': None}

    y_homog = problem['y_homog']     # (3, N)
    r = problem['r']                 # (N,)
    b = problem['b']                 # (3, N)
    K = problem['K']                 # (3, 3)
    R_center = problem['R_center']   # (3, 3)
    t_center = problem['t_center']   # (3,)

    N = y_homog.shape[1]
    n = 12  # 9 for R + 3 for t
    m = n + 1

    e3 = np.array([0.0, 0.0, 1.0])

    A_mats = []

    # Chirality: -(e3^T R b_i + e3^T t) <= 0
    for i in range(N):
        bi = b[:, i]
        kr_bK = np.kron(bi.reshape(1, 3), K)  # (3, 9)
        c_vec = np.zeros(n)
        c_vec[:9] = e3 @ kr_bK  # (1, 9) -> (9,)
        c_vec[9:] = e3 @ K

        A = np.zeros((m, m))
        A[0, 1:10] = 0.5 * c_vec[:9]
        A[1:10, 0] = 0.5 * c_vec[:9]
        A[0, 10:13] = 0.5 * c_vec[9:]
        A[10:13, 0] = 0.5 * c_vec[9:]
        A_mats.append(A)

    # Translation bound
    A_tbound = np.zeros((m, m))
    for k in range(3):
        A_tbound[10+k, 10+k] = 0.5
    A_mats.append(A_tbound)

    # Backprojection (linf): 4 constraints per keypoint
    for i in range(N):
        yi = y_homog[:, i]
        ri = r[i]
        bi = b[:, i]

        iy3 = np.eye(3) - np.outer(yi, e3)  # (3, 3)
        kr_bK = np.kron(bi.reshape(1, 3), K)  # (3, 9)

        for j in range(2):
            ej = np.zeros(3)
            ej[j] = 1.0

            # From Julia reference: c_rot = ej'*iy3*kr_bK - ri*e3'*kr_bK (1x9)
            c_rot = ej @ iy3 @ kr_bK - ri * (e3 @ kr_bK)  # (9,)
            # c_trans = ej'*iy3*K - ri*e3'*K (1x3)
            c_trans = ej @ iy3 @ K - ri * (e3 @ K)  # (3,)

            for sign in [+1, -1]:
                c_vec = np.zeros(n)
                c_vec[:9] = sign * c_rot
                c_vec[9:] = sign * c_trans

                A = np.zeros((m, m))
                A[0, 1:10] = 0.5 * c_vec[:9]
                A[1:10, 0] = 0.5 * c_vec[:9]
                A[0, 10:13] = 0.5 * c_vec[9:]
                A[10:13, 0] = 0.5 * c_vec[9:]
                A_mats.append(A)

    Q_mats = SO3_constraint_matrices(n)

    x_bar = stack_pose(R_center, t_center)
    x_norm_sq = float(np.dot(x_bar, x_bar))

    lam_var = cp.Variable(1, nonneg=True)
    W_00 = lam_var * x_norm_sq - 1.0
    W_01 = cp.reshape(-lam_var * x_bar, (1, 12))
    W_11 = lam_var * np.eye(12)

    W_full = cp.bmat([
        [cp.reshape(W_00, (1, 1)), W_01],
        [cp.reshape(-lam_var * x_bar, (12, 1)), W_11]
    ])

    M = -W_full
    for A_mat in A_mats:
        M = M + A_mat
    for Q_mat in Q_mats:
        M = M + Q_mat

    constraints = [M >> 0]
    prob = cp.Problem(cp.Maximize(lam_var), constraints)

    t_start = time_module.perf_counter()
    if silent:
        prob.solve(solver='CLARABEL')
    else:
        prob.solve(solver='CLARABEL', verbose=True)
    solve_time = time_module.perf_counter() - t_start

    if prob.status in ['optimal', 'optimal_inaccurate']:
        lam_val = float(lam_var.value[0]) if lam_var.value is not None else 0.0
        return {'lambda': lam_val, 'status': prob.status, 'solve_time': solve_time}
    else:
        return {'lambda': None, 'status': prob.status, 'solve_time': solve_time}


# ============================================================
# SLUE ellipsoidal solver (calls method/slue_6d.py)
# ============================================================

def slue_ellipsoid_solve(
    problem: dict,
    tbound: float = 100.0,
    silent: bool = True,
) -> dict:
    """
    Call SLUE 6D method/slue_6d.py to compute ellipsoidal bound.
    This is the ONLY method-specific function in this otherwise method-agnostic module.
    Uses dynamic module loading to respect eval/method import separation.
    """
    import importlib.util
    import sys

    def load_module(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod

    try:
        mod = load_module('slue_6d', '/home/user/method/slue_6d.py')
        bounding_ellipse_R_wrapper = mod.bounding_ellipse_R_wrapper
    except Exception:
        return {'H': None, 'status': 'error', 'error': 'slue_6d not available'}

    center = stack_pose(problem['R_center'], problem['t_center'])
    y = problem['y_homog']
    r = problem['r']
    b = problem['b']
    K = problem['K']

    t_start = time_module.perf_counter()
    H, status = bounding_ellipse_R_wrapper(center, y, r, b, K, tbound=tbound, silent=silent)
    solve_time = time_module.perf_counter() - t_start

    return {'H': H, 'status': status, 'solve_time': solve_time}


# ============================================================
# Unified evaluation
# ============================================================

def run_evaluation(
    problems: List[dict],
    solver_fn: Callable[[dict], dict],
    solver_type: str = 'ellipsoid',
    compute_volumes: bool = True,
) -> dict:
    """
    Run evaluation on a list of problems with a given solver.
    """
    coverage_flags = []
    trans_vols = []
    rot_vols = []
    solve_times = []
    ellipsoid_values = []

    for i, problem in enumerate(problems):
        result = solver_fn(problem)
        status = result.get('status', 'unknown')

        if status not in ['optimal', 'optimal_inaccurate']:
            trans_vols.append(np.nan)
            rot_vols.append(np.nan)
            ellipsoid_values.append(np.nan)
            coverage_flags.append(False)
            solve_times.append(result.get('solve_time', np.nan))
            continue

        if solver_type == 'ellipsoid':
            H = result.get('H')
            if H is None:
                trans_vols.append(np.nan)
                rot_vols.append(np.nan)
                ellipsoid_values.append(np.nan)
                coverage_flags.append(False)
                solve_times.append(result.get('solve_time', np.nan))
                continue

            inside, ell_val = ellipsoid_coverage(
                H,
                problem['R_center'], problem['t_center'],
                problem['R_gt'], problem['t_gt'],
            )

            if compute_volumes:
                t_vol = translation_ellipsoid_volume(H)
                r_vol = rotation_ellipsoid_volume(H)
            else:
                t_vol = np.nan
                r_vol = np.nan

        elif solver_type == 'sphere':
            lam = result.get('lambda')
            if lam is None or lam <= 0:
                trans_vols.append(np.nan)
                rot_vols.append(np.nan)
                ellipsoid_values.append(np.nan)
                coverage_flags.append(False)
                solve_times.append(result.get('solve_time', np.nan))
                continue

            inside, ell_val = sphere_coverage(
                lam,
                problem['R_center'], problem['t_center'],
                problem['R_gt'], problem['t_gt'],
            )

            if compute_volumes:
                t_vol = translation_sphere_volume(lam)
                r_vol = rotation_sphere_volume(lam)
            else:
                t_vol = np.nan
                r_vol = np.nan

        ellipsoid_values.append(ell_val)
        coverage_flags.append(inside)
        trans_vols.append(t_vol)
        rot_vols.append(r_vol)
        solve_times.append(result.get('solve_time', np.nan))

    valid_mask = ~np.isnan(trans_vols)
    n_valid = int(np.sum(valid_mask))

    valid_coverage = [cf for cf, tv in zip(coverage_flags, trans_vols) if not np.isnan(tv)]
    valid_solve = [st for st, tv in zip(solve_times, trans_vols) if not np.isnan(tv)]

    coverage_rate = float(np.mean(valid_coverage)) if valid_coverage else 0.0
    mean_trans_vol = float(np.nanmean(trans_vols))
    mean_rot_vol = float(np.nanmean(rot_vols))
    mean_solve_time = float(np.mean(valid_solve)) if valid_solve else 0.0
    mean_ell_val = float(np.nanmean([v for v in ellipsoid_values if not np.isnan(v)]))

    return {
        'coverage_rate': coverage_rate,
        'mean_trans_vol': mean_trans_vol,
        'mean_rot_vol': mean_rot_vol,
        'mean_solve_time': mean_solve_time,
        'mean_ellipsoid_value': mean_ell_val,
        'individual_coverage': coverage_flags,
        'individual_trans_vol': trans_vols,
        'individual_rot_vol': rot_vols,
        'individual_ellipsoid_values': ellipsoid_values,
        'solve_times': solve_times,
        'n_valid': n_valid,
        'n_total': len(problems),
    }

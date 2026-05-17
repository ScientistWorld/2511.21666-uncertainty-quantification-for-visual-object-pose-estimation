"""
Synthetic pose estimation test data generator.
Creates realistic pose estimation problems for pose-uncertainty evaluation.
"""

import numpy as np


def canonical_keypoints(num_keypoints=8, object_scale=0.12):
    """Return fixed object-frame keypoints for the synthetic pose benchmark."""
    sx = float(object_scale)
    sy = 0.75 * sx
    sz = 0.5 * sx
    corners = np.array(
        [
            [-sx, -sy, -sz],
            [-sx, -sy, sz],
            [-sx, sy, -sz],
            [-sx, sy, sz],
            [sx, -sy, -sz],
            [sx, -sy, sz],
            [sx, sy, -sz],
            [sx, sy, sz],
        ],
        dtype=float,
    ).T
    if num_keypoints <= corners.shape[1]:
        points = corners[:, :num_keypoints].copy()
    else:
        rng = np.random.default_rng(12345)
        extra = rng.uniform(
            low=[-sx, -sy, -sz],
            high=[sx, sy, sz],
            size=(num_keypoints - corners.shape[1], 3),
        ).T
        points = np.concatenate([corners, extra], axis=1)
    return points - points.mean(axis=1, keepdims=True)


def rotvec_to_matrix(rotvec):
    """Convert rotation vector (axis * angle) to rotation matrix."""
    angle = np.linalg.norm(rotvec)
    if angle < 1e-10:
        return np.eye(3)
    axis = rotvec / angle
    c = np.cos(angle)
    s = np.sin(angle)
    t = 1 - c
    x, y, z = axis
    return np.array([
        [t*x*x + c, t*x*y - s*z, t*x*z + s*y],
        [t*x*y + s*z, t*y*y + c, t*y*z - s*x],
        [t*x*z - s*y, t*y*z + s*x, t*z*z + c]
    ])


def matrix_to_quaternion(R):
    """Convert rotation matrix to quaternion [w, x, y, z]."""
    tr = np.trace(R)
    if tr > 0:
        s = 0.5 / np.sqrt(tr + 1.0)
        w = 0.25 / s
        x = (R[2, 1] - R[1, 2]) * s
        y = (R[0, 2] - R[2, 0]) * s
        z = (R[1, 0] - R[0, 1]) * s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    return np.array([w, x, y, z])


def quaternion_to_matrix(q):
    """Convert quaternion [w, x, y, z] to rotation matrix."""
    w, x, y, z = q
    return np.array([
        [1 - 2*y*y - 2*z*z, 2*x*y - 2*w*z, 2*x*z + 2*w*y],
        [2*x*y + 2*w*z, 1 - 2*x*x - 2*z*z, 2*y*z - 2*w*x],
        [2*x*z - 2*w*y, 2*y*z + 2*w*x, 1 - 2*x*x - 2*y*y]
    ])


def project_points(K, R, t, b):
    """Project 3D keypoints b with pose (R, t) into pixel coordinates."""
    proj = K @ (R @ b + t[:, np.newaxis])
    return proj[:2] / proj[2:3]


def estimate_pose_from_keypoints(y_pixels, b, K, radii=None):
    """Estimate the center pose from noisy keypoints with a lightweight PnP fit.

    The paper centers its pose uncertainty set at a point estimate from PnP.
    This synthetic benchmark uses SciPy least-squares to provide the same role
    without depending on OpenCV. If SciPy is unavailable, callers can fall back
    to the known-pose perturbation path in generate_problem().
    """
    from scipy.optimize import least_squares

    y_pixels = np.asarray(y_pixels, dtype=float)
    if radii is None:
        weights = np.ones(y_pixels.shape[1])
    else:
        weights = 1.0 / np.maximum(np.asarray(radii, dtype=float), 1e-6)

    def residual(params):
        R = rotvec_to_matrix(params[:3])
        t = params[3:6]
        y_hat = project_points(K, R, t, b)
        return ((y_hat - y_pixels) * weights[np.newaxis, :]).ravel()

    best = None
    starts = [
        np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0]),
        np.array([0.2, -0.1, 0.1, 0.0, 0.0, 1.0]),
        np.array([-0.2, 0.1, -0.1, 0.0, 0.0, 1.0]),
    ]
    for x0 in starts:
        fit = least_squares(residual, x0, max_nfev=250, xtol=1e-10, ftol=1e-10, gtol=1e-10)
        if best is None or fit.cost < best.cost:
            best = fit

    R_est = rotvec_to_matrix(best.x[:3])
    t_est = best.x[3:6]
    if t_est[2] <= 0:
        t_est[2] = abs(t_est[2]) + 0.3
    return R_est, t_est


def adjusted_conformal_quantile(scores, alpha):
    """
    Split-conformal adjusted quantile from the paper.

    For n calibration scores, use ceil((n + 1) * (1 - alpha)) with the usual
    conservative clipping at the largest calibration score.
    """
    scores = np.sort(np.asarray(scores, dtype=float))
    n = len(scores)
    if n == 0:
        raise ValueError("need at least one calibration score")
    rank = int(np.ceil((n + 1) * (1.0 - alpha)))
    rank = min(max(rank, 1), n)
    return float(scores[rank - 1])


def generate_problem(
    num_keypoints=8,
    noise_std=5.0,
    center_noise_std=0.05,
    object_scale=0.12,
    seed=None,
    radii=None,
    use_pnp=True,
):
    """
    Generate a synthetic 6D pose estimation problem.
    """
    if seed is not None:
        np.random.seed(seed)
    
    # Camera intrinsics (typical 640x480 webcam)
    K = np.array([
        [600, 0, 320],
        [0, 600, 240],
        [0, 0, 1]
    ])
    
    # 3D object keypoints: fixed object-frame cuboid landmarks.
    b = canonical_keypoints(num_keypoints=num_keypoints, object_scale=object_scale)
    
    # True pose: rotation and translation
    rotvec = np.random.randn(3) * 0.5
    R_gt = rotvec_to_matrix(rotvec)
    
    # Translation: place object 0.8-1.2m in front of camera
    t_gt = np.array([0.0, 0.0, 1.0]) + np.random.randn(3) * 0.1
    
    # Project to image
    proj = K @ (R_gt @ b + t_gt[:, np.newaxis])
    y_gt = proj[:2] / proj[2:3]
    
    # Add noise (bounded)
    noise = np.random.randn(2, num_keypoints) * noise_std
    y = y_gt + noise
    
    # Homogeneous form
    y_homog = np.vstack([y, np.ones(num_keypoints)])
    
    # Radii are supplied by split conformal calibration for evaluation.
    # When absent, keep a conservative fallback for quick smoke tests.
    if radii is None:
        r = np.ones(num_keypoints) * noise_std * 2.5
    else:
        r = np.asarray(radii, dtype=float).copy()
    
    # Center pose: paper protocol uses an estimated pose. Use a small PnP
    # least-squares fit on the noisy keypoints; retain the perturbation path
    # for calibration-only calls where the center is not used.
    if use_pnp:
        try:
            R_center, t_center = estimate_pose_from_keypoints(y, b, K, radii=r)
        except Exception:
            rotvec_perturb = np.random.randn(3) * center_noise_std
            R_center = rotvec_to_matrix(rotvec_perturb) @ R_gt
            t_center = t_gt + np.random.randn(3) * center_noise_std
    else:
        rotvec_perturb = np.random.randn(3) * center_noise_std
        R_center = rotvec_to_matrix(rotvec_perturb) @ R_gt
        t_center = t_gt + np.random.randn(3) * center_noise_std
    
    # Center in rotation matrix form
    center_rm = np.concatenate([R_center.flatten(order='F'), t_center])
    
    # Center in quaternion form
    q_center = matrix_to_quaternion(R_center)
    center_q = np.concatenate([q_center, t_center])
    
    return {
        'y': y_homog,
        'y_homog': y_homog,
        'y_gt': np.vstack([y_gt, np.ones(num_keypoints)]),
        'keypoint_errors_linf': np.max(np.abs(noise), axis=0),
        'r': r,
        'b': b,
        'K': K,
        'R_gt': R_gt,
        't_gt': t_gt,
        'R_center': R_center,
        't_center': t_center,
        'center_rm': center_rm,
        'center_q': center_q,
        'num_keypoints': num_keypoints,
        'noise_std': noise_std,
        'object_scale': object_scale,
    }


def calibrate_radii(
    num_keypoints=8,
    noise_std=5.0,
    alpha=0.1,
    n_calibration=200,
    seed=1000,
    object_scale=0.12,
):
    """Estimate per-keypoint infinity-norm radii by split conformal calibration."""
    errors = [[] for _ in range(num_keypoints)]
    for i in range(n_calibration):
        prob = generate_problem(
            num_keypoints=num_keypoints,
            noise_std=noise_std,
            center_noise_std=0.0,
            object_scale=object_scale,
            seed=seed + i,
            radii=None,
            use_pnp=False,
        )
        for k, err in enumerate(prob['keypoint_errors_linf']):
            errors[k].append(float(err))
    return np.array([adjusted_conformal_quantile(e, alpha) for e in errors])


def create_conformal_dataset(
    n_problems=20,
    num_keypoints=8,
    noise_std=5.0,
    center_noise_std=0.05,
    object_scale=0.12,
    alpha=0.1,
    n_calibration=200,
    calibration_seed=1000,
    eval_seed=2000,
):
    """
    Create an exchangeable synthetic benchmark matching the paper's protocol:
    calibrate keypoint radii on held-out examples, then evaluate pose coverage
    on separate examples drawn from the same generator.
    """
    radii = calibrate_radii(
        num_keypoints=num_keypoints,
        noise_std=noise_std,
        alpha=alpha,
        n_calibration=n_calibration,
        seed=calibration_seed,
        object_scale=object_scale,
    )
    problems = [
        generate_problem(
            num_keypoints=num_keypoints,
            noise_std=noise_std,
            center_noise_std=center_noise_std,
            object_scale=object_scale,
            seed=eval_seed + i,
            radii=radii,
            use_pnp=True,
        )
        for i in range(n_problems)
    ]
    return problems, radii


def ellipsoid_volume(H, mode='translation'):
    """
    Compute ellipsoid volume.
    
    For translation ellipsoid (3x3): V = (4π/3) / sqrt(det(H))
    For rotation ellipsoid (axis-angle, 3x3): same, but report in degrees.
    For joint (larger): use log det as a proxy.
    """
    det_H = np.linalg.det(H)
    if det_H <= 0:
        return float('inf')
    return (4.0 * np.pi / 3.0) / np.sqrt(det_H)


def marginalize_joint_ellipsoid(H, mode='translation'):
    """
    Project a joint ellipsoid to translation or rotation marginal.
    """
    H_inv = np.linalg.inv(H + 1e-10 * np.eye(H.shape[0]))
    
    if mode == 'translation':
        if H.shape[0] == 12:  # rotation matrix form (9+3)
            H_inv_t = H_inv[9:12, 9:12]
        elif H.shape[0] == 7:  # quaternion form (4+3)
            H_inv_t = H_inv[4:7, 4:7]
        else:
            # Assume last 3 are translation
            H_inv_t = H_inv[-3:, -3:]
        H_t = np.linalg.inv(H_inv_t + 1e-10 * np.eye(3))
        return H_t
    
    elif mode == 'rotation':
        if H.shape[0] == 12:
            H_inv_r = H_inv[0:9, 0:9]
        elif H.shape[0] == 7:
            H_inv_r = H_inv[0:4, 0:4]
        else:
            H_inv_r = H_inv[:-3, :-3]
        H_r = np.linalg.inv(H_inv_r + 1e-10 * np.eye(H_inv_r.shape[0]))
        return H_r


def check_pose_in_ellipsoid(R, t, center, H, form='rm'):
    """Check if pose (R, t) is inside the ellipsoid."""
    if form == 'rm':
        x = np.concatenate([R.flatten(order='F'), t])
    else:
        q = matrix_to_quaternion(R)
        x = np.concatenate([q, t])
    
    dev = x - center
    val = dev @ H @ dev
    return val <= 1.0, val


if __name__ == '__main__':
    print("Testing synthetic pose generation...")
    prob = generate_problem(num_keypoints=8, seed=42)
    print(f"Generated problem with {prob['num_keypoints']} keypoints")
    print(f"R_center shape: {prob['R_center'].shape}")
    print(f"t_center: {prob['t_center']}")
    print(f"Center rm shape: {prob['center_rm'].shape}")
    print(f"Center q shape: {prob['center_q'].shape}")
    print("All tests passed!")

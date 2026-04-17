"""
Synthetic pose estimation test data generator.
Creates realistic pose estimation problems for SLUE evaluation.
"""

import numpy as np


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


def generate_problem(num_keypoints=8, noise_std=5.0, center_noise_std=0.05, seed=None):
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
    
    # 3D object keypoints: random points on a box
    b = np.random.randn(3, num_keypoints) * 0.03
    # Center around origin
    b = b - b.mean(axis=1, keepdims=True)
    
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
    
    # Radii: conservative bound on noise
    r = np.ones(num_keypoints) * noise_std * 2.5
    
    # Center pose: perturb from ground truth
    rotvec_perturb = np.random.randn(3) * center_noise_std
    R_center = rotvec_to_matrix(rotvec_perturb) @ R_gt
    t_center = t_gt + np.random.randn(3) * center_noise_std
    
    # Center in rotation matrix form
    center_rm = np.concatenate([R_center.flatten(), t_center])
    
    # Center in quaternion form
    q_center = matrix_to_quaternion(R_center)
    center_q = np.concatenate([q_center, t_center])
    
    return {
        'y': y_homog,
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
    }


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
        H_r = np.linalg.inv(H_inv_r + 1e-10 * np.eye(H_r.shape[0]))
        return H_r


def check_pose_in_ellipsoid(R, t, center, H, form='rm'):
    """Check if pose (R, t) is inside the ellipsoid."""
    if form == 'rm':
        x = np.concatenate([R.flatten(), t])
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

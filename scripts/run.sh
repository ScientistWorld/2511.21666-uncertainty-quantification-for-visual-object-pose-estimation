#!/bin/bash
# Job script for SLUE testing
set -e

cd /home/user

echo "=== Testing SLUE implementation ==="

# Run the test script
cd method
/usr/bin/python3 -c "
import sys
sys.path.insert(0, '/home/user/method')
import numpy as np
from slue import SLUE
from synthetic_data import generate_synthetic_problem, generate_cube_keypoints, generate_standard_camera, rotation_from_euler

# Test 1: Single problem
print('=== Test 1: Basic SLUE solve ===')
np.random.seed(42)
K = generate_standard_camera()
keypoints_3d = generate_cube_keypoints(size=0.15)
t_gt = np.array([0.0, 0.0, 1.0])
R_gt = rotation_from_euler(0.1, 0.1, 0.3)
problem = generate_synthetic_problem(keypoints_3d, R_gt, t_gt, K, noise_std=2.0, alpha=0.1, n_calibration=100)

solver = SLUE(kappa=0, solver='SCS')
result = solver.solve(
    problem['keypoints_3d'],
    problem['keypoints_2d_det'],
    problem['keypoint_radii'],
    problem['K'],
    problem['R_bar'],
    problem['t_bar'],
)
print(f'Status: {result.get(\"status\")}')
print(f'Translation volume: {result.get(\"translation_volume\", \"N/A\")}')
print(f'Rotation volume: {result.get(\"rotation_volume\", \"N/A\")}')
print(f'Solve time: {result.get(\"solve_time\", \"N/A\")}s')

if result.get('H') is not None:
    H = result['H']
    delta = np.concatenate([(problem['R_gt'] - problem['R_bar']).flatten(), problem['t_gt'] - problem['t_bar']])
    ell_val = float(delta @ H @ delta)
    print(f'Ellipsoid value for ground truth: {ell_val:.4f} (should be <= 1)')
    inside = solver.is_pose_inside_ellipsoid(H, problem['R_gt'], problem['t_gt'], problem['R_bar'], problem['t_bar'])
    print(f'Ground truth inside ellipsoid: {inside}')

# Test 2: Coverage test
print()
print('=== Test 2: Coverage Test (20 problems) ===')
inside_count = 0
trans_vols = []
for seed in range(20):
    np.random.seed(seed)
    K = generate_standard_camera()
    keypoints_3d = generate_cube_keypoints(size=0.15)
    t_gt = np.array([0.0, 0.0, 1.0])
    R_gt = rotation_from_euler(
        np.random.uniform(-0.2, 0.2), np.random.uniform(-0.2, 0.2), np.random.uniform(-0.2, 0.2)
    )
    problem = generate_synthetic_problem(keypoints_3d, R_gt, t_gt, K, noise_std=2.0, alpha=0.1, n_calibration=100)

    solver = SLUE(kappa=0, solver='SCS')
    result = solver.solve(
        problem['keypoints_3d'],
        problem['keypoints_2d_det'],
        problem['keypoint_radii'],
        problem['K'],
        problem['R_bar'],
        problem['t_bar'],
    )
    if result.get('H') is not None:
        H = result['H']
        inside = solver.is_pose_inside_ellipsoid(H, problem['R_gt'], problem['t_gt'], problem['R_bar'], problem['t_bar'])
        trans_vol = result.get('translation_volume', float('nan'))
        if inside:
            inside_count += 1
        if not np.isnan(trans_vol):
            trans_vols.append(trans_vol)
        print(f'  Problem {seed}: inside={inside}, trans_vol={trans_vol:.2f}')

print(f'Coverage: {inside_count}/20 = {inside_count/20*100:.1f}%')
print(f'Mean translation volume: {np.mean(trans_vols):.2f}')
" 2>&1

echo "=== Done ==="

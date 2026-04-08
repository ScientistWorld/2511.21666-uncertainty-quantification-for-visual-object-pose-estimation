#!/bin/bash
# Run SLUE method on synthetic dataset
set -e
cd /home/user
cd method
python3 -c "
import sys
sys.path.insert(0, '/home/user/pypackages')
sys.path.insert(0, '/home/user/cvxpy_packages')
sys.path.insert(0, '/home/user/method')
import numpy as np
from slue import SLUE
from synthetic_data import generate_synthetic_problem, generate_cube_keypoints, generate_standard_camera, rotation_from_euler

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
print(result)
" 2>&1

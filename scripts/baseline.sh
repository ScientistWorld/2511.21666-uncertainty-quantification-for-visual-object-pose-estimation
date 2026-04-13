#!/bin/bash
# Run the spherical baseline from the paper.
#
# The spherical baseline is a naive uncertainty bound that fixes the
# ellipsoid shape to H = lambda*I (a sphere) instead of optimizing
# for the ellipsoid shape like SLUE does. This demonstrates that
# SLUE's key contribution (optimizing for ellipsoid shape) produces
# tighter bounds.

set -e
cd /home/user

export PYTHONPATH="/home/user/pypackages:/home/user/pylibs:/home/user/method:/home/user:${PYTHONPATH:-}"

/usr/bin/python3.12 -c "
import sys
sys.path.insert(0, '/home/user/method')
sys.path.insert(0, '/home/user')

import numpy as np
from spherical_baseline import SphericalBaseline
from synthetic_data import create_dataset, generate_cube_keypoints, generate_standard_camera

np.random.seed(42)

K = generate_standard_camera()
keypoints_3d = generate_cube_keypoints(size=0.15)
problems = create_dataset(n_problems=5, noise_std=2.0, alpha=0.1)

solver = SphericalBaseline(solver='SCS')

print('Running Spherical Baseline on 5 test problems...')
for i, problem in enumerate(problems):
    result = solver.solve(
        problem['keypoints_3d'],
        problem['keypoints_2d_det'],
        problem['keypoint_radii'],
        problem['K'],
        problem['R_bar'],
        problem['t_bar'],
    )
    if result.get('lambda') is not None:
        print(f'  Problem {i}: lambda={result[\"lambda\"]:.6f}, '
              f'trans_vol={result[\"translation_volume\"]:.2f}, '
              f'rot_vol={result[\"rotation_volume\"]:.2f}, '
              f'time={result[\"solve_time\"]:.2f}s')
    else:
        print(f'  Problem {i}: FAILED ({result.get(\"status\", \"unknown\")})')
" 2>&1

echo "Baseline run complete."

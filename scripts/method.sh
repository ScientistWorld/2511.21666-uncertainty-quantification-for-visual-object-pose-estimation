#!/bin/bash
# Run the SLUE method on synthetic data
set -e
cd /home/user

export PYTHONPATH="/home/user/pypackages:/home/user/method:/home/user:${PYTHONPATH:-}"

python3 -c "
import sys
sys.path.insert(0, '/home/user/method')
sys.path.insert(0, '/home/user')

import numpy as np
from slue import SLUE
from synthetic_data import create_dataset, generate_cube_keypoints, generate_standard_camera

np.random.seed(42)

K = generate_standard_camera()
keypoints_3d = generate_cube_keypoints(size=0.15)
problems = create_dataset(n_problems=5, noise_std=2.0, alpha=0.1)

solver = SLUE(kappa=0, solver='SCS')

print('Running SLUE on 5 test problems...')
for i, problem in enumerate(problems):
    result = solver.solve(
        problem['keypoints_3d'],
        problem['keypoints_2d_det'],
        problem['keypoint_radii'],
        problem['K'],
        problem['R_bar'],
        problem['t_bar'],
    )
    if result.get('H') is not None:
        print(f'  Problem {i}: trans_vol={result[\"translation_volume\"]:.2f}, '
              f'rot_vol={result[\"rotation_volume\"]:.2f}, '
              f'time={result[\"solve_time\"]:.2f}s')
    else:
        print(f'  Problem {i}: FAILED ({result.get(\"status\", \"unknown\")})')
" 2>&1

echo "Method run complete."

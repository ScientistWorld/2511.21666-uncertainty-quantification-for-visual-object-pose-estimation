#!/bin/bash
# Evaluate SLUE implementation against reference numbers.
# Run from workspace root: bash scripts/evaluate.sh

set -e
cd /home/user

echo "=== SLUE Evaluation ==="

# Run evaluation using eval/evaluate.py
cd method
/usr/bin/python3 -c "
import sys
sys.path.insert(0, '/home/user')
sys.path.insert(0, '/home/user/method')
from eval.evaluate import run_evaluation
from slue import SLUE
from synthetic_data import create_dataset, generate_cube_keypoints, generate_standard_camera, rotation_from_euler
import numpy as np

np.random.seed(42)

# Generate test dataset
K = generate_standard_camera()
keypoints_3d = generate_cube_keypoints(size=0.15)
problems = []
for i in range(20):
    np.random.seed(i)
    t_gt = np.array([0.0, 0.0, 1.0])
    R_gt = rotation_from_euler(
        np.random.uniform(-0.2, 0.2), np.random.uniform(-0.2, 0.2), np.random.uniform(-0.2, 0.2)
    )
    from synthetic_data import generate_synthetic_problem
    problem = generate_synthetic_problem(keypoints_3d, R_gt, t_gt, K, noise_std=2.0, alpha=0.1, n_calibration=100)
    problems.append(problem)

solver = SLUE(kappa=0, solver='CLARABEL')
results = run_evaluation(problems, solver)

print(f'Coverage rate: {results[\"coverage_rate\"]:.1%}')
print(f'Mean translation volume: {results[\"mean_trans_vol\"]:.2f}')
print(f'Mean rotation volume: {results[\"mean_rot_vol\"]:.2f}')
print(f'Mean solve time: {results[\"mean_solve_time\"]:.2f}s')

# Write scores.json
import json
scores = {
    \"experiments\": {
        \"pose_coverage\": {
            \"results\": {
                \"SLUE_kappa1\": {\"pose_coverage\": results[\"coverage_rate\"] * 100}
            }
        },
        \"translation_bound_volume\": {
            \"results\": {
                \"SLUE_kappa1\": {\"trans_volume\": results[\"mean_trans_vol\"]}
            }
        },
        \"angular_bound_volume\": {
            \"results\": {
                \"SLUE_kappa1\": {\"ang_volume\": results[\"mean_rot_vol\"]}
            }
        }
    }
}
with open('/home/user/scoring/scores.json', 'w') as f:
    json.dump(scores, f, indent=2)
print('Scores written to scoring/scores.json')
" 2>&1

echo "=== Done ==="

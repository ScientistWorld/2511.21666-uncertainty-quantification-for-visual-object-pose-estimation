#!/bin/bash
# Job script for SLUE evaluation
set -e

cd /home/user

echo "=== SLUE End-to-End Evaluation ==="
echo "Date: $(date)"

# Run evaluation using eval/evaluate.py
cd method
python3 -c "
import sys
sys.path.insert(0, '/home/user/method')
import numpy as np
import time
import json

from eval.evaluate import run_evaluation, compute_translation_volume, compute_rotation_volume
from slue import SLUE
from synthetic_data import create_dataset, generate_cube_keypoints, generate_standard_camera

np.random.seed(42)

# Generate test dataset (20 problems with diverse poses)
K = generate_standard_camera()
keypoints_3d = generate_cube_keypoints(size=0.15)
problems = create_dataset(n_problems=20, noise_std=2.0, alpha=0.1, seed=42)

print(f'Generated {len(problems)} test problems')

# Run SLUE solver
solver = SLUE(kappa=0, solver='CLARABEL')
results = run_evaluation(problems, solver)

print(f'Coverage rate: {results[\"coverage_rate\"]:.1%}')
print(f'Mean translation volume: {results[\"mean_trans_vol\"]:.2f}')
print(f'Mean rotation volume: {results[\"mean_rot_vol\"]:.2f}')
print(f'Mean solve time: {results[\"mean_solve_time\"]:.2f}s')
print(f'Mean ellipsoid value: {results[\"mean_ellipsoid_value\"]:.4f}')

# Write scores.json
scores = {
    \"experiments\": {
        \"pose_coverage\": {
            \"results\": {
                \"SLUE_synthetic\": {\"type\": \"proposed\", \"pose_coverage\": round(results[\"coverage_rate\"] * 100, 1)}
            }
        },
        \"translation_bound_volume\": {
            \"results\": {
                \"SLUE_synthetic\": {\"type\": \"proposed\", \"trans_volume\": round(results[\"mean_trans_vol\"], 2)}
            }
        },
        \"angular_bound_volume\": {
            \"results\": {
                \"SLUE_synthetic\": {\"type\": \"proposed\", \"ang_volume\": round(results[\"mean_rot_vol\"], 2)}
            }
        },
        \"solve_time\": {
            \"results\": {
                \"SLUE_synthetic\": {\"type\": \"proposed\", \"solve_time_ms\": round(results[\"mean_solve_time\"] * 1000, 1)}
            }
        }
    }
}
with open('/home/user/scoring/scores.json', 'w') as f:
    json.dump(scores, f, indent=2)
print('Scores written to scoring/scores.json')
" 2>&1

echo "=== Done ==="

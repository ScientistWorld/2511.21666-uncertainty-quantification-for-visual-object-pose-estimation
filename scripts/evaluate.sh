#!/bin/bash
# Evaluate SLUE implementation against baselines.
# Run from workspace root: bash scripts/evaluate.sh
# Requires pypackages in PYTHONPATH

set -e
cd /home/user

echo "=== SLUE Evaluation ==="

# Ensure PYTHONPATH includes our packages
export PYTHONPATH="/home/user/pypackages:/home/user/method:/home/user:${PYTHONPATH:-}"

python3 -c "
import sys
sys.path.insert(0, '/home/user')
sys.path.insert(0, '/home/user/method')
sys.path.insert(0, '/home/user/pypackages')

import numpy as np
import json
import time as time_module

from eval.evaluate import run_evaluation
from slue import SLUE
from spherical_baseline import SphericalBaseline
from synthetic_data import create_dataset, generate_cube_keypoints, generate_standard_camera

np.random.seed(42)

# Generate test dataset
K = generate_standard_camera()
keypoints_3d = generate_cube_keypoints(size=0.15)
problems = create_dataset(n_problems=20, noise_std=2.0, alpha=0.1)

print(f'Generated {len(problems)} test problems')
print(f'Each problem: {keypoints_3d.shape[0]} keypoints, camera {K[0,0]:.0f}f')

# ============================================================
# Run SLUE (ellipsoidal bound)
# ============================================================
print('\n--- Running SLUE (ellipsoidal bound) ---')
slue_solver = SLUE(kappa=0, solver='SCS')
slue_results = run_evaluation(problems, slue_solver, solver_type='slue')

print(f'SLUE Coverage rate: {slue_results[\"coverage_rate\"]:.1%}')
print(f'SLUE Mean translation volume: {slue_results[\"mean_trans_vol\"]:.2f}')
print(f'SLUE Mean rotation volume: {slue_results[\"mean_rot_vol\"]:.2f}')
print(f'SLUE Mean solve time: {slue_results[\"mean_solve_time\"]:.2f}s')

# ============================================================
# Run Spherical Baseline
# ============================================================
print('\n--- Running Spherical Baseline ---')
baseline_solver = SphericalBaseline(solver='SCS')
baseline_results = run_evaluation(problems, baseline_solver, solver_type='spherical')

print(f'Baseline Coverage rate: {baseline_results[\"coverage_rate\"]:.1%}')
print(f'Baseline Mean translation volume: {baseline_results[\"mean_trans_vol\"]:.2f}')
print(f'Baseline Mean rotation volume: {baseline_results[\"mean_rot_vol\"]:.2f}')
print(f'Baseline Mean solve time: {baseline_results[\"mean_solve_time\"]:.2f}s')

# ============================================================
# Volume comparison
# ============================================================
print('\n--- Volume Comparison (lower = tighter bound) ---')
slue_tvol = slue_results['mean_trans_vol']
base_tvol = baseline_results['mean_trans_vol']
print(f'Translation volume: SLUE={slue_tvol:.2f}, Baseline={base_tvol:.2f}')
print(f'  Ratio (SLUE/Baseline): {slue_tvol/base_tvol:.3f}')

slue_rvol = slue_results['mean_rot_vol']
base_rvol = baseline_results['mean_rot_vol']
print(f'Rotation volume: SLUE={slue_rvol:.2f}, Baseline={base_rvol:.2f}')
print(f'  Ratio (SLUE/Baseline): {slue_rvol/base_rvol:.3f}')

# ============================================================
# Write scores.json
# ============================================================
scores = {
    'experiments': {
        'pose_coverage': {
            'description': 'Empirical coverage of ground truth pose in SLUE ellipsoids',
            'results': {
                'SLUE_ellipsoidal': {
                    'type': 'proposed',
                    'pose_coverage': round(slue_results['coverage_rate'] * 100, 1)
                },
                'SLUE_spherical': {
                    'type': 'baseline',
                    'pose_coverage': round(baseline_results['coverage_rate'] * 100, 1)
                }
            }
        },
        'translation_bound_volume': {
            'description': 'Translation ellipsoid volume (lower = tighter)',
            'results': {
                'SLUE_ellipsoidal': {
                    'type': 'proposed',
                    'trans_volume': round(slue_results['mean_trans_vol'], 2)
                },
                'SLUE_spherical': {
                    'type': 'baseline',
                    'trans_volume': round(baseline_results['mean_trans_vol'], 2)
                }
            }
        },
        'angular_bound_volume': {
            'description': 'Angular ellipsoid volume in deg^3 (lower = tighter)',
            'results': {
                'SLUE_ellipsoidal': {
                    'type': 'proposed',
                    'ang_volume': round(slue_results['mean_rot_vol'], 2)
                },
                'SLUE_spherical': {
                    'type': 'baseline',
                    'ang_volume': round(baseline_results['mean_rot_vol'], 2)
                }
            }
        }
    }
}

with open('/home/user/scoring/scores.json', 'w') as f:
    json.dump(scores, f, indent=2)
print('\nScores written to scoring/scores.json')
" 2>&1

echo "=== Done ==="

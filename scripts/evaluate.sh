#!/bin/bash
# Evaluate SLUE results and write scores.json
# Called by reproduce.sh or run.sh
set -e
cd /home/user

# Ensure pylibs is in PYTHONPATH for cvxpy (use Python 3.12)
export PYTHONPATH=/home/user/pylibs:/home/user/pypackages:$PYTHONPATH

echo "=== SLUE Evaluation ==="

exec /usr/bin/python3.12 -c "
import sys, json, time, numpy as np
sys.path.insert(0, 'method')
sys.path.insert(0, 'data')
import slue_6d
import synthetic_pose

np.random.seed(42)
n_problems = 20
problems = []
for i in range(n_problems):
    p = synthetic_pose.generate_problem(num_keypoints=8, noise_std=5.0, center_noise_std=0.05, seed=100+i)
    problems.append(p)

print(f'Generated {n_problems} synthetic pose problems')

# Run SLUE on all problems
results = []
t_start = time.time()
for i, prob in enumerate(problems):
    H, status = slue_6d.bounding_ellipse_R_wrapper(
        prob['center_rm'], prob['y'], prob['r'], prob['b'], prob['K'],
        tbound=2.0, silent=True
    )

    dev = np.concatenate([prob['R_gt'].flatten(), prob['t_gt']]) - prob['center_rm']
    ell_val = float(dev @ H @ dev) if H is not None else None
    inside = ell_val <= 1.0 if ell_val is not None else False

    H_t = None
    vol_t = None
    if H is not None:
        H_t = slue_6d.marginalize_translation(H)
        vol_t = slue_6d.ellipsoid_volume(H_t)

    results.append({
        'problem': i,
        'status': status,
        'H_ok': H is not None,
        'ell_val': float(ell_val) if ell_val is not None else None,
        'inside': bool(inside),
        'translation_volume': float(vol_t) if vol_t is not None else None,
        'log_det_H': float(np.log(np.linalg.det(H))) if H is not None else None,
    })

t_total = time.time() - t_start
n_ok = sum(1 for r in results if r['H_ok'])
coverage = sum(1 for r in results if r['inside']) / n_ok if n_ok > 0 else 0
avg_time = t_total / n_problems * 1000

print(f'Solved {n_ok}/{n_problems} problems')
print(f'Coverage: {coverage:.1%} ({sum(1 for r in results if r[\"inside\"])}/{n_ok})')
print(f'Average solve time: {avg_time:.1f} ms')
print(f'Total time: {t_total:.1f} s')

# Write scores.json
scores = {
    'experiments': {
        'synthetic_pose_uncertainty': {
            'description': 'SLUE on synthetic pose estimation (8 keypoints, 5px noise, 20 problems)',
            'weight': 1.0,
            'primary_metric': 'coverage',
            'metrics': {
                'coverage': {'higher_is_better': True, 'coefficient': 1.0},
                'translation_volume': {'higher_is_better': False, 'coefficient': -0.3},
                'solve_time_ms': {'higher_is_better': False, 'coefficient': -0.1},
            },
            'results': {
                'slue_rm_order1': {
                    'type': 'proposed',
                    'coverage': float(coverage),
                    'translation_volume': float(np.nanmean([r['translation_volume'] for r in results if r['translation_volume'] is not None])),
                    'solve_time_ms': float(avg_time),
                    'num_problems': n_problems,
                    'n_solved': n_ok,
                    'per_problem': results,
                }
            }
        }
    }
}

with open('scoring/scores.json', 'w') as f:
    json.dump(scores, f, indent=2)
print('Written scoring/scores.json')
"

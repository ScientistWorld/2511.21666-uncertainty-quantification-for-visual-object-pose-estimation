#!/bin/bash
# Evaluate SLUE results and write scores.json
# This script is called by reproduce.sh or run.sh
set -e
cd /home/user

echo "=== SLUE Evaluation ==="

python3 -c "
import sys, json, numpy as np
sys.path.insert(0, 'data')
sys.path.insert(0, 'method')
import synthetic_pose
import slue_6d

# Generate multiple test problems
np.random.seed(42)
problems = []
for i in range(10):
    p = synthetic_pose.generate_problem(num_keypoints=8, noise_std=5.0, center_noise_std=0.05, seed=42+i)
    problems.append(p)

results = []
for i, prob in enumerate(problems):
    try:
        q_front, q_backproj = slue_6d.uncertaintyset_linf_R(prob['y'], prob['r'], prob['b'], prob['K'])
        q_eqs = slue_6d.SO3_constraints()
        H, status = slue_6d.bounding_ellipse_R(prob['center_rm'], q_front, q_backproj, q_eqs, tbound=2.0, silent=True)
        
        if H is not None:
            # Check if ground truth is inside the ellipsoid
            in_ellipsoid, val = synthetic_pose.check_pose_in_ellipsoid(prob['R_gt'], prob['t_gt'], prob['center_rm'], H, form='rm')
            
            # Compute translation ellipsoid
            H_t = synthetic_pose.marginalize_joint_ellipsoid(H, mode='translation')
            vol_t = synthetic_pose.ellipsoid_volume(H_t, mode='translation')
            
            # Compute rotation ellipsoid
            H_r = synthetic_pose.marginalize_joint_ellipsoid(H, mode='rotation')
            vol_r = synthetic_pose.ellipsoid_volume(H_r, mode='rotation')
            
            results.append({
                'problem': i,
                'status': status,
                'in_ellipsoid': bool(in_ellipsoid),
                'ellipsoid_value': float(val),
                'translation_volume': float(vol_t),
                'rotation_volume_deg3': float(vol_r),
                'log_det_H': float(np.log(np.linalg.det(H)))
            })
        else:
            results.append({'problem': i, 'status': status, 'error': 'H is None'})
    except Exception as e:
        results.append({'problem': i, 'error': str(e)})

# Aggregate
coverage = sum(1 for r in results if r.get('in_ellipsoid', False)) / len(results)
avg_vol_t = np.mean([r['translation_volume'] for r in results if 'translation_volume' in r])
avg_vol_r = np.mean([r['rotation_volume_deg3'] for r in results if 'rotation_volume_deg3' in r])

print(f'Coverage: {coverage:.1%}')
print(f'Avg translation volume: {avg_vol_t:.4f}')
print(f'Avg rotation volume: {avg_vol_r:.4f}')

# Write scores.json
scores = {
    'experiments': {
        'synthetic_pose_uncertainty': {
            'description': 'SLUE on synthetic pose estimation',
            'weight': 1.0,
            'primary_metric': 'coverage',
            'metrics': {
                'coverage': {'higher_is_better': True, 'coefficient': 1.0},
                'translation_volume': {'higher_is_better': False, 'coefficient': -0.3},
                'rotation_volume': {'higher_is_better': False, 'coefficient': -0.3}
            },
            'results': {
                'slue_rm_order1': {
                    'type': 'proposed',
                    'coverage': coverage,
                    'translation_volume': avg_vol_t,
                    'rotation_volume_deg3': avg_vol_r,
                    'num_problems': len(results),
                    'per_problem': results
                }
            }
        }
    }
}

with open('scoring/scores.json', 'w') as f:
    json.dump(scores, f, indent=2)
print('Written scoring/scores.json')
"

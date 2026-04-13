#!/bin/bash
# End-to-end reproduction of SLUE
set -e
cd /home/user

echo "=== SLUE End-to-End Reproduction ==="
echo "Step 1: 2D SLUE Demo (should already work)"
python3 method/slue.py

echo ""
echo "Step 2: Generate synthetic pose problems"
python3 data/synthetic_pose.py

echo ""
echo "Step 3: Run SLUE on 6D pose estimation"
python3 -c "
import sys
sys.path.insert(0, 'method')
import slue_6d
sys.path.insert(0, 'data')
import synthetic_pose
import numpy as np

np.random.seed(42)
problems = [synthetic_pose.generate_problem(num_keypoints=8, seed=42+i) for i in range(10)]
print(f'Generated {len(problems)} synthetic problems')

for i, prob in enumerate(problems):
    print(f'Problem {i+1}/10...')
    q_front, q_backproj = slue_6d.uncertaintyset_linf_R(prob['y'], prob['r'], prob['b'], prob['K'])
    q_eqs = slue_6d.SO3_constraints()
    H, status = slue_6d.bounding_ellipse_R(prob['center_rm'], q_front, q_backproj, q_eqs, tbound=2.0, silent=True)
    if H is not None:
        in_ell, val = synthetic_pose.check_pose_in_ellipsoid(prob['R_gt'], prob['t_gt'], prob['center_rm'], H, form='rm')
        H_t = synthetic_pose.marginalize_joint_ellipsoid(H, mode='translation')
        vol_t = synthetic_pose.ellipsoid_volume(H_t, mode='translation')
        print(f'  Status: {status}, In ellipsoid: {in_ell}, Volume: {vol_t:.4f}')
    else:
        print(f'  Status: {status}, H is None')
"

echo ""
echo "Step 4: Evaluate and write scores"
bash scripts/evaluate.sh

echo ""
echo "=== Reproduction Complete ==="

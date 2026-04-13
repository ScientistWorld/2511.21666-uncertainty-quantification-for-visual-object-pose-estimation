#!/bin/bash
set -e
cd /home/user

echo "=== SLUE Reproduction ==="
echo "Python version:"
python3 --version

echo ""
echo "=== Test 1: 2D SLUE Demo ==="
python3 method/slue.py

echo ""
echo "=== Test 2: Synthetic Pose Generation ==="
python3 -c "
import sys
sys.path.insert(0, 'data')
import synthetic_pose
prob = synthetic_pose.generate_problem(num_keypoints=8, seed=42)
print(f'Generated: {prob[\"num_keypoints\"]} keypoints')
print(f't_center: {prob[\"t_center\"]}')
"

echo ""
echo "=== Test 3: SLUE 6D Pose (rotation matrix form) ==="
python3 -c "
import sys
sys.path.insert(0, 'method')
import slue_6d
sys.path.insert(0, 'data')
import synthetic_pose
import numpy as np

print('Generating synthetic pose problem...')
prob = synthetic_pose.generate_problem(num_keypoints=8, seed=42)

print('Building uncertainty set...')
q_front, q_backproj = slue_6d.uncertaintyset_linf_R(prob['y'], prob['r'], prob['b'], prob['K'])
print(f'  Chirality: {len(q_front)}, Backproj: {len(q_backproj)}')

q_eqs = slue_6d.SO3_constraints()
print(f'  SO3 constraints: {len(q_eqs)}')

print('Solving bounding ellipsoid (rotation matrix form)...')
H, status = slue_6d.bounding_ellipse_R(prob['center_rm'], q_front, q_backproj, q_eqs, tbound=2.0, silent=False)
print(f'Status: {status}')
if H is not None:
    print(f'H shape: {H.shape}')
    eigvals = np.linalg.eigvalsh(H)
    print(f'H eigenvalues: {eigvals[:3]}')
    print(f'log det(H): {np.log(np.linalg.det(H)):.4f}')
    
    # Marginalize to get translation ellipsoid
    H_t = synthetic_pose.marginalize_joint_ellipsoid(H, mode='translation')
    vol_t = synthetic_pose.ellipsoid_volume(H_t, mode='translation')
    print(f'Translation ellipsoid volume: {vol_t:.4f}')
else:
    print('H is None - solver may have failed')
"

echo ""
echo "=== All tests completed ==="

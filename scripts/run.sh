#!/bin/bash
set -e
cd /home/user

echo "=== SLUE Reproduction Run ==="
echo "Testing SLUE 6D pose estimation on synthetic data"
echo "Comparing against spherical baseline (SLUE key innovation: ellipsoid shape optimization)"

# Detect Python: find any Python binary that can import numpy+cvxpy
# Try Python 3.12 first (host-installed), then Python 3 (container base)
for PYBIN in /usr/bin/python3.12 /usr/bin/python3; do
    if [ -x "$PYBIN" ] && "$PYBIN" -c "import numpy; import cvxpy" 2>/dev/null; then
        PYTHON="$PYBIN"
        break
    fi
done
if [ -z "$PYTHON" ]; then
    echo "ERROR: No Python found with numpy+cvxpy"
    echo "  Tried: /usr/bin/python3.12, /usr/bin/python3"
    exit 1
fi
echo "Using Python: $($PYTHON --version)"

# Find site-packages: check standard paths for both Python versions
SITEPKG=""
for SP in /usr/local/lib/python3.10/dist-packages /usr/local/lib/python3.12/dist-packages /usr/lib/python3/dist-packages; do
    if [ -d "$SP" ]; then
        SITEPKG="$SP"
        break
    fi
done

export PYTHONPATH="${SITEPKG}:/home/user/method:/home/user/data:/home/user/eval:/home/user:${PYTHONPATH:-}"

$PYTHON -c "
import sys, json, time, numpy as np
sys.path.insert(0, 'method')
sys.path.insert(0, 'data')
sys.path.insert(0, 'eval')

import slue_6d
import synthetic_pose
import eval.evaluate as ev

print(f'Python: {sys.version}')

np.random.seed(42)
n_problems = 20

# Generate test problems
print(f'Generating {n_problems} synthetic pose problems...')
problems = []
for i in range(n_problems):
    p = synthetic_pose.generate_problem(num_keypoints=8, noise_std=5.0, center_noise_std=0.05, seed=100+i)
    problems.append(p)

print(f'Generated {n_problems} problems')

# --- Run SLUE (ellipsoidal bound, kappa=1, rotation matrix form) ---
print()
print('=== SLUE (Ellipsoidal Bound, kappa=1) ===')
slue_results = []
slue_start = time.time()
for i, prob in enumerate(problems):
    H, status = slue_6d.bounding_ellipse_R_wrapper(
        prob['center_rm'], prob['y'], prob['r'], prob['b'], prob['K'],
        tbound=2.0, silent=True
    )
    if H is not None:
        H_t = slue_6d.marginalize_translation(H)
        vol_t = slue_6d.ellipsoid_volume(H_t)
        delta = np.concatenate([prob['R_gt'].flatten(), prob['t_gt']]) - prob['center_rm']
        ell_val = float(delta @ H @ delta)
        inside = ell_val <= 1.0
        slue_results.append({
            'status': status,
            'H_ok': True,
            'ell_val': ell_val,
            'inside': inside,
            'trans_vol': vol_t,
        })
    else:
        slue_results.append({'status': status, 'H_ok': False, 'ell_val': None, 'inside': False, 'trans_vol': None})
    if (i+1) % 5 == 0:
        print(f'  Solved {i+1}/{n_problems}...')

slue_time = time.time() - slue_start
slue_ok = sum(1 for r in slue_results if r['H_ok'])
slue_coverage = sum(1 for r in slue_results if r['inside']) / max(slue_ok, 1)
slue_avg_time = slue_time / n_problems * 1000
slue_trans_vol = np.nanmean([r['trans_vol'] for r in slue_results if r['trans_vol'] is not None])

print(f'  Solved: {slue_ok}/{n_problems}')
print(f'  Coverage: {slue_coverage:.1%} ({sum(1 for r in slue_results if r[\"inside\"])}/{slue_ok})')
print(f'  Mean translation volume: {slue_trans_vol:.4f}')
print(f'  Avg solve time: {slue_avg_time:.1f} ms')
print(f'  Total time: {slue_time:.1f} s')

# --- Run Spherical Baseline ---
print()
print('=== Spherical Baseline ===')
sphere_results = []
sphere_start = time.time()
for i, prob in enumerate(problems):
    result = ev.spherical_baseline_solve(prob, tbound=2.0, silent=True)
    if result.get('lambda') is not None:
        lam = result['lambda']
        delta = np.concatenate([prob['R_gt'].flatten(), prob['t_gt']]) - prob['center_rm']
        ell_val = float(lam * np.dot(delta, delta))
        inside = ell_val <= 1.0
        t_vol = ev.translation_sphere_volume(lam)
        sphere_results.append({
            'status': result['status'],
            'lambda': lam,
            'ok': True,
            'ell_val': ell_val,
            'inside': inside,
            'trans_vol': t_vol,
        })
    else:
        sphere_results.append({'status': result['status'], 'ok': False, 'ell_val': None, 'inside': False, 'trans_vol': None})
    if (i+1) % 5 == 0:
        print(f'  Solved {i+1}/{n_problems}...')

sphere_time = time.time() - sphere_start
sphere_ok = sum(1 for r in sphere_results if r['ok'])
sphere_coverage = sum(1 for r in sphere_results if r['inside']) / max(sphere_ok, 1)
sphere_avg_time = sphere_time / n_problems * 1000
sphere_trans_vol = np.nanmean([r['trans_vol'] for r in sphere_results if r['trans_vol'] is not None])

print(f'  Solved: {sphere_ok}/{n_problems}')
print(f'  Coverage: {sphere_coverage:.1%} ({sum(1 for r in sphere_results if r[\"inside\"])}/{sphere_ok})')
print(f'  Mean translation volume: {sphere_trans_vol:.4f}')
print(f'  Avg solve time: {sphere_avg_time:.1f} ms')
print(f'  Total time: {sphere_time:.1f} s')

# --- Compute ablation: ellipsoid vs sphere volume ratio ---
print()
print('=== Ellipsoid vs Sphere Comparison ===')
if slue_trans_vol > 0 and sphere_trans_vol > 0:
    vol_ratio = slue_trans_vol / sphere_trans_vol
    print(f'  SLUE trans vol: {slue_trans_vol:.4f}')
    print(f'  Sphere trans vol: {sphere_trans_vol:.4f}')
    print(f'  Volume ratio (SLUE/sphere): {vol_ratio:.4f}')
    print(f'  SLUE is {100*(1-vol_ratio):.1f}% tighter than spherical baseline')
else:
    vol_ratio = float('nan')
    print('  Cannot compute ratio (zero volume or NaN)')

# --- Write scores.json (flat structure matching reference.json experiment name) ---
scores = {
    'synthetic_pose_uncertainty': {
        'slue_rm_order1': {
            'type': 'proposed',
            'coverage': float(slue_coverage),
            'translation_volume': float(slue_trans_vol),
            'solve_time_ms': float(slue_avg_time),
        },
        'spherical_baseline': {
            'type': 'baseline',
            'coverage': float(sphere_coverage),
            'translation_volume': float(sphere_trans_vol),
            'solve_time_ms': float(sphere_avg_time),
        },
    }
}

with open('scoring/scores.json', 'w') as f:
    json.dump(scores, f, indent=2)
print()
print('Written scoring/scores.json')
print(f'SLUE: coverage={slue_coverage:.1%}, trans_vol={slue_trans_vol:.4f}, time={slue_avg_time:.1f}ms')
print(f'Sphere: coverage={sphere_coverage:.1%}, trans_vol={sphere_trans_vol:.4f}, time={sphere_avg_time:.1f}ms')
if not np.isnan(vol_ratio):
    print(f'Volume ratio: {vol_ratio:.4f} (SLUE is {100*(1/vol_ratio-1):.1f}% tighter)')
" 2>&1
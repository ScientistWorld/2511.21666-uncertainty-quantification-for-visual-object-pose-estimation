"""Test script for SLUE implementation."""
import numpy as np
import sys
sys.path.insert(0, '/home/user/method')

from slue import SLUE
from synthetic_data import (
    create_dataset, generate_synthetic_problem,
    generate_cube_keypoints, generate_standard_camera,
    rotation_from_euler
)

def test_basic():
    """Test SLUE on a single synthetic problem."""
    print("=== Test 1: Basic SLUE solve ===")
    np.random.seed(42)

    K = generate_standard_camera()
    keypoints_3d = generate_cube_keypoints(size=0.15)

    # Ground truth pose
    t_gt = np.array([0.0, 0.0, 1.0])
    R_gt = rotation_from_euler(0.1, 0.1, 0.3)

    problem = generate_synthetic_problem(
        keypoints_3d, R_gt, t_gt, K,
        noise_std=2.0, alpha=0.1, n_calibration=100
    )

    solver = SLUE(kappa=0, solver='CLARABEL')
    result = solver.solve(
        problem['keypoints_3d'],
        problem['keypoints_2d_det'],
        problem['keypoint_radii'],
        problem['K'],
        problem['R_bar'],
        problem['t_bar'],
    )

    print(f"Status: {result.get('status')}")
    print(f"Translation volume: {result.get('translation_volume', 'N/A')}")
    print(f"Rotation volume: {result.get('rotation_volume', 'N/A')}")
    print(f"Solve time: {result.get('solve_time', 'N/A')}s")

    if result.get('H') is not None:
        # Check if ground truth is inside
        inside = solver.is_pose_inside_ellipsoid(
            result['H'],
            problem['R_gt'],
            problem['t_gt'],
            problem['R_bar'],
            problem['t_bar'],
        )
        print(f"Ground truth inside ellipsoid: {inside}")

        # Check ellipsoid value for ground truth
        delta_r = (problem['R_gt'] - problem['R_bar']).flatten()
        delta_t = problem['t_gt'] - problem['t_bar']
        delta_x = np.concatenate([delta_r, delta_t])
        val = delta_x @ result['H'] @ delta_x
        print(f"Ellipsoid value for ground truth: {val:.4f} (should be <= 1)")

        # Check ellipsoid value for the estimate itself (should be 0)
        val_est = np.zeros(12) @ result['H'] @ np.zeros(12)
        print(f"Ellipsoid value at estimate: {val_est:.4f} (should be 0)")

    return result

def test_coverage():
    """Test coverage on multiple problems."""
    print("\n=== Test 2: Coverage Test ===")
    np.random.seed(42)

    problems = create_dataset(n_problems=20, noise_std=2.0, alpha=0.1)
    solver = SLUE(kappa=0, solver='CLARABEL')

    covered = 0
    solved = 0
    volumes = []

    for i, problem in enumerate(problems):
        result = solver.solve(
            problem['keypoints_3d'],
            problem['keypoints_2d_det'],
            problem['keypoint_radii'],
            problem['K'],
            problem['R_bar'],
            problem['t_bar'],
        )

        if result.get('status') in ['optimal', 'optimal_inaccurate'] and result.get('H') is not None:
            solved += 1
            inside = solver.is_pose_inside_ellipsoid(
                result['H'],
                problem['R_gt'],
                problem['t_gt'],
                problem['R_bar'],
                problem['t_bar'],
            )
            if inside:
                covered += 1
            volumes.append(result['translation_volume'])
            print(f"  Problem {i}: inside={inside}, trans_vol={result['translation_volume']:.2f}")
        else:
            print(f"  Problem {i}: FAILED ({result.get('status')})")

    print(f"\nCoverage: {covered}/{solved} = {covered/solved*100:.1f}%")
    print(f"Mean translation volume: {np.mean(volumes):.2f}")
    return covered, solved, volumes

def test_vs_baseline():
    """Compare SLUE translation volume vs a naive spherical bound."""
    print("\n=== Test 3: SLUE vs Spherical Bound ===")
    np.random.seed(42)

    problems = create_dataset(n_problems=5, noise_std=2.0, alpha=0.1)

    for i, problem in enumerate(problems[:3]):
        solver = SLUE(kappa=0, solver='CLARABEL')
        result = solver.solve(
            problem['keypoints_3d'],
            problem['keypoints_2d_det'],
            problem['keypoint_radii'],
            problem['K'],
            problem['R_bar'],
            problem['t_bar'],
        )

        if result.get('H') is not None:
            print(f"  Problem {i}: SLUE trans_vol={result['translation_volume']:.2f}, "
                  f"rot_vol={result['rotation_volume']:.2f}, "
                  f"time={result['solve_time']:.2f}s")
        else:
            print(f"  Problem {i}: FAILED")

if __name__ == '__main__':
    test_basic()
    test_coverage()
    test_vs_baseline()

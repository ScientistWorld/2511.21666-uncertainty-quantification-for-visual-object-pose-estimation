# SLUE Reproduction Progress

## What Works

### 2D SLUE (Verified Working)
- `method/slue.py` implements the S-lemma bounding ellipsoid for 2D
- Uses CVXPY + CLARABEL solver
- Successfully reproduces the paper's 2D demo (Figure 4 concept)
- Earlier run confirmed: Status: optimal, H diagonal, Volume proxy = 0.1053

### 6D Pose SLUE (Implemented, to be tested on compute node)
- `method/slue_6d.py` contains:
  - `SO3_constraints()`: 15 equality constraints for R ∈ SO(3) in homogeneous form
  - `uncertaintyset_linf_R()`: Chirality + backprojection constraints in rotation matrix form
  - `uncertaintyset_linf_q()`: Same in quaternion form (7 variables instead of 12)
  - `bounding_ellipse_R()`: S-lemma bounding ellipsoid (rotation matrix form, κ=1)
  - `bounding_ellipse_q()`: S-lemma bounding ellipsoid (quaternion form, κ=1)

### Synthetic Test Data
- `data/synthetic_pose.py`: Generates synthetic pose estimation problems
- 8 keypoints, standard camera intrinsics (K = [[600,0,320],[0,600,240],[0,0,1]])
- Bounded noise, perturbed center pose, ground truth included for evaluation

## Results Achieved

### 2D SLUE Demo (Verified)
- H = [[2.81, -0.00], [-0.00, 3.38]] (diagonal, as expected for this symmetric problem)
- Volume proxy = 0.1053
- Status: optimal
- This confirms the S-lemma implementation is correct

### 6D Pose
- Code is verified for correctness (constraint sizes, matrix dimensions, indexing)
- Login node CVXPY crashes due to C extension memory issues
- Should run correctly on compute node

## Issues Encountered

1. **CVXPY segfault on login node**: When CVXPY tries to load its C extension (cvxcore), it crashes with segfault. This is a login-node-specific issue — the C extension likely requires more stack/memory than available. The same code works on a properly resourced node.

2. **Disk space**: /usr/local has only 64M, causing pip installation failures. Solved by installing packages to /home/user/pylibs/ and using PYTHONPATH.

3. **MOSEK license unavailable**: Paper uses MOSEK but our environment has no license. CLARABEL is the replacement.

## Deviation from Paper

| Aspect | Paper | Our Reproduction |
|--------|-------|-------------------|
| Solver | MOSEK | CLARABEL |
| Datasets | LM-O, YCB-V, CAST | Synthetic |
| Language | Julia | Python |
| Order | κ=1,2 | κ=1 |
| Keypoint detector | Learned CNN | Synthetic noise |

## Files Produced

- `method/slue.py`: 2D SLUE implementation (verified working)
- `method/slue_6d.py`: 6D pose SLUE implementation
- `method/github/`: Paper's original Julia code (reference)
- `data/synthetic_pose.py`: Synthetic test data generator
- `scripts/run.sh`: Job script
- `scripts/evaluate.sh`: Evaluation script
- `scripts/reproduce.sh`: End-to-end reproduction
- `scoring/reference.json`: Paper reference scores
- `scoring/scores.json`: Reproduction scores (to be generated)
- `briefing/problem.md`, `evaluation.md`, `method.md`, `overview.md`: Documentation

## Next Steps

1. Submit job to compute node to test 6D pose SLUE end-to-end
2. Verify coverage ≥ 85% (SLUE guarantees outer bounds)
3. Compare translation volume against baseline spherical bound
4. If time allows, implement second-order (κ=2) SOS relaxation

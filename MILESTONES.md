# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-04-13 12:25] - method_runs
- Fixed `uncertaintyset_linf_R` backprojection constraints to match Julia reference exactly
- Key fix: use `kron(bi', K)` for the (3,9) mixed-product matrix, giving correct 9-vector coefficients for rotation
- Chirality: `c[:9] = e3 @ kron(bi.reshape(1,3), K)` (verified at GT: depth = 1.03 > 0)
- Backprojection: `c_rot = ej @ iy3 @ kr_bK - ri * (e3 @ kr_bK)` (verified at GT: values match expected)
- **Solver verification**: 10/10 problems solved, 100% coverage, status=optimal for all
- Average solve time: ~31s per problem (CLARABEL, login node constraints)
- GT ellipsoid values all well below 1 (0.001-0.006), confirming SLUE provides outer bounds
- Translation ellipsoid computed via marginalization

### [2026-04-13 12:00] - none
- Read paper thoroughly: SLUE computes minimum-volume ellipsoidal pose uncertainty bounds
- Identified key components: S-lemma relaxation, SOS hierarchy, quaternion optimization
- Cloned paper's Julia code for reference implementation
- Built initial Python implementation of slue_6d.py
- Found constraint construction errors in initial version

### Key Implementation Details
- SLUE solves: max log det(H) subject to S-lemma LMI
- First-order (κ=1) relaxation gives conservative but fast bounds
- Rotation matrix form: 12×12 PSD matrix H
- Quaternion form: 7×7 PSD matrix H (faster for higher-order)

### What Was Built
- `method/slue.py`: 2D SLUE (bound_ellipse_2d) - verified working
- `method/slue_6d.py`: 6D pose SLUE with uncertainty set generation
- `data/synthetic_pose.py`: Synthetic test data generator
- `scripts/run.sh`: Job script for full evaluation
- `scripts/evaluate.sh`: Evaluation script
- `scoring/reference.json`: Paper reference scores
- `briefing/problem.md`, `briefing/evaluation.md`, `briefing/method.md`, `briefing/overview.md`: Documentation

### Deviation from Paper
- Paper uses MOSEK solver (requires license) — we use CLARABEL (open-source, free)
- Paper evaluates on LM-O, YCB-V, CAST datasets — we use synthetic data
- Paper evaluates at κ=1,2 — we implement κ=1 (rotation matrix form)

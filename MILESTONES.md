# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-04-12] - method_runs
- SLUE (S-Lemma Uncertainty Ellipsoid) implementation complete
- First-order (κ=0) S-Lemma SDP using cvxpy + SCS solver
- Synthetic data generator with PnP pose estimation
- Spherical baseline for volume comparison
- Evaluation pipeline supporting both methods
- All scripts ready: run.sh, evaluate.sh, reproduce.sh, method.sh, baseline.sh
- Environment (container.def, setup.sh) configured for compute nodes

### [2026-04-12] - core_claim (pending job execution)
- Job submitted for GPU evaluation
- Expected: SLUE produces tighter ellipsoidal bounds than spherical baseline
- Note: Coverage may be <90% due to first-order duality gap (paper achieves ~90% with κ=1)

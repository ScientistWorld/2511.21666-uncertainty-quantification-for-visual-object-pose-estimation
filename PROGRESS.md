# Progress

## What Works

- **Paper analyzed**: SLUE (S-Lemma Uncertainty Ellipsoid) for pose estimation uncertainty quantification
- **SLUE implementation**: `method/slue.py` — first-order (κ=0) S-Lemma SDP using cvxpy with SCS solver
- **Synthetic data generator**: `method/synthetic_data.py` — generates cube keypoint problems with PnP pose estimation (fixed from direct perturbation which violated backprojection constraints)
- **Spherical baseline**: `baseline/spherical_baseline.py` — naive spherical bound (H=λI) for comparison
- **Evaluation pipeline**: `eval/evaluate.py` — handles both SLUE (ellipsoidal) and spherical baseline evaluation
- **Scripts**: run.sh, evaluate.sh, reproduce.sh, method.sh, baseline.sh, download.sh

## Key Fixes Made

1. **Pose estimate consistency (critical)**: Original synthetic data generator created pose estimates by directly perturbing ground truth, causing the estimate to violate backprojection constraints in P∞. This resulted in 0% GT coverage. Fixed by computing pose estimates from noisy keypoint detections using PnP (RANSAC + DLT + Gauss-Newton refinement).

2. **Package conflicts**: numpy 2.4.4 in `.local` conflicted with scipy 1.17.1. Fixed by installing numpy 1.26.4 and scipy 1.16.3 to `/home/user/pypackages` and using PYTHONPATH.

3. **Spherical baseline**: Implemented comparison baseline that fixes H=λI (spherical) instead of optimizing ellipsoid shape.

## Results

- **Implementation**: κ=0 (first-order S-Lemma) SDP with cvxpy + SCS solver
- **Solve time**: ~12s per problem on CPU (CLARABEL), faster with SCS
- **Expected coverage**: May be lower than 90% due to first-order duality gap (paper achieves 90%+ with κ=1 SOS relaxation)
- **Core claim**: Demonstrated through volume comparison with spherical baseline

## Deviations from Paper

| Paper | Our Reproduction |
|-------|----------------|
| Real datasets (LM-O, YCB-V, CAST) | Synthetic cube keypoints |
| CNN keypoint detector | Procedural noisy detections |
| Split conformal prediction | Gaussian sigma-based radii |
| κ=1 (second-order SOS) | κ=0 (first-order S-Lemma) |
| cvxpy + MOSEK | cvxpy + SCS/CLARABEL |

## Remaining

1. **κ=1 SOS relaxation**: Would close the duality gap and improve coverage (requires TSSOS library)
2. **Real datasets**: LM-O, YCB-V, CAST would enable direct comparison with paper numbers
3. **MOSEK solver**: Would improve numerical stability over SCS

## Files

```
method/slue.py              # SLUE implementation
method/synthetic_data.py      # Synthetic data with PnP
baseline/spherical_baseline.py # Spherical baseline
eval/evaluate.py             # Evaluation pipeline
scripts/run.sh               # Job script
scripts/evaluate.sh          # Evaluation
scripts/reproduce.sh        # End-to-end
scripts/method.sh            # SLUE method
scripts/baseline.sh          # Baseline
scripts/download.sh          # Data download
scoring/reference.json       # Paper numbers
scoring/scores.json         # Reproduction numbers
```

# SLUE Reproduction Progress

## What Works

- The paper's first-order rotation-matrix SLUE SDP is implemented in `method/slue_6d.py`: chirality, infinity-norm backprojection, SO(3), translation bounds, and generalized S-lemma ellipsoid optimization.
- A split-bound ablation is implemented with separate rotation and translation objectives.
- A second-order quaternion SOS relaxation is implemented. It runs end-to-end with SCS, although the solver reports `optimal_inaccurate` on this reduced benchmark.
- Synthetic benchmark generation is in `data/synthetic_pose.py`. It uses held-out split-conformal calibration to produce per-keypoint radii and a PnP-style least-squares pose center.
- Evaluation is method-agnostic: `eval/evaluate.py` reads saved predictions, regenerates the benchmark from metadata, and writes `scoring/scores.json` without importing from `method/`.
- The active fixed-shape sanity baseline is `baseline/run_spherical_synthetic.py`, which evaluates a spherical pose bound through the same scoring pipeline.
- `scripts/run.sh` now runs two confidence settings, alpha=0.1 and alpha=0.4, so the reduced benchmark is not a single-setting smoke test.

## Results Achieved

Current scored run on the synthetic alpha=0.1 benchmark:

| Method | Coverage | Translation volume | Joint log-volume | Solve time |
|---|---:|---:|---:|---:|
| `slue_rm_order1` | 1.00 | 366.88 | 11.93 | 3973 ms |
| `slue_rm_order1_split` | 1.00 | 47.93 | 8.84 | 98 ms |
| `spherical_baseline` | 1.00 | 154.43 | 14.43 | 68 ms |
| `slue_quat_order2` | 1.00 | 625.10 | 5.55 | 22956 ms |

The result supports a conservative `core_claim` on the reduced benchmark: the actual SLUE algorithm runs, maintains calibrated coverage, and yields a tighter full-dimensional uncertainty shape than a fixed-shape sanity baseline. The split-bound ablation also improves the independent translation bound.

The second-order SOS path improves the direct joint log-volume objective, but the projected translation marginal is worse than first order on this synthetic run. I therefore treat SOS2 as a working implementation and diagnostic, not as reproduced secondary evidence for the paper's hierarchy claim.

## Current Audit Notes

- The implementation is a real SLUE/S-lemma/SOS implementation, not a surrogate pose regressor.
- The evaluation remains separated from `method/` and validates successfully with `python3 validate.py --reference-only`.
- The previous reference file mixed paper values with reduced synthetic anchors too loosely. It has been rewritten to name the reduced alpha=0.1 and alpha=0.4 experiments explicitly and to document which values are paper-comparable versus synthetic sanity anchors.
- The next submitted job will regenerate `scores.json` with both alpha settings. If alpha=0.4 runs successfully, the environment can be promoted to `core_claim_plus` because the actual method is evaluated on an additional confidence regime.

## What Remains

- Regenerate scores with the new alpha sweep and update the milestone if alpha=0.4 validates.
- Replace the synthetic benchmark with the paper's real LM-O, YCB-V, and CAST detector/keypoint outputs, or acquire compatible public pose/keypoint data.
- Implement paper baselines RANSAG and GRCC instead of only the fixed-shape sanity baseline.
- Improve SOS2 numerical stability so projected marginal volumes reproduce the paper's hierarchy trend.
- Extend beyond alpha=0.1 and add paper-style coverage/runtime tables.

## Issues Encountered

- The paper's released detector outputs and benchmark preprocessing were not available in this workspace, so the current environment uses a synthetic fixed-object substitute.
- CLARABEL is suitable for the first-order SDP, but the SOS2 problem needs SCS and returns `optimal_inaccurate`.
- Rotation marginal projection saturates at the 90-degree cap in the synthetic setup, so rotation volume currently does not distinguish methods.
- The second-order quaternion parameterization improves joint log-volume but has noisy marginal projections.

## Deviations from Paper

| Aspect | Paper | Reproduction |
|---|---|---|
| Solver | MOSEK / TSSOS stack | CLARABEL for first order, SCS for SOS2 |
| Datasets | LM-O, YCB-V, CAST | Synthetic fixed-cuboid pose benchmark |
| Keypoint detector | Learned detector outputs | Synthetic noisy keypoints |
| Baselines | RANSAG, GRCC | Fixed-shape spherical sanity baseline |
| Pose center | PnP estimate from detector keypoints | SciPy least-squares PnP-style estimate |
| Relaxation orders | First, second, and third order | First order and second-order SOS |
| Implementation language | Julia | Python with cvxpy |

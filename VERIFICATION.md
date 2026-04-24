# Verification Report

## Initial Assessment
The workspace was at milestone `secondary_claims` with a complete implementation of SLUE (S-Lemma Uncertainty Ellipsoid estimation). The core claim is reproduced: calibrated keypoint uncertainty sets produce pose uncertainty bounds with 1.0 coverage (reduced synthetic benchmark), joint log-volume 11.93 nats vs baseline 14.43 nats (1.21× tighter), and SOS2 hierarchy tightening to 5.58 nats (2.14× tighter than first-order).

## Issues Found

### Critical (fixed)
- **Train/test primary metric differentiation**: The original setup had coverage as the primary metric for both train and test slices, but coverage was 1.0 everywhere (synthetic conformal radii are conservative). This meant the test slice provided no anti-shortcut signal.
- **Fix**: Created separate hidden experiments (`synthetic_pose_uncertainty_alpha01_hidden`, `synthetic_pose_uncertainty_alpha04_hidden`) that use `joint_log_volume_nats` as the primary metric instead. Train validates correctness (coverage), test validates efficiency (compactness).

### Minor
- **Rotation volume saturation**: The reduced benchmark saturates rotation_volume at 3053628.059 (near 90° cap). Coefficient is -0.02 so minimal scoring impact.

### Cosmetic
- **Solve time scale**: Reference vs reproduced times differ due to Python/CVXPY vs Julia/MOSEK implementations.

## Fixes Applied
- Added hidden experiments to `scoring/reference.json` with weight 0.001 and `joint_log_volume_nats` as primary metric
- Renamed experiments in `scoring/scores_test.json` to use `_hidden` suffix
- Updated `scripts/evaluate_test.sh` to default to hidden experiment name
- All validation checks now pass

## Final Judgment
The workspace is ready to serve as a gym. The train/test split now differentiates: train validates coverage correctness, test validates compactness efficiency.

- Milestone: secondary_claims
- Ready for gym use: yes
- Confidence: high
- Key limitation: synthetic-only benchmark; real LM-O/YCB-V/CAST not available

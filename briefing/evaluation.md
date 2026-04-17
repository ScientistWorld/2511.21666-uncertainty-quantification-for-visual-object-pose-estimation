# Evaluation Protocol

## Primary Metric: Pose Coverage
The percentage of test poses where the ground truth (R_gt, t_gt) is inside the computed ellipsoid:
- Generate N test problems with known ground truth
- Run SLUE to compute ellipsoid H for each
- Check if (x_gt - x_center)^T H (x_gt - x_center) ≤ 1
- Coverage = count / N

A valid uncertainty bound should achieve coverage ≥ the conformal confidence level (e.g., 90% for α=0.1).

## Secondary Metrics
- **Translation ellipsoid volume**: (4π/3) / √det(H_t) where H_t is the translation marginal
- **Rotation ellipsoid volume**: (4π/3) × θ₁ × θ₂ × θ₃ (in degrees), clipped to 90°
- **Runtime**: milliseconds per frame
- **Joint ellipsoid compactness**: negative half log det(H), written as `joint_log_volume_nats` in `scores.json`. It is useful for reduced-benchmark comparisons but is not normalized against paper values because the paper does not report it directly.

## Baseline Comparison
Compare SLUE against:
- **Spherical bounds**: Fix the 12D pose ellipsoid shape as identity and optimize only radius with the same constraints
- The spherical bound is a reusable reduced-benchmark sanity baseline, not an exact reimplementation of the paper's RANSAG/GRCC baselines, which solve rotation and translation bounds separately

## Test Data
Use synthetic pose estimation problems:
- 8 fixed keypoints on a cuboid object
- Standard camera intrinsics (K = [[600, 0, 320], [0, 600, 240], [0, 0, 1]])
- Noise level: 5 pixels std dev
- Confidence levels: alpha=0.1 and alpha=0.4 in the packaged run
- Keypoint radii: split-conformal calibration on held-out synthetic examples
- Center pose: lightweight PnP least-squares estimate from noisy keypoints

## Success Criteria
1. Coverage ≥ 85% (SLUE guarantees outer bounds, so coverage should be conservative)
2. Finite translation and rotation volumes from successful solver outputs
3. Method runs without errors on synthetic test cases
4. Volume comparisons and joint-shape diagnostics indicate whether the reduced benchmark also supports the paper's tightness claim

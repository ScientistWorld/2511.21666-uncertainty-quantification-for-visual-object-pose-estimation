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

## Baseline Comparison
Compare SLUE against:
- **Spherical bounds**: Fix ellipsoid shape as identity, optimize only radius (RANSAG-style)
- SLUE should achieve smaller volume (tighter bounds) at the same coverage level

## Test Data
Use synthetic pose estimation problems:
- 8 keypoints on a random object shape
- Standard camera intrinsics (K = [[600, 0, 320], [0, 600, 240], [0, 0, 1]])
- Noise level: 5 pixels std dev
- Keypoint radii: split-conformal calibration on held-out synthetic examples
- Center pose: lightweight PnP least-squares estimate from noisy keypoints

## Success Criteria
1. Coverage ≥ 85% (SLUE guarantees outer bounds, so coverage should be conservative)
2. Translation volume is smaller than baseline spherical bound
3. Method runs without errors on synthetic test cases

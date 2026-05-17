# Evaluation Protocol

## Primary Metric: Pose Coverage
The percentage of test poses where the ground truth `(R_gt, t_gt)` is inside the computed uncertainty bound:
- Generate N test problems with known ground truth
- Run a candidate method to produce a bound for each problem
- Check the bound's containment predicate on the ground-truth pose
- Coverage = count / N

A valid uncertainty bound should achieve coverage close to the requested confidence level (e.g., about 90% for alpha=0.1).

## Secondary Metrics
- **Translation ellipsoid volume**: (4π/3) / √det(H_t) where H_t is the translation marginal
- **Rotation ellipsoid volume**: (4π/3) × θ₁ × θ₂ × θ₃ (in degrees), clipped to 90°
- **Joint compactness**: a log-volume diagnostic written as `joint_log_volume_nats` in `scores.json`. It is useful for reduced-benchmark comparisons but is not normalized against paper values because the paper does not report it directly.
- **Solver diagnostics**: wall-clock solve times may be logged in method artifacts for debugging, but they are not scored because they depend on hardware and solver installation details.

## Baseline Comparison
Compare candidate methods against the saved reference methods in `scores.json`. The included reduced-benchmark baseline is a simple fixed-shape uncertainty bound; it is intended as a sanity check that the evaluator rewards compact bounds, not as a complete reproduction of every baseline in the paper.

## Test Data
Use synthetic pose estimation problems:
- 8 fixed keypoints on a cuboid object
- Standard camera intrinsics (K = [[600, 0, 320], [0, 600, 240], [0, 0, 1]])
- Noise level: 5 pixels std dev
- Confidence levels: alpha=0.1 and alpha=0.4 in the packaged run
- Keypoint radii: calibrated on held-out synthetic examples
- Center pose: lightweight PnP least-squares estimate from noisy keypoints

## Success Criteria
1. Coverage ≥ 85% on the alpha=0.1 synthetic benchmark
2. Finite translation and rotation volumes from successful solver outputs
3. Method runs without errors on synthetic test cases
4. Volume comparisons and joint-shape diagnostics indicate whether the reduced benchmark rewards tight uncertainty bounds after coverage is maintained

# Problem: 6D Pose Uncertainty Estimation from Noisy Keypoints

## Task
Given 2D pixel locations of object keypoints, per-keypoint error bounds, known 3D keypoint locations on the object, and camera intrinsics, estimate a compact uncertainty set around a 6D pose center. The uncertainty set should contain the true object pose with high empirical coverage while remaining as tight and fast to compute as possible.

## Input
- **2D keypoint detections**: pixel locations y_i ∈ ℝ² (in homogeneous form y_i ∈ ℝ³) for N keypoints
- **Keypoint uncertainty bounds**: r_i > 0 such that ||ε_i||_∞ ≤ r_i with probability ≥ 1-α_i, where ε_i is the noise on keypoint i
- **3D model keypoints**: canonical 3D positions b_i ∈ ℝ³ of each keypoint in the object frame
- **Camera intrinsics**: K ∈ ℝ³ˣ³

## Output
A prediction file containing, for each test problem, a pose-uncertainty bound centered at the provided pose estimate `(R_bar, t_bar)`. The packaged evaluator accepts joint or separated ellipsoidal bounds and checks whether the ground-truth pose lies inside the returned bound.

## Success Metric
- **Coverage**: fraction of test cases where the ground-truth pose lies inside the returned uncertainty bound.
- **Compactness**: smaller translation, rotation, and joint volumes indicate tighter uncertainty.
- **Success rate**: methods should return usable bounds for the evaluation cases. Wall-clock runtime may be logged for diagnostics but is not a scored metric.

## Evaluation Protocol
1. Generate synthetic pose estimation problems with known ground truth
2. Apply a candidate method to compute pose-uncertainty bounds
3. Measure coverage and volume metrics
4. Compare against saved baseline outputs and prior reproduced scores

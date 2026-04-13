# Problem: 6D Pose Uncertainty Estimation from Noisy Keypoints

## Task
Given an RGB image of an object, extract 2D pixel locations of object keypoints (e.g., using a learned detector), each with an uncertainty bound (e.g., from conformal prediction). From this information, estimate an **ellipsoidal uncertainty bound** on the object's 6D pose (rotation + translation) that is guaranteed to contain the true pose with high probability.

## Input
- **2D keypoint detections**: pixel locations y_i ∈ ℝ² (in homogeneous form y_i ∈ ℝ³) for N keypoints
- **Keypoint uncertainty bounds**: r_i > 0 such that ||ε_i||_∞ ≤ r_i with probability ≥ 1-α_i, where ε_i is the noise on keypoint i
- **3D model keypoints**: canonical 3D positions b_i ∈ ℝ³ of each keypoint in the object frame
- **Camera intrinsics**: K ∈ ℝ³ˣ³

## Output
An ellipsoid E = { (R, t) : (vec(R)-vec(R̄))^T H_R (vec(R)-vec(R̄)) + (t-t̄)^T H_t (t-t̄) ≤ 1 } that contains the true pose with probability ≥ β, where (R̄, t̄) is a pose estimate.

## Success Metric
- **Coverage**: percentage of test cases where ground truth pose is inside the ellipsoid
- **Volume**: smaller ellipsoid volume = tighter uncertainty bound (better)
- **Runtime**: algorithm should be fast enough for real-time use

## Evaluation Protocol
1. Generate synthetic pose estimation problems with known ground truth
2. Apply the method to compute ellipsoid bounds
3. Measure coverage and volume metrics
4. Compare against baselines (e.g., spherical bounds)

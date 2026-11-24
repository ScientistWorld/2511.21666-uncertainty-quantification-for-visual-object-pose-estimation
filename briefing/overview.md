# SLUE: S-Lemma Uncertainty Ellipsoid Estimation

## Paper
"Uncertainty Quantification for Visual Object Pose Estimation"
Shaikewitz, Georgiou, Carlone (MIT), arXiv:2511.21666 (2025)

## What It Does
Given noisy 2D keypoint detections of an object in an RGB image, SLUE computes an **ellipsoidal uncertainty bound** on the object's 6D pose (rotation + translation) that is **statistically guaranteed** to contain the true pose with high probability.

## Why It Matters
Existing pose estimators give a single point estimate with no uncertainty quantification. SLUE adds rigorous, distribution-free uncertainty bounds — no need to assume Gaussian noise or other distributional assumptions. It uses conformal prediction to get keypoint uncertainty bounds, then propagates these to pose uncertainty.

## Core Method
1. **Input**: Noisy 2D pixel keypoint detections y_i with infinity-norm uncertainty bounds r_i, 3D model keypoints b_i, camera intrinsics K
2. **Constraints**: Each keypoint gives chirality constraint (depth > 0) and 4 backprojection inequalities, total 5N quadratic constraints
3. **S-Lemma Relaxation**: Maximize log det(H) subject to the generalized S-lemma LMI `W(H) ⪯ Σ_i λ_i A_i + Σ_j μ_j Q_j`, giving a minimum-volume ellipsoidal outer bound under the relaxation
4. **Output**: Ellipsoid matrix H (12×12 in rotation-matrix form, 7×7 in quaternion form), guaranteed to contain true pose with high probability

## Key Innovation vs Prior Work
- RANSAG and GRCC fix ellipsoid shape to sphere, optimize only scale
- SLUE optimizes **directly for ellipsoid shape**, giving 1-2 orders of magnitude tighter translation bounds
- Uses S-lemma generalization (lossy S-lemma for κ=1, SOS hierarchy for κ≥2)

## Results from Paper
- Coverage ~90% at α=0.1 (conservative outer bounds as expected)
- Translation volume: significantly smaller than RANSAG/GRCC at both κ=1 and κ=2
- Runtime: 39ms at κ=1, 548ms at κ=2 (fastest among all methods)
- Tested on LM-O, YCB-V, and CAST datasets

## Reproduction Scope
- Synthetic substitute for LM-O / YCB-V / CAST: an 8-corner cuboid at ~1 m, 5 px keypoint noise,
  conformal radii at alpha = 0.1 and 0.4, least-squares PnP centre.
- Reference: second-order SLUE (quaternion, joint ellipsoid) with an exact containment certificate;
  first-order SLUE (rotation-matrix form, with the authors' product constraints) and fixed-shape
  spheres are the evaluator's baselines; the split objective (App. E-C) is the known better variant.
- CLARABEL instead of MOSEK; certificates are polished when the solver is inaccurate.
- Not reproduced: the real datasets and detectors, RANSAG / GRCC themselves, third-order relaxations.

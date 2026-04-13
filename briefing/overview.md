# SLUE: S-Lemma Uncertainty Ellipsoid Estimation

## Paper
"Uncertainty Quantification for Visual Object Pose Estimation"
Shaikewitz, Georgiou, Carlone (MIT), arXiv:2511.21666 (2025)

## What It Does
Given noisy 2D keypoint detections of an object in an RGB image, SLUE computes an **ellipsoidal uncertainty bound** on the object's 6D pose (rotation + translation) that is **statistically guaranteed** to contain the true pose with high probability.

## Why It Matters
Existing pose estimators give a single point estimate with no uncertainty quantification. SLUE adds rigorous, distribution-free uncertainty bounds — no need to assume Gaussian noise or other distributional assumptions.

## Core Innovation
The paper develops a **sum-of-squares S-lemma relaxation hierarchy** to efficiently compute the minimum-volume ellipsoid that outer-bounds the set of poses consistent with bounded keypoint noise. This is:
- Statistically rigorous (coverage guarantees from conformal prediction)
- Computationally fast (39ms at κ=1, 548ms at κ=2)
- More expressive than prior spherical bounds (significantly smaller volume)

## Results
- On LM-O dataset: SLUE produces translation bounds 1-2 orders of magnitude smaller than RANSAG/GRCC baselines
- Runtime: fastest among all methods (39ms at κ=1 vs 238ms for RANSAG at κ=1)
- Coverage: ~90% at α=0.1 (conservative outer bounds as expected)

## Reproduction Scope
- Implemented 2D SLUE demo (verified working)
- Implemented 6D pose SLUE (rotation matrix + quaternion forms)
- Using synthetic data instead of paper datasets (LM-O, YCB-V, CAST)
- Using CLARABEL solver instead of MOSEK (open-source alternative)

# Research Direction

## Research Problem
This paper addresses the problem of quantifying uncertainty in 6D object pose estimation from monocular RGB images. Given 2D keypoint detections with bounded noise, the goal is to compute an uncertainty set that contains the true object pose with high probability. The paper focuses on distribution-free uncertainty — no distributional assumptions on the noise.

## Core Contribution
The paper's key contribution is **SLUE: S-Lemma Uncertainty Ellipsoid estimation**, which:
1. Derives pose uncertainty constraints from bounded keypoint noise (infinity-norm)
2. Uses the S-Lemma to formulate a convex semidefinite program (SDP) for the minimum-volume bounding ellipsoid
3. Extends to an SOS relaxation hierarchy guaranteed to converge to the true minimum volume
4. Projects the joint ellipsoid to interpretable translation and orientation bounds

The scientist must work within this S-Lemma / SOS relaxation framework.

## Approach Scope
The scientist may work on improving:
- **Relaxation tightness**: Higher-order SOS relaxations (κ > 2), different constraint formulations, or tighter S-Lemma relaxations. The current second-order quaternion SOS improves the direct joint log-volume objective, but its projected marginal volumes still need numerical work.
- **Numerical stability**: Better solvers, preprocessing, or regularizations that improve SDP solution quality (SCS gives `optimal_inaccurate` for the SOS2 formulation)
- **p=Inf product lift**: Making the redundant backprojection-product constraints stable with an open-source solver
- **Ellipsoid representation**: Quaternion vs. rotation matrix parameterization, alternative marginalization schemes
- **Runtime**: Faster SDP formulations, chordal decomposition, sparse SOS hierarchies (TSSOS-style)
- **Coverage guarantees**: Improving the empirical coverage rate closer to the theoretical 1-alpha bound

## Out of Bounds
- Replacing the S-Lemma SDP with a sampling-based approach (e.g., Monte Carlo, particle filter)
- Using a learned uncertainty model instead of the conformal keypoint bounds
- Changing the keypoint detection frontend
- Swapping the pose estimator for a different model
- Using 2-norm keypoint bounds as a substitute for infinity-norm (changes the constraint structure)
- Computing a spherical bound instead of an ellipsoidal one (that's the baseline, not an improvement)
- Switching to a fundamentally different uncertainty quantification paradigm (e.g., Bayesian inference, ensemble methods)

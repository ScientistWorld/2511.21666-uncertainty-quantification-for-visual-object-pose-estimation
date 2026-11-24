# SLUE: S-Lemma Uncertainty Ellipsoid Estimation

## Core Idea
Use the S-lemma (a classical result in convex optimization) to compute the minimum-volume ellipsoid that outer-bounds the set of poses consistent with noisy keypoint detections.

## Key Insight
The keypoint uncertainty constraints can be written as quadratic inequalities in the pose variables (rotation matrix vec(R) ∈ ℝ⁹ and translation t ∈ ℝ³). The SO(3) constraint (R ∈ SO(3)) is also a set of quadratic equality constraints. Together, these define a **semialgebraic set** — a set defined by polynomial inequalities.

## S-Lemma Relaxation (First Order)
The S-lemma states that for a single quadratic constraint, the primal (checking if one quadratic is ≤ 0 implies another is ≤ 0) and its dual (there exists λ ≥ 0 such that W ≼ λ A) are equivalent. For multiple constraints, the generalized S-lemma gives only a relaxation.

The bounding ellipsoid problem is:
- Maximize log det(H) (minimize volume)
- Subject to the generalized S-lemma LMI:
  W(H) ⪯ Σ_i λ_i A_i + Σ_j η_j Q_j, with λ_i ≥ 0 for inequalities and free η_j for equalities

Where W(H) encodes the ellipsoid constraint (x-center)^T H (x-center) ≤ 1.

This becomes a **semidefinite program (SDP)** with:
- H: 12×12 PSD matrix (rotation matrix form) or 7×7 (quaternion form)
- λ: non-negative multipliers for inequality constraints (chirality + backprojection)
- η: free multipliers for equality constraints (SO(3) constraints)

## Implementation Steps
1. **Build constraint matrices**: Convert chirality and backprojection constraints into quadratic form [1; r; t]^T A_i [1; r; t] ≤ 0
2. **Add SO(3) constraints**: 15 equality constraints encoding R ∈ SO(3)
3. **Add the translation prior** ||t||^2 <= tbound (tbound = 100, the authors' default) so the set is compact
4. **Solve SDP**: Max log det(H) subject to the S-lemma LMI
5. **Marginalize**: Project the joint ellipsoid to translation and rotation marginals

## Extensions
- **Split first-order bounds**: Solve the same S-lemma relaxation twice, once for a rotation-only log det(H_r) objective and once for a translation-only log det(H_t) objective, matching the paper's Appendix E-C ablation.
- **Second-order relaxation**: Use the sum-of-squares (SOS) hierarchy with polynomial multipliers for tighter bounds. The paper's notation defines `κ + 1` as the relaxation order; this workspace names methods by the visible order, e.g. first order and second order.
- **Quaternion form**: Reduce variables from 12 to 7 by representing rotation as a unit quaternion

## Reference implementation in this gym
- `method/predict.py` (entry `slue_quat_order2`): joint second-order SLUE in quaternion form
  (Prop. 5, kappa = 1, App. D), solved with CLARABEL in centred, scaled coordinates. The SDP
  multipliers (inequality Gram matrices L_i, equality multiplier, remainder Gram G with a small
  PSD margin) are emitted as the containment certificate the evaluators check. If the solver
  returns an inaccurate certificate, the shape is kept and the scale and multipliers are
  re-solved as a linear SDP ("polish"); if no certified second-order bound is found, the
  certified first-order rotation-matrix bound is returned instead.
- Variants (`SLUE_VARIANT`): `sos2_split` (App. E-C at order 2), `order1` (first order with the
  pairwise backprojection products the authors' code adds for p = inf), `order1_noprod`.
- Translation prior: tbound = 100 (the authors' code default), fixed by the evaluator.

## Paper Reference
Shaikewitz, Georgiou, Carlone. "Uncertainty Quantification for Visual Object Pose Estimation." arXiv:2511.21666 (2025).

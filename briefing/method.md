# Paper's Method

## Key Contribution

SLUE (S-Lemma Uncertainty Ellipsoid estimation) — a convex optimization method to compute the minimum-volume ellipsoidal outer bound on object pose uncertainty, given high-probability bounds on 2D keypoint detections in a monocular image. The method has a sum-of-squares (SOS) relaxation hierarchy guaranteed to converge to the true minimum-volume ellipsoid.

## Approach

The method has three key stages:

### Stage 1: Keypoint Uncertainty Sets
From an RGB image, detect pixel locations of object keypoints (e.g., corners of a known 3D model). Use conformal prediction to obtain uncertainty sets (norm-balls) around each detection that contain the ground truth keypoint with probability at least 1-α. This paper uses infinity-norm (square axis-aligned) uncertainty sets for computational efficiency.

### Stage 2: Pose Uncertainty Constraint Set
Each keypoint uncertainty set implies a set of constraints on the object pose (rotation R ∈ SO(3) and translation t ∈ ℝ³). Combining all keypoint constraints and the chirality constraint (keypoints must be in front of the camera) yields a non-convex pose uncertainty constraint set (𝒫_∞). The ground truth pose is contained in this set with probability at least β.

The constraints can be written in quadratic form as a set of N quadratic inequalities (backprojection + chirality) plus 15 quadratic equality constraints (rotation matrix orthonormal properties).

### Stage 3: Minimum-Volume Bounding Ellipsoid via S-Lemma
The pose uncertainty constraint set (𝒫_∞) is non-convex and implicit. The goal is to find the minimum-volume ellipsoid centered at a pose estimate (R̄, t̄) that outer-bounds 𝒫_∞.

The key insight is the S-Lemma from convex optimization: the condition "ellipsoid contains 𝒫_∞" can be written as a linear matrix inequality in the ellipsoid matrix H via dual variables (Lagrange multipliers). This yields a semidefinite program (SDP):

maximize: log det(H)
subject to: W(H) ≼ Σ λᵢ Aᵢ + Σ μⱼ Qⱼ, λᵢ ≥ 0

where W(H) is the ellipsoid matrix and Aᵢ, Qⱼ are the constraint matrices.

A sum-of-squares (SOS) relaxation hierarchy generalizes this to polynomial dual variables, improving the bound tightness while maintaining convexity. The hierarchy converges to the true minimum-volume ellipsoid as the relaxation order increases.

### Marginalization
The joint ellipsoid in (rotation, translation) is projected to separate:
- A translation ellipsoid (simple orthogonal projection)
- An axis-angle orientation ellipsoid (using Rodrigues' rotation formula)

## Main Claims

1. **Primary claim**: SLUE produces substantially tighter translation uncertainty bounds than RANSAG and GRCC — often smaller by multiple orders of magnitude — because it optimizes for the ellipsoid's shape rather than just its scale.

2. **Secondary claims**:
   - Angular bounds are competitive with baselines
   - SLUE is significantly faster (39ms at κ=1, 548ms at κ=2) than RANSAG (238ms / 3671ms) and GRCC (36531ms)
   - Coverage guarantees hold empirically on real datasets
   - The SOS hierarchy converges to the minimum-volume bound at low relaxation orders

# Overview

- **Paper ID:** 2511.21666
- **Title:** Uncertainty Quantification for Visual Object Pose Estimation
- **Domain:** Robotics / Computer Vision — 6D Object Pose Estimation with Rigorous Uncertainty Quantification
- **TL;DR:** SLUE uses the S-Lemma from convex optimization to compute minimum-volume ellipsoidal uncertainty bounds on 6D object pose from monocular RGB keypoint detections, producing tighter bounds than prior work while remaining statistically rigorous.

## Short Summary

Given an RGB image of a known object and noisy 2D keypoint detections with uncertainty sets, SLUE computes an ellipsoidal uncertainty bound on the object's 6D pose (3D translation + 3D rotation) that is guaranteed to contain the true pose with high probability. The key innovation is reformulating the minimum-volume bounding ellipsoid problem as a semidefinite program via a generalization of the S-Lemma, enabling direct optimization over the ellipsoid's shape rather than just its scale. A sum-of-squares relaxation hierarchy provides even tighter bounds. The ellipsoid is marginalized to separate translation and orientation bounds for interpretability. Evaluated on three real-world datasets, SLUE produces substantially smaller translation bounds than prior distribution-free methods.

## Key Results

- **Translation bounds**: SLUE produces orders-of-magnitude smaller translation ellipsoid volumes than RANSAG and GRCC on LM-O, YCB-V, and CAST datasets
- **Angular bounds**: SLUE is competitive with RANSAG/GRCC at second-order relaxation
- **Runtime**: 39ms at κ=1 and 548ms at κ=2 (vs. 238ms/3671ms for RANSAG and 36531ms for GRCC)
- **Coverage**: Empirically achieves ~90% coverage at α=0.1 across datasets, consistent with the statistical guarantee

---

# Problem Definition

What problem does this paper address? Write this so that someone with no knowledge of the paper can understand what needs to be solved and how success is measured.

Do NOT describe the paper's method or solution here — only the problem itself. Think about if a future scientist agent try to solve this problem from scratch without knowing what approach the paper took. If you leak the solution, you compromise the benchmark.

## Research Question

Given an RGB image of a known object and pixel-level detections of semantic keypoints on that object (e.g., corners, edges of a 3D model projected into the image), how can we compute a rigorous, interpretable uncertainty bound on the object's 6D pose (3D position + 3D orientation) that is statistically guaranteed to contain the true pose with high probability?

## Why It Matters

A single pose estimate is insufficient for safe robotics: an autonomous vehicle must reason differently about a traffic cone that might be 1m away versus 5m away. Without rigorous uncertainty, downstream planners cannot make safety-critical decisions. Existing approaches either lack statistical guarantees or make overly conservative assumptions.

## Success Criteria

A successful solution should:
1. Produce an **uncertainty set** (not just a point estimate) that contains the true 6D pose with a specified probability
2. The uncertainty set should be **interpretable** — easily decomposable into separate translation and orientation bounds
3. The uncertainty set should be **as tight as possible** — smaller bounds are better, as overly conservative bounds are less useful for planning and control
4. The method should work with **monocular RGB images** (single camera, no depth or stereo)
5. The method should be **distribution-free** — no assumptions about noise distributions (e.g., Gaussian) should be required

---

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

---

# Evaluation

How success is measured. Describe only the metrics, targets, and evaluation procedure — do NOT describe the paper's method or how they achieved these results. Think of this as a general evaluation protocol for other scientists trying to solve the same problem, where they should not see this paper's solution.

## Metrics

Two key metrics are used:

### 1. Pose Uncertainty Bound Volume (Lower is Better)
The volume of the pose uncertainty ellipsoid, computed as:
- **Translation ellipsoid volume**: (4π/3) × log(det(H_t)), where H_t is the translation ellipsoid matrix
- **Rotation ellipsoid volume**: (4π/3) × θ₁ × θ₂ × θ₃, where θᵢ are the principal axes of the orientation ellipsoid (in degrees, clipped to 90°)

Lower volume means tighter uncertainty bounds — more useful for downstream decision-making.

### 2. Pose Coverage (Higher is Better)
The percentage of test images where the ground truth pose falls within the computed uncertainty ellipsoid. For a method claiming 90% coverage at confidence α=0.1, the coverage should be approximately 90%.

## Baselines and Targets

The paper compares against two distribution-free pose uncertainty methods:
- **RANSAG** (Yang and Pavone, 2023): Uses spherical outer bounds with 2-norm keypoint uncertainty
- **GRCC** (Tang et al., 2024): Uses generalized Chebyshev center with 2-norm keypoint uncertainty

Both baselines fix the ellipsoid shape and optimize only for scale.

Paper-reported translation bound volumes (CDF comparisons, Figure 6 in paper):
- On LM-O (LineMOD-Occlusion): SLUE-1 and SLUE-2 produce substantially smaller translation bounds than RANSAG-1, RANSAG-2, and GRCC-2
- On YCB-V: Same trend — SLUE produces tighter bounds
- On CAST: Same trend — SLUE produces tighter bounds

Paper-reported angular bounds:
- SLUE significantly outperforms RANSAG at first-order relaxation
- SLUE is competitive with RANSAG/GRCC at second-order

## Evaluation Protocol

1. **Datasets**: Three real-world datasets are used:
   - LineMOD-Occlusion (LM-O): 8 tabletop objects, 6190 images
   - YCB-Video (YCB-V): 21 objects, 3256 BOP-subset images
   - CAST drone tracking: Aerial tracking of racecar, 1691 images

2. **Keypoint extraction**: A learned keypoint detector is used to find pixel locations of object keypoints. Keypoint uncertainty bounds are obtained via split conformal prediction on a calibration set.

3. **Confidence level**: Primary results use α=0.1 (90% confidence). Secondary results at α=0.4.

4. **Comparison**: Methods are compared by plotting the CDF of ellipsoid volumes across all test images. A method with more of its CDF mass on the left (smaller volumes) is better.

5. **Coverage validation**: Coverage should be checked to ensure the uncertainty sets actually contain the ground truth with approximately the claimed probability.

---

# Reproduction Log

### Iteration 1: MiniMax-M2.7
- **Milestone**: `method_runs` | **Status**: error
- **Working time**: 1.2h | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

### [2026-04-07 22:00] - none
- Just started reproduction work
- Read the paper and identified key components

### [2026-04-08] - method_runs
- SLUE implementation: SDP-based minimum-volume ellipsoid via S-Lemma.
- SO(3) constraints: 15 quadratic equality constraints (Q1-Q15).
- Inequality constraints: chirality (depth>=0) + backprojection bounds.
- CLARABEL solver with tolerances: tol_gap=5e-3, tol_feas=1e-5.
- Scripts: evaluate on 20 synthetic problems, produce scores.json.

### [2026-04-08] - method_runs (constraint fixes)
- CRITICAL: Chirality kron(e3,b_i) not kron(b_i,e3).
- CRITICAL: Backproj deviation reshape row-major not col-major flatten.
- CRITICAL: Upper/lower bounds: +r_i*depth not -r_i*depth.
- CLARABEL: tol_gap=5e-3, tol_feas=1e-5 (previous were too loose).

### [2026-04-08 03:30] - method_runs
- Fixed SO(3) Q matrices Q9=(2,6,1)(3,5,-1)(1,10,-1) and Q13=(9,4,1)(10,3,-1)(1,5,-1). Verified all 15 Q matrices satisfy Q(x_bar)=0 at valid rotations.
- Fixed `make_linear_constraint` sign: removed negation, now uses `0.5*(outer(l,e1)+outer(e1,l))`.
- Added CLARABEL tolerance parameters: `tol_gap_abs=1e-2, tol_gap_rel=1e-2, tol_feas=1e-4, max_iter=500`.
- Solver converges (optimal status) and computes volumes. Translation volumes ~52 for synthetic data.
- Local environment: disk-full on FUSE overlay. Working packages: numpy 1.26.4 + cvxpy 1.6.0 + clarabel 0.11.1 in /usr/local/mypackages.
- Note: ellipsoid tightness (coverage) depends on tolerance/feasibility tradeoffs and will be evaluated in container.

</details>

### Iteration 1: MiniMax-M2.7
- **Milestone**: `method_runs` | **Status**: done
- **Working time**: 3.0h | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

### [2026-04-07 22:00] - none
- Just started reproduction work
- Read the paper and identified key components

### [2026-04-08] - method_runs
- SLUE implementation: SDP-based minimum-volume ellipsoid via S-Lemma.
- SO(3) constraints: 15 quadratic equality constraints (Q1-Q15).
- Inequality constraints: chirality (depth>=0) + backprojection bounds.
- CLARABEL solver with tolerances: tol_gap=5e-3, tol_feas=1e-5.
- Scripts: evaluate on 20 synthetic problems, produce scores.json.

### [2026-04-08] - method_runs (constraint fixes)
- CRITICAL: Chirality kron(e3,b_i) not kron(b_i,e3).
- CRITICAL: Backproj deviation reshape row-major not col-major flatten.
- CRITICAL: Upper/lower bounds: +r_i*depth not -r_i*depth.
- CLARABEL: tol_gap=5e-3, tol_feas=1e-5 (previous were too loose).

### [2026-04-08 03:30] - method_runs
- Fixed SO(3) Q matrices Q9=(2,6,1)(3,5,-1)(1,10,-1) and Q13=(9,4,1)(10,3,-1)(1,5,-1). Verified all 15 Q matrices satisfy Q(x_bar)=0 at valid rotations.
- Fixed `make_linear_constraint` sign: removed negation, now uses `0.5*(outer(l,e1)+outer(e1,l))`.
- Added CLARABEL tolerance parameters: `tol_gap_abs=1e-2, tol_gap_rel=1e-2, tol_feas=1e-4, max_iter=500`.
- Solver converges (optimal status) and computes volumes. Translation volumes ~52 for synthetic data.
- Local environment: disk-full on FUSE overlay. Working packages: numpy 1.26.4 + cvxpy 1.6.0 + clarabel 0.11.1 in /usr/local/mypackages.
- Note: ellipsoid tightness (coverage) depends on tolerance/feasibility tradeoffs and will be evaluated in container.

</details>

### Iteration 1: MiniMax-M2.7
- **Milestone**: `none` | **Status**: done
- **GPU**: 0.0h

### Iteration 2: glm-5.1
- **Milestone**: `none` | **Status**: done
- **GPU**: 0.0h


---

# Reproduction Milestones

**Current: none**

## Stop Justification
- Completed at milestone `none`.

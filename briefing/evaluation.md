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

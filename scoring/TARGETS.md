# Evaluation Targets

This paper proposes SLUE: a method for computing ellipsoidal uncertainty bounds on 6D object pose from monocular RGB images with keypoint detections.

## Primary: translation_bound_volume
The main contribution is tighter translation uncertainty bounds compared to prior work (RANSAG, GRCC) which use spherical bounds. Lower volume = tighter bound = better.
- **Metric**: mean translation ellipsoid volume on synthetic cube dataset (log-det scale, see eval/evaluate.py)
- **Direction**: lower is better
- **Evaluation**: Run SLUE (kappa=0, first-order S-Lemma) and spherical baseline on 20 synthetic problems. Compare mean translation volumes.

## Primary: angular_bound_volume
Secondary comparison: angular uncertainty bounds should also be tighter than spherical baseline.
- **Metric**: mean angular ellipsoid volume in deg^3 (see eval/evaluate.py)
- **Direction**: lower is better
- **Evaluation**: Same 20 synthetic problems.

## Constraint: pose_coverage
The uncertainty ellipsoid must contain the ground truth pose with approximately the claimed probability (1-alpha coverage at confidence alpha=0.1).
- **Metric**: percentage of GT poses inside the ellipsoid
- **Direction**: higher is better (target ~90% at alpha=0.1)
- **Note**: First-order (kappa=0) S-Lemma may have lower coverage due to duality gap. This is expected.

## Ablation: spherical_vs_ellipsoidal
The key ablation: ellipsoidal bounds (SLUE) must be smaller volume than spherical bounds (baseline) for the same coverage guarantee. This demonstrates that optimizing ellipsoid shape directly (vs. fixing shape to sphere) is the key innovation.
- **Metric**: ratio of SLUE translation volume / spherical translation volume
- **Direction**: lower is better (< 1.0 means SLUE is tighter)
- **Evaluation**: Compare SLUE and SphericalBaseline volumes on the same problems.

## Ablation: solve_time
SLUE should be computationally tractable (under 1 second per problem for kappa=0).
- **Metric**: mean solve time in seconds
- **Direction**: lower is better
- **Evaluation**: Time the SLUE solve() calls.

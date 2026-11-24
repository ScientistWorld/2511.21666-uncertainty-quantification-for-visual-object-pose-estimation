# Problem: certified 6D pose-uncertainty bounds from bounded keypoint noise

## Task
A camera with known intrinsics K observes a known rigid object. For each of N semantic
keypoints (3D model points b_i) a detector reports a pixel location y_i, and a calibrated
bound r_i says the true projection lies inside the axis-aligned box ||y_i - proj_i||_inf <= r_i
(with probability 1 - alpha per keypoint, from split conformal calibration). A pose estimate
(R_bar, t_bar) is given.

All poses (R, t) that reproject every keypoint inside its box, in front of the camera, and
within a fixed translation prior ||t||^2 <= tbound form the **pose constraint set P_inf**.
It is implicit, non-convex and possibly multi-modal. The task is to return, for every
problem, an **ellipsoidal outer bound of P_inf centred at the given pose estimate**, as
small as possible, together with a **proof** (a polynomial certificate) that it contains P_inf.

## Input (one file per call, written by the evaluator)
`bash scripts/predict.sh <problems.json> <predictions.json>` receives
```
{"split": ..., "alpha": 0.1 | 0.4, "tbound": 100.0,
 "problems": [{"id", "y": 3xN pixel keypoints (homogeneous), "r": N radii (px),
               "b": 3xN model keypoints (m), "K": 3x3, "R_center": 3x3, "t_center": 3}, ...]}
```
Ground truth is never part of the input.

## Output
```
{"methods": {"<entry name>": {"bounds": [bound or null, one per problem, same order], ...}}}
```
Each bound is a set of ellipsoid pieces in one pose representation (rotation matrix or unit
quaternion) with a containment certificate per piece; the exact format is in
`briefing/evaluation.md`. Every entry in the file is scored.

## What is measured
- **Translation volume** of the bound's translation marginal (m^3, log10) — lower is better.
- **Rotation volume** of its axis-angle marginal (deg^3, axes clipped at 90 deg, log10) — lower is better.
- **Valid-bound rate**: a bound counts only if its certificate verifies against the
  evaluator's own description of P_inf and it contains every pose of P_inf the evaluator knows.

## Data
Synthetic and generated inside the evaluators: an 8-corner cuboid (0.24 x 0.18 x 0.12 m)
about 1 m in front of a 600 px pinhole camera, random orientation, 5 px Gaussian keypoint
noise, per-keypoint radii from 200 calibration images, least-squares PnP pose centre,
alpha = 0.1 and 0.4. `data/synthetic_pose.py` generates development problems with the same
process (its own seeds, optional ground truth). The train slice (`eval/train/`, 24 problems
per alpha) is visible; the hidden test uses 48 different problems per alpha.

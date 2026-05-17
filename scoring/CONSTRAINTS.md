# Scientist Constraints

These constraints define what must stay fixed when improving this gym. They are written for both improve-mode and from-scratch scientists, so they describe the benchmark contract rather than any particular implementation.

## Pose Center

Use the pose center `(R_bar, t_bar)` provided in each problem record. It is part of the input contract and must not be replaced by a new pose estimator, a learned front end, or a ground-truth-centered bound.

## Keypoint Uncertainty

Use the provided per-keypoint infinity-norm radii `r_i` at the requested confidence level. Do not recalibrate the radii, swap in a different uncertainty model, or use evaluation labels to tune the uncertainty size.

## Data

Use the packaged synthetic benchmark settings: 8 fixed cuboid object keypoints, object scale 0.12 m, the standard camera model, 5.0 pixel noise standard deviation, alpha values 0.1 and 0.4, and the fixed calibration/evaluation seeds used by the scripts. Do not change the data distribution, keypoint count, object geometry, camera intrinsics, noise level, or train/test split when reporting comparable scores.

## Output Contract

Produce saved prediction artifacts consumed by `scripts/evaluate.sh`. Each method entry must provide per-problem pose uncertainty bounds centered at the supplied pose estimate, with the same problem identifiers and metadata used by the evaluator. Bounds that fail to evaluate, silently omit examples, or use ground truth at prediction time are invalid.

## Permitted Research Scope

Scientists may improve how valid pose-uncertainty bounds are computed, represented, or numerically stabilized, as long as the same inputs, data, confidence levels, and output contract are preserved. Improvements should reduce uncertainty volume while maintaining coverage and successful evaluation.

## Out of Bounds

- Using ground truth poses during prediction
- Changing the pose center, keypoint radii, data generator, or evaluation split
- Training a learned uncertainty model on evaluation labels
- Reporting tiny bounds that do not preserve coverage
- Optimizing for wall-clock speed as a scored objective

# Experiment Overview

Every experiment asks the same question at one confidence level: given bounded keypoint
observations of a known object and a pose estimate, how small an ellipsoidal pose-uncertainty
set can a method return while *proving* that it contains every pose consistent with the
observations? Proof means a polynomial certificate that the evaluator checks exactly against
its own description of that pose set; sampled or estimated bounds do not count. Methods are
compared on the volume of the translation part and of the rotation (axis-angle) part of the
set, and must keep a valid, certified bound on (almost) every problem.

## synthetic_pose_uncertainty_alpha01 (train, visible) / synthetic_pose_uncertainty_alpha01_hidden (test)
Keypoint boxes calibrated for 90% per-keypoint coverage. The pose set is larger here and is
sometimes multi-modal (it can contain poses rotated far from the estimate), so a valid bound
must stay conservative where the observations are ambiguous. This is the main setting.

## synthetic_pose_uncertainty_alpha04 (train, visible) / synthetic_pose_uncertainty_alpha04_hidden (test)
Keypoint boxes calibrated for 60% per-keypoint coverage: smaller boxes, smaller pose sets,
much tighter achievable bounds. It checks that a method's advantage holds when the
uncertainty is small, and is weighted lower than alpha = 0.1.

Scored metrics in every experiment: `log10_translation_volume` (lower is better),
`log10_rotation_volume` (lower is better), `valid_bound_rate` (higher is better; an entry
below 0.95 is failed in every metric). The two evaluator-owned comparison entries are a
first-order shape-optimised bound and a fixed-shape (spherical) bound of the same set.

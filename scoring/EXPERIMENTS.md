# Experiment Overview

## synthetic_pose_uncertainty

Tests whether bounded 2D keypoint uncertainty can be propagated into a useful 6D pose uncertainty set on a controlled synthetic fixed-object pose benchmark. The experiment measures whether the true pose is covered at the requested confidence level, how large the resulting translation and rotation uncertainty bounds are, and how long each optimization takes.

The experiment includes a fixed-shape spherical sanity baseline and records a non-scored joint-shape diagnostic. The scored quantities remain method-agnostic pose-uncertainty outcomes: coverage, marginal translation/rotation volume, runtime, and solver success.

The experiment may also include the split-bound proposed variant. That variant reports independent rotation and translation uncertainty sets, so its coverage means both independent marginal bounds contain the true pose components.

The 24-problem packaged run demonstrates two claims: the joint ellipsoid has lower full-dimensional log-volume than a fixed-shape sphere, and the split-bound ablation gives tighter independent translation bounds than both the projected joint ellipsoid and the spherical sanity baseline.

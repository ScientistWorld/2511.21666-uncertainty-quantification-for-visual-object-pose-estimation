# Evaluation Targets

## synthetic_pose_uncertainty

This is the reduced benchmark for the paper's central claim: calibrated 2D keypoint uncertainty on a fixed synthetic cuboid object should produce a 6D pose uncertainty set that covers the true pose with high probability, while remaining as tight and computationally tractable as possible.

Metrics:
- `coverage`: fraction of evaluation poses contained in the predicted uncertainty set. Higher is better; the alpha=0.1 setting targets about 0.9.
- `translation_volume`: volume of the translation marginal. Lower is better.
- `rotation_volume`: volume of the rotation marginal in degree-cubed units. Lower is better.
- `solve_time_ms`: average solver time per problem. Lower is better.
- `success_rate`: fraction of optimization problems that returned a usable uncertainty set. Higher is better.

The benchmark also includes a fixed-shape spherical sanity baseline. Improvements should maintain calibrated coverage and reduce the scored marginal volumes. `scores.json` also records `_diagnostics.joint_log_det` and `_diagnostics.joint_log_volume_nats` for the full 12D ellipsoid objective; those diagnostics are excluded from `reference.json` because the paper reports marginal pose volumes rather than the raw joint determinant.

`slue_rm_order1_split` is the paper's Appendix E-C split-bound ablation. It solves independent rotation and translation objectives with the same constraints. It is useful for agents that only need marginal pose bounds and for diagnosing whether poor projected marginals come from the joint objective or from the reduced synthetic setup.

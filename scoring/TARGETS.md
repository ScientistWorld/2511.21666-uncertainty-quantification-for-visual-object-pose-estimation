# Evaluation Targets

## synthetic_pose_uncertainty

This is the reduced portable benchmark for the paper's central goal: calibrated 2D keypoint uncertainty should produce a useful 6D pose uncertainty set. The full paper evaluates LM-O, YCB-V, and CAST; this gym currently uses a synthetic fixed-object substitute because the real detector outputs and benchmark assets are not packaged here.

Metrics:
- `coverage`: fraction of evaluation poses contained in the predicted uncertainty set. Higher is better; the alpha=0.1 target is about 0.9.
- `joint_log_volume_nats`: negative half log determinant of the returned shape matrix, used as the full-dimensional compactness metric. Lower is better.
- `translation_volume`: volume of the translation marginal. Lower is better.
- `rotation_volume`: volume of the rotation marginal in degree-cubed units. Lower is better, though the current reduced setup often saturates at the 90-degree cap.
- `solve_time_ms`: average solver time per problem. Lower is better.
- `success_rate`: fraction of optimization problems that returned a usable uncertainty set. Higher is better.

Methods currently scored:
- `slue_rm_order1`: first-order rotation-matrix SLUE.
- `slue_rm_order1_split`: split rotation/translation bound variant.
- `slue_quat_order2`: second-order quaternion SOS variant.
- `spherical_baseline`: fixed-shape spherical sanity baseline.

## relaxation_hierarchy

This experiment tracks whether a higher relaxation order tightens the uncertainty objective, while recording the runtime cost and marginal volumes. The direct scored target is `joint_log_volume_nats` because the current reduced quaternion implementation has noisy marginal projections.

Metrics:
- `joint_log_volume_nats`: lower is better and is the primary metric.
- `translation_volume`: lower is better, but currently diagnostic for SOS2.
- `rotation_volume`: lower is better, but currently diagnostic because of saturation.
- `solve_time_ms`: lower is better and records the cost of tighter relaxations.

This target is not enough by itself to claim the paper's full hierarchy result. A stronger reproduction should improve the marginal translation and rotation volumes too, matching the paper's Table V trend.

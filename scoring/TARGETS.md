# Evaluation Targets

## synthetic_pose_uncertainty

This is the main benchmark for the paper's central claim: calibrated 2D keypoint uncertainty on a fixed synthetic cuboid object should produce a 6D pose uncertainty set that covers the true pose with high probability, while remaining as tight and computationally tractable as possible.

Metrics:
- `coverage`: fraction of evaluation poses contained in the predicted uncertainty set. Higher is better; the alpha=0.1 setting targets about 0.9.
- `translation_volume`: volume of the translation marginal. Lower is better.
- `rotation_volume`: volume of the rotation marginal in degree-cubed units. Lower is better.
- `solve_time_ms`: average solver time per problem. Lower is better.
- `success_rate`: fraction of optimization problems that returned a usable uncertainty set. Higher is better.

Methods tested:
- `slue_rm_order1`: First-order S-lemma (rotation matrix, κ=1) — the paper's default fast method.
- `slue_rm_order1_split`: Appendix E-C split-bound ablation — separate rotation/translation objectives.
- `slue_quat_order2`: Second-order SOS relaxation (quaternion, κ=2) — tighter but ~10× slower.
- `spherical_baseline`: Fixed-shape spherical bound — the baseline from prior work.

## relaxation_hierarchy

This experiment validates the paper's key structural claim: the SOS relaxation hierarchy tightens monotonically with relaxation order. It directly compares first-order (κ=1, rotation matrix) vs second-order (κ=2, quaternion SOS) in terms of joint ellipsoid volume and marginal volumes.

Metrics:
- `translation_volume`: lower is better (primary).
- `rotation_volume`: lower is better.
- `joint_log_volume_nats`: negative half of log-det(H), the direct 12D/7D objective SLUE optimizes. Lower is better.
- `solve_time_ms`: the computational cost of tighter bounds.

The paper's Table V shows κ=2 is roughly 10× tighter in translation and 5× tighter in rotation than κ=1, at ~10× compute cost. Reproducing this tightening pattern is the primary target.

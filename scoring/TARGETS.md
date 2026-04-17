# Evaluation Targets

## synthetic_pose_uncertainty_alpha01

This is the main reduced benchmark for the paper's alpha=0.1 setting. The full paper evaluates LM-O, YCB-V, and CAST; this gym currently uses a synthetic fixed-object substitute because the real benchmark assets and detector outputs are not packaged here.

Scored paper-comparable metrics:
- `coverage`: fraction of evaluation poses contained in the predicted uncertainty set. Higher is better. The paper reports 0.911 for first-order SLUE on LM-O.
- `solve_time_ms`: average solver time per problem. Lower is better. The paper reports 39 ms for first-order SLUE and 548 ms for second-order SLUE on LM-O.

Additional reduced-benchmark diagnostics in `scores.json`:
- `joint_log_volume_nats`: full-dimensional compactness of the returned shape matrix. Lower is better.
- `translation_volume`: volume of the translation marginal. Lower is better.
- `rotation_volume`: volume of the rotation marginal in degree-cubed units. Lower is better, though the current reduced setup often saturates at the 90-degree cap.
- `success_rate`: fraction of optimization problems that returned a usable uncertainty set. Higher is better.

## synthetic_pose_uncertainty_alpha04

This second reduced benchmark checks the same pipeline at alpha=0.4. It is included to test whether the implemented method and evaluation behave consistently across a different confidence level.

Scored paper-comparable metric:
- `coverage`: the paper reports 0.458 for first-order SLUE on LM-O at alpha=0.4.

The same reduced-benchmark compactness, runtime, and success diagnostics are written to `scores.json`, but they are not normalized against paper values because the paper does not report matching synthetic volumes.

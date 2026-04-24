# Evaluation Targets

## synthetic_pose_uncertainty_alpha01

This is the main reduced benchmark for the paper's alpha=0.1 setting. The full paper evaluates LM-O, YCB-V, and CAST; this gym currently uses a synthetic fixed-object substitute because the real benchmark assets and detector outputs are not packaged here.

Paper-reported reference metrics:
- `coverage`: fraction of evaluation poses contained in the predicted uncertainty set. Higher is better. The paper reports 0.911 for first-order SLUE on LM-O.
- `solve_time_ms`: average solver time per problem. Lower is better. The paper reports 39 ms for first-order SLUE, 548 ms for second-order SLUE, 238 ms for first-order RANSAG, and 31 ms for the first-order split ablation on LM-O. Runtime is hardware- and implementation-dependent, so reproduced Python/CVXPY values are diagnostic rather than expected to match exactly.

Additional reduced-benchmark diagnostics in `scores.json`:
- `joint_log_volume_nats`: full-dimensional compactness of the returned shape matrix. Lower is better.
- `translation_volume`: volume of the translation marginal. Lower is better.
- `rotation_volume`: volume of the rotation marginal in degree-cubed units. Lower is better, though the current reduced setup often saturates at the 90-degree cap.
- `success_rate`: fraction of optimization problems that returned a usable uncertainty set. Higher is better.

Scoring priority: coverage and success rate are validity requirements and receive the largest coefficients. Compactness and runtime are rewarded only after those requirements are maintained, which prevents trivial tiny bounds or failed solves from scoring well.

## synthetic_pose_uncertainty_alpha04

This second reduced benchmark checks the same pipeline at alpha=0.4. It is included to test whether the implemented method and evaluation behave consistently across a different confidence level.

Paper-reported reference metric:
- `coverage`: the paper reports 0.458 for first-order SLUE on LM-O at alpha=0.4.

The reduced benchmark writes only the main alpha=0.4 candidate output into `scores.json` because that is the paper-comparable result for this setting. The generated prediction file may contain additional outputs for inspection, but they are not part of the formal alpha=0.4 score because the paper does not report corresponding alpha=0.4 comparison values.

## synthetic_pose_uncertainty_alpha01_hidden

Held-out test slice (indices [1, 3, 4, 6, 7, 8, 11], disjoint from train indices [0, 2, 5, 9, 10]). Primary metric `joint_log_volume_nats` discriminates between methods with similar coverage. The first executed 5/5 split yielded only a negligible compactness gap on the frozen predictions, so this revised split sharpens the anti-shortcut signal without changing the underlying metric family.

## synthetic_pose_uncertainty_alpha04_hidden

Held-out test slice for alpha=0.4. Same design as alpha01_hidden — probes compactness rather than correctness.

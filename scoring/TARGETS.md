# Evaluation Targets

## synthetic_pose_uncertainty_alpha01

This is the main reduced benchmark for the paper's alpha=0.1 setting. The full paper evaluates LM-O, YCB-V, and CAST; this gym currently uses a synthetic fixed-object substitute because the real benchmark assets and detector outputs are not packaged here.

Reference and scoring metrics:
- `coverage`: fraction of evaluation poses contained in the predicted uncertainty set. Higher is better. The paper reports 0.911 for its LM-O alpha=0.1 reference setting.
- `joint_log_volume_nats`: full-dimensional compactness of the returned shape matrix. Lower is better and is the primary train/test ranking signal because the executed reduced split saturates coverage across methods.

Additional reduced-benchmark diagnostics in `scores.json`:
- `translation_volume`: volume of the translation marginal. Lower is better.
- `rotation_volume`: volume of the rotation marginal in degree-cubed units. Lower is better, though the current reduced setup often saturates at the 90-degree cap.
- `success_rate`: fraction of optimization problems that returned a usable uncertainty set. Higher is better.
- `solve_time_ms`: logged for diagnostic comparison only. It is deliberately not present in train/test ranking scores because wall-clock speed depends on hardware and solver installation.

Scoring priority: compactness is rewarded only while coverage and success rate remain visible in the score file as constraints. This prevents trivial tiny bounds or failed solves from being treated as real improvements.

## synthetic_pose_uncertainty_alpha04

This second reduced benchmark checks the same pipeline at alpha=0.4. It is included to test whether the implemented method and evaluation behave consistently across a different confidence level.

Reference and scoring metrics:
- `coverage`: the paper reports 0.458 for its LM-O alpha=0.4 reference setting.
- `joint_log_volume_nats`: primary reduced-benchmark ranking signal, lower is better.

The split benchmark scores every method present in the alpha=0.4 prediction artifact. Coverage is kept as a constraint, but it is not the primary train metric because the real run showed it saturates on this reduced slice.

## synthetic_pose_uncertainty_alpha01_hidden

Held-out test slice (indices [1, 3, 4, 6, 7, 8, 11], disjoint from train indices [0, 2, 5, 9, 10]). Primary metric `joint_log_volume_nats` discriminates between methods with similar coverage. The first executed 5/5 split yielded only a negligible compactness gap on the saved predictions, so this revised split sharpens the anti-shortcut signal without changing the underlying metric family.

## synthetic_pose_uncertainty_alpha04_hidden

Held-out test slice for alpha=0.4. Same design as alpha01_hidden — probes compactness rather than correctness.

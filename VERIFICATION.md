> **Superseded (iteration 11 hardening):** the gym was redesigned — evaluator-owned problems, certified bounds, marginal-volume metrics. See `HARDENING.md`, `briefing/evaluation.md` and `scoring/TARGETS.md` for the current design; the text below describes an earlier state.

# Verification Report

## Initial Assessment

The workspace started at milestone `secondary_claims`. The reproduction implements the SLUE computation and packages a reduced synthetic pose-uncertainty gym with method outputs, baseline outputs, scoring files, train/test evaluation artifacts, scripts, and environment packaging. The claimed milestone is justified for the reduced synthetic setting and documented secondary claims, not for the full LM-O/YCB-V/CAST paper suite.

## Issues Found

- Minor: The hidden split `joint_log_volume_nats` metric was lower-is-better but had a positive nonzero coefficient in `scoring/reference.json`, which would reward larger uncertainty volumes.
- Minor: The previous `action.yaml` still requested a CPU test submission even though this pass is the final verification step.
- Minor: The reduced benchmark still has known saturation in coverage and rotation-volume diagnostics on some visible slices; compactness is the main discriminating signal.

## Fixes Applied

- Changed the hidden split `joint_log_volume_nats` coefficients from `2.0` to `-2.0`, matching the lower-is-better direction and making tighter valid bounds score better.
- Updated `PROGRESS.md` and `MILESTONES.md` with the final verification outcome.
- Set `action.yaml` to `done` with milestone `secondary_claims`.
- Re-ran `python3 validate.py --compare`; all checks pass. A local scoring refresh could not run because the login-node Python lacks NumPy, so score regeneration remains delegated to the packaged container/job path.

## Final Judgment

The workspace is ready to serve as a reduced synthetic research gym. Improve-mode agents can use the packaged method and scores, and from-scratch agents can understand the problem, constraints, and evaluator without being handed the method. The main limitation is scientific scope: the gym reproduces secondary claims on synthetic pose-uncertainty experiments rather than the full paper benchmark suite.

- Milestone: secondary_claims
- Ready for gym use: partial
- Confidence: medium
- Key limitation: synthetic-only reduced benchmark with some saturated diagnostics

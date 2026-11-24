# Reproduction Milestones

**Current: secondary_claims**

## Progress Log

### [2026-04-17 00:55] - none
- Read the paper and identified SLUE as a semialgebraic pose-uncertainty method using conformal keypoint bounds, generalized S-lemma SDPs, and SOS relaxations.
- Identified the full paper benchmark as LM-O, YCB-V, and CAST, with RANSAG and GRCC baselines.

### [2026-04-17 01:50] - method_runs
- Implemented the actual first-order SLUE computation: chirality constraints, infinity-norm backprojection constraints, SO(3) constraints, translation bounds, and log-det ellipsoid optimization.
- Added a synthetic calibrated pose benchmark so the method can run without the paper's detector outputs and real benchmark assets.
- Verified the first-order solver returns pose ellipsoids end-to-end on generated problems.

### [2026-04-17 02:35] - core_claim
- Ran first-order SLUE, split-bound SLUE, and a fixed-shape spherical sanity baseline through the same method-agnostic evaluator.
- Achieved calibrated synthetic coverage of 1.0 for the SLUE methods at alpha=0.1.
- The joint SLUE ellipsoid has lower full-dimensional log-volume than the spherical sanity baseline, while the split-bound ablation gives tighter translation bounds than the baseline.
- Added a second-order quaternion SOS implementation. It runs end-to-end and improves the direct joint log-volume objective, but its projected marginal volumes are numerically noisy, so it is not counted as a higher milestone yet.

### [2026-04-17 03:20] - core_claim
- Audited the workspace and confirmed the method code implements SLUE's S-lemma/SOS computation rather than a surrogate.
- Found and fixed a scoring issue where reduced synthetic targets were not clearly separated from paper-comparable reference values.
- Extended the packaged run to include an alpha=0.4 reduced benchmark in addition to alpha=0.1; this is being submitted for validation before claiming `core_claim_plus`.

### [2026-04-17 04:05] - secondary_claims
- Job `ae23e507-e6d` completed the packaged alpha sweep in 300.6 seconds on a CPU test node.
- Regenerated alpha=0.1 scores with first-order SLUE, split-bound SLUE, second-order quaternion SOS SLUE, and the spherical sanity baseline.
- Regenerated alpha=0.4 scores for first-order SLUE, demonstrating the core method on a second confidence setting.
- The second-order SOS relaxation improved the direct joint log-volume objective on the alpha=0.1 reduced benchmark, and the split-bound ablation reduced the translation marginal, reproducing secondary claims on the synthetic substitute.
- Tightened `scoring/reference.json` so paper reference values are only paper-reported LM-O coverage/runtime numbers; synthetic-only compactness diagnostics remain in `scores.json`.

### [2026-04-17 05:00] - secondary_claims
- Updated the packaged run path to regenerate ignored prediction artifacts before scoring.
- Added `RUN_SOS2`, `METHOD_NAME`, and `SPLIT_METHOD_NAME` controls to `scripts/method.sh` so the second-order SLUE path is runnable through the standard script interface.
- Preparing a CPU test submission to verify the full reduced reproduction starts from no checkpoint JSON files and writes full, train, and held-out score files.

### [2026-04-17 05:20] - secondary_claims
- Rechecked the available upstream resources and verified that the author `data.zip` bundle is publicly reachable, while keeping the active reduced benchmark synthetic because the current Python reproduction does not consume the Julia-format release artifacts.
- Added explicit benchmark defaults to the packaged run output.
- Submitting a CPU test clean run to validate the current end-to-end script path inside the container.

### [2026-04-17 05:45] - secondary_claims
- Completed final verification of folder structure, method/evaluation separation, train/test artifacts, and scoring files.
- Corrected the alpha=0.1 primary metric from runtime to coverage and rebalanced coefficients so invalid tiny bounds cannot score well.
- Confirmed `python3 validate.py --compare` passes after the scoring and documentation fixes.

### [2026-04-24 00:45] - secondary_claims
- Executed the train/test split scorer on the frozen checkpoint artifacts inside the packaged container and generated committed `scores_train.json` / `scores_test.json` baselines.
- The first executed split was too similar on the proposed method, so the visible/hidden partitions were revised and re-scored.
- Final hidden-minus-visible `joint_log_volume_nats` gaps are about 0.018 for `slue_rm_order1` at both alpha settings, 0.053 for the split ablation, and 0.728 for the SOS2 path.
- Coverage remains saturated at 1.0 across the reduced split, so the hidden compactness metric is the main anti-shortcut signal; the gym is usable but still limited by the synthetic benchmark.

### [2026-05-17 19:20] - secondary_claims
- Audited the existing reduced reproduction with parallel paper/code inspectors.
- Corrected the method briefing's generalized S-lemma LMI statement and clarified that reduced synthetic joint compactness anchors are gym targets rather than exact paper-tabulated values.
- Fixed an unused rotation-marginal helper bug in `data/synthetic_pose.py`.
- `python3 validate.py --compare` passes on the login node; submitting a CPU container test to regenerate full score artifacts from the packaged run path.

### [2026-05-17 19:26] - secondary_claims
- Rechecked the paper-method summary against the SLUE equations and corrected the overview's S-lemma LMI wording.
- Marked SLUE split and second-order entries as proposed ablations in `scoring/reference.json` and added their reduced-benchmark primary metric anchors so schema validation remains strict.
- Confirmed `python3 validate.py --compare` and Python bytecode compilation pass on the login node.
- Submitting a CPU test job to regenerate full, train, and held-out scoring artifacts through `scripts/run.sh`.

### [2026-05-17 19:30] - secondary_claims
- Completed final verification of folder structure, method/evaluation separation, download portability, method-agnostic documentation, and train/test evaluation wiring.
- Corrected hidden split scoring coefficients for the lower-is-better compactness metric so the gym rewards tighter valid uncertainty bounds.
- Confirmed `python3 validate.py --compare` passes after the scoring fix; no milestone change.

### [2026-11-24 18:10] - secondary_claims (hardening)
- Redesigned the test so it rewards science: evaluators own the problems and run `scripts/predict.sh`; a bound counts only with an exact sum-of-squares containment certificate for the evaluator's own pose constraint set (paper's tbound = 100 and product constraints); scoring uses the paper's translation / axis-angle marginal volumes plus the valid-bound rate.
- Reference = second-order quaternion SLUE with certificates (all 96 hidden bounds certified): log10 Vt -3.680 / -4.899, log10 Vr 3.854 / 2.644 at alpha 0.1 / 0.4. First order is +1.7 / +2.2 log10 worse in translation, fixed-shape spheres +4.5 / +5.0; the paper's split objective is 0.32-0.37 log10 better (48/48 problems; zero run-to-run noise).
- Every REDTEAM shortcut (oracle, metadata, shrink, negative-definite, tiny, tbound, radii, crash, missing experiment, baseline sabotage, sampling brute force) and the new private-search shortcut now scores as failed or is inapplicable. Details in `HARDENING.md`.

## Stop Justification
- Completed at milestone `secondary_claims`.

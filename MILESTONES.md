# Reproduction Milestones

**Current: core_claim**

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

## Stop Justification
- Not stopping. The next job is a CPU validation run to regenerate scores for alpha=0.1 and alpha=0.4 and confirm the packaged scripts still execute.

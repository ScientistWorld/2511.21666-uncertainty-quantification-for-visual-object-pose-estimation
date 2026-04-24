# Design Notes — Train/Test Evaluation

## What I checked

### Failure mode: evaluate_test.sh copy-pasted from evaluate_train.sh
Checked: scripts reference the correct `eval/test/` and `eval/train/` directories, write to `scores_test.json` and `scores_train.json` respectively. **Result: PASS.** Both scripts correctly invoke their respective evaluators and write to their respective score files.

### Failure mode: hardcoded method default in either script
Checked: Both scripts enumerate methods from disk via `--include-method` option (iterates over provided list). No `METHOD_NAME="${3:-some_default}"` hardcoding. **Result: PASS.**

### Failure mode: paper-agreement metrics in reference.json
Checked: No metric contains `author`, `paper`, `published`, `vs_paper`, `deviation_from_paper`, `reproduction_error`, or `fit_to_published`. All metrics have `higher_is_better`, `coefficient`, and `description` fields. **Result: PASS.**

### Failure mode: leakage between train and test
Checked: `eval/train/` imports from `eval.evaluate` (shared), not from `eval/test/`. `eval/test/` imports from `eval.evaluate` (shared), not from `eval/train/`. No cross-imports. **Result: PASS.**

### Failure mode: missing artifacts
Checked: All six artifacts present:
- `eval/train/evaluate.py` ✓
- `eval/test/evaluate.py` ✓
- `scripts/evaluate_train.sh` ✓
- `scripts/evaluate_test.sh` ✓
- `scoring/scores_train.json` ✓
- `scoring/scores_test.json` ✓

### Failure mode: coverage mismatch against reference.json
Checked: All metrics in reference.json are computed by `eval/evaluate.py` (coverage, translation_volume, rotation_volume, solve_time_ms, success_rate, joint_log_volume_nats). **Result: PASS.**

### Runtime concerns
- **Metric saturation**: `rotation_volume` saturates at ~3,053,628 deg³ (near 90° cap) in the reduced benchmark. Coefficient is -0.02, so this has minimal scoring impact. Both train and test have the same saturation.
- **Small test slice**: Only 5 problems in test slice (indices [3, 5, 7, 8, 11]). This is acceptable for a 12-problem reduced benchmark, but future larger runs could use more test samples.
- **No slice marker in test score files**: The test score files identify themselves by experiment name (`synthetic_pose_uncertainty_alpha01_hidden`) rather than a `slice: "test"` marker. This is acceptable since the experiment name encodes the slice.

## What I changed

1. **Updated `scoring/EXPERIMENTS.md`**: Added documentation for `synthetic_pose_uncertainty_alpha01_hidden` and `synthetic_pose_uncertainty_alpha04_hidden` experiments explaining the split design and primary metric choice.

2. **Updated `scoring/TARGETS.md`**: Added documentation for the hidden experiments.

No code changes were necessary — the first pass design was solid.

## Design assessment

**Split style**: Data partition with disjoint problem indices. Train validates correctness (coverage primary), test validates efficiency (joint_log_volume_nats primary). This is appropriate for this paper: coverage is a validity requirement that is hard to game without genuinely improving the method, while compactness is the optimization target.

**Anti-shortcut quality**: The test slice uses joint_log_volume_nats as primary metric, which is what a shortcut-optimizing agent would improve first. A method that overfits to train coverage without improving compactness would show higher joint_log_volume_nats on test.

**Potential improvements for future iterations**:
- Larger test slice (currently only 5 problems out of 12)
- Consider a multi-metric triangulation approach (e.g., run multiple alpha values as separate test axes)
- Add coverage floor requirement in test to ensure shortcut methods don't sacrifice validity for compactness

## Validation result
All checks pass. The gym is ready for use.
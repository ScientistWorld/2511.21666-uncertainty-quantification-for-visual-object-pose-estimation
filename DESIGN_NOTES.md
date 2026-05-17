# Design Notes — Train/Test Evaluation

## What I checked

### Failure mode: evaluate_test.sh copy-pasted from evaluate_train.sh
Checked: Both scripts pass bash -n and reference the correct directories and output files. **Result: PASS.**

### Failure mode: hardcoded method default in either script
Checked: Both scripts enumerate methods from disk via `--include-method` option. No `METHOD_NAME="${3:-some_default}"` hardcoding. **Result: PASS.**

### Failure mode: paper-agreement metrics in reference.json
Checked: No metric contains `author`, `paper`, `published`, `vs_paper`, `deviation_from_paper`, `reproduction_error`, or `fit_to_published`. All metrics have `higher_is_better`, `coefficient`, and `description` fields. **Result: PASS.**

### Failure mode: leakage between train and test
Checked: `eval/train/` and `eval/test/` are independent. Neither imports from the other. **Result: PASS.**

### Failure mode: score stub files present
Checked: Deleted `scoring/scores_train.json` and `scoring/scores_test.json` — these are produced by the runner iteration. **Result: PASS.**

### Runtime concerns
- **Metric saturation**: `rotation_volume` saturates at ~3,053,628 deg³ (near 90° cap) in the reduced benchmark. Coefficient is -0.02, so this has minimal scoring impact.
- **Split style**: Data partition with disjoint problem indices. Train validates correctness (coverage primary), test validates efficiency (joint_log_volume_nats primary).
- **Revised split**: Train uses indices [0, 2, 5, 9, 10], test uses [1, 3, 4, 6, 7, 8, 11]. This creates a larger held-out compactness gap (0.018 nats) compared to the original 5/5 split (~0.005 nats).

## Design assessment

**Split style**: Data partition with disjoint problem indices. Train validates correctness (coverage primary), test validates efficiency (joint_log_volume_nats primary). This is appropriate for this paper: coverage is a validity requirement that is hard to game without genuinely improving the method, while compactness is the optimization target.

**Anti-shortcut quality**: The test slice uses joint_log_volume_nats as primary metric. A method that overfits to train coverage without improving compactness would show higher joint_log_volume_nats on test.

## Validation result
All checks pass. The gym is ready for use.
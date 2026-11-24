> **Superseded (iteration 11 hardening):** the gym was redesigned — evaluator-owned problems, certified bounds, marginal-volume metrics. See `HARDENING.md`, `briefing/evaluation.md` and `scoring/TARGETS.md` for the current design; the text below describes an earlier state.

# Design Notes - Train/Test Evaluation

## What I Checked

- `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` call the intended slice-specific evaluator and write to `scoring/scores_train.json` / `scoring/scores_test.json`.
- Both split evaluators read saved prediction artifacts and rescore them; they do not call the method implementation or regenerate method outputs.
- `eval/train/` and `eval/test/` do not import from each other.
- `scoring/reference.json` has no paper-agreement metrics. Metrics measure coverage, compactness, and success directly.
- `scoring/scores_train.json` and `scoring/scores_test.json` are absent, as required for this design-only iteration.

## What I Changed

- Removed the hardcoded alpha=0.4 method filter from both `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh`. The wrappers now score every method present in the prediction artifact for both alpha settings, so future method names are not silently skipped.
- Removed wall-clock `solve_time_ms` from split score emission, ranked metric definitions, and reference result fields. Existing prediction files may still contain solve-time diagnostics, but train/test scores now use machine-independent quantities only.
- Added explicit `_slice` markers to train/test score files so runner-produced artifacts are distinguishable.
- Reweighted `scoring/reference.json` so visible and hidden experiments each carry half of the total experiment weight while preserving the alpha=0.1 / alpha=0.4 ratio. This makes the held-out slice materially affect the gym instead of being effectively zero-weighted.
- Added non-paper baseline method entries for alpha=0.4 reference experiments so current artifacts with all methods can validate without requiring a name filter.
- Removed train/test comments that described how the hidden split was selected from frozen prediction behavior.

## Runtime Concerns For The Runner

- The reduced synthetic benchmark is small: train uses 5 problems and test uses 7. The runner should watch for saturation, especially `coverage` and `rotation_volume`.
- `rotation_volume` is already lightly weighted because the current reduced benchmark can hit the angular cap.
- The split still depends on prediction artifacts containing per-problem arrays with lengths matching `metadata.n_problems`. A future method must keep that artifact contract for both alpha settings.
- I did not run train/test evaluators or produce numeric scores in this iteration, per the design-only instruction.

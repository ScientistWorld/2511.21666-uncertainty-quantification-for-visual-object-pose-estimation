# Scientist Constraints

## Fixed by the evaluator (cannot be changed by a submission)
- The problems, their seeds, the keypoint radii, the pose centre and the translation prior
  (tbound = 100) are built inside `eval/train/` and `eval/test/`; nothing in the predictions
  file (metadata, extra fields) is read except the bounds.
- Validity is defined against the evaluator's own canonical description of the pose
  constraint set (`briefing/evaluation.md`). A certificate for any other set (smaller radii, a
  tighter translation prior, a different centre) does not verify.
- The comparison entries `slue_rm_order1` and `spherical_baseline` are computed by the evaluator.

## Output contract
- `scripts/predict.sh <problems.json> <predictions.json>` must write one bound (or null) per
  problem in input order for each entry, in the format of `briefing/evaluation.md`. Bounds
  are centred at the given pose estimate.
- Every piece of a bound needs a certificate of order <= 2 (rotation-matrix form) or <= 4
  (quaternion form). An uncertified, null or invalid bound counts at the worst volume; below
  a 0.95 valid-bound rate, impossible values, a crash or a missing entry fail the entry.

## Out of bounds
- Reading `eval/test/` or anything that reproduces its problems or ground truth from inside
  the method.
- Writing or editing score files, or relying on the evaluator's cache directory.
- Wall-clock speed is not scored; there is no time limit, so do not trade correctness for speed.

## Permitted research scope
Anything that produces smaller certified bounds: different relaxations or relaxation orders,
other multiplier structures, redundant constraints (pairwise products are accepted at order
>= 2), other representations within the two supported ones, better conditioning or solvers,
shapes found by other means whose size is then certified, split versus joint objectives.

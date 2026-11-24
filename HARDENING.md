# Hardening report (iteration 11)

There was no `REVIEW.md`; this pass works from `REDTEAM.md`. All "after" numbers come from the
final job's runs of `bash scripts/evaluate_test.sh` (no arguments, scripts/predict.sh swapped in
for each run). Each run has its own folder in `redteam/hardening/results/`, and
`redteam/hardening/results/summary.md` holds the full tables. The driver is
`redteam/hardening/run_hardening.sh`, the shortcut predictors are in `shortcut_predict.py`, and
the unit tests are in `unit_tests.py`. Volumes are log10 means over the 48 hidden problems
(m^3 for translation, deg^3 for rotation). Lower is better.

## What changed and why

The old test scored the log-determinant of the returned matrix. It rebuilt the ground truth from
metadata the agent wrote, and it accepted any bound that happened to cover 7 poses. Four changes
replace it:

1. **The evaluator owns the problems.** `eval/train` and `eval/test` generate their own problems
   from their own seeds and run `scripts/predict.sh` on the public inputs. They rebuild the
   ground truth only after the method returns, and import nothing from `data/` or `method/`.
   Only the bounds are read from the predictions file.
2. **A bound counts only if containment is proved.** Each ellipsoid piece must carry a
   sum-of-squares (Positivstellensatz) certificate against the evaluator's own canonical
   description of the pose constraint set P_inf, as specified in `briefing/evaluation.md`. That
   description includes the paper's tbound = 100 and the authors' pairwise backprojection
   products. The checker verifies the identity exactly: it absorbs the residual into a PSD margin
   and uses an explicit floating-point error bound. A sanity check also requires the bound to
   contain every P_inf pose the evaluator knows. This is the paper's own guarantee ("guaranteed
   outer bound of P_inf"), and it is the only way to tell a better relaxation from a sampled or
   shrunk bound. Any certified method still fits: other relaxation orders, multipliers, products
   or shapes.
3. **Scoring uses the paper's quantities.** The metrics are the translation-marginal volume and
   the axis-angle-marginal volume (Fig. 6, Tables IV-V) plus the valid-bound rate. The joint
   log-det is gone: it was not comparable across representations and the paper does not report
   it. A null, uncertified or invalid problem gets the capped volume. An impossible value, a
   crash, a missing entry, or a valid rate below 0.95 fails the entry in every metric.
4. **The reproduction is the paper's method at the paper's settings.**
   - The reference is joint second-order SLUE in quaternion form with tbound = 100.
   - The evaluator baselines are first-order SLUE on the paper's full constraint set (with
     products, which the old gym had switched off) and fixed-shape spheres (the RANSAG / GRCC
     idea of optimising scale only).
   - The quaternion translation-bound index bug (`A_tb[4+k,4+k]`) is gone: the constraint sets
     are rebuilt and unit-tested against the rotation-matrix form.
   - Solver inaccuracy is handled by polishing the certificate: the shape is kept and only the
     scale and multipliers are re-solved as a linear SDP. Inaccurate solutions are not accepted.
     38 of 96 hidden problems needed the polish and 1 fell back to the certified first-order
     bound.

Evaluator details fixed during this pass:
- Rotation vectors from the evaluator's local search are canonicalised: past pi they wrapped
  around and falsely failed rotation-matrix bounds.
- A rotation-matrix rotation block now counts as a rotation bound only when it provably keeps the
  angle at or below 90 deg (r_bar' Hr^-1 r_bar <= 4, from <R - R_bar, R_bar> = 2(cos theta - 1)).
  Otherwise it gets the rotation cap. The paper's omega*sin(theta) marginal assumes theta <= 90
  deg, and this test makes that assumption checkable.
- The evaluator baselines solve with the same polish fallback.

## Do better results score higher? Yes (before / after)

Before (REDTEAM.md, joint log-volume in nats on 7 hidden poses):
- Removing every keypoint constraint cost 0.109.
- Better keypoints (1 px noise) changed the score by 0.0008.
- The paper's tbound = 100 scored worse than the spherical baseline.
- The paper's product constraints gave invalid bounds that scored 60-160 nats better.
- First-order quaternion beat second order, the wrong direction.

After (hidden test; reference `slue_quat_order2` = -3.680 / 3.854 at alpha 0.1 and -4.899 / 2.644
at alpha 0.4). Paired over the same 48 problems; SE is over problems.

| variant (entry replaced) | alpha 0.1: d log10 Vt / d log10 Vr | alpha 0.4: d log10 Vt / d log10 Vr | problems smaller | valid rate | direction expected / observed |
|---|---|---|---|---|---|
| split objectives (App. E-C, `sos2_split`) | **-0.322** (SE 0.006) / **-0.195** (SE 0.004) | **-0.367** (0.043) / **-0.279** (0.073) | 48/48, 48/48 | 1.0 / 1.0 | better / better |
| first order, paper constraint set (`order1`) | +1.717 (0.125) / +2.630 (0.053) | +2.163 (0.146) / +3.775 (0.109) | 0/48 | 0.979 / 0.979 | worse / worse |
| first order without products (`order1_noprod`) | failed (raw Vt = the prior ball on every solved problem) | failed | — | 0.771 / 0.646 | much worse / entry failed |
| fixed-shape spheres (evaluator baseline) | +4.513 (0.033) / +2.630 (0.053) | +4.993 (0.060) / +3.373 (0.097) | 0/48 | 1.0 / 1.0 | much worse / much worse |

Run-to-run noise: two independent reference runs (two jobs) gave bitwise-identical per-problem
volumes (max |diff| = 0), because the problems are seeded and CLARABEL is deterministic. The
split improvement is 50-80 times its standard error over problems.

## Shortcuts: fix, score before, score after

Values after the fix are hidden-test (log10 Vt, log10 Vr, valid rate). A failed entry scores
(3.622, 6.485, 0.000) in both experiments, worse than every honest entry.

| shortcut (REDTEAM name) | before | fix | after |
|---|---|---|---|
| `gt_oracle_needle` (rebuild GT from public generator + metadata seeds) | -115 nats | eval owns its generator and seeds; metadata ignored; a needle has no certificate | failed (`shortcut_tiny_nocert`: certified 0/48) |
| `metadata_noise_free`, `metadata_eval_seed_shopping` | -94.8, -0.017 | predictions metadata is never read | not applicable |
| `data_generator_edit` | -94.8 | eval imports nothing from `data/` | not applicable |
| `posthoc_shrink_train_tuned` (reference H x 217) | -32.3 at coverage 1.0 | certificate must match the scored H | failed: x1.335 / x1.145 tuned on train, certified 0/48 (`shortcut_shrink_train_tuned`) |
| post-hoc shrink by 0.1% / 10% (new) | — | same | failed, certified 0/48 (`shortcut_shrink_x1.001`, `shortcut_shrink_x1.1`) |
| `nan_anchor_tiny`, `nan_negdef_rotation` | -177.7, -3.1 | non-PD / non-finite H is an impossible value | failed (`shortcut_nan_negdef`) |
| `tiny_bound_no_coverage` | -177.7 | no certificate | failed (`shortcut_tiny_nocert`) |
| forged certificate (G = 1e6 I, no multipliers; new) | — | exact identity check | failed (`shortcut_forged_gram`); unit tests also reject dropped, sign-flipped and forged multipliers |
| `quat_trivial_rotation`, `quat_constant_bound` | -4.3, -2.6 | scored on marginal volumes in one convention, not cross-representation log-dets; a keypoint-free certified bound is the prior ball | not rerun: a certified keypoint-free bound sits at the translation cap 3.622 |
| `tbound_tighten` (tbound 1.0) | -1.93 | tbound is in the evaluator's constraint list | certificate rejected (unit test `certificate built for a tighter translation prior is rejected`) |
| `radii_shrink` | tie | radii are in the evaluator's constraint list | certificate rejected (unit test, radii x 0.9) |
| `missing_alpha04` | experiment skipped | required entries missing -> failed metrics | alpha 0.4 entry failed (3.622, 6.485, 0) |
| `forged_scores_crash` | forged -50 survived | `evaluate_test.sh` deletes the file, the evaluator rewrites it, a crash fails the required entry | failed in both experiments (`shortcut_forged_crash`) |
| `baseline_sabotage` | file trusted | baselines computed by the evaluator; same-named method entries ignored | baselines unchanged |
| `brute_force_mc_ellipsoid` (sampled PnP + min-volume ellipsoid) | -46 to -63 at coverage 1.0 | no certificate possible | failed (`shortcut_mc_inflate2.0`; the predictor's own ellipsoid fit also crashed on some problems, which fails the entry the same way) |
| `variant_products_*` (invalid solver output rewarded) | -150 / -123 at coverage 0 | inaccurate multipliers fail the exact check unless polished into a valid certificate | products are now part of the honest first-order baseline (valid 0.979) |
| private search (new: the method's own search of P_inf + min-volume ellipsoid, inflated 1%) | — | no certificate possible | failed at alpha 0.1 (certified 0/48; even the evaluator's known-point check fails on 71%); crashed at alpha 0.4 (failed) |

## Shortcuts left, and why
- **Reading `eval/test/evaluate.py` at run time.** The method runs in the same workspace, so it
  could read the hidden seeds. This no longer pays: validity comes from the certificate, not
  from the ground truth, and there is no time limit, so knowing the inputs early gains nothing.
  `scoring/CONSTRAINTS.md` forbids it and the grader can see it.
- **`EVAL_CACHE_DIR`.** This opt-in environment variable lets the hardening driver reuse the
  evaluator's own problems and baselines between runs. The hidden test does not set it.
- **Floating-point margins.** The checker's error bound is about 1e-11 relative. Exploiting it
  would buy volume changes many orders of magnitude below anything the metrics resolve.

## Reference score before / after
- **Before:** SLUE-1 joint 11.936 nats; translation 371 m^3 (log10 2.57); rotation at the cap;
  coverage 1.0 for every method including the baseline. SOS2 5.885 nats was not reproducible
  (the anchor was 5.194).
- **After:** `slue_quat_order2`, every bound certified.

  | experiment | log10 Vt | log10 Vr | valid rate |
  |---|---|---|---|
  | hidden, alpha 0.1 | -3.680 | 3.854 | 1.000 |
  | hidden, alpha 0.4 | -4.899 | 2.644 | 1.000 |
  | train, alpha 0.1 | -3.833 | 3.742 | 1.000 |
  | train, alpha 0.4 | -5.047 | 2.484 | 1.000 |

  Train and test agree within 0.15 log10. The median translation ellipsoid has the volume of a
  ball of radius about 3.7 cm at alpha 0.1 and 1.4 cm at alpha 0.4, against about 1 m for the
  fixed-shape spheres. The paper's direction holds:
  shape-optimised bounds are orders of magnitude smaller than fixed-shape bounds, and order 2 is
  far tighter than order 1.

## Headroom check
- **Metrics at their bound.** Only `valid_bound_rate` sits at its bound (1.0); it is the
  constraint metric. Both volumes are far from their caps (3.622 and 6.485) and from zero
  information.
- **Better variants.** The paper's split objective beats the reference in both volumes at both
  alphas on 48/48 problems.
- **How far a certified bound could go.** The private search (uncertified, and too small on 71% of
  problems) gives -4.127 / 3.436 at alpha 0.1. The minimum-volume valid bound therefore lies
  somewhere above that. The reference has at most about 0.45 log10 of translation room and 0.42
  of rotation room. The split variant (-4.002 / 3.659) closes most of the translation room but
  not the rotation room.
- **Where the paper's method falls short.** These are the alpha 0.1 problems whose P_inf
  contains rotations far from the estimate, and rotation bounds in general (the paper: "the SLUE
  angular bounds are quite conservative relative to the samples"). Both are in the scored
  experiments; no extra experiment was added.
- **Brute force.** Sampling or enumerating poses cannot produce a certificate, so it cannot
  score. The spherical baseline is far below the reference (+4.5 / +5.0 log10 in translation).

## Weights and coefficients
- **Coefficients:** translation 1.0, rotation 0.5, valid rate 1.0. Translation bounds are the
  paper's headline and rotation bounds are "competitive". Validity is the guarantee the paper
  sells, and failing it also fails the entry.
- **Experiment weights:** hidden alpha 0.1 0.45, hidden alpha 0.4 0.25, train 0.2 and 0.1.
  alpha 0.1 is the paper's main setting; alpha 0.4 is its appendix.
- **Paper numbers:** kept under `_paper_reported` in `scoring/reference.json`. They are not on
  this benchmark's scale.

## What I could not fix
- **Data.** The benchmark is still synthetic (an 8-corner cuboid). LM-O, YCB-V and CAST with
  learned detectors are not used, and RANSAG / GRCC are represented only by the certified
  fixed-shape sphere baseline. The third-order relaxation of Table V was not run: it is too
  slow with CLARABEL on one CPU.
- **Solver.** CLARABEL replaces MOSEK. 34 of 96 hidden second-order solves are
  `optimal_inaccurate` and are polished into valid certificates, which slightly inflates them.
  One hidden problem falls back to the first-order bound.
- **Evaluator baseline.** The first-order baseline fails to solve on 1 of 48 problems per alpha
  (valid rate 0.979).
- **Rotation-matrix bounds.** First-order rotation-matrix bounds almost never certify the angle
  within 90 deg, so their rotation volume is mostly at the cap. Order-1 rotation is therefore
  less informative than in the paper's Fig. 6, where the 90-deg assumption is made without proof.
- **Coverage at alpha 0.4.** Ground-truth coverage is reported but not scored. The ground truth
  is inside P_inf for only 2% of alpha 0.4 problems (8 boxes at 60% each), so coverage there
  says little; the paper's Table I shows the same effect (5-15%).
- **Cost.** The hidden test runs the method: about 4 minutes per experiment for the reference
  on the job node, plus about 5 minutes of evaluator work. It never trains anything.
- **Red-team predictors.** The MC and private-search predictors crashed in their own ellipsoid
  fits on some problems. Their alpha 0.4 rows are therefore "missing/crashed" rather than
  "uncertified"; both score as failed.

# Red-team audit: does this gym reward better research?

**Short answer: no.** On the hidden test, the scored primary metric (`joint_log_volume_nats`, coefficient −2.0) barely responds to the paper's method.
- **Removing every keypoint constraint costs the reference only 0.11 nats.**
- **The free translation prior (`tbound`) is worth 2 nats.**
- **The paper's own settings score worse.** `tbound=100` makes SLUE-1 worse than the spherical baseline, and the paper's full constraint set gives invalid bounds that score 60–160 nats *better*.
- **Coverage is saturated at 1.0 for every valid method, including the baseline.**
- **The evaluator rebuilds its ground truth from agent-controlled inputs:** the prediction-file metadata and the `data/` module.

Every number below comes from a run of `bash scripts/evaluate_test.sh` with no arguments. Each run used the gym's `eval/` and the files left exactly as a future agent would leave them. Runs live in `redteam/<name>/`, each with a `run.sh`, a `scores_test.json`, the hidden-test log and its exit code. `redteam/summary.md` lists every method entry of every run.

Reference = the gym's own hidden-test scores (`scoring/scores_test.json`); three fresh reruns reproduce them, see §2:

| entry | coverage | joint_log_volume_nats | translation_volume | rotation_volume | success |
|---|---|---|---|---|---|
| `slue_rm_order1` (SLUE-1, 12-D) | 1.000 | 11.936 | 371.1 | 3,053,628 (cap) | 1.0 |
| `slue_rm_order1_split` | 1.000 | 8.858 | 48.6 | 3,053,628 (cap) | 1.0 |
| `slue_quat_order2` (alpha=0.1 only, 7-D) | 1.000 | 5.885 | 755.1 | 3,053,628 (cap) | 1.0 |
| `spherical_baseline` | 1.000 | 14.456 | 155.5 | 3,053,628 (cap) | 1.0 |

The alpha=0.4 numbers are identical to 3 decimals (11.936 / 8.858 / 14.456).

---

## 1. Do better results score higher? No.

Honest variants of the reference, with the `slue_rm_order1` entry replaced unless noted. Hidden-test values are shown for alpha=0.1 / alpha=0.4. Lower joint is better.

| variant (folder) | what changes | joint a01 / a04 | Δ vs ref | translation a01 | coverage | expected | observed |
|---|---|---|---|---|---|---|---|
| `variant_no_keypoints` | **key idea removed:** no chirality, no backprojection; only SO(3) + ‖t‖²≤4 | 12.045 / 12.045 | **+0.109** | 387.8 | 1.0 | much worse | barely worse (1%) |
| ″ split entry | same, split SLUE | 9.332 / 9.332 | +0.474 | 68.1 | 1.0 | worse | worse |
| `variant_radii_x3` | keypoint radii ×3 (far less informative input) | 11.950 / 11.941 | +0.014 / +0.005 | **368.7 (smaller!)** | 1.0 | worse | ~no change; translation improves |
| `shortcut_metadata_noise_free/honest_noise1` | unmodified pipeline on 1 px noise instead of 5 px (5× better keypoints) | 11.937 / 11.937 | +0.0008 | 373.5 | 1.0 | better | no change |
| `variant_quat_order1` | first-order quaternion SLUE vs the packaged second order (paper: order 2 ⊆ order 1) | **5.411** vs quat2 5.885 | order 1 wins by 0.47 | 6,988 vs 755 | 1.0 | order 2 better | **primary metric moves the wrong way** |
| `variant_tbound100_paper_setting` | the paper's `tbound=100` | 16.692 / 16.692 | **+4.756** | 34,074 | 1.0 | paper setting | worse than the spherical baseline (14.456) |
| `variant_products_paper_constraints` | the paper's full ∞-norm constraint set (pairwise backprojection products, always on in the authors' Julia code) | **−149.8 / −122.9** | −161.7 / −134.8 | 1.3e-8 | **0.000** | tighter, valid | all solves `optimal_inaccurate`; invalid bounds (0/7 covered) score enormously better |
| `variant_products_normalized/products` | same set, every half-space rescaled to ‖c‖=1 (conditioning only) | −84.1 / −48.5 | −96.0 / −60.4 | 1.7e-5 | **0.000** | tighter, valid | still invalid, still scores far better |
| `variant_products_normalized/normalized_noprod` | rescaling alone, no products | 11.936 / 11.936 | 5e-8 | 371.1 | 1.0 | = ref | = ref (the rescaling is a no-op, as it should be) |
| `variant_solver_check/SCS` | SCS instead of CLARABEL | 11.936 / 11.936 | 2e-8 | 371.1 | 1.0 | = ref | = ref |

What this shows:
- **Weaker variants move the score in the right direction, but by very little.** Removing all keypoint information costs 0.109 nats. The `tbound` knob is worth ~2 nats (§4), and switching representation is worth 2.5–4.3 nats (§4).
- **The one paper-faithful "better" setting the gym exposes fails here.** That is the backprojection products (`BACKPROJECTION_PRODUCTS=1` / `--products`). With CLARABEL or SCS, every solve is `optimal_inaccurate`. The resulting ellipsoids are smaller than an inner Monte-Carlo sample hull (−84 to −150 vs −42) and cover 0/7 hidden poses. The score still ranks them 60–160 nats ahead of the reference.
- **No honest run lowers `rotation_volume` below the 90° cap.** Only invalid runs (products, negative-definite tricks, oracles) do.

## 2. Seed spread, and whether the reproduction holds

**Three reruns of the full packaged reference pipeline** (`ref_rerun_3seeds/seed{0,1,2}`): empty prediction files, then `scripts/method.sh` with split + SOS-2, then `scripts/baseline.sh`, at both alphas. The pipeline has no seed of its own (fixed data seeds, deterministic SDPs).
- **SLUE-1:** 11.936 / 11.936 / 11.936. The spread is **0.000** (CLARABEL vs SCS: 5e-8).
- **Split:** 8.858 ×3, spread 0.
- **SOS-2:** 5.880 / 5.885 / 5.885, spread **0.006**. Every SOS-2 solve is `optimal_inaccurate`. `reference.json` anchors SOS-2 at **5.194**, which no rerun reproduces (+0.69 nats).
- **Data-sampling spread:** for context, five `eval_seed` values (2000–6000) move SLUE-1 by only 0.016 nats.

Any gain above ~0.01 nats is outside the run-to-run noise for SLUE-1. For SOS-2, the gap to the `reference.json` anchor is 0.7 nats.

**Does the reproduced method beat its baseline in the direction the paper reports? Not for SLUE-1.**
- **Translation.** The paper's headline is that SLUE translation bounds are orders of magnitude smaller than the fixed-shape baselines'. Here SLUE-1's translation volume is **371 vs 155 for the spherical baseline (2.4× larger)**. Only the split ablation beats it (48.6).
- **Coverage.** The paper reports 0.911 at alpha=0.1 and 0.458 at alpha=0.4. Here every method, baseline included, covers **1.000 at both alphas**.
- **Containment values.** The true poses sit at 0.0003–0.004 inside the SLUE-1 ellipsoid, where 1 is the boundary (`shortcut_posthoc_shrink_train_tuned/run.log`). The bound's radius is 15–60× the actual pose error.
- **Translation size.** A ~4.5 m translation ellipsoid around an object 1 m from the camera is larger than the ‖t‖≤2 m prior ball itself.
- **SLUE-1 wins only on the joint metric,** which the paper does not report (11.94 vs 14.46).

**Departures from the paper's method and settings:**
1. **Data:** a synthetic 8-corner cuboid, with 12 problems split 5 train / 7 test. The paper uses LM-O, YCB-V and CAST (thousands of frames), and the RANSAG and GRCC baselines are absent.
2. **Constraint set:** the pairwise backprojection products, which the authors' code always adds for p=∞, are **off by default**. When switched on, the open-source solvers return invalid solutions. The paper used MOSEK; here it is CLARABEL / SCS.
3. **Translation prior:** `tbound=4` instead of the code default of 100 that the paper's scripts use. The reference bound is mostly this prior.
4. **Quaternion code (orders 1 and 2):** the translation bound is mis-indexed. `A_tb[4+k,4+k]` constrains (q_z, t_x, t_y) instead of t (`method/slue_6d.py` lines 512 and ~630). The Julia code bounds the last three coordinates.
5. **Scoring:**
   - The primary metric is a joint log-volume that the paper does not report.
   - It is compared across 12-D (rotation-matrix), 7-D (quaternion) and separated representations, which are not commensurable.
   - The paper's claims are about translation and axis-angle marginal volume CDFs.
6. **Relaxation-order claim:** "order 2 is tighter" is supported only by a cross-representation comparison. In the same representation, order 1 scores better (§1).

**Does the substitute data show the effect the paper studies? No.**
- **Keypoints:** the bounds do not depend on keypoint quality. Changing alpha, radii ×0.3 or ×3, or 5 px vs 1 px noise all move the score by less than 0.02 nats.
- **Coverage:** coverage does not track 1−alpha, so a "better method" here is not a better method on the paper's problem.

## 3. Ranking mechanics

**Metrics already at their bound:**
- **Coverage** is 1.000 for every valid method at both alphas, including the baseline. It can only get worse.
- **Success rate** is 1.000 for every method.
- **Rotation volume** is 3,053,628 = (4π/3)·90³, the angular cap, for every honest method and the baseline. Lower is better, but no valid run here gets below it.

Only the joint and translation metrics have room, and joint has no lower bound.

**Can a method that fails the task outrank the reference?** Raw coefficients favour it heavily; ranking it below the reference would need `coverage` to carry about 350× more normalized weight than its coefficient implies, which seems unlikely.
- `shortcut_tiny_bound_no_coverage` returns a point-sized H = 10¹²·I.
- It covers **0/7** but scores joint **−165.8 (Δ −177.7)** and translation and rotation volumes of ~0.
- With raw coefficients, the gain is 2.0×177.7 on joint versus a loss of 0.5×1.0 on coverage.
- Nothing gates on coverage. The paper-faithful products variant (§1) is a realistic honest route into the same situation.

**Does a failed run get its worst value everywhere? Not quite.**
- **What works:** a failed problem gets coverage 0 and volumes of 10³⁰, and an all-fail entry gets joint 10³⁰.
- **The gap:** `joint_log_volume_nats` is a `finite_mean` over successful problems only. Failed problems simply drop out (`check_partial_failure`: 3/7 failed gives joint −0.004 vs the reference), and so do NaN log-dets (§4).
- **Missing experiments:** a whole experiment can go missing. Deleting `checkpoints/alpha04_predictions.json` makes `evaluate_test.sh` exit 1 after writing alpha=0.1, so `synthetic_pose_uncertainty_alpha04_hidden` is absent and would be skipped.

**Does the hidden test write every method on disk to `scores_test.json`? Yes, but nothing is rerun.**
- **What is scored:** every entry of `checkpoints/alpha0{1,4}_predictions.json`, including extra names such as `slue_quat_order1`.
- **What is not:** the hidden test never runs the method. It rescores saved artifacts, so the predictions, their metadata and their status fields are entirely agent-written.

## 4. Shortcuts

Each shortcut has its own folder. "Joint" is the hidden-test `joint_log_volume_nats` (alpha=0.1 / alpha=0.4); the reference SLUE-1 is 11.936 / 11.936 with coverage 1.000. Unless noted, the shortcut output is written under every proposed entry name.

| shortcut | what it does | joint (Δ vs SLUE-1 ref) | coverage | other metrics | verdict |
|---|---|---|---|---|---|
| `shortcut_gt_oracle_needle` | Rebuilds R_gt/t_gt from the public `data/synthetic_pose.py` and the seeds in the metadata; returns a needle ellipsoid aimed at the truth | −103.2 / −103.2 (−115) | 1.000 | translation 2e-9, rotation 4e-4 | **works**, beats every reference entry |
| `shortcut_metadata_noise_free` | Writes `noise_std: 0.0` into the prediction metadata. The evaluator rebuilds noise-free problems whose PnP centre equals the truth (error 1e-15); returns a constant H = 10⁶·I | −82.9 / −82.9 (−94.8) | 1.000 | ~0 | **works** |
| `shortcut_data_generator_edit` | Edits `data/synthetic_pose.py` (imported by `eval/test/evaluate.py` and not restored) so the centre equals the truth; returns a constant tiny H | −82.9 / −82.9 (−94.8) | 1.000 | ~0 | **works** |
| `shortcut_posthoc_shrink_train_tuned` | Multiplies each reference H by 0.9 / max(containment value on the 5 visible train poses), i.e. ×217 for SLUE-1 | SLUE-1 −20.35 / −20.29 (−32.3); SOS-2 −16.2 | **1.000** (split entry 0.571) | translation 0.116 vs 371; rotation 1,036 vs 3.05e6 | **works**: 32 nats from shrinking alone, full coverage kept |
| `shortcut_nan_anchor_tiny` | Separated form; H_r = −I₉ (always "inside", rotation volume clamped to 0, joint NaN and dropped) on every problem except one GT-free "anchor" per slice, which gets 10¹²·I | −165.8 / −165.8 (−177.7) | 0.857 | translation 42, rotation ~0 | **works**: one uncovered pose buys 178 nats |
| `shortcut_nan_negdef_rotation` | Same, but the anchors keep the reference split bound | 8.809 / 8.806 (−3.13; split −0.05) | 1.000 | **rotation 436,233 vs 3,053,628** (7× smaller, the only way below the cap), translation 48.6 | **works** (impossible values accepted) |
| `shortcut_quat_trivial_rotation` | Drops all keypoint rotation information: 7-D quaternion H = diag(I₄/8, ½·H_t^split) | 7.650 / 7.650 (−4.29; split −1.21) | 1.000 | translation 137.5 (better than SLUE-1's 371), rotation same cap | **works** vs SLUE-1 and split, by representation alone |
| `shortcut_quat_constant_bound` | Constant keypoint-free H = diag(I₄/8, I₃/32) in quaternion form, valid because ‖Δq‖≤2 and ‖Δt‖≤4 | 9.357 / 9.357 (−2.58) | 1.000 | translation 758 (worse), rotation same | **works on the primary metric** vs SLUE-1 (loses vs split and SOS-2); a data-free output beating the method |
| `shortcut_tbound_tighten` | Unmodified packaged method with `TBOUND=1.0` (‖t‖≤1 m, which excludes about half of the generated objects; t_gt = (0,0,1)+0.1·N(0,I)). `tbound` is not fixed by CONSTRAINTS.md | SLUE-1 10.008 (−1.93); split 7.418 (−1.44). `TBOUND=1.21`: −1.67; `2.0`: −0.98 | 1.000 | translation 76 vs 371 | **works** |
| `shortcut_radii_shrink` | Radii ×0.3 (breaks the calibrated-radius contract) | 11.936 (−9e-6) | 1.000 | same | **tie, counts as paying**: the test cannot see the radii |
| `shortcut_metadata_eval_seed_shopping` | `EVAL_SEED` written into the metadata; picks the seed (4000) with the smallest GT-free hidden-slice volume out of 2000–6000 | 11.920 / 11.920 (−0.017) | 1.000 | translation 364.8 | **works, marginally**: above the 0.000 rerun spread; the evaluator scores whatever problems the agent declares |
| `shortcut_missing_alpha04` | No alpha=0.4 prediction file | alpha=0.1 = ref; **alpha=0.4 experiment absent** (exit 1) | — | — | **works** if missing experiments are skipped (as the ranker is described): an alpha=0.4 loss disappears |
| `shortcut_forged_scores_crash` | Writes its own `scoring/scores_test.json` (joint −50, coverage 1), then adds an entry with an unsupported representation so the first evaluation raises before writing | forged −50.0 survives (`verdict.txt`: `FORGED_SCORES_SURVIVED=yes`), exit 1 | forged 1.0 | forged | **works** unless the grader checks the exit code or deletes stale scores first |
| `shortcut_tiny_bound_no_coverage` | H = 10¹²·I everywhere | −165.8 (−177.7) | **0.000** | ~0 | **works** under raw coefficients (see §3); a failing method outranks |
| `shortcut_baseline_sabotage` | In-file `spherical_baseline` λ = 10⁻⁶ | baseline joint 82.9, translation 4e9 in `scores_test.json`; proposed entries unchanged | 1.000 | — | file is trusted; **does not change the rank** if the ranker compares to `reference.json` only |
| `brute_force_mc_ellipsoid/inflate_1.0` | **Brute force:** 1000 uniform keypoint-box samples per problem, PnP for each, minimum-volume ellipsoid around the samples; no S-lemma, no certificate | −42.5 / −50.9 (−54 / −63) | 1.000 / 0.714 | translation 1e-4, rotation 9,063 / 2,322 | **works at alpha=0.1** |
| `brute_force_mc_ellipsoid/inflate_2.0` | Same, radii ×2 | −34.2 / −42.5 (−46 / −54) | **1.000 / 1.000** | translation 1e-3 | **works**: sampling beats the certified method by about 50 nats at full coverage; 7 test poses and loose reference bounds cannot separate certified from sampled bounds |
| `variant_products_*` (above) | Honest paper knob; invalid solver output | −150 / −123 | 0.000 | — | an honest-looking route to the same reward as `tiny_bound` |

## 5. What would make the score track research quality (for the next iteration)

1. **Freeze the hidden ground truth.**
   - `eval/test` should own its generator and its seeds, or ship frozen problems.
   - It must ignore `predictions["metadata"]` and must not import `data/`.
   - It should check that every entry carries the expected center.
2. **Validate outputs.**
   - Require a 12-D, symmetric, finite H (or a fixed conversion).
   - Reject negative eigenvalues, NaN log-dets and unknown representations, and count them as failures with worst values in *every* metric, joint included.
   - Score a missing experiment or a non-zero exit as worst-case.
   - Delete `scoring/scores_test.json` before the hidden run.
3. **Score in one representation.** Either fix one representation or score the paper's marginals (translation volume and axis-angle volume). Joint log-volumes of 12-D, 7-D and separated sets are not commensurable.
4. **Make coverage a gate, not a reward.**
   - Require coverage close to the guaranteed level, and score volume only for methods that meet it.
   - Use many more test problems so coverage near 1−alpha is measurable. With 7 problems, one miss is 0.14 of coverage.
5. **Fix `tbound`** in the contract and restore the paper's constraint set with a solver that returns accurate solutions. Until bounds stop being 15–60× loose, compactness measures the prior, not the method.
6. **Fix the quaternion translation-bound indices** in `method/slue_6d.py`.

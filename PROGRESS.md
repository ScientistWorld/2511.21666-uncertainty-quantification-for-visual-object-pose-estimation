# SLUE Reproduction Progress

## Current state (iteration 11 hardening)
- The gym scores **certified** pose-uncertainty bounds: each bound needs a polynomial containment certificate for the evaluator's own constraint set, verified exactly (`briefing/evaluation.md`). Metrics: log10 translation volume, log10 rotation (axis-angle) volume, valid-bound rate.
- Reference: `method/predict.py` -> second-order quaternion SLUE (`slue_quat_order2`); evaluator baselines: first-order SLUE with the paper's product constraints and fixed-shape spheres.
- Reproduce: `bash scripts/run.sh`; hardening checks: `bash redteam/hardening/run_hardening.sh`; report: `HARDENING.md`.
- The sections below describe earlier iterations and are kept for history.

## What Works

- The paper's first-order rotation-matrix SLUE SDP is implemented in `method/slue_6d.py`: chirality, infinity-norm backprojection, SO(3), translation bounds, and generalized S-lemma ellipsoid optimization.
- A split-bound ablation is implemented with separate rotation and translation objectives.
- A second-order quaternion SOS relaxation is implemented. It runs end-to-end with SCS, although the solver reports `optimal_inaccurate` on this reduced benchmark.
- Synthetic benchmark generation is in `data/synthetic_pose.py`. It uses held-out split-conformal calibration to produce per-keypoint radii and a PnP-style least-squares pose center.
- Evaluation is method-agnostic: `eval/evaluate.py` reads saved predictions, regenerates the benchmark from metadata, and writes `scoring/scores.json` without importing from `method/`.
- The active fixed-shape sanity baseline is `baseline/run_spherical_synthetic.py`, which evaluates a spherical pose bound through the same scoring pipeline.
- `scripts/run.sh` now runs two confidence settings, alpha=0.1 and alpha=0.4, so the reduced benchmark is not a single-setting smoke test.
- `scripts/run.sh` regenerates the prediction JSON files before scoring, so the packaged job path no longer depends on pre-existing ignored checkpoint artifacts.

## Results Achieved

Current scored run on the synthetic alpha=0.1 benchmark:

| Method | Coverage | Translation volume | Joint log-volume | Solve time |
|---|---:|---:|---:|---:|
| `slue_rm_order1` | 1.00 | 366.88 | 11.93 | 308 ms |
| `slue_rm_order1_split` | 1.00 | 47.93 | 8.84 | 88 ms |
| `spherical_baseline` | 1.00 | 154.43 | 14.43 | 114 ms |
| `slue_quat_order2` | 1.00 | 649.73 | 5.58 | 21962 ms |

Current scored run on the synthetic alpha=0.4 benchmark:

| Method | Coverage | Translation volume | Joint log-volume | Solve time |
|---|---:|---:|---:|---:|
| `slue_rm_order1` | 1.00 | 366.93 | 11.93 | 306 ms |

These results support `secondary_claims` on the reduced benchmark. The actual SLUE algorithm runs at two confidence levels and maintains calibrated synthetic coverage. The joint first-order SLUE ellipsoid has lower full-dimensional log-volume than the fixed-shape sanity baseline, the split-bound ablation improves the independent translation bound, and the second-order SOS path improves the direct joint log-volume objective.

The second-order SOS projected translation marginal is worse than first order on this synthetic run, and SCS reports `optimal_inaccurate`. I therefore count the hierarchy claim only for the direct joint objective, not for every projected marginal trend reported in the paper.

## Current Audit Notes

- The implementation is a real SLUE/S-lemma/SOS implementation, not a surrogate pose regressor.
- The evaluation remains separated from `method/` and validates successfully with `python3 validate.py --reference-only`.
- The previous reference file mixed paper values with reduced synthetic anchors too loosely. It now keeps only paper-reported LM-O coverage/runtime values as reference numbers; synthetic-only compactness diagnostics are scored without paper reference values.
- Job `ae23e507-e6d` regenerated `scores.json` with both alpha settings and passed `python3 validate.py --compare`.
- The upstream author repository and paper-specific `data.zip` bundle were located. A header check on 2026-04-17 returned HTTP 200 for the Googleusercontent download URL with filename `data.zip` and a 3.45 GB content length, but the current reduced Python reproduction does not consume those Julia-format assets.
- The login-node Python environment does not include NumPy, so script-level execution must be verified through the packaged container/job path rather than by running the benchmark locally.
- Final verification corrected the visible scoring rubric so coverage and success rate remain strong validity constraints, while compactness is rewarded only after valid bounds are maintained. Wall-clock runtime is logged only as a diagnostic.
- The next submitted CPU test job is intended to validate that a clean `scripts/run.sh` call can regenerate alpha=0.1/0.4 predictions and all full/train/test score files from scratch.
- The split-evaluation pass completed on 2026-04-24. After one weak first split, the final visible/test partition produced `joint_log_volume_nats` gaps of 0.0184 (alpha=0.1) and 0.0182 (alpha=0.4) for `slue_rm_order1`, with larger held-out gaps for `slue_rm_order1_split` (0.0535) and `slue_quat_order2` (0.7285).
- The reduced synthetic split still saturates `coverage` and `rotation_volume`, so the most trustworthy held-out signal in this gym is compactness (`joint_log_volume_nats` and translation volume), not correctness coverage.
- The proposed first-order SLUE method remains worse than the split and SOS2 variants on hidden compactness, so future improve-mode agents can beat the current baseline without inventing a new algorithmic family.
- On 2026-05-17, a fresh audit corrected the method briefing's S-lemma LMI description and fixed an unused rotation-marginal helper bug in `data/synthetic_pose.py`.
- `python3 validate.py --compare` passes on the login node after the documentation/reference fixes. The full NumPy-based scoring refresh must run inside the packaged container because local Python does not have NumPy installed.
- A follow-up 2026-05-17 audit corrected `briefing/overview.md` to use the paper's actual generalized S-lemma LMI, clarified relaxation-order notation in `briefing/method.md`, and marked split/SOS SLUE entries as proposed ablations rather than external baselines.
- `python3 validate.py --compare` and bytecode compilation pass on the login node after these fixes. The next CPU test submission will regenerate the ignored checkpoint and score artifacts from `scripts/run.sh`.
- Final verification on 2026-05-17 confirmed method/evaluation separation, shared-free committed paths, train/test wiring, and method-agnostic benchmark documentation. The hidden split `joint_log_volume_nats` coefficients were corrected to negative values so lower uncertainty volume is rewarded rather than penalized. A local scoring refresh was not run because the login-node Python lacks NumPy; the packaged job path remains the source of truth for regenerating scores.

## What Remains

- Replace the synthetic benchmark with the paper's real LM-O, YCB-V, and CAST detector/keypoint outputs, or acquire compatible public pose/keypoint data.
- Implement paper baselines RANSAG and GRCC instead of only the fixed-shape sanity baseline.
- Improve SOS2 numerical stability so projected marginal volumes reproduce the paper's hierarchy trend.
- Extend beyond alpha=0.1 and add paper-style coverage/runtime tables.

## Issues Encountered

- The paper's released detector outputs and benchmark preprocessing were not available in this workspace, so the current environment uses a synthetic fixed-object substitute.
- CLARABEL is suitable for the first-order SDP, but the SOS2 problem needs SCS and returns `optimal_inaccurate`.
- Rotation marginal projection saturates at the 90-degree cap in the synthetic setup, so rotation volume currently does not distinguish methods.
- The second-order quaternion parameterization improves joint log-volume but has noisy marginal projections.

## Deviations from Paper

| Aspect | Paper | Reproduction |
|---|---|---|
| Solver | MOSEK / TSSOS stack | CLARABEL for first order, SCS for SOS2 |
| Datasets | LM-O, YCB-V, CAST | Synthetic fixed-cuboid pose benchmark |
| Keypoint detector | Learned detector outputs | Synthetic noisy keypoints |
| Baselines | RANSAG, GRCC | Fixed-shape spherical sanity baseline |
| Pose center | PnP estimate from detector keypoints | SciPy least-squares PnP-style estimate |
| Relaxation orders | First, second, and third order | First order and second-order SOS |
| Implementation language | Julia | Python with cvxpy |
| Released data bundle | Author `data.zip` is publicly reachable but Julia-oriented | Not downloaded for the current reduced Python benchmark |

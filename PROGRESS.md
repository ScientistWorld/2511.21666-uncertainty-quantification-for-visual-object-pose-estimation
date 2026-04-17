# SLUE Reproduction Progress

## What Works

- The paper's first-order rotation-matrix SLUE SDP is implemented in `method/slue_6d.py`: chirality constraints, infinity-norm backprojection constraints, SO(3) equality constraints, translation bound, and generalized S-lemma ellipsoid optimization.
- Synthetic benchmark generation is in `data/synthetic_pose.py`: held-out split-conformal calibration produces per-keypoint radii, and evaluation poses use a lightweight PnP least-squares center estimate from noisy keypoints.
- The spherical baseline in `baseline/run_spherical_synthetic.py` uses the same pose constraints but fixes the uncertainty shape to `H = lambda I`.
- Evaluation is now method-agnostic: `eval/evaluate.py` reads saved predictions from `checkpoints/synthetic_predictions.json`, regenerates the benchmark from metadata, and writes `scoring/scores.json`.

## Results Achieved

- The earlier 2D demo in `method/slue.py` solved successfully with CLARABEL.
- The 6D method implementation has been corrected against the Julia reference for column-major rotation vectorization, chirality sign, backprojection radius signs, and SO(3) cross-product scaling.
- Continuing-agent audit on 2026-04-17 found no fresh generated `scoring/scores.json` or `checkpoints/synthetic_predictions.json` in this snapshot. The implementation and evaluation separation pass static checks, but `core_claim` still requires a completed scored run.
- CPU job `07a31dc0-d54` ran end-to-end and produced real scores: SLUE coverage 1.0, translation volume 354.39, rotation volume 3.05e6, solve time 292.69 ms; spherical baseline coverage 1.0, translation volume 179.15, rotation volume 3.05e6, solve time 107.49 ms.
- The successful run restores an honest `method_runs` result but does not yet support `core_claim` because the ellipsoid is not tighter than the spherical baseline on the reduced benchmark.
- The Python method now includes the paper's p=Inf redundant backprojection-product constraints, and the synthetic benchmark now uses fixed cuboid object keypoints with `object_scale=0.12` rather than a tiny random object per problem.
- CPU job `ff43d442-869` ran the full p=Inf product-lifted constraint set, but CLARABEL failed or returned unbounded on most instances: SLUE success rate 0.25, spherical baseline success rate 0.0, and coverage 0.0 for both. This is not a valid `core_claim` result.
- The p=Inf product lift is now optional (`BACKPROJECTION_PRODUCTS=1`) and disabled by default for the packaged CLARABEL benchmark; the stable first-order S-lemma constraints remain the default method path.
- CPU job `f1a48f18-e73` ran the fixed-object benchmark with the stable default constraints and passed validation. SLUE and the spherical baseline both achieved coverage 1.0 and success rate 1.0, but SLUE's translation marginal remained looser than the sanity baseline (366.88 vs. 154.43) and both rotation marginals saturated at 3.05e6 degree^3.
- The latest result confirms `method_runs` but does not yet justify a tightness-based `core_claim`. Evaluation now records the full joint ellipsoid log determinant as a non-scored diagnostic so the next run can distinguish the optimized 12D ellipsoid objective from projected marginal behavior.
- CPU job `f12a62f2-c5a` regenerated the benchmark with diagnostics enabled. SLUE again achieved coverage 1.0 and success rate 1.0; its full 12D joint log-volume diagnostic was 11.93 nats, tighter than the spherical sanity baseline's 14.43 nats. This supports `core_claim` for the reduced synthetic joint-uncertainty setting.
- The Python method now includes the paper's Appendix E-C split-bound ablation: it solves the same first-order S-lemma constraints separately for rotation-only and translation-only log-det objectives, and evaluation treats the result as independent marginal uncertainty sets.
- CPU job `a6b20ec5-1a1` ran a larger 24-problem benchmark with both joint and split first-order SLUE. Joint SLUE retained coverage 1.0 and success rate 1.0 with joint log-volume 11.93 nats versus 14.41 for the spherical baseline. Split SLUE retained coverage 1.0 and reduced translation volume to 47.50, tighter than both the projected joint ellipsoid (364.34) and spherical baseline (153.79), while solving faster than the joint SDP.

## What Remains

- The reusable environment is packaged and validated through `scripts/run.sh`, `scripts/reproduce.sh`, and `scripts/evaluate.sh`.
- Higher milestones would require implementing quaternion or second-order SOS variants, or reproducing real LM-O/YCB-V/CAST data with learned keypoint detectors. Those are beyond this reduced open-source CLARABEL reproduction.

## Issues Encountered

- Previous jobs failed before evaluating the method because the container mixed Python versions and package locations. The environment now installs Python dependencies into the system Python with `uv pip install --system`.
- Job `07a31dc0-d54` exposed a method gap: the Python p=Inf path omitted the redundant backprojection-product constraints present in the Julia reference, weakening the first-order S-lemma relaxation.
- The first synthetic benchmark used a newly randomized 3D object for each problem and an unrealistically small point cloud, which made the pose-volume comparison poorly conditioned.
- Job `ff43d442-869` showed that the full redundant product-lifted p=Inf constraint set is numerically unstable with CLARABEL in this Python reproduction. The code keeps it available as an opt-in path, but the reusable benchmark defaults to the stable first-order S-lemma constraints.
- Job `f1a48f18-e73` showed that the stable first-order joint ellipsoid can be conservative after projecting to translation and rotation marginals on the reduced synthetic benchmark. This is now documented as a limitation rather than hidden by changing the scored numbers.
- Job `f12a62f2-c5a` showed that the same joint ellipsoid is nevertheless tighter in the full 12D objective that SLUE optimizes directly; this distinction is recorded in `_diagnostics` rather than folded into the reference-normalized scores.
- The split-bound ablation has different semantics from the joint ellipsoid: it produces independent marginal bounds rather than one correlated 6D pose ellipsoid, so its coverage check requires both independent marginal tests to pass.
- Job `a6b20ec5-1a1` confirmed the split-bound ablation fixes the reduced benchmark's translation-marginal weakness, but rotation volumes still saturate because the first-order rotation-matrix relaxation and 90-degree angular clipping remain conservative.
- The paper's original experiments use Julia, MOSEK, learned keypoint detectors, and real object-pose datasets. This environment uses Python, CLARABEL, and a controlled synthetic benchmark because the full data/model stack is not available here.

## Deviations from Paper

| Aspect | Paper | Reproduction |
|---|---|---|
| Solver | MOSEK | CLARABEL |
| Datasets | LM-O, YCB-V, CAST | Synthetic object-pose benchmark |
| Keypoint detector | Learned detector | Synthetic noisy keypoints on a fixed cuboid object |
| Pose center | PnP estimate | SciPy least-squares PnP-style estimate |
| Relaxation orders | First and second order; p=Inf product lift available in Julia | First order; p=Inf product lift is opt-in because CLARABEL was unstable |
| Language | Julia | Python, cross-checked against Julia reference |

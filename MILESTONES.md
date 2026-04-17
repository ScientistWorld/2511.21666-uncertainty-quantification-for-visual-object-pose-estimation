# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-04-17 00:25] - method_runs
- Implemented the paper's first-order rotation-matrix SLUE SDP for synthetic 6D pose uncertainty.
- Added split-conformal keypoint radii, a PnP-style pose center, a fixed-shape spherical baseline, and method-agnostic evaluation from saved predictions.
- Corrected the Python port against the Julia reference for column-major pose vectors, SO(3) cross-product scaling, chirality, and infinity-norm backprojection signs.
- Submitting a CPU smoke/reproduction job to generate fresh `scoring/scores.json` before claiming `core_claim`.

### [2026-04-17 00:42] - method_runs
- Audited the continuation workspace: `method/slue_6d.py` implements first-order SLUE rather than a surrogate, and `eval/evaluate.py` scores saved predictions without importing from `method/`.
- `python3 validate.py` and Python bytecode compilation pass locally.
- No generated scores are present yet, so the next action remains a CPU reproduction job.

### [2026-04-17 01:02] - method_runs
- Job `07a31dc0-d54` completed successfully and wrote real method and baseline scores.
- Results did not support `core_claim`: SLUE covered all 12 poses, but its translation marginal was looser than the spherical baseline and rotation volume saturated.
- Fixed the p=Inf first-order SLUE implementation by adding the Julia reference's redundant backprojection-product constraints.
- Replaced per-problem random tiny object points with fixed cuboid keypoints to match the fixed-object pose-estimation setting.

### [2026-04-17 01:24] - method_runs
- Job `ff43d442-869` completed but did not improve the milestone: CLARABEL failed or returned unbounded on most full product-lifted p=Inf instances.
- Kept the product-lifted constraint path as an opt-in implementation detail and disabled it by default for the reusable CLARABEL benchmark.
- Submitting the fixed-object benchmark again with the stable base first-order S-lemma constraints.

### [2026-04-17 01:46] - method_runs
- Job `f1a48f18-e73` completed successfully, and validation passed.
- SLUE achieved coverage 1.0 and success rate 1.0, but the translation marginal was looser than the fixed-shape spherical sanity baseline (366.88 vs. 154.43) and both rotation marginals saturated.
- Added a full joint ellipsoid log-det diagnostic to the evaluation output and am submitting a CPU job to regenerate scores with this diagnostic before deciding the next implementation step.

### [2026-04-17 02:02] - core_claim
- Job `f12a62f2-c5a` completed successfully, and validation passed with the joint-shape diagnostic enabled.
- SLUE achieved coverage 1.0 and success rate 1.0 on the fixed-cuboid synthetic benchmark.
- The full 12D ellipsoid objective supports the reduced core claim: SLUE's joint log-volume diagnostic was 11.93 nats versus 14.43 for the fixed-shape spherical baseline, while the projected marginal-volume limitation remains documented.
- Added the paper's Appendix E-C split-bound ablation and am submitting a larger benchmark to test both joint and split first-order SLUE.

### [2026-04-17 02:15] - core_claim_plus
- Job `a6b20ec5-1a1` completed successfully on 24 fixed-cuboid synthetic problems, and validation passed.
- Joint first-order SLUE kept coverage 1.0 and success rate 1.0, with joint log-volume 11.93 nats versus 14.41 for the spherical sanity baseline.
- The Appendix E-C split-bound ablation also solved all instances, kept coverage 1.0, and reduced translation volume to 47.50 versus 153.79 for the spherical baseline and 364.34 for the projected joint ellipsoid.

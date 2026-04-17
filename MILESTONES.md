# Reproduction Milestones

**Current: method_runs**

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

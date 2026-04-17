# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-04-17 00:25] - method_runs
- Implemented the paper's first-order rotation-matrix SLUE SDP for synthetic 6D pose uncertainty.
- Added split-conformal keypoint radii, a PnP-style pose center, a fixed-shape spherical baseline, and method-agnostic evaluation from saved predictions.
- Corrected the Python port against the Julia reference for column-major pose vectors, SO(3) cross-product scaling, chirality, and infinity-norm backprojection signs.
- Submitting a CPU smoke/reproduction job to generate fresh `scoring/scores.json` before claiming `core_claim`.

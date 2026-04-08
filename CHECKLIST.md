# Reproduction Checklist

Check off items as you complete them. Order doesn't matter — work however makes sense for this paper.

## Briefing
- [x] `briefing/problem.md` (method-agnostic)
- [x] `briefing/evaluation.md` (method-agnostic)
- [x] `briefing/method.md`
- [x] `briefing/overview.md`

## Scoring
- [x] `scoring/reference.json` — paper's reported numbers
- [ ] Workspace validated via `python validate.py`
- [x] `scoring/scores.json` — reproduced numbers (must match reference.json experiment/metric structure)
- [x] `scoring/TARGETS.md` — primary, constraint, and ablation targets (do not edit until wrap up)
- [x] `scoring/CONSTRAINTS.md` — what a scientist must hold fixed (do not edit until wrap up)
- [x] `scoring/DIRECTION.md` — research direction scope for scientist (do not edit until wrap up)

## Code
- [x] Method implementation in `method/slue.py`
- [x] Synthetic data generator in `method/synthetic_data.py`
- [x] Test script in `method/test_slue.py`
- [x] Evaluation code in `eval/evaluate.py`
- [ ] Baseline implementation in `baseline/` (spherical bound)

## Scripts
- [x] `scripts/evaluate.sh`
- [x] `scripts/reproduce.sh`
- [x] `scripts/download.sh` (idempotent, size comment at top)
- [x] `scripts/method.sh`
- [ ] `scripts/baseline.sh` (if applicable)

## Environment
- [x] `environment/container.def` (nvidia/cuda:12.1.0-runtime-ubuntu22.04)
- [x] `environment/setup.sh` (numpy, scipy, cvxpy, clarabel, scs, osqp, highspy)

## Data
- [x] Synthetic cube keypoints as data substitute
- [ ] Real datasets (LM-O, YCB-V, CAST) — not available, using synthetic data instead

## Milestones
- [x] `method_runs` — SLUE executes end-to-end (SDP solves, returns H matrix)
- [ ] `core_claim` — ground truth inside ellipsoid at correct coverage rate (0/20 at κ=0 due to duality gap)
- [ ] `core_claim_plus` — additional settings
- [ ] `secondary_claims`
- [ ] `majority`
- [ ] `near_complete`
- [ ] `full`

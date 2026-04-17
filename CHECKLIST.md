# Reproduction Checklist

Check off items as you complete them. Order doesn't matter — work however makes sense for this paper.

## Briefing
- [x] `briefing/problem.md` (method-agnostic)
- [x] `briefing/evaluation.md` (method-agnostic)
- [x] `briefing/method.md`
- [x] `briefing/overview.md`

## Scoring
- [x] `scoring/reference.json` — paper's reported numbers
- [x] Workspace validated via `python validate.py --reference-only`
- [x] `scoring/scores.json` — reproduced method and baseline numbers from the stable fixed-object benchmark
- [x] `scoring/TARGETS.md` — primary, constraint, and ablation targets (do not edit until wrap up)
- [x] `scoring/CONSTRAINTS.md` — what a scientist must hold fixed (do not edit until wrap up)
- [x] `scoring/DIRECTION.md` — research direction scope for scientist (do not edit until wrap up)

## Code
- [x] Method implementation in `method/slue_6d.py`
- [x] Split-bound ablation in `method/slue_6d.py`
- [x] Synthetic data generator in `data/synthetic_pose.py`
- [x] Method runner in `method/run_synthetic.py`
- [x] Evaluation code in `eval/evaluate.py`
- [x] Baseline implementation in `baseline/` (spherical bound)

## Scripts
- [x] `scripts/evaluate.sh`
- [x] `scripts/reproduce.sh`
- [x] `scripts/download.sh` (idempotent, size comment at top)
- [x] `scripts/method.sh`
- [x] `scripts/baseline.sh` (if applicable)

## Environment
- [x] `environment/container.def` (Ubuntu 22.04, Python runtime)
- [x] `environment/setup.sh` (numpy, scipy, cvxpy, clarabel, scs, ecos)

## Data
- [x] Synthetic pose keypoints as data substitute
- [ ] Real datasets (LM-O, YCB-V, CAST) — not available, using synthetic data instead

## Milestones
- [x] `method_runs` — SLUE executes end-to-end (SDP solves, returns H matrix)
- [x] `core_claim` — reduced synthetic joint ellipsoid has calibrated coverage and tighter full 12D volume than the fixed-shape sanity baseline
- [x] `core_claim_plus` — larger run scored the split-bound ablation and improved translation volume
- [ ] `secondary_claims`
- [ ] `majority`
- [ ] `near_complete`
- [ ] `full`

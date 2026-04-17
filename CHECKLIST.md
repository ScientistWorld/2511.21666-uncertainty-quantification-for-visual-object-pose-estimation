# Reproduction Checklist

Check off items as you complete them. Order doesn't matter — work however makes sense for this paper.

## Briefing
- [x] `briefing/problem.md` (method-agnostic)
- [x] `briefing/evaluation.md` (method-agnostic)
- [x] `briefing/method.md`
- [x] `briefing/overview.md`

## Scoring
- [x] `scoring/reference.json` — alpha-specific reduced benchmark entries with paper-reported LM-O coverage/runtime values only
- [x] Workspace validated via `python validate.py --compare`
- [x] `scoring/scores.json` — SOS2 hierarchy results included (joint vol 5.55 vs 11.93 nats)
- [x] `scoring/TARGETS.md` — updated for alpha sweep and relaxation hierarchy
- [x] `scoring/CONSTRAINTS.md` — updated for SOS2
- [x] `scoring/DIRECTION.md` — updated for SOS2
- [x] `VERIFICATION.md` — final quality-check report

## Code
- [x] Method implementation in `method/slue_6d.py` (first-order rotation matrix)
- [x] Split-bound ablation in `method/slue_6d.py`
- [x] Second-order SOS SLUE in `method/slue_6d.py` (quaternion form, κ=2)
- [x] Synthetic data generator in `data/synthetic_pose.py`
- [x] Method runner in `method/run_synthetic.py` (with --run-sos2 flag)
- [x] Evaluation code in `eval/evaluate.py` (handles rotation-matrix and quaternion ellipsoids)
- [x] Baseline implementation in `baseline/` (spherical bound)

## Scripts
- [x] `scripts/evaluate.sh`
- [x] `scripts/reproduce.sh` (includes SOS2)
- [x] `scripts/download.sh` (idempotent, size comment at top)
- [x] `scripts/method.sh`
- [x] `scripts/baseline.sh`

## Environment
- [x] `environment/container.def` (Ubuntu 22.04, Python runtime)
- [x] `environment/setup.sh` (numpy, scipy, cvxpy, clarabel, scs, ecos)

## Data
- [x] Synthetic pose keypoints as data substitute
- [ ] Real datasets (LM-O, YCB-V, CAST) and detector outputs

## Milestones
- [x] `method_runs` — SLUE executes end-to-end (SDP solves, returns H matrix)
- [x] `core_claim` — reduced synthetic joint ellipsoid has calibrated coverage and tighter full 12D volume than the fixed-shape sanity baseline
- [x] `core_claim_plus` — alpha=0.4 reduced benchmark completed and validated
- [x] `secondary_claims` — SOS2 improves direct joint log-volume and split-bound SLUE improves translation volume on the reduced benchmark
- [ ] `majority`
- [ ] `near_complete`
- [ ] `full`

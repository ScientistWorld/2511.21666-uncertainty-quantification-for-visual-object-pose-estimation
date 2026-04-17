# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-04-17 01:20] - core_claim (Iteration 2 start)
- Starting Iteration 2 from core_claim baseline
- Implemented second-order SOS SLUE (κ=2) quaternion relaxation
- Local test confirms ~10× tighter log-det vs first-order
- Submitted job to run full benchmark with relaxation hierarchy comparison

### [2026-04-17 00:58] - core_claim (Iteration 1 end)
- Split-bound ablation produces tighter translation volume (47.5 vs 153.8 spherical)
- Joint 12D log-volume 11.93 nats vs 14.41 for spherical baseline
- Environment packaged and validated

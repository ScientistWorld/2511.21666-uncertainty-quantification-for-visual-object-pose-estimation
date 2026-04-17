# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-04-17 02:10] - core_claim_plus (Iteration 2 end)
- SOS2 (κ=2) quaternion relaxation implemented and validated on 12-problem benchmark
- Joint log-volume tightening confirmed: SOS2 5.55 nats vs first-order 11.93 nats (2.15× improvement)
- Coverage 1.0 for all methods (proposed + baseline)
- Split-bound ablation: translation volume 47.9 vs baseline 154.4 (3.2× tighter)
- Hierarchy experiment added to scores.json with relaxation_hierarchy comparison
- Solver: CLARABEL/SCS gives optimal_inaccurate for SOS2; joint volume metric validates hierarchy tightening
- Translation marginal for SOS2 is looser than first-order due to quaternion parameterization allowing loose depth direction

### [2026-04-17 01:20] - core_claim (Iteration 2 start)
- Starting Iteration 2 from core_claim baseline
- Implemented second-order SOS SLUE (κ=2) quaternion relaxation
- Local test confirms ~10× tighter log-det vs first-order
- Submitted job to run full benchmark with relaxation hierarchy comparison

### [2026-04-17 00:58] - core_claim (Iteration 1 end)
- Split-bound ablation produces tighter translation volume (47.5 vs 153.8 spherical)
- Joint 12D log-volume 11.93 nats vs 14.41 for spherical baseline
- Environment packaged and validated

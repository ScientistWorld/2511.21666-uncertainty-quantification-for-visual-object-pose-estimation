# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-04-07 22:00] - none
- Just started reproduction work
- Read the paper and identified key components

### [2026-04-08 03:30] - method_runs
- Fixed SO(3) Q matrices Q9=(2,6,1)(3,5,-1)(1,10,-1) and Q13=(9,4,1)(10,3,-1)(1,5,-1). Verified all 15 Q matrices satisfy Q(x_bar)=0 at valid rotations.
- Fixed `make_linear_constraint` sign: removed negation, now uses `0.5*(outer(l,e1)+outer(e1,l))`.
- Added CLARABEL tolerance parameters: `tol_gap_abs=1e-2, tol_gap_rel=1e-2, tol_feas=1e-4, max_iter=500`.
- Solver converges (optimal status) and computes volumes. Translation volumes ~52 for synthetic data.
- Local environment: disk-full on FUSE overlay. Working packages in /usr/local/mypackages.
- Note: ellipsoid tightness (coverage) depends on tolerance/feasibility tradeoffs and will be evaluated in container.

### [2026-04-08 07:00] - method_runs (constraint fixes)
- CRITICAL FIX: Chirality constraint used wrong Kronecker layout. `np.kron(b_i, e3)` gives `[0,0,b_x,0,0,b_y,0,0,b_z]` but rotation indices are at positions [8,9,10] → coefficients for r3 are [0,0,0]. Fixed to `np.kron(e3, b_i)` = `[0,0,b_x,0,0,b_y,0,0,b_z]` at positions [2,5,8], which correctly maps to r3 coefficients.
- CRITICAL FIX: Backprojection deviation term used column-major flattening `flatten('F')` giving wrong coefficient grouping. Fixed to row-major reshape: `np.kron(b_i, M_j).reshape(3,3).flatten()`.
- CRITICAL FIX: Lower bound constraint had wrong sign (`-kron_bi_Mj - r_i*kron_e3_bi`). Fixed to `-kron_bi_Mj + r_i*kron_e3_bi`.
- CRITICAL FIX: Upper bound sign was also wrong (`kron_bi_Mj - r_i*kron_e3_bi`). Fixed to `kron_bi_Mj + r_i*kron_e3_bi`.
- CLARABEL tolerance tightened: `tol_gap_abs=5e-3, tol_gap_rel=5e-3, tol_feas=1e-5`.
- Container updated to Python 3.12-slim base image.
- All scripts updated to use CLARABEL (SCS unavailable).

## Stop Justification

<!-- NOT STOPPING — job submitted for validation -->

# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-04-07 22:00] - none
- Just started reproduction work
- Read the paper and identified key components

### [2026-04-08] - method_runs
- SLUE implementation: SDP-based minimum-volume ellipsoid via S-Lemma.
- SO(3) constraints: 15 quadratic equality constraints (Q1-Q15).
- Inequality constraints: chirality (depth>=0) + backprojection bounds.
- CLARABEL solver with tolerances: tol_gap=5e-3, tol_feas=1e-5.
- Scripts: evaluate on 20 synthetic problems, produce scores.json.

### [2026-04-08] - method_runs (constraint fixes)
- CRITICAL: Chirality kron(e3,b_i) not kron(b_i,e3).
- CRITICAL: Backproj deviation reshape row-major not col-major flatten.
- CRITICAL: Upper/lower bounds: +r_i*depth not -r_i*depth.
- CLARABEL: tol_gap=5e-3, tol_feas=1e-5 (previous were too loose).

### [2026-04-08 03:30] - method_runs
- Fixed SO(3) Q matrices Q9=(2,6,1)(3,5,-1)(1,10,-1) and Q13=(9,4,1)(10,3,-1)(1,5,-1). Verified all 15 Q matrices satisfy Q(x_bar)=0 at valid rotations.
- Fixed `make_linear_constraint` sign: removed negation, now uses `0.5*(outer(l,e1)+outer(e1,l))`.
- Added CLARABEL tolerance parameters: `tol_gap_abs=1e-2, tol_gap_rel=1e-2, tol_feas=1e-4, max_iter=500`.
- Solver converges (optimal status) and computes volumes. Translation volumes ~52 for synthetic data.
- Local environment: disk-full on FUSE overlay. Working packages: numpy 1.26.4 + cvxpy 1.6.0 + clarabel 0.11.1 in /usr/local/mypackages.
- Note: ellipsoid tightness (coverage) depends on tolerance/feasibility tradeoffs and will be evaluated in container.

## Stop Justification

<!-- NOT STOPPING — job submitted for validation -->

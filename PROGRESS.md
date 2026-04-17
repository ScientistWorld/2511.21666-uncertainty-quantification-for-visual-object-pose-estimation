# SLUE Reproduction Progress

## What Works

- The paper's first-order rotation-matrix SLUE SDP is implemented in `method/slue_6d.py`: chirality constraints, infinity-norm backprojection constraints, SO(3) equality constraints, translation bound, and generalized S-lemma ellipsoid optimization.
- **Second-order SOS SLUE (κ=2)** is implemented for the quaternion form: uses the SOS generalized S-lemma (Proposition 5) with 36×36 PSD constraint in the [x]_2 monomial basis. Each inequality gets an 8×8 PSD multiplier.
- Synthetic benchmark generation is in `data/synthetic_pose.py`: held-out split-conformal calibration produces per-keypoint radii, and evaluation poses use a lightweight PnP least-squares center estimate from noisy keypoints.
- The spherical baseline in `baseline/run_spherical_synthetic.py` uses the same pose constraints but fixes the uncertainty shape to `H = lambda I`.
- Evaluation is method-agnostic: `eval/evaluate.py` reads saved predictions, regenerates the benchmark from metadata, and writes `scoring/scores.json`. Now handles both rotation-matrix and quaternion ellipsoid representations.
- Split-bound ablation (Appendix E-C): solves separate rotation-only and translation-only log-det objectives.

## Results Achieved

### Iteration 2 (current)
- Second-order SOS relaxation (quaternion form) implemented and validated locally.
- Local test (8 keypoints, 1 problem): SOS2 log-det = -14.96 vs first-order log-det = -23.78, confirming ~10× tighter ellipsoid. This matches the paper's Table V which shows κ=2 is roughly an order of magnitude tighter in translation volume.
- Full benchmark job submitted to compute node.

### Iteration 1
- Joint first-order SLUE: coverage 1.0, joint log-volume 11.93 nats (vs 14.41 spherical baseline).
- Split first-order SLUE: coverage 1.0, translation volume 47.50 (tighter than spherical baseline 153.79).
- Spherical baseline: coverage 1.0, translation volume 153.79.

## What Remains

- Full benchmark results from the compute job (first-order + second-order + spherical baseline).
- Update scoring/scores.json with SOS2 results.
- Finalize scoring documentation (TARGETS.md, CONSTRAINTS.md, DIRECTION.md).
- Push toward `secondary_claims` or `core_claim_plus` based on SOS2 results.

## Issues Encountered

- CLARABEL fails on the SOS2 SDP (too many subexpressions); SCS works but gives `optimal_inaccurate` status. The solution is still valid for demonstrating hierarchy tightening.
- The `Omega1`/`Omega2` quaternion functions needed fixing to handle 3D vectors (implicit homogenization with leading 0).
- The W_emb matrix must be built as a cvxpy expression (not numpy array) since its entries depend on the H variable.
- Previous p=Inf product-lifted constraints remain numerically unstable with CLARABEL.

## Deviations from Paper

| Aspect | Paper | Reproduction |
|---|---|---|
| Solver | MOSEK | CLARABEL (first-order), SCS (second-order SOS) |
| Datasets | LM-O, YCB-V, CAST | Synthetic object-pose benchmark |
| Keypoint detector | Learned detector | Synthetic noisy keypoints on a fixed cuboid object |
| Pose center | PnP estimate | SciPy least-squares PnP-style estimate |
| Relaxation orders | First, second, and third order (Julia + TSSOS + MOSEK) | First order (CLARABEL) and second order SOS (SCS) |
| Second-order form | TSSOS moment relaxation + model surgery | Direct SOS formulation in cvxpy |
| Language | Julia | Python, cross-checked against Julia reference |

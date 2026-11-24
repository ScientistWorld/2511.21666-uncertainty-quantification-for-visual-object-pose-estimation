# Evaluation protocol

`scripts/evaluate_train.sh` (visible slice) and `scripts/evaluate_test.sh` (hidden test) take
no arguments. Each evaluator builds its own problems from its own seeds, writes the public
inputs to a temporary file, runs `bash scripts/predict.sh <problems.json> <predictions.json>`,
and only after the method has returned rebuilds the ground truth and scores **every entry**
of the predictions file plus its own baselines. Scores go to `scoring/scores_train.json` /
`scoring/scores_test.json` under `experiments.<experiment>.results.<entry>`.
`eval/train/evaluate.py` contains the same constraint sets and certificate checker as the
hidden test; use it (and `data/synthetic_pose.py`) while developing.

## Bound format
```
{"representation": "rm" | "quat",
 "pieces": [{"block": "joint" | "rotation" | "translation",
             "H": symmetric positive-definite matrix,
             "certificate": {...}}, ...]}            (1 to 8 pieces)
```
A piece is the ellipsoid (z_B - z_bar_B)' H (z_B - z_bar_B) <= 1 in raw pose coordinates
- `rm`:   z = [vec_F(R); t] in R^12 (column-major vec), z_bar = [vec_F(R_center); t_center];
  blocks joint = 0..11, rotation = 0..8, translation = 9..11.
- `quat`: z = [q; t] in R^7, q = Hamilton unit quaternion [w, x, y, z]; z_bar = [q_bar; t_center]
  with q_bar the quaternion of R_center with w >= 0; blocks joint = 0..6, rotation = 0..3,
  translation = 4..6.

The bound must cover translation (a joint or translation piece) and rotation (a joint or
rotation piece). The translation marginal of a joint piece is its orthogonal projection
(inv of the translation block of H^-1); the axis-angle marginal is the projection onto
omega*sin(theta) (rm) or omega*sin(theta/2) (quat) of the rotation block, where
R = R_omega(theta) R_center. If several pieces bound the same marginal, the smaller is used.
A rotation-matrix rotation block can only bound the angle when it keeps theta <= 90 deg,
i.e. when r_bar' Hr^-1 r_bar <= 4 (r_bar = vec_F(R_center), Hr the rotation-block
ellipsoid); otherwise that bound claims no rotation information and gets the capped
rotation volume.

## Certificates (checked exactly)
Canonical coordinates: homogeneous x = [x0; u] with z = x0 z_bar + D u,
D = diag(1 x9, 0.1 x3) for `rm`, 0.1 I_7 for `quat`. Every constraint matrix A of P_inf in
[x0; z] coordinates is transformed to T'AT (T maps [x0; u] to [x0; z]), symmetrised and
divided by its Frobenius norm. Canonical lists (index order matters):

`rm`, 537 inequalities x'A_i x <= 0: 0-7 chirality of keypoint i (-depth_i);
8-39 backprojection of keypoint i, image row j, sign s at 8 + 4i + 2j + (0 for s=+, 1 for s=-)
(s a_ij'p_i - r_i depth_i, a_ij = K'e_j - y_ij e_3, p_i = R b_i + t);
40-535 pairwise products -(c_a'z)(c_b'z) of the 32 backprojection half-spaces (a < b, in
itertools.combinations order); 536 translation prior ||t||^2 - tbound.
15 equalities: unit column norms (3), orthogonal columns (0,1), (0,2), (1,2), and the
right-hand rule r_1 x r_2 = r_3, r_2 x r_3 = r_1, r_3 x r_1 = r_2 (3 each).

`quat`, 42 inequalities: keypoint i at 5i (chirality) and 5i+1 .. 5i+4 (backprojection,
(j, s) = (0,+), (0,-), (1,+), (1,-)); 40 translation prior; 41 hemisphere -x0 q_bar'q.
1 equality: q'q - x0^2.

A certificate of order k for a piece with block B proves the polynomial identity

    x0^{2k} - x0^{2k-2} u_B' (D_B H D_B) u_B
        = m_k' G m_k + sum_T s_T(x) prod_{i in T} (-x'A_i x) + sum_j mu_j(x) x'Q_j x,

where m_d is the vector of degree-d monomials of x in
`itertools.combinations_with_replacement(range(n+1), d)` order, s_T = m_{d}' L_T m_{d}
(d = k - |T|, L_T PSD) and mu_j = m_{k-1}' M_j m_{k-1} (M_j symmetric). JSON:
```
{"order": k,
 "gram": G,                                                (|m_k| x |m_k|)
 "terms": [{"constraints": [i] or [i, j], "gram": L_T}, ...],
 "equalities": [{"constraint": j, "gram": M_j}, ...]}
```
Supported orders: `rm` 1-2, `quat` 1-4. The checker projects every L_T onto the PSD cone,
computes the identity residual, and accepts iff the smallest eigenvalue of G exceeds the
spectral norm of the minimum-norm Gram matrix of the residual plus a floating-point error
bound. In exact arithmetic this proves u_B' (D_B H D_B) u_B <= 1 on P_inf; a solver
certificate needs a small PSD margin on G to pass.

## Metrics (per experiment, means over its problems)
| metric | direction | per-problem value |
|---|---|---|
| `log10_translation_volume` | lower | log10((4 pi/3) / sqrt(det H_t)) in m^3, capped at the translation-prior ball (3.622) |
| `log10_rotation_volume` | lower | log10((4 pi/3) theta_1 theta_2 theta_3) in deg^3, theta_i = arcsin(1/sqrt(eig_i)) (x2 for quat), each clipped at 90 deg; cap 6.485 |
| `valid_bound_rate` | higher | 1 if every piece's certificate verifies and the marginals contain every known pose of P_inf |

A null, uncertified or invalid problem counts at the cap in both volumes. An entry fails
outright (cap, cap, 0) if any bound has an impossible value (non-finite, non-symmetric, not
positive definite, wrong shape, unknown representation or block), if `predict.sh` crashes or
the entry is missing, or if its valid-bound rate is below 0.95. Ground-truth coverage is
reported as a diagnostic only (the ground truth lies outside P_inf for most alpha = 0.4
problems, as expected for 8 boxes at 60% each).

## Evaluator baselines (computed inside the evaluator, certified the same way)
- `slue_rm_order1`: the first-order ellipsoid on the rotation-matrix constraint list above.
- `spherical_baseline`: fixed-shape spheres (scale only), separate rotation and translation.
Entries named like a baseline in the predictions file are ignored.

## Experiments
| experiment | slice | alpha | problems |
|---|---|---|---|
| `synthetic_pose_uncertainty_alpha01` / `_alpha04` | train (visible) | 0.1 / 0.4 | 24 each |
| `synthetic_pose_uncertainty_alpha01_hidden` / `_alpha04_hidden` | hidden test | 0.1 / 0.4 | 48 each |

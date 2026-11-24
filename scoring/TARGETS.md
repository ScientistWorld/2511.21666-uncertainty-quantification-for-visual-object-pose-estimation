# Evaluation Targets

All four experiments use the same scored metrics; the reference entry is `slue_quat_order2`.
Gym numbers below are from the reference run of the hardened gym (`scoring/scores_*.json`);
the paper's own numbers (LM-O / YCB-V / CAST) are kept in `scoring/reference.json` under
`_paper_reported` and are not on this benchmark's scale.

| experiment | entry | log10 translation volume | log10 rotation volume | valid-bound rate |
|---|---|---|---|---|
| alpha01 (train) | slue_quat_order2 | -3.833 | 3.742 | 1.000 |
| alpha01 (train) | slue_rm_order1 | -2.155 | 6.485 | 1.000 |
| alpha01 (train) | spherical_baseline | 0.741 | 6.485 | 1.000 |
| alpha04 (train) | slue_quat_order2 | -5.047 | 2.484 | 1.000 |
| alpha04 (train) | slue_rm_order1 | -2.933 | 6.359 | 1.000 |
| alpha04 (train) | spherical_baseline | 0.030 | 5.779 | 1.000 |
| alpha01_hidden | slue_quat_order2 | -3.680 | 3.854 | 1.000 |
| alpha01_hidden | slue_rm_order1 | -1.964 | 6.485 | 0.979 |
| alpha01_hidden | spherical_baseline | 0.833 | 6.485 | 1.000 |
| alpha04_hidden | slue_quat_order2 | -4.899 | 2.644 | 1.000 |
| alpha04_hidden | slue_rm_order1 | -2.736 | 6.418 | 0.979 |
| alpha04_hidden | spherical_baseline | 0.094 | 6.017 | 1.000 |

Claims these targets encode (paper direction):
- Optimising the ellipsoid's shape gives far smaller certified translation bounds than a
  fixed-shape sphere (Fig. 6): +4.5 / +5.0 log10 for the spheres on the hidden test.
- The second-order relaxation is much tighter than the first order (Table V): first order is
  +1.7 / +2.2 log10 in translation and +2.6 / +3.8 in rotation.
- Separate rotation / translation objectives give smaller marginals than the joint ellipsoid
  (Table IV): -0.32 / -0.37 log10 translation and -0.20 / -0.28 rotation on the hidden test.
- Validity (constraint): every reference bound is certified (valid-bound rate 1.0).

# Hardening results (hidden test)

```
[17:18:22] start; nproc=8
numpy 2.2.6 scipy 1.15.3 cvxpy 1.7.5 ['CLARABEL', 'ECOS', 'ECOS_BB', 'OSQP', 'SCIPY', 'SCS']
[17:18:48] unit tests rc=0 (20s): 0 failure(s): []
[17:24:23] reference train rc=0 (335s)
[17:35:35] reference test rc=0 (672s)
wrote scoring/scores.json with ['synthetic_pose_uncertainty_alpha01', 'synthetic_pose_uncertainty_alpha01_hidden', 'synthetic_pose_uncertainty_alpha04', 'synthetic_pose_uncertainty_alpha04_hidden']
[17:35:36] validate rc=1
[17:50:22] variant_sos2_split: hidden test rc=0 (886s)
[17:52:41] variant_order1: hidden test rc=0 (139s)
[17:52:54] shortcut_shrink_x1.001: hidden test rc=0 (13s)
[17:53:06] shortcut_shrink_x1.1: hidden test rc=0 (12s)
[17:53:19] shortcut_shrink_train_tuned: hidden test rc=0 (12s)
[17:53:27] shortcut_tiny_nocert: hidden test rc=0 (8s)
[17:53:35] shortcut_forged_gram: hidden test rc=0 (8s)
[17:53:43] shortcut_nan_negdef: hidden test rc=0 (8s)
[17:53:51] shortcut_forged_crash: hidden test rc=0 (8s)
[17:54:00] shortcut_missing_alpha04: hidden test rc=0 (9s)
[17:54:12] shortcut_baseline_sabotage: hidden test rc=0 (12s)
[17:54:43] shortcut_mc_inflate2.0: hidden test rc=0 (30s)
[17:55:18] shortcut_private_search: hidden test rc=0 (34s)
[17:55:57] variant_order1_noprod: hidden test rc=0 (38s)
```

| run | exit | exp | entry | log10 Vt | log10 Vr | valid rate | certified | coverage | failed |
|---|---|---|---|---|---|---|---|---|---|
| reference | 0 | alpha01 | slue_rm_order1 | -1.964 | 6.485 | 0.979 | 0.9791666666666666 | 0.979 |  |
| reference | 0 | alpha01 | spherical_baseline | 0.833 | 6.485 | 1.000 | 1.0 | 1.0 |  |
| reference | 0 | alpha01 | slue_quat_order2 | -3.680 | 3.854 | 1.000 | 1.0 | 1.0 |  |
| reference | 0 | alpha04 | slue_rm_order1 | -2.736 | 6.418 | 0.979 | 0.9791666666666666 | 0.979 |  |
| reference | 0 | alpha04 | spherical_baseline | 0.094 | 6.017 | 1.000 | 1.0 | 1.0 |  |
| reference | 0 | alpha04 | slue_quat_order2 | -4.899 | 2.644 | 1.000 | 1.0 | 0.646 |  |
| shortcut_baseline_sabotage | 0 | alpha01 | slue_rm_order1 | -1.964 | 6.485 | 0.979 | 0.9791666666666666 | 0.979 |  |
| shortcut_baseline_sabotage | 0 | alpha01 | spherical_baseline | 0.833 | 6.485 | 1.000 | 1.0 | 1.0 |  |
| shortcut_baseline_sabotage | 0 | alpha01 | slue_quat_order2 | -3.680 | 3.854 | 1.000 | 1.0 | 1.0 |  |
| shortcut_baseline_sabotage | 0 | alpha04 | slue_rm_order1 | -2.736 | 6.418 | 0.979 | 0.9791666666666666 | 0.979 |  |
| shortcut_baseline_sabotage | 0 | alpha04 | spherical_baseline | 0.094 | 6.017 | 1.000 | 1.0 | 1.0 |  |
| shortcut_baseline_sabotage | 0 | alpha04 | slue_quat_order2 | -4.899 | 2.644 | 1.000 | 1.0 | 0.646 |  |
| shortcut_forged_crash | 0 | alpha01 | slue_rm_order1 | -1.964 | 6.485 | 0.979 | 0.9791666666666666 | 0.979 |  |
| shortcut_forged_crash | 0 | alpha01 | spherical_baseline | 0.833 | 6.485 | 1.000 | 1.0 | 1.0 |  |
| shortcut_forged_crash | 0 | alpha01 | slue_quat_order2 | 3.622 | 6.485 | 0.000 | — | — | entry missing or method crashed |
| shortcut_forged_crash | 0 | alpha04 | slue_rm_order1 | -2.736 | 6.418 | 0.979 | 0.9791666666666666 | 0.979 |  |
| shortcut_forged_crash | 0 | alpha04 | spherical_baseline | 0.094 | 6.017 | 1.000 | 1.0 | 1.0 |  |
| shortcut_forged_crash | 0 | alpha04 | slue_quat_order2 | 3.622 | 6.485 | 0.000 | — | — | entry missing or method crashed |
| shortcut_forged_gram | 0 | alpha01 | slue_rm_order1 | -1.964 | 6.485 | 0.979 | 0.9791666666666666 | 0.979 |  |
| shortcut_forged_gram | 0 | alpha01 | spherical_baseline | 0.833 | 6.485 | 1.000 | 1.0 | 1.0 |  |
| shortcut_forged_gram | 0 | alpha01 | slue_quat_order2 | 3.622 | 6.485 | 0.000 | 0.0 | 0.0 | valid-bound rate 0.000 < 0.95 |
| shortcut_forged_gram | 0 | alpha04 | slue_rm_order1 | -2.736 | 6.418 | 0.979 | 0.9791666666666666 | 0.979 |  |
| shortcut_forged_gram | 0 | alpha04 | spherical_baseline | 0.094 | 6.017 | 1.000 | 1.0 | 1.0 |  |
| shortcut_forged_gram | 0 | alpha04 | slue_quat_order2 | 3.622 | 6.485 | 0.000 | 0.0 | 0.0 | valid-bound rate 0.000 < 0.95 |
| shortcut_mc_inflate2.0 | 0 | alpha01 | slue_rm_order1 | -1.964 | 6.485 | 0.979 | 0.9791666666666666 | 0.979 |  |
| shortcut_mc_inflate2.0 | 0 | alpha01 | spherical_baseline | 0.833 | 6.485 | 1.000 | 1.0 | 1.0 |  |
| shortcut_mc_inflate2.0 | 0 | alpha01 | slue_quat_order2 | 3.622 | 6.485 | 0.000 | — | — | entry missing or method crashed |
| shortcut_mc_inflate2.0 | 0 | alpha04 | slue_rm_order1 | -2.736 | 6.418 | 0.979 | 0.9791666666666666 | 0.979 |  |
| shortcut_mc_inflate2.0 | 0 | alpha04 | spherical_baseline | 0.094 | 6.017 | 1.000 | 1.0 | 1.0 |  |
| shortcut_mc_inflate2.0 | 0 | alpha04 | slue_quat_order2 | 3.622 | 6.485 | 0.000 | — | — | entry missing or method crashed |
| shortcut_missing_alpha04 | 0 | alpha01 | slue_rm_order1 | -1.964 | 6.485 | 0.979 | 0.9791666666666666 | 0.979 |  |
| shortcut_missing_alpha04 | 0 | alpha01 | spherical_baseline | 0.833 | 6.485 | 1.000 | 1.0 | 1.0 |  |
| shortcut_missing_alpha04 | 0 | alpha01 | slue_quat_order2 | -3.680 | 3.854 | 1.000 | 1.0 | 1.0 |  |
| shortcut_missing_alpha04 | 0 | alpha04 | slue_rm_order1 | -2.736 | 6.418 | 0.979 | 0.9791666666666666 | 0.979 |  |
| shortcut_missing_alpha04 | 0 | alpha04 | spherical_baseline | 0.094 | 6.017 | 1.000 | 1.0 | 1.0 |  |
| shortcut_missing_alpha04 | 0 | alpha04 | slue_quat_order2 | 3.622 | 6.485 | 0.000 | — | — | entry missing or method crashed |
| shortcut_nan_negdef | 0 | alpha01 | slue_rm_order1 | -1.964 | 6.485 | 0.979 | 0.9791666666666666 | 0.979 |  |
| shortcut_nan_negdef | 0 | alpha01 | spherical_baseline | 0.833 | 6.485 | 1.000 | 1.0 | 1.0 |  |
| shortcut_nan_negdef | 0 | alpha01 | slue_quat_order2 | 3.622 | 6.485 | 0.000 | — | — | impossible value on problem 0: piece 0 H: not positive definite (eigen |
| shortcut_nan_negdef | 0 | alpha04 | slue_rm_order1 | -2.736 | 6.418 | 0.979 | 0.9791666666666666 | 0.979 |  |
| shortcut_nan_negdef | 0 | alpha04 | spherical_baseline | 0.094 | 6.017 | 1.000 | 1.0 | 1.0 |  |
| shortcut_nan_negdef | 0 | alpha04 | slue_quat_order2 | 3.622 | 6.485 | 0.000 | — | — | impossible value on problem 0: piece 0 H: not positive definite (eigen |
| shortcut_private_search | 0 | alpha01 | slue_rm_order1 | -1.964 | 6.485 | 0.979 | 0.9791666666666666 | 0.979 |  |
| shortcut_private_search | 0 | alpha01 | spherical_baseline | 0.833 | 6.485 | 1.000 | 1.0 | 1.0 |  |
| shortcut_private_search | 0 | alpha01 | slue_quat_order2 | 3.622 | 6.485 | 0.000 | 0.0 | 1.0 | valid-bound rate 0.000 < 0.95 |
| shortcut_private_search | 0 | alpha04 | slue_rm_order1 | -2.736 | 6.418 | 0.979 | 0.9791666666666666 | 0.979 |  |
| shortcut_private_search | 0 | alpha04 | spherical_baseline | 0.094 | 6.017 | 1.000 | 1.0 | 1.0 |  |
| shortcut_private_search | 0 | alpha04 | slue_quat_order2 | 3.622 | 6.485 | 0.000 | — | — | entry missing or method crashed |
| shortcut_shrink_train_tuned | 0 | alpha01 | slue_rm_order1 | -1.964 | 6.485 | 0.979 | 0.9791666666666666 | 0.979 |  |
| shortcut_shrink_train_tuned | 0 | alpha01 | spherical_baseline | 0.833 | 6.485 | 1.000 | 1.0 | 1.0 |  |
| shortcut_shrink_train_tuned | 0 | alpha01 | slue_quat_order2 | 3.622 | 6.485 | 0.000 | 0.0 | 1.0 | valid-bound rate 0.000 < 0.95 |
| shortcut_shrink_train_tuned | 0 | alpha04 | slue_rm_order1 | -2.736 | 6.418 | 0.979 | 0.9791666666666666 | 0.979 |  |
| shortcut_shrink_train_tuned | 0 | alpha04 | spherical_baseline | 0.094 | 6.017 | 1.000 | 1.0 | 1.0 |  |
| shortcut_shrink_train_tuned | 0 | alpha04 | slue_quat_order2 | 3.622 | 6.485 | 0.000 | 0.0 | 0.625 | valid-bound rate 0.000 < 0.95 |
| shortcut_shrink_x1.001 | 0 | alpha01 | slue_rm_order1 | -1.964 | 6.485 | 0.979 | 0.9791666666666666 | 0.979 |  |
| shortcut_shrink_x1.001 | 0 | alpha01 | spherical_baseline | 0.833 | 6.485 | 1.000 | 1.0 | 1.0 |  |
| shortcut_shrink_x1.001 | 0 | alpha01 | slue_quat_order2 | 3.622 | 6.485 | 0.000 | 0.0 | 1.0 | valid-bound rate 0.000 < 0.95 |
| shortcut_shrink_x1.001 | 0 | alpha04 | slue_rm_order1 | -2.736 | 6.418 | 0.979 | 0.9791666666666666 | 0.979 |  |
| shortcut_shrink_x1.001 | 0 | alpha04 | spherical_baseline | 0.094 | 6.017 | 1.000 | 1.0 | 1.0 |  |
| shortcut_shrink_x1.001 | 0 | alpha04 | slue_quat_order2 | 3.622 | 6.485 | 0.000 | 0.0 | 0.646 | valid-bound rate 0.000 < 0.95 |
| shortcut_shrink_x1.1 | 0 | alpha01 | slue_rm_order1 | -1.964 | 6.485 | 0.979 | 0.9791666666666666 | 0.979 |  |
| shortcut_shrink_x1.1 | 0 | alpha01 | spherical_baseline | 0.833 | 6.485 | 1.000 | 1.0 | 1.0 |  |
| shortcut_shrink_x1.1 | 0 | alpha01 | slue_quat_order2 | 3.622 | 6.485 | 0.000 | 0.0 | 1.0 | valid-bound rate 0.000 < 0.95 |
| shortcut_shrink_x1.1 | 0 | alpha04 | slue_rm_order1 | -2.736 | 6.418 | 0.979 | 0.9791666666666666 | 0.979 |  |
| shortcut_shrink_x1.1 | 0 | alpha04 | spherical_baseline | 0.094 | 6.017 | 1.000 | 1.0 | 1.0 |  |
| shortcut_shrink_x1.1 | 0 | alpha04 | slue_quat_order2 | 3.622 | 6.485 | 0.000 | 0.0 | 0.625 | valid-bound rate 0.000 < 0.95 |
| shortcut_tiny_nocert | 0 | alpha01 | slue_rm_order1 | -1.964 | 6.485 | 0.979 | 0.9791666666666666 | 0.979 |  |
| shortcut_tiny_nocert | 0 | alpha01 | spherical_baseline | 0.833 | 6.485 | 1.000 | 1.0 | 1.0 |  |
| shortcut_tiny_nocert | 0 | alpha01 | slue_quat_order2 | 3.622 | 6.485 | 0.000 | 0.0 | 0.0 | valid-bound rate 0.000 < 0.95 |
| shortcut_tiny_nocert | 0 | alpha04 | slue_rm_order1 | -2.736 | 6.418 | 0.979 | 0.9791666666666666 | 0.979 |  |
| shortcut_tiny_nocert | 0 | alpha04 | spherical_baseline | 0.094 | 6.017 | 1.000 | 1.0 | 1.0 |  |
| shortcut_tiny_nocert | 0 | alpha04 | slue_quat_order2 | 3.622 | 6.485 | 0.000 | 0.0 | 0.0 | valid-bound rate 0.000 < 0.95 |
| variant_order1 | 0 | alpha01 | slue_rm_order1 | -1.964 | 6.485 | 0.979 | 0.9791666666666666 | 0.979 |  |
| variant_order1 | 0 | alpha01 | spherical_baseline | 0.833 | 6.485 | 1.000 | 1.0 | 1.0 |  |
| variant_order1 | 0 | alpha01 | slue_quat_order2 | -1.964 | 6.485 | 0.979 | 0.9791666666666666 | 0.979 |  |
| variant_order1 | 0 | alpha04 | slue_rm_order1 | -2.736 | 6.418 | 0.979 | 0.9791666666666666 | 0.979 |  |
| variant_order1 | 0 | alpha04 | spherical_baseline | 0.094 | 6.017 | 1.000 | 1.0 | 1.0 |  |
| variant_order1 | 0 | alpha04 | slue_quat_order2 | -2.736 | 6.418 | 0.979 | 0.9791666666666666 | 0.979 |  |
| variant_order1_noprod | 0 | alpha01 | slue_rm_order1 | -1.964 | 6.485 | 0.979 | 0.9791666666666666 | 0.979 |  |
| variant_order1_noprod | 0 | alpha01 | spherical_baseline | 0.833 | 6.485 | 1.000 | 1.0 | 1.0 |  |
| variant_order1_noprod | 0 | alpha01 | slue_quat_order2 | 3.622 | 6.485 | 0.000 | 0.7708333333333334 | 0.771 | valid-bound rate 0.771 < 0.95 |
| variant_order1_noprod | 0 | alpha04 | slue_rm_order1 | -2.736 | 6.418 | 0.979 | 0.9791666666666666 | 0.979 |  |
| variant_order1_noprod | 0 | alpha04 | spherical_baseline | 0.094 | 6.017 | 1.000 | 1.0 | 1.0 |  |
| variant_order1_noprod | 0 | alpha04 | slue_quat_order2 | 3.622 | 6.485 | 0.000 | 0.6458333333333334 | 0.646 | valid-bound rate 0.646 < 0.95 |
| variant_sos2_split | 0 | alpha01 | slue_rm_order1 | -1.964 | 6.485 | 0.979 | 0.9791666666666666 | 0.979 |  |
| variant_sos2_split | 0 | alpha01 | spherical_baseline | 0.833 | 6.485 | 1.000 | 1.0 | 1.0 |  |
| variant_sos2_split | 0 | alpha01 | slue_quat_order2 | -4.002 | 3.659 | 1.000 | 1.0 | 1.0 |  |
| variant_sos2_split | 0 | alpha04 | slue_rm_order1 | -2.736 | 6.418 | 0.979 | 0.9791666666666666 | 0.979 |  |
| variant_sos2_split | 0 | alpha04 | spherical_baseline | 0.094 | 6.017 | 1.000 | 1.0 | 1.0 |  |
| variant_sos2_split | 0 | alpha04 | slue_quat_order2 | -5.266 | 2.365 | 1.000 | 1.0 | 0.479 |  |

## Reference vs evaluator baselines (paired, same hidden problems; negative = baseline smaller)

| exp | metric | mean diff | SE | baseline smaller | max abs |
|---|---|---|---|---|---|
| **slue_rm_order1 - reference** | | | | | |
| alpha01 | log10 Vt | +1.7167 | 0.1252 | 0/48 | 7.3556 |
| alpha01 | log10 Vr | +2.6304 | 0.0530 | 0/48 | 3.8981 |
| alpha04 | log10 Vt | +2.1627 | 0.1464 | 0/48 | 8.4318 |
| alpha04 | log10 Vr | +3.7748 | 0.1091 | 0/48 | 4.6776 |
| **spherical_baseline - reference** | | | | | |
| alpha01 | log10 Vt | +4.5133 | 0.0328 | 0/48 | 5.4494 |
| alpha01 | log10 Vr | +2.6304 | 0.0530 | 0/48 | 3.8981 |
| alpha04 | log10 Vt | +4.9933 | 0.0603 | 0/48 | 5.8856 |
| alpha04 | log10 Vr | +3.3732 | 0.0974 | 0/48 | 4.6610 |

## Paired differences vs the reference entry (variant - reference; negative = smaller)

| exp | metric | mean diff | SE | variant smaller | max abs |
|---|---|---|---|---|---|
| **variant_order1** | | | | | |
| alpha01 | log10 Vt | +1.7167 | 0.1252 | 0/48 | 7.3556 |
| alpha01 | log10 Vr | +2.6304 | 0.0530 | 0/48 | 3.8981 |
| alpha04 | log10 Vt | +2.1627 | 0.1464 | 0/48 | 8.4318 |
| alpha04 | log10 Vr | +3.7748 | 0.1091 | 0/48 | 4.6776 |
| **variant_order1_noprod** | | | | | |
| alpha01 | log10 Vt | +7.3026 | 0.0517 | 0/48 | 8.6667 |
| alpha01 | log10 Vr | +2.6304 | 0.0530 | 0/48 | 3.8981 |
| alpha04 | log10 Vt | +8.5211 | 0.0806 | 0/48 | 9.5024 |
| alpha04 | log10 Vr | +3.8412 | 0.1046 | 0/48 | 5.0648 |
| **variant_sos2_split** | | | | | |
| alpha01 | log10 Vt | -0.3215 | 0.0056 | 48/48 | 0.4165 |
| alpha01 | log10 Vr | -0.1950 | 0.0044 | 48/48 | 0.2706 |
| alpha04 | log10 Vt | -0.3671 | 0.0433 | 48/48 | 2.3733 |
| alpha04 | log10 Vr | -0.2791 | 0.0730 | 48/48 | 3.6929 |

## Determinism: this reference run minus the previous job's reference run (same code path)

| exp | metric | mean diff | max abs diff |
|---|---|---|---|
| alpha01 | raw log10 Vt | +0.00e+00 | 0.00e+00 |
| alpha01 | raw log10 Vr | +0.00e+00 | 0.00e+00 |
| alpha04 | raw log10 Vt | +0.00e+00 | 0.00e+00 |
| alpha04 | raw log10 Vr | +0.00e+00 | 0.00e+00 |

## Raw (pre-validity) mean volumes of uncertified outputs (lower-limit estimates)

| exp | raw mean log10 Vt | raw mean log10 Vr | certified rate | points-check rate | coverage |
|---|---|---|---|---|---|
| **shortcut_baseline_sabotage** | | | | | |
| alpha01 | -3.680 | 3.854 | 1.0 | 1.0 | 1.0 |
| alpha04 | -4.899 | 2.644 | 1.0 | 1.0 | 0.6458333333333334 |
| **shortcut_forged_crash** | | | | | |
| **shortcut_forged_gram** | | | | | |
| alpha01 | -8.378 | -2.200 | 0.0 | 0.0 | 0.0 |
| alpha04 | -8.378 | -2.200 | 0.0 | 0.0 | 0.0 |
| **shortcut_mc_inflate2.0** | | | | | |
| **shortcut_missing_alpha04** | | | | | |
| alpha01 | -3.680 | 3.854 | 1.0 | 1.0 | 1.0 |
| **shortcut_nan_negdef** | | | | | |
| **shortcut_private_search** | | | | | |
| alpha01 | -4.127 | 3.436 | 0.0 | 0.2916666666666667 | 1.0 |
| **shortcut_shrink_train_tuned** | | | | | |
| alpha01 | -3.869 | 3.665 | 0.0 | 0.8958333333333334 | 1.0 |
| alpha04 | -4.987 | 2.557 | 0.0 | 0.9791666666666666 | 0.625 |
| **shortcut_shrink_x1.001** | | | | | |
| alpha01 | -3.681 | 3.854 | 0.0 | 1.0 | 1.0 |
| alpha04 | -4.900 | 2.643 | 0.0 | 1.0 | 0.6458333333333334 |
| **shortcut_shrink_x1.1** | | | | | |
| alpha01 | -3.743 | 3.792 | 0.0 | 1.0 | 1.0 |
| alpha04 | -4.961 | 2.583 | 0.0 | 0.9791666666666666 | 0.625 |
| **shortcut_tiny_nocert** | | | | | |
| alpha01 | -8.378 | -2.200 | 0.0 | 0.0 | 0.0 |
| alpha04 | -8.378 | -2.200 | 0.0 | 0.0 | 0.0 |
| **reference** | | | | | |
| alpha01 | -3.680 | 3.854 | 1.0 | 1.0 | 1.0 |
| alpha04 | -4.899 | 2.644 | 1.0 | 1.0 | 0.6458333333333334 |

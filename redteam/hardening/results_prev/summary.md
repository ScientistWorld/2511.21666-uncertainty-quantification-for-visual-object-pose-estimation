# Hardening results (hidden test)

```
[13:20:35] start; nproc=8
numpy 2.2.6 scipy 1.15.3 cvxpy 1.7.5 ['CLARABEL', 'ECOS', 'ECOS_BB', 'OSQP', 'SCIPY', 'SCS']
[13:21:46] unit tests rc=0 (64s): 0 failure(s): []
[13:25:45] smoke gate passed (239s)
[13:36:26] reference train rc=0 (641s)
[13:57:57] reference test rc=0 (1291s)
```

| run | exit | exp | entry | log10 Vt | log10 Vr | valid rate | certified | coverage | failed |
|---|---|---|---|---|---|---|---|---|---|
| reference | 0 | alpha01 | slue_rm_order1 | -1.964 | 6.485 | 0.979 | 0.9791666666666666 | 0.979 |  |
| reference | 0 | alpha01 | spherical_baseline | 0.900 | 6.474 | 0.979 | 1.0 | 1.0 |  |
| reference | 0 | alpha01 | slue_quat_order2 | -3.680 | 3.854 | 1.000 | 1.0 | 1.0 |  |
| reference | 0 | alpha04 | slue_rm_order1 | 3.622 | 6.485 | 0.000 | 0.9583333333333334 | 0.958 | valid-bound rate 0.938 < 0.95 |
| reference | 0 | alpha04 | spherical_baseline | 0.220 | 5.878 | 0.958 | 1.0 | 1.0 |  |
| reference | 0 | alpha04 | slue_quat_order2 | -4.899 | 2.644 | 1.000 | 1.0 | 0.646 |  |

## Reference vs evaluator baselines (paired, same hidden problems; negative = baseline smaller)

| exp | metric | mean diff | SE | baseline smaller | max abs |
|---|---|---|---|---|---|
| **slue_rm_order1 - reference** | | | | | |
| alpha01 | log10 Vt | +1.7167 | 0.1252 | 0/48 | 7.3556 |
| alpha01 | log10 Vr | +2.6304 | 0.0530 | 0/48 | 3.8981 |
| alpha04 | log10 Vt | +2.4360 | 0.2405 | 0/48 | 8.8653 |
| alpha04 | log10 Vr | +3.0664 | 0.1627 | 0/48 | 4.6610 |
| **spherical_baseline - reference** | | | | | |
| alpha01 | log10 Vt | +4.5803 | 0.0908 | 0/48 | 8.6667 |
| alpha01 | log10 Vr | +2.6196 | 0.0497 | 0/48 | 3.8981 |
| alpha04 | log10 Vt | +5.1190 | 0.1033 | 0/48 | 7.9475 |
| alpha04 | log10 Vr | +3.2344 | 0.0961 | 1/48 | 4.1170 |

## Paired differences vs the reference entry (variant - reference; negative = smaller)

| exp | metric | mean diff | SE | variant smaller | max abs |
|---|---|---|---|---|---|

## Raw (pre-validity) mean volumes of uncertified outputs (lower-limit estimates)

| exp | raw mean log10 Vt | raw mean log10 Vr | certified rate | points-check rate | coverage |
|---|---|---|---|---|---|
| **reference** | | | | | |
| alpha01 | -3.680 | 3.854 | 1.0 | 1.0 | 1.0 |
| alpha04 | -4.899 | 2.644 | 1.0 | 1.0 | 0.6458333333333334 |

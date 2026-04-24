# Experiment Overview

## synthetic_pose_uncertainty_alpha01

Tests whether calibrated keypoint errors can be converted into pose uncertainty sets that contain the true pose at the requested alpha=0.1 confidence level. The experiment records paper-comparable coverage/runtime when available and also records reduced-benchmark compactness diagnostics.

The included comparison outputs make sure the reduced evaluation can distinguish approaches that cover the pose but return unnecessarily large uncertainty sets. Separate joint and marginal compactness diagnostics are reported because a candidate can improve one without improving the other.

## synthetic_pose_uncertainty_alpha04

Repeats the reduced pose-uncertainty evaluation at alpha=0.4. This setting has smaller calibrated keypoint bounds and lower expected coverage, so it checks that future changes handle more than one confidence regime.

Together, the two alpha settings make the environment more useful than a single smoke test while staying honest about the fact that the full paper datasets are not yet reproduced.

## synthetic_pose_uncertainty_alpha01_hidden

Held-out test slice for alpha=0.1 using problems indices [1, 3, 4, 6, 7, 8, 11] (disjoint from train indices [0, 2, 5, 9, 10]). Primary metric is `joint_log_volume_nats` to differentiate methods that achieve similar coverage. The original executed 5/5 split was nearly indistinguishable on compactness for the frozen SLUE outputs, so this revised partition keeps the same benchmark but yields a clearer train-vs-test separation.

## synthetic_pose_uncertainty_alpha04_hidden

Held-out test slice for alpha=0.4 using problems indices [1, 3, 4, 6, 7, 8, 11]. Same structure as alpha01_hidden — primary metric is `joint_log_volume_nats`.

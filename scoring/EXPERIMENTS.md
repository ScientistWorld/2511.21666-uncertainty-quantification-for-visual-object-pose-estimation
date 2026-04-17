# Experiment Overview

## synthetic_pose_uncertainty_alpha01

Tests whether calibrated keypoint errors can be converted into pose uncertainty sets that contain the true pose at the requested alpha=0.1 confidence level. The experiment records paper-comparable coverage/runtime when available and also records reduced-benchmark compactness diagnostics.

The included comparison methods make sure the reduced evaluation can distinguish approaches that cover the pose but return unnecessarily large uncertainty sets. Separate joint and marginal compactness diagnostics are reported because a method can improve one without improving the other.

## synthetic_pose_uncertainty_alpha04

Repeats the reduced pose-uncertainty evaluation at alpha=0.4 for the first-order method. This setting has smaller calibrated keypoint bounds and lower expected coverage, so it checks that future changes handle more than one confidence regime.

Together, the two alpha settings make the environment more useful than a single smoke test while staying honest about the fact that the full paper datasets are not yet reproduced.

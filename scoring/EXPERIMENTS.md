# Experiment Overview

## synthetic_pose_uncertainty_alpha01

Tests whether calibrated keypoint errors can be converted into pose uncertainty sets that contain the true pose at the requested alpha=0.1 confidence level. The experiment records paper-comparable coverage/runtime when available and also records reduced-benchmark compactness diagnostics.

The fixed-shape sanity baseline is included to make sure the reduced evaluation can distinguish methods that cover the pose but use unnecessarily large full-dimensional uncertainty sets. The split-bound variant is reported separately because it produces independent marginal bounds.

## synthetic_pose_uncertainty_alpha04

Repeats the reduced pose-uncertainty evaluation at alpha=0.4 for the first-order method. This setting has smaller calibrated keypoint bounds and lower expected coverage, so it checks that future changes handle more than one confidence regime.

Together, the two alpha settings make the environment more useful than a single smoke test while staying honest about the fact that the full paper datasets are not yet reproduced.

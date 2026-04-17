# Experiment Overview

## synthetic_pose_uncertainty

Tests whether calibrated keypoint errors can be converted into pose uncertainty sets that contain the true pose at the requested confidence level. The experiment records coverage, compactness, runtime, and solver success on a controlled synthetic fixed-object benchmark.

The fixed-shape sanity baseline is included to make sure the evaluation can distinguish methods that cover the pose but use unnecessarily large full-dimensional uncertainty sets. The split-bound variant is reported separately because it produces independent marginal bounds.

This experiment supports the current conservative `core_claim` on the reduced benchmark. It is not a substitute for the paper's full LM-O, YCB-V, and CAST evaluation.

## relaxation_hierarchy

Compares a fast lower-order uncertainty computation with a higher-order variant on the same generated problems. The main question is whether the higher-order run improves the direct compactness objective and what runtime cost it pays.

The current result is diagnostic only for paper-level hierarchy claims: the direct objective improves, but the projected marginal volumes do not yet reproduce the paper's reported trend.

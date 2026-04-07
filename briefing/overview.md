# Overview

- **Paper ID:** 2511.21666
- **Title:** Uncertainty Quantification for Visual Object Pose Estimation
- **Domain:** Robotics / Computer Vision — 6D Object Pose Estimation with Rigorous Uncertainty Quantification
- **TL;DR:** SLUE uses the S-Lemma from convex optimization to compute minimum-volume ellipsoidal uncertainty bounds on 6D object pose from monocular RGB keypoint detections, producing tighter bounds than prior work while remaining statistically rigorous.

## Short Summary

Given an RGB image of a known object and noisy 2D keypoint detections with uncertainty sets, SLUE computes an ellipsoidal uncertainty bound on the object's 6D pose (3D translation + 3D rotation) that is guaranteed to contain the true pose with high probability. The key innovation is reformulating the minimum-volume bounding ellipsoid problem as a semidefinite program via a generalization of the S-Lemma, enabling direct optimization over the ellipsoid's shape rather than just its scale. A sum-of-squares relaxation hierarchy provides even tighter bounds. The ellipsoid is marginalized to separate translation and orientation bounds for interpretability. Evaluated on three real-world datasets, SLUE produces substantially smaller translation bounds than prior distribution-free methods.

## Key Results

- **Translation bounds**: SLUE produces orders-of-magnitude smaller translation ellipsoid volumes than RANSAG and GRCC on LM-O, YCB-V, and CAST datasets
- **Angular bounds**: SLUE is competitive with RANSAG/GRCC at second-order relaxation
- **Runtime**: 39ms at κ=1 and 548ms at κ=2 (vs. 238ms/3671ms for RANSAG and 36531ms for GRCC)
- **Coverage**: Empirically achieves ~90% coverage at α=0.1 across datasets, consistent with the statistical guarantee

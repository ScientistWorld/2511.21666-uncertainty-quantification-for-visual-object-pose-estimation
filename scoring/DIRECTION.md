# Research Direction

## Problem Space

This gym studies uncertainty quantification for 6D object pose from bounded 2D keypoint observations. Given known 3D keypoints, camera intrinsics, noisy 2D detections, a fixed pose estimate, and calibrated per-keypoint bounds, a method should return compact pose-uncertainty sets that contain the true pose at the requested confidence level.

## Desired Advances

Useful improvements make the returned uncertainty sets tighter while preserving empirical coverage and successful evaluation. Good directions include more reliable optimization, better numerical conditioning, improved marginalization or projection of joint bounds, and representations that remain valid across both alpha=0.1 and alpha=0.4 settings.

## Benchmark Boundaries

Stay within explicit geometric pose-uncertainty estimation from bounded keypoint observations. Do not switch to learned uncertainty from extra data, change the pose estimator, alter the keypoint-bound calibration, replace the dataset or splits, or use ground truth during prediction. Wall-clock runtime may be logged for debugging, but benchmark quality is scored through coverage, solve success, and uncertainty compactness.

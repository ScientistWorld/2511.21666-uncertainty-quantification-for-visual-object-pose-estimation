# Scientist Constraints

These constraints define what a scientist must hold fixed when improving on SLUE's results.

## Pose Estimator
The scientist must use the pose estimate (R_bar, t_bar) provided in the problem dict — computed from keypoint detections via PnP. The scientist may NOT:
- Use a different pose estimator (e.g., deep learning-based pose estimation)
- Retrain or fine-tune a pose estimation model
The pose estimate is the "center" of the uncertainty ellipsoid. The contribution of SLUE is in bounding the uncertainty around an existing pose estimate, not in producing a better pose estimate.

## Keypoint Uncertainty
The scientist must use the provided keypoint uncertainty radii (r_i values) computed via split conformal prediction. The scientist may NOT:
- Change the conformal prediction method or the radii computation
- Use different uncertainty models (e.g., learned uncertainty, Gaussian sigma)
The keypoint radii define the input noise bounds. SLUE's contribution is in propagating these bounds to pose uncertainty, not in estimating the bounds themselves.

## Data
The scientist must use the provided synthetic dataset generator with 8 fixed cuboid object keypoints, object scale 0.12 m, the standard camera model, 5.0 pixel noise standard deviation, alpha=0.1, and the fixed calibration/evaluation seeds used by `scripts/run.sh`. The scientist may NOT:
- Use real datasets (LM-O, YCB-V, CAST) that the paper evaluated on
- Generate different synthetic data
Using real datasets would require a keypoint detector neural network not available in this environment.

## Optimization Method
The scientist must use the S-Lemma / SOS relaxation framework for computing the uncertainty ellipsoid. The scientist may NOT:
- Replace the S-Lemma SDP with a fundamentally different method (e.g., sampling-based, particle filter)
- Use a different convex relaxation approach
The paper's contribution is specifically the S-Lemma formulation for minimum-volume bounding ellipsoid. Different approaches are out of scope.

## What CAN Be Modified
- The relaxation order (kappa): higher kappa gives tighter bounds but slower computation
- The solver (MOSEK vs SCS vs CLARABEL): numerical stability may affect solution quality
- The ellipsoid representation (rotation matrix vs quaternion): same mathematics, different parameterization
- Post-processing: projecting joint ellipsoid to translation/rotation marginals
- The optional p=Inf backprojection-product lift: it is part of the reference implementation but disabled by default here because CLARABEL failed on the enlarged SDP.

## Compliance Checklist
- [ ] Pose estimator is PnP-based, not a learned model
- [ ] Keypoint radii are from split conformal prediction
- [ ] Dataset is the provided synthetic pose data with the standard seeds
- [ ] Uncertainty computation uses S-Lemma / SOS relaxation (not sampling-based)

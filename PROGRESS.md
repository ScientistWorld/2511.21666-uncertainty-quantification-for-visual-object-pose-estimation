# SLUE Reproduction Progress

## What Works

- The paper's first-order rotation-matrix SLUE SDP is implemented in `method/slue_6d.py`: chirality constraints, infinity-norm backprojection constraints, SO(3) equality constraints, translation bound, and generalized S-lemma ellipsoid optimization.
- Synthetic benchmark generation is in `data/synthetic_pose.py`: held-out split-conformal calibration produces per-keypoint radii, and evaluation poses use a lightweight PnP least-squares center estimate from noisy keypoints.
- The spherical baseline in `baseline/run_spherical_synthetic.py` uses the same pose constraints but fixes the uncertainty shape to `H = lambda I`.
- Evaluation is now method-agnostic: `eval/evaluate.py` reads saved predictions from `checkpoints/synthetic_predictions.json`, regenerates the benchmark from metadata, and writes `scoring/scores.json`.

## Results Achieved

- The earlier 2D demo in `method/slue.py` solved successfully with CLARABEL.
- The 6D method implementation has been corrected against the Julia reference for column-major rotation vectorization, chirality sign, backprojection radius signs, and SO(3) cross-product scaling.
- Continuing-agent audit on 2026-04-17 found no fresh generated `scoring/scores.json` or `checkpoints/synthetic_predictions.json` in this snapshot. The implementation and evaluation separation pass static checks, but `core_claim` still requires a completed scored run.
- A CPU test job is being submitted to run the 6D method and baseline end-to-end and produce fresh scores.

## What Remains

- Inspect the submitted job's `scoring/scores.json`.
- If coverage is below the calibrated target or solve failures occur, adjust the synthetic scale, solver settings, or numerical regularization while preserving the SLUE algorithm.
- If the core claim is confirmed, expand to more evaluation problems or add quaternion/second-order variants if budget allows.

## Issues Encountered

- Previous jobs failed before evaluating the method because the container mixed Python versions and package locations. The environment now installs Python dependencies into the system Python with `uv pip install --system`.
- The paper's original experiments use Julia, MOSEK, learned keypoint detectors, and real object-pose datasets. This environment uses Python, CLARABEL, and a controlled synthetic benchmark because the full data/model stack is not available here.

## Deviations from Paper

| Aspect | Paper | Reproduction |
|---|---|---|
| Solver | MOSEK | CLARABEL |
| Datasets | LM-O, YCB-V, CAST | Synthetic object-pose benchmark |
| Keypoint detector | Learned detector | Synthetic noisy keypoints |
| Pose center | PnP estimate | SciPy least-squares PnP-style estimate |
| Relaxation orders | First and second order | First order for current job |
| Language | Julia | Python, cross-checked against Julia reference |

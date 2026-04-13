# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-04-13 13:15] - method_runs (continued)
- **Build FAILED twice** — "no space left on device" during SIF extraction (0% and 41%)
- Root cause: `nvidia/cuda:12.1.0-runtime-ubuntu22.04` base image is ~40GB
- Fix: Switch to `ubuntu:22.04` (~100MB) + `cuda-toolkit-12-4` from NVIDIA apt repo
- SLUE is CPU-based (CLARABEL solver), no GPU needed
- Updated `environment/container.def` with new base image + CUDA toolkit

### [2026-04-13 13:00] - method_runs (continued)
- **Job 972ca782-3dd FAILED** — `/usr/bin/python3.12: No such file or directory` in container
  - Root cause: container base image has python3 -> python3.10, overlay's Python 3.12 not in /usr/bin
  - Fix: rebuild container with deadsnakes PPA + update-alternatives to set python3.12 as default
  - `environment/container.def`: added PPA, install python3.12, `update-alternatives` priority 12 > 10
  - All scripts now use `python3` (will resolve to 3.12 after container rebuild)
- All scripts updated: run.sh, evaluate.sh, baseline.sh

### [2026-04-13 12:52] - method_runs (continued)
- **Job 24275864-447 FAILED** — Python version mismatch: container default `python3` is 3.10 but `pylibs/` compiled extensions are for Python 3.12
- Error: `ModuleNotFoundError: No module named 'numpy._core._multiarray_umath'` — `.so` files in `pylibs/` are `cpython-312-x86_64-linux-gnu.so`
- Fix: Use `/usr/bin/python3.12` explicitly and set `PYTHONPATH=/home/user/pylibs:/home/user/pypackages`
- Updated `scripts/run.sh`, `scripts/evaluate.sh`, `scripts/baseline.sh` to use Python 3.12
- Quick local test: 3/3 problems solved, 100% coverage, ~31s/problem (CLARABEL)
- All validate.py checks pass (import separation + reference structure)

### [2026-04-13 12:25] - method_runs
- Fixed `uncertaintyset_linf_R` backprojection constraints to match Julia reference exactly
- Key fix: use `kron(bi', K)` for the (3,9) mixed-product matrix, giving correct 9-vector coefficients for rotation
- Chirality: `c[:9] = e3 @ kron(bi.reshape(1,3), K)` (verified at GT: depth = 1.03 > 0)
- Backprojection: `c_rot = ej @ iy3 @ kr_bK - ri * (e3 @ kr_bK)` (verified at GT: values match expected)
- **Solver verification**: 10/10 problems solved, 100% coverage, status=optimal for all
- Average solve time: ~31s per problem (CLARABEL, login node constraints)
- GT ellipsoid values all well below 1 (0.001-0.006), confirming SLUE provides outer bounds
- Translation ellipsoid computed via marginalization

### [2026-04-13 12:00] - none
- Read paper thoroughly: SLUE computes minimum-volume ellipsoidal pose uncertainty bounds
- Identified key components: S-lemma relaxation, SOS hierarchy, quaternion optimization
- Cloned paper's Julia code for reference implementation
- Built initial Python implementation of slue_6d.py
- Found constraint construction errors in initial version

### Key Implementation Details
- SLUE solves: max log det(H) subject to S-lemma LMI
- First-order (κ=1) relaxation gives conservative but fast bounds
- Rotation matrix form: 12×12 PSD matrix H
- Quaternion form: 7×7 PSD matrix H (faster for higher-order)

### What Was Built
- `method/slue.py`: 2D SLUE (bound_ellipse_2d) - verified working
- `method/slue_6d.py`: 6D pose SLUE with uncertainty set generation
- `data/synthetic_pose.py`: Synthetic test data generator
- `scripts/run.sh`: Job script for full evaluation
- `scripts/evaluate.sh`: Evaluation script
- `scoring/reference.json`: Paper reference scores
- `briefing/problem.md`, `briefing/evaluation.md`, `briefing/method.md`, `briefing/overview.md`: Documentation

### Deviation from Paper
- Paper uses MOSEK solver (requires license) — we use CLARABEL (open-source, free)
- Paper evaluates on LM-O, YCB-V, CAST datasets — we use synthetic data
- Paper evaluates at κ=1,2 — we implement κ=1 (rotation matrix form)

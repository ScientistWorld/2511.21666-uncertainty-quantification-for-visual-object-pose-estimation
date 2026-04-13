#!/bin/bash
# End-to-end SLUE reproduction script
# Run: bash scripts/reproduce.sh
# This reproduces the SLUE (S-Lemma Uncertainty Ellipsoid) method
# from the paper: Uncertainty Quantification for Visual Object Pose Estimation
# (Shaikewitz, Georgiou, Carlone, 2024)

set -e
cd /home/user

# Ensure PYTHONPATH includes our packages
export PYTHONPATH="/home/user/pypackages:/home/user/method:/home/user:${PYTHONPATH:-}"

echo "=== SLUE Reproduction ==="
echo "Reproducing: Uncertainty Quantification for Visual Object Pose Estimation"
echo "(Shaikewitz, Georgiou, Carlone, 2024)"
echo

# Step 1: Data generation (synthetic cube keypoints)
echo "Step 1: Data generation"
echo "  Using 8 cube corners as keypoints with standard camera model"
echo "  Noise std: 2.0 pixels, Confidence: alpha=0.1"
echo

# Step 2: Run SLUE method and baseline
echo "Step 2: Running SLUE and baseline"
bash scripts/method.sh
echo

# Step 3: Evaluate
echo "Step 3: Evaluating results"
bash scripts/evaluate.sh
echo

echo "=== Reproduction complete ==="

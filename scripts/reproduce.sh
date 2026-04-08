#!/bin/bash
# End-to-end SLUE reproduction script
# Run: bash scripts/reproduce.sh
set -e
cd /home/user

echo "=== SLUE Reproduction ==="
echo "This reproduces the SLUE (S-Lemma Uncertainty Ellipsoid) method"
echo "from the paper: Uncertainty Quantification for Visual Object Pose Estimation"
echo "(Shaikewitz, Georgiou, Carlone, 2024)"
echo

# Step 1: Download/setup data (already done - synthetic)
echo "Step 1: Data generation (synthetic cube keypoints)"
echo "  Using 8 cube corners as keypoints with standard camera model"
echo

# Step 2: Run SLUE method
echo "Step 2: Running SLUE method"
bash scripts/method.sh
echo

# Step 3: Evaluate
echo "Step 3: Evaluating results"
bash scripts/evaluate.sh
echo

echo "=== Reproduction complete ==="

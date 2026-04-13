#!/bin/bash
# Download all data and models needed for this environment.
#
# This paper uses SYNTHETIC data (cube keypoints) generated procedurally.
# No external datasets or models are needed.
#
# Estimated total download size: 0 MB
#
# The synthetic data generator (method/synthetic_data.py) creates:
# - 8 cube corners as 3D keypoints (cube size: 0.15m)
# - Standard camera model (fx=fy=600, cx=320, cy=240)
# - Gaussian keypoint noise (std=2.0 pixels)
# - Split conformal prediction for uncertainty radii

set -e

cd "$(dirname "$0")"

echo "No external downloads needed."
echo "This paper uses synthetic data generated procedurally by method/synthetic_data.py"
echo "Key parameters:"
echo "  - 8 cube corner keypoints (0.15m size)"
echo "  - Camera: fx=fy=600, cx=320, cy=240"
echo "  - Noise: 2.0 pixel std"
echo "  - Confidence: alpha=0.1"
echo ""
echo "If you need the real datasets (LM-O, YCB-V, CAST) mentioned in the paper,"
echo "they would need to be downloaded separately and require a keypoint detector."
echo "This environment uses synthetic data as a reproducible substitute."

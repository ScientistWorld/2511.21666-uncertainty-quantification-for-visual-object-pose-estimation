#!/bin/bash
# Download all data and models needed for this environment.
#
# This reduced reproduction uses synthetic pose data generated procedurally.
# No external datasets or models are needed.
#
# Estimated total download size: 0 MB
#
# The synthetic data generator (data/synthetic_pose.py) creates:
# - 8 canonical 3D object keypoints
# - Standard camera model (fx=fy=600, cx=320, cy=240)
# - Gaussian keypoint noise (default std=5.0 pixels)
# - Split conformal prediction for uncertainty radii

set -e

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

mkdir -p data/downloads

echo "No external downloads needed."
echo "Synthetic data is generated procedurally by data/synthetic_pose.py"
echo "Key parameters:"
echo "  - 8 canonical 3D keypoints"
echo "  - Camera: fx=fy=600, cx=320, cy=240"
echo "  - Noise: 5.0 pixel std by default"
echo "  - Confidence: alpha=0.1"
echo ""
echo "If you need the real datasets (LM-O, YCB-V, CAST) mentioned in the paper,"
echo "they would need to be downloaded separately and require a keypoint detector."
echo "This environment uses synthetic data as a reproducible substitute."

# Research Direction

## Problem space
Distribution-free uncertainty for monocular object pose: turn per-keypoint error boxes into a
compact, provably valid ellipsoidal bound on the 6D pose around a given estimate. The set to
bound is non-convex and can be multi-modal; validity must be proved, not sampled.

## Where there is room
- The reference's bounds are certified but conservative: tighter relaxations (higher order,
  sparsity-aware or redundant-constraint formulations), separate objectives for the marginals,
  or shapes chosen from the geometry and then certified can all shrink them.
- Rotation bounds are much looser than translation bounds relative to what the constraint
  set allows; the alpha = 0.1 problems with far-away consistent rotations are the hardest.
- Open-source SDP solvers are often inaccurate on these problems; methods that obtain
  reliable certificates without inflating the bound help directly.

## Boundaries
Keep the inputs, the confidence levels, the pose centre and the canonical constraint set.
Do not use ground truth, learned uncertainty from extra data, or uncertified bounds.

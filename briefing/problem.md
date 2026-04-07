# Problem Definition

What problem does this paper address? Write this so that someone with no knowledge of the paper can understand what needs to be solved and how success is measured.

Do NOT describe the paper's method or solution here — only the problem itself. Think about if a future scientist agent try to solve this problem from scratch without knowing what approach the paper took. If you leak the solution, you compromise the benchmark.

## Research Question

Given an RGB image of a known object and pixel-level detections of semantic keypoints on that object (e.g., corners, edges of a 3D model projected into the image), how can we compute a rigorous, interpretable uncertainty bound on the object's 6D pose (3D position + 3D orientation) that is statistically guaranteed to contain the true pose with high probability?

## Why It Matters

A single pose estimate is insufficient for safe robotics: an autonomous vehicle must reason differently about a traffic cone that might be 1m away versus 5m away. Without rigorous uncertainty, downstream planners cannot make safety-critical decisions. Existing approaches either lack statistical guarantees or make overly conservative assumptions.

## Success Criteria

A successful solution should:
1. Produce an **uncertainty set** (not just a point estimate) that contains the true 6D pose with a specified probability
2. The uncertainty set should be **interpretable** — easily decomposable into separate translation and orientation bounds
3. The uncertainty set should be **as tight as possible** — smaller bounds are better, as overly conservative bounds are less useful for planning and control
4. The method should work with **monocular RGB images** (single camera, no depth or stereo)
5. The method should be **distribution-free** — no assumptions about noise distributions (e.g., Gaussian) should be required

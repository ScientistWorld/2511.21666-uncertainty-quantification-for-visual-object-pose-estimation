"""
SLUE: S-Lemma Uncertainty Ellipsoid estimation.
Implements the method from paper "Uncertainty Quantification for Visual Object Pose Estimation"
(Shaikewitz, Georgiou, Carlone, 2025).
"""

import numpy as np
import cvxpy as cp


def bound_ellipse_2d(center, As, Bs=None, solver='CLARABEL', silent=True):
    """
    S-Lemma bounding ellipsoid in 2D.
    Finds the minimum volume ellipsoid (x-center)^T H (x-center) <= 1
    that outer-bounds the set {x: x^T A_i x <= 0, x^T B_j x = 0}.
    
    Args:
        center: 2D center point (numpy array of shape (2,))
        As: list of (3,3) matrices for inequality constraints in homogeneous form.
            For variable x = [u; v] in R^2, constraint is [1; x]^T A_i [1; x] <= 0.
        Bs: list of (3,3) matrices for equality constraints
        solver: 'MOSEK' or 'CLARABEL'
        silent: suppress solver output
    
    Returns:
        H: 2x2 positive definite matrix defining the ellipsoid (as np.array)
        status: solver status string
    """
    if Bs is None:
        Bs = []
    
    n = len(center)  # 2
    m = n + 1  # 3
    
    # Precompute constant part of W (the -1 from center^T H center - 1)
    W0 = np.zeros((m, m))
    W0[0, 0] = -1.0
    
    # Build coefficient matrices for each H[i,j]
    # W(H) = W0 + sum_{i,j} H[i,j] * W_coeffs[(i,j)]
    W_coeffs = {}
    for i in range(n):
        for j in range(n):
            Wij = np.zeros((m, m))
            Wij[0, 0] = center[i] * center[j]
            Wij[0, j + 1] = -center[i]
            Wij[i + 1, 0] = -center[j]
            Wij[i + 1, j + 1] = 1.0
            W_coeffs[(i, j)] = Wij
    
    # Decision variables
    H = cp.Variable((n, n), PSD=True)
    lambdas = cp.Variable(len(As), nonneg=True)
    etas = cp.Variable(len(Bs)) if len(Bs) > 0 else None
    
    # Build W as affine expression: W = W0 + sum H[i,j] * W_coeffs[(i,j)]
    W = W0.copy()
    for i in range(n):
        for j in range(n):
            W = W + H[i, j] * W_coeffs[(i, j)]
    
    # S-lemma: W <= sum lambda_i A_i + sum eta_j B_j
    M = -W
    for i, A in enumerate(As):
        M = M + lambdas[i] * np.array(A)
    if etas is not None and len(Bs) > 0:
        for j, B in enumerate(Bs):
            M = M + etas[j] * np.array(B)
    
    constraints = [M >> 0]
    
    # Objective: maximize log det(H)
    prob = cp.Problem(cp.Maximize(cp.log_det(H)), constraints)
    
    if silent:
        prob.solve(solver='CLARABEL')
    else:
        prob.solve(solver='CLARABEL', verbose=True)
    
    status = prob.status
    H_val = H.value
    if H_val is not None:
        H_val = np.array(H_val)
    
    return H_val, status


def certify_ellipse_2d(H, center, As, num_pts=500, tol=1e-3):
    """
    Check if the ellipsoid is optimal by checking if it touches a constraint boundary.
    """
    n = len(center)
    eigvals, eigvecs = np.linalg.eigh(H)
    
    thetas = np.linspace(0, 2 * np.pi, num_pts)
    points = np.zeros((num_pts, n))
    
    for k, theta in enumerate(thetas):
        a = np.sqrt(1.0 / eigvals[0])
        b = np.sqrt(1.0 / eigvals[1])
        points[k] = center + eigvecs @ np.array([a * np.cos(theta), b * np.sin(theta)])
    
    x_homog = np.column_stack([np.ones(num_pts), points])
    
    violations = np.zeros((num_pts, len(As)))
    for i, A in enumerate(As):
        violations[:, i] = np.array([x @ A @ x for x in x_homog])
    
    satisfied = np.all(violations <= tol, axis=1)
    
    if np.any(satisfied):
        idx = np.argmax(satisfied)
        return True, points[idx]
    return False, None


def demo_2d():
    """Reproduce the paper's 2D demo."""
    center = np.array([-0.6, -0.2])
    
    # A1: x^2 + y^2 + x <= 0
    A1 = np.array([[0, 0.5, 0],
                   [0.5, 1, 0],
                   [0, 0, 1]])
    # A2: -0.5x^2 + 2y + 0.2 <= 0
    A2 = np.array([[0.2, 0, 1],
                   [0, -0.5, 0],
                   [1, 0, 0]])
    # A3: -x^2 - 1.5y^2 - y <= 0
    A3 = np.array([[0, 0, -0.5],
                   [0, -1.5, 0],
                   [-0.5, 0, 0]])
    
    As = [A1, A2, A3]
    
    print("Running SLUE first-order (kappa=1)...")
    H1, status1 = bound_ellipse_2d(center, As, Bs=[], silent=True)
    print(f"Status: {status1}")
    if H1 is not None:
        print(f"H = \n{H1}")
        eigvals = np.linalg.eigvalsh(H1)
        print(f"Eigenvalues: {eigvals}")
        vol = 1.0 / np.linalg.det(H1)
        print(f"Volume proxy (1/det(H)) = {vol:.4f}")
        
        opt, loc = certify_ellipse_2d(H1, center, As)
        print(f"Optimal touches constraint: {opt}")
        if loc is not None:
            print(f"  Touches at: {loc}")
    
    return H1, center, As


if __name__ == '__main__':
    print("=" * 60)
    print("SLUE 2D Demo")
    print("=" * 60)
    H1, center, As = demo_2d()

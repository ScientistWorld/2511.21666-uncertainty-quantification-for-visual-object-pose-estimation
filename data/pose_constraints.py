"""Pose-uncertainty constraint builders shared by baselines.

The evaluation code does not import this module because evaluation only scores
saved predictions. Baselines may use it to build the same problem constraints
as the paper's method without depending on method/.
"""

from __future__ import annotations

import numpy as np


def so3_constraints() -> list[np.ndarray]:
    """Return homogeneous SO(3) equality matrices for x = [1; vec_F(R); t]."""
    n = 12
    m = n + 1

    def make_q(symmetric_entries, d_val=0.0, c_dict=None):
        q = np.zeros((m, m))
        q[0, 0] = d_val
        for i, j, val in symmetric_entries:
            q[i - 1, j - 1] = val
            q[j - 1, i - 1] = val
        if c_dict:
            for col, val in c_dict.items():
                q[0, col - 1] = val
                q[col - 1, 0] = val
        return q

    qs = [
        make_q([(2, 2, 1), (3, 3, 1), (4, 4, 1)], d_val=-1.0),
        make_q([(5, 5, 1), (6, 6, 1), (7, 7, 1)], d_val=-1.0),
        make_q([(8, 8, 1), (9, 9, 1), (10, 10, 1)], d_val=-1.0),
        make_q([(2, 5, 1), (3, 6, 1), (4, 7, 1)]),
        make_q([(2, 8, 1), (3, 9, 1), (4, 10, 1)]),
        make_q([(5, 8, 1), (6, 9, 1), (7, 10, 1)]),
        make_q([(2, 7, 1), (3, 6, -1)], c_dict={8: -1.0}),
        make_q([(3, 5, 1), (4, 7, -1)], c_dict={9: -1.0}),
        make_q([(2, 6, -1), (4, 5, 1)], c_dict={10: -1.0}),
        make_q([(6, 10, 1), (7, 9, -1)], c_dict={2: -1.0}),
        make_q([(7, 8, 1), (5, 10, -1)], c_dict={3: -1.0}),
        make_q([(5, 9, 1), (6, 8, -1)], c_dict={4: -1.0}),
        make_q([(9, 4, 1), (10, 3, -1)], c_dict={5: -1.0}),
        make_q([(10, 2, 1), (8, 4, -1)], c_dict={6: -1.0}),
        make_q([(8, 3, 1), (9, 2, -1)], c_dict={7: -1.0}),
    ]
    return qs


def uncertaintyset_linf_R(
    y: np.ndarray,
    radii: np.ndarray,
    b: np.ndarray,
    K: np.ndarray,
    include_backprojection_products: bool = False,
) -> list[np.ndarray]:
    """Build chirality and infinity-norm backprojection inequalities.

    Each returned matrix A represents [1; vec_F(R); t]' A [1; vec_F(R); t] <= 0.
    This mirrors the paper's rotation-matrix constraint construction. For
    infinity-norm bounds, the reference implementation also appends pairwise
    products of the backprojection half-space constraints before applying the
    first-order S-lemma; those products are redundant but tighten the relaxation.
    They are optional here because the open-source CLARABEL solver can become
    numerically unbounded on the enlarged constraint set.
    """
    n = 12
    m = n + 1
    e3 = np.array([0.0, 0.0, 1.0])
    constraints: list[np.ndarray] = []
    backproj_coeffs: list[np.ndarray] = []

    for i in range(y.shape[1]):
        yi = y[:, i]
        ri = float(radii[i])
        bi = b[:, i]
        kr_bK = np.kron(bi.reshape(1, 3), K)

        c_vec = np.zeros(n)
        c_vec[:9] = -(e3 @ kr_bK)
        c_vec[9:] = -(e3 @ K)
        constraints.append(_linear_constraint_matrix(c_vec))

        iy3 = np.eye(3) - np.outer(yi, e3)
        for j in range(2):
            ej = np.zeros(3)
            ej[j] = 1.0
            c_pos_rot = ej @ iy3 @ kr_bK - ri * (e3 @ kr_bK)
            c_pos_trans = ej @ iy3 @ K - ri * (e3 @ K)
            c_neg_rot = -ej @ iy3 @ kr_bK - ri * (e3 @ kr_bK)
            c_neg_trans = -ej @ iy3 @ K - ri * (e3 @ K)
            for c_rot, c_trans in ((c_pos_rot, c_pos_trans), (c_neg_rot, c_neg_trans)):
                c_vec = np.zeros(n)
                c_vec[:9] = c_rot
                c_vec[9:] = c_trans
                constraints.append(_linear_constraint_matrix(c_vec))
                backproj_coeffs.append(c_vec.copy())

    if include_backprojection_products:
        for c1 in backproj_coeffs:
            for c2 in backproj_coeffs:
                a = np.zeros((m, m))
                prod = -np.outer(c1, c2)
                a[1:, 1:] = prod + prod.T
                constraints.append(a)

    return constraints


def translation_bound(tbound: float) -> np.ndarray:
    """Return ||t||^2 <= tbound in homogeneous [1; vec_F(R); t] form."""
    a = np.zeros((13, 13))
    a[0, 0] = -float(tbound)
    a[10:13, 10:13] = np.eye(3)
    return a


def _linear_constraint_matrix(c_vec: np.ndarray) -> np.ndarray:
    a = np.zeros((13, 13))
    a[0, 1:] = 0.5 * c_vec
    a[1:, 0] = 0.5 * c_vec
    return a

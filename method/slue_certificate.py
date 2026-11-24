"""Exact check of polynomial (sum-of-squares) containment certificates.

Method-side copy of the checker used by the evaluators (eval/train/evaluate.py,
eval/test/evaluate.py hold their own identical copies). The reference method
uses it to confirm a certificate before emitting a bound.

A certificate for an ellipsoid piece with shape Hu (canonical coordinates, block B)
proves the polynomial identity

    x0^{2k} - x0^{2k-2} u_B' Hu u_B
        = m_k(x)' G m_k(x) + sum_T s_T(x) prod_{i in T} (-x'A_i x) + sum_j mu_j(x) x'Q_j x

with every s_T a sum of squares (PSD Gram matrix) and G PSD once the numerical
identity residual is absorbed, where x = [x0; u], A_i <= 0 and Q_j = 0 describe
the pose constraint set. Evaluated at x0 = 1 this gives u_B' Hu u_B <= 1 on the set.
"""

from __future__ import annotations

import itertools

import numpy as np

MAX_TERMS = 20000


class CertificateError(Exception):
    pass


_MONO = {}


def _monomials(nvar, deg):
    """Exponent matrix of the degree-`deg` monomials in nvar variables, in
    itertools.combinations_with_replacement(range(nvar), deg) order."""
    key = (nvar, deg)
    if key not in _MONO:
        rows = []
        for combo in itertools.combinations_with_replacement(range(nvar), deg):
            e = np.zeros(nvar, dtype=np.int64)
            for v in combo:
                e[v] += 1
            rows.append(e)
        _MONO[key] = np.array(rows, dtype=np.int64).reshape(len(rows), nvar)
    return _MONO[key]


class _Space:
    """Coefficients of homogeneous degree-D polynomials in nvar variables."""

    def __init__(self, nvar, D):
        self.nvar, self.D = nvar, D
        self.w = (D + 1) ** np.arange(nvar, dtype=np.int64)
        keys = _monomials(nvar, D) @ self.w
        self.keys = np.sort(keys)
        self.size = len(keys)

    def index(self, E):
        k = E @ self.w
        idx = np.minimum(np.searchsorted(self.keys, k), self.size - 1)
        if not np.all(self.keys[idx] == k):
            raise CertificateError("polynomial term of the wrong degree")
        return idx


def _gram_poly(L, nvar, d):
    M = _monomials(nvar, d)
    E = (M[:, None, :] + M[None, :, :]).reshape(-1, nvar)
    return E, np.asarray(L, dtype=float).reshape(-1)


def _reduce(p, w):
    E, c = p
    keep = c != 0
    E, c = E[keep], c[keep]
    if len(c) == 0:
        return E, c
    k = E @ w
    uk, first, inv = np.unique(k, return_index=True, return_inverse=True)
    cc = np.zeros(len(uk))
    np.add.at(cc, inv.reshape(-1), c)
    return E[first], cc


def _mul(p, q, w):
    E1, c1 = p
    E2, c2 = q
    if len(c1) == 0 or len(c2) == 0:
        return E1[:0], c1[:0]
    E = (E1[:, None, :] + E2[None, :, :]).reshape(-1, E1.shape[1])
    c = (c1[:, None] * c2[None, :]).reshape(-1)
    return _reduce((E, c), w)


def _add_into(space, vec, p, sign=1.0):
    E, c = p
    if len(c):
        np.add.at(vec, space.index(E), sign * c)


def _minnorm_gram(space, vec, nvar, k):
    M = _monomials(nvar, k)
    idx = space.index((M[:, None, :] + M[None, :, :]).reshape(-1, nvar))
    counts = np.bincount(idx, minlength=space.size).astype(float)
    return (vec[idx] / counts[idx]).reshape(len(M), len(M))


def _sym_matrix(x, m, name):
    try:
        A = np.asarray(x, dtype=float)
    except Exception as exc:
        raise CertificateError(f"{name}: not numeric ({exc})")
    if A.shape != (m, m):
        raise CertificateError(f"{name}: shape {A.shape} != {(m, m)}")
    if not np.all(np.isfinite(A)):
        raise CertificateError(f"{name}: non-finite entries")
    scale = max(1.0, float(np.max(np.abs(A))) if A.size else 1.0)
    if A.size and float(np.max(np.abs(A - A.T))) > 1e-9 * scale:
        raise CertificateError(f"{name}: not symmetric")
    return 0.5 * (A + A.T)


def _psd_part(L):
    """Nearest PSD matrix plus a tiny ridge, so the multiplier is exactly SOS."""
    w, V = np.linalg.eigh(L)
    Lp = (V * np.maximum(w, 0.0)) @ V.T
    ridge = 1e-13 * max(float(np.max(np.abs(w))) if w.size else 0.0, 1e-300)
    return 0.5 * (Lp + Lp.T) + ridge * np.eye(len(L))


def verify_certificate(cert, Hu, block, As, Qs):
    """Check x0^{2k} - x0^{2k-2} u_B'Hu u_B = m'Gm + sum_T s_T prod_{i in T}(-x'A_i x) + sum_j mu_j x'Q_j x
    with every s_T SOS and G PSD (after absorbing the identity residual). Returns (ok, info)."""
    if not isinstance(cert, dict):
        raise CertificateError("certificate is not an object")
    nvar = As[0].shape[0]
    k = cert.get("order")
    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise CertificateError("order must be a positive integer")
    max_order = 2 if nvar == 13 else 4
    if k > max_order:
        raise CertificateError(f"order {k} above the supported maximum {max_order}")
    space = _Space(nvar, 2 * k)
    w = space.w
    f = np.zeros(space.size)
    fabs = np.zeros(space.size)
    S = np.zeros(space.size)
    Sabs = np.zeros(space.size)

    # target polynomial
    e0 = np.zeros((1, nvar), dtype=np.int64)
    e0[0, 0] = 2 * k
    _add_into(space, f, (e0, np.array([1.0])))
    _add_into(space, fabs, (e0, np.array([1.0])))
    Hfull = np.zeros((nvar, nvar))
    bi = 1 + np.asarray(block)
    Hfull[np.ix_(bi, bi)] = Hu
    x0p = np.zeros((1, nvar), dtype=np.int64)
    x0p[0, 0] = 2 * k - 2
    tgt = _mul((x0p, np.array([1.0])), _reduce(_gram_poly(Hfull, nvar, 1), w), w)
    _add_into(space, f, tgt, -1.0)
    _add_into(space, fabs, (tgt[0], np.abs(tgt[1])))

    # Gram matrix of the SOS remainder
    mk = len(_monomials(nvar, k))
    G = _sym_matrix(cert.get("gram"), mk, "gram")
    _add_into(space, S, _reduce(_gram_poly(G, nvar, k), w))
    _add_into(space, Sabs, _reduce(_gram_poly(np.abs(G), nvar, k), w))

    # SOS multipliers times (products of) inequality constraints
    negA = {}
    negA_abs = {}
    terms = cert.get("terms", [])
    eqs = cert.get("equalities", [])
    if not isinstance(terms, list) or not isinstance(eqs, list) or len(terms) + len(eqs) > MAX_TERMS:
        raise CertificateError("terms / equalities must be lists of bounded length")
    for t_i, term in enumerate(terms):
        if not isinstance(term, dict):
            raise CertificateError(f"term {t_i} is not an object")
        idxs = term.get("constraints")
        if (not isinstance(idxs, list) or not 1 <= len(idxs) <= 2
                or not all(isinstance(i, int) and not isinstance(i, bool) and 0 <= i < len(As) for i in idxs)):
            raise CertificateError(f"term {t_i}: 'constraints' must list 1 or 2 inequality indices")
        d = k - len(idxs)
        if d < 0:
            raise CertificateError(f"term {t_i}: degree too high for order {k}")
        L = _psd_part(_sym_matrix(term.get("gram"), len(_monomials(nvar, d)), f"term {t_i} gram"))
        prod = _reduce(_gram_poly(L, nvar, d), w)
        prod_abs = _reduce(_gram_poly(np.abs(L), nvar, d), w)
        for i in idxs:
            if i not in negA:
                negA[i] = _reduce(_gram_poly(-As[i], nvar, 1), w)
                negA_abs[i] = _reduce(_gram_poly(np.abs(As[i]), nvar, 1), w)
            prod = _mul(prod, negA[i], w)
            prod_abs = _mul(prod_abs, negA_abs[i], w)
        _add_into(space, S, prod)
        _add_into(space, Sabs, prod_abs)
    for e_i, eq in enumerate(eqs):
        if not isinstance(eq, dict):
            raise CertificateError(f"equality {e_i} is not an object")
        j = eq.get("constraint")
        if not isinstance(j, int) or isinstance(j, bool) or not 0 <= j < len(Qs):
            raise CertificateError(f"equality {e_i}: bad constraint index")
        Mj = _sym_matrix(eq.get("gram"), len(_monomials(nvar, k - 1)), f"equality {e_i} gram")
        hq = _reduce(_gram_poly(Qs[j], nvar, 1), w)
        hq_abs = _reduce(_gram_poly(np.abs(Qs[j]), nvar, 1), w)
        _add_into(space, S, _mul(_reduce(_gram_poly(Mj, nvar, k - 1), w), hq, w))
        _add_into(space, Sabs, _mul(_reduce(_gram_poly(np.abs(Mj), nvar, k - 1), w), hq_abs, w))

    r = f - S
    err = 1e-11 * (fabs + Sabs)
    R = _minnorm_gram(space, r, nvar, k)
    R_err = _minnorm_gram(space, err, nvar, k)
    eig = np.linalg.eigvalsh(G)
    lam_min = float(eig[0])
    need = float(np.linalg.norm(R, 2)) + float(np.linalg.norm(R_err)) + 1e-11 * float(np.max(np.abs(eig)))
    return lam_min >= need, {"order": k, "min_eig_gram": lam_min, "residual_norm": float(np.linalg.norm(R, 2)),
                             "slack": lam_min - need}

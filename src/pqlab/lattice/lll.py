"""The Lenstra-Lenstra-Lovasz lattice reduction algorithm (1982).

A lattice is every integer combination of some basis vectors b_1 ... b_d. The
same lattice has infinitely many bases; "good" ones are short and nearly
orthogonal, "bad" ones are long and skewed. LLL turns any basis into a fairly
good one in polynomial time by alternating two steps:

* size reduction: subtract integer multiples of earlier vectors so that every
  Gram-Schmidt coefficient |mu_ij| <= 1/2;
* the Lovasz condition: if ||b*_k||^2 < (delta - mu_{k,k-1}^2) ||b*_{k-1}||^2,
  swap b_k and b_{k-1}, because the shorter one should come first.

The first vector of the output is guaranteed to be within (4/3)^((d-1)/2) of
the shortest vector, and in practice it is far better than that guarantee:
about 1.02^d (see experiments.py).

The basis is kept in exact integers; the Gram-Schmidt data (mu and the squared
norms ||b*_i||^2) is kept in floating point and updated incrementally after a
swap (Cohen, "A Course in Computational Algebraic Number Theory", alg. 2.6.3).
That is ample precision for the toy dimensions (< 150) used here.
"""

from __future__ import annotations

import numpy as np


def gram_schmidt(basis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (mu, squared norms of the Gram-Schmidt vectors) for the rows of `basis`."""
    b = basis.astype(float)
    d = b.shape[0]
    ortho = np.zeros_like(b)
    mu = np.eye(d)
    norms = np.zeros(d)
    for i in range(d):
        v = b[i].copy()
        for j in range(i):
            mu[i, j] = b[i] @ ortho[j] / norms[j]
            v -= mu[i, j] * ortho[j]
        ortho[i] = v
        norms[i] = v @ v
    return mu, norms


def lll(basis: np.ndarray | list, delta: float = 0.99) -> np.ndarray:
    """LLL-reduce the rows of an integer basis. Returns a new int64 array."""
    b = np.array(basis, dtype=np.int64)
    d = b.shape[0]
    mu, norms = gram_schmidt(b)
    k = 1
    while k < d:
        # size-reduce b_k against b_{k-1}, ..., b_0
        for j in range(k - 1, -1, -1):
            r = round(mu[k, j])
            if r:
                b[k] -= r * b[j]
                mu[k, :j] -= r * mu[j, :j]
                mu[k, j] -= r
        if norms[k] >= (delta - mu[k, k - 1] ** 2) * norms[k - 1]:
            k += 1
            continue
        # swap b_k and b_{k-1}, then update the Gram-Schmidt data in O(d)
        m = mu[k, k - 1]
        new_prev = norms[k] + m * m * norms[k - 1]
        b[[k - 1, k]] = b[[k, k - 1]]
        mu[k, k - 1] = m * norms[k - 1] / new_prev
        norms[k] = norms[k - 1] * norms[k] / new_prev
        norms[k - 1] = new_prev
        mu[[k - 1, k], : k - 1] = mu[[k, k - 1], : k - 1]
        t = mu[k + 1 :, k].copy()  # rows below k, updated all at once
        mu[k + 1 :, k] = mu[k + 1 :, k - 1] - m * t
        mu[k + 1 :, k - 1] = t + mu[k, k - 1] * mu[k + 1 :, k]
        k = max(k - 1, 1)
    return b


def is_lll_reduced(basis: np.ndarray, delta: float = 0.99, eps: float = 1e-6) -> bool:
    mu, norms = gram_schmidt(np.asarray(basis))
    d = len(norms)
    size_ok = all(abs(mu[i, j]) <= 0.5 + eps for i in range(d) for j in range(i))
    lovasz_ok = all(
        norms[k] >= (delta - mu[k, k - 1] ** 2) * norms[k - 1] - eps for k in range(1, d)
    )
    return size_ok and lovasz_ok


def root_hermite_factor(basis: np.ndarray) -> float:
    """delta_0 = (||b_1|| / vol(L)^(1/d))^(1/d): the standard measure of reduction quality."""
    b = np.asarray(basis, dtype=float)
    d = b.shape[0]
    _, norms = gram_schmidt(b)
    log_vol = 0.5 * float(np.sum(np.log(norms)))
    log_b1 = 0.5 * float(np.log(b[0] @ b[0]))
    return float(np.exp((log_b1 - log_vol / d) / d))

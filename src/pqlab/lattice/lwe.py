"""Toy Learning With Errors instances and the primal (embedding) attack.

LWE: given a uniform matrix A (m x n) and b = A s + e mod q, with s and e
small, find s. Without e this is linear algebra (Gaussian elimination solves
it instantly). With e it becomes a lattice problem: (s, e) is an unusually
short vector in a lattice we can write down, so a good enough lattice
reduction finds it.

ML-KEM is the "module" version of the same problem: its matrix is made of
256 x 256 structured blocks, so ML-KEM-512 is an LWE instance of dimension
n = 2 * 256 = 512. Here we use plain LWE with the same q and noise
distribution, at dimensions small enough for LLL to win.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .lll import lll


@dataclass
class LWE:
    a: np.ndarray  # m x n, uniform mod q
    b: np.ndarray  # length m
    q: int
    s: np.ndarray  # secret (kept only to check the attack)
    e: np.ndarray  # error  (kept only to check the attack)

    @property
    def n(self) -> int:
        return self.a.shape[1]

    @property
    def m(self) -> int:
        return self.a.shape[0]


def cbd(rng: np.random.Generator, eta: int, size: int) -> np.ndarray:
    """Centred binomial noise, as in ML-KEM: sum of eta coin flips minus another eta."""
    return rng.binomial(eta, 0.5, size) - rng.binomial(eta, 0.5, size)


def generate(n: int, m: int, q: int = 3329, eta: int = 2, seed: int | None = None) -> LWE:
    rng = np.random.default_rng(seed)
    a = rng.integers(0, q, size=(m, n))
    s = cbd(rng, eta, n)
    e = cbd(rng, eta, m)
    return LWE(a=a, b=(a @ s + e) % q, q=q, s=s, e=e)


def centred(x: np.ndarray, q: int) -> np.ndarray:
    """Representatives in (-q/2, q/2]."""
    x = np.mod(x, q)
    return np.where(x > q // 2, x - q, x)


def embedding_basis(inst: LWE, tau: int = 1) -> np.ndarray:
    """Kannan's embedding, written for a small secret.

    Rows:   [ I_n   A^T    0  ]   n rows
            [ 0     q I_m  0  ]   m rows
            [ 0     b^T    tau]   1 row

    s_1 row_1 + ... + s_n row_n - last row + (multiples of the q rows)
    = (s, A s - b mod q, -tau) = (s, -e, -tau): a vector of length about
    sqrt((n + m) * eta / 2), while a typical lattice vector of this volume is
    about sqrt(d / (2 pi e)) * q^(m/d). LLL finds it when the gap is large.
    """
    n, m, q = inst.n, inst.m, inst.q
    d = n + m + 1
    basis = np.zeros((d, d), dtype=np.int64)
    basis[:n, :n] = np.eye(n, dtype=np.int64)
    basis[:n, n : n + m] = inst.a.T
    basis[n : n + m, n : n + m] = q * np.eye(m, dtype=np.int64)
    basis[-1, n : n + m] = inst.b
    basis[-1, -1] = tau
    return basis


def recover_secret(inst: LWE, reduced: np.ndarray, tau: int = 1) -> np.ndarray | None:
    """Look for a reduced vector of the form +-(s, -e, -tau) that explains b."""
    n, q = inst.n, inst.q
    bound = 6 * max(1.0, float(np.std(inst.e))) + 3  # generous: real noise is within [-eta, eta]
    for row in reduced:
        if abs(row[-1]) != tau:
            continue
        s = row[:n] * (-1 if row[-1] == tau else 1)
        err = centred(inst.b - inst.a @ s, q)
        if np.max(np.abs(err)) <= bound:
            return s
    return None


def primal_attack(inst: LWE, delta: float = 0.99) -> np.ndarray | None:
    """Run LLL on the embedding lattice; return the secret if it was found."""
    return recover_secret(inst, lll(embedding_basis(inst), delta))

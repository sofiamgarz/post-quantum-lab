"""Polynomial arithmetic in R_q = Z_q[X] / (X^256 + 1) and the number-theoretic transform.

A polynomial is a list of 256 integers in [0, q). Multiplying two of them the
schoolbook way costs 256^2 operations. The NTT is the finite-field analogue of
the FFT: because 17 is a primitive 256th root of unity mod 3329,

    X^256 + 1 = prod_{i=0}^{127} (X^2 - zeta^(2*BitRev7(i) + 1))

and the Chinese remainder theorem turns one multiplication in R_q into 128
independent multiplications of degree-1 polynomials (FIPS 203, section 4.3).
The transform itself is a butterfly network of 7 layers, so a full product
costs O(n log n) instead of O(n^2).

Note that q - 1 = 3328 = 2^8 * 13 is divisible by 256 but not by 512, so there
is no 512th root of unity and the factorisation stops at quadratics. That is
why ML-KEM's "NTT domain" holds 128 pairs, not 256 single values.
"""

from __future__ import annotations

from .params import ZETA, N, Q

Poly = list[int]


def bitrev7(i: int) -> int:
    """Reverse the 7 low bits of i (FIPS 203 BitRev7)."""
    return int(f"{i:07b}"[::-1], 2)


ZETAS = [pow(ZETA, bitrev7(i), Q) for i in range(128)]
GAMMAS = [pow(ZETA, 2 * bitrev7(i) + 1, Q) for i in range(128)]
N_INV = pow(128, -1, Q)  # 3303: the inverse transform has 7 layers of halving


def add(f: Poly, g: Poly) -> Poly:
    return [(a + b) % Q for a, b in zip(f, g, strict=True)]


def sub(f: Poly, g: Poly) -> Poly:
    return [(a - b) % Q for a, b in zip(f, g, strict=True)]


def ntt(f: Poly) -> Poly:
    """FIPS 203 Algorithm 9: coefficients -> NTT representation."""
    f = list(f)
    i = 1
    length = 128
    while length >= 2:
        for start in range(0, N, 2 * length):
            zeta = ZETAS[i]
            i += 1
            for j in range(start, start + length):
                t = zeta * f[j + length] % Q
                f[j + length] = (f[j] - t) % Q
                f[j] = (f[j] + t) % Q
        length //= 2
    return f


def ntt_inv(f: Poly) -> Poly:
    """FIPS 203 Algorithm 10: NTT representation -> coefficients."""
    f = list(f)
    i = 127
    length = 2
    while length <= 128:
        for start in range(0, N, 2 * length):
            zeta = ZETAS[i]
            i -= 1
            for j in range(start, start + length):
                t = f[j]
                f[j] = (t + f[j + length]) % Q
                f[j + length] = zeta * (f[j + length] - t) % Q
        length *= 2
    return [x * N_INV % Q for x in f]


def multiply_ntts(f: Poly, g: Poly) -> Poly:
    """FIPS 203 Algorithms 11-12: pointwise product of 128 degree-1 residues.

    Each pair (a0 + a1 X)(b0 + b1 X) is reduced modulo X^2 - gamma_i.
    """
    h = [0] * N
    for i in range(128):
        a0, a1 = f[2 * i], f[2 * i + 1]
        b0, b1 = g[2 * i], g[2 * i + 1]
        h[2 * i] = (a0 * b0 + a1 * b1 % Q * GAMMAS[i]) % Q
        h[2 * i + 1] = (a0 * b1 + a1 * b0) % Q
    return h


def schoolbook_multiply(f: Poly, g: Poly) -> Poly:
    """Reference O(n^2) product in Z_q[X]/(X^256 + 1); X^256 wraps round to -1."""
    h = [0] * N
    for i, a in enumerate(f):
        if a == 0:
            continue
        for j, b in enumerate(g):
            k = i + j
            if k < N:
                h[k] += a * b
            else:
                h[k - N] -= a * b
    return [x % Q for x in h]


def dot_ntt(row: list[Poly], vec: list[Poly]) -> Poly:
    """Sum of pointwise products, i.e. one entry of a matrix-vector product in NTT form."""
    acc = [0] * N
    for a, b in zip(row, vec, strict=True):
        acc = add(acc, multiply_ntts(a, b))
    return acc

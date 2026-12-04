"""Hash functions and samplers (FIPS 203, sections 4.1 and 4.2.2)."""

from __future__ import annotations

import hashlib

from .ntt import Poly
from .params import N, Q


def H(s: bytes) -> bytes:
    return hashlib.sha3_256(s).digest()


def J(s: bytes) -> bytes:
    return hashlib.shake_256(s).digest(32)


def G(c: bytes) -> tuple[bytes, bytes]:
    out = hashlib.sha3_512(c).digest()
    return out[:32], out[32:]


def PRF(eta: int, s: bytes, b: int) -> bytes:
    return hashlib.shake_256(s + bytes([b])).digest(64 * eta)


def sample_ntt(seed: bytes) -> Poly:
    """Algorithm 7: rejection-sample a uniform polynomial, already in NTT form.

    `seed` is rho || j || i (34 bytes). Every 3 bytes of SHAKE128 output give two
    12-bit candidates; candidates >= q are rejected, so the output is exactly
    uniform mod q. SHAKE is an extendable-output function: asking for a longer
    digest returns the same prefix, so the stream can be extended if needed.
    """
    if len(seed) != 34:
        raise ValueError("SampleNTT expects a 34-byte seed")
    xof = hashlib.shake_128(seed)
    length = 840  # enough for 256 accepted values with overwhelming probability
    stream = xof.digest(length)
    out: list[int] = []
    pos = 0
    while len(out) < N:
        if pos + 3 > len(stream):
            length *= 2
            stream = xof.digest(length)
        c0, c1, c2 = stream[pos], stream[pos + 1], stream[pos + 2]
        pos += 3
        d1 = c0 + 256 * (c1 % 16)
        d2 = c1 // 16 + 16 * c2
        if d1 < Q:
            out.append(d1)
        if d2 < Q and len(out) < N:
            out.append(d2)
    return out


def sample_poly_cbd(b: bytes, eta: int) -> Poly:
    """Algorithm 8: centred binomial distribution with parameter eta.

    Each coefficient is (sum of eta random bits) - (sum of eta random bits), so it
    lies in [-eta, eta] with mean 0 and variance eta/2.
    """
    if len(b) != 64 * eta:
        raise ValueError(f"expected {64 * eta} bytes")
    bits = int.from_bytes(b, "little")
    out = []
    for i in range(N):
        base = 2 * i * eta
        x = sum((bits >> (base + j)) & 1 for j in range(eta))
        y = sum((bits >> (base + eta + j)) & 1 for j in range(eta))
        out.append((x - y) % Q)
    return out

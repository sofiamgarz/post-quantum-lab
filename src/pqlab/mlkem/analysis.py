"""Why does ML-KEM decrypt correctly? Measuring the noise.

Decryption computes w = v - s^T u = (round(q/2) * m) + noise, then rounds each
coefficient to the nearer of 0 and q/2. It fails only if some noise
coefficient exceeds q/4 = 832 in absolute value. The noise is

    e^T y - s^T e1 + e2  + (compression errors of u and v)

a sum of many small products, so it is roughly Gaussian with a standard
deviation of about 60 to 80: more than 10 standard deviations of margin.
FIPS 203 (Table 1) quotes decryption failure rates of 2^-138.8, 2^-164.8 and
2^-174.8 for the three parameter sets; you will never observe one, but you
can see the margin.
"""

from __future__ import annotations

import os

import numpy as np

from .encoding import byte_decode, decompress
from .kpke import decrypt_poly, encrypt
from .kpke import keygen as pke_keygen
from .params import PARAMS, Q


def noise_samples(name: str, trials: int = 50, seed: bytes | None = None) -> np.ndarray:
    """Centred decryption-noise coefficients from `trials` random encryptions."""
    p = PARAMS[name]
    out = []
    for i in range(trials):
        d = seed + bytes([i]) if seed else os.urandom(32)
        ek, dk = pke_keygen(d[:32].ljust(32, b"\0"), p)
        m = os.urandom(32) if seed is None else bytes((i * 7 + j) % 256 for j in range(32))
        r = os.urandom(32) if seed is None else bytes((i * 13 + j) % 256 for j in range(32))
        w = np.array(decrypt_poly(dk, encrypt(ek, m, r, p), p))
        mu = np.array(decompress(byte_decode(m, 1), 1))
        noise = (w - mu) % Q
        out.append(np.where(noise > Q // 2, noise - Q, noise))
    return np.concatenate(out)


FIPS_FAILURE_LOG2 = {"ML-KEM-512": -138.8, "ML-KEM-768": -164.8, "ML-KEM-1024": -174.8}

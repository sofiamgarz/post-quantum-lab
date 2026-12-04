"""Byte encoding and lossy compression (FIPS 203, sections 4.2.1 and 4.2.2)."""

from __future__ import annotations

from .ntt import Poly
from .params import N, Q


def byte_encode(f: Poly, d: int) -> bytes:
    """Pack 256 d-bit integers into 32*d bytes, least significant bit first (Algorithm 5).

    Coefficient i occupies bits d*i ... d*i + d - 1 of one long little-endian
    integer, which is exactly the bit order of BitsToBytes in the standard.
    """
    acc = 0
    for i, x in enumerate(f):
        acc |= x << (d * i)
    return acc.to_bytes(32 * d, "little")


def byte_decode(b: bytes, d: int) -> Poly:
    """Inverse of byte_encode (Algorithm 6). For d = 12 values are reduced mod q."""
    if len(b) != 32 * d:
        raise ValueError(f"expected {32 * d} bytes, got {len(b)}")
    acc = int.from_bytes(b, "little")
    mask = (1 << d) - 1
    out = [(acc >> (d * i)) & mask for i in range(N)]
    if d == 12:
        out = [x % Q for x in out]
    return out


def compress(f: Poly, d: int) -> Poly:
    """Compress_d(x) = round(2^d / q * x) mod 2^d, in integer arithmetic.

    floor((2^(d+1) x + q) / 2q) = floor(2^d x / q + 1/2).
    """
    return [(((x << (d + 1)) + Q) // (2 * Q)) % (1 << d) for x in f]


def decompress(f: Poly, d: int) -> Poly:
    """Decompress_d(y) = round(q / 2^d * y)."""
    return [(2 * Q * y + (1 << d)) >> (d + 1) for y in f]


def encode_vector(v: list[Poly], d: int) -> bytes:
    return b"".join(byte_encode(p, d) for p in v)


def decode_vector(b: bytes, k: int, d: int) -> list[Poly]:
    step = 32 * d
    return [byte_decode(b[i * step : (i + 1) * step], d) for i in range(k)]

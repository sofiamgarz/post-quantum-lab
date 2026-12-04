"""K-PKE: the public-key encryption scheme inside ML-KEM (FIPS 203, section 5).

The whole construction is Module Learning With Errors in a few lines:

    public key   t = A s + e                      (A uniform, s and e small)
    ciphertext   u = A^T y + e1
                 v = t^T y + e2 + round(q/2) * m
    decryption   v - s^T u = e^T y - s^T e1 + e2 + round(q/2) * m

Everything on the right except the message term is a sum of products of small
polynomials, so each coefficient lands near 0 (bit 0) or near q/2 (bit 1).
K-PKE on its own is only secure against passive attackers; ML-KEM wraps it in
the Fujisaki-Okamoto transform (kem.py) to make it IND-CCA2 secure.
"""

from __future__ import annotations

from .encoding import byte_decode, byte_encode, compress, decode_vector, decompress, encode_vector
from .ntt import Poly, add, dot_ntt, ntt, ntt_inv, sub
from .params import Params
from .sampling import PRF, G, sample_ntt, sample_poly_cbd


def expand_matrix(rho: bytes, k: int) -> list[list[Poly]]:
    """A_hat[i][j] = SampleNTT(rho || j || i): the public matrix, generated from a 32-byte seed."""
    return [[sample_ntt(rho + bytes([j, i])) for j in range(k)] for i in range(k)]


def _sample_vector(seed: bytes, eta: int, k: int, counter: int) -> tuple[list[Poly], int]:
    out = []
    for _ in range(k):
        out.append(sample_poly_cbd(PRF(eta, seed, counter), eta))
        counter += 1
    return out, counter


def keygen(d: bytes, p: Params) -> tuple[bytes, bytes]:
    """Algorithm 13. Returns (ek_PKE, dk_PKE)."""
    rho, sigma = G(d + bytes([p.k]))  # the k byte separates the three parameter sets
    a_hat = expand_matrix(rho, p.k)
    s, n = _sample_vector(sigma, p.eta1, p.k, 0)
    e, n = _sample_vector(sigma, p.eta1, p.k, n)
    s_hat = [ntt(x) for x in s]
    e_hat = [ntt(x) for x in e]
    t_hat = [add(dot_ntt(a_hat[i], s_hat), e_hat[i]) for i in range(p.k)]
    return encode_vector(t_hat, 12) + rho, encode_vector(s_hat, 12)


def encrypt(ek: bytes, m: bytes, r: bytes, p: Params) -> bytes:
    """Algorithm 14. Deterministic given the 32-byte randomness r."""
    k = p.k
    t_hat = decode_vector(ek[: 384 * k], k, 12)
    rho = ek[384 * k : 384 * k + 32]
    a_hat = expand_matrix(rho, k)
    y, n = _sample_vector(r, p.eta1, k, 0)
    e1, n = _sample_vector(r, p.eta2, k, n)
    e2 = sample_poly_cbd(PRF(p.eta2, r, n), p.eta2)
    y_hat = [ntt(x) for x in y]
    # u = A^T y: column i of A is (A[0][i], ..., A[k-1][i])
    u = [add(ntt_inv(dot_ntt([a_hat[j][i] for j in range(k)], y_hat)), e1[i]) for i in range(k)]
    mu = decompress(byte_decode(m, 1), 1)
    v = add(add(ntt_inv(dot_ntt(t_hat, y_hat)), e2), mu)
    c1 = encode_vector([compress(x, p.du) for x in u], p.du)
    c2 = byte_encode(compress(v, p.dv), p.dv)
    return c1 + c2


def decrypt_poly(dk: bytes, c: bytes, p: Params) -> Poly:
    """The noisy message polynomial w = v' - s^T u' before rounding (useful for analysis)."""
    k = p.k
    split = 32 * p.du * k
    u = [decompress(x, p.du) for x in decode_vector(c[:split], k, p.du)]
    v = decompress(byte_decode(c[split : split + 32 * p.dv], p.dv), p.dv)
    s_hat = decode_vector(dk, k, 12)
    return sub(v, ntt_inv(dot_ntt(s_hat, [ntt(x) for x in u])))


def decrypt(dk: bytes, c: bytes, p: Params) -> bytes:
    """Algorithm 15: round each coefficient of w to 0 or q/2."""
    return byte_encode(compress(decrypt_poly(dk, c, p), 1), 1)

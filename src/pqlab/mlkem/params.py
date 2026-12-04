"""ML-KEM parameter sets (FIPS 203, section 8).

Every parameter set works in the same ring R_q = Z_q[X] / (X^256 + 1) with
q = 3329. What changes between them is the module rank k (how many ring
elements make up a vector), the width of the secret/noise distributions
(eta1, eta2) and how aggressively the ciphertext is compressed (du, dv).
"""

from __future__ import annotations

from dataclasses import dataclass

Q = 3329  # prime modulus; 256 | q - 1 so the 256th roots of unity exist mod q
N = 256  # ring degree
ZETA = 17  # primitive 256th root of unity mod q


@dataclass(frozen=True)
class Params:
    name: str
    k: int  # module rank
    eta1: int  # CBD width for the secret s, the noise e and the encryption nonce y
    eta2: int  # CBD width for the encryption noise e1, e2
    du: int  # bits kept per coefficient of u
    dv: int  # bits kept per coefficient of v
    security_category: int  # NIST category (1 ~ AES-128, 3 ~ AES-192, 5 ~ AES-256)

    @property
    def ek_bytes(self) -> int:
        return 384 * self.k + 32

    @property
    def dk_bytes(self) -> int:
        return 768 * self.k + 96

    @property
    def ct_bytes(self) -> int:
        return 32 * (self.du * self.k + self.dv)


ML_KEM_512 = Params("ML-KEM-512", k=2, eta1=3, eta2=2, du=10, dv=4, security_category=1)
ML_KEM_768 = Params("ML-KEM-768", k=3, eta1=2, eta2=2, du=10, dv=4, security_category=3)
ML_KEM_1024 = Params("ML-KEM-1024", k=4, eta1=2, eta2=2, du=11, dv=5, security_category=5)

PARAMS: dict[str, Params] = {p.name: p for p in (ML_KEM_512, ML_KEM_768, ML_KEM_1024)}

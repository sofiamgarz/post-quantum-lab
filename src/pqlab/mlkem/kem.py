"""ML-KEM key encapsulation (FIPS 203, sections 6 and 7).

The Fujisaki-Okamoto transform turns the passively secure K-PKE into an
IND-CCA2 key encapsulation mechanism:

* encapsulation derives the encryption randomness from the message itself,
  (K, r) = G(m || H(ek)), so encryption becomes deterministic;
* decapsulation decrypts, re-encrypts and compares. If the ciphertext was
  tampered with, the re-encryption will not match and the function returns a
  pseudorandom key J(z || c) instead of an error ("implicit rejection"), so an
  attacker learns nothing from malformed ciphertexts.

Educational implementation: pure Python, not constant time. Do not use it to
protect real data.
"""

from __future__ import annotations

import hmac
import os

from .encoding import byte_decode, byte_encode
from .kpke import decrypt, encrypt
from .kpke import keygen as pke_keygen
from .params import Params
from .sampling import G, H, J


class InputCheckError(ValueError):
    """Raised when a key or ciphertext fails the input checks of FIPS 203 section 7."""


def keygen_internal(d: bytes, z: bytes, p: Params) -> tuple[bytes, bytes]:
    """Algorithm 16. Returns (ek, dk) where dk = dk_PKE || ek || H(ek) || z."""
    ek, dk_pke = pke_keygen(d, p)
    return ek, dk_pke + ek + H(ek) + z


def encaps_internal(ek: bytes, m: bytes, p: Params) -> tuple[bytes, bytes]:
    """Algorithm 17. Returns (shared key K, ciphertext c)."""
    key, r = G(m + H(ek))
    return key, encrypt(ek, m, r, p)


def decaps_internal(dk: bytes, c: bytes, p: Params) -> bytes:
    """Algorithm 18, with implicit rejection."""
    k = p.k
    dk_pke = dk[: 384 * k]
    ek = dk[384 * k : 768 * k + 32]
    h = dk[768 * k + 32 : 768 * k + 64]
    z = dk[768 * k + 64 : 768 * k + 96]
    m_prime = decrypt(dk_pke, c, p)
    key, r = G(m_prime + h)
    rejection_key = J(z + c)
    c_prime = encrypt(ek, m_prime, r, p)
    return key if hmac.compare_digest(c, c_prime) else rejection_key


def check_encapsulation_key(ek: bytes, p: Params) -> bool:
    """Section 7.2: right length, and every coefficient of t_hat is already reduced mod q."""
    if len(ek) != p.ek_bytes:
        return False
    for i in range(p.k):
        chunk = ek[384 * i : 384 * (i + 1)]
        if byte_encode(byte_decode(chunk, 12), 12) != chunk:
            return False
    return True


def check_decapsulation_key(dk: bytes, p: Params) -> bool:
    """Section 7.3: right length, and the stored hash H(ek) matches the stored ek."""
    if len(dk) != p.dk_bytes:
        return False
    k = p.k
    return H(dk[384 * k : 768 * k + 32]) == dk[768 * k + 32 : 768 * k + 64]


def keygen(p: Params) -> tuple[bytes, bytes]:
    """Algorithm 19: fresh key pair from the operating system's CSPRNG."""
    return keygen_internal(os.urandom(32), os.urandom(32), p)


def encaps(ek: bytes, p: Params) -> tuple[bytes, bytes]:
    """Algorithm 20."""
    if not check_encapsulation_key(ek, p):
        raise InputCheckError("encapsulation key failed the FIPS 203 input check")
    return encaps_internal(ek, os.urandom(32), p)


def decaps(dk: bytes, c: bytes, p: Params) -> bytes:
    """Algorithm 21."""
    if len(c) != p.ct_bytes:
        raise InputCheckError(f"ciphertext must be {p.ct_bytes} bytes")
    if not check_decapsulation_key(dk, p):
        raise InputCheckError("decapsulation key failed the FIPS 203 input check")
    return decaps_internal(dk, c, p)

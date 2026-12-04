"""Interoperability with OpenSSL's ML-KEM (OpenSSL 3.5 or newer). Skipped when unavailable."""

import shutil
import subprocess

import pytest

from pqlab.mlkem import PARAMS, decaps, encaps, keygen_internal


def _openssl_has_mlkem() -> bool:
    if not shutil.which("openssl"):
        return False
    out = subprocess.run(["openssl", "list", "-kem-algorithms"], capture_output=True, text=True)
    return "ML-KEM-768" in out.stdout


pytestmark = pytest.mark.skipif(not _openssl_has_mlkem(), reason="OpenSSL without ML-KEM")


def run(*args: str) -> bytes:
    return subprocess.run(["openssl", *args], capture_output=True, check=True).stdout


@pytest.mark.parametrize("name", sorted(PARAMS))
def test_both_directions(tmp_path, name):
    p = PARAMS[name]
    d, z = bytes(range(32)), bytes(range(32, 64))
    sk = tmp_path / "sk.pem"
    run("genpkey", "-algorithm", name, "-pkeyopt", f"hexseed:{(d + z).hex()}", "-out", str(sk))
    ek, dk = keygen_internal(d, z, p)

    # same seed -> same public key (the DER SubjectPublicKeyInfo ends with the raw key)
    assert run("pkey", "-in", str(sk), "-pubout", "-outform", "DER").endswith(ek)

    # OpenSSL encapsulates, we decapsulate
    ct, secret = tmp_path / "c.bin", tmp_path / "s.bin"
    run("pkeyutl", "-encap", "-inkey", str(sk), "-out", str(ct), "-secret", str(secret))
    assert decaps(dk, ct.read_bytes(), p) == secret.read_bytes()

    # we encapsulate, OpenSSL decapsulates
    key, c = encaps(ek, p)
    ct.write_bytes(c)
    run("pkeyutl", "-decap", "-inkey", str(sk), "-in", str(ct), "-secret", str(secret))
    assert secret.read_bytes() == key

import os

import pytest

from pqlab.scanner.tls import (
    STATIC_RSA,
    SiteResult,
    certificate_family,
    parse_brief,
    read_results,
    summarise,
    write_results,
)

PQ = """Connecting to 104.16.132.229
CONNECTION ESTABLISHED
Protocol version: TLSv1.3
Ciphersuite: TLS_AES_256_GCM_SHA384
Peer certificate: CN=cloudflare.com
Hash used: SHA256
Signature type: ecdsa_secp256r1_sha256
Verification: OK
Negotiated TLS1.3 group: X25519MLKEM768
DONE
"""

CLASSICAL = """CONNECTION ESTABLISHED
Protocol version: TLSv1.3
Ciphersuite: TLS_AES_128_GCM_SHA256
Signature type: ecdsa_secp256r1_sha256
Verification: OK
Peer Temp Key: X25519, 253 bits
DONE
"""

TLS12_ECDHE = """CONNECTION ESTABLISHED
Protocol version: TLSv1.2
Ciphersuite: ECDHE-RSA-AES128-GCM-SHA256
Signature type: rsa_pkcs1_sha256
Peer Temp Key: ECDH, prime256v1, 256 bits
DONE
"""

TLS12_STATIC_RSA = """CONNECTION ESTABLISHED
Protocol version: TLSv1.2
Ciphersuite: AES128-GCM-SHA256
Peer certificate: CN=example.edu
Verification: OK
DONE
"""

FAILED = """Connecting to 1.2.3.4
40C8F5F801000000:error:0A000410:SSL routines:ssl3_read_bytes:ssl/tls alert handshake failure
"""


def test_parse_post_quantum_handshake():
    p = parse_brief(PQ)
    assert (p.ok, p.protocol, p.group) == (True, "TLSv1.3", "X25519MLKEM768")
    assert certificate_family(p.signature) == "ECDSA"


def test_parse_classical_x25519():
    assert parse_brief(CLASSICAL).group == "X25519"


def test_parse_tls12_names_the_curve():
    p = parse_brief(TLS12_ECDHE)
    assert p.group == "P-256" and certificate_family(p.signature) == "RSA"


def test_parse_static_rsa_key_transport():
    p = parse_brief(TLS12_STATIC_RSA)
    assert p.group == STATIC_RSA and certificate_family(p.signature) == "RSA"


def test_parse_failure_keeps_the_error():
    p = parse_brief(FAILED)
    assert not p.ok and "handshake failure" in p.error


def _site(domain, cat, pq, fam):
    return SiteResult(domain, cat, True, "TLSv1.3", "X", pq, pq, "", fam, "2026-12-04")


def test_summary_and_csv_round_trip(tmp_path):
    rows = [
        _site("a.com", "Banks", True, "RSA"),
        _site("b.com", "Banks", False, "ECDSA"),
        _site("c.com", "Gov", True, "RSA"),
    ]
    path = tmp_path / "scan.csv"
    write_results(rows, path)
    back = read_results(path)
    assert back == rows
    s = summarise(back)
    assert s["Banks"]["pq_preferred"] == 0.5
    assert s["All sites"]["rsa_cert"] == pytest.approx(2 / 3)


@pytest.mark.skipif(os.environ.get("PQLAB_NETWORK") != "1", reason="network test")
def test_live_cloudflare_is_post_quantum():
    from pqlab.scanner.tls import scan_site

    r = scan_site("cloudflare.com", "test")
    assert r.pq_preferred and r.pq_supported

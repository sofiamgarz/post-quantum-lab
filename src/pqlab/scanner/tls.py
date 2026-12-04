"""Which websites already use post-quantum key exchange?

TLS 1.3 does two cryptographic jobs that "post-quantum" migration has to fix
separately:

1. Key exchange: both sides agree on a session key. If it uses only X25519
   or P-256, someone recording the traffic today can decrypt it once a large
   quantum computer exists ("harvest now, decrypt later"). The fix is a
   hybrid group, X25519MLKEM768 (X25519 and ML-KEM-768 combined), which is
   only broken if both halves are.
2. Authentication: the certificate and handshake signature prove who the
   server is. These are still RSA or ECDSA almost everywhere. They only need
   to resist a quantum computer that exists at connection time, so they are
   less urgent, but they are much harder to migrate (certificate authorities,
   browsers and hardware all have to change).

Each site is probed twice with the system `openssl s_client` (OpenSSL >= 3.5):

* preferred: offer X25519MLKEM768, X25519 and P-256 the way a modern browser
  does, and record which group the server picks;
* supported: offer only X25519MLKEM768; if the handshake completes, the
  server can do post-quantum key exchange even if it did not prefer it.
"""

from __future__ import annotations

import csv
import re
import subprocess
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path

PQ_GROUP = "X25519MLKEM768"
BROWSER_LIKE = f"{PQ_GROUP}:X25519:P-256"
STATIC_RSA = "RSA key transport"
CURVE_NAMES = {"prime256v1": "P-256", "secp384r1": "P-384", "secp521r1": "P-521"}


@dataclass
class Probe:
    ok: bool
    protocol: str = ""
    group: str = ""
    signature: str = ""
    error: str = ""


@dataclass
class SiteResult:
    domain: str
    category: str
    reachable: bool
    protocol: str
    group: str  # the key-exchange group the server chose when offered PQ + classical
    pq_preferred: bool
    pq_supported: bool
    signature: str  # handshake signature algorithm, which reveals the certificate key type
    certificate_family: str
    scanned_on: str
    error: str = ""


def parse_brief(output: str) -> Probe:
    """Parse the stderr of `openssl s_client -brief`."""
    if "CONNECTION ESTABLISHED" not in output:
        lines = [ln for ln in output.splitlines() if ln.strip()]
        return Probe(ok=False, error=(lines[-1] if lines else "no output")[:120])
    protocol = _field(output, r"Protocol version: (\S+)")
    signature = _field(output, r"Signature type: (\S+)")
    suite = _field(output, r"Ciphersuite: (\S+)")
    group = _field(output, r"Negotiated TLS1\.3 group: (\S+)")
    if not group:
        temp = _field(output, r"(?:Peer|Server) Temp Key: ([^\n]+)")
        parts = [p.strip() for p in temp.split(",")]
        if parts and parts[0] in ("ECDH", "DH") and len(parts) > 2:
            group = CURVE_NAMES.get(parts[1], parts[1])  # "ECDH, prime256v1, 256 bits"
        elif parts and parts[0]:
            group = parts[0]  # "X25519, 253 bits"
        elif suite and not suite.startswith(("ECDHE", "DHE", "TLS_")):
            group = STATIC_RSA  # TLS 1.2 RSA key transport: no forward secrecy at all
    if not signature and (group == STATIC_RSA or (suite and "RSA" in suite)):
        signature = "rsa (from cipher suite)"
    return Probe(ok=True, protocol=protocol, group=group, signature=signature)


def _field(text: str, pattern: str) -> str:
    match = re.search(pattern, text)
    return match.group(1) if match else ""


def certificate_family(signature: str) -> str:
    s = signature.lower()
    if s.startswith("rsa"):
        return "RSA"
    if s.startswith("ecdsa"):
        return "ECDSA"
    if s.startswith(("ed25519", "ed448")):
        return "EdDSA"
    if "mldsa" in s or "ml-dsa" in s:
        return "ML-DSA"
    return "unknown" if s else ""


def probe(domain: str, groups: str, timeout: float = 12.0) -> Probe:
    cmd = [
        "openssl",
        "s_client",
        "-connect",
        f"{domain}:443",
        "-servername",
        domain,
        "-groups",
        groups,
        "-brief",
    ]
    try:
        done = subprocess.run(cmd, input=b"", capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return Probe(ok=False, error="timeout")
    return parse_brief(done.stderr.decode(errors="replace") + done.stdout.decode(errors="replace"))


def scan_site(domain: str, category: str, timeout: float = 12.0) -> SiteResult:
    first = probe(domain, BROWSER_LIKE, timeout)
    pq_only = probe(domain, PQ_GROUP, timeout) if first.ok else Probe(ok=False)
    return SiteResult(
        domain=domain,
        category=category,
        reachable=first.ok,
        protocol=first.protocol,
        group=first.group,
        pq_preferred=first.ok and first.group == PQ_GROUP,
        pq_supported=pq_only.ok and pq_only.group == PQ_GROUP,
        signature=first.signature,
        certificate_family=certificate_family(first.signature),
        scanned_on=date.today().isoformat(),
        error=first.error,
    )


def scan(sites: Iterable[tuple[str, str]], workers: int = 16) -> list[SiteResult]:
    sites = list(sites)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(lambda s: scan_site(*s), sites))


def load_sites(path: Path) -> list[tuple[str, str]]:
    """CSV with columns domain,category."""
    with path.open() as fh:
        return [(row["domain"].strip(), row["category"].strip()) for row in csv.DictReader(fh)]


def write_results(results: list[SiteResult], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(asdict(results[0])))
        writer.writeheader()
        writer.writerows(asdict(r) for r in results)


def read_results(path: Path) -> list[SiteResult]:
    out = []
    with path.open() as fh:
        for row in csv.DictReader(fh):
            for key in ("reachable", "pq_preferred", "pq_supported"):
                row[key] = row[key] == "True"
            out.append(SiteResult(**row))
    return out


def summarise(results: list[SiteResult]) -> dict[str, dict[str, float]]:
    """Per category: sites reached and shares preferring PQ, supporting PQ and using RSA certs."""
    table: dict[str, dict[str, float]] = {}
    groups: dict[str, list[SiteResult]] = {}
    for r in results:
        if r.reachable:
            groups.setdefault(r.category, []).append(r)
            groups.setdefault("All sites", []).append(r)
    for cat, rs in groups.items():
        n = len(rs)
        table[cat] = {
            "sites": n,
            "pq_preferred": sum(r.pq_preferred for r in rs) / n,
            "pq_supported": sum(r.pq_supported for r in rs) / n,
            "rsa_cert": sum(r.certificate_family == "RSA" for r in rs) / n,
            "pq_cert": sum(r.certificate_family == "ML-DSA" for r in rs) / n,
        }
    return table

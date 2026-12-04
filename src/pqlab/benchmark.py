"""Speed and size: ML-KEM against RSA and elliptic-curve key exchange.

Speeds come from `openssl speed -kem-algorithms` (optimised C and assembly),
plus this repo's pure-Python ML-KEM for contrast. Sizes are what goes over the
wire: the public key the client receives and the ciphertext (or ephemeral
share) it sends back.
"""

from __future__ import annotations

import csv
import platform
import re
import subprocess
import time
from pathlib import Path

ALGORITHMS = [
    "rsa2048",
    "ECP-256",
    "X25519",
    "ML-KEM-512",
    "ML-KEM-768",
    "ML-KEM-1024",
    "X25519MLKEM768",
]

# bytes on the wire: (public key, ciphertext / response share)
WIRE_SIZES = {
    "rsa2048": (256, 256),  # modulus and RSA-encrypted secret (ignoring DER overhead)
    "ECP-256": (65, 65),  # uncompressed points
    "X25519": (32, 32),
    "ML-KEM-512": (800, 768),
    "ML-KEM-768": (1184, 1088),
    "ML-KEM-1024": (1568, 1568),
    "X25519MLKEM768": (1216, 1120),  # ML-KEM-768 + X25519 concatenated
}

ROW = re.compile(r"^\s*(\S+)\s+[\d.]+s\s+[\d.]+s\s+[\d.]+s\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*$")


def parse_speed(output: str) -> dict[str, tuple[float, float, float]]:
    """Rows of the KEM table: name -> (keygens/s, encaps/s, decaps/s)."""
    rows: dict[str, tuple[float, float, float]] = {}
    in_kem = False
    for line in output.splitlines():
        if "encaps" in line and "decaps" in line:
            in_kem = True
            continue
        if in_kem and ("sign" in line and "verify" in line):
            in_kem = False
        if in_kem and (m := ROW.match(line)):
            rows[m.group(1)] = (float(m.group(2)), float(m.group(3)), float(m.group(4)))
    return rows


def openssl_speed(seconds: int = 1) -> dict[str, tuple[float, float, float]]:
    cmd = ["openssl", "speed", "-seconds", str(seconds), "-kem-algorithms", *ALGORITHMS]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return parse_speed(out.stdout + out.stderr)


def python_speed(name: str = "ML-KEM-768", repeats: int = 20) -> tuple[float, float, float]:
    from .mlkem import PARAMS, decaps, encaps, keygen

    p = PARAMS[name]
    t0 = time.perf_counter()
    for _ in range(repeats):
        ek, dk = keygen(p)
    t1 = time.perf_counter()
    for _ in range(repeats):
        _, c = encaps(ek, p)
    t2 = time.perf_counter()
    for _ in range(repeats):
        decaps(dk, c, p)
    t3 = time.perf_counter()
    return repeats / (t1 - t0), repeats / (t2 - t1), repeats / (t3 - t2)


def run(out: Path) -> list[dict]:
    speeds = openssl_speed()
    rows = []
    for name in ALGORITHMS:
        if name not in speeds:
            continue
        k, e, d = speeds[name]
        pk, ct = WIRE_SIZES[name]
        rows.append(
            {
                "algorithm": name,
                "implementation": "OpenSSL",
                "keygen_per_s": k,
                "encaps_per_s": e,
                "decaps_per_s": d,
                "public_key_bytes": pk,
                "ciphertext_bytes": ct,
            }
        )
    k, e, d = python_speed()
    pk, ct = WIRE_SIZES["ML-KEM-768"]
    rows.append(
        {
            "algorithm": "ML-KEM-768",
            "implementation": "this repo (pure Python)",
            "keygen_per_s": round(k, 1),
            "encaps_per_s": round(e, 1),
            "decaps_per_s": round(d, 1),
            "public_key_bytes": pk,
            "ciphertext_bytes": ct,
        }
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out.with_suffix(".machine.txt")).write_text(
        f"{platform.platform()} {platform.machine()}\n"
        + subprocess.run(["openssl", "version"], capture_output=True, text=True).stdout
    )
    return rows

"""ML-KEM against NIST's ACVP test vectors (usnistgov/ACVP-Server, ML-KEM-*-FIPS203)."""

import json
from pathlib import Path

import pytest

from pqlab.mlkem import (
    PARAMS,
    check_decapsulation_key,
    check_encapsulation_key,
    decaps_internal,
    encaps_internal,
    keygen_internal,
)

VECTORS = Path(__file__).parent / "vectors"


def _cases(filename: str, function: str | None = None) -> list:
    data = json.loads((VECTORS / filename).read_text())
    return [
        pytest.param(PARAMS[group["parameterSet"]], test, id=f"tc{test['tcId']}")
        for group in data["testGroups"]
        if function is None or group.get("function") == function
        for test in group["tests"]
    ]


def b(hexstr: str) -> bytes:
    return bytes.fromhex(hexstr)


@pytest.mark.parametrize("p,t", _cases("keygen.json"))
def test_keygen(p, t):
    ek, dk = keygen_internal(b(t["d"]), b(t["z"]), p)
    assert ek == b(t["ek"])
    assert dk == b(t["dk"])


@pytest.mark.parametrize("p,t", _cases("encap_decap.json", "encapsulation"))
def test_encapsulation(p, t):
    key, c = encaps_internal(b(t["ek"]), b(t["m"]), p)
    assert c == b(t["c"])
    assert key == b(t["k"])


@pytest.mark.parametrize("p,t", _cases("encap_decap.json", "decapsulation"))
def test_decapsulation_including_implicit_rejection(p, t):
    # "modified ciphertext" cases must return the rejection key J(z || c), which NIST also lists
    assert decaps_internal(b(t["dk"]), b(t["c"]), p) == b(t["k"])


@pytest.mark.parametrize("p,t", _cases("encap_decap.json", "encapsulationKeyCheck"))
def test_encapsulation_key_check(p, t):
    assert check_encapsulation_key(b(t["ek"]), p) is t["testPassed"]


@pytest.mark.parametrize("p,t", _cases("encap_decap.json", "decapsulationKeyCheck"))
def test_decapsulation_key_check(p, t):
    assert check_decapsulation_key(b(t["dk"]), p) is t["testPassed"]

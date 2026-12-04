import random

import pytest

from pqlab.mlkem import ML_KEM_512, ML_KEM_768, ML_KEM_1024, InputCheckError, decaps, encaps, keygen
from pqlab.mlkem.encoding import byte_decode, byte_encode, compress, decompress
from pqlab.mlkem.ntt import multiply_ntts, ntt, ntt_inv, schoolbook_multiply
from pqlab.mlkem.params import Q
from pqlab.mlkem.sampling import sample_ntt, sample_poly_cbd

rng = random.Random(203)


def rand_poly(bound: int = Q) -> list[int]:
    return [rng.randrange(bound) for _ in range(256)]


def test_ntt_round_trip():
    f = rand_poly()
    assert ntt_inv(ntt(f)) == f


def test_ntt_multiplication_matches_schoolbook_negacyclic_product():
    f, g = rand_poly(), rand_poly()
    assert ntt_inv(multiply_ntts(ntt(f), ntt(g))) == schoolbook_multiply(f, g)


def test_x_to_the_256_is_minus_one():
    x = [0] * 256
    x[1] = 1
    x255 = [0] * 256
    x255[255] = 1
    assert schoolbook_multiply(x, x255) == [Q - 1] + [0] * 255


@pytest.mark.parametrize("d", [1, 4, 5, 10, 11, 12])
def test_byte_encode_round_trip(d):
    f = rand_poly(min(1 << d, Q))
    assert byte_decode(byte_encode(f, d), d) == f
    assert len(byte_encode(f, d)) == 32 * d


@pytest.mark.parametrize("d", [1, 4, 5, 10, 11])
def test_compression_error_is_bounded(d):
    # FIPS 203 eq. (4.9): |Decompress(Compress(x)) - x| mod+- q <= round(q / 2^(d+1))
    bound = round(Q / (1 << (d + 1)))
    xs = list(range(Q))
    back = decompress(compress(xs, d), d)
    worst = max(min((y - x) % Q, (x - y) % Q) for x, y in zip(xs, back, strict=True))
    assert worst <= bound


def test_sample_ntt_is_deterministic_and_reduced():
    a = sample_ntt(bytes(32) + b"\x00\x01")
    assert a == sample_ntt(bytes(32) + b"\x00\x01")
    assert a != sample_ntt(bytes(32) + b"\x01\x00")
    assert all(0 <= x < Q for x in a)


@pytest.mark.parametrize("eta", [2, 3])
def test_cbd_range_and_mean(eta):
    coeffs = []
    for i in range(40):
        poly = sample_poly_cbd(bytes([i]) * 64 * eta if i == 0 else rng.randbytes(64 * eta), eta)
        coeffs += [x if x <= eta else x - Q for x in poly]
    assert min(coeffs) >= -eta and max(coeffs) <= eta
    mean = sum(coeffs) / len(coeffs)
    var = sum(c * c for c in coeffs) / len(coeffs) - mean**2
    assert abs(mean) < 0.05
    assert abs(var - eta / 2) < 0.1


@pytest.mark.parametrize("p", [ML_KEM_512, ML_KEM_768, ML_KEM_1024])
def test_random_round_trip_and_sizes(p):
    ek, dk = keygen(p)
    key, c = encaps(ek, p)
    assert (len(ek), len(dk), len(c), len(key)) == (p.ek_bytes, p.dk_bytes, p.ct_bytes, 32)
    assert decaps(dk, c, p) == key


def test_tampered_ciphertext_gives_an_unrelated_key_not_an_error():
    p = ML_KEM_768
    ek, dk = keygen(p)
    key, c = encaps(ek, p)
    bad = bytearray(c)
    bad[0] ^= 1
    rejected = decaps(dk, bytes(bad), p)
    assert rejected != key and len(rejected) == 32
    assert decaps(dk, bytes(bad), p) == rejected  # deterministic J(z || c)


def test_input_checks_raise():
    p = ML_KEM_512
    ek, dk = keygen(p)
    with pytest.raises(InputCheckError):
        encaps(ek[:-1], p)
    unreduced = b"\xff\xff" + ek[2:]  # first coefficient becomes 4095 >= q
    with pytest.raises(InputCheckError):
        encaps(unreduced, p)
    _, c = encaps(ek, p)
    with pytest.raises(InputCheckError):
        decaps(dk, c[:-1], p)
    broken = bytearray(dk)
    broken[-40] ^= 1  # inside the stored H(ek)
    with pytest.raises(InputCheckError):
        decaps(bytes(broken), c, p)

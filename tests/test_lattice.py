import numpy as np
import pytest

from pqlab.lattice.estimate import delta_bkz, lll_threshold, mlkem_estimates, primal_usvp
from pqlab.lattice.lll import gram_schmidt, is_lll_reduced, lll, root_hermite_factor
from pqlab.lattice.lwe import centred, embedding_basis, generate, primal_attack


def _log_volume(b):
    _, norms = gram_schmidt(np.asarray(b))
    return 0.5 * np.sum(np.log(norms))


def test_lll_output_is_reduced_and_spans_the_same_lattice():
    rng = np.random.default_rng(3)
    b = rng.integers(-50, 50, size=(15, 15))
    r = lll(b)
    assert is_lll_reduced(r)
    assert _log_volume(r) == pytest.approx(_log_volume(b), rel=1e-9)
    # every reduced vector is an integer combination of the original rows
    coeffs = np.linalg.solve(b.T.astype(float), r.T.astype(float))
    assert np.allclose(coeffs, np.round(coeffs), atol=1e-6)


def test_lll_finds_the_classic_short_vector():
    # textbook 3-dimensional example: the reduced basis has much shorter vectors
    b = [[1, 1, 1], [-1, 0, 2], [3, 5, 6]]
    r = lll(b)
    assert max(np.linalg.norm(v) for v in r) < np.linalg.norm([3, 5, 6])
    assert is_lll_reduced(r)


def test_embedding_contains_the_planted_vector():
    inst = generate(6, 6, seed=1)
    basis = embedding_basis(inst)
    target = np.concatenate([inst.s, -inst.e, [-1]])
    coeffs = np.linalg.solve(basis.T.astype(float), target.astype(float))
    assert np.allclose(coeffs, np.round(coeffs), atol=1e-6)


@pytest.mark.parametrize("n", [10, 24])
def test_small_lwe_is_broken(n):
    inst = generate(n, n, seed=n)
    s = primal_attack(inst)
    assert s is not None and np.array_equal(s, inst.s)
    assert np.max(np.abs(centred(inst.b - inst.a @ s, inst.q))) <= 2


def test_root_hermite_factor_of_identity_is_one():
    assert root_hermite_factor(np.eye(10, dtype=np.int64)) == pytest.approx(1.0)


def test_bkz_quality_improves_with_block_size():
    assert delta_bkz(50) > delta_bkz(100) > delta_bkz(400) > 1


def test_mlkem_estimates_match_the_published_core_svp_within_two_bits():
    # CRYSTALS-Kyber round 3 spec, Table 4 (primal attack): 118 / 183 / 256 classical bits
    published = {"ML-KEM-512": 118, "ML-KEM-768": 183, "ML-KEM-1024": 256}
    for name, est in mlkem_estimates().items():
        assert abs(est.classical_bits - published[name]) <= 2


def test_estimates_grow_with_dimension():
    small, large = primal_usvp(256, 3329, 1.0), primal_usvp(512, 3329, 1.0)
    assert large.beta > small.beta


def test_lll_threshold_is_in_the_range_seen_experimentally():
    assert 70 <= lll_threshold(3329, 1.0) <= 100

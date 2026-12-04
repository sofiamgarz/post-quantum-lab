import numpy as np
import pytest

from pqlab.quantum.shor import (
    controlled,
    factors_from_order,
    ideal_phase_distribution,
    multiplication_permutation,
    order_from_phase,
    random_guess_baseline,
)


def test_multiplication_is_a_permutation_that_maps_1_to_a():
    u = multiplication_permutation(7, 15, 4)
    assert np.allclose(u @ u.T, np.eye(16))
    e1 = np.zeros(16)
    e1[1] = 1
    assert np.argmax(u @ e1) == 7


def test_controlled_acts_only_when_control_is_one():
    u = multiplication_permutation(2, 15, 4)
    cu = controlled(u)
    # index = 2 * y + control
    assert np.argmax(cu[:, 2 * 1 + 0]) == 2 * 1 + 0
    assert np.argmax(cu[:, 2 * 1 + 1]) == 2 * 2 + 1


def test_continued_fractions_recover_the_order():
    # 7 has order 4 mod 15; peaks at k = 64, 128, 192 out of 256
    assert order_from_phase(64, 8, 7, 15) == 4
    assert order_from_phase(192, 8, 7, 15) == 4
    assert order_from_phase(128, 8, 7, 15) == 4  # s/r = 2/4 reduced to 1/2, fixed by multiples
    assert order_from_phase(0, 8, 7, 15) is None


def test_factor_extraction_and_the_unlucky_case():
    assert factors_from_order(7, 4, 15) == (3, 5)
    assert factors_from_order(2, 6, 21) == (7, 3)
    assert factors_from_order(5, 6, 21) is None  # 5^3 = -1 mod 21


def test_ideal_distribution_has_r_equal_peaks():
    p = ideal_phase_distribution(7, 15, 8)
    assert np.isclose(p.sum(), 1)
    assert set(np.flatnonzero(p > 1e-9)) == {0, 64, 128, 192}


def test_random_guess_baseline_is_far_from_zero_for_15():
    assert random_guess_baseline(7, 15, 8) == pytest.approx(0.246, abs=0.001)


qiskit = pytest.importorskip("qiskit_aer")


@pytest.mark.parametrize("modulus,a,expected", [(15, 7, {3, 5}), (21, 2, {3, 7})])
def test_simulated_shor_factors(modulus, a, expected):
    from pqlab.quantum.shor import run_shor

    run = run_shor(modulus, a, shots=1024)
    assert set(run.factors) == expected
    assert run.success_rate > 0.6

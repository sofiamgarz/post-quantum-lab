"""Shor's algorithm for small N, simulated with Qiskit Aer.

Factoring N reduces to finding the order r of a random a mod N, the smallest
r > 0 with a^r = 1 (mod N). If r is even and a^(r/2) != -1 (mod N), then
gcd(a^(r/2) - 1, N) is a non-trivial factor. Classically, finding r takes
exponential time in the number of digits; Shor's insight is that the map
x -> a^x mod N is periodic, and quantum phase estimation reads off the period.

Circuit (t counting qubits, w = bit length of N work qubits):

    counting: H^t  --*----------*-----------  ...  -- QFT^-1 -- measure
    work:     |1>  --U^(2^0)----U^(2^1)-----  ...
                    where U|y> = |a y mod N>

The eigenvalues of U are e^(2 pi i s / r), so the measured integer k
satisfies k / 2^t ~ s / r for a random s; continued fractions recover r.

Honest caveat: each U^(2^j) here is written as an explicit permutation
matrix of size 2^w. That needs only classical modular arithmetic (no
knowledge of r), but its size is exponential in w, so this does not scale.
A scalable implementation builds U from reversible adders, e.g.
Beauregard's 2n + 3 qubit circuit. The physics (phase estimation +
continued fractions) is the same.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np


def multiplication_permutation(a: int, modulus: int, work_qubits: int) -> np.ndarray:
    """Unitary for |y> -> |a y mod N> on y < N (identity on unused basis states)."""
    dim = 2**work_qubits
    u = np.zeros((dim, dim))
    for y in range(dim):
        u[(a * y) % modulus if y < modulus else y, y] = 1
    return u


def controlled(u: np.ndarray) -> np.ndarray:
    """Controlled-U with the control as the least significant qubit (Qiskit's ordering)."""
    dim = u.shape[0]
    cu = np.zeros((2 * dim, 2 * dim))
    for col in range(2 * dim):
        y, ctrl = divmod(col, 2)
        if ctrl:
            row = int(np.argmax(u[:, y]))
            cu[2 * row + 1, col] = 1
        else:
            cu[col, col] = 1
    return cu


def order_finding_circuit(a: int, modulus: int, counting_qubits: int | None = None):
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import QFTGate, UnitaryGate

    w = modulus.bit_length()
    t = counting_qubits or 2 * w
    qc = QuantumCircuit(t + w, t, name=f"order({a} mod {modulus})")
    qc.h(range(t))
    qc.x(t)  # work register starts in |1>
    for j in range(t):
        power = pow(a, 2**j, modulus)
        gate = UnitaryGate(
            controlled(multiplication_permutation(power, modulus, w)), label=f"x{power}"
        )
        qc.append(gate, [j, *range(t, t + w)])
    qc.append(QFTGate(t).inverse(), range(t))
    qc.measure(range(t), range(t))
    return qc


def order_from_phase(k: int, counting_qubits: int, a: int, modulus: int) -> int | None:
    """Continued fractions: the best s/r with r < N approximating k / 2^t, then check a^r = 1."""
    if k == 0:
        return None
    r = Fraction(k, 2**counting_qubits).limit_denominator(modulus).denominator
    for multiple in range(1, 4):  # s and r may share a factor; small multiples fix that
        if pow(a, r * multiple, modulus) == 1:
            return r * multiple
    return None


def factors_from_order(a: int, r: int, modulus: int) -> tuple[int, int] | None:
    if r % 2:
        return None
    half = pow(a, r // 2, modulus)
    if half == modulus - 1:
        return None
    p = math.gcd(half - 1, modulus)
    if 1 < p < modulus:
        return p, modulus // p
    return None


@dataclass
class ShorRun:
    modulus: int
    a: int
    counting_qubits: int
    shots: int
    counts: dict[int, int]
    orders: dict[int, int | None] = field(default_factory=dict)
    factors: tuple[int, int] | None = None

    @property
    def true_order(self) -> int:
        return next(r for r in range(1, self.modulus) if pow(self.a, r, self.modulus) == 1)

    @property
    def success_rate(self) -> float:
        """Fraction of shots whose measured phase alone leads to a non-trivial factor."""
        good = sum(
            c
            for k, c in self.counts.items()
            if (r := self.orders.get(k)) and factors_from_order(self.a, r, self.modulus)
        )
        return good / self.shots


def run_shor(
    modulus: int,
    a: int,
    shots: int = 2048,
    seed: int = 7,
    noise_model=None,
    counting_qubits: int | None = None,
) -> ShorRun:
    from qiskit import transpile
    from qiskit_aer import AerSimulator

    if math.gcd(a, modulus) != 1:
        raise ValueError("a shares a factor with N already; no quantum step needed")
    qc = order_finding_circuit(a, modulus, counting_qubits)
    t = qc.num_clbits
    sim = AerSimulator(seed_simulator=seed, noise_model=noise_model)
    if noise_model is not None:
        qc = transpile(qc, basis_gates=["cx", "u"], optimization_level=1, seed_transpiler=seed)
    else:
        qc = transpile(qc, sim)
    raw = sim.run(qc, shots=shots).result().get_counts()
    counts = {int(bits, 2): c for bits, c in raw.items()}
    run = ShorRun(modulus, a, t, shots, counts)
    run.orders = {k: order_from_phase(k, t, a, modulus) for k in counts}
    for k, _ in sorted(counts.items(), key=lambda kv: -kv[1]):
        r = run.orders[k]
        if r and (f := factors_from_order(a, r, modulus)):
            run.factors = f
            break
    return run


def random_guess_baseline(a: int, modulus: int, counting_qubits: int) -> float:
    """Success rate if the counting register returned uniformly random bits.

    For tiny N this is far from zero (about 25% for N = 15), which is why "we
    factored 15" is weak evidence on its own: a broken circuit can look like
    it works. Noise results must be compared against this line.
    """
    size = 2**counting_qubits
    good = sum(
        1
        for k in range(size)
        if (r := order_from_phase(k, counting_qubits, a, modulus))
        and factors_from_order(a, r, modulus)
    )
    return good / size


def depolarizing_model(p2: float):
    """Two-qubit depolarizing error p2 on every CX, p2 / 10 on single-qubit gates."""
    from qiskit_aer.noise import NoiseModel, depolarizing_error

    model = NoiseModel()
    model.add_all_qubit_quantum_error(depolarizing_error(p2, 2), ["cx"])
    model.add_all_qubit_quantum_error(depolarizing_error(p2 / 10, 1), ["u"])
    return model


def noise_sweep(modulus: int, a: int, error_rates: list[float], shots: int = 2000) -> list[dict]:
    rows = []
    for p in error_rates:
        run = run_shor(modulus, a, shots=shots, noise_model=depolarizing_model(p) if p else None)
        rows.append({"N": modulus, "a": a, "p_cx": p, "success": run.success_rate})
    return rows


def ideal_phase_distribution(a: int, modulus: int, counting_qubits: int) -> np.ndarray:
    """Exact probabilities of each counting-register outcome (no circuit needed).

    With order r, P(k) = (1/r) sum_s |(1/2^t) sum_x exp(2 pi i x (s/r - k/2^t))|^2.
    """
    r = next(r for r in range(1, modulus) if pow(a, r, modulus) == 1)
    size = 2**counting_qubits
    x = np.arange(size)
    probs = np.zeros(size)
    for s in range(r):
        amp = np.fft.fft(np.exp(2j * np.pi * x * s / r)) / size
        probs += np.abs(amp) ** 2 / r
    return probs

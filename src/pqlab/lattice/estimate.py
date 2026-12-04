"""How hard is the primal attack at real sizes? The "core-SVP" methodology.

LLL behaves like BKZ with block size 2. BKZ-beta spends most of its time
solving exact shortest-vector problems in dimension beta, and the best known
sieving algorithms do that in about 2^(0.292 beta) classical operations or
2^(0.265 beta) with Grover-style quantum speed-ups. "Core-SVP" hardness counts
just one such call: a deliberately conservative under-estimate used by the
Kyber/ML-KEM designers.

The attack succeeds once BKZ-beta can see the planted short vector
(Alkim, Ducas, Poppelmann, Schwabe 2016, "New Hope"):

    sigma * sqrt(beta)  <=  delta(beta)^(2 beta - d - 1) * q^(m / d)

where d = n + m + 1 is the embedding dimension, sigma the standard deviation
of the secret and error coefficients, and delta(beta) the root Hermite factor
BKZ-beta reaches (Chen 2013):

    delta(beta) = ((pi beta)^(1/beta) * beta / (2 pi e))^(1 / (2 (beta - 1)))

The attacker also chooses how many samples m to use; fewer samples give a
smaller lattice but a weaker gap, so we minimise beta over m.

This is a simplified model: it ignores the extra noise from ciphertext
compression and the refinements in the lattice-estimator (dual attacks, hybrid
attacks, probabilistic success). It reproduces the order of magnitude, not the
exact published figures.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

CLASSICAL_EXPONENT = 0.292  # Becker, Ducas, Gama, Laarhoven 2016 sieve
QUANTUM_EXPONENT = 0.265  # Laarhoven 2015 quantum sieve


def delta_bkz(beta: int) -> float:
    return ((math.pi * beta) ** (1 / beta) * beta / (2 * math.pi * math.e)) ** (
        1 / (2 * (beta - 1))
    )


def usvp_succeeds(n: int, m: int, q: int, sigma: float, beta: int) -> bool:
    d = n + m + 1
    lhs = math.log(sigma) + 0.5 * math.log(beta)
    rhs = (2 * beta - d - 1) * math.log(delta_bkz(beta)) + (m / d) * math.log(q)
    return lhs <= rhs


@dataclass(frozen=True)
class Estimate:
    beta: int
    m: int
    d: int

    @property
    def classical_bits(self) -> float:
        return CLASSICAL_EXPONENT * self.beta

    @property
    def quantum_bits(self) -> float:
        return QUANTUM_EXPONENT * self.beta


def primal_usvp(n: int, q: int, sigma: float, max_m: int | None = None, step: int = 8) -> Estimate:
    """Smallest block size beta (over sample counts m) for which the primal attack works."""
    max_m = max_m or n
    best: Estimate | None = None
    for m in range(step, max_m + 1, step):
        lo, hi = 40, n + m + 1
        if not usvp_succeeds(n, m, q, sigma, hi):
            continue
        while lo < hi:  # success is monotone in beta: binary search
            mid = (lo + hi) // 2
            if usvp_succeeds(n, m, q, sigma, mid):
                hi = mid
            else:
                lo = mid + 1
        if best is None or lo < best.beta:
            best = Estimate(beta=lo, m=m, d=n + m + 1)
    if best is None:
        raise ValueError("attack never succeeds within the dimension")
    return best


def lll_threshold(q: int, sigma: float, delta: float = 1.0219, n_max: int = 400) -> int:
    """Largest n (with m = n samples) that LLL, modelled as delta^d reduction, should still break.

    Same inequality as above with the LLL root Hermite factor in place of delta(beta)
    and beta = 2. A heuristic for the toy experiment, not a theorem.
    """
    last = 0
    for n in range(2, n_max):
        d = 2 * n + 1
        lhs = math.log(sigma) + 0.5 * math.log(2)
        rhs = (4 - d - 1) * math.log(delta) + (n / d) * math.log(q)
        if lhs <= rhs:
            last = n
    return last


def mlkem_estimates() -> dict[str, Estimate]:
    """Key-recovery estimates: n = 256 k, q = 3329, sigma = sqrt(eta1 / 2), m <= n samples."""
    from ..mlkem.params import PARAMS

    return {
        name: primal_usvp(256 * p.k, 3329, math.sqrt(p.eta1 / 2), max_m=256 * p.k)
        for name, p in PARAMS.items()
    }

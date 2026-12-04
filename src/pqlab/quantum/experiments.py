"""Shor experiments behind the figures: outcome histograms and the effect of gate noise."""

from __future__ import annotations

import csv
from pathlib import Path

from .shor import ideal_phase_distribution, noise_sweep, random_guess_baseline, run_shor

CASES = [(15, 7), (21, 2)]
ERROR_RATES = [0.0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2]


def histograms(out: Path, shots: int = 4096) -> None:
    rows = []
    for modulus, a in CASES:
        run = run_shor(modulus, a, shots=shots)
        ideal = ideal_phase_distribution(a, modulus, run.counting_qubits)
        for k in range(2**run.counting_qubits):
            rows.append(
                {
                    "N": modulus,
                    "a": a,
                    "k": k,
                    "t": run.counting_qubits,
                    "measured": run.counts.get(k, 0) / shots,
                    "ideal": round(ideal[k], 6),
                }
            )
    _write(rows, out)


# Noisy simulation runs every shot separately. N = 21 compiles to about 10,000 CX gates
# on 15 qubits (N = 15: about 540 on 12), so it gets fewer shots.
NOISE_SHOTS = {15: 2000, 21: 300}


def noise(out: Path) -> None:
    rows = []
    for modulus, a in CASES:
        t = 2 * modulus.bit_length()
        baseline = random_guess_baseline(a, modulus, t)
        for p in ERROR_RATES:
            (row,) = noise_sweep(modulus, a, [p], shots=NOISE_SHOTS[modulus])
            shots = NOISE_SHOTS[modulus]
            rows.append({**row, "shots": shots, "random_baseline": round(baseline, 4)})
            print(rows[-1], flush=True)
            _write(rows, out)


def _write(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

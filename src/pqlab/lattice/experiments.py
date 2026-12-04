"""Experiments behind the lattice figures. Results are written to results/*.csv."""

from __future__ import annotations

import csv
import time
from pathlib import Path

import numpy as np

from .lll import lll, root_hermite_factor
from .lwe import embedding_basis, generate, recover_secret


def attack_sweep(
    dims: list[int], trials: int, q: int = 3329, eta: int = 2, out: Path | None = None
) -> list[dict]:
    """Success rate and running time of LLL + embedding against LWE(n, m = n, q, CBD_eta)."""
    rows = []
    for n in dims:
        for t in range(trials):
            inst = generate(n, n, q=q, eta=eta, seed=1000 * n + t)
            start = time.perf_counter()
            reduced = lll(embedding_basis(inst))
            seconds = time.perf_counter() - start
            s = recover_secret(inst, reduced)
            rows.append(
                {
                    "n": n,
                    "trial": t,
                    "eta": eta,
                    "q": q,
                    "success": int(s is not None and np.array_equal(s, inst.s)),
                    "seconds": round(seconds, 3),
                    "first_vector_norm": round(float(np.linalg.norm(reduced[0])), 3),
                    "secret_error_norm": round(
                        float(np.sqrt(np.sum(inst.s**2) + np.sum(inst.e**2) + 1)), 3
                    ),
                }
            )
            print(f"n={n} trial={t} success={rows[-1]['success']} {seconds:.1f}s", flush=True)
            if out:
                write_csv(rows, out)
    return rows


def qary_basis(n: int, q: int, rng: np.random.Generator) -> np.ndarray:
    """Random q-ary lattice {x : x = A^T y mod q}, dimension 2n, volume q^n, no planted vector."""
    a = rng.integers(0, q, size=(n, n))
    basis = np.zeros((2 * n, 2 * n), dtype=np.int64)
    basis[:n, :n] = np.eye(n, dtype=np.int64)
    basis[:n, n:] = a
    basis[n:, n:] = q * np.eye(n, dtype=np.int64)
    return basis


def hermite_sweep(halves: list[int], trials: int, q: int = 3329, out: Path | None = None):
    """Root Hermite factor LLL actually reaches on random q-ary lattices of dimension d = 2n."""
    rng = np.random.default_rng(8)
    rows = []
    for n in halves:
        for t in range(trials):
            reduced = lll(qary_basis(n, q, rng))
            rows.append({"d": 2 * n, "trial": t, "delta0": round(root_hermite_factor(reduced), 5)})
            print(f"d={2 * n} delta0={rows[-1]['delta0']}", flush=True)
    if out:
        write_csv(rows, out)
    return rows


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict]:
    with path.open() as fh:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(fh)]

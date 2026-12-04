"""Every figure in the README, rebuilt from the CSV files in results/ and data/."""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

INK = "#1f2933"
BLUE = "#2f6fdf"
ORANGE = "#e8833a"
GREEN = "#2e9e6b"
RED = "#d64545"
GREY = "#9aa5b1"
PURPLE = "#7b5ea7"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": GREY,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.grid": True,
        "grid.color": "#e4e7eb",
        "grid.linewidth": 0.8,
        "legend.frameon": False,
        "svg.fonttype": "none",
        "figure.dpi": 100,
    }
)


def _rows(path: Path) -> list[dict]:
    with path.open() as fh:
        return list(csv.DictReader(fh))


def _save(fig, out: Path, name: str) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}.svg"
    fig.tight_layout()
    fig.savefig(path, format="svg", metadata={"Date": None})
    plt.close(fig)
    return path


# --- ML-KEM ---------------------------------------------------------------------------------


def mlkem_noise(out: Path, trials: int = 40) -> Path:
    from .mlkem.analysis import FIPS_FAILURE_LOG2, noise_samples

    fig, ax = plt.subplots(figsize=(8, 4.6))
    bins = np.arange(-850, 851, 10)
    for name, colour in zip(FIPS_FAILURE_LOG2, (BLUE, ORANGE, GREEN), strict=True):
        x = noise_samples(name, trials, seed=name.encode()[:16].ljust(16, b"\0"))
        ax.hist(
            x,
            bins=bins,
            histtype="step",
            lw=1.8,
            color=colour,
            density=True,
            label=f"{name}: sd {x.std():.0f}, max |noise| {abs(x).max()}, "
            f"FIPS failure rate 2^{FIPS_FAILURE_LOG2[name]}",
        )
    for side in (-1, 1):
        ax.axvline(side * 3329 / 4, color=RED, ls="--", lw=1.2)
    ax.text(
        3329 / 4 - 10,
        ax.get_ylim()[1] * 0.5,
        "decryption fails\nbeyond q/4 = 832",
        ha="right",
        color=RED,
        fontsize=9,
    )
    ax.set(
        xlabel="noise coefficient in w = v - sᵀu - (q/2)·m",
        ylabel="density",
        title="ML-KEM decrypts correctly because the noise stays far below q/4",
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), fontsize=8.5)
    return _save(fig, out, "mlkem_noise")


def benchmark(results: Path, out: Path) -> Path:
    rows = _rows(results / "benchmark.csv")
    ossl = [r for r in rows if r["implementation"] == "OpenSSL"]
    names = [
        r["algorithm"].replace("ECP-256", "P-256").replace("rsa2048", "RSA-2048") for r in ossl
    ]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2))
    y = np.arange(len(names))
    for off, key, colour, label in (
        (-0.2, "encaps_per_s", BLUE, "encapsulate (client)"),
        (0.2, "decaps_per_s", ORANGE, "decapsulate (server)"),
    ):
        a1.barh(y + off, [float(r[key]) for r in ossl], 0.4, color=colour, label=label)
    a1.set_xscale("log")
    a1.set_xlim(10, 2e5)
    a1.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    a1.set(
        yticks=y,
        yticklabels=names,
        xlabel="operations per second (log scale)",
        title="Speed: ML-KEM is as fast as elliptic curves",
    )
    a1.invert_yaxis()
    a1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=8.5)
    a2.barh(
        y - 0.2, [int(r["public_key_bytes"]) for r in ossl], 0.4, color=PURPLE, label="public key"
    )
    a2.barh(
        y + 0.2,
        [int(r["ciphertext_bytes"]) for r in ossl],
        0.4,
        color=GREY,
        label="ciphertext / reply",
    )
    a2.set(
        yticks=y,
        yticklabels=names,
        xlabel="bytes on the wire",
        title="Size: an ML-KEM-768 key is 37x an X25519 key",
    )
    a2.invert_yaxis()
    a2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=8.5)
    return _save(fig, out, "benchmark")


# --- lattices -------------------------------------------------------------------------------


def lll_attack(results: Path, out: Path) -> Path:
    from .lattice.estimate import lll_threshold

    by_n: dict[int, list[dict]] = defaultdict(list)
    for r in _rows(results / "lll_attack.csv"):
        by_n[int(r["n"])].append(r)
    ns = sorted(by_n)
    rate = [np.mean([int(r["success"]) for r in by_n[n]]) for n in ns]
    secs = [np.mean([float(r["seconds"]) for r in by_n[n]]) for n in ns]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.plot(ns, rate, "o-", color=BLUE, lw=2, label="secret recovered (share of trials)")
    ax.set(
        xlabel="LWE dimension n  (m = n samples, q = 3329, ML-KEM-style noise η = 2)",
        ylabel="success rate",
        ylim=(-0.05, 1.05),
        title="LLL breaks toy LWE up to n ≈ 75, then hits a wall",
    )
    thr = lll_threshold(3329, 1.0)
    ax.axvline(thr, color=RED, ls="--", lw=1.2)
    ax.text(thr + 1, 0.55, f"predicted limit\n(n ≈ {thr})", color=RED, fontsize=9)
    ax2 = ax.twinx()
    ax2.plot(ns, secs, "s:", color=ORANGE, label="seconds per attack")
    ax2.set_ylabel("seconds (pure Python)", color=ORANGE)
    ax2.grid(False)
    ax2.spines["right"].set_visible(True)
    lines = ax.get_legend_handles_labels()
    lines2 = ax2.get_legend_handles_labels()
    ax.legend(lines[0] + lines2[0], lines[1] + lines2[1], loc="lower left", fontsize=8.5)
    ax.text(
        ns[-1],
        0.08,
        "ML-KEM-512 is n = 512\nML-KEM-768 is n = 768",
        ha="right",
        fontsize=9,
        color=INK,
    )
    return _save(fig, out, "lll_attack")


def lll_hermite(results: Path, out: Path) -> Path:
    rows = _rows(results / "lll_hermite.csv")
    d = np.array([int(r["d"]) for r in rows])
    delta = np.array([float(r["delta0"]) for r in rows])
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.scatter(d, delta, color=BLUE, zorder=3, label="this LLL on random q-ary lattices")
    ax.axhline(1.0219, color=RED, ls="--", label="Gama & Nguyen 2008 average: 1.0219")
    ax.axhline(
        math.sqrt(4 / 3) ** 0.5,
        color=GREY,
        ls=":",
        label="worst-case guarantee: (4/3)^(1/4) ≈ 1.0746",
    )
    ax.set(
        xlabel="lattice dimension d",
        ylabel="root Hermite factor δ₀",
        title="LLL in practice is far better than its worst-case bound",
        ylim=(1.0, 1.085),
    )
    ax.legend(fontsize=8.5, loc="upper right")
    return _save(fig, out, "lll_hermite")


def core_svp(out: Path) -> Path:
    from .lattice.estimate import mlkem_estimates, primal_usvp

    ns = list(range(160, 1100, 32))
    bits = [primal_usvp(n, 3329, 1.0, step=16).classical_bits for n in ns]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.plot(ns, bits, color=BLUE, lw=2, label="this estimator (primal uSVP, σ = 1)")
    published = {"ML-KEM-512": 118, "ML-KEM-768": 183, "ML-KEM-1024": 256}
    for (name, est), colour in zip(mlkem_estimates().items(), (ORANGE, GREEN, PURPLE), strict=True):
        n = {"ML-KEM-512": 512, "ML-KEM-768": 768, "ML-KEM-1024": 1024}[name]
        ax.scatter([n], [est.classical_bits], color=colour, s=60, zorder=3)
        ax.scatter([n], [published[name]], marker="x", color=INK, s=50, zorder=4)
        ax.annotate(
            f"{name}\nβ = {est.beta}: 2^{est.classical_bits:.0f} (spec: 2^{published[name]})",
            (n, est.classical_bits),
            textcoords="offset points",
            xytext=(-115, 12),
            fontsize=8.5,
        )
    ax.set(
        xlabel="LWE dimension n = 256·k",
        ylabel="log₂ classical cost (core-SVP)",
        ylim=(0, 310),
        title="Lattice attack cost: estimator vs the Kyber specification (×)",
    )
    ax.legend(loc="upper left", fontsize=8.5)
    return _save(fig, out, "core_svp")


# --- quantum --------------------------------------------------------------------------------


def shor_histograms(results: Path, out: Path) -> Path:
    rows = _rows(results / "shor_histograms.csv")
    cases = sorted({(int(r["N"]), int(r["a"])) for r in rows})
    fig, axes = plt.subplots(1, len(cases), figsize=(11, 3.6))
    for ax, (modulus, a) in zip(np.atleast_1d(axes), cases, strict=True):
        sub = [r for r in rows if int(r["N"]) == modulus and int(r["a"]) == a]
        t = int(sub[0]["t"])
        phase = np.array([int(r["k"]) for r in sub]) / 2**t
        ax.bar(
            phase,
            [float(r["measured"]) for r in sub],
            width=1.5 / 2**t,
            color=BLUE,
            label="simulated (4096 shots)",
        )
        ax.plot(phase, [float(r["ideal"]) for r in sub], color=ORANGE, lw=1, label="exact theory")
        r_true = next(r for r in range(1, modulus) if pow(a, r, modulus) == 1)
        ax.set(
            xlabel=f"measured phase k / 2^{t}",
            ylabel="probability",
            title=f"N = {modulus}, a = {a}: peaks at s/{r_true}, so the order is r = {r_true}",
        )
        ax.set_xticks([s / r_true for s in range(r_true)] + [1])
        ax.set_xticklabels([f"{s}/{r_true}" for s in range(r_true)] + ["1"])
        ax.legend(fontsize=8.5)
    return _save(fig, out, "shor_phases")


def shor_noise(results: Path, out: Path) -> Path:
    rows = _rows(results / "shor_noise.csv")
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for modulus, colour in ((15, BLUE), (21, ORANGE)):
        sub = [r for r in rows if int(r["N"]) == modulus]
        if not sub:
            continue
        p = [max(float(r["p_cx"]), 3e-5) for r in sub]
        ax.plot(
            p,
            [float(r["success"]) for r in sub],
            "o-",
            color=colour,
            lw=2,
            label=f"N = {modulus}, a = {sub[0]['a']}",
        )
        ax.axhline(float(sub[0]["random_baseline"]), color=colour, ls=":", lw=1.2)
        ax.text(
            3.2e-5,
            float(sub[0]["random_baseline"]) + 0.015,
            f"random bits would 'succeed' {float(sub[0]['random_baseline']):.0%} of the time",
            color=colour,
            fontsize=8.5,
        )
    ax.set_xscale("log")
    ax.set(
        xlabel="error per two-qubit gate (leftmost point = noiseless)",
        ylabel="shots that yield a factor",
        ylim=(0, 1),
        title="Without error correction, noise drags Shor down to guessing",
    )
    ax.legend(loc="upper right", fontsize=8.5)
    return _save(fig, out, "shor_noise")


def qubit_estimates(data: Path, out: Path) -> Path:
    rows = [r for r in _rows(data / "qubit_estimates.csv") if r["physical_qubits"]]
    hardware_colour = {
        "surface code": BLUE,
        "surface code (trapped-ion model)": BLUE,
        "qLDPC codes": GREEN,
        "cat qubits": PURPLE,
        "neutral atoms": ORANGE,
        "trapped ions": RED,
    }
    fig, (ax, zoom) = plt.subplots(1, 2, figsize=(12, 4.8), width_ratios=[1.1, 1])
    points = []
    for r in rows:
        x = _publication_date(r)
        y = float(r["physical_qubits"])
        marker = "o" if r["target"] == "RSA-2048" else "^"
        colour = hardware_colour.get(r["hardware"], GREY)
        label = r["authors"].replace(" et al.", "").split(" (")[0]
        if r["physical_bound"] in ("<", "<="):
            label = "≤ " + label
        points.append((x, y, marker, colour, label))
    for axis in (ax, zoom):
        for x, y, marker, colour, _ in points:
            axis.scatter(
                [x],
                [y],
                marker=marker,
                color=colour,
                s=60,
                zorder=3,
                edgecolor="white",
                linewidth=0.6,
            )
        axis.set_yscale("log")
    for x, y, _, _, label in points:
        if x < 2025.9:
            ax.annotate(label, (x, y), textcoords="offset points", xytext=(6, 3), fontsize=8)
    for x, y, marker, _, label in points:
        if x >= 2025.9:  # ECC (triangles) labelled above, RSA (circles) below
            text = label + (" (ECC)" if marker == "^" else " (RSA)")
            above = text == "Webster (RSA)"  # would collide with Cain (RSA)
            zoom.annotate(
                text,
                (x, y),
                textcoords="offset points",
                xytext=(0, 8) if above else (7, 5 if marker == "^" else -12),
                ha="center" if above else "left",
                fontsize=8,
            )
    rsa_sc = sorted(
        (x, y) for x, y, m, c, label in points if label in ("Fowler", "Gidney & Ekera", "Gidney")
    )
    ax.plot([x for x, _ in rsa_sc], [y for _, y in rsa_sc], color=BLUE, lw=1, alpha=0.6, zorder=2)
    ax.set(
        xlabel="date of the estimate (arXiv submission)",
        ylabel="physical qubits (log scale)",
        title="Qubits needed to break RSA-2048 / ECC-256",
        xlim=(2011.5, 2027),
    )
    zoom.set(
        xlabel="2026, by month",
        xlim=(2026.0, 2027.0),
        ylim=(1e4, 2e6),
        title="2026: new codes and hardware cut it to ~20k-1M",
    )
    zoom.set_xticks([2026 + m / 12 for m in range(0, 12, 2)])
    zoom.set_xticklabels(["Jan", "Mar", "May", "Jul", "Sep", "Nov"])
    from matplotlib.lines import Line2D

    handles = [
        Line2D([], [], marker="o", ls="", color=INK, label="RSA-2048"),
        Line2D([], [], marker="^", ls="", color=INK, label="ECC-256"),
    ]
    for name, colour in (
        ("surface code", BLUE),
        ("qLDPC codes", GREEN),
        ("cat qubits", PURPLE),
        ("neutral atoms", ORANGE),
        ("trapped ions", RED),
    ):
        handles.append(Line2D([], [], marker="s", ls="", color=colour, label=name))
    ax.legend(handles=handles, fontsize=8, ncol=2, loc="lower left")
    return _save(fig, out, "qubit_estimates")


def _publication_date(row: dict) -> float:
    """Fractional year from an arXiv id (YYMM.nnnnn); falls back to mid-year."""
    import re

    m = re.search(r"arxiv\.org/abs/(\d{2})(\d{2})\.", row["source"])
    if m:
        return 2000 + int(m.group(1)) + (int(m.group(2)) - 0.5) / 12
    return int(row["year"]) + 0.5


# --- TLS -------------------------------------------------------------------------------------


def tls_adoption(results: Path, out: Path) -> Path:
    from .scanner.tls import read_results, summarise

    scan = read_results(results / "tls_scan.csv")
    table = summarise(scan)
    cats = sorted((c for c in table if c != "All sites"), key=lambda c: table[c]["pq_preferred"])
    cats.append("All sites")
    y = np.arange(len(cats))
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.barh(
        y - 0.2,
        [table[c]["pq_preferred"] for c in cats],
        0.4,
        color=GREEN,
        label="key exchange is post-quantum (X25519MLKEM768)",
    )
    ax.barh(
        y + 0.2,
        [table[c]["pq_cert"] for c in cats],
        0.4,
        color=RED,
        label="certificate is post-quantum (ML-DSA)",
    )
    for i, c in enumerate(cats):
        ax.text(
            table[c]["pq_preferred"] + 0.01,
            i - 0.2,
            f"{table[c]['pq_preferred']:.0%} of {int(table[c]['sites'])}",
            va="center",
            fontsize=8.5,
        )
        ax.text(0.01, i + 0.2, f"{table[c]['pq_cert']:.0%}", va="center", fontsize=8.5, color=RED)
    ax.set(
        yticks=y,
        yticklabels=cats,
        xlim=(0, 1.12),
        xlabel=f"share of reachable sites (scan of {scan[0].scanned_on}, from Madrid)",
        title="Key exchange has gone post-quantum; certificates have not",
    )
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=8.5)
    return _save(fig, out, "tls_adoption")


def build_all(results: Path, data: Path, out: Path) -> list[Path]:
    paths = [mlkem_noise(out), core_svp(out), qubit_estimates(data, out)]
    optional = [
        ("benchmark.csv", lambda: benchmark(results, out)),
        ("lll_attack.csv", lambda: lll_attack(results, out)),
        ("lll_hermite.csv", lambda: lll_hermite(results, out)),
        ("shor_histograms.csv", lambda: shor_histograms(results, out)),
        ("shor_noise.csv", lambda: shor_noise(results, out)),
        ("tls_scan.csv", lambda: tls_adoption(results, out)),
    ]
    for name, make in optional:
        if (results / name).exists():
            paths.append(make())
    return paths

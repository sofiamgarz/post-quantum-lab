"""Command line.

pqlab kem [--params ML-KEM-768]     key generation, encapsulation and decapsulation, with sizes
pqlab attack --n 40                 break a toy LWE instance with LLL
pqlab estimate                      core-SVP estimates for ML-KEM
pqlab shor --N 15 --a 7             factor a small number with simulated Shor
pqlab scan [domains ...]            which sites negotiate X25519MLKEM768
pqlab experiments                   rerun every experiment behind the figures (slow)
pqlab figures                       rebuild docs/figures from results/ and data/
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

ROOT = Path.cwd()


def cmd_kem(args) -> int:
    from .mlkem import PARAMS, decaps, encaps, keygen

    p = PARAMS[args.params]
    t0 = time.perf_counter()
    ek, dk = keygen(p)
    key, c = encaps(ek, p)
    same = decaps(dk, c, p) == key
    ms = (time.perf_counter() - t0) * 1000
    print(f"{p.name}: public key {len(ek)} B, secret key {len(dk)} B, ciphertext {len(c)} B")
    print(f"shared secret {key.hex()}")
    print(f"decapsulation agrees: {same}  ({ms:.0f} ms in pure Python)")
    return 0 if same else 1


def cmd_attack(args) -> int:
    from .lattice.lll import lll
    from .lattice.lwe import embedding_basis, generate, recover_secret

    inst = generate(args.n, args.m or args.n, q=args.q, eta=args.eta, seed=args.seed)
    print(f"LWE: n={inst.n}, m={inst.m}, q={inst.q}, noise CBD(eta={args.eta})")
    t0 = time.perf_counter()
    s = recover_secret(inst, lll(embedding_basis(inst)))
    took = time.perf_counter() - t0
    if s is not None and (s == inst.s).all():
        print(f"secret recovered by LLL in {took:.1f}s: {s.tolist()}")
        return 0
    print(f"LLL did not find the secret ({took:.1f}s): the instance is too large for LLL alone")
    return 1


def cmd_estimate(_args) -> int:
    from .lattice.estimate import mlkem_estimates

    print(f"{'parameter set':<14}{'beta':>6}{'dim':>7}{'classical':>12}{'quantum':>10}")
    for name, e in mlkem_estimates().items():
        print(f"{name:<14}{e.beta:>6}{e.d:>7}{e.classical_bits:>10.1f} b{e.quantum_bits:>8.1f} b")
    return 0


def cmd_shor(args) -> int:
    from .quantum.shor import run_shor

    run = run_shor(args.N, args.a, shots=args.shots)
    top = sorted(run.counts.items(), key=lambda kv: -kv[1])[:8]
    print(f"order of {args.a} mod {args.N}: {run.true_order}")
    for k, c in top:
        r = run.orders.get(k)
        print(f"  k={k:>5}  phase={k / 2**run.counting_qubits:.4f}  shots={c:>5}  order guess={r}")
    print(f"factors: {run.factors}  (share of useful shots: {run.success_rate:.0%})")
    return 0 if run.factors else 1


def cmd_scan(args) -> int:
    from .scanner.tls import load_sites, scan, summarise, write_results

    sites = [(d, "command line") for d in args.domains] or load_sites(args.sites)
    results = scan(sites)
    for r in results:
        mark = "PQ " if r.pq_preferred else "   "
        state = r.group if r.reachable else f"unreachable ({r.error})"
        print(f"{mark}{r.domain:<28}{state:<20}{r.certificate_family}")
    if not args.domains:
        write_results(results, args.out)
        s = summarise(results)["All sites"]
        print(f"\n{s['pq_preferred']:.0%} of {int(s['sites'])} reachable sites use X25519MLKEM768")
    return 0


def cmd_experiments(args) -> int:
    from . import benchmark
    from .lattice.experiments import attack_sweep, hermite_sweep
    from .quantum.experiments import histograms, noise
    from .scanner.tls import load_sites, scan, write_results

    res = args.results
    hermite_sweep([20, 30, 40, 50, 60, 70, 80], 3, out=res / "lll_hermite.csv")
    attack_sweep([20, 40, 60, 70, 76, 82, 88, 94, 100, 110], 4, out=res / "lll_attack.csv")
    histograms(res / "shor_histograms.csv")
    noise(res / "shor_noise.csv")
    benchmark.run(res / "benchmark.csv")
    write_results(scan(load_sites(ROOT / "data" / "sites.csv")), res / "tls_scan.csv")
    return 0


def cmd_figures(args) -> int:
    from .figures import build_all

    for path in build_all(args.results, ROOT / "data", args.out):
        print(f"wrote {path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="pqlab", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="command", required=True)

    k = sub.add_parser("kem", help="run ML-KEM once")
    k.add_argument(
        "--params", default="ML-KEM-768", choices=["ML-KEM-512", "ML-KEM-768", "ML-KEM-1024"]
    )
    k.set_defaults(func=cmd_kem)

    a = sub.add_parser("attack", help="break toy LWE with LLL")
    a.add_argument("--n", type=int, default=40)
    a.add_argument("--m", type=int, default=0, help="samples (default n)")
    a.add_argument("--q", type=int, default=3329)
    a.add_argument("--eta", type=int, default=2)
    a.add_argument("--seed", type=int, default=0)
    a.set_defaults(func=cmd_attack)

    sub.add_parser("estimate", help="core-SVP estimates").set_defaults(func=cmd_estimate)

    s = sub.add_parser("shor", help="simulated Shor's algorithm")
    s.add_argument("--N", type=int, default=15)
    s.add_argument("--a", type=int, default=7)
    s.add_argument("--shots", type=int, default=2048)
    s.set_defaults(func=cmd_shor)

    sc = sub.add_parser("scan", help="post-quantum TLS scan")
    sc.add_argument("domains", nargs="*")
    sc.add_argument("--sites", type=Path, default=ROOT / "data" / "sites.csv")
    sc.add_argument("--out", type=Path, default=ROOT / "results" / "tls_scan.csv")
    sc.set_defaults(func=cmd_scan)

    e = sub.add_parser("experiments", help="rerun every experiment (about 20 minutes)")
    e.add_argument("--results", type=Path, default=ROOT / "results")
    e.set_defaults(func=cmd_experiments)

    f = sub.add_parser("figures", help="rebuild the figures")
    f.add_argument("--results", type=Path, default=ROOT / "results")
    f.add_argument("--out", type=Path, default=ROOT / "docs" / "figures")
    f.set_defaults(func=cmd_figures)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())

# Post-Quantum Lab

**ML-KEM written from the standard, lattice attacks on toy LWE, Shor's algorithm in Qiskit, and a scan of which websites already use post-quantum TLS.**

Four parts, one question: *what does "quantum-safe" actually mean, and how close is the threat?*

| Part | What it does | Validated against |
|---|---|---|
| [1. ML-KEM from scratch](#1-ml-kem-fips-203-from-scratch) | The NIST post-quantum key exchange (FIPS 203), in pure Python: NTT, sampling, compression, K-PKE and the Fujisaki–Okamoto transform | **All 240** official NIST ACVP test vectors, and OpenSSL 3.6 in both directions |
| [2. Breaking toy lattices](#2-breaking-toy-lwe-with-lattice-reduction) | LLL lattice reduction and the primal (embedding) attack on Learning With Errors, plus a hardness estimator | Reproduces the Kyber specification's attack cost to within 1 bit |
| [3. The quantum threat](#3-the-quantum-threat-shors-algorithm) | Shor's algorithm factoring 15 and 21 on a simulated quantum computer, noise experiments, and a sourced dataset of 24 resource estimates from 21 papers for breaking RSA-2048 and ECC-256 | Exact theoretical outcome distribution; every estimate checked against its paper |
| [4. Is the web ready?](#4-is-the-web-ready-a-post-quantum-tls-scanner) | A scanner that checks 107 major websites for the hybrid post-quantum key exchange X25519MLKEM768 and for post-quantum certificates | Live handshakes with OpenSSL 3.6 |

Quantum key distribution (BB84 and friends), the physics-based alternative to post-quantum cryptography, lives in its own repository: **[qkd-lab](https://github.com/sofiamgarz/qkd-lab)**.

```bash
pip install -e '.[quantum,dev]'
pqlab kem                    # one ML-KEM-768 key exchange
pqlab attack --n 40          # break a 40-dimensional LWE instance with LLL
pqlab estimate               # how hard is the same attack against real ML-KEM?
pqlab shor --N 21 --a 2      # factor 21 on a simulated quantum computer
pqlab scan cloudflare.com github.com
```

---

## Contents

- [What actually happened in late 2026](#what-actually-happened-in-late-2026)
- [Background: the two jobs of TLS](#background-the-two-jobs-of-tls)
- [1. ML-KEM (FIPS 203) from scratch](#1-ml-kem-fips-203-from-scratch)
- [2. Breaking toy LWE with lattice reduction](#2-breaking-toy-lwe-with-lattice-reduction)
- [3. The quantum threat: Shor's algorithm](#3-the-quantum-threat-shors-algorithm)
- [4. Is the web ready? A post-quantum TLS scanner](#4-is-the-web-ready-a-post-quantum-tls-scanner)
- [Reproducing everything](#reproducing-everything)
- [Limitations](#limitations)
- [References](#references)

---

## What actually happened in late 2026

In the first days of December 2026, headlines claimed that "AI broke RSA". **As of 4 December 2026, nothing in the public record shows that RSA-2048, elliptic-curve cryptography as deployed, ML-KEM or ML-DSA has been broken.** Several real but separate events got merged into one story:

| Date (2026) | What happened | What it means |
|---|---|---|
| 19 Sep | **RSA-896 factored.** Stephen Weis reported factoring an 896-bit RSA challenge number after an AI model (Anthropic's Claude) ported the CADO-NFS number field sieve to GPUs; the run used up to 2,048 Nvidia H100s for about ten days (about 30 GPU-years). | Engineering, not new mathematics: the same algorithm, run on much more hardware. RSA-2048 is far out of reach of this; 1,024-bit RSA keys should now be considered within reach of large GPU fleets. |
| 25 Nov | **Google: a factoring proof.** Google's AI system Cogentic (built on Gemini 4) proved that factoring can be done unconditionally in time L<sub>N</sub>[1/3, O(1)], the same growth rate as the number field sieve, with a machine-checked proof. | A mathematical milestone, not an attack: the proven constant (about 105) makes the method far slower in practice than the sieve that is used today. |
| 30 Nov | **Anthropic: four lattice papers**, led by *"Galactic quasi-polynomial quantum algorithms for integral and module lattices"*: a **quantum** algorithm for Module-LWE / Module-SIS, the problems behind ML-KEM and ML-DSA. | Its advantage grows when the ring degree grows with the rank fixed. The standards do the opposite: they fix the degree at 256 and add more blocks. Against deployed parameters it is *slower than the best classical attacks*: per CIRG's analysis, even 2<sup>1000</sup> quantum operations fall far short against ML-KEM-512 and ML-DSA-44. The UK NCSC said it "does not represent a threat" to ML-KEM and ML-DSA. It is not about RSA at all. |
| 2 Dec | **US joint statement** (White House ONCD, NSA, CISA): AI companies had "disclosed discoveries that affect the security of some cryptography currently in use", which "do not present an immediate and widespread threat", with a call for faster upgrades. The NSA's examples of what to replace include "elliptic curves other than P-384 or P-521 for ECDH or ECDSA" and EdDSA. | The undisclosed findings appear to concern some elliptic curves. Filippo Valsorda read the exclusions as a sign that 256-bit curves are "likely broken or significantly weaker than we thought"; former NSA cybersecurity director Rob Joyce: "There is no break of RSA. Elliptic curve crypt is still solid. […] This is a strategic call to arms. It is not a tactical emergency." |
| 2 Dec | **Industry statement:** Amazon, Anthropic, Apple, Cloudflare, Google, Microsoft, OpenAI and Oracle endorsed accelerating migration to the NIST post-quantum standards. | Consensus that the *lattice* standards are the way out, not the problem. |
| 1–3 Dec | **Cloudflare, ["Post-quantum cryptography is still safe"](https://blog.cloudflare.com/pq-is-still-safe):** the lattice attacks "would be orders of magnitude slower than with the best known classical (non-quantum) attacks"; Cloudflare nevertheless "accelerated our timeline to be fully post-quantum from 2029 to 2027". | 73% of human traffic to Cloudflare is already post-quantum encrypted. Part 4 of this repo measures the same thing from the outside. |

**How this repo connects to each event.** Part 2 implements the *classical* lattice attack whose cost the Anthropic algorithm is compared against, and reproduces the 2<sup>118</sup>–2<sup>256</sup> figures that make ML-KEM safe. Part 3 shows why factoring by quantum computer is a hardware problem (qubits and error rates), not an algorithm problem, and tracks how the hardware estimate keeps falling. Part 4 checks which websites already protect key exchange against "harvest now, decrypt later".

Related standards: **FIPS 203** (ML-KEM, 2024), **RFC 10024** (hybrid X25519MLKEM768 / SecP256r1MLKEM768 / SecP384r1MLKEM1024 key agreement for TLS 1.3, August 2026) and the final **NIST IR 8547** (October 2026), which deprecates RSA and elliptic-curve cryptography after 2030 and disallows them after 2035.

Sources: [Cloudflare](https://blog.cloudflare.com/pq-is-still-safe) · [PostQuantumSecurity.org analysis](https://postquantumsecurity.org/publications/anthropic_analysis.html) · [NSA/ONCD/CISA joint statement](https://www.nsa.gov/Press-Room/Press-Releases-Statements/Press-Release-View/Article/4662453/joint-statement-from-oncd-nsa-and-cisa-on-recent-advances-in-cryptographic-and/) · [RFC 10024](https://www.ietf.org/rfc/rfc10024.html)

---

## Background: the two jobs of TLS

Every HTTPS connection does two cryptographic jobs, and they face the quantum threat differently:

```mermaid
flowchart LR
    subgraph KE["Job 1: key exchange (confidentiality)"]
        A["Client share<br/>X25519 + ML-KEM-768<br/>1,216 bytes"] --> B["Server reply<br/>1,120 bytes"]
        B --> C["Shared session key"]
    end
    subgraph AU["Job 2: authentication"]
        D["Certificate chain<br/>RSA or ECDSA"] --> E["Handshake signature"]
    end
    C --> F["Encrypted traffic"]
    E --> F
    H["Harvest now, decrypt later:<br/>recorded traffic is exposed<br/>the day a quantum computer exists"] -. threatens .-> KE
    Q["Forgery needs a quantum computer<br/>during the connection itself"] -. threatens .-> AU
```

- **Key exchange is urgent.** An attacker can record encrypted traffic today and decrypt it years later. The fix is a *hybrid*: X25519 and ML-KEM-768 run side by side, and the session key depends on both, so it stays safe unless *both* are broken.
- **Authentication is less urgent but harder.** A forged signature only helps an attacker who has a quantum computer *at connection time*, but changing it means changing certificate authorities, browsers and hardware.

Part 1 builds the ML-KEM half of job 1. Part 4 measures how far the web has got with each job.

---

## 1. ML-KEM (FIPS 203) from scratch

`src/pqlab/mlkem/` implements the standard directly from the FIPS 203 document, algorithm by algorithm, using only Python's `hashlib`.

### The mathematics

**The ring.** Everything happens in R<sub>q</sub> = Z<sub>q</sub>[X]/(X<sup>256</sup> + 1) with q = 3329: polynomials of degree below 256 with coefficients mod 3329, where X<sup>256</sup> wraps round to −1. A *module* element is a vector of k such polynomials; k = 2, 3, 4 gives ML-KEM-512, -768 and -1024.

**Module Learning With Errors.** The public key is

> **t** = **A s** + **e**  (mod q)

where **A** is a uniformly random k × k matrix of polynomials, generated from a 32-byte seed, and **s**, **e** have small coefficients from a centred binomial distribution: the sum of η coin flips minus another η, so values in [−η, η]. Recovering **s** from (**A**, **t**) is the Module-LWE problem. Without **e** it would be linear algebra; with it, it becomes a lattice problem (part 2).

**Encryption** (`kpke.py`) picks a fresh small **y** and sends

> **u** = **A**<sup>T</sup>**y** + **e**<sub>1</sub>,  v = **t**<sup>T</sup>**y** + e<sub>2</sub> + ⌈q/2⌋·m

and decryption computes

> v − **s**<sup>T</sup>**u** = ⌈q/2⌋·m + (**e**<sup>T</sup>**y** − **s**<sup>T</sup>**e**<sub>1</sub> + e<sub>2</sub>)

Every term in brackets is a sum of products of small polynomials, so each coefficient lands near 0 (bit 0) or near q/2 (bit 1), and rounding recovers m. To save bandwidth, **u** and v are *compressed* to 10 or 11 bits and 4 or 5 bits per coefficient. That adds a little more noise, which is why an ML-KEM-768 ciphertext is 1,088 bytes instead of 1,536.

![decryption noise](docs/figures/mlkem_noise.svg)

*Measured noise from real encryptions with this implementation. The standard deviation is 57–79 and the largest value 277, against a failure threshold of 832. FIPS 203 bounds the failure rate at 2<sup>−138.8</sup> to 2<sup>−174.8</sup>.*

**The number-theoretic transform** (`ntt.py`). Multiplying two polynomials naively costs 256² operations. Because 17 is a primitive 256th root of unity mod 3329, the Chinese remainder theorem splits X<sup>256</sup> + 1 into 128 quadratic factors X² − ζ<sup>2·BitRev<sub>7</sub>(i)+1</sup>. The NTT, a 7-layer butterfly network like the FFT, maps a polynomial to its 128 residues, where multiplication is pointwise. Since 3328 = 2<sup>8</sup>·13 has no factor 512, there is no 512th root of unity, so the split stops at degree-1 pairs: that is why ML-KEM's "NTT domain" holds 128 pairs, not 256 values. A test checks the NTT product against a schoolbook negacyclic product.

**From passive to active security** (`kem.py`). K-PKE alone is only secure against eavesdroppers. ML-KEM wraps it in the **Fujisaki–Okamoto transform**:

1. The encryption randomness is derived from the message: (K, r) = G(m ‖ H(ek)).
2. Decapsulation decrypts, **re-encrypts** and compares.
3. A modified ciphertext doesn't produce an error. It produces a pseudorandom key J(z ‖ c), known as *implicit rejection*, so an attacker learns nothing from sending malformed ciphertexts.

### Validation

| Check | Result |
|---|---|
| NIST ACVP key generation vectors (all three parameter sets) | 75 / 75 |
| NIST ACVP encapsulation vectors | 75 / 75 |
| NIST ACVP decapsulation vectors, including modified ciphertexts that must hit implicit rejection | 30 / 30 |
| NIST ACVP encapsulation and decapsulation key checks (FIPS 203 §7.2–7.3) | 60 / 60 |
| Same seed gives the same public key as OpenSSL 3.6 | ✓ all three sets |
| OpenSSL encapsulates → this code decapsulates, and the reverse | ✓ all three sets |

The vectors in `tests/vectors/` are NIST's own files from the [ACVP-Server repository](https://github.com/usnistgov/ACVP-Server).

### Speed and size

![benchmark](docs/figures/benchmark.svg)

*OpenSSL 3.6.5 on an Apple M2 (`results/benchmark.csv`).*

ML-KEM is **not** slow. ML-KEM-768 encapsulates about 45,000 times per second against X25519's 16,000, and decapsulates about 15× faster than RSA-2048 decrypts. The real cost is size: an ML-KEM-768 public key is 1,184 bytes against 32 for X25519. The pure-Python version here runs about 230 encapsulations per second, roughly 200× slower than OpenSSL, which is expected and fine for a teaching implementation.

> **Not for production.** Pure Python cannot be constant time: branch and big-integer timing leak information. Use a vetted library (OpenSSL ≥ 3.5, BoringSSL, liboqs) for anything real.

---

## 2. Breaking toy LWE with lattice reduction

How do we know ML-KEM's parameters are big enough? By attacking smaller versions and measuring where the attack stops working.

### The attack

A **lattice** is all integer combinations of some basis vectors. The same lattice has many bases. Reduction algorithms turn a long, skewed basis into a short, nearly orthogonal one, and short vectors are what attacks need.

**The embedding** (`lwe.py`). Given b = A s + e (mod q) with small s and e, the rows of

```
[ I_n   Aᵀ     0 ]
[ 0     q·I_m  0 ]
[ 0     bᵀ     1 ]
```

generate a lattice that contains the vector (s, −e, −1). That vector is far shorter than anything a random lattice of the same volume would contain. Find the shortest vector and you have the secret.

**LLL** (`lll.py`, Lenstra–Lenstra–Lovász 1982) alternates two steps:
- **Size reduction:** make every Gram–Schmidt coefficient |μ<sub>ij</sub>| ≤ ½.
- **Lovász condition:** swap neighbouring vectors when ‖b\*<sub>k</sub>‖² < (δ − μ²<sub>k,k−1</sub>)‖b\*<sub>k−1</sub>‖².

The basis stays in exact integers. The Gram–Schmidt data is updated incrementally after each swap, at O(d) per swap instead of recomputing it in O(d³).

### Results

![LLL attack](docs/figures/lll_attack.svg)

With ML-KEM's own modulus (q = 3329) and noise (η = 2), plain LLL recovers the secret in every trial up to **n = 70**, once in four trials at n = 76, and never from n = 82 onwards. That is a sharp wall. ML-KEM-512 corresponds to n = 512.

![LLL root Hermite factor](docs/figures/lll_hermite.svg)

*Why the wall is where it is. Reduction quality is measured by the root Hermite factor δ₀ = (‖b₁‖ / vol(L)<sup>1/d</sup>)<sup>1/d</sup>. This implementation reaches δ₀ ≈ 1.016–1.022, matching the 1.0219 that Gama and Nguyen (2008) measured for LLL, and far better than the worst-case bound. Plugging δ₀ = 1.0219 into the success condition below predicts a limit near n ≈ 86; the observed wall at about 76 is in the same range, since the model is asymptotic.*

### Scaling up: what it costs against real ML-KEM

Beating bigger instances needs **BKZ** with block size β, which repeatedly solves exact shortest-vector problems in dimension β. The best sieving algorithms do that in about 2<sup>0.292β</sup> classical or 2<sup>0.265β</sup> quantum operations. The attack succeeds once (Alkim–Ducas–Pöppelmann–Schwabe 2016)

> σ·√β ≤ δ(β)<sup>2β−d−1</sup> · q<sup>m/d</sup>,  with δ(β) = ((πβ)<sup>1/β</sup> · β / 2πe)<sup>1/(2(β−1))</sup>

`estimate.py` finds the smallest such β over all sample counts m:

| | β (this repo) | β (Kyber spec) | classical bits (this repo / spec) | quantum bits (this repo / spec) |
|---|---|---|---|---|
| ML-KEM-512 | 406 | 406 | 118.6 / 118 | 107.6 / 107 |
| ML-KEM-768 | 624 | 626 | 182.2 / 183 | 165.4 / 166 |
| ML-KEM-1024 | 874 | 878 | 255.2 / 256 | 231.6 / 232 |

![core-SVP estimates](docs/figures/core_svp.svg)

*Spec values: CRYSTALS-Kyber Round 3 specification, Table 4, primal attack. This simplified model ignores compression noise and the refinements of the full lattice-estimator, yet it lands within one bit.*

**Link to the news.** Anthropic's November papers describe a *quantum* algorithm whose advantage appears only when the ring degree (256 here) grows. ML-KEM grows the module rank k instead, and for those parameters the new algorithm is slower than the classical BKZ attack estimated above, which is why it does not threaten ML-KEM.

---

## 3. The quantum threat: Shor's algorithm

`src/pqlab/quantum/shor.py` factors 15 and 21 on Qiskit Aer, a simulator of a quantum computer.

### How it works

Factoring N reduces to finding the **order** r of a random a mod N, the smallest r with a<sup>r</sup> ≡ 1 (mod N). If r is even and a<sup>r/2</sup> ≢ −1, then gcd(a<sup>r/2</sup> − 1, N) is a factor. The quantum part is **phase estimation**:

1. A counting register of t = 2·⌈log₂N⌉ qubits is put in uniform superposition.
2. Each counting qubit j controls U<sup>2<sup>j</sup></sup>, where U|y⟩ = |a·y mod N⟩.
3. U's eigenvalues are e<sup>2πi·s/r</sup>, so the inverse quantum Fourier transform concentrates the counting register on k ≈ 2<sup>t</sup>·s/r.
4. Continued fractions turn k/2<sup>t</sup> into s/r and therefore r.

![Shor phase histograms](docs/figures/shor_phases.svg)

*4,096 simulated shots against the exact theoretical distribution. For N = 15, a = 7 the order is 4, and the peaks sit exactly at 0, ¼, ½, ¾. For N = 21, a = 2 the order is 6.*

| N | a | order r | factors | shots that give a factor |
|---|---|---|---|---|
| 15 | 7 | 4 | 3 × 5 | 75% |
| 21 | 2 | 6 | 3 × 7 | 81% |
| 21 | 5 | 6 | none: 5³ ≡ −1 (mod 21), the textbook "unlucky a" | 0% |

### Being honest about "we factored 15"

- **The modular multiplier is a lookup table.** Here each U<sup>2<sup>j</sup></sup> is an explicit permutation matrix. Building it needs only classical arithmetic and no knowledge of r, but its size is 2<sup>n</sup>, so it does not scale. Real implementations build U from reversible adders, as in Beauregard's 2n + 3 qubit circuit. Smolin, Smith and Vargo (2013) showed that, with enough precompilation, any product of two primes can be "factored" with two qubits. Published small-number factoring demos therefore prove little on their own.
- **Random bits look like success.** For N = 15, a counting register returning pure noise still leads to a factor 24.6% of the time; for N = 21, 36.6%. Any claim has to beat that baseline.
- **Noise destroys it fast.** Compiled to CNOT and single-qubit gates, the N = 15 circuit has 540 CNOTs and the N = 21 one 10,145. With depolarizing noise on every gate, success slides towards the random baseline:

![Shor under noise](docs/figures/shor_noise.svg)

Real factoring therefore needs **error correction**: thousands of noisy physical qubits per reliable logical qubit. That is what the resource estimates below count.

### How many qubits would break RSA-2048 and ECC-256?

![qubit estimates](docs/figures/qubit_estimates.svg)

`data/qubit_estimates.csv` collects 24 estimates from 21 papers, each checked against the paper itself. Highlights:

| Year | Estimate | Target | Physical qubits | Runtime | Assumptions |
|---|---|---|---|---|---|
| 2012 | Fowler et al. | RSA (2000-bit) | ~1 billion | 26.7 h | surface code, p = 10⁻³ |
| 2019 | Gidney & Ekerå | RSA-2048 | 20 million | 8 h | surface code, p = 10⁻³ |
| 2025 | Gidney | RSA-2048 | 897,864 (< 1 million) | 4.96 days | surface code, p = 10⁻³ |
| 2026 | Webster et al. (Pinnacle) | RSA-2048 | ~94,000 | ~1 month | qLDPC codes, non-local connectivity |
| 2026 | Babbush et al. (Google) | ECC-256 | < 500,000 | 18–23 min | surface code; circuits withheld and validated by a zero-knowledge proof |
| 2026 | Häner et al. (IonQ) | ECC-256 | 19,397 | 25.7 days | trapped ions, p = 10⁻⁴ |
| 2026 | Pappalardo et al. | RSA-2048 | ~22,600 cat qubits | 3.14 days | phase-flip 5×10⁻⁴ |

On the like-for-like surface-code line, the estimate fell roughly 1,000× in 13 years (10⁹ → 2×10⁷ → 9×10⁵). In 2026, new codes and hardware pushed it to the tens of thousands, and 256-bit elliptic curves now generally look *cheaper* to break than RSA-2048. These are estimates for machines that do not exist yet, under assumptions that differ by hardware family.

---

## 4. Is the web ready? A post-quantum TLS scanner

`src/pqlab/scanner/tls.py` connects to each site with OpenSSL 3.6 twice:
- **Browser-like probe:** offers X25519MLKEM768, X25519 and P-256, and records what the server picks.
- **PQ-only probe:** offers X25519MLKEM768 alone, to see whether the server supports it at all.

It also records the handshake signature algorithm, which reveals whether the certificate key is RSA, ECDSA or post-quantum (ML-DSA).

![TLS adoption](docs/figures/tls_adoption.svg)

Results of the scan on 4 December 2026 from Madrid: 107 sites in 10 categories, 105 reachable (`results/tls_scan.csv`).

- **77% negotiate X25519MLKEM768.** Social networks and the big CDNs are at 100%. Universities (40%) and government sites (64%) lag.
- **0% use a post-quantum certificate.** Every site still authenticates with RSA (59%) or ECDSA. Job 2 has not started on the public web.
- Every server that *supports* the hybrid group also *prefers* it.
- Among the holdouts: github.com and wikipedia.org use X25519 only. Nine sites still run TLS 1.2, and one, a university, still uses RSA key transport, which has no forward secrecy at all.

Results depend on the CDN edge and the date. Rerun with `pqlab scan`.

---

## Reproducing everything

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e '.[quantum,dev]'
pytest                     # 289 tests; OpenSSL interop runs when OpenSSL >= 3.5 is installed
pqlab experiments          # lattice sweeps, Shor runs, benchmark, TLS scan (about 30 minutes)
pqlab figures              # rebuild docs/figures/*.svg from results/ and data/
PQLAB_NETWORK=1 pytest -k live   # one live handshake test
```

```
src/pqlab/
  mlkem/      params, ntt, encoding, sampling, kpke, kem (FIPS 203), analysis (noise)
  lattice/    lll, lwe (embedding attack), estimate (core-SVP), experiments
  quantum/    shor (circuits, continued fractions, noise), experiments
  scanner/    tls (OpenSSL probes, parsing, summaries)
  benchmark.py, figures.py, cli.py
tests/        NIST vectors, OpenSSL interop, unit tests for every module
data/         qubit_estimates.csv (sourced), sites.csv (scan list)
results/      raw CSV output of every experiment
docs/figures/ every chart in this README
```

## Limitations

- The ML-KEM code is for study: correct against NIST's vectors, but not constant time and about 200× slower than C.
- The lattice estimator is the simplified core-SVP model. For real parameter choices, use the [lattice-estimator](https://github.com/malb/lattice-estimator).
- The Shor circuits use permutation-matrix multipliers, which are exponential in size. They demonstrate phase estimation, not a scalable factoring circuit.
- The scan covers 107 hand-picked popular sites from one vantage point on one day. It is not a statistical sample of the web.

## References

- NIST, *FIPS 203: Module-Lattice-Based Key-Encapsulation Mechanism Standard*, 2024. Test vectors: [usnistgov/ACVP-Server](https://github.com/usnistgov/ACVP-Server).
- Bos et al., *CRYSTALS-Kyber Algorithm Specifications*, Round 3 v3.02, 2021: [pq-crystals.org](https://pq-crystals.org/kyber/data/kyber-specification-round3-20210804.pdf).
- Lenstra, Lenstra, Lovász, *Factoring polynomials with rational coefficients*, Math. Ann. 1982. Cohen, *A Course in Computational Algebraic Number Theory*, alg. 2.6.3.
- Gama, Nguyen, *Predicting Lattice Reduction*, EUROCRYPT 2008.
- Alkim, Ducas, Pöppelmann, Schwabe, *Post-quantum key exchange: a new hope*, USENIX Security 2016. Chen, *Réduction de réseau et sécurité concrète*, 2013.
- Shor, *Algorithms for quantum computation: discrete logarithms and factoring*, FOCS 1994. Beauregard, [quant-ph/0205095](https://arxiv.org/abs/quant-ph/0205095).
- Smolin, Smith, Vargo, *Pretending to factor large numbers on a quantum computer*, [arXiv:1301.7007](https://arxiv.org/abs/1301.7007); Nature 499, 163–165 (2013).
- Every resource estimate: see the `source` column of [`data/qubit_estimates.csv`](data/qubit_estimates.csv).
- IETF, [RFC 10024](https://www.ietf.org/rfc/rfc10024.html), *Post-Quantum Traditional (PQ/T) Hybrid Key Agreement Mechanisms for TLS 1.3*, 2026.
- Cloudflare, [*Post-quantum cryptography is still safe*](https://blog.cloudflare.com/pq-is-still-safe), December 2026. PostQuantumSecurity.org, [*Did AI Break RSA?*](https://postquantumsecurity.org/publications/anthropic_analysis.html), December 2026.

MIT licensed.

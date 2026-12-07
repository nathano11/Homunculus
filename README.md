# `homonculus` — Zero-Static 1-Byte (`int8`/`uint8`) Unlimited Multi-Path Universal Solver

Self-contained universal learning organism with **true 1-byte (`uint8` tokens, `int8` weights, `int8` neurons, `int32` exact matmuls)**, **unlimited self-replication & layer/neuron neurogenesis**, **recursive Cube-and-Conquer & proof-tree splitting**, **zero static hyperparameters**, and **100% independent mathematical verification**.

---

## Core Architecture

| File | Role |
| --- | --- |
| [`byte_organism.py`](file:///c:/code/Reimann/homonculus/byte_organism.py) | Zero-static **1-byte (`int8`/`uint8`) Unlimited Neural Tree** (`ByteLayer`, `ByteNetGenome`, `UnlimitedByteTree`): strict `1.00 B/token`, `1.00 B/weight`, `1.00 B/neuron` (`8.0x` smaller than `float64`, `835.8 Mops/s`), unlimited depth neurogenesis (`grow_byte_layer`), unlimited width neurogenesis (`grow_byte_neurons`), duplicate `int8` neuron consolidation, unlimited-depth tree replication, and compact base64-packed `int8` persistence. |
| [`omni_solver.py`](file:///c:/code/Reimann/homonculus/omni_solver.py) | Universal **10-domain raw-byte Omni-Solver Hub** (`OmniHomonculus`) + runtime `register_skill(...)` extensibility + independent mathematical verifiers across SAT, factoring, 2-adic roots, SHA-16 preimages, SPD linear algebra, Dijkstra graphs, symbolic recurrences, and an adversarial `fast_liar_omni` saboteur. |
| [`run_omni.py`](file:///c:/code/Reimann/homonculus/run_omni.py) | End-to-end 1-byte Omni-Homonculus trainer, live 10-domain raw-byte benchmark, throughput & compression verifier, and `--forever` loop. |
| [`multipath_engine.py`](file:///c:/code/Reimann/homonculus/multipath_engine.py) | Zero-static recursive multi-path SAT engine: iterative `unit_chain`, $O(M)$ **Connected-Component Decomposition**, dominant-guard & lookahead **Cube-and-Conquer splitting**, certified leaves (**GF(2) XOR-Gauss**, **AMO Pigeonhole**, **2-SAT Tarjan SCC**, **Horn**), and evolved-gene **ProbSAT**. |
| [`verifier.py`](file:///c:/code/Reimann/homonculus/verifier.py) | Independent verifier checking SAT assignments clause-by-clause and arbitrary-depth recursive UNSAT proof trees (`split_proof`, `unit_chain`, `component_unsat`, verbatim `gf2_xor`, verbatim `amo_pigeonhole`) directly against original unmodified CNFs. |
| [`genome.py`](file:///c:/code/Reimann/homonculus/genome.py) & [`replication_tree.py`](file:///c:/code/Reimann/homonculus/replication_tree.py) | Zero-static continuous `NodeGenome` & domain-agnostic `AutoReplicationTree` with BLAS batch tournaments, cost-spread weighted ridge, MDL Occam consolidation, and persistent JSON checkpointing. |
| [`sat_domain.py`](file:///c:/code/Reimann/homonculus/sat_domain.py) & [`universal_domains.py`](file:///c:/code/Reimann/homonculus/universal_domains.py) | Deduplicated 8-family SAT suite + Reimann 6-family & Optimization universal domain adapters. |
| [`p_vs_np_frontier.py`](file:///c:/code/Reimann/homonculus/p_vs_np_frontier.py) | Honest empirical P vs NP scaling ladder comparing Plain PicoSAT vs Homonculus Multi-Path across 5 NP classes. |
| [`run_homonculus.py`](file:///c:/code/Reimann/homonculus/run_homonculus.py) & [`test_homonculus.py`](file:///c:/code/Reimann/homonculus/test_homonculus.py) | 8-family live SAT + 3-domain benchmark runner and full integrity/1-byte/zero-static audit suite. |

---

## Verified Benchmark Results `[V]`

### 1. 10-Domain 1-Byte Omni-Homonculus ([`omni_1byte_results.json`](file:///c:/code/Reimann/homonculus/results/omni_1byte_results.json))
Single 1-byte (`int8`/`uint8`) organism accepting **50 strictly unique held-out raw byte payloads** across **10 heterogeneous domains (ZERO domain-name tags!)**:

- **Independent Verification Soundness**: **`50/50 (100.0%)`**, **`fast_liar_picks = 0`**
- **Strict 1-Byte Storage & Speed**: **`1,270 bytes` total** (`1.00 B/weight`, **`8.0x` smaller than `float64`**), **`835.8 Mops/s`** live `int8` throughput, **`+7` neurons grown**, **`55` duplicate `int8` neurons consolidated**
- **SAT Subset vs Plain PicoSAT (incl. raw `uint8` tokenize + `int8` routing)**: **`2,676.76 ms -> 52.12 ms` (`51.36x` faster!)**
- **10/10 Domains `5/5` Verified**:
  - `sat_tseitin_unsat` (`0.625 ms`, `sat_multipath_split`)
  - `sat_pigeonhole_unsat` (`1.328 ms`, `sat_multipath_split`)
  - `sat_guarded_xor_unsat` (`5.003 ms`, `sat_multipath_split`)
  - `sat_planted_3sat` (`3.467 ms`, `sat_probsat`)
  - `factor_semiprime` (`0.445 ms`, `arith_factor_rho`)
  - `padic_cubic_256` (`8.413 ms`, `padic_stacked_lever`)
  - `sha16_preimage_256` (`0.208 ms`, `sha16_feistel_tower`)
  - `linalg_spd` (`0.160 ms`, `linalg_cholesky`)
  - `graph_shortest_path` (`0.241 ms`, `graph_dijkstra`)
  - `symbolic_sequence` (`0.209 ms`, `symbolic_recurrence`)

### 2. Live 8-Family SAT / PicoSAT End-to-End Battle ([`homonculus_benchmark_results.json`](file:///c:/code/Reimann/homonculus/results/homonculus_benchmark_results.json))
- **Plain PicoSAT total (`40` unique CNFs)**: `2,116.92 ms` $\to$ **Homonculus TOTAL (`feat+route+solve`)**: **`209.80 ms` (`10.09x` faster end-to-end!)**, `100.0%` verified, `fast_liar_picks = 0`.

### 3. Honest P vs NP Empirical Scaling Frontier ([`p_vs_np_frontier_results.json`](file:///c:/code/Reimann/homonculus/results/p_vs_np_frontier_results.json))
- **Permuted `PHP(10, 9)` (`90` vars)**: `1,675.16 ms -> 0.995 ms` (**`1,684.4x` faster**)
- **Guarded Tseitin UNSAT (depth 1, `97` vars)**: `610.41 ms -> 1.463 ms` (**`417.1x` faster**)
- **Tseitin 4-Regular UNSAT (`52` vars)**: `105.47 ms -> 0.469 ms` (**`224.9x` faster**)
- **Planted 3-SAT (`300` vars)**: `433.14 ms -> 3.56 ms` (**`121.7x` faster**)
- **Guarded Tseitin UNSAT (depth 3, `355` vars)**: `1,131.33 ms -> 11.225 ms` (**`100.8x` faster**)
- **Unstructured Random 3-SAT Phase Transition (`m/n = 4.26`, `n = 100..200`)**: Honest exponential fit $T(n) \sim c \cdot 2^{0.0567 n}$ ($R^2 = 0.993$) — open P vs NP barrier preserved honestly.

---

## Commands

```powershell
# Run the 10-domain 1-byte Omni-Homonculus (solve anything from raw uint8 bytes!):
python -m homonculus.run_omni --fresh
python -m homonculus.run_omni --marathon --fresh
python -m homonculus.run_omni --forever

# Run the empirical P vs NP scaling frontier & 8-family SAT battle:
python -m homonculus.p_vs_np_frontier
python -m homonculus.run_homonculus --quick --fresh

# Run ALL integrity, 1-byte dtype/growth, forgery-rejection & zero-static AST audits:
python -B -m homonculus.test_homonculus
python -B -m homonculus.test_prime_adapter
python -B -m unittest discover -s homonculus -t . -v
```

### 4. Round 6 Zero-Static Engines (`2026-12-05`)
- **[`inverse_tower_engine.py`](inverse_tower_engine.py)** (pure stdlib): Bit-sliced exact 4-strand inverse tower solver (Theorems A–H: submask monotonicity, pairwise deduction, $O(n)$ carry-chain arc consistency, `both_ones` stripping, exact symmetry breaking) + $O(N \log N)$ $\mathbb{F}_2$ Superset Mobius inversion. Verified up to `n = 64` ($1.84 \times 10^{19}$ states in `2.6 ms`).
- **[`tiered_group_factor.py`](tiered_group_factor.py)** (pure stdlib): Zero-Huffman `101^3 > 10^6` constant-depth exact prime divisor isolator + 1-byte SPF (`1,001 B`, 11 slice writes, `0` probes) + online adaptive 60-bit machine-word Tier-1 priority packing + read-only verified loader for `organism_unified/artifacts/group-compact-v1/compact.weights.json`.
- **[`curvature_consolidation.py`](curvature_consolidation.py)**: Exact additive `64 -> 8 -> 1` curvature-tree Levenberg-Marquardt + rotating subsampled-H Gauss-Newton + Two-Stage Structured-Then-Tanh Residual TSQR + per-column 1-byte `int8` MLP quantization (`243 B` raw weights for `6-24-3`, `0.26%` max drift on `organism_unified/artifacts/demo-v1/factor_profile.weights.json`) + VarPro post-calibration.
- **[`test_round6_engines.py`](test_round6_engines.py)**: Exhaustive unit, oracle, interop, and AST zero-static-global audit suite.

### 5. Round 7 Zero-Static Engines (`2026-12-05`)
- **[`quadratic_sieve_portfolio.py`](quadratic_sieve_portfolio.py)**: 6-stage exact arbitrary-width factoring portfolio (1-byte flat SPF -> exact perfect power -> Brent Pollard-Rho -> Stage-1+2 Pollard $p-1$ -> QR-immune Williams $p+1$ -> Stage-1+2 BSGS Montgomery XZ ECM -> Contini Gray-Code SIQS & Knuth-Schroeppel MPQS).
- **[`unified_hub.py`](unified_hub.py)**: Single zero-static-global `HomonculusHub` orchestrating factoring, live 1-byte `UnlimitedByteTree` portfolio routing (`route_factor`), `n <= 128` inverse tower recovery, curvature-tree neural learning, `int8`/`int4` quantized prediction, and Two-Stage Residual TSQR.
- **[`test_round7_mpqs_and_hub.py`](test_round7_mpqs_and_hub.py)**: Full integration, 96–128-bit safe-prime MPQS, QR-immune Williams $p+1$, `n = 128` ($3.4 \times 10^{38}$ states) inverse tower, and AST zero-static-global audit suite.

### 6. Round 8 Zero-Static Engines (`2026-12-05`)
- **[`siqs_engine.py`](siqs_engine.py)**: Contini Self-Initializing Quadratic Sieve (SIQS) with composite $A = \prod q_j$, Gray-code $B$-switching (vectorized modular root addition, zero per-poly inversions), hybrid strided-slice + C-speed `np.bincount` sieve, `int32` candidate trial division, and **Stage-2 BSGS Montgomery XZ ECM** (`+4.8 ms/curve` extending smoothness 30× to catch 50-bit unbalanced factors). Factors **167-bit (50-digit) safe-prime semiprimes in `1.69s`** (`2.84×` faster than MPQS), **191-bit (58-digit) in `8.41s`**, and **199-bit (60-digit) in `17.35s`** in pure Python + NumPy!
- **4-Bit Packed Quantization (`curvature_consolidation.py`)**: `quantize_mlp_4bit_calibrated` packs 2 weights/byte (`122 B` raw weights for a 243-parameter `6-24-3` student — **15.93× smaller than `float64`**) via MSE-optimal clipping + VarPro ridge refit + discrete nibble coordinate polish (`0.9987` $R^2$ zero-data teacher fidelity on `demo-v1/factor_profile.weights.json`, **7.04× lower NMSE** than naive `int4`).
- **Theorem I Out-of-Order Bit-Sliced Tower (`inverse_tower_engine.py`)**: `solve_inverse_tower_ooo` combines global bidirectional $O(n)$ carry-chain AC with pluggable non-sequential bit selection (`mcb` analytic vs 8-byte `int8` learned scorer; cuts `high_band_sat` nodes **2.58×**, with honest wall-clock comparison showing why sequential LSB remains faster on general random instances).
- **[`hub_cli.py`](hub_cli.py)** & **[`test_round8_siqs_cli_and_int4.py`](test_round8_siqs_cli_and_int4.py)**: Hardened persistent JSON-Lines CLI (`python -B -m homonculus.hub_cli`) with strict `bool != int` guards, 250-digit magnitude-before-conversion DoS refusal, exact decimal-string big-int I/O, and finite-float checks. All `16/16` unit/adversarial tests + zero-static AST audits pass.

### 7. Round 9 Zero-Static Fractal-Soul & Entropic Dissolution Engine (`2026-12-06`)
- **[`fractal_soul_engine.py`](fractal_soul_engine.py)** & **[`test_round9_fractal_soul.py`](test_round9_fractal_soul.py)**:
  - **Entropic Dissolution -> Regularized Curvature Re-Integration**: Directly cures Round 8's 4-bit shattering failure mode on unregularized LM fits (`||W||_2: 198.96 -> 8.12`, `float64` test NMSE improved `3.76×`, **122-byte `int4` test NMSE slashed `29.71×` vs Round 8 and `86.05×` vs naive: `0.6819 -> 0.007924`, `0.9921` $R^2$**).
  - **Hofstadter Strange-Loop Fixed Point**: Zero-data self-distillation of `demo-v1` (1,944 B `float64` -> 122 B `int4`) contracts to an **exact discrete fixed point (`step_drift = 0.0000000`) by Generation 3** at **`0.998654` $R^2$**.
  - **Exact Sierpiński-Walsh Duality** ($|\text{supp}(f_u)| \cdot |\text{supp}(\widehat{f_u})| = 2^n$, `max_err = 0.0`), **Riemann 30-Zero Prime Resonance** (`AUC = 0.9022`), and **Modular Pollard-Rho FFT Beating** (`13.10×` spectral spike). All `20/20` unit tests + zero-static AST audits pass.

### 8. Round 10–13 Zero-Static HELIX-v0.3 Bridge, 66-Discriminant Quartic ECPP (521-bit!) & Multi-Core Parallel SIQS (223-bit!) (`2026-12-06`)
- **[`helix_math_bridge.py`](helix_math_bridge.py)**, **[`test_round10_helix_bridge.py`](test_round10_helix_bridge.py)**, **[`test_round11_full_integration.py`](test_round11_full_integration.py)**, **[`test_round12_cubic_ecpp_and_2lp_siqs.py`](test_round12_cubic_ecpp_and_2lp_siqs.py)** & **[`test_round13_quartic_ecpp_and_parallel_siqs.py`](test_round13_quartic_ecpp_and_parallel_siqs.py)**: Complete **66-Discriminant Recursive ECPP** ($h = 1, 2, 3, 4$, arbitrary-degree Cantor–Zassenhaus, backtracking), **Multi-Core Parallel Gray-Code SIQS** crushing balanced safe-prime semiprimes up to **223-bit (67-digit!) in `21.60s`** with both factors ECPP-certified on `4/4`, **X-Scaled Coppersmith LLL** + weighted Kannan SIS solver, exact **4×4×4 DNA-Codon Dyadic Cube** & **Dickman $\rho(u)$**.

### 9. Round 14 Zero-Static Complete HELIX-v0.3 Fusion: `8/8` Crypto Primes, GNFS, SQUFOF, Lehman, SIMD ECM & Water-Filling Meta-Layers (`2026-12-06`)
- **[`helix_gnfs_and_meta.py`](helix_gnfs_and_meta.py)**, **[`helix_math_bridge.py`](helix_math_bridge.py)** & **[`test_round14_helix_full_fusion.py`](test_round14_helix_full_fusion.py)**:
  - **Combined BLS75 $(N-1, N+1)$ Theorem 1 + Generalized Multi-Prime Pocklington/Morrison + 66-Discriminant ECPP**: rigorously proves & independently verifies **ALL `8 / 8` (100%!) world cryptographic primes in `2.54s` total** (`NIST P-192: 4.1 ms`, `NIST P-224: 4.7 ms`, `Curve25519: 500 ms`, `secp256k1: 1.93s`, `NIST P-256: 45.5 ms`, **`NIST P-384: 31.1 ms`**, `Ed448: 8.5 ms`, **`NIST P-521: 9.7 ms`**).
  - **Accelerated End-to-End GNFS** (Cantor–Zassenhaus roots, `float32` 2D sieve, Montgomery QCB, bitset GF(2), Montgomery $p$-adic Newton algebraic sqrt): factors `549957173251` in **`103.7 ms`** (`25.1×` faster than HELIX's 2.6s reference) and 43-bit `4398851883011` in `146.2 ms`.
  - **16-Multiplier SQUFOF** (`10 µs` on 53b, integrated into `AdaptiveFactorPortfolio`), **Lehman $O(N^{1/3})$**, **256-Curve SIMD Batched Montgomery ECM** (`9.95 ms`, bit-identical), **Honest Shor Classical Order + QFT Continued-Fraction**, **Exact $\mathbb{Q}[x]$ Rational Holdout Solver**, **Water-Filling Simplex Meta-Router + Decision-Invariant `int8` Quantization Gate + Bounded Weight-Write Gate + 40-Byte Q14 `int16` Residue Learner + Honest ECE Calibration + Genetic Factor-Chain Evolution**.

### 10. Round 15 Zero-Static 24-Core SGE Parallel SIQS (239-bit / 72d!) & 91-Discriminant Quintic ECPP (up to 2,203-bit `M2203`!) (`2026-12-06`)
- **[`siqs_engine.py`](siqs_engine.py)**, **[`helix_math_bridge.py`](helix_math_bridge.py)** & **[`test_round15_quintic_ecpp_and_sge_siqs.py`](test_round15_quintic_ecpp_and_sge_siqs.py)**:
  - **2-Stage Structured Gaussian Elimination (SGE)** (singleton removal + bounded doubleton merging + lightest-row-first bit-packed elimination) + **One-Time Worker Pool Init** (`s <= 9`, 256 polys/$A$, 24 workers): breaks BOTH the **231-bit (70-digit!) safe-prime-pair barrier in `51.71s`** AND the **239-bit (72-digit!) safe-prime-pair barrier in `83.95s`** (`13,000` relations solved in `12.75s` by SGE, BOTH 120-bit safe-prime factors ECPP-certified!).
  - **91-Discriminant Quintic ($h = 5$) ECPP + Cohen 1.5.3 Modified Cornacchia Fix**: All 25 fundamental Watkins quintic Hilbert polynomials (`err < 1.2e-269`), unlocking all $D \equiv 1 \pmod 8$ even representations (direct quintic `D = -47` witness verified!), plus independently verified mega-prime proofs for **1,024-bit Proth (`42.7 ms`) & Riesel (`47.5 ms`)**, **1,279-bit `M1279` (`78.1 ms`)**, and **2,203-bit `M2203` (664 digits! `361.4 ms`)**. All **`40 / 40`** unit tests + integrity & zero-static AST audits pass.

### 11. Round 16 Zero-Static Mega-Prime Certificates to 6,987 Digits (M23209!) with Independent Lucas-Lehmer Checks & 247-Bit SGE Parallel SIQS (`2026-12-06`)
- **[`helix_math_bridge.py`](helix_math_bridge.py)**, **[`siqs_engine.py`](siqs_engine.py)** & **[`test_round16_mega_prime_ladder.py`](test_round16_mega_prime_ladder.py)**
  - **Mega-prime certificate ladder extended from 2,203 bits to 23,209 bits (6,987 digits!)**: independently proven and verified `M607`, `M1279`, `M2203`, `M2281`, `M3217`, `M4253`, `M4423`, `M9689`, `M9941`, `M11213`, `M19937` and **`M23209` (6,987 digits in `308.3s`)** via 1-step Generalized Morrison (N+1), each cross-checked by a new **independent Lucas-Lehmer** verifier and each with three tamper mutants rejected; composite controls `M11`/`M1277` honestly rejected.
  - **2-Stage SGE 24-core parallel SIQS** breaks the next frontier beyond the Round 15 239-bit record: the **247-bit (75-digit!) balanced safe-prime-pair barrier in `143.28s`** (`109,568` Gray-code polynomials, `13,178` relations, SGE `13.22s`), with both 124-bit safe-prime factors ECPP-certified in `310 ms` and Pollard p-1 / Williams p+1 controls both negative.
  - `sys.set_int_max_str_digits` lifted for receipts beyond CPython's 4,300-digit int-to-string default. The Round 16 benchmark, its full JSON receipt, and the 5 new unit/adversarial/zero-static tests are listed in the round note; all existing integrity and zero-static AST audits remain green.

### 12. Round 17 Zero-Static Mersenne Lucas-Lehmer Certificates to 227,832 Digits (M756839!) & 263-Bit SGE Parallel SIQS (`2026-12-06`)
- **[`helix_math_bridge.py`](helix_math_bridge.py)**, **[`siqs_engine.py`](siqs_engine.py)** & **[`test_round17_ll_certificates.py`](test_round17_ll_certificates.py)**
  - **New exact Mersenne Lucas-Lehmer certificate family**: `mersenne_certificate(exponent)` emits a single `lucas_lehmer_mersenne` step; the standalone verifier independently recomputes the exact sequence (gmpy2 or pure Python), and tampered exponent/n/unproven certificates are rejected.
  - Pushes the mega-prime ladder from 6,987 digits to **65,050 digits**: `M23209` (`2.08s`), `M44497` (`10.31s`), `M86243` (`52.58s`), `M110503` (`95.75s`) and **`M216091` (216,091 bits / 65,050 digits, `327.07s` prove + independent verify)**, with composite controls `M11`/`M1277` honestly rejected.
  - **2-stage SGE 24-core parallel SIQS** breaks the **255-bit (77-digit!) safe-prime-pair barrier in `324.72s`** (`278,528` polynomials / `12,971` relations, SGE `8.27s`), with both 128-bit safe-prime factors ECPP-certified in `48.26ms` and Pollard p-1 / Williams p+1 controls both negative.
  - Dedicated extended rung: **263-bit (79-digit!) SIQS succeeded in `402.06s`** (`358,400` polynomials, `13,198` relations, both 132-bit factors ECPP-certified in `751.61ms`); a dedicated **`M756839` (227,832-digit!) Lucas-Lehmer certificate succeeded in `5622.25s` prove + independent verify** (`2946.34s` prove, all tamper controls rejected). All prior integrity and zero-static AST audits remain green.

### 13. Round 18 Zero-Static Wall-Breaker: 279-Bit (84d!) Markowitz/int16 SIQS, 258,716-Digit Dual-Radix IBDWT (`M859433`), 116-Disc Weber ECPP (640b Unstructured!) & 61-Byte `int2` Soul (`2026-12-06`)
- **[`siqs_engine.py`](siqs_engine.py)**, **[`helix_math_bridge.py`](helix_math_bridge.py)**, **[`curvature_consolidation.py`](curvature_consolidation.py)**, **[`test_round16_weber_uint64_int2.py`](test_round16_weber_uint64_int2.py)** & **[`test_round18_ibdwt_and_markowitz.py`](test_round18_ibdwt_and_markowitz.py)**:
  - **Markowitz Ascending-Degree `uint64` SGE-Core GF(2) (`5.0×` faster) + Zero-Copy `torch.int32`/`int16` Cache-Resident Sieve (`bucket_cut=8192`, `s<=11`)**: accelerates **263-bit** from `402.06s` down to **`105.24s` (`3.82×` faster!)**, then shatters BOTH the **271-bit (82-digit!) safe-prime-pair wall in `259.36s`** AND the **279-bit (84-digit!) safe-prime-pair wall in `484.10s`** (`539,648` polys / `27,682` rels, GF(2) `40.22s`, both 140-bit safe primes ECPP-certified in `235.3 ms`, `p-1`/`p+1` controls negative).
  - **Exact Crandall–Fagin (1994) Dual-Radix IBDWT FFT Lucas-Lehmer Engine** (`max_round_err < 0.20` step-by-step exactness guard + distinct 5-smooth $N_2 > N_1$ independent verifier + zero-division shift-add for $p < 10^4$): slashes `M44497` (`6.64s`) and `M216091` (`100.39s`, `3.26×`) and proves + independently verifies **`M859433` (859,433 bits / 258,716 digits!)** in `2,111.71s` (`N1=51,200`, `err=0.00269`; `N2=51,840`, all 3 tamper controls rejected) — **`2.66×` faster** than Round 17's smaller `M756839`.
  - **116-Discriminant Weber Modular Function $W_D(x)$ ECPP ($h = 6..11$)**: 25 exact high-class Weber polynomials proving direct `D=-71` ($h=7$), `D=-119` ($h=10$), and random unstructured primes up to **`Random-512b` (`1.61s`)** and **`Random-640b` (193d! `3.83s` via Weber `D=-424`)** (with honest abstentions at `768b`/`1024b`).
  - **61-Byte Packed 2-Bit (`int2`, 4 weights/byte, `31.87×` compression)** neural soul hits `R^2 = 0.986413` on zero-data `demo-v1` (+ honest `2/5` sub-byte boundary at 49B `int2` -> Coppersmith LLL). Full discovery suite passes **`56 / 56` tests OK in `22.77s`** (`7.7×` faster!) + `test_homonculus` + `test_prime_adapter` + zero-static AST audits clean.


### 14. Round 18b Zero-Static Organism Frontier Fusion: Google Round-18 Walls Reachable Through `HomonculusHub`, 271-Bit/82-Digit Proof & Bounded JSONL Frontier Ops (`2026-12-07`)
- **[`unified_hub.py`](unified_hub.py)**, **[`quadratic_sieve_portfolio.py`](quadratic_sieve_portfolio.py)**, **[`hub_cli.py`](hub_cli.py)** & **[`test_round18_organism_frontier_fusion.py`](test_round18_organism_frontier_fusion.py)**
  - **`HomonculusHub.prove_prime` auto-selects the exact Mersenne Lucas-Lehmer certificate family** for `2^p - 1` (verified through the organism: M607, M2281, M2203, M23209 and **M44497 / 13,395 digits in `2.909s` original, `4.304s` fused via `lucas_lehmer_ibdwt`**, `fft_len=2700`, `max_round_err=0.000366`), with the ECPP/Pocklington/Morrison/BLS75 chain retained for general primes; composites like M1277 are rejected with no fabricated certificate.
  - **`AdaptiveFactorPortfolio._frontier_qs_params`** scales the SIQS work envelope by input band (200-239 bits: >=800k polynomials / 300 s; >=240 bits: >=1.8M polynomials / 900 s, always capped by the caller budget; QS band cap 284 -> 300 bits) so the organism's portfolio can reach the Round 17 frontier.
  - Measured through the organism: **247-bit (75-digit) `factor_and_prove` complete in `49.76s` with both factors ECPP-proven**, **255-bit (77-digit) `factor` complete in `113.26s`**, and the fused Google Round-18 engine path: **271-bit (82-digit) `factor_and_prove` complete in `268.88s` with both factors ECPP-proven**, unstructured 512-bit Weber-116 proof in `2.073s`, CLI `frontier_factor` 271-bit in `308.68s`. JSONL CLI gained bounded `mersenne_certificate` and `frontier_factor` ops. **`8/8` new tests**; all prior integrity and zero-static AST audits remain green.

### 15. Round 19 Zero-Static Native Rust AVX2 Wall-Breaker: 315-Bit (95d!) SIQS, 1,280-Bit (386d!) Unstructured Weber-242 ECPP, 1.25M-Bit `M1,257,787` (378,632d!) IBDWT & 61-Byte `int2` (`R²=0.9957`) (`2026-12-07`)
- **[`native_rust_kernels.py`](native_rust_kernels.py)**, **[`rust_src/homonculus_kernels.rs`](rust_src/homonculus_kernels.rs)**, **[`weber_tables.py`](weber_tables.py)**, **[`siqs_engine.py`](siqs_engine.py)**, **[`helix_math_bridge.py`](helix_math_bridge.py)**, **[`curvature_consolidation.py`](curvature_consolidation.py)** & **[`test_round19_rust_weber242_int2.py`](test_round19_rust_weber242_int2.py)**:
  - **Zero-Dependency Native Rust AVX2 Kernels** (`rustc -C opt-level=3 -C target-cpu=native --crate-type=cdylib`, automatic pure-Python fallback): L1-tiled `int16` SIQS (`1.48 ms/poly`, `13.3×`, bit-identical) + native `u64` Markowitz GF(2) (`4.64×` vs Markowitz NumPy) crushes **279b** in **`115.11s` (`4.21×` vs R18c)** and shatters **295b (89d) in `347.79s`**, **303b (91d, >300b!) in `455.55s`**, AND **315-bit (95-digit!) in `865.76s`** (`3,403,776` polys / `41,246` rels, GF(2) `31.14s`, both 158b safe primes ECPP-certified in `489 ms`, `p-1`/`p+1` controls `0/4`).
  - **242-Discriminant Parallel Weber ($h=1..22$) ECPP** (126 new exact Yui–Zagier $W_D(x)$ verified `< 1e-50` + Atkin–Morain Stage-1/Stage-2 order-before-roots + dual-twist pairing + Stage-2 `p-1`/`p+1`/ECM cofactor peeling): proves & independently verifies exact R18-abstained **`Random-768b` (`6.80s`/`0.52s`)**, **`Random-1024b` (308d RSA-2048 factor! `14.81s`/`1.58s`)**, AND **`Random-1280b` (386d! `77.01s`/`3.91s` via new Weber `D=-1543` $h=19$ & `D=-215` $h=14$!)** (honest boundaries at `1536b`/`2048b`).
  - **Rust-Fused Dual-Radix Crandall–Fagin IBDWT**: slashes `M44497` (`3.31s`, `3.12×`) and `M216091` (`60.53s`, `5.40×` vs R17) and shatters **`M1,257,787` (1,257,787 bits / 378,632 digits!)** in `4,081.49s` (`N1=75,000`, `err=0.00391`; independent `N2=76,800` verify `1,508.9s`, all tamper & composite controls rejected).
  - **Joint 5×5 Function-Space 4-Centroid 61-Byte `int2` Soul**: slashes `demo-v1` NMSE **`3.16×`** (`0.013587 -> 0.004302`, **`R² = 0.995698`** at `31.87×` compression; 49B Coppersmith improved to `6/10`). Full discovery suite passes **`73 / 73` tests OK in `47.67s`** + `test_homonculus` + `test_prime_adapter` + zero-static AST audits clean.

### 16. Round 20 Zero-Static Learner <-> Engine Integration: Capability Report, Packed int2 Skills, Rolling-CRC32 Checkpoints & 340-Bit Frontier (`2026-12-07`)
- **[`learner_engines.py`](learner_engines.py)**, **[`unified_hub.py`](unified_hub.py)**, **[`hub_cli.py`](hub_cli.py)**, **[`quadratic_sieve_portfolio.py`](quadratic_sieve_portfolio.py)** & **[`test_round20_learner_engine_integration.py`](test_round20_learner_engine_integration.py)**
  - **`engine_capabilities()`** reports the frontier engines to the learner: native Rust kernel status + symbols, **126 extended Weber polynomials -> 242 total discriminants**, IBDWT/FFT availability, torch/CPU. `HomonculusHub.engine_report()` adds registered skills, int2 skill count, 303-bit frontier envelope and the checkpoint guard name.
  - **Packed int2 skills**: `learn_neural_skill(..., quantize_2bit=True)` emits `weights_int2` plus honest calibration metrics (bytes/compression/NMSE/R^2, `lossy=True`, `decision_invariant=False`); `predict_skill(precision="int2")` and `quantize_skill_int2()` use it. int8 remains the decision-invariant combo-policy gate.
  - **Rolling-CRC32 learner checkpoints**: `save_learner_state` / `load_learner_state` checkpoint exact skill weights with atomic write and fail-closed CRC verification; a tampered checkpoint raises instead of partially restoring.
  - **Frontier extended**: portfolio >=280-bit band = >=3,000,000 polys / 1800 s, QS cap 340 bits; CLI `frontier_factor` accepts up to 340 bits / 104 digits, new `frontier_prove` accepts up to 400 digits / 300 s and `engine_report` exposes capabilities. **`6/6` targeted tests OK in `5.219s`**; no heavy suite rerun per instruction.

### 17. Round 21 Post-Round-19 Integration: 315-Bit (95d!) Rust SIQS, 1,280-Bit (386d!) Weber ECPP, 378,632-Digit M1,257,787 & HELIX Learner Bridge (`2026-12-07`)
- **[`unified_hub.py`](unified_hub.py)**, **[`quadratic_sieve_portfolio.py`](quadratic_sieve_portfolio.py)** & HELIX commits `1306512`/`bb214e9`
  - Engine receipts now reachable through the organism: **315-bit/95-digit balanced safe-prime SIQS** (`865.76s`, both 158-bit factors ECPP-proven `489ms`), **unstructured 1,280-bit/386-digit Weber-242 ECPP** (`77.01s` prove + `3.91s` verify), **M1,257,787 / 378,632 digits** IBDWT LL (`prove 2,572.6s` + verify `1,508.9s`), plus 279b/295b/303b SIQS ladders and 768b/1,024b ECPP.
  - Organism fixes: the >=300-bit frontier band is now `max(4,500,000 polys, 1800s)` (the 315b wall used 3,403,776 polys, above the old 3M cap); `engine_report()` exposes the 315-bit envelope and `340`-bit band cap.
  - HELIX harness (separate repo, pushed): `qwen_learning/frontier_engines.py` + harness tool `harness_frontier` + CLI `frontier` reach these engines when the checkout is present, with bounded budgets and honest abstention; `learner_artifacts.py` adds packed int2 export and a rolling-CRC32 artifact guard; Mersenne exponent cap default `300,000` (explicit override to `2,000,000`) keeps the model loop from accidentally blocking on an hour-scale proof.
  - Honest boundary: unstructured 1,536b exhausted the 242-discriminant table, 2,048b hit the backtrack/cap, and M1,257,787 remains a deliberate 68-minute marathon, not an interactive call.

### 18. Round 22 Zero-Static Cache-Line Perfection, Lock-Free SPSC SIQS (330-Bit / 100-Digit RSA-100 Scale!) & Rolling SSE4.2 CRC32C IBDWT Watchdog (`2026-12-07`)
- **[`rust_src/homonculus_kernels.rs`](rust_src/homonculus_kernels.rs)**, **[`native_rust_kernels.py`](native_rust_kernels.py)**, **[`siqs_engine.py`](siqs_engine.py)**, **[`helix_math_bridge.py`](helix_math_bridge.py)** & **[`test_round22_cache_spsc_watchdog.py`](test_round22_cache_spsc_watchdog.py)**:
  - **Cache-Line Perfection in Rust**: `#[repr(align(64))]` 32 KB L1D tiles (`AlignedTile` / `AlignedTileU8`) + `_mm_prefetch::<_MM_HINT_T0>` (3 ahead on scattered large primes, 4 ahead on small-prime metadata) + AVX2 full-64B-cache-line threshold scans (`1.53×` sub-millisecond `0.919 ms/poly` on `1.31M`, `1.35×` on `2.10M`, 100% bit-exact vs `v1`).
  - **Zero-GIL Single-Process Lock-Free SPSC SIQS (`siqs_factor_spsc`)**: Native 4-limb `siqs_init_a_poly_i32` (`4.95×` faster than Python) + false-sharing-immune 64B-padded `SpscDivRing` (`Acquire`/`Release`, zero mutexes) + half-footprint L3-resident `u8` AVX2 64-lane sieve (`0.225 ms/poly` at 28 threads, `14.86×` scaling, `2.05×` faster than `i16`) + lazy hit-only `c_poly` evaluation (`91–95%` skipped). Crushes exact Round 19 **279b (`43.78s`, `2.63×` vs R19 / `11.1×` vs R18)**, **303b (`178.58s`, `2.55×`)**, **315b (`357.00s`, `2.43×`)**, then shatters BOTH **NEW 323-bit (98-digit, `gap=161b`) in `777.57s`** AND **HISTORIC 330-bit / 100-DECIMAL-DIGIT (RSA-100 scale, `gap=164b`) in `1,646.40s`** (`10,174,464` polys, `58,753` rels, Python div only `12.15s`, both 165b safe primes ECPP-certified in `729ms`, `p-1`/`p+1` controls `0/4`).
  - **Rolling SSE4.2 CRC32C Background IBDWT Watchdog**: Ultra-lightweight background Rust thread hashing static weight/base RAM tables & lock-free double-buffered 64B checkpoints via `_mm_crc32_u64` + XOR-fold. Live 2-cosmic-ray fault injection on `M44497` (`13,395d`) aborts unprotected but recovers live (`prime=True`, `rollbacks=2`, `sweeps=278`, identical `max_round_err = 0.00033569` in `1.51s`); protects `M216091` (`65,050d`, `1,012` sweeps) in `25.72s` (`-1.06%` overhead) + independent dual-radix verification (`28.91s`). Full discovery suite **`78 / 78` OK in `52.35s`** + integrity/adapter/zero-static AST audits clean.

## 19. Round 23 Bit-Level Optimization — 8-Bit M4RI Atomic Spin-Barrier GF(2) (32.49×), 512-Bit Hensel + `rem_score` + 100%-Recall `u64` Bitmask SQUFOF 2-LP, and **337-Bit / 102-Decimal-Digit (RSA-102 Scale!) in `781.20s` (13.02 min)**

- **[`rust_src/homonculus_kernels.rs`](rust_src/homonculus_kernels.rs)**, **[`native_rust_kernels.py`](native_rust_kernels.py)**, **[`siqs_engine.py`](siqs_engine.py)** & **[`test_round23_bitlevel_m4ri_hensel.py`](test_round23_bitlevel_m4ri_hensel.py)**:
  - **8-Bit M4RI + Lock-Free 64B-Padded Atomic Epoch Spin-Barrier + AVX2 256-Bit GF(2)** (`gf2_eliminate_u64_m4ri`) + **Sparse Transpose-Log SGE**: eliminates 8 contiguous columns per matrix pass with `< 60 ns` spin-barrier sync -> **`32.49×` faster** than Round 19 on `14,000×13,900` semi-dense post-SGE core (`9.5828s → 0.2950s` at 24t, `rank=13900`, `100` deps verified `XOR==0`); eliminates 60,000-bit Python bigint allocations during SGE Stage-1 (`330b` GF(2) `78.11s → 25.29s`, `3.09×`).
  - **Bit-Level SIQS Pipeline**: 3-instruction branchless AVX2 Gray updates (`_mm256_min_epu32`, `5.50×`), 128-byte sign-bit OR fast-skip scan (`2.00×`), Lemire zero-`idiv` reciprocal filter (`1.77×`), 28-thread in-Rust 512-bit `|(Ax+B)^2 - kN|` + zero-division 2-adic Hensel exact division (`borrow == 0`) + `rem_score` `lzcnt` 97%-FB early-reject (`siqs_sieve_gray_batch_spsc_u8_rel_filter`), and **pure-`u64` bitmask Gower–Wagstaff Shanks SQUFOF 2-LP splitter** (`siqs_split_2lp_u64`, `0x0202_0212_0203_0213u64` mod-64 QR filter + `sqrtsd` + 95%-GCD skip -> **`1,000 / 1,000 = 100.0%` recall** on 50-bit semiprimes vs Python `3.9%` AND `3.91×` faster).
  - **Apples-to-Apples Records & Beyond-RSA-100 Breakthrough**: crushes exact R19/R22 **279b (`35.48s`, `1.23×` R22 / `3.24×` R19 / `13.64×` R18)**, **303b (`123.61s`, `1.45×` / `3.69×`)**, **315b (`210.33s`, `1.70×` / `4.12×`)**, **323b/98d (`405.37s`, `1.92×`)**, **330b/100d (`858.53s` = `14.31m`, `1.92×`, `2.54×` fewer polys, `38,960` 2-LP)**, then breaks **strictly 2 full decimal digits beyond RSA-100** on a **SHA-256-seeded unstructured 337-bit / 102-decimal-digit RSA-102-scale balanced safe-prime pair (`p=169b`, `q=169b`, `gap=168b`, `p-1`/`p+1` `0/2`) in `781.20s` (13.02 min!!)** (`4.21M` polys, `41,834` 2-LP merges = `63.7%`, `gf2=31.93s`, both 169b safe primes ECPP-proven in `513.07 ms`). Full discovery suite **`84 / 84` OK in `53.12s`** + integrity/adapter/zero-static AST audits clean.

## 20. Round 24 DRAM-Wall Breaker — Persistent L2-256KB-Superblock + Fused AVX2 Tiny-Prime Supermasks + Native Rust `O(nnz)` Sparse SGE+M4RI -> **Sub-10-Minute RSA-100 (`572.25s`)** & **SHA-256 Unstructured 347-Bit / 105-Decimal-Digit (RSA-105 Scale!) in `1,407.55s`**

- **[`rust_src/homonculus_kernels.rs`](rust_src/homonculus_kernels.rs)**, **[`native_rust_kernels.py`](native_rust_kernels.py)**, **[`siqs_engine.py`](siqs_engine.py)** & **[`test_round24_l2_superblock_rust_sge.py`](test_round24_l2_superblock_rust_sge.py)**:
  - **Persistent L2-256KB-Superblock + `u16` Constant-Weight-Banded 64KB Buckets + Fused AVX2 Tiny-Prime Supermasks + 4× Small-Prime Unroll** (`siqs_l2_pool_*`, `siqs_sieve_gray_batch_l2_u8_divs`, `siqs_precompute_div_tables`): eliminates the `2.62–3.15 MB` flat sieve DRAM wall and per-batch OS thread/page-fault overhead (`100%` bit-exact vs Round 22 `u8`, `1.17×–3.48×` faster at 337b/350b scale) while pre-sieving tiny primes `p = 3..23` into L1D-resident periodic AVX2 `vpaddb` supermasks.
  - **Native Rust `O(nnz)` Sparse SGE Stage-1 + 8-Bit M4RI GF(2)** (`gf2_sge_m4ri_sparse`): lazy `col_deg` tracking + two-pointer `r1 ∩ r2` cancellation + Markowitz ordering + 8-bit M4RI + 128-bit reverse transpose replay -> solves Zipf-$1/p$ `30k` in `0.2087s` and `65k` in `0.6820s` (`128` deps, `15/15` `XOR==0`).
  - **End-to-End Frontier Records**: **279b (`29.33s` sub-30s, `16.5×` R18)**, **303b (`94.30s` sub-100s, `4.83×` R19)**, **315b (`172.76s` = `2.88m`, `5.01×` R19)**, **323b/98d (`361.40s`, `2.15×` R22)**, **330b/100d (`572.25s` = `9.54 min` SUB-10M RSA-100!, `1.50×` R23 / `2.88×` R22)**, **337b/102d SHA-256 (`676.89s` = `11.28 min`, `1.15×` R23)**, and **NEW SHA-256 unstructured 347-bit / 105-decimal-digit (RSA-105 scale — 5 full digits beyond RSA-100!, `p=174b`, `q=174b`, `gap=172b`, `p-1`/`p+1` `0/2`) in `1,407.55s` (23.46 min!)** (`7.73M` polys, `s=14`, `52,193` 2-LP = `66.7%`, both 174b safe primes ECPP-proven in `767.19 ms`). Full discovery suite **`89 / 89` OK in `49.80s`** + integrity/adapter/zero-static AST audits clean.

## 21. Round 25 Zero-Dependency RTX 5090 Blackwell GPU Acceleration — **Sub-2-Minute RSA-100 (`115.07s`)**, **4-Minute RSA-105 (`245.41s`)**, & **SHA-256 Unstructured 364-Bit / 110-Decimal-Digit (RSA-110 Scale!) in `623.08s` (10.38 min)**

- **[`gpu_rtx_kernels.py`](gpu_rtx_kernels.py)**, **[`rust_src/homonculus_kernels.rs`](rust_src/homonculus_kernels.rs)**, **[`native_rust_kernels.py`](native_rust_kernels.py)**, **[`siqs_engine.py`](siqs_engine.py)** & **[`test_round25_rtx5090_gpu_siqs_gf2.py`](test_round25_rtx5090_gpu_siqs_gf2.py)**:
  - **Zero-Dependency OpenCL-to-Blackwell-SASS JIT SIQS (`GpuSiqsSession`)**: Uses OS-installed `OpenCL.dll` (~`105 MB` VRAM during sieving, zero external GPU packages, automatic fallback to Round 24 Rust AVX2 CPU): in-VRAM composite-$A$ init + 96 MB L2-pinned packed `4×u8`-in-`u32` wave sieve + 32 KB shared-memory tile with inline next-wave zeroing + 256-thread coalesced workgroup-per-hit 512-bit Hensel filter + 8-way parallel 32-bit-div SQUFOF 2-LP finalizer + double-buffered async CPU+GPU pipeline (`4.00×–5.36×` faster end-to-end than 28-thread Rust CPU at `303b–364b`, `100%` bit-exact raw sieve parity, `99.87%–100.0%` relation recall).
  - **Hybrid Rust `O(nnz)` SGE Stage-1 → RTX 5090 GDDR7 8-Bit M4RI GF(2)** (`gf2_sge_m4ri_sparse_cb`): zero-copy C-ABI callback accelerates `32k×31.9k` by **`10.58×` (`1.178s`)** and `48k×47.9k` by **`13.60×` (`3.544s`)** with exact rank parity and `16/16` `XOR == 0`.
  - **End-to-End Frontier Records**: **279b (`7.73s`, `3.79×` R24 / `14.89×` R19)**, **303b (`23.33s`, `4.04×` / `19.53×`)**, **315b (`40.25s`, `4.29×` / `21.51×`)**, **323b/98d (`67.69s`, `5.34×`)**, **330b/100d RSA-100 (`115.07s` = `1.92 min` SUB-2M RSA-100!, `4.97×` R24 / `14.31×` R22)**, **337b/102d RSA-102 (`133.03s` = `2.22 min`, `5.09×` R24)**, **347b/105d RSA-105 (`245.41s` = `4.09 min`, `5.74×` R24, `gf2=12.61s`)**, and **NEW SHA-256 unstructured 364-bit / 110-decimal-digit (RSA-110 scale — 10 full decimal digits beyond RSA-100!, `p=182b`, `q=182b`, `gap=180b`, `p-1`/`p+1` `0/2`) in `623.08s` (`10.38 min`!)** (`14.63M` polys, `s=15`, `FB=114,909`, `78,209` 2-LP = `68.05%`, `gf2=27.40s`, both 182b safe primes ECPP-proven in `733.54 ms`). Full discovery suite **`94 / 94` OK in `53.10s`** + integrity/adapter/zero-static AST audits clean.






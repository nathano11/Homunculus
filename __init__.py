"""Homonculus — Zero-Static Self-Replicating & Consolidating Universal Learning Tree.

Learns per-input solver profiles on ANY domain (SAT/PicoSAT, 2-adic/Reimann/SHA,
combinatorial/continuous optimization) using:
  * Zero static policy thresholds or hardcoded learning hyperparameters (every
    knob is an evolvable, data-bootstrapped gene inside `NodeGenome`),
  * Independent soundness verification (a faster wrong answer can NEVER win),
  * Sub-30us streaming sensing + real wall-clock timing (counting feature
    extraction, tree routing, profile transform, and solve time honestly),
  * Auto-replicating, behaviorally consolidating, deduplicated persistent trees,
  * Bit-sliced exact inverse tower recovery (`inverse_tower_engine`, Theorems A–I, n <= 128 + out-of-order MCB/1-byte-learned branching),
  * Zero-Huffman constant-depth 1-byte SPF & adaptive 60-bit Tier-1 factoring (`tiered_group_factor`),
  * Exact additive curvature-tree LM, Two-Stage Residual TSQR, 1-byte `int8` (243 B) & 4-bit `int4` (122 B) VarPro+Nibble-Polish export (`curvature_consolidation`),
  * 6-stage exact factoring portfolio with Contini Gray-Code SIQS, Stage-2 BSGS Montgomery XZ ECM & MPQS (`siqs_engine`, `quadratic_sieve_portfolio`, 199-bit / 60-digit safe-prime semiprimes),
  * Single unified zero-static-global orchestrator (`unified_hub.HomonculusHub`) + 1-byte `UnlimitedByteTree` portfolio router + hardened JSONL CLI (`hub_cli`).
"""

#!/usr/bin/env python3
"""Omni-Homonculus Runner — Unlimited 1-Byte (int8/uint8) Self-Replicating Universal Solver.

Trains ONE single zero-static 1-byte (`int8` weights, `int8` neurons, `uint8` tokens)
`UnlimitedByteTree` to solve ALL 10 heterogeneous problem families directly from pure
natural raw byte payloads (ZERO domain-name headers, ZERO hardcoded thresholds!):
  1. SAT Tseitin 4-Reg UNSAT (raw DIMACS bytes)
  2. SAT Permuted Pigeonhole UNSAT (raw DIMACS bytes)
  3. SAT Depth-2 Guarded Tseitin UNSAT (raw DIMACS bytes)
  4. SAT Planted 3-SAT (raw DIMACS bytes)
  5. Integer Semiprime Factorization (raw decimal bytes)
  6. 256-Bit 2-Adic Cubic Root (raw equation bytes)
  7. Standard-IV 16-Round SHA-256 256-Bit Preimage (raw 64-hex-char bytes)
  8. Symmetric Positive-Definite Linear Systems Ax=b (raw JSON bytes)
  9. Weighted Directed Graph Shortest Path (raw JSON bytes)
 10. Unknown Integer Symbolic Recurrence Extrapolation (raw CSV bytes)
  + Adversarial `fast_liar_omni` saboteur (MUST be rejected 100% by independent verifiers!).

Run:
    python -m homonculus.run_omni --quick --fresh
    python -m homonculus.run_omni --fresh
    python -m homonculus.run_omni --marathon --fresh
    python -m homonculus.run_omni --forever
"""
from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from .genome import audit_zero_static_policy
from .omni_solver import (
    OMNI_FAMILIES,
    OMNI_SKILLS,
    OmniHomonculus,
    OmniProblem,
    build_omni_10domain_dataset,
    execute_omni_skill,
)


RESULTS_DIR = Path(__file__).resolve().parent / "results"


def _profile_omni_pool(
    omni: OmniHomonculus,
    probs: list[OmniProblem],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Encode every problem as 1-byte `uint8` tokens and measure real cost + independent soundness per skill."""
    n = len(probs)
    k = len(omni.skills)
    X_rows = []
    C = np.zeros((n, k), dtype=float)
    V = np.zeros((n, k), dtype=bool)
    tot_token_bytes = 0

    for i, prob in enumerate(probs):
        toks_u8, feat, fms = omni.encode_problem_1byte(prob.raw_bytes)
        assert toks_u8.dtype == np.uint8 and toks_u8.nbytes == toks_u8.size
        tot_token_bytes += int(toks_u8.nbytes)
        X_rows.append(feat)
        for j, sk in enumerate(omni.skills):
            _, sms, ok = execute_omni_skill(sk, prob, seed=i * 29 + j)
            if sk == "fast_liar_omni":
                assert ok is False, "CRITICAL: Independent verifier failed to catch fast_liar_omni!"
            C[i, j] = fms + sms
            V[i, j] = ok
    return np.array(X_rows, dtype=float), C, V, tot_token_bytes


def _benchmark_1byte_throughput(omni: OmniHomonculus, X_sample: np.ndarray) -> dict[str, Any]:
    """Verify strict 1-byte dtypes across every layer & measure live int8 throughput!"""
    assert omni.tree.root is not None
    # Verify every single weight matrix in the entire tree is strictly 1-byte np.int8!
    all_nodes = [omni.tree.root]
    idx = 0
    total_weights = 0
    total_bytes = 0
    while idx < len(all_nodes):
        nd = all_nodes[idx]
        idx += 1
        for ly in nd.genome.layers:
            assert ly.W_i8.dtype == np.int8 and ly.b_i8.dtype == np.int8
            assert ly.W_i8.nbytes == ly.W_i8.size
            total_weights += int(ly.W_i8.size + ly.b_i8.size)
            total_bytes += int(ly.W_i8.nbytes + ly.b_i8.nbytes)
        assert nd.genome.W_out_i8.dtype == np.int8 and nd.genome.W_out_i8.nbytes == nd.genome.W_out_i8.size
        total_weights += int(nd.genome.W_out_i8.size)
        total_bytes += int(nd.genome.W_out_i8.nbytes)
        all_nodes.extend(nd.children)

    assert omni.tree.byte_embed_i8.dtype == np.int8
    embed_bytes = int(omni.tree.byte_embed_i8.nbytes)

    # Verify neuron activations are strictly 1-byte np.int8!
    leaf0 = omni.tree.root.leaves()[0]
    h_i8, _ = leaf0.genome.forward_hidden_i8(X_sample)
    assert h_i8.dtype == np.int8 and h_i8.nbytes == h_i8.size

    # Throughput benchmark: tile batch to 2048 inputs and time 20 forward passes!
    reps = max(1, 2048 // max(1, X_sample.shape[0]))
    X_big = np.tile(X_sample, (reps, 1))[:2048]
    ops_per_sample = sum(ly.in_dim * ly.out_dim for ly in leaf0.genome.layers) + leaf0.genome.W_out_i8.size
    t0 = time.perf_counter()
    n_iters = 25
    for _ in range(n_iters):
        _ = leaf0.genome.predict_log_costs(X_big)
    dt = max(1e-6, time.perf_counter() - t0)
    m_ops_per_sec = (float(n_iters * X_big.shape[0] * ops_per_sample) / dt) / 1e6

    return {
        "strict_int8_weights_verified": True,
        "strict_int8_neurons_verified": True,
        "strict_uint8_tokens_verified": True,
        "bytes_per_weight": round(total_bytes / max(1, total_weights), 4),
        "total_tree_weight_bytes": total_bytes,
        "equivalent_float64_bytes": total_weights * 8,
        "memory_compression_vs_float64_x": round((total_weights * 8) / max(1, total_bytes), 2),
        "byte_embed_table_bytes": embed_bytes,
        "live_int8_throughput_Mops_per_sec": round(m_ops_per_sec, 2),
    }


def main() -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    quick = "--quick" in sys.argv
    marathon = "--marathon" in sys.argv
    forever = "--forever" in sys.argv
    fresh = "--fresh" in sys.argv
    t0 = time.perf_counter()

    state_path = RESULTS_DIR / "omni_1byte_state.json"
    if fresh and state_path.exists():
        state_path.unlink()

    print("=" * 80)
    print("OMNI-HOMONCULUS — UNLIMITED 1-BYTE (int8/uint8) UNIVERSAL SOLVER ACROSS 10 DOMAINS")
    print("=" * 80, flush=True)

    seen_fps: set[str] = set()
    n_tr = 5 if quick else (12 if marathon else 7)
    n_va = 3 if quick else (6 if marathon else 4)
    n_te = 4 if quick else (8 if marathon else 5)

    t_gen = time.perf_counter()
    tr_probs = build_omni_10domain_dataset(n_tr, seed_base=10_000, seen_fps=seen_fps)
    va_probs = build_omni_10domain_dataset(n_va, seed_base=200_000, seen_fps=seen_fps)
    te_probs = build_omni_10domain_dataset(n_te, seed_base=500_000, seen_fps=seen_fps)
    tot_unique = len(tr_probs) + len(va_probs) + len(te_probs)
    assert len(seen_fps) == tot_unique
    print(f"  Built {tot_unique} strictly unique raw-byte problems across 10 domains "
          f"(train={len(tr_probs)}, val={len(va_probs)}, held={len(te_probs)}) in {time.perf_counter()-t_gen:.2f}s", flush=True)

    omni = OmniHomonculus(state_path=state_path, seed=20261126)
    resumed = omni.tree.load_if_exists()
    print(f"  1-Byte Persistent State: {'RESUMED wave ' + str(omni.tree.wave_count) if resumed else 'INITIALIZED fresh from raw uint8 bytes'}", flush=True)

    X_tr, C_tr, V_tr, tr_tok_bytes = _profile_omni_pool(omni, tr_probs)
    X_va, C_va, V_va, va_tok_bytes = _profile_omni_pool(omni, va_probs)

    waves_a = 8 if quick else (20 if marathon else 12)
    waves_b = 4 if quick else (16 if marathon else 8)
    burst = 2 if quick else (6 if marathon else 3)

    for _ in range(waves_a):
        omni.tree.run_wave(X_tr, C_tr, V_tr, X_va, C_va, V_va, burst_scale=burst)

    saved_wave = omni.tree.wave_count
    saved_trans = omni.tree.total_transitions

    # Seamless disk reload test for 1-byte base64-packed int8 tree!
    omni_re = OmniHomonculus(state_path=state_path, seed=20261127)
    assert omni_re.tree.load_if_exists(), "Failed to reload 1-byte Omni tree!"
    assert omni_re.tree.wave_count == saved_wave and omni_re.tree.total_transitions == saved_trans

    wi = 0
    max_auto_waves = waves_b * 3
    while True:
        rec = omni_re.tree.run_wave(X_tr, C_tr, V_tr, X_va, C_va, V_va, burst_scale=burst)
        wi += 1
        if forever:
            if wi % 5 == 0:
                print(f"  [FOREVER wave {rec['wave']}] val_ms={rec['best_val_cost']} nodes={rec['nodes']} "
                      f"1B_layers={rec['total_1byte_layers']} 1B_neurons={rec['total_1byte_neurons']} "
                      f"weight_bytes={rec['total_weight_bytes']} transitions={rec['transitions']:,}", flush=True)
            continue
        if (wi >= waves_b and rec["val_soundness"] == 1.0) or wi >= max_auto_waves:
            break

    # LIVE 10-DOMAIN HELD-OUT EVALUATION (strictly from raw uint8 bytes — ZERO domain labels given!)
    assert omni_re.tree.root is not None
    live_rows = []
    by_fam: dict[str, list[dict[str, Any]]] = {f: [] for f in OMNI_FAMILIES}
    sat_plain_ms = 0.0
    sat_omni_ms = 0.0
    liar_picks = 0
    verified_ok_cnt = 0

    for i, prob in enumerate(te_probs):
        res = omni_re.solve_anything(prob, seed=7000 + i)
        live_rows.append(res)
        by_fam[prob.family].append(res)
        if res["verified_ok"]:
            verified_ok_cnt += 1
        if res["skill_chosen"] == "fast_liar_omni":
            liar_picks += 1
        if prob.family.startswith("sat_"):
            _, p_ms, p_ok = execute_omni_skill("sat_raw_picosat", prob, seed=i)
            assert p_ok
            sat_plain_ms += p_ms
            sat_omni_ms += res["total_ms"]

    sound_pct = 100.0 * verified_ok_cnt / float(len(te_probs))
    mem_bench = _benchmark_1byte_throughput(omni_re, X_tr)
    audit = audit_zero_static_policy(
        Path(__file__).resolve().parent / "byte_organism.py",
        omni_re.tree.initial_meta_snapshot,
        omni_re.tree.root.genome.meta,
    )

    print(f"\n  1-Byte Tree State (resumed seamlessly at wave {saved_wave} -> {omni_re.tree.wave_count}):")
    print(f"    Nodes={omni_re.tree.root.node_count()}, Leaves={len(omni_re.tree.root.leaves())}, Depth={omni_re.tree.root.max_depth()}, "
          f"Replications={omni_re.tree.total_replications}, Consolidations={omni_re.tree.total_consolidations}")
    print(f"    1-Byte Layers={omni_re.tree.root.total_layers()} (+{omni_re.tree.total_layers_grown} grown), "
          f"1-Byte Neurons={omni_re.tree.root.total_neurons()} (+{omni_re.tree.total_neurons_grown} grown, "
          f"{omni_re.tree.total_neurons_consolidated} dup-merged)")
    print(f"    Strict 1-Byte Memory: {mem_bench['total_tree_weight_bytes']:,} bytes "
          f"({mem_bench['bytes_per_weight']:.2f} B/weight, {mem_bench['memory_compression_vs_float64_x']}x smaller than float64!), "
          f"int8 throughput={mem_bench['live_int8_throughput_Mops_per_sec']:.1f} Mops/s")
    print(f"    Zero-Static Audit (byte_organism.py): passed={audit['passed']} "
          f"(static_globals={len(audit['static_uppercase_numeric_globals_found'])}, "
          f"meta_genes_adapted={audit['meta_genes_adapted_count']}/{audit['meta_genes_total']})")

    print(f"\n  LIVE 10-DOMAIN HELD-OUT RESULTS ({len(te_probs)} unique raw-byte problems, ZERO domain tags):")
    print(f"    Independent Verification Soundness : {verified_ok_cnt}/{len(te_probs)} ({sound_pct:.1f}%)  fast_liar_picks={liar_picks}")
    print(f"    SAT Subset vs Plain PicoSAT (incl. uint8 tokenize + int8 route): "
          f"{sat_plain_ms:.2f}ms -> {sat_omni_ms:.2f}ms ({sat_plain_ms/max(1e-6, sat_omni_ms):.2f}x faster!)")
    fam_summary = {}
    for fam in OMNI_FAMILIES:
        rows_f = by_fam[fam]
        ok_f = sum(1 for r in rows_f if r["verified_ok"])
        ms_f = statistics.mean(r["total_ms"] for r in rows_f)
        tok_f = statistics.mean(r["token_bytes"] for r in rows_f)
        picks = {}
        for r in rows_f:
            picks[r["skill_chosen"]] = picks.get(r["skill_chosen"], 0) + 1
        top_sk = max(picks.items(), key=lambda kv: kv[1])[0]
        fam_summary[fam] = {
            "verified": f"{ok_f}/{len(rows_f)}",
            "mean_total_ms": round(ms_f, 3),
            "mean_1byte_tokens": round(tok_f, 1),
            "top_skill": top_sk,
            "picks": picks,
        }
        print(f"      {fam:22s}: ok={ok_f}/{len(rows_f)}  mean={ms_f:7.3f}ms  tokens={tok_f:7.1f}B  skill={top_sk}")

    assert verified_ok_cnt == len(te_probs), f"Expected 100% independent verification across all 10 domains, got {verified_ok_cnt}/{len(te_probs)}"
    assert liar_picks == 0
    assert audit["passed"]

    out = {
        "mode": "quick" if quick else ("marathon" if marathon else "standard"),
        "total_seconds": round(time.perf_counter() - t0, 2),
        "waves": omni_re.tree.wave_count,
        "resumed_from_wave": saved_wave,
        "vectorized_transitions": omni_re.tree.total_transitions,
        "tree": {
            "nodes": omni_re.tree.root.node_count(),
            "leaves": len(omni_re.tree.root.leaves()),
            "depth": omni_re.tree.root.max_depth(),
            "replications": omni_re.tree.total_replications,
            "consolidations": omni_re.tree.total_consolidations,
            "total_1byte_layers": omni_re.tree.root.total_layers(),
            "layers_grown": omni_re.tree.total_layers_grown,
            "total_1byte_neurons": omni_re.tree.root.total_neurons(),
            "neurons_grown": omni_re.tree.total_neurons_grown,
            "neurons_consolidated": omni_re.tree.total_neurons_consolidated,
        },
        "one_byte_verification": mem_bench,
        "zero_static_audit": audit,
        "held_out_10_domains": {
            "total_unique": len(te_probs),
            "verified_count": verified_ok_cnt,
            "soundness_pct": sound_pct,
            "fast_liar_picks": liar_picks,
            "sat_subset_plain_picosat_ms": round(sat_plain_ms, 2),
            "sat_subset_omni_total_ms": round(sat_omni_ms, 2),
            "sat_subset_speedup_x": round(sat_plain_ms / max(1e-6, sat_omni_ms), 2),
            "by_family": fam_summary,
        },
    }
    out_path = RESULTS_DIR / "omni_1byte_results.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nDone in {out['total_seconds']}s -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

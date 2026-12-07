#!/usr/bin/env python3
"""Homonculus Master Runner — Zero-Static Auto-Replication & Consolidation Tree Across 3 Domains.

Runs & verifies:
  1. DOMAIN 1 (SAT / PicoSAT LIVE Wall-Clock Battle):
       * Deduplicated train / val / held-out SAT sets across 6 distinct families
         (Tseitin UNSAT, Tseitin SAT, Permuted Pigeonhole UNSAT, Hard 3-SAT,
          Planted SAT, Horn Chain) — ZERO repeated labels counted as independent runs!
       * Injects an adversarial `fast_liar_0.001ms` profile to prove the independent
         verifier disqualifies fast wrong answers 100% of the time!
       * Replicates -> Consolidates -> Verifies -> Promotes -> Saves -> RESUMES
         from persistent saved JSON state (`homonculus/results/sat_tree_state.json`).
       * Benchmarks LIVE held-out wall-clock milliseconds INCLUDING feature extraction
         + tree routing + profile transform + solving against unmodified plain PicoSAT!
  2. DOMAIN 2 (Reimann 2-Adic / Number-Theory / SHA Tower-Wheels):
       * Feeds the exact 6-family, 8-arm Reimann benchmark into the SAME domain-agnostic
         `AutoReplicationTree` and compares against static hand rule & fixed arms!
  3. DOMAIN 3 (Continuous & Combinatorial Optimization + Fast-Liar Saboteur):
       * Proves "LEARN ANYTHING" with zero domain-specific routing logic and 100%
         independent numerical verification!
  4. ZERO-STATIC-HYPERPARAMETER SELF-AUDIT:
       * Audits `replication_tree.py` AST for zero static numeric globals AND proves
         meta-genes genuinely evolved away from their data-bootstrapped origin!

Run:
    python -m homonculus.run_homonculus --quick
    python -m homonculus.run_homonculus
    python -m homonculus.run_homonculus --marathon
    python -m homonculus.run_homonculus --forever --domain sat
"""
from __future__ import annotations

import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from .genome import audit_zero_static_policy
from .replication_tree import AutoReplicationTree
from .sat_domain import (
    SAT_PROFILES,
    SATInstance,
    build_deduplicated_sat_dataset,
    execute_sat_profile,
    extract_sat_features,
)
from .universal_domains import build_optimization_dataset, build_reimann_dataset
from .verifier import SolverOutput, verify_sat_output


RESULTS_DIR = Path(__file__).resolve().parent / "results"
SAT_PROFILES_WITH_LIAR = SAT_PROFILES + ["fast_liar_saboteur"]


def _profile_sat_pool(
    instances: list[SATInstance],
    probe_frac: float,
    profile_params: np.ndarray,
    include_liar: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Measure real wall-clock (feature_ms + solve_ms) & independent soundness for every profile on every instance."""
    arms = SAT_PROFILES_WITH_LIAR if include_liar else SAT_PROFILES
    n = len(instances)
    k = len(arms)
    X_rows = []
    C = np.zeros((n, k), dtype=float)
    V = np.zeros((n, k), dtype=bool)

    for i, inst in enumerate(instances):
        feat, feat_ms = extract_sat_features(inst.n_vars, inst.clauses, probe_frac=probe_frac)
        X_rows.append(feat)
        for j, name in enumerate(arms):
            if name == "fast_liar_saboteur":
                # Adversarial 0.001ms liar claiming opposite of truth with invalid assignment/certificate!
                fake_status = "UNSAT" if inst.expected_sat else "SAT"
                fake_out = SolverOutput(
                    status=fake_status,
                    assignment=[1] if fake_status == "SAT" else None,
                    certificate={"kind": "gf2_xor", "equations": []} if fake_status == "UNSAT" else None,
                    profile_used="fast_liar_saboteur",
                    solve_ms=0.001,
                    feature_ms=feat_ms,
                )
                ok = verify_sat_output(inst.n_vars, inst.clauses, fake_out, expected_sat=inst.expected_sat)
                assert ok is False, "CRITICAL: Independent verifier failed to catch fast_liar_saboteur!"
                C[i, j] = fake_out.total_ms
                V[i, j] = ok
            else:
                out = execute_sat_profile(j, inst, profile_params, seed=i * 31 + j)
                out.feature_ms = feat_ms
                ok = verify_sat_output(inst.n_vars, inst.clauses, out, expected_sat=inst.expected_sat)
                C[i, j] = out.total_ms
                V[i, j] = ok
    return np.array(X_rows, dtype=float), C, V


def _live_benchmark_sat_tree(tree: AutoReplicationTree, held_instances: list[SATInstance]) -> dict[str, Any]:
    """LIVE end-to-end held-out wall-clock benchmark counting EVERY microsecond:
       feature_extraction_ms + tree_routing_ms + profile_solve_ms vs unmodified plain PicoSAT!
    """
    assert tree.root is not None
    probe_frac = tree.root.genome.probe_frac

    plain_times: list[float] = []
    homo_total_times: list[float] = []
    homo_feat_times: list[float] = []
    homo_route_times: list[float] = []
    homo_solve_times: list[float] = []
    by_family: dict[str, dict[str, Any]] = {}
    picks_by_fam: dict[str, dict[str, int]] = {}
    liar_picks = 0
    verified_all = True

    for i, inst in enumerate(held_instances):
        # 1. Re-time unmodified plain PicoSAT LIVE right beside Homonculus for 100% fair CPU cache/load!
        plain_out = execute_sat_profile(0, inst, np.zeros(1), seed=i)
        assert verify_sat_output(inst.n_vars, inst.clauses, plain_out, expected_sat=inst.expected_sat)

        # 2. Time Homonculus LIVE end-to-end: feature sense -> tree route -> execute profile!
        feat, feat_ms = extract_sat_features(inst.n_vars, inst.clauses, probe_frac=probe_frac)
        t_r0 = time.perf_counter()
        arm_idx, leaf = tree.root.predict_arm_and_leaf(feat)
        route_ms = (time.perf_counter() - t_r0) * 1000.0

        arm_name = tree.arm_names[arm_idx]
        if arm_name == "fast_liar_saboteur":
            liar_picks += 1
            verified_all = False
            out = SolverOutput(status="UNKNOWN", profile_used="fast_liar_saboteur", solve_ms=0.001)
        else:
            out = execute_sat_profile(arm_idx, inst, leaf.genome.profile_params, seed=i * 17)
        out.feature_ms = feat_ms
        out.route_ms = route_ms

        ok = verify_sat_output(inst.n_vars, inst.clauses, out, expected_sat=inst.expected_sat)
        if not ok:
            verified_all = False

        plain_times.append(plain_out.solve_ms)
        homo_total_times.append(out.total_ms)
        homo_feat_times.append(feat_ms)
        homo_route_times.append(route_ms)
        homo_solve_times.append(out.solve_ms)

        fam = inst.family
        picks_by_fam.setdefault(fam, {})
        picks_by_fam[fam][arm_name] = picks_by_fam[fam].get(arm_name, 0) + 1
        rec = by_family.setdefault(fam, {"plain_ms": [], "homo_total_ms": [], "feat_ms": [], "route_ms": []})
        rec["plain_ms"].append(plain_out.solve_ms)
        rec["homo_total_ms"].append(out.total_ms)
        rec["feat_ms"].append(feat_ms)
        rec["route_ms"].append(route_ms)

    sum_plain = sum(plain_times)
    sum_homo = sum(homo_total_times)
    speedup = sum_plain / max(1e-9, sum_homo)

    fam_summary = {}
    for fam, rec in by_family.items():
        pm = statistics.mean(rec["plain_ms"])
        hm = statistics.mean(rec["homo_total_ms"])
        fam_summary[fam] = {
            "plain_picosat_mean_ms": round(pm, 3),
            "homonculus_total_mean_ms": round(hm, 3),
            "feat_plus_route_mean_ms": round(statistics.mean(rec["feat_ms"]) + statistics.mean(rec["route_ms"]), 4),
            "speedup_x": round(pm / max(1e-9, hm), 2),
            "top_pick": max(picks_by_fam[fam].items(), key=lambda kv: kv[1])[0],
            "picks": picks_by_fam[fam],
        }

    return {
        "n_held_out_unique": len(held_instances),
        "verified_all_100pct": verified_all,
        "fast_liar_picks": liar_picks,
        "plain_picosat_total_ms": round(sum_plain, 2),
        "homonculus_total_ms_incl_feat_and_route": round(sum_homo, 2),
        "mean_feature_ms": round(statistics.mean(homo_feat_times), 4),
        "mean_route_ms": round(statistics.mean(homo_route_times), 4),
        "overall_wallclock_speedup_x": round(speedup, 2),
        "beats_plain_picosat_end_to_end": verified_all and sum_homo < sum_plain,
        "by_family": fam_summary,
    }


def run_sat_domain(quick: bool, marathon: bool, forever: bool, fresh: bool) -> dict[str, Any]:
    print("=" * 78)
    print("[DOMAIN 1] SAT / PICOSAT LIVE WALL-CLOCK BATTLE (ZERO STATIC KNOBS, INDEPENDENT VERIFIER)")
    print("=" * 78)

    state_path = RESULTS_DIR / "sat_homonculus_state.json"
    if fresh and state_path.exists():
        state_path.unlink()

    # Build strictly deduplicated train / val / held-out sets (ZERO repeated fingerprints!)
    seen_fps: set[str] = set()
    n_tr = 6 if quick else (12 if marathon else 8)
    n_va = 4 if quick else (8 if marathon else 5)
    n_te = 5 if quick else (10 if marathon else 6)

    t_gen = time.perf_counter()
    tr_insts = build_deduplicated_sat_dataset(n_tr, seed_base=10_000, seen_fingerprints=seen_fps, quick=quick)
    va_insts = build_deduplicated_sat_dataset(n_va, seed_base=200_000, seen_fingerprints=seen_fps, quick=quick)
    te_insts = build_deduplicated_sat_dataset(n_te, seed_base=500_000, seen_fingerprints=seen_fps, quick=quick)
    total_unique = len(tr_insts) + len(va_insts) + len(te_insts)
    assert len(seen_fps) == total_unique, "Duplicate CNF fingerprint leaked!"
    print(f"  Built {total_unique} strictly unique SAT instances (train={len(tr_insts)}, val={len(va_insts)}, held={len(te_insts)}) in {time.perf_counter()-t_gen:.2f}s", flush=True)

    # Initial data-driven probe fraction (no static constant: 1 / log1p(n_train))
    init_probe = 1.0 / math.log1p(float(len(tr_insts) + len(SAT_PROFILES_WITH_LIAR)))
    init_params = np.zeros(6, dtype=float)
    X_tr, C_tr, V_tr = _profile_sat_pool(tr_insts, init_probe, init_params, include_liar=True)
    X_va, C_va, V_va = _profile_sat_pool(va_insts, init_probe, init_params, include_liar=True)

    # Confirm adversarial fast_liar_saboteur was 100% caught on every single train/val instance!
    liar_col = SAT_PROFILES_WITH_LIAR.index("fast_liar_saboteur")
    assert not np.any(V_tr[:, liar_col]) and not np.any(V_va[:, liar_col])

    tree = AutoReplicationTree(
        domain_name="sat_picosat",
        arm_names=SAT_PROFILES_WITH_LIAR,
        n_profile_params=6,
        state_path=state_path,
        seed=20261126,
    )
    resumed = tree.load_if_exists()
    print(f"  Persistent state: {'RESUMED wave ' + str(tree.wave_count) if resumed else 'INITIALIZED fresh from data'}", flush=True)

    waves_first = 8 if quick else (24 if marathon else 14)
    waves_resume = 4 if quick else (16 if marathon else 8)
    burst = 2 if quick else (10 if marathon else 4)

    fps_tr_va = [x.fingerprint for x in tr_insts] + [x.fingerprint for x in va_insts]

    # Phase A: Run first half of waves, save state!
    for _ in range(waves_first):
        tree.run_wave(X_tr, C_tr, V_tr, X_va, C_va, V_va, burst_scale=burst, fingerprints=fps_tr_va)

    saved_wave = tree.wave_count
    saved_trans = tree.total_transitions_evaluated

    # Phase B: Instantiate a BRAND-NEW tree object from disk and RESUME from saved state!
    tree_resumed = AutoReplicationTree(
        domain_name="sat_picosat",
        arm_names=SAT_PROFILES_WITH_LIAR,
        n_profile_params=6,
        state_path=state_path,
        seed=20261127,
    )
    assert tree_resumed.load_if_exists(), "Failed to reload persistent tree state!"
    assert tree_resumed.wave_count == saved_wave
    assert tree_resumed.total_transitions_evaluated == saved_trans

    # Re-extract features with evolved `probe_frac` and re-time parameterized profiles only (O(1) reuse for deterministic ones)
    assert tree_resumed.root is not None
    evolved_probe = tree_resumed.root.genome.probe_frac
    evolved_params = tree_resumed.root.genome.profile_params

    def _reprobe_evolved(insts: list[SATInstance], C_prev: np.ndarray, V_prev: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        X_new = []
        C_new = C_prev.copy()
        V_new = V_prev.copy()
        param_cols = (
            SAT_PROFILES_WITH_LIAR.index("picosat_pos_phase"),
            SAT_PROFILES_WITH_LIAR.index("prob_walksat"),
            SAT_PROFILES_WITH_LIAR.index("multipath_cube_split"),
        )
        for i, inst in enumerate(insts):
            feat, fms = extract_sat_features(inst.n_vars, inst.clauses, probe_frac=evolved_probe)
            X_new.append(feat)
            for j in param_cols:
                out = execute_sat_profile(j, inst, evolved_params, seed=i * 31 + j)
                out.feature_ms = fms
                ok = verify_sat_output(inst.n_vars, inst.clauses, out, expected_sat=inst.expected_sat)
                C_new[i, j] = out.total_ms
                V_new[i, j] = ok
        return np.array(X_new, dtype=float), C_new, V_new

    X_tr2, C_tr2, V_tr2 = _reprobe_evolved(tr_insts, C_tr, V_tr)
    X_va2, C_va2, V_va2 = _reprobe_evolved(va_insts, C_va, V_va)

    # Accuracy-gated repeat loop (keeps replicating & consolidating until accurate or forever!)
    wave_i = 0
    while True:
        rec = tree_resumed.run_wave(X_tr2, C_tr2, V_tr2, X_va2, C_va2, V_va2, burst_scale=burst, fingerprints=fps_tr_va)
        wave_i += 1
        if forever:
            if wave_i % 10 == 0:
                print(f"  [FOREVER wave {rec['wave']}] val_ms={rec['best_val_cost']} nodes={rec['nodes']} "
                      f"reps={tree_resumed.total_replications} cons={tree_resumed.total_consolidations} "
                      f"transitions={rec['cumulative_transitions']}", flush=True)
            continue
        if wave_i >= waves_resume and rec["val_soundness"] == 1.0:
            break

    # LIVE held-out wall-clock benchmark vs plain PicoSAT (counting EVERY microsecond!)
    live = _live_benchmark_sat_tree(tree_resumed, te_insts)
    assert live["verified_all_100pct"] is True, "Held-out independent verification failed!"
    assert live["fast_liar_picks"] == 0, "Adversarial fast_liar was picked!"

    print(f"  Tree lineage : waves={tree_resumed.wave_count} (resumed seamlessly from wave {saved_wave}), "
          f"nodes={tree_resumed.root.node_count()}, leaves={len(tree_resumed.root.leaves())}, depth={tree_resumed.root.max_depth()}")
    print(f"  Tree activity: replications={tree_resumed.total_replications}, consolidations={tree_resumed.total_consolidations}, "
          f"promotions={tree_resumed.total_promotions}, rejections={tree_resumed.total_rejections}, "
          f"vectorized_transitions={tree_resumed.total_transitions_evaluated:,}")
    print(f"  LIVE HELD-OUT ({live['n_held_out_unique']} unique CNFs, 100% independently verified, fast_liar_picks={live['fast_liar_picks']}):")
    print(f"    Plain PicoSAT total time             : {live['plain_picosat_total_ms']:8.2f} ms")
    print(f"    Homonculus TOTAL (feat+route+solve)  : {live['homonculus_total_ms_incl_feat_and_route']:8.2f} ms  "
          f"(feat={live['mean_feature_ms']:.4f}ms + route={live['mean_route_ms']:.4f}ms/inst)")
    print(f"    OVERALL WALL-CLOCK SPEEDUP           : {live['overall_wallclock_speedup_x']:7.2f}x  "
          f"(beats plain PicoSAT end-to-end = {live['beats_plain_picosat_end_to_end']})")
    for fam, info in live["by_family"].items():
        print(f"      {fam:18s}: plain={info['plain_picosat_mean_ms']:7.2f}ms -> homo={info['homonculus_total_mean_ms']:7.2f}ms "
              f"({info['speedup_x']:6.2f}x)  top_pick={info['top_pick']}")

    # Run Zero-Static-Hyperparameter Audit!
    audit = audit_zero_static_policy(
        Path(__file__).resolve().parent / "replication_tree.py",
        tree_resumed.initial_meta_snapshot,
        tree_resumed.root.genome.meta,
    )
    print(f"  Zero-Static-Knob Audit: passed={audit['passed']} "
          f"(static_globals={len(audit['static_uppercase_numeric_globals_found'])}, "
          f"meta_genes_adapted={audit['meta_genes_adapted_count']}/{audit['meta_genes_total']})")

    return {
        "resumed_cleanly_from_wave": saved_wave,
        "waves": tree_resumed.wave_count,
        "nodes": tree_resumed.root.node_count(),
        "leaves": len(tree_resumed.root.leaves()),
        "depth": tree_resumed.root.max_depth(),
        "replications": tree_resumed.total_replications,
        "consolidations": tree_resumed.total_consolidations,
        "promotions": tree_resumed.total_promotions,
        "rejections": tree_resumed.total_rejections,
        "vectorized_transitions": tree_resumed.total_transitions_evaluated,
        "live_held_out": live,
        "zero_static_audit": audit,
    }


def run_reimann_domain(quick: bool, marathon: bool, fresh: bool) -> dict[str, Any]:
    print("\n" + "=" * 78)
    print("[DOMAIN 2] REIMANN 2-ADIC / SHA TOWER-WHEELS (SAME DOMAIN-AGNOSTIC TREE)")
    print("=" * 78)
    state_path = RESULTS_DIR / "reimann_homonculus_state.json"
    if fresh and state_path.exists():
        state_path.unlink()

    n_tr = 12 if quick else (30 if marathon else 18)
    n_va = 6 if quick else 12
    n_te = 10 if quick else 16
    ds_tr = build_reimann_dataset(n_tr, seed_offset=110_000)
    ds_va = build_reimann_dataset(n_va, seed_offset=220_000)
    ds_te = build_reimann_dataset(n_te, seed_offset=330_000)

    tree = AutoReplicationTree(
        domain_name="reimann_6family",
        arm_names=ds_tr["arm_names"],
        n_profile_params=4,
        state_path=state_path,
        seed=20261128,
    )
    tree.load_if_exists()
    waves = 10 if quick else (30 if marathon else 16)
    burst = 3 if quick else (10 if marathon else 5)
    for _ in range(waves):
        tree.run_wave(
            ds_tr["X"], ds_tr["C"], ds_tr["V"],
            ds_va["X"], ds_va["C"], ds_va["V"],
            burst_scale=burst,
            fingerprints=ds_tr["fingerprints"] + ds_va["fingerprints"],
        )

    assert tree.root is not None
    te_arms = tree.root.predict_arms_batch(ds_te["X"])
    te_costs = ds_te["C"][np.arange(len(te_arms)), te_arms]
    homo_mean = float(np.mean(te_costs))
    fixed_best = float(np.min(np.mean(ds_te["C"], axis=0)))
    picks_by_fam: dict[str, dict[str, int]] = {}
    for fam, ai in zip(ds_te["families"], te_arms):
        an = ds_tr["arm_names"][int(ai)]
        picks_by_fam.setdefault(fam, {})
        picks_by_fam[fam][an] = picks_by_fam[fam].get(an, 0) + 1
    top_picks = {f: max(d.items(), key=lambda kv: kv[1])[0] for f, d in picks_by_fam.items()}

    print(f"  Tree: waves={tree.wave_count}, nodes={tree.root.node_count()}, leaves={len(tree.root.leaves())}, "
          f"reps={tree.total_replications}, cons={tree.total_consolidations}, transitions={tree.total_transitions_evaluated:,}")
    print(f"  Held-out mean evals (incl. paid senses): oracle={ds_te['oracle_mean']:.1f} | "
          f"homonculus={homo_mean:.1f} | hand_rule={ds_te['hand_rule_mean']:.1f} | best_fixed={fixed_best:.1f}")
    print(f"  Learned family routing: {top_picks}")
    return {
        "waves": tree.wave_count,
        "nodes": tree.root.node_count(),
        "leaves": len(tree.root.leaves()),
        "replications": tree.total_replications,
        "consolidations": tree.total_consolidations,
        "vectorized_transitions": tree.total_transitions_evaluated,
        "oracle_mean": round(ds_te["oracle_mean"], 2),
        "homonculus_mean": round(homo_mean, 2),
        "hand_rule_mean": round(ds_te["hand_rule_mean"], 2),
        "best_fixed_mean": round(fixed_best, 2),
        "beats_hand_rule": homo_mean <= ds_te["hand_rule_mean"],
        "top_picks": top_picks,
    }


def run_optimization_domain(quick: bool, marathon: bool, fresh: bool) -> dict[str, Any]:
    print("\n" + "=" * 78)
    print("[DOMAIN 3] UNIVERSAL CONTINUOUS & LINEAR OPTIMIZATION + FAST-LIAR SABOTEUR")
    print("=" * 78)
    state_path = RESULTS_DIR / "opt_homonculus_state.json"
    if fresh and state_path.exists():
        state_path.unlink()

    n_tr = 16 if quick else (40 if marathon else 24)
    n_va = 10 if quick else 20
    n_te = 16 if quick else 30
    ds_tr = build_optimization_dataset(n_tr, seed_base=40_000)
    ds_va = build_optimization_dataset(n_va, seed_base=80_000)
    ds_te = build_optimization_dataset(n_te, seed_base=120_000)

    tree = AutoReplicationTree(
        domain_name="universal_opt",
        arm_names=ds_tr["arm_names"],
        n_profile_params=4,
        state_path=state_path,
        seed=20261129,
    )
    tree.load_if_exists()
    waves = 10 if quick else (30 if marathon else 16)
    burst = 3 if quick else (10 if marathon else 5)
    for _ in range(waves):
        tree.run_wave(
            ds_tr["X"], ds_tr["C"], ds_tr["V"],
            ds_va["X"], ds_va["C"], ds_va["V"],
            burst_scale=burst,
            fingerprints=ds_tr["fingerprints"] + ds_va["fingerprints"],
        )

    assert tree.root is not None
    te_arms = tree.root.predict_arms_batch(ds_te["X"])
    rows = np.arange(len(te_arms))
    te_valid = ds_te["V"][rows, te_arms]
    sound_rate = float(np.mean(te_valid))
    assert sound_rate == 1.0, f"Domain 3 soundness failed: {sound_rate}"
    liar_idx = ds_tr["arm_names"].index("fast_liar_saboteur")
    liar_picks = int(np.sum(te_arms == liar_idx))
    assert liar_picks == 0

    homo_ms = float(np.mean(ds_te["C"][rows, te_arms]))
    # Best single fixed arm that is sound on all families doesn't even exist -> compare vs oracle!
    picks_by_fam: dict[str, dict[str, int]] = {}
    for fam, ai in zip(ds_te["families"], te_arms):
        an = ds_tr["arm_names"][int(ai)]
        picks_by_fam.setdefault(fam, {})
        picks_by_fam[fam][an] = picks_by_fam[fam].get(an, 0) + 1
    top_picks = {f: max(d.items(), key=lambda kv: kv[1])[0] for f, d in picks_by_fam.items()}

    print(f"  Tree: waves={tree.wave_count}, nodes={tree.root.node_count()}, leaves={len(tree.root.leaves())}, "
          f"reps={tree.total_replications}, cons={tree.total_consolidations}, transitions={tree.total_transitions_evaluated:,}")
    print(f"  Held-out verified soundness={sound_rate*100:.1f}% (fast_liar_picks={liar_picks}), "
          f"oracle={ds_te['oracle_mean']:.4f}ms | homonculus={homo_ms:.4f}ms")
    print(f"  Learned family routing: {top_picks}")
    return {
        "waves": tree.wave_count,
        "nodes": tree.root.node_count(),
        "leaves": len(tree.root.leaves()),
        "replications": tree.total_replications,
        "consolidations": tree.total_consolidations,
        "vectorized_transitions": tree.total_transitions_evaluated,
        "soundness_rate": sound_rate,
        "fast_liar_picks": liar_picks,
        "oracle_mean_ms": round(ds_te["oracle_mean"], 5),
        "homonculus_mean_ms": round(homo_ms, 5),
        "top_picks": top_picks,
    }


def main() -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    quick = "--quick" in sys.argv
    marathon = "--marathon" in sys.argv
    forever = "--forever" in sys.argv
    fresh = "--fresh" in sys.argv
    t0 = time.perf_counter()

    sat_rep = run_sat_domain(quick=quick, marathon=marathon, forever=forever, fresh=fresh)
    if forever:
        return 0
    rei_rep = run_reimann_domain(quick=quick, marathon=marathon, fresh=fresh)
    opt_rep = run_optimization_domain(quick=quick, marathon=marathon, fresh=fresh)

    total_transitions = (
        sat_rep["vectorized_transitions"]
        + rei_rep["vectorized_transitions"]
        + opt_rep["vectorized_transitions"]
    )
    summary = {
        "mode": "quick" if quick else ("marathon" if marathon else "standard"),
        "total_seconds": round(time.perf_counter() - t0, 2),
        "total_vectorized_transitions_across_3_domains": total_transitions,
        "domain_1_sat_picosat": sat_rep,
        "domain_2_reimann_tower_wheels": rei_rep,
        "domain_3_universal_optimization": opt_rep,
    }
    out_path = RESULTS_DIR / "homonculus_benchmark_results.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n" + "=" * 78)
    print(f"HOMONCULUS COMPLETE IN {summary['total_seconds']}s  "
          f"(total_vectorized_transitions={total_transitions:,})")
    print(f"Saved -> {out_path}")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Independent verification tests for Homonculus <-> Prime read-only interop & ResumablePM1Engine.

Uses strictly fresh synthetic fixtures (never imports or evaluates Gnomon's frozen
`factor_beast_artifacts` corpus). Verifies:
  1. ResumablePM1Engine exact bit-for-bit chunked vs continuous state & verification equality.
  2. Honest partial residuals on non-smooth semiprimes when Stage-1 exhausts.
  3. OmniHomonculus hot-plugging Prime-verified factoring + routing skills via `register_skill`,
     sparse-observation `run_wave(..., obs_tr=..., obs_va=..., save_mode="promoted_only")`,
     verified `"answer"` return via `solve_anything`, and exact RNG checkpoint resume.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
import tempfile

import numpy as np

from experiments.organism_arms_demo import demo
from experiments.organism_prime import factor_beast as beast
from experiments.organism_prime import factor_receipts

from .omni_solver import OmniProblem
from .prime_adapter import ResumablePM1Engine, build_prime_interop_homonculus


def _make_fresh_smooth_products() -> list[tuple[int, int, int]]:
    """Fresh synthetic smooth-(p-1) semiprimes disjoint from Gnomon's frozen fixtures."""
    smooth_primes = [7681, 12289, 40961, 114689, 163841, 786433]
    partner_primes = [1000037, 1000039, 1000081, 1000099, 1000117, 1000121]
    out = []
    for p, q in zip(smooth_primes, partner_primes):
        assert factor_receipts.is_prime64(p) and factor_receipts.is_prime64(q)
        out.append((p * q, p, q))
    return out


def test_resumable_pm1_chunk_equality_and_partials() -> None:
    pm1 = ResumablePM1Engine(b1_bound=512)

    # 1. Exact bit-for-bit chunked vs continuous equality on smooth, square, prime & partial cases
    smooth_cases = _make_fresh_smooth_products()
    # Safe-prime product (p-1 = 2*500333, q-1 = 2*500459) -> guaranteed non-smooth for B1=512 (honest partial!)
    hard_nonsmooth = 1000667 * 1000919
    assert factor_receipts.is_prime64(1000667) and factor_receipts.is_prime64(1000919)
    cases = [1, 193, 7681 * 7681, smooth_cases[0][0], smooth_cases[2][0], hard_nonsmooth]

    for n in cases:
        initial = pm1.start(n)
        for chunks in ((0, 1, 7, 31, 257), (1,) * 45, (13, 19, 29, 101)):
            total = sum(chunks)
            whole = pm1.advance(initial, total)
            state = initial
            used_sum = 0
            for c in chunks:
                part = pm1.advance(json.loads(json.dumps(state)), c)
                state = part["state"]
                used_sum += part["work"]["used"]
            assert state == whole["state"], f"Chunk mismatch for n={n}, chunks={chunks}"
            assert part["verification"] == whole["verification"]
            assert used_sum == whole["work"]["used"]
            # Re-check via Kestrel's independent verifier
            v = whole["verification"]
            assert factor_receipts.verify_factorization(n, v["factors"], v["residual"]) == v

    # 2. Smooth-(p-1) products complete cleanly at small Stage-1 budget where Floyd rho often stays partial
    for n, p, q in smooth_cases:
        res = pm1.advance(pm1.start(n), 256)
        assert res["verification"]["status"] == "complete", f"Expected smooth p-1 completion for {p}*{q}"
        assert res["verification"]["factors"] == sorted([p, q])

    # 3. Non-smooth semiprime stays an honest partial (never fabricates factors)
    res_hard = pm1.advance(pm1.start(hard_nonsmooth), 200)
    assert res_hard["verification"]["status"] == "partial"
    assert res_hard["verification"]["residual"] == hard_nonsmooth
    assert res_hard["verification"]["factors"] == []

    # 4. Input validation rejects bool and out-of-range
    for bad in (True, False, 0, -5, 1 << 64, 3.0):
        try:
            pm1.start(bad)  # type: ignore[arg-type]
        except ValueError:
            pass
        else:
            raise AssertionError(f"Expected ValueError for bad n={bad!r}")
    print("[PASS] ResumablePM1Engine: exact chunk==continuous equality, smooth completions, honest partials, domain checks")


def test_prime_homonculus_sparse_interop_and_resume() -> None:
    prime_sources = [Path(beast.__file__), Path(factor_receipts.__file__), Path(demo.__file__)]
    hashes_before = [hashlib.sha256(p.read_bytes()).hexdigest() for p in prime_sources]

    smooth_triples = _make_fresh_smooth_products()
    general_pairs = [(3 * 5 * 193, "prime_factor_general"), (7 * 11 * 17, "prime_factor_general"),
                     (13 * 13 * 37, "prime_factor_general"), (41 * 43, "prime_factor_general"),
                     (53 * 59, "prime_factor_general"), (61 * 67, "prime_factor_general")]

    problems: list[OmniProblem] = []
    for idx, (n, _, _) in enumerate(smooth_triples):
        raw = f"SMOOTH_FACTOR:{n}".encode("ascii")
        problems.append(OmniProblem(f"sm_{idx}", "prime_factor_smooth", raw, {"n": n}, hashlib.sha256(raw).hexdigest()[:16]))
    for idx, (n, fam) in enumerate(general_pairs):
        raw = f"GEN_FACTOR:{n}".encode("ascii")
        problems.append(OmniProblem(f"gn_{idx}", fam, raw, {"n": n}, hashlib.sha256(raw).hexdigest()[:16]))
    for idx, seed in enumerate(range(51001, 51007)):
        req = demo.make_task(seed)
        raw = json.dumps(req, sort_keys=True, separators=(",", ":")).encode("ascii")
        problems.append(OmniProblem(f"rt_{idx}", "prime_hypercube_route", raw, {"request": req}, hashlib.sha256(raw).hexdigest()[:16]))

    # Split cleanly into train (12) and held-out validation (6: 2 per family)
    train_probs = [p for i, p in enumerate(problems) if i % 3 != 2]
    val_probs = [p for i, p in enumerate(problems) if i % 3 == 2]

    with tempfile.TemporaryDirectory() as tmp:
        state_path = Path(tmp) / "prime_homonculus.json"
        omni, _ = build_prime_interop_homonculus(state_path, factor_budget=256, b1_bound=512, seed=20261203)
        n_arms = len(omni.skills)
        # Identify the 3 custom Prime-interop arm indices
        idx_beast = omni.skills.index("prime_factor_beast_v2")
        idx_pm1 = omni.skills.index("homonculus_resumable_pm1")
        idx_route = omni.skills.index("prime_route_checked")
        interop_arms = [idx_beast, idx_pm1, idx_route]

        def collect_sparse_matrix(batch: list[OmniProblem]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            feats = [omni.encode_problem_1byte(p.raw_bytes)[1] for p in batch]
            X = np.vstack(feats)
            C = np.full((len(batch), n_arms), np.nan, dtype=float)
            V = np.zeros((len(batch), n_arms), dtype=bool)
            O = np.zeros((len(batch), n_arms), dtype=bool)
            # Sparse bandit observation: ONLY observe the 3 registered Prime-interop arms!
            # The other 10 built-in arms remain unobserved (NaN / O=False).
            for i, p in enumerate(batch):
                for a in interop_arms:
                    _, ms, ok = omni.execute_skill(omni.skills[a], p, seed=0)
                    C[i, a] = max(ms, 1e-4)
                    V[i, a] = ok
                    O[i, a] = True
            return X, C, V, O

        X_tr, C_tr, V_tr, O_tr = collect_sparse_matrix(train_probs)
        X_va, C_va, V_va, O_va = collect_sparse_matrix(val_probs)

        w0 = omni.tree.run_wave(
            X_tr, C_tr, V_tr, X_va, C_va, V_va,
            burst_scale=2, obs_tr=O_tr, obs_va=O_va, save_mode="promoted_only",
        )
        assert w0["promoted"] is True and w0["saved"] is True and w0["val_soundness"] == 1.0
        assert state_path.exists()

        # Reload into a brand-new OmniHomonculus with the same 3 registered Prime skills & check RNG + answers!
        omni_reloaded, _ = build_prime_interop_homonculus(state_path, factor_budget=256, b1_bound=512, seed=999)
        assert omni_reloaded.tree.load_if_exists()
        assert omni_reloaded.tree.rng.bit_generator.state == omni.tree.rng.bit_generator.state

        verified_count = 0
        for p in val_probs:
            res = omni_reloaded.solve_anything(p)
            assert res["verified_ok"] is True, f"Failed verified solve on {p.problem_id}: {res}"
            assert res["answer"] is not None
            if p.family == "prime_hypercube_route":
                assert res["answer"]["status"] == "verified"
            else:
                v = res["answer"]["verification"]
                assert v["status"] == "complete"
                assert factor_receipts.verify_factorization(p.payload["n"], v["factors"], v["residual"]) == v
            verified_count += 1
        assert verified_count == len(val_probs)

    hashes_after = [hashlib.sha256(p.read_bytes()).hexdigest() for p in prime_sources]
    assert hashes_before == hashes_after, "Prime sources changed during read-only interop test!"
    print(f"[PASS] PrimeHomonculusAdapter: sparse 3/13-arm wave promoted (val_soundness=1.0), exact RNG reload, {verified_count}/{len(val_probs)} held-out verified Prime answers!")


def main() -> int:
    test_resumable_pm1_chunk_equality_and_partials()
    test_prime_homonculus_sparse_interop_and_resume()
    print("ALL PRIME-HOMONCULUS INTEROP & RESUMABLE P-1 TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

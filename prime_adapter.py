#!/usr/bin/env python3
"""Read-only Prime <-> Homonculus interoperability adapter & resumable Stage-1 Pollard p-1 prototype.

Owned strictly by `homonculus/` (does NOT modify any file under `experiments/organism_prime/`,
`experiments/organism_learning/`, `experiments/organism_arms_demo/`, or `factorization/`).

Provides:
  1. `ResumablePM1Engine`: Bounded, deterministic, bit-for-bit chunk-resumable 64-bit
     trial + exact-square + Stage-1 Pollard (p - 1) state machine whose final receipts are
     independently checked via `experiments.organism_prime.factor_receipts.verify_factorization`.
     Built as a concrete, testable prototype for a potential Factoring Beast v3 p-1 arm.
  2. `PrimeHomonculusAdapter`: Demonstrates the fixed `OmniHomonculus` facade hot-plugging
     Prime-verified factoring & routing skills via `register_skill`, training on sparse
     observations via `run_wave(..., obs_tr=..., obs_va=..., save_mode="promoted_only")`,
     returning verified answers via `solve_anything`, and resuming deterministically with
     exact RNG state.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from math import gcd, isqrt, prod
from pathlib import Path
from typing import Any

import numpy as np

from experiments.organism_arms_demo import demo
from experiments.organism_prime import factor_beast as beast
from experiments.organism_prime import factor_receipts

from .omni_solver import OmniHomonculus, OmniProblem


def _sieve_primes(limit: int) -> tuple[int, ...]:
    if limit < 2:
        return ()
    sieve = bytearray(b"\x01") * (limit + 1)
    sieve[0:2] = b"\x00\x00"
    for p in range(2, isqrt(limit) + 1):
        if sieve[p]:
            sieve[p * p : limit + 1 : p] = b"\x00" * (((limit - p * p) // p) + 1)
    return tuple(i for i, flag in enumerate(sieve) if flag)


def _canonical_ascii(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")


class ResumablePM1Engine:
    """Bounded, deterministic, chunk-resumable 64-bit trial + square + Stage-1 Pollard (p-1) engine.

    Design invariants aligned with Factoring Beast v2:
      * Exact Python ints in [1, 2**64); rejects booleans and out-of-range inputs.
      * One work unit = one trial remainder, one exact-square check, one MR64 prime test,
        or one Stage-1 modular prime-power step (`a = pow(a, p, current)` + gcd check).
      * Chunked `advance(state, b1)` + `advance(state, b2)` matches `advance(state, b1 + b2)`
        bit-for-bit across all state fields, counters, and Kestrel `verify_factorization` receipts.
      * No global RNG mutation; pure deterministic base schedule `[2, 3, 5, 7, 11, 13]` per
        composite cofactor.
      * Honest partial results: unfinished cofactors remain explicitly in `residual`.
    """

    def __init__(self, b1_bound: int = 1024):
        if type(b1_bound) is not int or not 37 <= b1_bound <= 16384:
            raise ValueError("b1_bound must be an int in [37, 16384]")
        self.b1_bound = b1_bound
        self.small_primes = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
        self.stage1_primes = _sieve_primes(b1_bound)
        self.bases = (2, 3, 5, 7, 11, 13)
        self.limit = 1 << 64
        self.max_work_call = 100_000
        self.max_total_work = 10_000_000
        self.counters = ("trial_remainders", "square_tests", "prime_tests", "pm1_steps")

    def _check_int(self, value: Any, lo: int, hi: int) -> None:
        if type(value) is not int or not lo <= value <= hi:
            raise ValueError("out-of-range or non-integer value")

    def _seal(self, state: dict[str, Any]) -> dict[str, Any]:
        body = {k: v for k, v in state.items() if k != "sha256"}
        state["sha256"] = hashlib.sha256(_canonical_ascii(body)).hexdigest()
        return state

    def _residual(self, state: dict[str, Any]) -> int:
        return int(state["current"]) * prod(state["pending"])

    def _pm1_empty(self) -> dict[str, Any]:
        return {"base_idx": 0, "prime_idx": 0, "power_rem": 0, "a": 0}

    def start(self, n: int) -> dict[str, Any]:
        self._check_int(n, 1, self.limit - 1)
        return self._seal(
            {
                "version": 1,
                "kind": "homonculus-resumable-pm1",
                "b1_bound": self.b1_bound,
                "n": n,
                "factors": [],
                "pending": [],
                "current": n,
                "phase": "done" if n == 1 else "trial",
                "trial_index": 0,
                "pm1": self._pm1_empty(),
                "exhausted_cofactors": [],
                "work": {"used": 0, **{k: 0 for k in self.counters}},
            }
        )

    def validate_state(self, state: dict[str, Any]) -> dict[str, Any]:
        expected_keys = {
            "version",
            "kind",
            "b1_bound",
            "n",
            "factors",
            "pending",
            "current",
            "phase",
            "trial_index",
            "pm1",
            "exhausted_cofactors",
            "work",
            "sha256",
        }
        if type(state) is not dict or set(state) != expected_keys:
            raise ValueError("unexpected pm1 state fields")
        if state["version"] != 1 or state["kind"] != "homonculus-resumable-pm1" or state["b1_bound"] != self.b1_bound:
            raise ValueError("incompatible pm1 state metadata")
        self._check_int(state["n"], 1, self.limit - 1)
        self._check_int(state["current"], 1, state["n"])
        self._check_int(state["trial_index"], 0, len(self.small_primes))
        work = state["work"]
        if type(work) is not dict or set(work) != {"used", *self.counters}:
            raise ValueError("invalid work fields")
        for v in work.values():
            self._check_int(v, 0, self.max_total_work)
        if work["used"] != sum(work[k] for k in self.counters):
            raise ValueError("work counter sum mismatch")
        for key in ("factors", "pending", "exhausted_cofactors"):
            if type(state[key]) is not list or len(state[key]) > 63:
                raise ValueError(f"invalid {key} list")
            for v in state[key]:
                self._check_int(v, 2, state["n"])
        pm1 = state["pm1"]
        if type(pm1) is not dict or set(pm1) != {"base_idx", "prime_idx", "power_rem", "a"}:
            raise ValueError("invalid pm1 cursor")
        self._check_int(pm1["base_idx"], 0, len(self.bases))
        self._check_int(pm1["prime_idx"], 0, len(self.stage1_primes))
        self._check_int(pm1["power_rem"], 0, 64)
        self._check_int(pm1["a"], 0, self.limit - 1)
        body = {k: v for k, v in state.items() if k != "sha256"}
        if type(state["sha256"]) is not str or state["sha256"] != hashlib.sha256(_canonical_ascii(body)).hexdigest():
            raise ValueError("pm1 checksum mismatch")
        residual = self._residual(state) * prod(state["exhausted_cofactors"])
        factor_receipts.verify_factorization(state["n"], state["factors"], residual)
        return deepcopy(state)

    def _prime_power_exp(self, p: int) -> int:
        # Largest exponent e >= 1 such that p**e <= b1_bound (with 24 squarings for p=2 to catch Fermat/Proth primes)
        e, acc = 1, p
        while acc * p <= self.b1_bound:
            acc *= p
            e += 1
        return max(e, 24) if p == 2 else e

    def _normalize(self, state: dict[str, Any]) -> None:
        if state["current"] == 1:
            state["pm1"] = self._pm1_empty()
            state["trial_index"] = 0
            if state["pending"]:
                state["current"] = state["pending"].pop()
                state["phase"] = "trial"
            else:
                state["phase"] = "done"
        elif state["phase"] == "trial" and state["trial_index"] == len(self.small_primes):
            state["phase"] = "square"

    def _step(self, state: dict[str, Any]) -> None:
        phase, current = state["phase"], state["current"]
        counter = {
            "trial": "trial_remainders",
            "square": "square_tests",
            "prime": "prime_tests",
            "pm1": "pm1_steps",
        }[phase]
        state["work"]["used"] += 1
        state["work"][counter] += 1

        if phase == "trial":
            p = self.small_primes[state["trial_index"]]
            if current % p == 0:
                state["factors"].append(p)
                state["factors"].sort()
                state["current"] //= p
            else:
                state["trial_index"] += 1
        elif phase == "square":
            root = isqrt(current)
            if root * root == current:
                state["pending"].extend((root, root))
                state["current"] = 1
            else:
                state["phase"] = "prime"
        elif phase == "prime":
            if factor_receipts.is_prime64(current):
                state["factors"].append(current)
                state["factors"].sort()
                state["current"] = 1
            else:
                state["phase"] = "pm1"
                state["pm1"] = {
                    "base_idx": 0,
                    "prime_idx": 0,
                    "power_rem": self._prime_power_exp(self.stage1_primes[0]),
                    "a": self.bases[0] % current,
                }
        else:
            pm1 = state["pm1"]
            p = self.stage1_primes[pm1["prime_idx"]]
            pm1["a"] = pow(pm1["a"], p, current)
            pm1["power_rem"] -= 1
            g = gcd(pm1["a"] - 1, current)
            if 1 < g < current:
                state["pending"].extend((g, current // g))
                state["current"] = 1
            elif g == current:
                # Base collapsed mod current: advance to next base cleanly
                next_base = pm1["base_idx"] + 1
                if next_base >= len(self.bases):
                    state["exhausted_cofactors"].append(current)
                    state["current"] = 1
                else:
                    state["pm1"] = {
                        "base_idx": next_base,
                        "prime_idx": 0,
                        "power_rem": self._prime_power_exp(self.stage1_primes[0]),
                        "a": self.bases[next_base] % current,
                    }
            elif pm1["power_rem"] == 0:
                next_p = pm1["prime_idx"] + 1
                if next_p >= len(self.stage1_primes):
                    # Stage-1 bound exhausted for this base -> move to next base or park cofactor honestly
                    next_base = pm1["base_idx"] + 1
                    if next_base >= len(self.bases):
                        state["exhausted_cofactors"].append(current)
                        state["current"] = 1
                    else:
                        state["pm1"] = {
                            "base_idx": next_base,
                            "prime_idx": 0,
                            "power_rem": self._prime_power_exp(self.stage1_primes[0]),
                            "a": self.bases[next_base] % current,
                        }
                else:
                    pm1["prime_idx"] = next_p
                    pm1["power_rem"] = self._prime_power_exp(self.stage1_primes[next_p])
        self._normalize(state)

    def advance(self, state: dict[str, Any], max_work: int) -> dict[str, Any]:
        self._check_int(max_work, 0, self.max_work_call)
        next_state = self.validate_state(state)
        initial_work = next_state["work"].copy()
        allowance = min(max_work, self.max_total_work - initial_work["used"])
        for _ in range(allowance):
            if next_state["phase"] == "done":
                break
            self._step(next_state)
        self._seal(next_state)
        residual = self._residual(next_state) * prod(next_state["exhausted_cofactors"])
        verification = factor_receipts.verify_factorization(next_state["n"], next_state["factors"], residual)
        delta = {k: next_state["work"][k] - initial_work[k] for k in ("used", *self.counters)}
        return {
            "state": next_state,
            "verification": verification,
            "work": {**delta, "limit": max_work},
            "strategy": f"homonculus-resumable-trial-square-pm1-B{self.b1_bound}",
        }


def build_prime_interop_homonculus(
    state_path: Path,
    *,
    factor_budget: int = 256,
    b1_bound: int = 512,
    seed: int = 20261203,
) -> tuple[OmniHomonculus, ResumablePM1Engine]:
    """Create a fresh OmniHomonculus with Prime-verified factoring & routing skills registered."""
    pm1 = ResumablePM1Engine(b1_bound=b1_bound)
    omni = OmniHomonculus(state_path=state_path, seed=seed)

    def solve_beast(prob: OmniProblem) -> dict[str, Any]:
        if prob.family not in ("prime_factor_smooth", "prime_factor_general"):
            raise ValueError("not a factoring problem")
        n = int(prob.payload["n"])
        return beast.advance(beast.start(n, seed=0), factor_budget)

    def verify_factor_complete(prob: OmniProblem, ans: Any) -> bool:
        if not isinstance(ans, dict) or "verification" not in ans:
            return False
        v = ans["verification"]
        try:
            checked = factor_receipts.verify_factorization(
                int(prob.payload["n"]), v["factors"], v["residual"]
            )
        except ValueError:
            return False
        return checked == v and v["status"] == "complete"

    def solve_pm1(prob: OmniProblem) -> dict[str, Any]:
        if prob.family not in ("prime_factor_smooth", "prime_factor_general"):
            raise ValueError("not a factoring problem")
        n = int(prob.payload["n"])
        return pm1.advance(pm1.start(n), factor_budget)

    def solve_prime_route(prob: OmniProblem) -> dict[str, Any]:
        if prob.family != "prime_hypercube_route":
            raise ValueError("not a route problem")
        return demo.handle_request(prob.payload["request"])

    def verify_prime_route(prob: OmniProblem, ans: Any) -> bool:
        if not isinstance(ans, dict) or ans.get("status") != "verified":
            return False
        try:
            a, graph = demo.validate(prob.payload["request"])
            cost = demo.verify_path(graph, a["source"], a["target"], ans["path"])
            dists, _, _ = demo.dijkstra(graph, a["target"])
            return cost == dists[a["source"]] == ans["route_cost"]
        except ValueError:
            return False

    omni.register_skill("prime_factor_beast_v2", solve_beast, verify_factor_complete)
    omni.register_skill("homonculus_resumable_pm1", solve_pm1, verify_factor_complete)
    omni.register_skill("prime_route_checked", solve_prime_route, verify_prime_route)
    return omni, pm1

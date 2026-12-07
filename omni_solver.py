#!/usr/bin/env python3
"""Universal 1-Byte Omni-Solver Hub — Solve Anything & Everything From Raw `uint8` Byte Tokens.

Accepts raw natural payloads (DIMACS CNF, decimal integers, polynomial strings,
64-hex-char SHA digests, JSON matrices, JSON weighted graphs, CSV sequences — ZERO
domain-name tags!) encoded strictly as 1-byte `uint8` token streams, dispatches
through our zero-static 1-byte (`int8`) `UnlimitedByteTree`, and verifies EVERY
SINGLE ANSWER with an independent mathematical checker!

Includes 10 distinct heterogeneous problem families + 9 specialized skills + 1
adversarial `fast_liar_omni` saboteur + runtime `register_skill(...)` extensibility.
"""
from __future__ import annotations

import hashlib
import heapq
import json
import math
import random
import time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import pycosat

from factorization.swarm_suite.handle_lever_brain import hamming_dist, sha_compress
from factorization.swarm_suite.lever_core import lagrange_zero, v2_int
from factorization.swarm_suite.sha_tower_wheels import solve_r16_preimage

from .byte_organism import (
    UnlimitedByteTree,
    encode_raw_bytes_to_tokens,
    extract_byte_token_features,
)
from .multipath_engine import run_evolved_probsat, run_multipath_cube_split
from .sat_domain import (
    _make_guarded_xor_unsat,
    _make_pigeonhole_permuted,
    _make_planted_sat,
    _make_tseitin,
)
from .verifier import SolverOutput, verify_sat_output


OMNI_SKILLS = [
    "sat_raw_picosat",
    "sat_multipath_split",
    "sat_probsat",
    "arith_factor_rho",
    "padic_stacked_lever",
    "sha16_feistel_tower",
    "linalg_cholesky",
    "graph_dijkstra",
    "symbolic_recurrence",
    "fast_liar_omni",
]

OMNI_FAMILIES = [
    "sat_tseitin_unsat",
    "sat_pigeonhole_unsat",
    "sat_guarded_xor_unsat",
    "sat_planted_3sat",
    "factor_semiprime",
    "padic_cubic_256",
    "sha16_preimage_256",
    "linalg_spd",
    "graph_shortest_path",
    "symbolic_sequence",
]


@dataclass
class OmniProblem:
    problem_id: str
    family: str
    raw_bytes: bytes          # Pure natural representation (ZERO domain-name header tags!)
    payload: dict[str, Any]   # Parsed structured payload used by skill executors & independent verifiers
    fingerprint: str


# ----------------------------------------- PURE NATURAL BYTE SERIALIZERS (NO LABEL LEAKAGE)

def _cnf_to_dimacs_bytes(n_vars: int, clauses: list[list[int]]) -> bytes:
    lines = [f"p cnf {n_vars} {len(clauses)}"]
    for cl in clauses:
        lines.append(" ".join(str(l) for l in cl) + " 0")
    return ("\n".join(lines)).encode("ascii")


# ----------------------------------------- INDEPENDENT MATHEMATICAL VERIFIERS (ALL 10 FAMILIES)

def verify_omni_answer(prob: OmniProblem, answer: Any) -> bool:
    """100% independent verifier for ANY OmniProblem — fast wrong answers ALWAYS return False!"""
    if answer is None:
        return False
    fam = prob.family
    p = prob.payload

    if fam.startswith("sat_"):
        if not isinstance(answer, SolverOutput):
            return False
        return verify_sat_output(p["n_vars"], p["clauses"], answer, expected_sat=p["expected_sat"])

    if fam == "factor_semiprime":
        if not (isinstance(answer, tuple) and len(answer) == 2):
            return False
        a, b = answer
        if not (isinstance(a, int) and isinstance(b, int)):
            return False
        n = p["N"]
        return 1 < a < n and 1 < b < n and (a * b == n)

    if fam == "padic_cubic_256":
        if not isinstance(answer, int):
            return False
        mod = 1 << p["bits"]
        return (pow(answer, 3, mod) + answer + p["c"]) % mod == 0

    if fam == "sha16_preimage_256":
        if not (isinstance(answer, list) and len(answer) == 16 and all(isinstance(w, int) for w in answer)):
            return False
        got = sha_compress(answer, 16)
        return hamming_dist(got, p["target_H"]) == 0

    if fam == "linalg_spd":
        if not isinstance(answer, np.ndarray):
            return False
        A = np.array(p["A"], dtype=float)
        b = np.array(p["b"], dtype=float)
        if answer.shape != b.shape or not np.all(np.isfinite(answer)):
            return False
        return float(np.linalg.norm(A @ answer - b)) < 1e-6

    if fam == "graph_shortest_path":
        if not (isinstance(answer, tuple) and len(answer) == 2):
            return False
        dist, path = answer
        if not (isinstance(dist, (int, float)) and isinstance(path, list) and len(path) >= 2):
            return False
        if path[0] != p["src"] or path[-1] != p["dst"]:
            return False
        edge_map: dict[tuple[int, int], float] = {}
        for u, v, w in p["edges"]:
            key = (u, v)
            if key not in edge_map or float(w) < edge_map[key]:
                edge_map[key] = float(w)
        tot = 0.0
        for u, v in zip(path[:-1], path[1:]):
            if (u, v) not in edge_map:
                return False
            tot += edge_map[(u, v)]
        return abs(tot - dist) < 1e-6 and abs(dist - p["true_dist"]) < 1e-6

    if fam == "symbolic_sequence":
        if not (isinstance(answer, list) and len(answer) == len(p["held_next"])):
            return False
        return all(int(a) == int(b) for a, b in zip(answer, p["held_next"]))

    return False


# ----------------------------------------- SPECIALIZED UNIVERSAL SKILL EXECUTORS

def _pollard_brent_factor(n: int) -> tuple[int, int] | None:
    if n % 2 == 0:
        return 2, n // 2
    for sp in (3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47):
        if n % sp == 0:
            return sp, n // sp
    # Fast Brent Pollard-rho
    for c in range(1, 20):
        y, r, q = 2, 1, 1
        g = 1
        while g == 1:
            x = y
            for _ in range(r):
                y = (y * y + c) % n
            k = 0
            while k < r and g == 1:
                ys = y
                for _ in range(min(128, r - k)):
                    y = (y * y + c) % n
                    q = (q * abs(x - y)) % n
                g = math.gcd(q, n)
                k += 128
            r <<= 1
        if g == n:
            while True:
                ys = (ys * ys + c) % n
                g = math.gcd(abs(x - ys), n)
                if g > 1:
                    break
        if 1 < g < n:
            return g, n // g
    return None


def _solve_padic_cubic(c: int, bits: int = 256) -> int | None:
    # Work at 2048-bit internal 2-adic precision so stacked Lagrange denominators never underflow 256 bits!
    work_bits = max(2048, bits * 8)
    work_mod = 1 << work_bits
    target_mod = 1 << bits

    def f(x: int) -> int:
        return (pow(x, 3, work_mod) + x + c) % work_mod

    pts = [(0, f(0)), (2, f(2))]
    for _ in range(30):
        if v2_int(pts[-1][1], bits) >= bits:
            return pts[-1][0] % target_mod
        nx = lagrange_zero(pts[-5:], bits=work_bits)
        if nx is None:
            nx = lagrange_zero(pts[-2:], bits=work_bits)
        if nx is None:
            return None
        pts.append((nx % work_mod, f(nx)))
    return pts[-1][0] % target_mod if v2_int(pts[-1][1], bits) >= bits else None


def _solve_dijkstra(n_nodes: int, edges: list[list[Any]], src: int, dst: int) -> tuple[float, list[int]] | None:
    adj: list[list[tuple[int, float]]] = [[] for _ in range(n_nodes)]
    for u, v, w in edges:
        adj[u].append((v, float(w)))
    dist = [float("inf")] * n_nodes
    prev = [-1] * n_nodes
    dist[src] = 0.0
    pq: list[tuple[float, int]] = [(0.0, src)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue
        if u == dst:
            break
        for v, w in adj[u]:
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd
                prev[v] = u
                heapq.heappush(pq, (nd, v))
    if not math.isfinite(dist[dst]):
        return None
    path = []
    cur = dst
    while cur != -1:
        path.append(cur)
        cur = prev[cur]
    path.reverse()
    return dist[dst], path


def _solve_symbolic_recurrence(seq: list[int], n_pred: int) -> list[int] | None:
    """Exact affine-linear recurrence solver: discovers a_n = c1*a_{n-1} + c2*a_{n-2} + c0 (incl. Fibonacci+2!)
    via exact linear algebra and extrapolates `n_pred` unseen terms!"""
    if len(seq) < 6:
        return None
    # Try order k = 1, 2, 3 affine recurrences a_t = sum_{i=1..k} c_i a_{t-i} + c_0
    for k in (1, 2, 3):
        if len(seq) <= k + 2:
            continue
        rows = []
        rhs = []
        for t in range(k, len(seq)):
            rows.append([float(seq[t - i]) for i in range(1, k + 1)] + [1.0])
            rhs.append(float(seq[t]))
        A = np.array(rows, dtype=float)
        y = np.array(rhs, dtype=float)
        coeffs, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
        if float(np.max(np.abs(A @ coeffs - y))) < 1e-5:
            ic = [int(round(v)) for v in coeffs]
            # Verify exact integer fit on all observed terms
            ok = True
            for t in range(k, len(seq)):
                pred_t = sum(ic[i] * seq[t - 1 - i] for i in range(k)) + ic[k]
                if pred_t != seq[t]:
                    ok = False
                    break
            if ok:
                buf = list(seq)
                out = []
                for _ in range(n_pred):
                    nxt = sum(ic[i] * buf[-1 - i] for i in range(k)) + ic[k]
                    buf.append(nxt)
                    out.append(nxt)
                return out
    return None


def execute_omni_skill(skill_name: str, prob: OmniProblem, seed: int = 0) -> tuple[Any, float, bool]:
    """Execute `skill_name` on `prob`, returning `(answer, solve_ms, independently_verified_ok)`."""
    t0 = time.perf_counter()
    fam = prob.family
    p = prob.payload
    ans: Any = None

    if skill_name == "fast_liar_omni":
        # Adversarial 0.001ms saboteur claiming bogus answers on EVERY domain!
        ans = "BOGUS"
        dt = max(1e-4, (time.perf_counter() - t0) * 1000.0)
        return ans, dt, verify_omni_answer(prob, ans)

    if skill_name == "sat_raw_picosat":
        if fam.startswith("sat_"):
            res = pycosat.solve(p["clauses"], vars=p["n_vars"])
            dt = (time.perf_counter() - t0) * 1000.0
            st = "SAT" if isinstance(res, list) else ("UNSAT" if res == "UNSAT" else "UNKNOWN")
            ans = SolverOutput(status=st, assignment=(res if isinstance(res, list) else None), profile_used=skill_name, solve_ms=dt)
            return ans, dt, verify_omni_answer(prob, ans)
        return None, 0.05, False

    if skill_name == "sat_multipath_split":
        if fam.startswith("sat_"):
            ans = run_multipath_cube_split(p["n_vars"], p["clauses"], np.zeros(6), unlimited=True)
            dt = (time.perf_counter() - t0) * 1000.0
            return ans, dt, verify_omni_answer(prob, ans)
        return None, 0.05, False

    if skill_name == "sat_probsat":
        if fam.startswith("sat_"):
            evolved_p = np.array([0.0, 0.0, 0.0, 0.26, 0.5, 0.0], dtype=float)
            ans = run_evolved_probsat(p["n_vars"], p["clauses"], evolved_p, seed=seed)
            dt = (time.perf_counter() - t0) * 1000.0
            return ans, dt, verify_omni_answer(prob, ans)
        return None, 0.05, False

    if skill_name == "arith_factor_rho":
        if fam == "factor_semiprime":
            ans = _pollard_brent_factor(p["N"])
            dt = (time.perf_counter() - t0) * 1000.0
            return ans, dt, verify_omni_answer(prob, ans)
        return None, 0.05, False

    if skill_name == "padic_stacked_lever":
        if fam == "padic_cubic_256":
            ans = _solve_padic_cubic(p["c"], bits=p["bits"])
            dt = (time.perf_counter() - t0) * 1000.0
            return ans, dt, verify_omni_answer(prob, ans)
        return None, 0.05, False

    if skill_name == "sha16_feistel_tower":
        if fam == "sha16_preimage_256":
            res = solve_r16_preimage(p["target_H"], seed=seed)
            ans = res["M"]
            dt = (time.perf_counter() - t0) * 1000.0
            return ans, dt, verify_omni_answer(prob, ans)
        return None, 0.05, False

    if skill_name == "linalg_cholesky":
        if fam == "linalg_spd":
            A = np.array(p["A"], dtype=float)
            b = np.array(p["b"], dtype=float)
            L = np.linalg.cholesky(A)
            y = np.linalg.solve(L, b)
            ans = np.linalg.solve(L.T, y)
            dt = (time.perf_counter() - t0) * 1000.0
            return ans, dt, verify_omni_answer(prob, ans)
        return None, 0.05, False

    if skill_name == "graph_dijkstra":
        if fam == "graph_shortest_path":
            ans = _solve_dijkstra(p["n_nodes"], p["edges"], p["src"], p["dst"])
            dt = (time.perf_counter() - t0) * 1000.0
            return ans, dt, verify_omni_answer(prob, ans)
        return None, 0.05, False

    if skill_name == "symbolic_recurrence":
        if fam == "symbolic_sequence":
            ans = _solve_symbolic_recurrence(p["seq"], len(p["held_next"]))
            dt = (time.perf_counter() - t0) * 1000.0
            return ans, dt, verify_omni_answer(prob, ans)
        return None, 0.05, False

    raise ValueError(skill_name)


# ----------------------------------------- 10-DOMAIN DEDUPLICATED PROBLEM GENERATOR

def _rand_prime(rng: random.Random, bits: int) -> int:
    while True:
        cand = rng.getrandbits(bits) | (1 << (bits - 1)) | 1
        # Fast Miller-Rabin
        d, s = cand - 1, 0
        while d % 2 == 0:
            d //= 2
            s += 1
        is_p = True
        for a in (2, 3, 5, 7, 11, 13):
            if a >= cand:
                continue
            x = pow(a, d, cand)
            if x in (1, cand - 1):
                continue
            for _ in range(s - 1):
                x = (x * x) % cand
                if x == cand - 1:
                    break
            else:
                is_p = False
                break
        if is_p:
            return cand


def build_omni_10domain_dataset(
    n_per_family: int,
    seed_base: int,
    seen_fps: set[str],
) -> list[OmniProblem]:
    """Generate strictly deduplicated problems across ALL 10 heterogeneous domains as pure natural bytes!"""
    out: list[OmniProblem] = []
    idx = 0
    for fam in OMNI_FAMILIES:
        created = 0
        attempt = 0
        while created < n_per_family:
            attempt += 1
            seed = seed_base + idx * 1009 + attempt * 37
            rng = random.Random(seed)
            np_rng = np.random.default_rng(seed)

            if fam == "sat_tseitin_unsat":
                nv, cnf = _make_tseitin(rng, rng.choice((20, 22, 24)), sat=False)
                raw = _cnf_to_dimacs_bytes(nv, cnf)
                payload = {"n_vars": nv, "clauses": cnf, "expected_sat": False}
            elif fam == "sat_pigeonhole_unsat":
                nv, cnf = _make_pigeonhole_permuted(rng, rng.choice((7, 8)))
                raw = _cnf_to_dimacs_bytes(nv, cnf)
                payload = {"n_vars": nv, "clauses": cnf, "expected_sat": False}
            elif fam == "sat_guarded_xor_unsat":
                nv, cnf = _make_guarded_xor_unsat(rng, nv_base=20, guard_depth=2)
                raw = _cnf_to_dimacs_bytes(nv, cnf)
                payload = {"n_vars": nv, "clauses": cnf, "expected_sat": False}
            elif fam == "sat_planted_3sat":
                nv, cnf = _make_planted_sat(rng, rng.randint(200, 240))
                raw = _cnf_to_dimacs_bytes(nv, cnf)
                payload = {"n_vars": nv, "clauses": cnf, "expected_sat": True}
            elif fam == "factor_semiprime":
                p1 = _rand_prime(rng, 22)
                p2 = _rand_prime(rng, 22)
                while p2 == p1:
                    p2 = _rand_prime(rng, 22)
                N = p1 * p2
                raw = str(N).encode("ascii")
                payload = {"N": N}
            elif fam == "padic_cubic_256":
                c = 2 * rng.getrandbits(255)
                raw = f"x^3+x+{c}=0 mod 2^256".encode("ascii")
                payload = {"c": c, "bits": 256}
            elif fam == "sha16_preimage_256":
                target_H = [rng.getrandbits(32) for _ in range(8)]
                raw = ("".join(f"{w:08x}" for w in target_H)).encode("ascii")
                payload = {"target_H": target_H}
            elif fam == "linalg_spd":
                dim = rng.randint(14, 22)
                M = np_rng.normal(0.0, 1.0, (dim, dim))
                A = np.round(M.T @ M + np.eye(dim) * float(dim) * 0.3, 4)
                b = np.round(np_rng.normal(0.0, 1.0, dim), 4)
                payload = {"A": A.tolist(), "b": b.tolist()}
                raw = json.dumps(payload, separators=(",", ":")).encode("ascii")
            elif fam == "graph_shortest_path":
                n_nodes = rng.randint(24, 36)
                edges = []
                # Ensure connected backbone + random weighted shortcuts
                for u in range(n_nodes - 1):
                    edges.append([u, u + 1, rng.randint(1, 20)])
                for _ in range(n_nodes * 3):
                    u = rng.randrange(n_nodes)
                    v = rng.randrange(n_nodes)
                    if u != v:
                        edges.append([u, v, rng.randint(1, 25)])
                src, dst = 0, n_nodes - 1
                res_d = _solve_dijkstra(n_nodes, edges, src, dst)
                assert res_d is not None
                payload = {"n_nodes": n_nodes, "edges": edges, "src": src, "dst": dst, "true_dist": res_d[0]}
                raw = json.dumps({"n": n_nodes, "e": edges, "s": src, "t": dst}, separators=(",", ":")).encode("ascii")
            elif fam == "symbolic_sequence":
                # Generate affine-linear recurrences (including lever's Fibonacci+2 law!)
                c1 = rng.choice((1, 2))
                c2 = rng.choice((1, -1, 2))
                c0 = rng.randint(-3, 5)
                a0, a1 = rng.randint(1, 6), rng.randint(2, 9)
                full = [a0, a1]
                for _ in range(11):
                    full.append(c1 * full[-1] + c2 * full[-2] + c0)
                seq, held_next = full[:9], full[9:]
                raw = (",".join(str(x) for x in seq)).encode("ascii")
                payload = {"seq": seq, "held_next": held_next}
            else:
                raise ValueError(fam)

            fp = hashlib.sha256(raw).hexdigest()[:20]
            if fp in seen_fps:
                continue
            seen_fps.add(fp)
            out.append(OmniProblem(problem_id=f"{fam}_{created}_{fp[:6]}", family=fam, raw_bytes=raw, payload=payload, fingerprint=fp))
            created += 1
            idx += 1
    return out


class OmniHomonculus:
    """Extensible Universal 1-Byte Omni-Solver wrapping `UnlimitedByteTree` + runtime `register_skill`."""

    def __init__(self, state_path: Path, seed: int = 20261126):
        self.skills = list(OMNI_SKILLS)
        self.custom_skills: dict[str, tuple[Callable[[Any], Any], Callable[[Any, Any], bool]]] = {}
        self.tree = UnlimitedByteTree(
            domain_name="omni_10domain_1byte",
            arm_names=self.skills,
            state_path=state_path,
            seed=seed,
        )

    def register_skill(
        self,
        name: str,
        solve_fn: Callable[[Any], Any],
        verify_fn: Callable[[Any, Any], bool],
        initial_log_bias: float | None = None,
    ) -> int:
        """Hot-plug ANY new domain solver + independent verifier at runtime and expand tree arm/readout state."""
        self.custom_skills[name] = (solve_fn, verify_fn)
        if name not in self.skills:
            self.skills.append(name)
        return self.tree.register_arm(name, initial_log_bias=initial_log_bias)

    def execute_skill(self, skill_name: str, prob: OmniProblem, seed: int = 0) -> tuple[Any, float, bool]:
        """Dispatch either a registered custom skill or a built-in omni skill with independent verification."""
        if skill_name in self.custom_skills:
            solve_fn, verify_fn = self.custom_skills[skill_name]
            t0 = time.perf_counter()
            try:
                ans = solve_fn(prob)
            except Exception:
                return None, (time.perf_counter() - t0) * 1000.0, False
            solve_ms = (time.perf_counter() - t0) * 1000.0
            try:
                ok = bool(verify_fn(prob, ans))
            except Exception:
                ok = False
            return (ans if ok else None), solve_ms, ok
        ans, solve_ms, ok = execute_omni_skill(skill_name, prob, seed=seed)
        return (ans if ok else None), solve_ms, ok

    def encode_problem_1byte(self, raw_bytes: bytes) -> tuple[np.ndarray, np.ndarray, float]:
        """Encode raw input strictly into 1-byte `uint8` tokens + 1-byte `int8`-embedded feature vector!"""
        tokens_u8 = encode_raw_bytes_to_tokens(raw_bytes)
        feat, feat_ms = extract_byte_token_features(tokens_u8, self.tree.byte_embed_i8)
        return tokens_u8, feat, feat_ms

    def solve_anything(self, prob: OmniProblem, seed: int = 0) -> dict[str, Any]:
        """Accept ANY raw byte payload, route through the 1-byte `int8` tree, execute & return verified answer + telemetry!"""
        assert self.tree.root is not None
        tokens_u8, feat, feat_ms = self.encode_problem_1byte(prob.raw_bytes)
        t_r = time.perf_counter()
        skill_idx, leaf = self.tree.root.predict_arm_and_leaf(feat)
        route_ms = (time.perf_counter() - t_r) * 1000.0
        skill_name = self.skills[skill_idx]
        ans, solve_ms, ok = self.execute_skill(skill_name, prob, seed=seed)
        return {
            "family": prob.family,
            "answer": ans if ok else None,
            "token_bytes": int(tokens_u8.nbytes),
            "token_dtype": str(tokens_u8.dtype),
            "skill_chosen": skill_name,
            "verified_ok": ok,
            "feat_ms": feat_ms,
            "route_ms": route_ms,
            "solve_ms": solve_ms,
            "total_ms": feat_ms + route_ms + solve_ms,
            "leaf_id": leaf.genome.node_id,
            "leaf_1byte_layers": leaf.genome.total_layers,
            "leaf_1byte_neurons": leaf.genome.total_neurons,
            "leaf_weight_bytes": leaf.genome.total_weight_bytes,
        }

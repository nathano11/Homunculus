"""Homonculus <-> HELIX-v0.3 Mathematical Bridge (Zero Static Policy Globals).

Synthesizes and upgrades the core mathematical structures from read-only `C:/code/HELIX-v0.3`
inside `homonculus/` with zero static uppercase numeric globals and 100% independent verification:

  1. Full Recursive Goldwasser-Kilian ECPP Primality Prover & Independent Certificate Verifier:
       * All 8 class-number-1 CM discriminants (-3, -4, -7, -11, -19, -43, -67, -163 incl.
         Ramanujan's j(-163) = -640320^3) + all 5 class-number-2 Hilbert class polynomials
         (-15, -20, -24, -35, -40) + Cornacchia's algorithm (4N = a^2 + |D| b^2).
       * Multi-step recursive downrun proving primes > 2^64 (including 66..100+ bit primes!)
         down to deterministic 12-base Miller-Rabin (< 2^64), emitting an exact standalone
         certificate chain verified independently by `verify_ecpp_certificate`.

  2. X-Scaled Univariate Coppersmith Small-Root LLL Lattice Attack & Kannan SIS Solver:
       * Exact integer-basis LLL reduction with Howgrave-Graham X-column scaling so a partial
         MSB factor guess p_tilde with |p - p_tilde| < X snaps directly to exact p | N via LLL
         (plus exact nearest-first fallback), verified strictly by `1 < p < N and N % p == 0`.
       * Exact Kannan-embedded SIS lattice solver `A e == t (mod q)` with independent re-check.

  3. Source-Grounded 4x4x4 DNA-Codon Dyadic Cube, 16 Opposed Tetrahedra, 24 Octahedral
     Rotations, Inverse-5 Native Wheel & Packed-LCM Quadratic-Residue Filter:
       * Exact low-bit-first A/C/G/T bijection to 64 cube cells, 24 orientation-preserving
         integer rotations SO(3, Z), 16 opposed Red/Blue twist-parity tetrahedra, 37-node
         diagonal [1,1,1] projection, inverse-5 wheel k -> (51 + 13k) mod 64, tower log5
         angle-sum slice, and exact LCM packed-residue Fermat filter (honest scope: necessary
         conditions only, never a false factor oracle!).

  4. Exact Dickman rho(u) Smoothness Integrator:
       * Trapezoidal delayed-ODE integrator for rho'(u) = -rho(u-1)/u predicting exact
         B-smoothness probabilities for SIQS parameter forecasting.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import ctypes
from fractions import Fraction
import itertools
from math import gcd, isfinite, isqrt, lcm, log
import os
import sys
from time import perf_counter
from typing import Any

# Mega-prime certificates beyond ~4,300 digits need exact int<->str conversion
# for receipt fields, and CPython's default 4,300-digit safety cap would abort
# the prover mid-ladder. This module only handles locally supplied exact
# integers; lift the cap for the interpreter it runs in.
if hasattr(sys, "set_int_max_str_digits"):
    sys.set_int_max_str_digits(0)

from .native_rust_kernels import WatchdogStats, load_rust_kernels
from .quadratic_sieve_portfolio import (
    AdaptiveFactorPortfolio,
    brent_pollard_rho,
    is_probable_prime,
    pollard_p_minus_1,
    tonelli_shanks,
    williams_p_plus_1,
)
from .siqs_engine import montgomery_ecm_stage2
from .tiered_group_factor import sieve_primes_upto
from .weber_tables import extended_weber_table


# ---------------------------------------------------------------------------
# 1. Recursive Goldwasser-Kilian ECPP Prover & Standalone Certificate Verifier
# ---------------------------------------------------------------------------
def _jacobi(a: int, n: int) -> int:
    a %= n
    res = 1
    while a:
        while (a & 1) == 0:
            a >>= 1
            if (n & 7) in (3, 5):
                res = -res
        a, n = n, a
        if (a & 3) == 3 and (n & 3) == 3:
            res = -res
        a %= n
    return res if n == 1 else 0


def cornacchia_solve(m: int, d_abs: int, r0: int) -> tuple[int, int] | None:
    """Solve x^2 + d_abs * y^2 = m using Cohen Algorithm 1.5.3 (modified Cornacchia).

    When m = 4*p (the ECPP case with r0^2 == -d_abs (mod 4p)), starts Euclidean reduction
    from r_prev = 2*p, r = r0 so both odd (a, b) and even (2u, 2v) representations
    (crucial for all discriminants D == 1 mod 8 such as -7, -15, -23, -31, -47, ...) are found!
    """
    if (m & 3) == 0 and (r0 * r0 + d_abs) % m == 0:
        r_prev = m >> 1
        r = r0 % r_prev
    else:
        r_prev = m
        r = r0 % m
    if r == 0:
        return None
    while r * r > m:
        r, r_prev = r_prev % r, r
        if r == 0:
            return None
    rem = m - r * r
    if rem < 0 or rem % d_abs != 0:
        return None
    y2 = rem // d_abs
    y = isqrt(y2)
    if y * y != y2:
        return None
    return r, y


def _ec_add_aff(p1: tuple[int, int] | None, p2: tuple[int, int] | None, a_coef: int, n: int) -> tuple[int, int] | None:
    if p1 is None:
        return p2
    if p2 is None:
        return p1
    x1, y1 = p1
    x2, y2 = p2
    if x1 == x2:
        if (y1 + y2) % n == 0:
            return None
        slope = ((3 * x1 * x1 + a_coef) * pow((2 * y1) % n, -1, n)) % n
    else:
        slope = ((y2 - y1) * pow((x2 - x1) % n, -1, n)) % n
    x3 = (slope * slope - x1 - x2) % n
    y3 = (slope * (x1 - x3) - y1) % n
    return x3, y3


def _ec_mul_aff(pt: tuple[int, int], k: int, a_coef: int, n: int) -> tuple[int, int] | None:
    res: tuple[int, int] | None = None
    addend: tuple[int, int] | None = pt
    e = k
    while e > 0:
        if e & 1:
            res = _ec_add_aff(res, addend, a_coef, n)
        e >>= 1
        if e > 0:
            addend = _ec_add_aff(addend, addend, a_coef, n)
    return res


def _ecpp_curve_from_j(j: int, n: int) -> tuple[int, int] | None:
    den = (1728 - j) % n
    if den == 0 or gcd(den, n) != 1:
        return None
    k = (j * pow(den, -1, n)) % n
    if k == 0 or k == (n - 1):
        return None
    return (3 * k) % n, (2 * k) % n


def _ecpp_find_point(n: int, a_coef: int, b_coef: int, start_x: int = 1, tries: int = 128) -> tuple[int, int] | None:
    for x in range(start_x, start_x + tries):
        rhs = (x * x * x + a_coef * x + b_coef) % n
        if rhs == 0:
            return (x, 0)
        if _jacobi(rhs, n) != 1:
            continue
        y = tonelli_shanks(rhs, n)
        if (y * y) % n == rhs:
            return (x, y)
    return None


def _extract_large_probable_prime(m: int, small_primes: list[int], min_q: int, portfolio: AdaptiveFactorPortfolio | None) -> int | None:
    """Strip small factors + bounded Rho / Stage-2 p-1 / Williams p+1 / ECM medium factors from m."""
    rem = m
    for p in small_primes:
        if rem % p == 0:
            while rem % p == 0:
                rem //= p
            if rem <= min_q:
                return None
    if rem > min_q and is_probable_prime(rem):
        return rem
    # Fast bounded Pollard-Rho + Stage-1+2 p-1 + Williams p+1 + ECM peeling (scales to 1024-bit ECPP!)
    bits = rem.bit_length()
    rho_iters = 7000 if bits >= 512 else (5000 if bits > 140 else 1800)
    max_rounds = 6 if bits >= 512 else 4
    for r_i in range(max_rounds):
        if rem <= min_q:
            return None
        d = brent_pollard_rho(rem, max_iters=rho_iters, max_seeds=1)
        if d is None and rem.bit_length() > 160:
            if bits >= 512:
                d = pollard_p_minus_1(rem, b1=3000, b2=24000, bases=(2,))
                if d is None and r_i == 0:
                    d = williams_p_plus_1(rem, b1=1800)
                if d is None and r_i == 0 and bits >= 680:
                    d, _ = montgomery_ecm_stage2(rem, b1=800, b2=8000, curves=4, time_budget_s=0.35)
            else:
                d = pollard_p_minus_1(rem, b1=800, b2=800, bases=(2,))
        if d is None or d <= 1 or d >= rem:
            break
        c1, c2 = (d, rem // d) if d >= (rem // d) else (rem // d, d)
        if c1 > min_q and is_probable_prime(c1):
            return c1
        if c2 > min_q and is_probable_prime(c2):
            return c2
        rem = c1
    if portfolio is not None and rem > min_q and rem.bit_length() <= 136:
        res = portfolio.factor_complete(rem, allow_mpqs=False, time_budget_s=0.12)
        for fac in reversed(res["factors"]):
            if fac > min_q and is_probable_prime(fac):
                return fac
    return None


def _poly_trim_mod(a: list[int], mod: int) -> list[int]:
    r = [c % mod for c in a]
    while len(r) > 1 and r[-1] == 0:
        r.pop()
    return r


def _poly_mul_mod(a: list[int], b: list[int], f: list[int], mod: int) -> list[int]:
    """Multiply polynomials a, b in F_mod[x] / (f(x)) where f is monic of degree d >= 1."""
    deg_f = len(f) - 1
    out = [0] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        if ai:
            for j, bj in enumerate(b):
                out[i + j] = (out[i + j] + ai * bj) % mod
    while len(out) > deg_f:
        lead = out.pop()
        if lead:
            off = len(out) - deg_f
            for k in range(deg_f):
                out[off + k] = (out[off + k] - lead * f[k]) % mod
    return _poly_trim_mod(out, mod)


def _poly_pow_mod(base: list[int], exp: int, f: list[int], mod: int) -> list[int]:
    res = [1]
    cur = _poly_trim_mod(base, mod)
    e = exp
    while e > 0:
        if e & 1:
            res = _poly_mul_mod(res, cur, f, mod)
        e >>= 1
        if e > 0:
            cur = _poly_mul_mod(cur, cur, f, mod)
    return res


def _poly_div_exact_mod(f: list[int], g: list[int], mod: int) -> list[int] | None:
    """Exact polynomial quotient f / g mod `mod` for monic divisor g."""
    rem = _poly_trim_mod(f, mod)
    dg = len(g) - 1
    if dg <= 0 or g[-1] != 1:
        return None
    if len(rem) - 1 < dg:
        return [0]
    quot = [0] * (len(rem) - dg)
    while len(rem) - 1 >= dg and (len(rem) > 1 or rem[0] != 0):
        coef = rem[-1]
        off = len(rem) - 1 - dg
        quot[off] = coef
        for i in range(dg + 1):
            rem[off + i] = (rem[off + i] - coef * g[i]) % mod
        rem = _poly_trim_mod(rem, mod)
    return _poly_trim_mod(quot, mod)


def _poly_gcd_mod(a: list[int], b: list[int], mod: int) -> list[int] | None:
    x = _poly_trim_mod(a, mod)
    y = _poly_trim_mod(b, mod)
    while len(y) > 1 or y[0] != 0:
        if gcd(y[-1], mod) != 1:
            return None
        inv_l = pow(y[-1], -1, mod)
        while len(x) >= len(y) and (len(x) > 1 or x[0] != 0):
            coef = (x[-1] * inv_l) % mod
            off = len(x) - len(y)
            for i in range(len(y)):
                x[off + i] = (x[off + i] - coef * y[i]) % mod
            x = _poly_trim_mod(x, mod)
        x, y = y, x
    if len(x) == 1 and x[0] == 0:
        return [0]
    if gcd(x[-1], mod) != 1:
        return None
    inv_l = pow(x[-1], -1, mod)
    return [(c * inv_l) % mod for c in x]


def _poly_eval_mod_list(f: list[int], r: int, mod: int) -> int:
    val = 0
    for c in reversed(f):
        val = (val * r + c) % mod
    return val


def _poly_roots_mod_prime(f_monic: list[int], n: int) -> list[int]:
    """General Recursive Cantor-Zassenhaus Equal-Degree Root Finder for monic `f_monic` mod odd prime n.

    Handles cubic (h=3), quartic (h=4), and higher degree Hilbert class polynomials cleanly!
    """
    f = _poly_trim_mod(f_monic, n)
    deg = len(f) - 1
    if deg <= 0:
        return []
    if deg == 1:
        return [(-f[0]) % n]
    if deg == 2:
        q1, q0 = f[1], f[0]
        disc = (q1 * q1 - 4 * q0) % n
        if _jacobi(disc, n) != 1:
            return []
        sd = tonelli_shanks(disc, n)
        inv2 = (n + 1) >> 1
        r1 = ((-q1 + sd) * inv2) % n
        r2 = ((-q1 - sd) * inv2) % n
        out = []
        for rr in (r1, r2):
            if rr not in out and _poly_eval_mod_list(f, rr, n) == 0:
                out.append(rr)
        return out

    # Recursive Cantor-Zassenhaus split on degree >= 3
    half_exp = (n - 1) >> 1
    for shift in (0, 1, 2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        pw = _poly_pow_mod([shift % n, 1], half_exp, f, n)
        pw[0] = (pw[0] - 1) % n
        g = _poly_gcd_mod(f, pw, n)
        if g is None:
            return []
        dg = len(g) - 1
        if 0 < dg < deg:
            h = _poly_div_exact_mod(f, g, n)
            if h is None:
                return []
            roots = _poly_roots_mod_prime(g, n) + _poly_roots_mod_prime(h, n)
            return sorted({r for r in roots if _poly_eval_mod_list(f, r, n) == 0})
    return []


def _cubic_roots_mod_prime(c2: int, c1: int, c0: int, n: int) -> list[int]:
    """Exact Cantor-Zassenhaus root finder for monic cubic x^3 + c2*x^2 + c1*x + c0 == 0 (mod odd prime n)."""
    return _poly_roots_mod_prime([c0 % n, c1 % n, c2 % n, 1], n)


def _lucas_uv_mod(k: int, p_val: int, q_val: int, mod: int) -> tuple[int, int]:
    """Exact O(log k) Lucas (U_k(P, Q), V_k(P, Q)) mod odd `mod`."""
    if k == 0:
        return 0, 2 % mod
    d_val = (p_val * p_val - 4 * q_val) % mod
    inv2 = (mod + 1) >> 1
    u = 1
    v = p_val % mod
    qk = q_val % mod
    for bit_idx in range(k.bit_length() - 2, -1, -1):
        # Double: k -> 2k
        u = (u * v) % mod
        v = (v * v - 2 * qk) % mod
        qk = (qk * qk) % mod
        if (k >> bit_idx) & 1:
            # Add 1: 2k -> 2k + 1
            u_new = ((p_val * u + v) * inv2) % mod
            v_new = ((d_val * u + p_val * v) * inv2) % mod
            u, v = u_new, v_new
            qk = (qk * q_val) % mod
    return u, v


def _factored_part_and_primes(
    m: int,
    small_primes: list[int],
    target_f: int,
    portfolio: AdaptiveFactorPortfolio | None,
) -> tuple[int, list[int]]:
    """Extract a factored part F = prod q_i^{e_i} dividing m (with distinct prime factors `primes_f`)
    stopping early once `F > target_f`!
    """
    rem = m
    f_val = 1
    primes_f: list[int] = []

    for p in small_primes:
        if rem % p == 0:
            primes_f.append(p)
            while rem % p == 0:
                rem //= p
                f_val *= p
            if f_val > target_f:
                return f_val, primes_f
            if rem == 1:
                return f_val, primes_f

    if rem > 1 and is_probable_prime(rem):
        primes_f.append(rem)
        return f_val * rem, primes_f

    # Peel medium prime factors via fast Brent-Rho (handles e.g. 2^128-1 in NIST P-192 & P-384!)
    stack = [rem]
    rho_budget = 30000 if rem.bit_length() > 140 else 8000
    peels = 0
    while stack and f_val <= target_f and peels < 24:
        cur = stack.pop()
        if cur <= 1:
            continue
        if is_probable_prime(cur):
            if cur not in primes_f:
                primes_f.append(cur)
            f_val *= cur
            continue
        peels += 1
        d = brent_pollard_rho(cur, max_iters=rho_budget, max_seeds=3)
        if d is None and cur.bit_length() > 128:
            d = pollard_p_minus_1(cur, b1=2500, b2=2500, bases=(2,))
        if d is None or d <= 1 or d >= cur:
            continue
        stack.append(cur // d)
        stack.append(d)

    if f_val <= target_f and portfolio is not None and rem.bit_length() <= 136:
        res = portfolio.factor_complete(rem, allow_mpqs=False, time_budget_s=0.15)
        for fac in res["factors"]:
            if is_probable_prime(fac):
                if fac not in primes_f:
                    primes_f.append(fac)
                f_val *= fac
                if f_val > target_f:
                    break

    return f_val, primes_f


def _find_lucas_witness(n: int, primes_f: list[int]) -> tuple[int, int] | str | None:
    """Find Lucas (P, Q) witness for Condition (II) of Morrison / BLS75 (N+1).

    Requires (Q | n) = -1 when 2 | F2 so U_{(n+1)/2} is not trivially 0 mod n,
    and (P^2 - 4Q | n) = -1, U_{n+1} == 0 (mod n), gcd(U_{(n+1)/q}, n) == 1 for all q in primes_f.
    """
    need_q_nr = 2 in primes_f
    for q_luc in (-1, 2, 3, 5, 7, 11, -2, -3, 13, 17, 19, -5, 23, 29, 31, 37):
        if q_luc % n == 0 or gcd(abs(q_luc), n) != 1:
            continue
        if need_q_nr and _jacobi(q_luc, n) != -1:
            continue
        for p_luc in range(1, 128):
            d_luc = p_luc * p_luc - 4 * q_luc
            if d_luc % n == 0 or _jacobi(d_luc, n) != -1:
                continue
            u_full, _ = _lucas_uv_mod(n + 1, p_luc, q_luc, n)
            if u_full != 0:
                return "composite"
            all_coprime = True
            for q_i in primes_f:
                u_sub, _ = _lucas_uv_mod((n + 1) // q_i, p_luc, q_luc, n)
                g_sub = gcd(u_sub, n)
                if 1 < g_sub < n:
                    return "composite"
                if g_sub != 1:
                    all_coprime = False
                    break
            if all_coprime:
                return (p_luc, q_luc)
    return None


def _morrison_single_step(
    n: int,
    small_primes: list[int],
    portfolio: AdaptiveFactorPortfolio | None,
) -> dict[str, Any] | None:
    """Exact Generalized Morrison BLS75 Theorem 16 (n+1) Lucas certificate step!

    Works whenever a completely factored part F2 = prod q_i^{e_i} | (n + 1) satisfies F2 > sqrt(n) + 1
    (handles single large prime q > sqrt(n) AND smooth towers like NIST P-192, P-384, Ed448, P-521!).
    """
    if (n & 1) == 0:
        return None
    min_f = isqrt(n) + 1
    f2, primes_f = _factored_part_and_primes(n + 1, small_primes, min_f, portfolio)
    if f2 <= min_f or not primes_f:
        return None
    if any(q >= n for q in primes_f):
        return None
    big_qs = sorted([q_i for q_i in primes_f if q_i >= (1 << 64)], reverse=True)
    if len(big_qs) > 1:
        return None
    wit = _find_lucas_witness(n, primes_f)
    if wit == "composite":
        return {"status": "composite_witness", "n": n}
    if wit is None:
        return None
    p_luc, q_luc = wit
    next_q = big_qs[0] if big_qs else max(primes_f)
    return {
        "status": "step_proven",
        "step_type": "morrison_n_plus_1",
        "n": n,
        "p_luc": p_luc,
        "q_luc": q_luc,
        "f2_primes": primes_f,
        "q": next_q,
    }


def _bls75_combined_single_step(
    n: int,
    small_primes: list[int],
    portfolio: AdaptiveFactorPortfolio | None,
) -> dict[str, Any] | None:
    """Exact Brillhart-Lehmer-Selfridge (1975) Combined (N-1, N+1) Theorem 1 certificate!

    Ported and generalized from HELIX-v0.3/qwen_learning/arms.py:
    With F1 | (N-1) even, F2 | (N+1) even (F2 > 2), Condition (I) on F1, Condition (II) on F2,
    and N < max(F1 + 1, F2 - 1) * (F1 * F2 // 2 + 1), N is provably prime!
    Requires only ~N^(1/3) factored from N-1 and ~N^(1/3) from N+1 (far weaker than sqrt(N)!).
    """
    if (n & 1) == 0:
        return None
    # Target ~N^(1/3) on each side so F1*F2*max(F1,F2)/2 > N
    cuberoot_target = 1 << ((n.bit_length() + 2) // 3 + 2)
    f1, f1_primes = _factored_part_and_primes(n - 1, small_primes, cuberoot_target, portfolio)
    f2, f2_primes = _factored_part_and_primes(n + 1, small_primes, cuberoot_target, portfolio)
    if (f1 & 1) != 0 or (f2 & 1) != 0 or f2 <= 2 or not f1_primes or not f2_primes:
        return None
    if any(q >= n for q in f1_primes) or any(q >= n for q in f2_primes):
        return None
    if n >= max(f1 + 1, f2 - 1) * ((f1 * f2) // 2 + 1):
        return None
    big_qs = sorted(set(q for q in (f1_primes + f2_primes) if q >= (1 << 64)), reverse=True)
    if len(big_qs) > 1:
        return None

    # Condition (I): witness `a` for every prime dividing F1
    wit_a = None
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43):
        if a >= n:
            break
        if pow(a, n - 1, n) != 1:
            return {"status": "composite_witness", "n": n, "witness_a": a}
        ok_a = True
        for q_i in f1_primes:
            g_i = gcd(pow(a, (n - 1) // q_i, n) - 1, n)
            if 1 < g_i < n:
                return {"status": "composite_witness", "n": n, "witness_a": a}
            if g_i != 1:
                ok_a = False
                break
        if ok_a:
            wit_a = a
            break
    if wit_a is None:
        return None

    # Condition (II): Lucas (P, Q) witness for every prime dividing F2
    wit_luc = _find_lucas_witness(n, f2_primes)
    if wit_luc == "composite":
        return {"status": "composite_witness", "n": n}
    if wit_luc is None:
        return None
    p_luc, q_luc = wit_luc
    next_q = big_qs[0] if big_qs else max(f1_primes + f2_primes)
    return {
        "status": "step_proven",
        "step_type": "bls75_combined",
        "n": n,
        "witness_a": wit_a,
        "p_luc": p_luc,
        "q_luc": q_luc,
        "f1_primes": f1_primes,
        "f2_primes": f2_primes,
        "q": next_q,
    }


def _ecpp_single_step(
    n: int,
    small_primes: list[int],
    disc_order: tuple[int, ...],
    portfolio: AdaptiveFactorPortfolio | None,
    skip_qs: set[int] | None = None,
) -> dict[str, Any] | None:
    """Find ONE Goldwasser-Kilian ECPP downrun certificate step reducing prime N -> smaller prime q.

    Covers all 8 class-number-1 CM discriminants and all 18 fundamental class-number-2 Hilbert
    class polynomials (computed & verified at 150-digit precision via Dedekind-Weber j(tau)).
    """
    weber_c = {-7: 15, -11: 32, -19: 96, -43: 960, -67: 5280, -163: 640320}
    hilbert_h2 = {
        -15: (191025, -121287375),
        -20: (-1264000, -681472000),
        -24: (-4834944, 14670139392),
        -35: (117964800, -134217728000),
        -40: (-425692800, 9103145472000),
        -51: (5541101568, 6262062317568),
        -52: (-6896880000, -567663552000000),
        -88: (-6294842640000, 15798135578688000000),
        -91: (10359073013760, -3845689020776448),
        -115: (427864611225600, 130231327260672000),
        -123: (1354146840576000, 148809594175488000000),
        -148: (-39660183801072000, -7898242515936467904000000),
        -187: (4545336381788160000, -3845689020776448000000),
        -232: (-604729957849891344000, 14871070713157137145512000000000),
        -235: (823177419449425920000, 11946621170462723407872000),
        -267: (19683091854079488000000, 531429662672621376897024000000),
        -403: (2452811389229331391979520000, -108844203402491055833088000000),
        -427: (15611455512523783919812608000, 155041756222618916546936832000000),
    }
    # All 16 fundamental class-number-3 cubic Hilbert class polynomials H_D(x) = x^3 + c2*x^2 + c1*x + c0
    # computed and verified at 220-digit precision (residual < 1e-163) via Dedekind-Weber j(tau)!
    hilbert_h3 = {
        -23: (3491750, -5151296875, 12771880859375),
        -31: (39491307, -58682638134, 1566028350940383),
        -59: (30197678080, -140811576541184, 374643194001883136),
        -83: (2691907584000, -41490055168000000, 549755813888000000000),
        -107: (129783279616000, -6764523159552000000, 337618789203968000000000),
        -139: (12183160834031616, -53041786755137667072, 67408489017571610198016),
        -211: (65873587288630099968, 277390576406111100862464, 5310823021408898698117644288),
        -283: (89611323386832801792000, 90839236535446929408000000, 201371843156955365376000000000),
        -307: (805016812009981390848000, -5083646425734146162688000000, 8987619631060626702336000000000),
        -331: (6647404730173793386463232, 368729929041040103875232661504, 56176242840389398230218488594563072),
        -379: (364395404104624239018246144, -121567791009880876719538528321536, 15443600047689011948024601807415148544),
        -499: (3005101108071026200706725969920, -6063717825494266394722392560011051008, 4671133182399954782798673154437441310949376),
        -547: (81297395539631654721637478400000, -139712328431787827943469744128000000, 83303937570678403968635240448000000000),
        -643: (39545575162726134099492467011584000, -6300378505047247876499651797450752000000, 308052554652302847380880841299197952000000000),
        -883: (34903934341011819039224295011933392896000, -151960111125245282033875619529124478976000000, 167990285381627318187575520800123387904000000000),
        -907: (123072080721198402394477590506838687744000, 39181594208014819617565811575376314368000000, 149161274746524841328545894969274007552000000000),
    }
    # 24 fundamental class-number-4 quartic Hilbert class polynomials H_D(x) = x^4 + c3*x^3 + c2*x^2 + c1*x + c0
    # computed and verified at 300-digit precision (residual < 1e-244) via Dedekind-Weber j(tau)!
    hilbert_h4 = {
        -39: (331531596, -429878960946, 109873509788637459, 20919104368024767633),
        -55: (13136684625, -20948398473375, 172576736359017890625, -18577989025032784359375),
        -56: (-16220384512, 2059647197077504, 2257767342088912896, 10064086044321563803648),
        -68: (-178211040000, -75843692160000000, -318507038720000000000, -2089297506304000000000000),
        -84: (-3196800946944, -5663679223085309952, 88821246589810089394176, -5133201653210986057826304),
        -120: (-883067971104000, 26329406807264910336000, -2588458316335175909376000000, 4934510722321469030006784000000),
        -132: (-4736863498464000, -325211610485778048000000, 54984539729717250048000000000, 1656636925108948992000000000000),
        -136: (-8151279336430848, 735960027609078992953344, -1834607111282472051029311488, 2422829169428572504087521656832),
        -155: (96905542950912000, -44477871096357453824000, 20396251654725321097216000000, 37425860028464856284790784000000),
        -168: (-483435712076832000, 336511679671210230144000000, -264691184105480095991808000000000, 496644064976895846912000000000000000),
        -184: (-3215890895076912384, 5767007465145198439020847104, 38705419208160503264676104110080, 114574710497270997578522590458150912),
        -195: (11284411506057216000, 25349140792043819237376000, 104773100319600336175104000000, -233490285492432753672585216000000),
        -203: (27502410406723584000, -83053272156952592384000000, 250634002097696556449792000000000, 31913605837856413057024000000000000),
        -219: (155212323706544357376, 831039118453558669939310592, -15979705448736682450562851012608, 110979720274963942538198675506593792),
        -228: (-399605224650084576000, -7985216535621460489954944000000, 58827548670433207062445836288000000000, 120020259495560805847424176128000000000000),
        -259: (9068999694311625523200, -368189472100537894019530752, 5493320206929896679139197321216, 4384296738486457527093398159228928),
        -280: (-67667966893419063840000, 17602516524144666384420962098176000, -708555761206745670461365038563328000000, 1775168961518724506399346503073398784000000),
        -291: (188155567079341753466880, 10786588141336392324590050738176, 285389231946718842181542553187254272, 21782000952710117887925312635418808680448),
        -292: (-206287709860428304608000, -93693622511929038759497066112000000, 45521551386379385369629968384000000000, -380259461042512404779990642688000000000000),
        -312: (-1258031100283439093280000, 1411168483733488619338991640960000000, -152340504750882110373595179663329280000000000, 1698899690981885675579246225669492736000000000000),
        -323: (3317765887009185280000000, -494846073292941121091010560000000, 73804562114102168041788801024000000000000, -121974636783103604190112617857024000000000000),
        -328: (-5127512346913614444576000, 11610744584144462730131436503424000000, 54802167111836784369290132453376000000000, 88955608603044673650138130944000000000000000),
        -340: (-14383245771217510630675200, -54548817402421378465247510316573696000, 5906485031594874833231597894020684185600000, 43039377624755967291385639037347037184000000),
        -355: (50912008581334742581248000, 6828932041616339922516443136000, -24013762453779394698078584832000000, 167490001660588917859010199158784000000),
    }
    # All 25 fundamental class-number-5 quintic Hilbert class polynomials (Watkins 2004 complete list)
    # H_D(x) = x^5 + c4*x^4 + c3*x^3 + c2*x^2 + c1*x + c0, computed at 360-digit precision (err < 1.2e-269)!
    hilbert_h5 = {
        -47: (2257834125, -9987963828125, 5115161850595703125, -14982472850828613281250, 16042929600623870849609375),
        -79: (1339190283240, -6366718450945836, 1793441424178093483069839, -5859423003994491322155950334, 5458041030919737322344464663391),
        -103: (70292286280125, 85475283659296875, 4941005649165514137656250000, 13355527720114165506172119140625, 28826612937014029067466156005859375),
        -127: (2375421230598750, -30614197896114609375, 5642626198092219066070054687500, -64331030949386896516600669921875000, 319730671478833667491273673675537109375),
        -131: (4130485792112640, -671177121829224448000, 107205484283838454093053952, -60354680538951673475558801408, 144530638394690224075155326369792),
        -179: (1795194552944492544, -2200273236852299356176384, 2672564790656716736213209317376, -23408814596997033103434472837087232, 69366107283027836458026686806432415744),
        -227: (360082897644683264000, -2562327002832961536000000000, 18227340807938993794580480000000000, -2111118203460821622718464000000000000, 5085472193216544027705344000000000000000),
        -347: (26032472194627246481408000, -7715358558261498003922616320000000, 2286617351979618165608274471157760000000000, -76862513895106262259943954448384000000000000, 184912732321277851630780880519168000000000000000),
        -443: (52095503201744864610381824000, -194566138410048201097018632830976000000, 726664457760516471225292785548752060416000000000, -645677619572710007907896290848702201856000000000000, 1580383899632304069192804677639613710336000000000000000),
        -523: (15928926361335375229020229632000, -236957616665436077155248242688000000, 13395061255385032931309223149568000000000, -8335801454396454796105214853120000000000000, 3397618365767017867913805692928000000000000000),
        -571: (400497845154831586723701480652800, 818520809154613065770038265334290448384, 4398250752422094811238689419574422303726895104, -16319730975176203906274913715913862844512542392320, 15283054453672803818066421650036653646232315192410112),
        -619: (8816350462749494490997859322396672, -87016716912343398450728998742124757254144, 326238883724948585436745550058572488040138145792, 28493830345553696446401792570748375365356507652685824, 1646062182335949197810917415545902866747444946845936123904),
        -683: (453918858809750227974703697494016000, -348849132150121827613917484442174019862528000000, 268100148999161642690747540961044577891601065443328000000000, -5025162304773332210314910428254527856822229389017088000000000000, 26166115688569819428666837825663510027688881422336000000000000000000),
        -691: (733155214316421345930476736919437312, 6703571995070311798431761340831465046278144, 162256308439015306053871060497929160439748974608384, -9744515674227833316204230178037052905354521396539031552, 2881012171895295750002031701073564303892269058276549227184128),
        -739: (12301647126979210892135760009684713472, -521202850366310037383168135322581564217360384, 8435175478606501944760514102198191107943823755444224, -39465098292737222691630856494517926607508369968554049536, 70879256868963610140332287398622548391739243260758328344576),
        -787: (188607826190137802296622247543103488000, 69003057677093510781188231291411103744000000, 16295872719960594906811990015695057321984000000000, 17969534868961880720450029518624242270208000000000000, 121799441042213268250468077932063490048000000000000000000),
        -947: (969285419584981893143448179709100896256000, -95925831671373391613819628116008945992178543362048000000, 9493349427387940653432106335736508248255562379877296382148608000000000, 138392022610291656780042207674445576504764510661377409324941312000000000000, 20199776314224058950365890537565315358777099022469188831674368000000000000000000),
        -1051: (170566836806239391545422096319774885221433344, 74010210743744060468842095314484372058081554805555200, 84072685629795186930092590274005854385288302697479331815358464, 609478936308852703138855519171409018549012233989963733448483930112, 8743043565409016736756337526364572620943665551429688944132020955512832),
        -1123: (5270819845653305357116482008859297909325824000, 22349204940161721553488598505833419202533261312000000, 60970880543121897498770914917110161705048360353792000000000, -11882827525751670729580856303717922468701235314688000000000000, 1809906887755628098044099196443063823751970816000000000000000000),
        -1723: (430473126428685627917807961121230497816202334067122176000, 100007681683305113853711203615180993147700655452479029248000000, 8147352112441079339114932116215629522948839835223967399936000000000, -25585666741501267588751437947480472614496645764581393694720000000000000, 22117636276671147862840290439621705704748794677800451702784000000000000000),
        -1747: (1064178758997417055856124713452790702387631331694727168000, -1073980648086639795645379984231813344252858982220169216000000, -5035877279568158128379680839999923826224948571172503552000000000, 490532026749899358428380180583698110640057609931980800000000000000, 10972276008883064285080011870718249401446538792690253824000000000000000),
        -1867: (89755014833202823144487504645057894143187931042124775424000, -10557876447102477661186151238644596127207141266739286333456384000000, 6263821649035332499821670679192496191611885050408415035156766654464000000000, -417666456716082105125094342082637063107409343852345940493085161029632000000000000, 328043617100733300406098627198236644161849525109185520718517210187825152000000000000000),
        -2203: (10928022023566789669783068114819419427253014142627272930054144000, -684401425530722070770087830239856822349161438497919341493890318336000000, 21640569628318338155418587236281230588430084772239571168625744182002057216000000000, -136125812590732504314763782112143869965497676192764476144106058214793019392000000000000, 217049315120963111446606786614831619271467826257075291824999096037895307264000000000000000),
        -2347: (1254200008892825161202591449810348856556695501877957727675109376000, 3850392729356723089776031377897241173629209744573099844793532416000000, -3974980164212098708353473429081552320904452727132783329325088768000000000, -275005605893225872283528922063608430694556156276885172134243991552000000000000, 901644569922562159908075052673194391591813593885976890680803328000000000000000000),
        -2683: (46939054890138039541090570578284916766453800683280728875816043274240000, -239604677226145548257568705238807644964803277307165530139680701834854400000000, 332217934831843316166822577187571931306604468831007814954178159155441827840000000000, -302940399280383744660448145173115256445404252345773292018673267122565545984000000000000, 401582160082250340418163965666567927009157113311106944233010240700809216000000000000000000),
    }
    # 25 Weber Modular Function Class Polynomials W_D(x) for class numbers h = 6..11 (72x smaller than H_D!)
    # Format: D -> (sgn24, mult24, exp_k, sign16, ascending_coeffs_c0_to_ch)
    # Mapping root w of W_D(w)=0 (mod p) to CM j-invariant: t = sgn24 * mult24 * w^exp_k, j = (t + sign16)^3 / t (mod p)
    weber_high_h = {
        -71: (-1, 1, 24, 16, (-1, 2, 1, -1, -1, -1, 1, 1)),
        -87: (-1, 1, 8, 16, (-1, 13, 11, -4, 4, 1, 1)),
        -95: (-1, 1, 24, 16, (-1, 2, 2, -1, -2, 1, 0, -1, 1)),
        -104: (1, 64, 12, 16, (-1, -2, 2, 0, -2, -2, 1)),
        -111: (-1, 1, 8, 16, (-1, 21, 26, -14, -4, 11, 6, 1, 1)),
        -116: (1, 1, 6, -16, (-64, -288, -80, 16, 20, -18, 1)),
        -119: (-1, 1, 12, 16, (1, -6, -21, -20, -9, -9, -1, 8, 6, 3, 1)),
        -143: (-1, 1, 12, 16, (1, -12, 6, 5, -9, -17, -9, 0, 6, 3, 1)),
        -151: (-1, 1, 24, 16, (-1, 3, 1, 3, 0, 1, 1, 1)),
        -152: (1, 1, 12, 16, (8, 0, -32, -40, -16, 0, 1)),
        -183: (-1, 1, 8, 16, (-1, 71, 53, -157, 98, -10, -11, 1, 1)),
        -199: (-1, 1, 24, 16, (-1, 5, -3, 3, 0, 0, 3, 0, 1, 1)),
        -223: (-1, 1, 24, 16, (-1, 5, 0, -1, 4, 1, 0, 1)),
        -244: (1, 1, 6, -16, (-64, -960, -96, -384, 24, -60, 1)),
        -247: (-1, 1, 24, 16, (-1, 4, 7, 7, 6, 3, 1)),
        -271: (-1, 1, 24, 16, (-1, 5, 6, 5, -3, -6, -3, 3, 1, 1, 0, 1)),
        -295: (-1, 1, 24, 16, (-1, 8, -9, 1, 7, -10, 7, -3, 1)),
        -319: (-1, 1, 24, 16, (-1, 6, 9, 5, 1, 2, 10, 14, 11, 5, 1)),
        -367: (-1, 1, 24, 16, (-1, 9, -3, 2, 0, -2, 6, -1, -2, 1)),
        -415: (-1, 1, 24, 16, (-1, 10, 1, 7, 11, -2, 14, -2, 6, 0, 1)),
        -424: (1, 64, 12, 16, (-1, -11, -5, 6, 5, -11, 1)),
        -436: (1, 1, 6, -16, (-64, -3744, 2496, -72, -624, -234, 1)),
        -463: (-1, 1, 24, 16, (-1, 11, 9, 8, 7, 7, 3, 1)),
        -472: (1, 1, 12, 16, (8, -64, -32, -72, -16, -16, 1)),
        -487: (-1, 1, 24, 16, (-1, 13, -4, 4, -7, 4, -1, 1)),
    }
    weber_high_h.update(extended_weber_table())
    bound = (isqrt(isqrt(n)) + 1) ** 2

    for d in disc_order:
        if _jacobi(d, n) != 1:
            continue
        d_abs = -d
        r0 = tonelli_shanks((-d_abs) % n, n)
        if (r0 * r0) % n != (-d_abs) % n:
            continue
        if (r0 - d) & 1:
            r0 = n - r0
        sol = cornacchia_solve(4 * n, d_abs, r0)
        if sol is None:
            continue
        a_val, b_val = sol

        # Atkin-Morain Stage-1/Stage-2 Separation:
        # For all d not in (-3, -4), test BOTH candidate group orders m = n + 1 +- a FIRST before ever
        # running expensive Cantor-Zassenhaus root finding on H_D(x) / W_D(x) (50x-100x speedup on >= 512b!).
        checked_m: dict[int, int | None] = {}
        winning_ms: list[tuple[int, int]] = []
        if d not in (-3, -4):
            for m_cand in (n + 1 - a_val, n + 1 + a_val):
                if m_cand <= bound or m_cand in checked_m:
                    continue
                q_val = _extract_large_probable_prime(m_cand, small_primes, bound, portfolio)
                checked_m[m_cand] = q_val
                if q_val is not None and bound < q_val < n and (skip_qs is None or q_val not in skip_qs):
                    winning_ms.append((m_cand, q_val))
            if not winning_ms:
                continue

        # Assemble candidate (A, B, m, j_inv) curves ONLY for winning orders!
        options: list[tuple[int, int, int, int]] = []  # (A, B, m, j_inv)
        if d == -3:
            if (n - 1) % 3 != 0:
                continue
            noncube = 2
            while noncube < 96 and pow(noncube, (n - 1) // 3, n) == 1:
                noncube += 1
            m_cands = [n + 1 + a_val, n + 1 - a_val]
            if ((a_val + 3 * b_val) & 1) == 0:
                t1 = (a_val + 3 * b_val) >> 1
                t2 = abs(a_val - 3 * b_val) >> 1
                m_cands.extend([n + 1 + t1, n + 1 - t1, n + 1 + t2, n + 1 - t2])
            b_twists = [1, noncube % n, (noncube * noncube) % n]
            for bt in b_twists:
                for mc in m_cands:
                    if mc > bound:
                        options.append((0, bt, mc, 0))
        elif d == -4:
            nr = 2
            while nr < 96 and _jacobi(nr, n) != -1:
                nr += 1
            m_cands = [n + 1 - a_val, n + 1 + a_val, n + 1 - 2 * b_val, n + 1 + 2 * b_val]
            for at in (1, 4 % n, nr % n, (nr * nr * nr) % n):
                for mc in m_cands:
                    if mc > bound:
                        options.append((at, 0, mc, 1728 % n))
        else:
            j_roots_all: list[int] = []
            if d in weber_c:
                c = weber_c[d] % n
                if c != 0:
                    j_roots_all = [pow((-c) % n, 3, n)]
            elif d in hilbert_h2:
                b_poly, c_poly = hilbert_h2[d]
                disc_p = (b_poly * b_poly - 4 * c_poly) % n
                if _jacobi(disc_p, n) == 1:
                    rd = tonelli_shanks(disc_p, n)
                    if (rd * rd) % n == disc_p:
                        inv2 = pow(2, -1, n)
                        j1 = ((-b_poly + rd) * inv2) % n
                        j2 = ((-b_poly - rd) * inv2) % n
                        j_roots_all = [j1] if j1 == j2 else [j1, j2]
            elif d in hilbert_h3:
                c2_p, c1_p, c0_p = hilbert_h3[d]
                j_roots_all = _cubic_roots_mod_prime(c2_p, c1_p, c0_p, n)
            elif d in hilbert_h4:
                c3_p, c2_p, c1_p, c0_p = hilbert_h4[d]
                j_roots_all = _poly_roots_mod_prime([c0_p % n, c1_p % n, c2_p % n, c3_p % n, 1], n)
            elif d in hilbert_h5:
                c4_p, c3_p, c2_p, c1_p, c0_p = hilbert_h5[d]
                j_roots_all = _poly_roots_mod_prime([c0_p % n, c1_p % n, c2_p % n, c3_p % n, c4_p % n, 1], n)
            elif d in weber_high_h:
                sgn24, mult24, exp_k, sign16, w_coeffs = weber_high_h[d]
                w_roots = _poly_roots_mod_prime([c % n for c in w_coeffs], n)
                seen_j: set[int] = set()
                for wr in w_roots:
                    if wr == 0:
                        continue
                    t_val = (sgn24 * mult24 * pow(wr, exp_k, n)) % n
                    if t_val == 0:
                        continue
                    j_root = (pow((t_val + sign16) % n, 3, n) * pow(t_val, -1, n)) % n
                    if j_root not in seen_j:
                        seen_j.add(j_root)
                        j_roots_all.append(j_root)
            if not j_roots_all:
                continue
            nr = 2
            while nr < 96 and _jacobi(nr, n) != -1:
                nr += 1
            nr2 = (nr * nr) % n
            nr3 = (nr2 * nr) % n
            for j_root in j_roots_all:
                cp = _ecpp_curve_from_j(j_root, n)
                if cp is None:
                    continue
                ac, bc = cp
                tw_a, tw_b = (ac * nr2) % n, (bc * nr3) % n
                # Test BOTH quadratic twists against every winning group order m_win!
                for m_win, _ in winning_ms:
                    options.append((ac, bc, m_win, j_root))
                    options.append((tw_a, tw_b, m_win, j_root))

        # Verify witness point P: m*P = O and (m/q)*P != O
        for ac, bc, m_cand, j_inv in options:
            if m_cand <= bound:
                continue
            if m_cand not in checked_m:
                checked_m[m_cand] = _extract_large_probable_prime(m_cand, small_primes, bound, portfolio)
            q_val = checked_m[m_cand]
            if q_val is None or q_val <= bound or q_val >= n:
                continue
            if skip_qs is not None and q_val in skip_qs:
                continue
            for sx in range(1, 24):
                pt = _ecpp_find_point(n, ac, bc, start_x=sx * 5, tries=12)
                if pt is None:
                    continue
                try:
                    mult = _ec_mul_aff(pt, m_cand, ac, n)
                    if mult is not None:
                        break  # Curve order does not divide m_cand; next twist!
                    wit = _ec_mul_aff(pt, m_cand // q_val, ac, n)
                except (ValueError, ZeroDivisionError):
                    return {"status": "composite_witness", "n": n, "d": d}
                if wit is not None:
                    return {
                        "status": "step_proven",
                        "n": n,
                        "d": d,
                        "a_cornacchia": a_val,
                        "b_cornacchia": b_val,
                        "j": j_inv,
                        "curve_a": ac,
                        "curve_b": bc,
                        "order_m": m_cand,
                        "q": q_val,
                        "point": [pt[0], pt[1]],
                    }
    return None


def _pocklington_single_step(
    n: int,
    small_primes: list[int],
    portfolio: AdaptiveFactorPortfolio | None,
) -> dict[str, Any] | None:
    """Exact Generalized Pocklington BLS75 Theorem 4 (n-1) certificate step!

    Works whenever a completely factored part F1 = prod q_i^{e_i} | (n - 1) satisfies F1 > sqrt(n),
    finding witness `a` with `a^(n-1) == 1 (mod n)` and `gcd(a^((n-1)//q_i) - 1, n) == 1` for all q_i | F1.
    """
    min_f = isqrt(n)
    f1, primes_f = _factored_part_and_primes(n - 1, small_primes, min_f, portfolio)
    if f1 <= min_f or not primes_f:
        return None
    if any(q >= n for q in primes_f):
        return None
    big_qs = sorted([q_i for q_i in primes_f if q_i >= (1 << 64)], reverse=True)
    if len(big_qs) > 1:
        return None
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43):
        if a >= n:
            break
        if pow(a, n - 1, n) != 1:
            return {"status": "composite_witness", "n": n, "witness_a": a}
        all_ok = True
        for q_i in primes_f:
            g_i = gcd(pow(a, (n - 1) // q_i, n) - 1, n)
            if 1 < g_i < n:
                return {"status": "composite_witness", "n": n, "witness_a": a}
            if g_i != 1:
                all_ok = False
                break
        if all_ok:
            next_q = big_qs[0] if big_qs else max(primes_f)
            return {
                "status": "step_proven",
                "step_type": "pocklington_n_minus_1",
                "n": n,
                "witness_a": a,
                "f1_primes": primes_f,
                "q": next_q,
            }
    return None


def ecpp_prove_prime(
    n: int,
    *,
    max_depth: int = 16,
    trial_limit: int = 70000,
    time_budget_s: float = 12.0,
) -> dict[str, Any]:
    """Full multi-step recursive Primality Prover uniting 66-discriminant Goldwasser-Kilian ECPP
    (h = 1, 2, 3, 4 Hilbert polynomials), Generalized Pocklington (n-1), Generalized Morrison (n+1),
    and Combined BLS75 (n-1, n+1) Theorem 1 down to deterministic 12-base Miller-Rabin (< 2^64).
    """
    if type(n) is not int or n < 2:
        raise ValueError("n must be an exact integer >= 2")
    t0 = perf_counter()
    if n < (1 << 64):
        ok = is_probable_prime(n)
        return {
            "n": str(n) if n.bit_length() > 53 else n,
            "proven": ok,
            "method": "deterministic_12base_mr64",
            "steps": [],
            "elapsed_ms": round((perf_counter() - t0) * 1000.0, 3),
        }
    if not is_probable_prime(n):
        return {
            "n": str(n),
            "proven": False,
            "method": "miller_rabin_composite",
            "steps": [],
            "elapsed_ms": round((perf_counter() - t0) * 1000.0, 3),
        }

    small_primes = sieve_primes_upto(trial_limit)
    disc_order = (
        -3, -4, -11, -19, -43, -163, -67, -7,
        -15, -20, -24, -35, -40, -51, -52, -88, -91, -115,
        -123, -148, -187, -232, -235, -267, -403, -427,
        -23, -31, -59, -83, -107, -139, -211, -283,
        -307, -331, -379, -499, -547, -643, -883, -907,
        -39, -55, -56, -68, -84, -120, -132, -136,
        -155, -168, -184, -195, -203, -219, -228, -259,
        -280, -291, -292, -312, -323, -328, -340, -355,
        -47, -79, -103, -127, -131, -179, -227, -347, -443,
        -523, -571, -619, -683, -691, -739, -787, -947, -1051,
        -1123, -1723, -1747, -1867, -2203, -2347, -2683,
        -71, -87, -95, -104, -111, -116, -119, -143, -151,
        -152, -183, -199, -223, -244, -247, -271, -295, -319,
        -367, -415, -424, -436, -463, -472, -487,
    ) + tuple(extended_weber_table().keys())
    portfolio = AdaptiveFactorPortfolio()

    steps: list[dict[str, Any]] = []
    skip_qs: set[int] = set()
    backtracks = 0
    cur = n
    while cur >= (1 << 64) and len(steps) < max_depth and (perf_counter() - t0) < time_budget_s:
        step = None
        # Fast-path structured N+-1 check first (instant 1-step proof for Mersenne, Proth, Solinas,
        # NIST P-192, P-384, Ed448, P-521 without scanning 66 ECPP discriminants!)
        tz_minus = ((cur - 1) & -(cur - 1)).bit_length() - 1
        tz_plus = ((cur + 1) & -(cur + 1)).bit_length() - 1
        if tz_plus >= 16:
            step = _morrison_single_step(cur, small_primes, portfolio)
            if step is not None and int(step["q"]) in skip_qs:
                step = None
        if step is None and tz_minus >= 16:
            step = _pocklington_single_step(cur, small_primes, portfolio)
            if step is not None and int(step["q"]) in skip_qs:
                step = None
        if step is None and (tz_minus >= 12 or tz_plus >= 12):
            step = _bls75_combined_single_step(cur, small_primes, portfolio)
            if step is not None and int(step["q"]) in skip_qs:
                step = None
        if step is None:
            step = _ecpp_single_step(cur, small_primes, disc_order, portfolio, skip_qs=skip_qs)
            if step is not None and step["status"] == "step_proven":
                step["step_type"] = "ecpp_gk"
        if step is None:
            step = _pocklington_single_step(cur, small_primes, portfolio)
            if step is not None and int(step["q"]) in skip_qs:
                step = None
        if step is None:
            step = _morrison_single_step(cur, small_primes, portfolio)
            if step is not None and int(step["q"]) in skip_qs:
                step = None
        if step is None:
            step = _bls75_combined_single_step(cur, small_primes, portfolio)
            if step is not None and int(step["q"]) in skip_qs:
                step = None
        if step is None:
            if steps and backtracks < 12:
                # Backtrack one ECPP step, ban the dead-end intermediate prime `cur`, and pick next curve!
                skip_qs.add(cur)
                prev_st = steps.pop()
                cur = int(prev_st["n"])
                backtracks += 1
                continue
            return {
                "n": str(n),
                "proven": False,
                "method": "ecpp_discriminants_exhausted",
                "steps": steps,
                "stalled_at": str(cur),
                "elapsed_ms": round((perf_counter() - t0) * 1000.0, 3),
            }
        if step["status"] == "composite_witness":
            return {
                "n": str(n),
                "proven": False,
                "method": "composite_witness",
                "steps": steps,
                "elapsed_ms": round((perf_counter() - t0) * 1000.0, 3),
            }
        steps.append(step)
        cur = int(step["q"])

    proven = cur < (1 << 64) and is_probable_prime(cur)
    return {
        "n": str(n),
        "proven": proven,
        "method": "recursive_ecpp_pocklington_morrison_bls75" if proven else "ecpp_depth_or_time_cap",
        "base_prime_mr64": str(cur),
        "steps": steps,
        "elapsed_ms": round((perf_counter() - t0) * 1000.0, 3),
    }


def _ecpp_parallel_slice_worker(args: tuple[int, tuple[int, ...], int, set[int]]) -> dict[str, Any] | None:
    """Worker scanning a disjoint slice of discriminants for one ECPP step on large primes (>= 512b)."""
    n_cur, disc_slice, trial_limit, skip_qs = args
    small_p = sieve_primes_upto(trial_limit)
    st = _ecpp_single_step(n_cur, small_p, disc_slice, None, skip_qs=skip_qs)
    if st is not None and st.get("status") == "step_proven":
        st["step_type"] = "ecpp_gk"
    return st


def ecpp_prove_prime_parallel(
    n: int,
    *,
    workers: int | None = None,
    max_depth: int = 80,
    trial_limit: int = 120000,
    time_budget_s: float = 180.0,
) -> dict[str, Any]:
    """24-Core Parallel 242-Discriminant Weber ECPP Prover for large unstructured primes (512..1024+ bits!).

    Emits the exact same standalone certificate schema verified independently by `verify_ecpp_certificate`.
    """
    if type(n) is not int or n < 2:
        raise ValueError("n must be an exact integer >= 2")
    if n.bit_length() < 480:
        return ecpp_prove_prime(n, max_depth=max_depth, trial_limit=min(trial_limit, 70000), time_budget_s=time_budget_s)
    t0 = perf_counter()
    if not is_probable_prime(n):
        return {
            "n": str(n),
            "proven": False,
            "method": "miller_rabin_composite",
            "steps": [],
            "elapsed_ms": round((perf_counter() - t0) * 1000.0, 3),
        }

    all_discs = (
        -3, -4, -11, -19, -43, -163, -67, -7,
        -15, -20, -24, -35, -40, -51, -52, -88, -91, -115,
        -123, -148, -187, -232, -235, -267, -403, -427,
        -23, -31, -59, -83, -107, -139, -211, -283,
        -307, -331, -379, -499, -547, -643, -883, -907,
        -39, -55, -56, -68, -84, -120, -132, -136,
        -155, -168, -184, -195, -203, -219, -228, -259,
        -280, -291, -292, -312, -323, -328, -340, -355,
        -47, -79, -103, -127, -131, -179, -227, -347, -443,
        -523, -571, -619, -683, -691, -739, -787, -947, -1051,
        -1123, -1723, -1747, -1867, -2203, -2347, -2683,
        -71, -87, -95, -104, -111, -116, -119, -143, -151,
        -152, -183, -199, -223, -244, -247, -271, -295, -319,
        -367, -415, -424, -436, -463, -472, -487,
    ) + tuple(extended_weber_table().keys())
    n_workers = workers if workers is not None else min(16, max(2, (os.cpu_count() or 4) - 4))
    slices = [all_discs[i::n_workers] for i in range(n_workers)]

    steps: list[dict[str, Any]] = []
    skip_qs: set[int] = set()
    backtracks = 0
    cur = n

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        while cur >= (1 << 64) and len(steps) < max_depth and (perf_counter() - t0) < time_budget_s:
            # Below 480 bits, finish the tail instantaneously in-process!
            if cur.bit_length() < 480:
                tail = ecpp_prove_prime(cur, max_depth=max_depth - len(steps), time_budget_s=max(5.0, time_budget_s - (perf_counter() - t0)))
                if tail["proven"]:
                    steps.extend(tail["steps"])
                    cur = int(tail.get("base_prime_mr64", 2))
                    break
                if steps and backtracks < 12:
                    skip_qs.add(cur)
                    cur = int(steps.pop()["n"])
                    backtracks += 1
                    continue
                break

            futs = [pool.submit(_ecpp_parallel_slice_worker, (cur, sl, trial_limit, skip_qs)) for sl in slices if sl]
            best_step: dict[str, Any] | None = None
            for fut in as_completed(futs):
                res = fut.result()
                if res is not None:
                    if res.get("status") == "composite_witness":
                        for f in futs:
                            f.cancel()
                        return {
                            "n": str(n),
                            "proven": False,
                            "method": "composite_witness",
                            "steps": steps,
                            "elapsed_ms": round((perf_counter() - t0) * 1000.0, 3),
                        }
                    if best_step is None:
                        best_step = res
                        for f in futs:
                            f.cancel()
                        break
            if best_step is None:
                if steps and backtracks < 12:
                    skip_qs.add(cur)
                    cur = int(steps.pop()["n"])
                    backtracks += 1
                    continue
                return {
                    "n": str(n),
                    "proven": False,
                    "method": "ecpp_discriminants_exhausted",
                    "steps": steps,
                    "stalled_at": str(cur),
                    "elapsed_ms": round((perf_counter() - t0) * 1000.0, 3),
                }
            steps.append(best_step)
            cur = int(best_step["q"])

    proven = cur < (1 << 64) and is_probable_prime(cur)
    return {
        "n": str(n),
        "proven": proven,
        "method": "parallel_242disc_weber_ecpp" if proven else "ecpp_depth_or_time_cap",
        "base_prime_mr64": str(cur),
        "steps": steps,
        "elapsed_ms": round((perf_counter() - t0) * 1000.0, 3),
    }


def _reconstruct_factored_part(target: int, cur_n: int, primes_list: list[int]) -> tuple[int, list[int]] | None:
    """Independently verify primes_list divide target and return (F_prod, big_qs >= 2^64)."""
    if not primes_list or len(set(primes_list)) != len(primes_list):
        return None
    rem = target
    f_prod = 1
    big_qs: list[int] = []
    for qi in primes_list:
        if qi < 2 or qi >= cur_n or rem % qi != 0:
            return None
        while rem % qi == 0:
            rem //= qi
            f_prod *= qi
        if qi >= (1 << 64):
            big_qs.append(qi)
        elif not is_probable_prime(qi):
            return None
    return f_prod, big_qs


def verify_ecpp_certificate(n: int, cert: dict[str, Any]) -> bool:
    """100% independent verifier for recursive ECPP / Pocklington / Morrison / BLS75 certificate chains."""
    if not cert.get("proven"):
        return False
    steps = cert.get("steps", [])
    if n < (1 << 64):
        return len(steps) == 0 and is_probable_prime(n)
    if not steps:
        return False
    cur = n
    for st in steps:
        if int(st["n"]) != cur:
            return False
        stype = st.get("step_type", "ecpp_gk")
        q = int(st["q"])
        if stype == "lucas_lehmer_mersenne":
            exponent = st.get("exponent")
            if type(exponent) is not int or exponent < 2 or q != 2:
                return False
            if cur != (1 << exponent) - 1 or not is_probable_prime(exponent):
                return False
            prime, _method, _meta = _mersenne_lucas_lehmer_exact(exponent, alt_fft=True)
            if not prime:
                return False
            cur = q
            continue
        if stype == "pocklington_n_minus_1":
            a = int(st["witness_a"])
            f1_primes = [int(x) for x in st.get("f1_primes", [q])]
            rec = _reconstruct_factored_part(cur - 1, cur, f1_primes)
            if rec is None:
                return False
            f1_prod, big_qs = rec
            if f1_prod <= isqrt(cur) or len(big_qs) > 1 or (big_qs and big_qs[0] != q):
                return False
            if pow(a, cur - 1, cur) != 1:
                return False
            for qi in f1_primes:
                if gcd(pow(a, (cur - 1) // qi, cur) - 1, cur) != 1:
                    return False
            cur = q
            continue
        if stype == "morrison_n_plus_1":
            p_luc = int(st["p_luc"])
            q_luc = int(st["q_luc"])
            d_luc = p_luc * p_luc - 4 * q_luc
            f2_primes = [int(x) for x in st.get("f2_primes", [q])]
            if (cur & 1) == 0 or not f2_primes:
                return False
            if _jacobi(d_luc, cur) != -1 or gcd(abs(q_luc), cur) != 1:
                return False
            rec = _reconstruct_factored_part(cur + 1, cur, f2_primes)
            if rec is None:
                return False
            f2_prod, big_qs = rec
            if f2_prod <= isqrt(cur) + 1 or len(big_qs) > 1 or (big_qs and big_qs[0] != q):
                return False
            u_full, _ = _lucas_uv_mod(cur + 1, p_luc, q_luc, cur)
            if u_full != 0:
                return False
            for qi in f2_primes:
                u_sub, _ = _lucas_uv_mod((cur + 1) // qi, p_luc, q_luc, cur)
                if gcd(u_sub, cur) != 1:
                    return False
            cur = q
            continue
        if stype == "bls75_combined":
            a = int(st["witness_a"])
            p_luc = int(st["p_luc"])
            q_luc = int(st["q_luc"])
            d_luc = p_luc * p_luc - 4 * q_luc
            f1_primes = [int(x) for x in st.get("f1_primes", [])]
            f2_primes = [int(x) for x in st.get("f2_primes", [])]
            if (cur & 1) == 0 or not f1_primes or not f2_primes:
                return False
            if _jacobi(d_luc, cur) != -1 or gcd(abs(q_luc), cur) != 1:
                return False
            rec1 = _reconstruct_factored_part(cur - 1, cur, f1_primes)
            rec2 = _reconstruct_factored_part(cur + 1, cur, f2_primes)
            if rec1 is None or rec2 is None:
                return False
            f1_prod, big1 = rec1
            f2_prod, big2 = rec2
            if (f1_prod & 1) != 0 or (f2_prod & 1) != 0 or f2_prod <= 2:
                return False
            if cur >= max(f1_prod + 1, f2_prod - 1) * ((f1_prod * f2_prod) // 2 + 1):
                return False
            big_all = sorted(set(big1 + big2), reverse=True)
            if len(big_all) > 1 or (big_all and big_all[0] != q):
                return False
            # Verify Condition (I) on F1
            if pow(a, cur - 1, cur) != 1:
                return False
            for qi in f1_primes:
                if gcd(pow(a, (cur - 1) // qi, cur) - 1, cur) != 1:
                    return False
            # Verify Condition (II) on F2
            u_full, _ = _lucas_uv_mod(cur + 1, p_luc, q_luc, cur)
            if u_full != 0:
                return False
            for qi in f2_primes:
                u_sub, _ = _lucas_uv_mod((cur + 1) // qi, p_luc, q_luc, cur)
                if gcd(u_sub, cur) != 1:
                    return False
            cur = q
            continue
        # Goldwasser-Kilian ECPP step verification
        ac = int(st["curve_a"])
        bc = int(st["curve_b"])
        m_ord = int(st["order_m"])
        px, py = int(st["point"][0]), int(st["point"][1])
        bound = (isqrt(isqrt(cur)) + 1) ** 2
        if not (bound < q < cur and m_ord % q == 0):
            return False
        disc = (4 * pow(ac, 3, cur) + 27 * pow(bc, 2, cur)) % cur
        if gcd(disc, cur) != 1:
            return False
        if (py * py - (px * px * px + ac * px + bc)) % cur != 0:
            return False
        try:
            wit = _ec_mul_aff((px, py), m_ord // q, ac, cur)
            if wit is None:
                return False
            zero_pt = _ec_mul_aff(wit, q, ac, cur)
            if zero_pt is not None:
                return False
        except (ValueError, ZeroDivisionError):
            return False
        cur = q
    return cur < (1 << 64) and is_probable_prime(cur)


# ---------------------------------------------------------------------------
# 2. Exact LLL Lattice Reduction, X-Scaled Coppersmith Small Roots & SIS Solver
# ---------------------------------------------------------------------------
def _gs_exact(basis: list[list[int]]) -> tuple[list[list[Fraction]], list[list[Fraction]], list[Fraction]]:
    dim = len(basis)
    n_cols = len(basis[0])
    b_star: list[list[Fraction]] = []
    mu: list[list[Fraction]] = [[Fraction(0)] * dim for _ in range(dim)]
    norms: list[Fraction] = []
    for i in range(dim):
        v = [Fraction(x) for x in basis[i]]
        for j in range(i):
            if norms[j] == 0:
                mu[i][j] = Fraction(0)
                continue
            dot = sum(v[c] * b_star[j][c] for c in range(n_cols))
            c_ij = dot / norms[j]
            mu[i][j] = c_ij
            v = [v[c] - c_ij * b_star[j][c] for c in range(n_cols)]
        mu[i][i] = Fraction(1)
        b_star.append(v)
        norms.append(sum(x * x for x in v))
    return b_star, mu, norms


def lll_reduce_exact(basis: list[list[int]], delta: Fraction = Fraction(3, 4), max_swaps: int = 5000) -> list[list[int]]:
    """Exact integer LLL reduction using cached rational Gram-Schmidt (recomputed only on swaps)."""
    dim = len(basis)
    if dim <= 1:
        return [list(v) for v in basis]
    n_cols = len(basis[0])
    b = [list(v) for v in basis]
    _, mu, norms = _gs_exact(b)
    k = 1
    swaps = 0
    while k < dim and swaps < max_swaps:
        for j in range(k - 1, -1, -1):
            c_kj = mu[k][j]
            if abs(c_kj) > Fraction(1, 2):
                q_int = int((c_kj + Fraction(1, 2)).numerator // (c_kj + Fraction(1, 2)).denominator) if c_kj >= 0 else -int((-c_kj + Fraction(1, 2)).numerator // (-c_kj + Fraction(1, 2)).denominator)
                if q_int != 0:
                    for col in range(n_cols):
                        b[k][col] -= q_int * b[j][col]
                    for m_i in range(j + 1):
                        mu[k][m_i] -= q_int * mu[j][m_i]
        lhs = norms[k]
        rhs = (delta - mu[k][k - 1] * mu[k][k - 1]) * norms[k - 1]
        if lhs >= rhs:
            k += 1
        else:
            b[k], b[k - 1] = b[k - 1], b[k]
            _, mu, norms = _gs_exact(b)
            k = max(k - 1, 1)
            swaps += 1
    return b


def _eval_poly(coeffs: list[int], x: int) -> int:
    val = 0
    for c in reversed(coeffs):
        val = val * x + c
    return val


def _integer_roots_bounded(coeffs: list[int], x_bound: int) -> list[int]:
    """Find integer roots in [-x_bound, x_bound] using exact divisor check + float-guided integer refinement."""
    p = list(coeffs)
    while len(p) > 1 and p[-1] == 0:
        p.pop()
    roots: set[int] = set()
    while len(p) > 1 and p[0] == 0:
        roots.add(0)
        p = p[1:]
    deg = len(p) - 1
    if deg <= 0:
        return sorted(roots)
    if deg == 1:
        if p[0] % p[1] == 0:
            r = -p[0] // p[1]
            if abs(r) <= x_bound:
                roots.add(r)
        return sorted(roots)
    # Use numpy polynomial companion-matrix roots (scaled for numerical stability!) then exact integer verification!
    import numpy as np
    max_c = max(abs(c) for c in p)
    if max_c == 0:
        return sorted(roots)
    scale = float(max_c)
    p_hi_to_lo = np.array([float(c) / scale for c in reversed(p)], dtype=np.float64)
    if abs(p_hi_to_lo[0]) > 0.0:
        for r_c in np.roots(p_hi_to_lo):
            if abs(r_c.imag) < 1e-3 and abs(r_c.real) <= float(x_bound) + 2.0:
                r0 = int(round(r_c.real))
                for cand in (r0 - 1, r0, r0 + 1):
                    if abs(cand) <= x_bound and _eval_poly(p, cand) == 0:
                        roots.add(cand)
    return sorted(roots)


def _binomial_poly(a: int, power: int) -> list[int]:
    res = [1]
    for _ in range(power):
        res = [0] + res
        for i in range(len(res) - 1):
            res[i] += a * res[i + 1]
    return res


def coppersmith_small_root(
    n: int,
    p_tilde: int,
    *,
    x_bound: int | None = None,
    m: int = 3,
    t_extra: int = 2,
) -> dict[str, Any]:
    """X-Scaled Univariate Howgrave-Graham / Coppersmith Lattice Attack:
    Recovers exact factor p = p_tilde + x0 when |x0| <= x_bound (< ~N^{1/4}) via LLL!

    100% independently verified: a candidate is accepted ONLY if `1 < p < n and n % p == 0`.
    """
    t0 = perf_counter()
    if type(n) is not int or type(p_tilde) is not int or not (2 <= p_tilde < n):
        raise ValueError("need exact integers 2 <= p_tilde < n")
    xb = x_bound if x_bound is not None else max(2, isqrt(isqrt(n)) // 2)
    width = m + t_extra + 1

    # Construct X-scaled Howgrave-Graham lattice basis:
    #   Row i (0 <= i < m):      n^{m - i} * (p_tilde + X*y)^i
    #   Row m + j (0 <= j < t):  (X*y)^j * (p_tilde + X*y)^m
    # Notice `p | f(x0)` => `p^m | g_r(x0)` for every row r!
    rows: list[list[int]] = []
    for i in range(m):
        poly = _binomial_poly(p_tilde, i)
        n_pow = n ** (m - i)
        row = [0] * width
        x_pow = 1
        for k, c in enumerate(poly):
            row[k] = c * n_pow * x_pow
            x_pow *= xb
        rows.append(row)
    poly_m = _binomial_poly(p_tilde, m)
    for j in range(t_extra + 1):
        row = [0] * width
        for k, c in enumerate(poly_m):
            if j + k < width:
                row[j + k] = c * (xb ** (j + k))
        rows.append(row)

    reduced = lll_reduce_exact(rows)
    for row in reduced:
        # Unscale column k by X^k to recover integer polynomial h(x) = sum_k (row[k] / X^k) * x^k
        unscaled: list[int] = []
        valid_div = True
        x_pow = 1
        for k in range(width):
            if row[k] % x_pow != 0:
                valid_div = False
                break
            unscaled.append(row[k] // x_pow)
            x_pow *= xb
        if not valid_div:
            continue
        for root in _integer_roots_bounded(unscaled, xb):
            cand_p = p_tilde + root
            if 1 < cand_p < n and n % cand_p == 0:
                return {
                    "found": True,
                    "method": "coppersmith_x_scaled_lll",
                    "p": cand_p,
                    "q": n // cand_p,
                    "offset_x0": root,
                    "x_bound": xb,
                    "lattice_dim": len(rows),
                    "elapsed_ms": round((perf_counter() - t0) * 1000.0, 3),
                }
    return {
        "found": False,
        "method": "coppersmith_x_scaled_lll",
        "x_bound": xb,
        "lattice_dim": len(rows),
        "elapsed_ms": round((perf_counter() - t0) * 1000.0, 3),
    }


def sis_lattice_solve(a_mat: list[list[int]], target: list[int], q: int) -> dict[str, Any]:
    """Weighted Kannan-embedded Short Integer Solution (SIS) solver `A e == target (mod q)` via exact LLL."""
    m = len(a_mat)
    n = len(a_mat[0])
    # Weight modular residual columns by W so any nonzero residual pays >= W,
    # while true short solution (0_m, -e, 1) has tiny norm sqrt(||e||^2 + 1)!
    weight = max(q * 2, 16)
    basis: list[list[int]] = []
    for r in range(m):
        v = [0] * (m + n + 1)
        v[r] = weight * q
        basis.append(v)
    for c in range(n):
        v = [0] * (m + n + 1)
        for r in range(m):
            v[r] = weight * (a_mat[r][c] % q)
        v[m + c] = 1
        basis.append(v)
    vt = [0] * (m + n + 1)
    for r in range(m):
        vt[r] = weight * (target[r] % q)
    vt[m + n] = 1
    basis.append(vt)

    reduced = lll_reduce_exact(basis)
    cands: list[list[int]] = []
    for vec in reduced:
        if all(vec[r] == 0 for r in range(m)) and vec[m + n] in (1, -1):
            sgn = -1 if vec[m + n] == 1 else 1
            e = [sgn * int(vec[m + c]) for c in range(n)]
            if any(e) and e not in cands:
                cands.append(e)
        for sgn in (1, -1):
            e0 = [sgn * int(vec[m + c]) for c in range(n)]
            if any(e0) and e0 not in cands:
                cands.append(e0)
    for e in cands:
        if all(sum(a_mat[r][c] * e[c] for c in range(n)) % q == target[r] % q for r in range(m)):
            norm = (sum(x * x for x in e)) ** 0.5
            return {"solved": True, "e": e, "norm": round(norm, 4), "verified": True}
    return {"solved": False, "verified": False}


# ---------------------------------------------------------------------------
# 3. 4x4x4 DNA-Codon Dyadic Cube, 16 Tetrahedra, 24 Rotations & Packed-LCM Filter
# ---------------------------------------------------------------------------
def _build_cube_rotations() -> tuple[tuple[tuple[int, ...], ...], ...]:
    mats = []
    for perm in itertools.permutations(range(3)):
        inv_cnt = sum(perm[i] > perm[j] for i in range(3) for j in range(i + 1, 3))
        p_sgn = -1 if (inv_cnt & 1) else 1
        for signs in itertools.product((-1, 1), repeat=3):
            if p_sgn * signs[0] * signs[1] * signs[2] == 1:
                mats.append(
                    tuple(
                        tuple(signs[r] if c == perm[r] else 0 for c in range(3))
                        for r in range(3)
                    )
                )
    ident = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    return (ident,) + tuple(sorted(m for m in mats if m != ident))


def dyadic_cube_geometry(n: int, *, rotation: int = 0) -> dict[str, Any]:
    """Build exact 4x4x4 DNA-codon dyadic cube geometry matching HELIX `geometry.py`:
      * 64 persistent codon addresses (A=(0,0), C=(0,1), G=(1,0), T=(1,1), low-bit-first)
      * 24 exact orientation-preserving integer rotations SO(3, Z)
      * 16 opposed Red/Blue twist-parity tetrahedra
      * 37-position diagonal [1,1,1] hexagonal projection
      * Native inverse-5 wheel k -> (51 + 13k) mod 64 (single 64-cycle!)
      * Raw mod-8 product survivors AND Tower log5 angle-sum slice (when n == 1 mod 4)
    """
    if type(n) is not int or n < 2:
        raise ValueError("n must be an exact integer >= 2")
    if type(rotation) is not int or not (0 <= rotation <= 23):
        raise ValueError("rotation must be in [0, 23]")

    alphabet = ("A", "C", "G", "T")
    letter_bits = {"A": (0, 0), "C": (0, 1), "G": (1, 0), "T": (1, 1)}
    rots = _build_cube_rotations()
    mat = rots[rotation]

    def rot_pt(pt: tuple[int, int, int], m_rot: tuple[tuple[int, ...], ...]) -> tuple[int, int, int]:
        return tuple(
            sum(m_rot[r][c] * pt[c] for c in range(3)) + (3 if -1 in m_rot[r] else 0)
            for r in range(3)
        )  # type: ignore[return-value]

    cells: list[dict[str, Any]] = []
    for letters in itertools.product(alphabet, repeat=3):
        codon = "".join(letters)
        x = y = 0
        for b, ch in enumerate(codon):
            ax, ay = letter_bits[ch]
            x |= ax << b
            y |= ay << b
        idx = sum((((x >> b) & 1) + 2 * ((y >> b) & 1)) << (2 * b) for b in range(3))
        coord = (idx // 16, (idx // 4) % 4, idx % 4)
        cells.append({"id": idx, "codon": codon, "x": x, "y": y, "coord": coord})
    cells.sort(key=lambda c: c["id"])

    n_mod8 = n & 7
    base_keep = [((c["x"] * c["y"]) & 7) == n_mod8 for c in cells]

    diag_groups: dict[tuple[int, int], list[int]] = {}
    for c in cells:
        rc = rot_pt(c["coord"], mat)
        proj = (rc[0] - rc[2], rc[1] - rc[2])
        c["rotated_coord"] = list(rc)
        c["diagonal_proj"] = list(proj)
        c["survives_mod8"] = base_keep[c["id"]]
        c["twist_color"] = "red" if (sum(v >> 1 for v in c["coord"]) & 1) == 0 else "blue"
        diag_groups.setdefault(proj, []).append(c["id"])

    tetrahedra = []
    for eps in itertools.product((0, 1), repeat=3):
        for twist in (0, 1):
            ids = [
                c["id"] for c in cells
                if tuple(v & 1 for v in c["coord"]) == eps
                and (sum(v >> 1 for v in c["coord"]) & 1) == twist
            ]
            tetrahedra.append({"id": len(tetrahedra), "parity": list(eps), "twist": twist, "color": "red" if twist == 0 else "blue", "cell_ids": ids})

    wheel = [(51 + 13 * k) & 63 for k in range(64)]
    # Verify single 64-cycle length
    cyc_len = 0
    cur = 0
    seen_w = set()
    while cur not in seen_w:
        seen_w.add(cur)
        cur = wheel[cur]
        cyc_len += 1

    tower_slice: dict[str, Any] = {"applicable": False, "cell_ids": []}
    if (n & 3) == 1:
        ang = next(a for a in range(8) if pow(5, a, 32) == (n & 31))
        tower_slice = {
            "applicable": True,
            "log5_mod8": ang,
            "cell_ids": [c["id"] for c in cells if ((c["x"] + c["y"]) & 7) == ang],
        }

    # Count how many of the 24 rotations blindly preserve the mod-8 mask
    blind_preserved = 0
    for m_r in rots:
        dest_ids = [p[0] * 16 + p[1] * 4 + p[2] for p in (rot_pt(c["coord"], m_r) for c in cells)]
        if all(base_keep[i] == base_keep[j] for i, j in enumerate(dest_ids)):
            blind_preserved += 1

    return {
        "n": str(n) if n.bit_length() > 53 else n,
        "rotation_id": rotation,
        "rotation_count": len(rots),
        "blind_mask_preserving_rotations": blind_preserved,
        "survivor_count_mod8": sum(base_keep),
        "diagonal_distinct_positions": len(diag_groups),
        "tetrahedra_count": len(tetrahedra),
        "native_wheel_cycle_length": cyc_len,
        "tower_angle_sum_slice": tower_slice,
        "cells": cells,
        "tetrahedra": tetrahedra,
    }


def build_packed_lcm_fermat_mask(n: int, moduli: tuple[int, ...] = (16, 24)) -> dict[str, Any]:
    """HELIX exact packed-LCM quadratic-residue Fermat filter (necessary condition `a^2 - n` is QR mod m).
    Intersects moduli on their exact LCM (e.g., lcm(16, 24) = 48, lcm(64, 96) = 192).
    """
    period = lcm(*moduli)
    combined = (1 << period) - 1
    for m in moduli:
        qr = 0
        for r in range(m):
            qr |= 1 << ((r * r) % m)
        nm = n % m
        allowed = 0
        for a in range(m):
            if qr & (1 << ((a * a - nm) % m)):
                allowed |= 1 << a
        lifted = 0
        for off in range(0, period, m):
            lifted |= allowed << off
        combined &= lifted
    kept = combined.bit_count()
    return {
        "moduli": list(moduli),
        "lcm_period": period,
        "allowed_residues": kept,
        "survival_fraction": round(float(kept) / float(period), 5),
        "mask_bits": combined,
    }


# ---------------------------------------------------------------------------
# 4. Exact Dickman rho(u) Smoothness Integrator (Zero Static Module Tables)
# ---------------------------------------------------------------------------
def dickman_rho(u: float, *, step: float = 0.005) -> float:
    """Exact trapezoidal delayed-ODE integration of Dickman's rho: rho'(u) = -rho(u-1)/u, rho=1 on (0,1]."""
    if u <= 1.0:
        return 1.0
    n_steps = int(u / step) + 2
    table = [1.0] * n_steps

    def at(val: float) -> float:
        if val <= 0.0:
            return 1.0
        pos = val / step
        idx = int(pos)
        if idx + 1 >= n_steps:
            return table[-1]
        frac = pos - idx
        return table[idx] * (1.0 - frac) + table[idx + 1] * frac

    for i in range(1, n_steps):
        x = i * step
        if x <= 1.0:
            continue
        prev = table[i - 1]
        d_now = at(x - 1.0)
        d_prev = at(x - 1.0 - step)
        slope = 0.5 * (d_now / x + d_prev / max(1e-12, x - step))
        table[i] = max(0.0, prev - step * slope)
    return at(u)


def siqs_smoothness_forecast(bits: int, b_bound: int) -> dict[str, float]:
    """Forecast B-smoothness probability for a SIQS polynomial value (~2^{bits/2}) using Dickman's rho."""
    half_bits = max(1.0, 0.5 * float(bits))
    u = half_bits * log(2.0) / log(float(max(2, b_bound)))
    prob = dickman_rho(u)
    return {
        "n_bits": float(bits),
        "b_bound": float(b_bound),
        "u_ratio": round(u, 4),
        "dickman_rho_u": prob,
        "expected_trials_per_full_rel": round(1.0 / max(prob, 1e-18), 1),
    }


def _choose_ibdwt_len(exponent: int, *, alt: bool = False) -> int:
    """Choose a 5-smooth even FFT length N targeting ~16.8 bits/limb for exact Crandall-Fagin IBDWT.

    When `alt=True`, selects the next strictly larger 5-smooth length so prover and independent
    verifier operate on two distinct irrational-base radix decompositions and carry schedules.
    """
    target = max(256, (exponent * 10 + 167) // 168)
    limit = target * 3 + 64
    smooths: list[int] = []
    v2 = 2
    while v2 <= limit:
        v3 = v2
        while v3 <= limit:
            v5 = v3
            while v5 <= limit:
                if v5 >= target:
                    smooths.append(v5)
                v5 *= 5
            v3 *= 3
        v2 <<= 1
    smooths.sort()
    if alt and len(smooths) >= 2:
        return smooths[1]
    return smooths[0] if smooths else (1 << target.bit_length())


def _mersenne_ll_ibdwt_watched(
    exponent: int,
    fft_len: int,
    *,
    enable_watchdog: bool = True,
    poll_interval_ms: int = 25,
    checkpoint_interval: int = 4096,
    max_rollbacks: int = 8,
    inject_faults: dict[int, str] | None = None,
) -> tuple[bool, float, dict[str, Any]] | None:
    """Exact Crandall-Fagin (1994) IBDWT Lucas-Lehmer core with Round 21 Rolling SSE4.2 CRC32C Watchdog.

    When native Rust kernels are loaded and `enable_watchdog=True` (for `exponent >= 20,000`), spawns
    an ultra-lightweight low-priority background Rust thread that continuously hashes the static
    weight/base tables (`w`, `w_inv`, `bases`, `inv_bases`) and double-buffered 64-byte-aligned
    checkpoints using hardware SSE4.2 `_mm_crc32_u64` + XOR-fold. On any detected RAM table corruption
    or live NaN/Inf/rounding-guard breach (`err >= 0.20`), repairs tables in place and rolls back to
    the last CRC32C-verified checkpoint automatically.

    Honest fault-detection scope: catches 100% of static table flips, dormant checkpoint flips, and
    live overflow/NaN/Inf/fractional state flips; a silent integer-to-integer live limb flip is caught
    by independent dual-radix verification (`alt_fft=True`, distinct `N2 != N1`).
    """
    try:
        import numpy as np
        try:
            from scipy.fft import irfft, rfft
        except ImportError:
            def rfft(x, overwrite_x=False):
                return np.fft.rfft(x)

            def irfft(x, n=None, overwrite_x=False):
                return np.fft.irfft(x, n=n)
    except ImportError:
        return None

    j = np.arange(fft_len, dtype=np.int64)
    c0 = (j * exponent + fft_len - 1) // fft_len
    c1 = ((j + 1) * exponent + fft_len - 1) // fft_len
    widths = (c1 - c0).astype(np.int64)
    bases_i = (1 << widths).astype(np.int64)
    bases = np.ascontiguousarray(bases_i.astype(np.float64))
    inv_bases = np.ascontiguousarray(1.0 / bases)
    frac = (c0 * fft_len - j * exponent) / float(fft_len)
    w = np.ascontiguousarray(np.exp2(frac))
    w_inv = np.ascontiguousarray(np.exp2(-frac))

    def _repair_tables_inplace() -> None:
        bases[:] = bases_i.astype(np.float64)
        inv_bases[:] = 1.0 / bases
        w[:] = np.exp2(frac)
        w_inv[:] = np.exp2(-frac)

    x = np.zeros(fft_len, dtype=np.float64)
    x[0] = 4.0
    buf = np.empty(fft_len, dtype=np.float64)
    max_err = 0.0
    rust_lib = load_rust_kernels()
    total_steps = exponent - 2
    wd_meta: dict[str, Any] = {"watchdog_enabled": False}

    if rust_lib is not None:
        c_f64_p = ctypes.POINTER(ctypes.c_double)
        np.multiply(x, w, out=buf)
        p_wi = w_inv.ctypes.data_as(c_f64_p)
        p_w = w.ctypes.data_as(c_f64_p)
        p_b = bases.ctypes.data_as(c_f64_p)
        p_ib = inv_bases.ctypes.data_as(c_f64_p)
        p_x = x.ctypes.data_as(c_f64_p)
        p_buf = buf.ctypes.data_as(c_f64_p)

        use_wd = bool(enable_watchdog and (exponent >= 20000 or inject_faults))
        wd_handle = (
            rust_lib.ibdwt_watchdog_start(fft_len, p_w, p_wi, p_b, p_ib, p_x, int(poll_interval_ms))
            if use_wd
            else None
        )
        fired_faults: set[int] = set()
        rollbacks_done = 0
        ckpt_step = max(256, int(checkpoint_interval))
        poll_stride = 256 if inject_faults else 512

        def _do_rollback(cur_step: int) -> int | None:
            nonlocal rollbacks_done
            if not wd_handle or rollbacks_done >= max_rollbacks:
                return None
            _repair_tables_inplace()
            rb = int(rust_lib.ibdwt_watchdog_rollback(wd_handle, p_x))
            if rb > cur_step:
                return None
            np.multiply(x, w, out=buf)
            rollbacks_done += 1
            return rb

        try:
            with np.errstate(over="ignore", invalid="ignore"):
                step = 0
                while step < total_steps:
                    if inject_faults and step in inject_faults and step not in fired_faults:
                        fired_faults.add(step)
                        kind = inject_faults[step]
                        if kind == "buf_exp_flip":
                            idx_f = min(1337, fft_len - 1)
                            buf_u64 = buf.view(np.uint64)
                            buf_u64[idx_f] ^= np.uint64(1 << 61)
                        elif kind == "table_w_flip":
                            idx_f = min(777, fft_len - 1)
                            w_u64 = w.view(np.uint64)
                            w_u64[idx_f] ^= np.uint64(1 << 50)

                    y = rfft(buf, overwrite_x=True)
                    y *= y
                    raw = irfft(y, n=fft_len, overwrite_x=True)
                    err = float(
                        rust_lib.ibdwt_carry_fuse_f64(
                            fft_len,
                            raw.ctypes.data_as(c_f64_p),
                            p_wi,
                            p_w,
                            p_b,
                            p_ib,
                            p_x,
                            p_buf,
                        )
                    )
                    if not isfinite(err) or err >= 0.20:
                        rb = _do_rollback(step)
                        if rb is not None:
                            step = rb
                            continue
                        return None  # Strict exactness guard: never trust marginal FFT rounding!

                    if err > max_err:
                        max_err = err
                    step += 1

                    if wd_handle:
                        if (step % poll_stride == 0) or (step == total_steps):
                            if int(rust_lib.ibdwt_watchdog_poll_faults(wd_handle)) > 0:
                                rb = _do_rollback(step)
                                if rb is not None:
                                    step = rb
                                    continue
                                return None
                        if (step % ckpt_step == 0) and (step < total_steps):
                            if int(rust_lib.ibdwt_watchdog_poll_faults(wd_handle)) == 0:
                                rust_lib.ibdwt_watchdog_snapshot(wd_handle, step, p_x)
        finally:
            if wd_handle:
                stats = WatchdogStats()
                rust_lib.ibdwt_watchdog_stop(wd_handle, ctypes.byref(stats))
                wd_meta = {
                    "watchdog_enabled": True,
                    "watchdog_sweeps": int(stats.sweeps),
                    "watchdog_rollbacks": int(stats.rollbacks),
                    "watchdog_last_ckpt_step": int(stats.last_ckpt_step),
                    "watchdog_golden_crc32c": f"0x{int(stats.golden_hash):016x}",
                }
    else:
        carry = np.empty(fft_len, dtype=np.float64)
        diff = np.empty(fft_len, dtype=np.float64)
        for _ in range(total_steps):
            np.multiply(x, w, out=buf)
            y = rfft(buf, overwrite_x=True)
            y *= y
            raw = irfft(y, n=fft_len, overwrite_x=True)
            raw *= w_inv
            np.rint(raw, out=x)
            np.subtract(raw, x, out=diff)
            np.abs(diff, out=diff)
            err = float(diff.max())
            if err > max_err:
                max_err = err
                if max_err >= 0.20:
                    return None  # Strict exactness guard: never trust marginal FFT rounding!
            x[0] -= 2.0
            while True:
                np.multiply(x, inv_bases, out=carry)
                np.rint(carry, out=carry)
                if not carry.any():
                    break
                np.multiply(carry, bases, out=diff)
                x -= diff
                x[1:] += carry[:-1]
                x[0] += carry[-1]

    xi = x.astype(np.int64)
    for _ in range(6):
        c = xi >> widths
        if not c.any():
            break
        xi -= c << widths
        xi[1:] += c[:-1]
        xi[0] += c[-1]
    is_zero = bool(np.all(xi == 0) or np.all(xi == bases_i - 1))
    return is_zero, max_err, wd_meta


def _mersenne_ll_ibdwt(exponent: int, fft_len: int) -> tuple[bool, float] | None:
    """Backwards-compatible wrapper around `_mersenne_ll_ibdwt_watched`."""
    res = _mersenne_ll_ibdwt_watched(exponent, fft_len, enable_watchdog=True)
    if res is None:
        return None
    return res[0], res[1]


def ibdwt_watchdog_fault_injection_test(exponent: int = 44497) -> dict[str, Any]:
    """Controlled live cosmic-ray fault-injection verification of the Rolling SSE4.2 CRC32C Watchdog.

    Runs four cases on `M_exponent` (default `M44497`, 13,395 digits):
      1. Clean baseline with watchdog OFF,
      2. Clean run with rolling SSE4.2 CRC32C watchdog ON (measures overhead),
      3. Unprotected run with two injected RAM bit-flips (live exponent-up flip + silent weight-table flip),
      4. Watchdog-protected run with the exact same two RAM bit-flips (proving live rollback & recovery).
    """
    n_fft = _choose_ibdwt_len(exponent, alt=False)
    s1 = max(2000, exponent // 3)
    s2 = max(4000, (2 * exponent) // 3)
    faults = {s1: "buf_exp_flip", s2: "table_w_flip"}

    t0 = perf_counter()
    r_off = _mersenne_ll_ibdwt_watched(exponent, n_fft, enable_watchdog=False)
    dt_off = perf_counter() - t0

    t1 = perf_counter()
    r_on = _mersenne_ll_ibdwt_watched(exponent, n_fft, enable_watchdog=True, poll_interval_ms=25)
    dt_on = perf_counter() - t1

    t2 = perf_counter()
    r_unprot = _mersenne_ll_ibdwt_watched(exponent, n_fft, enable_watchdog=False, inject_faults=faults)
    dt_unprot = perf_counter() - t2

    t3 = perf_counter()
    r_recov = _mersenne_ll_ibdwt_watched(
        exponent, n_fft, enable_watchdog=True, poll_interval_ms=5, inject_faults=faults
    )
    dt_recov = perf_counter() - t3

    return {
        "exponent": exponent,
        "fft_len": n_fft,
        "fault_steps": faults,
        "clean_off": {
            "prime": bool(r_off[0]) if r_off is not None else None,
            "max_round_err": round(r_off[1], 8) if r_off is not None else None,
            "elapsed_s": round(dt_off, 4),
        },
        "clean_watchdog_on": {
            "prime": bool(r_on[0]) if r_on is not None else None,
            "max_round_err": round(r_on[1], 8) if r_on is not None else None,
            "elapsed_s": round(dt_on, 4),
            "overhead_pct": round(100.0 * (dt_on - dt_off) / max(1e-6, dt_off), 2),
            **(r_on[2] if r_on is not None else {}),
        },
        "fault_injected_unprotected": {
            "prime": bool(r_unprot[0]) if r_unprot is not None else None,
            "aborted_or_wrong": (r_unprot is None) or (not bool(r_unprot[0])),
            "elapsed_s": round(dt_unprot, 4),
        },
        "fault_injected_watchdog_recovered": {
            "prime": bool(r_recov[0]) if r_recov is not None else None,
            "max_round_err": round(r_recov[1], 8) if r_recov is not None else None,
            "elapsed_s": round(dt_recov, 4),
            **(r_recov[2] if r_recov is not None else {}),
        },
    }


def _mersenne_lucas_lehmer_exact(exponent: int, *, alt_fft: bool = False) -> tuple[bool, str, dict[str, Any]]:
    """Exact Lucas-Lehmer core with:
      - Crandall-Fagin IBDWT FFT (`scipy.fft` + step-by-step `max_round_err < 0.20` + rolling CRC32C watchdog) for p >= 10,000,
      - Zero-division Mersenne bit-shift reduction `(sq & n) + (sq >> p)` (or gmpy2) for p < 10,000.
    """
    if exponent == 2:
        return True, "lucas_lehmer", {}
    if exponent >= 10000:
        n_fft = _choose_ibdwt_len(exponent, alt=alt_fft)
        ibdwt_res = _mersenne_ll_ibdwt_watched(exponent, n_fft, enable_watchdog=True, poll_interval_ms=25)
        if ibdwt_res is not None:
            ok, max_err, wd_meta = ibdwt_res
            extra: dict[str, Any] = {"fft_len": n_fft, "max_round_err": round(max_err, 8)}
            extra.update(wd_meta)
            return ok, "lucas_lehmer_ibdwt", extra
    n = (1 << exponent) - 1
    try:
        from gmpy2 import mpz
        m = mpz(n)
        s = mpz(4)
        for _ in range(exponent - 2):
            sq = s * s - 2
            s = (sq & m) + (sq >> exponent)
            if s >= m:
                s -= m
        return bool(s == 0 or s == m), "lucas_lehmer_gmpy2", {}
    except ImportError:
        s = 4
        for _ in range(exponent - 2):
            sq = s * s - 2
            s = (sq & n) + (sq >> exponent)
            if s >= n:
                s -= n
        return bool(s == 0 or s == n), "lucas_lehmer_shift_python", {}


def _mersenne_lucas_lehmer(exponent: int) -> tuple[bool, str]:
    """Exact Lucas-Lehmer test core; returns (is_prime, method_label)."""
    prime, method, _ = _mersenne_lucas_lehmer_exact(exponent, alt_fft=False)
    return prime, method


def lucas_lehmer_prime_test(exponent: int) -> dict[str, Any]:
    """Exact Lucas-Lehmer primality test for Mersenne numbers M_p = 2^p - 1.

    This is an independent second proof method used to cross-check a recursive
    ECPP / Morrison certificate for a Mersenne prime: it neither consumes nor
    trusts the certificate. Only a prime exponent can produce a Mersenne prime;
    a composite exponent is reported honestly as composite without a loop.
    """
    if type(exponent) is not int or exponent < 2:
        raise ValueError("exponent must be an exact integer >= 2")
    if not is_probable_prime(exponent):
        return {"exponent": exponent, "mersenne_prime": False,
                "method": "exponent_composite", "elapsed_ms": 0.0}
    started = perf_counter()
    prime, method, extra = _mersenne_lucas_lehmer_exact(exponent, alt_fft=False)
    n = (1 << exponent) - 1
    elapsed = (perf_counter() - started) * 1000.0
    out: dict[str, Any] = {
        "exponent": exponent,
        "bits": n.bit_length(),
        "digits": len(str(n)),
        "mersenne_prime": bool(prime),
        "method": method,
        "elapsed_ms": round(elapsed, 3),
    }
    out.update(extra)
    return out


def mersenne_certificate(exponent: int) -> dict[str, Any]:
    """Emit an exact Lucas-Lehmer certificate for M_p = 2^p - 1.

    Uses Crandall-Fagin IBDWT FFT with strict step-by-step rounding bound (`max_round_err < 0.20`)
    for p >= 10,000 and zero-division Mersenne shift-add for p < 10,000. Independent verification
    in `verify_ecpp_certificate` recomputes from scratch using a distinct 5-smooth FFT length.
    """
    if type(exponent) is not int or exponent < 2:
        raise ValueError("exponent must be an exact integer >= 2")
    started = perf_counter()
    n = (1 << exponent) - 1
    if not is_probable_prime(exponent):
        return {"n": str(n), "proven": False, "method": "exponent_composite",
                "steps": [], "elapsed_ms": round((perf_counter() - started) * 1000.0, 3)}
    prime, method, extra = _mersenne_lucas_lehmer_exact(exponent, alt_fft=False)
    elapsed = round((perf_counter() - started) * 1000.0, 3)
    if not prime:
        return {"n": str(n), "proven": False, "method": "lucas_lehmer_composite",
                "steps": [], "elapsed_ms": elapsed}
    step: dict[str, Any] = {
        "status": "step_proven",
        "step_type": "lucas_lehmer_mersenne",
        "n": str(n),
        "exponent": exponent,
        "q": 2,
        "method": method,
    }
    step.update(extra)
    return {"n": str(n), "proven": True, "method": "lucas_lehmer_mersenne",
            "steps": [step], "elapsed_ms": elapsed,
            "bits": n.bit_length(), "digits": len(str(n))}

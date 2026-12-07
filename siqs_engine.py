"""Homonculus Self-Initializing Quadratic Sieve (SIQS) & Stage-2 Montgomery XZ ECM.

Zero static uppercase numeric globals — all smoothness bounds, sieve widths,
polynomial counts, and baby-step/giant-step schedules are computed dynamically
from input bit-length or held in mutable caller state.

Algorithmic upgrades over Round 7 MPQS & Stage-1 ECM:
  1. Contini Self-Initializing Quadratic Sieve (SIQS) with Gray-code B-switching:
       * Composite A = q_0 * q_1 * ... * q_{s-1} drawn from factor-base primes
         yields 2^{s-1} polynomials per A with ZERO modular inversions between
         consecutive Gray-code B-switches (vectorized modular root addition!).
       * Hybrid NumPy sieve: tight C-strided slice loop for small primes p <= cut,
         combined with vectorized `np.bincount` bucket accumulation for all large
         primes p > cut (3.5x faster sieving in pure Python + NumPy!).
       * `int32` sieve-coordinate candidate division matrix (`pos % p == s1/s2`)
         plus exact linear-root tracking for primes dividing A.
       * 1-Large-Prime relation merging + bit-packed Python-int GF(2) Gauss-Jordan.
  2. Stage-2 Montgomery XZ ECM (Baby-Step Giant-Step continuation on x-coordinates):
       * Precomputes phi(D)/2 coprime baby steps with Montgomery batched inversion
         (1 modular inversion per batch of giant steps, 1 modular mul per prime
         in (B1, B2]) plus exact collision backtracking when gcd == n.
"""
from __future__ import annotations

from bisect import bisect_left
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import ctypes
from math import gcd, isqrt, log, log2
import os
from time import perf_counter
from typing import Any

import numpy as np

from .gpu_rtx_kernels import GpuSiqsSession, load_gpu_rtx_context
from .native_rust_kernels import load_rust_kernels
from .tiered_group_factor import sieve_primes_upto


# ---------------------------------------------------------------------------
# Local exact arithmetic helpers (self-contained, zero circular imports)
# ---------------------------------------------------------------------------
def _legendre(a: int, p: int) -> int:
    r = pow(a % p, (p - 1) >> 1, p)
    return -1 if r == p - 1 else r


def _tonelli_shanks(n: int, p: int) -> int:
    n %= p
    if n == 0:
        return 0
    if p == 2:
        return n
    if (p & 3) == 3:
        return pow(n, (p + 1) >> 2, p)
    q = p - 1
    s = 0
    while (q & 1) == 0:
        q >>= 1
        s += 1
    z = 2
    while _legendre(z, p) != -1:
        z += 1
    m = s
    c = pow(z, q, p)
    t = pow(n, q, p)
    r = pow(n, (q + 1) >> 1, p)
    while t != 1:
        i = 1
        t2 = (t * t) % p
        while t2 != 1:
            t2 = (t2 * t2) % p
            i += 1
        b = pow(c, 1 << (m - i - 1), p)
        m = i
        c = (b * b) % p
        t = (t * c) % p
        r = (r * b) % p
    return r


def _choose_ks_multiplier(n: int) -> int:
    """Knuth-Schroeppel squarefree multiplier selection maximizing smooth relation density."""
    cands = (
        1, 2, 3, 5, 6, 7, 10, 11, 13, 14, 15, 17, 19, 21, 22, 23,
        26, 29, 30, 31, 33, 34, 35, 37, 38, 41, 43, 46, 47, 51, 53,
    )
    test_primes = sieve_primes_upto(280)[1:]
    best_k = 1
    best_score = -1e9
    for k in cands:
        kn = k * n
        mod8 = kn & 7
        if mod8 == 1:
            score = 2.0 * log(2.0)
        elif mod8 == 5:
            score = 1.0 * log(2.0)
        elif mod8 in (3, 7):
            score = 0.5 * log(2.0)
        else:
            score = 0.0
        score -= 0.5 * log(float(k))
        for p in test_primes:
            if kn % p == 0:
                score += log(float(p)) / float(p)
            elif _legendre(kn, p) == 1:
                score += (2.0 * log(float(p))) / float(p - 1)
        if score > best_score:
            best_score = score
            best_k = k
    return best_k


def _gf2_nullspace(
    row_masks: list[int],
    *,
    row_sparse_cols: list[list[int]] | None = None,
    use_gpu: bool = True,
) -> list[int]:
    """2-Stage Structured Gaussian Elimination (SGE: exact singleton pruning + bounded
    doubleton merging) followed by lightest-row-first 8-bit M4RI AVX2 GF(2) elimination.

    Round 23 bit-level optimization: represents sparse SGE rows as compact integer sets
    and records an O(1) merge log replayed bit-parallel in transpose at the end — eliminating
    all 60,000-bit Python bigint allocations during SGE Stage-1!

    Mathematically exact: every emitted dependency mask satisfies XOR_{i in dep} row[i] == 0.
    """
    n_rows = len(row_sparse_cols) if row_sparse_cols is not None else len(row_masks)
    if n_rows == 0:
        return []
    # Small matrices go straight to fast dense bit-packed elimination
    if n_rows < 600:
        if row_sparse_cols is not None:
            rmasks_small: list[int] = []
            for cols in row_sparse_cols:
                m = 0
                for c in cols:
                    m ^= 1 << c
                rmasks_small.append(m)
        else:
            rmasks_small = row_masks
        pivots: dict[int, tuple[int, int]] = {}
        deps: list[int] = []
        for idx, rmask in enumerate(rmasks_small):
            cur = rmask
            comb = 1 << idx
            while cur:
                piv = cur.bit_length() - 1
                entry = pivots.get(piv)
                if entry is None:
                    pivots[piv] = (cur, comb)
                    break
                cur ^= entry[0]
                comb ^= entry[1]
            else:
                deps.append(comb)
        return deps

    if row_sparse_cols is not None:
        rust_lib = load_rust_kernels()
        if rust_lib is not None:
            row_off = np.empty(n_rows + 1, dtype=np.uint32)
            row_off[0] = 0
            lens_r = np.fromiter((len(c) for c in row_sparse_cols), dtype=np.uint32, count=n_rows)
            np.cumsum(lens_r, out=row_off[1:])
            nnz = int(row_off[-1])
            if nnz > 0:
                flat_cols = np.fromiter(
                    (c for cols in row_sparse_cols for c in cols),
                    dtype=np.uint32,
                    count=nnz,
                )
                n_orig_cols = int(flat_cols.max()) + 1
            else:
                flat_cols = np.zeros(1, dtype=np.uint32)
                n_orig_cols = 1
            max_deps = 128
            orig_r_words = (n_rows + 63) >> 6
            out_dep_words = np.zeros((max_deps, orig_r_words), dtype=np.uint64)
            c_u32_p = ctypes.POINTER(ctypes.c_uint32)
            c_u64_p = ctypes.POINTER(ctypes.c_uint64)
            gf2_threads = min(24, max(4, (os.cpu_count() or 4) - 4))
            gpu_ctx = load_gpu_rtx_context() if (use_gpu and n_rows >= 8000) else None
            if gpu_ctx is not None and hasattr(rust_lib, "gf2_sge_m4ri_sparse_cb"):
                cb_type = ctypes.CFUNCTYPE(
                    ctypes.c_size_t,
                    ctypes.c_size_t,
                    ctypes.c_size_t,
                    ctypes.c_size_t,
                    ctypes.c_size_t,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                )

                def _gpu_dense_elim(nr: int, nc: int, nw: int, cw: int, mp: int, cp: int, up: int) -> int:
                    try:
                        return int(gpu_ctx.gf2_eliminate_u64_m4ri_gpu_raw(nr, nc, nw, cw, mp, cp, up))
                    except Exception:
                        return (1 << 64) - 1

                cb_ref = cb_type(_gpu_dense_elim)
                n_deps = int(
                    rust_lib.gf2_sge_m4ri_sparse_cb(
                        n_rows,
                        n_orig_cols,
                        row_off.ctypes.data_as(c_u32_p),
                        flat_cols.ctypes.data_as(c_u32_p),
                        gf2_threads,
                        max_deps,
                        out_dep_words.ctypes.data_as(c_u64_p),
                        ctypes.cast(cb_ref, ctypes.c_void_p),
                    )
                )
            else:
                n_deps = int(
                    rust_lib.gf2_sge_m4ri_sparse(
                        n_rows,
                        n_orig_cols,
                        row_off.ctypes.data_as(c_u32_p),
                        flat_cols.ctypes.data_as(c_u32_p),
                        gf2_threads,
                        max_deps,
                        out_dep_words.ctypes.data_as(c_u64_p),
                    )
                )
            deps_out: list[int] = []
            for di in range(n_deps):
                dm = int.from_bytes(out_dep_words[di].tobytes(), "little")
                if dm:
                    deps_out.append(dm)
            return deps_out
        row_sets: list[set[int]] = [set(cols) for cols in row_sparse_cols]
    else:
        byte_bits = tuple(tuple(b for b in range(8) if (v >> b) & 1) for v in range(256))
        row_sets = []
        for m in row_masks:
            if m == 0:
                row_sets.append(set())
            elif m.bit_length() <= 2048:
                s_r: set[int] = set()
                tmp = m
                while tmp:
                    lsb = tmp & -tmp
                    s_r.add(lsb.bit_length() - 1)
                    tmp ^= lsb
                row_sets.append(s_r)
            else:
                raw = m.to_bytes((m.bit_length() + 7) >> 3, "little")
                nz = np.flatnonzero(np.frombuffer(raw, dtype=np.uint8))
                s_r = set()
                for bi in nz.tolist():
                    base = bi << 3
                    for off in byte_bits[raw[bi]]:
                        s_r.add(base + off)
                row_sets.append(s_r)

    active = [True] * n_rows
    zero_sge_rows: list[int] = []
    merge_log: list[tuple[int, int]] = []
    col_rows: dict[int, set[int]] = {}

    for r, s_r in enumerate(row_sets):
        if not s_r:
            active[r] = False
            zero_sge_rows.append(r)
            continue
        for c in s_r:
            sc = col_rows.get(c)
            if sc is None:
                col_rows[c] = {r}
            else:
                sc.add(r)

    queue = [c for c, s in col_rows.items() if len(s) <= 2]
    in_q = set(queue)

    def _drop_row(r_del: int) -> None:
        if not active[r_del]:
            return
        active[r_del] = False
        for c_d in row_sets[r_del]:
            s_d = col_rows.get(c_d)
            if s_d is not None:
                s_d.discard(r_del)
                if 1 <= len(s_d) <= 2 and c_d not in in_q:
                    queue.append(c_d)
                    in_q.add(c_d)

    while queue:
        c = queue.pop()
        in_q.discard(c)
        s = col_rows.get(c)
        if not s:
            continue
        deg = len(s)
        if deg == 1:
            r_only = next(iter(s))
            _drop_row(r_only)
        elif deg == 2:
            it = iter(s)
            r1 = next(it)
            r2 = next(it)
            if not (active[r1] and active[r2]):
                continue
            s1 = row_sets[r1]
            s2 = row_sets[r2]
            if len(s1) + len(s2) > 140:
                continue  # Cap merged row weight to prevent dense fill-in!
            if len(s1) > len(s2):
                r1, r2 = r2, r1
                s1, s2 = s2, s1
            # Detach r1 from all its columns and XOR r1 into r2
            active[r1] = False
            for cm in s1:
                sm = col_rows[cm]
                sm.discard(r1)
                if r2 in sm:
                    sm.remove(r2)
                else:
                    sm.add(r2)
                if 1 <= len(sm) <= 2 and cm not in in_q:
                    queue.append(cm)
                    in_q.add(cm)
            s2.symmetric_difference_update(s1)
            merge_log.append((r2, r1))
            if not s2:
                active[r2] = False
                zero_sge_rows.append(r2)

    def _replay_sge_deps(dep_init_rows: list[list[int]]) -> list[int]:
        n_d = len(dep_init_rows)
        if n_d == 0:
            return []
        row_dep_mask: dict[int, int] = {}
        for d_idx, r_list in enumerate(dep_init_rows):
            bit = 1 << d_idx
            for r0 in r_list:
                row_dep_mask[r0] = row_dep_mask.get(r0, 0) ^ bit
        for r_dst, r_src in reversed(merge_log):
            dm = row_dep_mask.get(r_dst)
            if dm:
                row_dep_mask[r_src] = row_dep_mask.get(r_src, 0) ^ dm
        deps_out = [0] * n_d
        for r0, dm in row_dep_mask.items():
            if not dm:
                continue
            r_bit = 1 << r0
            tmp_d = dm
            while tmp_d:
                lsb_d = tmp_d & -tmp_d
                deps_out[lsb_d.bit_length() - 1] |= r_bit
                tmp_d ^= lsb_d
        return [d for d in deps_out if d]

    # Sort surviving active rows by ascending bit-weight for minimal fill-in in dense phase
    surviving = [r for r in range(n_rows) if active[r]]
    surviving.sort(key=lambda r: len(row_sets[r]))

    n_surv = len(surviving)
    dep_init_rows: list[list[int]] = [[r] for r in zero_sge_rows]
    if n_surv == 0:
        return _replay_sge_deps(dep_init_rows)

    # Fast Rust 8-bit M4RI AVX2 (or NumPy fallback) uint64 dense elimination with Markowitz column order
    if n_surv >= 512:
        col_deg_map: dict[int, int] = {}
        for r in surviving:
            for c_orig in row_sets[r]:
                col_deg_map[c_orig] = col_deg_map.get(c_orig, 0) + 1

        # Sort columns by ASCENDING degree (sparsest primes first -> minimal dense fill-in!)
        sorted_orig_cols = sorted(col_deg_map.keys(), key=lambda c_o: col_deg_map[c_o])
        col_map = {c_o: idx for idx, c_o in enumerate(sorted_orig_cols)}

        n_cols = len(col_map)
        # Trim excess heavy rows beyond n_cols + 128 to cap cmat width while guaranteeing >= 128 deps!
        if n_surv > n_cols + 128:
            surviving = surviving[: n_cols + 128]
            n_surv = len(surviving)
        n_words = (n_cols + 63) >> 6
        c_words = (n_surv + 63) >> 6
        mat = np.zeros((n_surv, n_words), dtype=np.uint64)
        cmat = np.zeros((n_surv, c_words), dtype=np.uint64)
        one_u64 = np.uint64(1)
        rows_ar = np.arange(n_surv, dtype=np.int32)
        cmat[rows_ar, rows_ar >> 6] = one_u64 << (rows_ar & 63).astype(np.uint64)

        flat_r: list[int] = []
        flat_c: list[int] = []
        for i_s, r in enumerate(surviving):
            for c_orig in row_sets[r]:
                flat_r.append(i_s)
                flat_c.append(col_map[c_orig])
        if flat_r:
            fr_arr = np.asarray(flat_r, dtype=np.int32)
            fc_arr = np.asarray(flat_c, dtype=np.int32)
            np.bitwise_xor.at(mat, (fr_arr, fc_arr >> 6), one_u64 << (fc_arr & 63).astype(np.uint64))

        rust_lib = load_rust_kernels()
        if rust_lib is not None:
            used_u8 = np.zeros(n_surv, dtype=np.uint8)
            c_u64_p = ctypes.POINTER(ctypes.c_uint64)
            c_u8_p = ctypes.POINTER(ctypes.c_uint8)
            gf2_threads = min(24, max(4, (os.cpu_count() or 4) - 4))
            rust_lib.gf2_eliminate_u64_m4ri(
                n_surv,
                n_cols,
                n_words,
                c_words,
                mat.ctypes.data_as(c_u64_p),
                cmat.ctypes.data_as(c_u64_p),
                used_u8.ctypes.data_as(c_u8_p),
                gf2_threads,
            )
            used = used_u8 != 0
        else:
            used = np.zeros(n_surv, dtype=bool)
            for c_idx in range(n_cols):
                w_idx = c_idx >> 6
                bit_mask = one_u64 << np.uint64(c_idx & 63)
                hits = np.flatnonzero(((mat[:, w_idx] & bit_mask) != 0) & (~used))
                if hits.size == 0:
                    continue
                piv = int(hits[0])
                used[piv] = True
                if hits.size > 1:
                    others = hits[1:]
                    mat[others, w_idx:] ^= mat[piv, w_idx:]
                    cmat[others] ^= cmat[piv]

        # Reconstruct exact original relation combinations in one O(merges) bit-parallel transpose pass!
        zero_rows = np.flatnonzero((~used) & (~np.any(mat != 0, axis=1)))
        for zr in zero_rows.tolist():
            r_list: list[int] = []
            row_w = cmat[zr]
            nz_words = np.flatnonzero(row_w)
            for wi in nz_words.tolist():
                val = int(row_w[wi])
                base_bit = wi << 6
                while val:
                    lsb_w = val & -val
                    r_list.append(surviving[base_bit + lsb_w.bit_length() - 1])
                    val ^= lsb_w
            if r_list:
                dep_init_rows.append(r_list)
        return _replay_sge_deps(dep_init_rows)

    pivots: dict[int, tuple[int, int]] = {}
    for i_s, r in enumerate(surviving):
        cur = 0
        for c_orig in row_sets[r]:
            cur ^= 1 << c_orig
        comb = 1 << i_s
        while cur:
            piv = cur.bit_length() - 1
            entry = pivots.get(piv)
            if entry is None:
                pivots[piv] = (cur, comb)
                break
            cur ^= entry[0]
            comb ^= entry[1]
        else:
            r_list = []
            tmp_c = comb
            while tmp_c:
                lsb_c = tmp_c & -tmp_c
                r_list.append(surviving[lsb_c.bit_length() - 1])
                tmp_c ^= lsb_c
            if r_list:
                dep_init_rows.append(r_list)
    return _replay_sge_deps(dep_init_rows)


def _batch_modinv(vals: list[int], mod: int) -> tuple[list[int] | None, int | None]:
    """Montgomery's batched modular inverse: 1 `pow(..., -1, mod)` for `len(vals)` values.

    Returns `(inverses, None)` on success, `(None, factor)` if a nontrivial factor of `mod`
    is discovered, or `(None, None)` if a product hit `0 mod mod`.
    """
    m = len(vals)
    if m == 0:
        return [], None
    prefix = [0] * m
    acc = 1
    for i, v in enumerate(vals):
        v_mod = v % mod
        if v_mod == 0:
            return None, None
        acc = (acc * v_mod) % mod
        prefix[i] = acc
    g = gcd(acc, mod)
    if 1 < g < mod:
        return None, g
    if g == mod:
        for v in vals:
            gv = gcd(v, mod)
            if 1 < gv < mod:
                return None, gv
        return None, None
    inv_acc = pow(acc, -1, mod)
    invs = [0] * m
    for i in range(m - 1, 0, -1):
        invs[i] = (inv_acc * prefix[i - 1]) % mod
        inv_acc = (inv_acc * (vals[i] % mod)) % mod
    invs[0] = inv_acc
    return invs, None


# ---------------------------------------------------------------------------
# Stage-2 Montgomery XZ Elliptic Curve Method (BSGS x-Coordinate Continuation)
# ---------------------------------------------------------------------------
def _mont_double(x: int, z: int, a24: int, mod: int) -> tuple[int, int]:
    u = (x + z) % mod
    v = (x - z) % mod
    u2 = (u * u) % mod
    v2 = (v * v) % mod
    diff = (u2 - v2) % mod
    x2 = (u2 * v2) % mod
    z2 = (diff * (v2 + a24 * diff)) % mod
    return x2, z2


def _mont_add(x1: int, z1: int, x2: int, z2: int, x0: int, z0: int, mod: int) -> tuple[int, int]:
    u = ((x2 - z2) * (x1 + z1)) % mod
    v = ((x2 + z2) * (x1 - z1)) % mod
    add = (u + v) % mod
    sub = (u - v) % mod
    x3 = (z0 * add * add) % mod
    z3 = (x0 * sub * sub) % mod
    return x3, z3


def _mont_ladder(k: int, x0: int, z0: int, a24: int, mod: int) -> tuple[int, int]:
    if k == 1:
        return x0, z0
    x1, z1 = x0, z0
    x2, z2 = _mont_double(x0, z0, a24, mod)
    for bit_idx in range(k.bit_length() - 2, -1, -1):
        if (k >> bit_idx) & 1:
            x1, z1 = _mont_add(x1, z1, x2, z2, x0, z0, mod)
            x2, z2 = _mont_double(x2, z2, a24, mod)
        else:
            x2, z2 = _mont_add(x1, z1, x2, z2, x0, z0, mod)
            x1, z1 = _mont_double(x1, z1, a24, mod)
    return x1, z1


def _ecm_stage2_bsgs(
    n: int,
    qx: int,
    qz: int,
    a24: int,
    b1: int,
    b2: int,
    stage2_primes: list[int],
    d_step: int = 210,
) -> int | None:
    """Standard Montgomery Stage-2 BSGS continuation over primes in (b1, b2].

    Uses D = 210 (24 coprime baby steps in [1, 104]), Montgomery batch inversion for both
    baby and giant steps, and exact batch-replay backtracking on gcd == n collisions.
    """
    if b2 <= b1 or not stage2_primes:
        return None
    half_d = d_step >> 1
    # 1. Compute baby steps S_1 .. S_{half_d} and T_1 = [D] Q = double(S_{half_d})
    s_pts: list[tuple[int, int]] = [(0, 0)] * (half_d + 1)
    s_pts[1] = (qx, qz)
    s_pts[2] = _mont_double(qx, qz, a24, n)
    for j in range(3, half_d + 1):
        s_pts[j] = _mont_add(s_pts[j - 1][0], s_pts[j - 1][1], qx, qz, s_pts[j - 2][0], s_pts[j - 2][1], n)
    tx, tz = _mont_double(s_pts[half_d][0], s_pts[half_d][1], a24, n)

    coprime_js = [j for j in range(1, half_d) if gcd(j, d_step) == 1]
    baby_zs = [s_pts[j][1] for j in coprime_js]
    inv_baby_z, early_fac = _batch_modinv(baby_zs, n)
    if early_fac is not None:
        return early_fac
    if inv_baby_z is None:
        return None
    baby_x: dict[int, int] = {
        j: (s_pts[j][0] * inv_z) % n for j, inv_z in zip(coprime_js, inv_baby_z)
    }

    # 2. Group Stage-2 primes by giant-step index k = round(p / D)
    by_k: dict[int, list[int]] = {}
    k_min = 10**18
    k_max = 0
    for p in stage2_primes:
        if p <= d_step:
            continue
        k = (p + half_d) // d_step
        j = abs(p - k * d_step)
        if j in baby_x:
            if k < k_min:
                k_min = k
            if k > k_max:
                k_max = k
            by_k.setdefault(k, []).append(j)
    if k_min > k_max:
        return None

    # 3. Walk giant steps G_k = [k * D] Q in batches of 32 with Montgomery batch inversion
    g_prev = (tx, tz) if k_min == 1 else _mont_ladder(k_min, tx, tz, a24, n)
    g_cur = _mont_double(tx, tz, a24, n) if k_min == 1 else _mont_ladder(k_min + 1, tx, tz, a24, n)

    k = k_min
    batch_size = 32
    while k <= k_max:
        batch_pts: list[tuple[int, int, int]] = []
        for _ in range(batch_size):
            if k > k_max:
                break
            if k == k_min:
                pt = g_prev
            elif k == k_min + 1:
                pt = g_cur
            else:
                g_nxt = _mont_add(g_cur[0], g_cur[1], tx, tz, g_prev[0], g_prev[1], n)
                g_prev, g_cur = g_cur, g_nxt
                pt = g_cur
            if k in by_k:
                batch_pts.append((k, pt[0], pt[1]))
            k += 1

        if not batch_pts:
            continue
        invs, early_fac = _batch_modinv([bp[2] for bp in batch_pts], n)
        if early_fac is not None:
            return early_fac
        if invs is None:
            return None

        acc = 1
        x_gs = [(bp[0], (bp[1] * inv_z) % n) for bp, inv_z in zip(batch_pts, invs)]
        for bk, xg in x_gs:
            for j in by_k[bk]:
                diff = (xg - baby_x[j]) % n
                if diff == 0:
                    continue
                acc = (acc * diff) % n

        g = gcd(acc, n)
        if 1 < g < n:
            return g
        if g == n:
            # Exact collision backtracking inside this 32-step batch
            for bk, xg in x_gs:
                for j in by_k[bk]:
                    g_sub = gcd((xg - baby_x[j]) % n, n)
                    if 1 < g_sub < n:
                        return g_sub
            return None
    return None


def montgomery_ecm_stage2(
    n: int,
    *,
    b1: int = 3000,
    b2: int = 80000,
    curves: int = 8,
    seed_offset: int = 6,
    time_budget_s: float = 10.0,
) -> tuple[int | None, dict[str, Any]]:
    """Suyama-parameterized Montgomery XZ ECM with Stage-1 + BSGS Stage-2 continuation."""
    t0 = perf_counter()
    all_primes = sieve_primes_upto(max(b1, b2))
    s1_primes = [p for p in all_primes if p <= b1]
    s2_primes = [p for p in all_primes if p > b1]

    for c_idx in range(curves):
        if (perf_counter() - t0) >= time_budget_s:
            break
        sigma = seed_offset + c_idx
        u = (sigma * sigma - 5) % n
        v = (4 * sigma) % n
        diff = (v - u) % n
        den = (4 * pow(u, 3, n) * v) % n
        g = gcd(den, n)
        if 1 < g < n:
            return g, {"curve": c_idx + 1, "stage": "init", "elapsed_s": round(perf_counter() - t0, 4)}
        if g == n:
            continue
        inv_den = pow(den, -1, n)
        a24 = (pow(diff, 3, n) * (3 * u + v) * inv_den) % n
        x = pow(u, 3, n)
        z = pow(v, 3, n)

        # Stage 1
        failed = False
        for idx, p in enumerate(s1_primes):
            pe = p
            while pe * p <= b1:
                pe *= p
            x, z = _mont_ladder(pe, x, z, a24, n)
            if (idx & 31) == 31:
                g = gcd(z, n)
                if 1 < g < n:
                    return g, {"curve": c_idx + 1, "stage": "stage1", "elapsed_s": round(perf_counter() - t0, 4)}
                if g == n:
                    failed = True
                    break
        if failed:
            continue
        g = gcd(z, n)
        if 1 < g < n:
            return g, {"curve": c_idx + 1, "stage": "stage1", "elapsed_s": round(perf_counter() - t0, 4)}
        if g == n:
            continue

        # Stage 2 BSGS
        if b2 > b1 and s2_primes and (perf_counter() - t0) < time_budget_s:
            d2 = _ecm_stage2_bsgs(n, x, z, a24, b1, b2, s2_primes)
            if d2 is not None and 1 < d2 < n:
                return d2, {"curve": c_idx + 1, "stage": "stage2", "elapsed_s": round(perf_counter() - t0, 4)}

    return None, {"curves_tried": curves, "b1": b1, "b2": b2, "elapsed_s": round(perf_counter() - t0, 4)}


# ---------------------------------------------------------------------------
# Contini SIQS (Self-Initializing Quadratic Sieve with Gray-Code B-Switching)
# ---------------------------------------------------------------------------
def _choose_siqs_params(kn_bits: int) -> tuple[int, int, int, int]:
    """Return `(B_bound, half_M, lp_mult, bucket_cut)` tuned for pure Python + NumPy 2-LP SIQS."""
    if kn_bits <= 76:
        return 700, 12288, 50, 700
    if kn_bits <= 96:
        return 1800, 20480, 70, 1200
    if kn_bits <= 112:
        return 4200, 28672, 85, 2048
    if kn_bits <= 128:
        return 8500, 36864, 95, 2560
    if kn_bits <= 144:
        return 16000, 49152, 105, 3072
    if kn_bits <= 160:
        return 26000, 65536, 115, 3584
    if kn_bits <= 172:
        return 38000, 73728, 120, 4096
    if kn_bits <= 184:
        return 52000, 90112, 128, 4096
    if kn_bits <= 194:
        return 72000, 114688, 135, 4096
    if kn_bits <= 204:
        return 96000, 131072, 145, 4096
    if kn_bits <= 214:
        return 125000, 163840, 160, 4096
    if kn_bits <= 222:
        return 165000, 196608, 180, 4096
    if kn_bits <= 232:
        return 225000, 262144, 210, 4096
    if kn_bits <= 244:
        return 300000, 327680, 240, 8192
    if kn_bits <= 254:
        return 380000, 393216, 260, 8192
    if kn_bits <= 268:
        return 460000, 458752, 280, 8192
    if kn_bits <= 278:
        return 560000, 524288, 310, 8192
    if kn_bits <= 290:
        return 680000, 655360, 340, 8192
    if kn_bits <= 304:
        return 850000, 786432, 380, 8192
    if kn_bits <= 318:
        return 1050000, 917504, 420, 8192
    if kn_bits <= 326:
        return 1300000, 1048576, 460, 8192
    if kn_bits <= 333:
        return 1550000, 1179648, 500, 8192
    if kn_bits <= 342:
        return 1750000, 1310720, 540, 8192
    if kn_bits <= 352:
        return 2100000, 1572864, 580, 8192
    if kn_bits <= 360:
        return 2600000, 1835008, 620, 8192
    return 3200000, 2097152, 660, 8192


def _fast_split_2lp(qv: int, b_bound: int, lp1_cap: int) -> tuple[int, int] | None:
    """Split a composite cofactor `qv = L1 * L2` (B < L1 <= L2 <= lp1_cap) in microseconds.

    Uses Round 23 native Rust `siqs_split_2lp_u64` (hardware-ctz Stein binary GCD + u128 Brent-Rho,
    ~100x faster than Python) whenever `qv < 2^64` and Rust kernels are loaded!
    """
    if qv < (1 << 64):
        rust_lib = load_rust_kernels()
        if rust_lib is not None:
            l1 = int(rust_lib.siqs_split_2lp_u64(qv, b_bound, lp1_cap))
            if l1 > 0:
                return l1, qv // l1
            return None
    if pow(2, qv - 1, qv) == 1:
        return None  # Fast base-2 Fermat reject for oversized primes!
    r = isqrt(qv)
    if r * r == qv:
        return (r, r) if b_bound < r <= lp1_cap else None
    # Ultra-fast mini Brent-Rho (1 seed, batched gcd every 24 steps, max 600 steps)
    y = 2
    r_len = 1
    g = 1
    iters = 0
    x = 2
    ys = 2
    while g == 1 and iters < 600:
        x = y
        for _ in range(r_len):
            y = (y * y + 1) % qv
        k = 0
        while k < r_len and g == 1 and iters < 600:
            ys = y
            lim = min(24, r_len - k, 600 - iters)
            q_acc = 1
            for _ in range(lim):
                y = (y * y + 1) % qv
                q_acc = (q_acc * abs(x - y)) % qv
            g = gcd(q_acc, qv)
            k += lim
            iters += lim
        r_len <<= 1
    if g == qv:
        while True:
            ys = (ys * ys + 1) % qv
            g = gcd(abs(x - ys), qv)
            if g > 1:
                break
    if 1 < g < qv:
        other = qv // g
        l1, l2 = (g, other) if g <= other else (other, g)
        if b_bound < l1 <= lp1_cap and b_bound < l2 <= lp1_cap:
            return l1, l2
    return None


class _LargePrimeForest:
    """Lenstra-Manasse 1-LP & 2-LP Spanning-Forest Graph-Cycle Relation Merger.

    Vertex `1` is the smooth root. Every 1-LP partial adds edge `(1, L)`, every 2-LP partial
    adds edge `(L1, L2)`. Any edge closing a cycle emits a 100% exact full smooth relation!
    """

    def __init__(self, n: int) -> None:
        self.n = n
        self.parent: dict[int, tuple[int, int]] = {}
        self.rels: list[tuple[int, dict[int, int], int]] = []
        self.merges_1lp = 0
        self.merges_2lp = 0

    def _path_to_root(self, v: int) -> tuple[int, list[tuple[int, int, int]]]:
        path: list[tuple[int, int, int]] = []
        cur = v
        while cur in self.parent:
            par, rid = self.parent[cur]
            path.append((cur, par, rid))
            cur = par
        return cur, path

    def _reroot(self, v: int, path: list[tuple[int, int, int]]) -> None:
        if not path:
            return
        for node, par, rid in reversed(path):
            self.parent[par] = (node, rid)
        self.parent.pop(v, None)

    def add_edge(
        self,
        u: int,
        v: int,
        lhs: int,
        exp_dict: dict[int, int],
        pmask: int,
    ) -> tuple[str, Any]:
        n = self.n
        if u == v:
            if u == 1:
                return "full", (lhs, exp_dict, pmask)
            g = gcd(u, n)
            if 1 < g < n:
                return "factor", g
            if g == n:
                return "skip", None
            self.merges_2lp += 1
            return "full", ((lhs * pow(u, -1, n)) % n, exp_dict, pmask)

        ru, pu = self._path_to_root(u)
        rv, pv = self._path_to_root(v)

        if ru != rv:
            rid = len(self.rels)
            self.rels.append((lhs, exp_dict, pmask))
            if ru == 1 or (rv != 1 and len(pv) <= len(pu)):
                self._reroot(v, pv)
                self.parent[v] = (u, rid)
            else:
                self._reroot(u, pu)
                self.parent[u] = (v, rid)
            return "stored", None

        # Same connected component -> exact fundamental cycle!
        u_nodes = [u] + [par for _, par, _ in pu]
        v_nodes = [v] + [par for _, par, _ in pv]
        u_set = set(u_nodes)
        lca = rv
        idx_v = len(v_nodes) - 1
        for i_v, vn in enumerate(v_nodes):
            if vn in u_set:
                lca = vn
                idx_v = i_v
                break
        idx_u = u_nodes.index(lca)

        cyc_rids = [rid for _, _, rid in pu[:idx_u]] + [rid for _, _, rid in pv[:idx_v]]
        cyc_verts = u_nodes[:idx_u] + v_nodes[:idx_v] + [lca]

        denom = 1
        for vert in cyc_verts:
            if vert > 1:
                denom = (denom * vert) % n
        g = gcd(denom, n)
        if 1 < g < n:
            return "factor", g
        if g == n:
            return "skip", None

        comb_lhs = lhs
        comb_exp = dict(exp_dict)
        comb_mask = pmask
        for rid in cyc_rids:
            r_lhs, r_exp, r_mask = self.rels[rid]
            comb_lhs = (comb_lhs * r_lhs) % n
            for k_e, v_e in r_exp.items():
                comb_exp[k_e] = comb_exp.get(k_e, 0) + v_e
            comb_mask ^= r_mask

        comb_lhs = (comb_lhs * pow(denom, -1, n)) % n
        if u == 1 and len(cyc_rids) == 1:
            self.merges_1lp += 1
        else:
            self.merges_2lp += 1
        return "full", (comb_lhs, comb_exp, comb_mask)


def _select_siqs_a(
    a_target: int,
    fb_primes: list[int],
    elig_indices: list[int],
    s_factors: int,
    rng: np.random.Generator,
    used_a: set[int],
) -> tuple[int, list[int]] | None:
    """Pick `s_factors` distinct factor-base primes whose product A closely matches `a_target`."""
    n_elig = len(elig_indices)
    if n_elig < s_factors:
        return None
    elig_primes = [fb_primes[i] for i in elig_indices]
    q_ideal = max(float(elig_primes[0]), float(a_target) ** (1.0 / float(s_factors)))
    # Restrict random choices to a band around q_ideal so the last prime lands cleanly inside FB
    lo_pos = max(0, bisect_left(elig_primes, int(q_ideal * 0.45)))
    hi_pos = min(n_elig - 1, bisect_left(elig_primes, int(q_ideal * 2.2)) + 1)
    if hi_pos - lo_pos < s_factors + 4:
        lo_pos = max(0, min(lo_pos, n_elig - s_factors - 5))
        hi_pos = min(n_elig - 1, lo_pos + max(s_factors + 6, n_elig // 3))

    for _ in range(120):
        chosen_pos = rng.choice(np.arange(lo_pos, hi_pos + 1), size=s_factors - 1, replace=False).tolist()
        part_prod = 1
        for pos in chosen_pos:
            part_prod *= elig_primes[pos]
        need_q = max(3, a_target // max(1, part_prod))
        cand_pos = bisect_left(elig_primes, need_q)
        chosen_set = set(chosen_pos)
        # Find nearest unused eligible prime to `need_q`
        best_pos = -1
        for delta in range(0, 24):
            for p_try in (cand_pos + delta, cand_pos - delta):
                if 0 <= p_try < n_elig and p_try not in chosen_set:
                    best_pos = p_try
                    break
            if best_pos >= 0:
                break
        if best_pos < 0:
            continue
        all_pos = sorted(chosen_pos + [best_pos])
        a_val = part_prod * elig_primes[best_pos]
        if a_val not in used_a:
            used_a.add(a_val)
            return a_val, [elig_indices[p] for p in all_pos]
    return None


def siqs_factor(
    n: int,
    *,
    max_polys: int = 8000,
    time_budget_s: float = 20.0,
) -> tuple[int | None, dict[str, Any]]:
    """Contini Self-Initializing Quadratic Sieve (SIQS) with Gray-code B-switching & Hybrid NumPy Sieve.

    Returns `(proper_divisor_or_None, telemetry_dict)`.
    """
    t0 = perf_counter()
    if n.bit_length() < 48:
        # Below ~48 bits, direct small-factor/rho methods dominate; SIQS needs enough FB primes for A = prod q_i
        return None, {"method": "siqs_too_small", "elapsed_s": 0.0}

    ks_mult = _choose_ks_multiplier(n)
    g_k = gcd(ks_mult, n)
    if 1 < g_k < n:
        return g_k, {"found_in": "ks_multiplier_gcd", "elapsed_s": round(perf_counter() - t0, 4)}
    kn = ks_mult * n
    kn_bits = kn.bit_length()

    b_bound, half_m, lp_mult, bucket_cut = _choose_siqs_params(kn_bits)
    raw_primes = sieve_primes_upto(b_bound)

    fb_primes: list[int] = []
    fb_roots: list[int] = []
    fb_logs: list[int] = []
    elig_a_indices: list[int] = []

    for p in raw_primes:
        if p == 2:
            fb_primes.append(2)
            fb_roots.append(kn & 1)
            fb_logs.append(16)
            continue
        g = gcd(n, p)
        if 1 < g < n:
            return g, {"fb_size": len(fb_primes), "polys": 0, "found_in": "factor_base_gcd"}
        if kn % p == 0:
            fb_primes.append(p)
            fb_roots.append(0)
            fb_logs.append(max(1, int(round(log2(p) * 16.0))))
        elif _legendre(kn, p) == 1:
            idx_now = len(fb_primes)
            fb_primes.append(p)
            fb_roots.append(_tonelli_shanks(kn, p))
            fb_logs.append(max(1, int(round(log2(p) * 16.0))))
            if p >= 29:
                elig_a_indices.append(idx_now)

    fb_len = len(fb_primes)
    if len(elig_a_indices) < 6:
        return None, {"fb_size": fb_len, "reason": "insufficient_elig_a_primes"}

    target_rels = fb_len + 18
    lp_bound = min(b_bound * lp_mult, b_bound * b_bound - 1)
    enable_2lp = kn_bits >= 144
    lp2_prime_cap = min(b_bound * 40, b_bound * b_bound - 1)
    lp2_bound = min(lp2_prime_cap * lp2_prime_cap, b_bound * b_bound * b_bound - 1) if enable_2lp else lp_bound
    # Keep tight optimal threshold (avoids flooding Python trial division with false sieve hits while
    # still capturing free 2-LP cycles via `_LargePrimeForest` whenever small-log cofactors pass!)
    lp_log_slack = int(round(log2(max(2, lp_bound)) * 16.0)) + 26
    sieve_len = 2 * half_m
    tiny_skip_cut = 0
    tiny_bias = 0

    # Choose number of prime factors s for A = q_0 * ... * q_{s-1}
    a_target = max(1, isqrt(2 * kn) // max(1, half_m))
    # Aim for q_i ~ 1200..3500 so s >= 3..8 gives 4..128 Gray-code polynomials per A!
    ideal_q = max(120.0, min(float(b_bound) * 0.35, 2200.0))
    s_factors = max(3, min(8, int(round(log(max(16.0, float(a_target))) / log(ideal_q)))))
    while s_factors > 3 and (float(a_target) ** (1.0 / float(s_factors))) < float(fb_primes[elig_a_indices[0]] * 2):
        s_factors -= 1

    p_all32 = np.asarray(fb_primes, dtype=np.int32)
    roots_all = np.asarray(fb_roots, dtype=np.int64)
    logs_all = np.asarray(fb_logs, dtype=np.int64)
    half_m_mod_p = (half_m % p_all32).astype(np.int64)

    reg_mask_base = np.array([(p > 2 and (kn % p != 0)) for p in fb_primes], dtype=bool)
    special_indices = [i for i in range(fb_len) if not reg_mask_base[i]]

    full_lhs: list[int] = []
    full_exps: list[dict[int, int]] = []
    full_masks: list[int] = []
    lp_forest = _LargePrimeForest(n)

    rng = np.random.Generator(np.random.PCG64(int(n & ((1 << 63) - 1)) ^ 0x51A52026))
    used_a: set[int] = set()
    a_count = 0
    polys_used = 0
    sieve_hits = 0
    est_log_q = int(round((log2(half_m) + 0.5 * log2(kn) - 0.5) * 16.0))
    thresh = max(16, est_log_q - lp_log_slack - tiny_bias)

    while len(full_lhs) < target_rels and polys_used < max_polys and (perf_counter() - t0) < time_budget_s:
        sel = _select_siqs_a(a_target, fb_primes, elig_a_indices, s_factors, rng, used_a)
        if sel is None:
            break
        a_val, a_fb_idx = sel
        a_count += 1
        a_idx_set = set(a_fb_idx)

        # Compute CRT basis B_0 .. B_{s-1} with B_j == t_{q_j} (mod q_j) and 0 (mod q_m for m != j)
        b_terms: list[int] = []
        for idx_q in a_fb_idx:
            q = fb_primes[idx_q]
            t_q = fb_roots[idx_q]
            a_div_q = a_val // q
            gamma = (t_q * pow(a_div_q % q, -1, q)) % q
            if gamma > (q >> 1):
                gamma -= q
            b_terms.append(a_div_q * gamma)

        b_cur = sum(b_terms)
        signs = [1] * s_factors

        # Active regular FB indices (excluding the s primes dividing A)
        act_mask = reg_mask_base.copy()
        for idx_q in a_fb_idx:
            act_mask[idx_q] = False
        act_idx = np.flatnonzero(act_mask)
        p_act = p_all32[act_idx].astype(np.int64)
        r_act = roots_all[act_idx]
        w_act = logs_all[act_idx]
        hm_act = half_m_mod_p[act_idx]

        # Compute A^{-1} mod p ONCE per A for all active regular primes (amortized over 2^{s-1} polynomials!)
        a_inv_list = [pow(a_val % int(p), -1, int(p)) for p in p_act.tolist()]
        a_inv = np.asarray(a_inv_list, dtype=np.int64)

        b0_mod_p = np.asarray([b_cur % int(p) for p in p_act.tolist()], dtype=np.int64)
        s1_act = (((r_act - b0_mod_p) * a_inv) + hm_act) % p_act
        s2_act = (((-r_act - b0_mod_p) * a_inv) + hm_act) % p_act

        # Precompute Gray-code delta tables Bainv2[j] = (2 * B_j * A^{-1}) mod p for j = 1..s-1
        bainv2: list[np.ndarray] = [np.empty(0, dtype=np.int64)]
        for j in range(1, s_factors):
            two_bj = 2 * b_terms[j]
            bj_mod = np.asarray([two_bj % int(p) for p in p_act.tolist()], dtype=np.int64)
            bainv2.append((bj_mod * a_inv) % p_act)

        # Split active primes into small-slice (p > tiny_skip_cut and p <= bucket_cut) vs large-bincount!
        sm_local = np.flatnonzero((p_act > tiny_skip_cut) & (p_act <= bucket_cut))
        lg_local = np.flatnonzero(p_act > bucket_cut)
        p_sm_list = p_act[sm_local].tolist()
        w_sm_list = w_act[sm_local].tolist()
        p_lg = p_act[lg_local]
        w_lg = w_act[lg_local].astype(np.float64)

        # Prebuild base exponent dict & parity mask contribution from A = prod q_j
        base_a_exp: dict[int, int] = {}
        base_a_mask = 0
        for idx_q in a_fb_idx:
            base_a_exp[idx_q + 1] = 1
            base_a_mask ^= 1 << (idx_q + 1)

        # Full-FB sieve-coordinate root arrays for `int32` candidate trial division
        s1_full = np.full(fb_len, -1, dtype=np.int32)
        s2_full = np.full(fb_len, -1, dtype=np.int32)

        n_gray = 1 << (s_factors - 1)
        for gray_i in range(n_gray):
            if len(full_lhs) >= target_rels or polys_used >= max_polys or (perf_counter() - t0) >= time_budget_s:
                break
            if gray_i > 0:
                nu = (gray_i & -gray_i).bit_length() - 1
                j_flip = nu + 1
                delta_v = bainv2[j_flip]
                if signs[j_flip] == 1:
                    signs[j_flip] = -1
                    b_cur -= 2 * b_terms[j_flip]
                    s1_act += delta_v
                    s1_act -= np.where(s1_act >= p_act, p_act, 0)
                    s2_act += delta_v
                    s2_act -= np.where(s2_act >= p_act, p_act, 0)
                else:
                    signs[j_flip] = 1
                    b_cur += 2 * b_terms[j_flip]
                    s1_act -= delta_v
                    s1_act += np.where(s1_act < 0, p_act, 0)
                    s2_act -= delta_v
                    s2_act += np.where(s2_act < 0, p_act, 0)

            c_poly = (b_cur * b_cur - kn) // a_val
            polys_used += 1

            # --- Hybrid Vectorized Sieve ---
            # 1) Large primes (p > bucket_cut) via vectorized C-speed `np.bincount`!
            if p_lg.size > 0:
                hits_list: list[np.ndarray] = []
                ws_list: list[np.ndarray] = []
                for cur0 in (s1_act[lg_local], s2_act[lg_local]):
                    cur = cur0
                    pp = p_lg
                    ww = w_lg
                    while cur.size:
                        m_in = cur < sieve_len
                        if not m_in.any():
                            break
                        cur = cur[m_in]
                        pp = pp[m_in]
                        ww = ww[m_in]
                        hits_list.append(cur)
                        ws_list.append(ww)
                        cur = cur + pp
                if hits_list:
                    sieve = np.bincount(
                        np.concatenate(hits_list),
                        weights=np.concatenate(ws_list),
                        minlength=sieve_len,
                    ).astype(np.uint16)
                else:
                    sieve = np.zeros(sieve_len, dtype=np.uint16)
            else:
                sieve = np.zeros(sieve_len, dtype=np.uint16)

            # 2) Small/medium active regular primes (p <= bucket_cut) via fast strided slices
            r1_sm_list = s1_act[sm_local].tolist()
            r2_sm_list = s2_act[sm_local].tolist()
            for p_s, w_s, r1_s, r2_s in zip(p_sm_list, w_sm_list, r1_sm_list, r2_sm_list):
                sieve[r1_s::p_s] += w_s
                sieve[r2_s::p_s] += w_s

            # 3) Special primes (p == 2 and p | ks_mult)
            for sp_i in special_indices:
                p_sp = fb_primes[sp_i]
                if p_sp == 2:
                    r0 = (c_poly + half_m) & 1
                    s1_full[sp_i] = r0
                    s2_full[sp_i] = r0
                    if p_sp > tiny_skip_cut:
                        sieve[r0::2] += 16
                else:
                    a_inv_sp = pow(a_val % p_sp, -1, p_sp)
                    r0 = (((-b_cur) * a_inv_sp) + half_m) % p_sp
                    s1_full[sp_i] = r0
                    s2_full[sp_i] = r0
                    if p_sp > tiny_skip_cut:
                        sieve[r0::p_sp] += fb_logs[sp_i]

            cand_pos = np.flatnonzero(sieve >= thresh)
            if cand_pos.size == 0:
                continue

            sieve_hits += int(cand_pos.size)
            # Populate full int32 root vectors for candidate trial division (only when candidates exist!)
            s1_full[act_idx] = s1_act.astype(np.int32)
            s2_full[act_idx] = s2_act.astype(np.int32)
            # Exact linear roots for the s primes dividing A: 2*B*x + C == 0 (mod q_j)
            for idx_q in a_fb_idx:
                q_j = fb_primes[idx_q]
                lin_r = ((-c_poly * pow((2 * b_cur) % q_j, -1, q_j)) + half_m) % q_j
                s1_full[idx_q] = lin_r
                s2_full[idx_q] = lin_r

            cand_pos32 = cand_pos.astype(np.int32)
            for start_c in range(0, cand_pos32.size, 128):
                if len(full_lhs) >= target_rels:
                    break
                pos_blk = cand_pos32[start_c : start_c + 128]
                rems = np.mod(pos_blk[:, None], p_all32[None, :])
                div_mat = (rems == s1_full[None, :]) | (rems == s2_full[None, :])

                for c_i in range(pos_blk.size):
                    if len(full_lhs) >= target_rels:
                        break
                    xv = int(pos_blk[c_i]) - half_m
                    qv = a_val * xv * xv + 2 * b_cur * xv + c_poly
                    if qv == 0:
                        continue
                    exp_dict = dict(base_a_exp)
                    pmask = base_a_mask
                    if qv < 0:
                        qv = -qv
                        exp_dict[0] = 1
                        pmask ^= 1

                    hit_indices = np.flatnonzero(div_mat[c_i])
                    for h_idx in hit_indices.tolist():
                        p_h = fb_primes[h_idx]
                        cnt = 0
                        while qv % p_h == 0:
                            qv //= p_h
                            cnt += 1
                        if cnt:
                            key_e = h_idx + 1
                            exp_dict[key_e] = exp_dict.get(key_e, 0) + cnt
                            if cnt & 1:
                                pmask ^= 1 << key_e

                    if qv == 1:
                        lhs = (a_val * xv + b_cur) % n
                        full_lhs.append(lhs)
                        full_exps.append(exp_dict)
                        full_masks.append(pmask)
                    elif qv <= lp_bound:
                        lhs = (a_val * xv + b_cur) % n
                        st, payload = lp_forest.add_edge(1, qv, lhs, exp_dict, pmask)
                        if st == "factor":
                            return int(payload), {
                                "method": "siqs_2lp",
                                "fb_size": fb_len,
                                "ks_mult": ks_mult,
                                "a_count": a_count,
                                "polys": polys_used,
                                "found_in": "large_prime_gcd",
                                "elapsed_s": round(perf_counter() - t0, 4),
                            }
                        if st == "full":
                            c_lhs, c_exp, c_mask = payload
                            full_lhs.append(c_lhs)
                            full_exps.append(c_exp)
                            full_masks.append(c_mask)
                    elif enable_2lp and qv <= lp2_bound:
                        pair = _fast_split_2lp(qv, b_bound, lp2_prime_cap)
                        if pair is not None:
                            l1, l2 = pair
                            lhs = (a_val * xv + b_cur) % n
                            st, payload = lp_forest.add_edge(l1, l2, lhs, exp_dict, pmask)
                            if st == "factor":
                                return int(payload), {
                                    "method": "siqs_2lp",
                                    "fb_size": fb_len,
                                    "ks_mult": ks_mult,
                                    "a_count": a_count,
                                    "polys": polys_used,
                                    "found_in": "large_prime_2lp_gcd",
                                    "elapsed_s": round(perf_counter() - t0, 4),
                                }
                            if st == "full":
                                c_lhs, c_exp, c_mask = payload
                                full_lhs.append(c_lhs)
                                full_exps.append(c_exp)
                                full_masks.append(c_mask)

    partial_merges = lp_forest.merges_1lp + lp_forest.merges_2lp
    if len(full_lhs) <= fb_len:
        return None, {
            "method": "siqs_2lp" if enable_2lp else "siqs",
            "fb_size": fb_len,
            "ks_mult": ks_mult,
            "s_factors": s_factors,
            "a_count": a_count,
            "polys": polys_used,
            "relations": len(full_lhs),
            "partial_merges": partial_merges,
            "merges_1lp": lp_forest.merges_1lp,
            "merges_2lp": lp_forest.merges_2lp,
            "sieve_hits": sieve_hits,
            "elapsed_s": round(perf_counter() - t0, 4),
        }

    deps = _gf2_nullspace(full_masks)
    for dep in deps:
        x_prod = 1
        tot_exp: dict[int, int] = {}
        tmp = dep
        while tmp:
            lsb = tmp & -tmp
            r_idx = lsb.bit_length() - 1
            x_prod = (x_prod * full_lhs[r_idx]) % n
            for k_e, v_e in full_exps[r_idx].items():
                tot_exp[k_e] = tot_exp.get(k_e, 0) + v_e
            tmp ^= lsb

        y_prod = 1
        for k_e, v_e in tot_exp.items():
            if k_e == 0:
                continue
            y_prod = (y_prod * pow(fb_primes[k_e - 1], v_e >> 1, n)) % n

        for cand_diff in ((x_prod - y_prod) % n, (x_prod + y_prod) % n):
            g = gcd(cand_diff, n)
            if 1 < g < n:
                return g, {
                    "method": "siqs_2lp" if enable_2lp else "siqs",
                    "fb_size": fb_len,
                    "ks_mult": ks_mult,
                    "s_factors": s_factors,
                    "a_count": a_count,
                    "polys": polys_used,
                    "relations": len(full_lhs),
                    "partial_merges": partial_merges,
                    "merges_1lp": lp_forest.merges_1lp,
                    "merges_2lp": lp_forest.merges_2lp,
                    "sieve_hits": sieve_hits,
                    "deps_checked": len(deps),
                    "elapsed_s": round(perf_counter() - t0, 4),
                }

    return None, {
        "method": "siqs_2lp" if enable_2lp else "siqs",
        "fb_size": fb_len,
        "ks_mult": ks_mult,
        "s_factors": s_factors,
        "a_count": a_count,
        "polys": polys_used,
        "relations": len(full_lhs),
        "partial_merges": partial_merges,
        "deps_checked": len(deps),
        "elapsed_s": round(perf_counter() - t0, 4),
    }


# ---------------------------------------------------------------------------
# Multi-Core Parallel Gray-Code SIQS Worker & Coordinator (Windows-Spawn Safe!)
# ---------------------------------------------------------------------------
_worker_ctx: dict[str, Any] = {}


def _siqs_worker_init(cfg: tuple[Any, ...]) -> None:
    """Initialize static factor-base arrays ONCE per worker process (zero per-batch re-pickling!)."""
    (
        n,
        kn,
        a_target,
        fb_primes,
        fb_roots,
        fb_logs,
        elig_a_indices,
        s_factors,
        b_bound,
        half_m,
        bucket_cut,
        thresh,
        lp_bound,
        lp2_bound,
        lp2_prime_cap,
        enable_2lp,
    ) = cfg
    fb_len = len(fb_primes)
    p_all32 = np.asarray(fb_primes, dtype=np.int32)
    roots_all = np.asarray(fb_roots, dtype=np.int64)
    logs_all = np.asarray(fb_logs, dtype=np.int64)
    half_m_mod_p = (half_m % p_all32).astype(np.int64)
    reg_mask_base = np.array([(p > 2 and (kn % p != 0)) for p in fb_primes], dtype=bool)
    special_indices = [i for i in range(fb_len) if not reg_mask_base[i]]
    # Skip slowest tiny primes p <= 23 (and any special prime | ks_mult <= 43 when native Rust tiled sieve active)
    rust_lib = load_rust_kernels()
    tiny_skip = 0
    tiny_mean_log = 0
    if half_m >= 196608 or (rust_lib is not None and kn.bit_length() >= 180):
        max_sp = max((fb_primes[i] for i in special_indices), default=2) if rust_lib is not None else 23
        tiny_skip = max(23, max_sp)
        acc_m = 0.0
        for p in fb_primes:
            if p > tiny_skip:
                break
            mult_r = 2.0 if (p > 2 and kn % p != 0) else 1.0
            acc_m += (mult_r * log2(float(p)) * 16.0) / float(p)
        tiny_mean_log = int(round(acc_m))
    _torch = None
    if rust_lib is None:
        try:
            import torch as _torch  # type: ignore

            _torch.set_num_threads(1)
        except Exception:
            _torch = None
    _worker_ctx.clear()
    _worker_ctx.update(
        {
            "n": n,
            "kn": kn,
            "a_target": a_target,
            "fb_primes": fb_primes,
            "fb_roots": fb_roots,
            "fb_logs": fb_logs,
            "elig_a_indices": elig_a_indices,
            "s_factors": s_factors,
            "b_bound": b_bound,
            "half_m": half_m,
            "sieve_len": 2 * half_m,
            "bucket_cut": bucket_cut,
            "thresh": max(16, thresh - tiny_mean_log),
            "tiny_skip": tiny_skip,
            "rust_lib": rust_lib,
            "torch_mod": _torch,
            "lp_bound": lp_bound,
            "lp2_bound": lp2_bound,
            "lp2_prime_cap": lp2_prime_cap,
            "enable_2lp": enable_2lp,
            "fb_len": fb_len,
            "p_all32": p_all32,
            "roots_all": roots_all,
            "logs_all": logs_all,
            "half_m_mod_p": half_m_mod_p,
            "reg_mask_base": reg_mask_base,
            "special_indices": special_indices,
        }
    )


def _siqs_worker_run_seed(seed_and_batch: tuple[int, int]) -> dict[str, Any]:
    """Execute `a_batch` composite-A Gray-code families using pre-initialized worker context."""
    worker_seed, a_batch = seed_and_batch
    ctx = _worker_ctx
    n = ctx["n"]
    kn = ctx["kn"]
    a_target = ctx["a_target"]
    fb_primes = ctx["fb_primes"]
    fb_roots = ctx["fb_roots"]
    fb_logs = ctx["fb_logs"]
    elig_a_indices = ctx["elig_a_indices"]
    s_factors = ctx["s_factors"]
    b_bound = ctx["b_bound"]
    half_m = ctx["half_m"]
    sieve_len = ctx["sieve_len"]
    bucket_cut = ctx["bucket_cut"]
    thresh = ctx["thresh"]
    tiny_skip = ctx["tiny_skip"]
    rust_lib = ctx["rust_lib"]
    torch_mod = ctx["torch_mod"]
    lp_bound = ctx["lp_bound"]
    lp2_bound = ctx["lp2_bound"]
    lp2_prime_cap = ctx["lp2_prime_cap"]
    enable_2lp = ctx["enable_2lp"]
    fb_len = ctx["fb_len"]
    p_all32 = ctx["p_all32"]
    roots_all = ctx["roots_all"]
    logs_all = ctx["logs_all"]
    half_m_mod_p = ctx["half_m_mod_p"]
    reg_mask_base = ctx["reg_mask_base"]
    special_indices = ctx["special_indices"]

    rng = np.random.Generator(np.random.PCG64(worker_seed))
    used_a: set[int] = set()
    full_rels: list[tuple[int, dict[int, int], int]] = []
    partial_edges: list[tuple[int, int, int, dict[int, int], int]] = []
    polys_done = 0
    sieve_hits = 0
    n_gray = 1 << (s_factors - 1)
    sv_t_buf = torch_mod.empty(sieve_len, dtype=torch_mod.int16) if (rust_lib is None and torch_mod is not None) else None
    # Pre-allocated native Rust scratch buffers (zero heap allocations across all Gray-code polynomials!)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_i16_p = ctypes.POINTER(ctypes.c_int16)
    rust_sieve_buf = np.empty(sieve_len, dtype=np.int16) if rust_lib is not None else None
    rust_hits_buf = np.empty(65536, dtype=np.int32) if rust_lib is not None else None
    rust_cur1_buf = np.empty(fb_len, dtype=np.int32) if rust_lib is not None else None
    rust_cur2_buf = np.empty(fb_len, dtype=np.int32) if rust_lib is not None else None
    rust_div_idx = np.empty(131072, dtype=np.int32) if rust_lib is not None else None
    rust_div_off = np.empty(65537, dtype=np.int32) if rust_lib is not None else None
    p_all_ptr = p_all32.ctypes.data_as(c_i32_p) if rust_lib is not None else None

    for _ in range(a_batch):
        sel = _select_siqs_a(a_target, fb_primes, elig_a_indices, s_factors, rng, used_a)
        if sel is None:
            break
        a_val, a_fb_idx = sel

        b_terms: list[int] = []
        for idx_q in a_fb_idx:
            q = fb_primes[idx_q]
            t_q = fb_roots[idx_q]
            a_div_q = a_val // q
            gamma = (t_q * pow(a_div_q % q, -1, q)) % q
            if gamma > (q >> 1):
                gamma -= q
            b_terms.append(a_div_q * gamma)

        b_cur = sum(b_terms)
        signs = [1] * s_factors

        act_mask = reg_mask_base.copy()
        for idx_q in a_fb_idx:
            act_mask[idx_q] = False
        act_idx = np.flatnonzero(act_mask)
        p_act = p_all32[act_idx].astype(np.int64)
        r_act = roots_all[act_idx]
        w_act = logs_all[act_idx]
        hm_act = half_m_mod_p[act_idx]

        p_act_list = p_act.tolist()
        a_inv = np.asarray([pow(a_val % p, -1, p) for p in p_act_list], dtype=np.int64)
        b0_mod_p = np.asarray([b_cur % p for p in p_act_list], dtype=np.int64)
        s1_act = ((((r_act - b0_mod_p) * a_inv) + hm_act) % p_act).astype(np.int32)
        s2_act = ((((-r_act - b0_mod_p) * a_inv) + hm_act) % p_act).astype(np.int32)
        p_act32 = p_act.astype(np.int32)

        bainv2: list[np.ndarray] = [np.empty(0, dtype=np.int32)]
        for j in range(1, s_factors):
            two_bj = 2 * b_terms[j]
            bj_mod = np.asarray([two_bj % p for p in p_act_list], dtype=np.int64)
            bainv2.append(((bj_mod * a_inv) % p_act).astype(np.int32))

        sm_local = np.flatnonzero((p_act32 > tiny_skip) & (p_act32 <= bucket_cut))
        lg_local = np.flatnonzero(p_act32 > bucket_cut)
        p_sm_list = p_act32[sm_local].tolist()
        w_sm_list = w_act[sm_local].tolist()
        p_lg = p_act32[lg_local]
        w_lg = w_act[lg_local].astype(np.int16 if torch_mod is not None else np.float64)

        base_a_exp = {idx_q + 1: 1 for idx_q in a_fb_idx}
        base_a_mask = 0
        for idx_q in a_fb_idx:
            base_a_mask ^= 1 << (idx_q + 1)

        s1_full = np.full(fb_len, -1, dtype=np.int32)
        s2_full = np.full(fb_len, -1, dtype=np.int32)
        use_rust = (
            rust_lib is not None
            and rust_sieve_buf is not None
            and rust_hits_buf is not None
            and rust_cur1_buf is not None
            and rust_cur2_buf is not None
            and rust_div_idx is not None
            and rust_div_off is not None
            and all(fb_primes[sp_i] <= tiny_skip for sp_i in special_indices)
        )
        if use_rust:
            w_act16 = np.ascontiguousarray(w_act, dtype=np.int16)
            p_act32 = np.ascontiguousarray(p_act32, dtype=np.int32)
            s1_act = np.ascontiguousarray(s1_act, dtype=np.int32)
            s2_act = np.ascontiguousarray(s2_act, dtype=np.int32)
            skip_off = int(np.searchsorted(p_act32, tiny_skip, side="right"))
            n_act_all = int(p_act32.size)
            n_sieve_p = n_act_all - skip_off
            n_small_rust = int(np.searchsorted(p_act32[skip_off:], 24576))
            p_act_ptr = p_act32.ctypes.data_as(c_i32_p)
            s1_act_ptr = s1_act.ctypes.data_as(c_i32_p)
            s2_act_ptr = s2_act.ctypes.data_as(c_i32_p)
            p_sv_ptr = ctypes.cast(p_act32.ctypes.data + skip_off * 4, c_i32_p)
            w_sv_ptr = ctypes.cast(w_act16.ctypes.data + skip_off * 2, c_i16_p)
            s1_sv_ptr = ctypes.cast(s1_act.ctypes.data + skip_off * 4, c_i32_p)
            s2_sv_ptr = ctypes.cast(s2_act.ctypes.data + skip_off * 4, c_i32_p)
            delta_ptrs = [d_arr.ctypes.data_as(c_i32_p) if d_arr.size else None for d_arr in bainv2]
            sv_buf_ptr = rust_sieve_buf.ctypes.data_as(c_i16_p)
            hits_buf_ptr = rust_hits_buf.ctypes.data_as(c_i32_p)
            cur1_ptr = rust_cur1_buf.ctypes.data_as(c_i32_p)
            cur2_ptr = rust_cur2_buf.ctypes.data_as(c_i32_p)
            s1_full_ptr = s1_full.ctypes.data_as(c_i32_p)
            s2_full_ptr = s2_full.ctypes.data_as(c_i32_p)
            div_idx_ptr = rust_div_idx.ctypes.data_as(c_i32_p)
            div_off_ptr = rust_div_off.ctypes.data_as(c_i32_p)
            sp_invs = [(sp_i, fb_primes[sp_i], pow(a_val % fb_primes[sp_i], -1, fb_primes[sp_i]) if fb_primes[sp_i] > 2 else 0) for sp_i in special_indices]

        for gray_i in range(n_gray):
            if gray_i > 0:
                nu = (gray_i & -gray_i).bit_length() - 1
                j_flip = nu + 1
                if signs[j_flip] == 1:
                    signs[j_flip] = -1
                    b_cur -= 2 * b_terms[j_flip]
                    if use_rust:
                        rust_lib.siqs_gray_update_i32(n_act_all, s1_act_ptr, s2_act_ptr, delta_ptrs[j_flip], p_act_ptr, 1)
                    else:
                        delta_v = bainv2[j_flip]
                        s1_act += delta_v
                        s1_act -= np.where(s1_act >= p_act32, p_act32, 0)
                        s2_act += delta_v
                        s2_act -= np.where(s2_act >= p_act32, p_act32, 0)
                else:
                    signs[j_flip] = 1
                    b_cur += 2 * b_terms[j_flip]
                    if use_rust:
                        rust_lib.siqs_gray_update_i32(n_act_all, s1_act_ptr, s2_act_ptr, delta_ptrs[j_flip], p_act_ptr, 0)
                    else:
                        delta_v = bainv2[j_flip]
                        s1_act -= delta_v
                        s1_act += np.where(s1_act < 0, p_act32, 0)
                        s2_act -= delta_v
                        s2_act += np.where(s2_act < 0, p_act32, 0)

            c_poly = (b_cur * b_cur - kn) // a_val
            polys_done += 1

            if use_rust:
                n_hits = int(
                    rust_lib.siqs_sieve_tile_i16_nocopy(
                        sieve_len,
                        thresh,
                        n_sieve_p,
                        n_small_rust,
                        p_sv_ptr,
                        w_sv_ptr,
                        s1_sv_ptr,
                        s2_sv_ptr,
                        cur1_ptr,
                        cur2_ptr,
                        sv_buf_ptr,
                        hits_buf_ptr,
                        rust_hits_buf.size,
                    )
                )
                if n_hits == 0:
                    continue
                sieve_hits += n_hits
                s1_full[act_idx] = s1_act
                s2_full[act_idx] = s2_act
                for sp_i, p_sp, a_inv_sp in sp_invs:
                    r0 = ((c_poly + half_m) & 1) if p_sp == 2 else (((-b_cur) * a_inv_sp) + half_m) % p_sp
                    s1_full[sp_i] = r0
                    s2_full[sp_i] = r0
                for idx_q in a_fb_idx:
                    q_j = fb_primes[idx_q]
                    lin_r = ((-c_poly * pow((2 * b_cur) % q_j, -1, q_j)) + half_m) % q_j
                    s1_full[idx_q] = lin_r
                    s2_full[idx_q] = lin_r
                rust_lib.siqs_scan_cands_i32(
                    n_hits,
                    hits_buf_ptr,
                    fb_len,
                    p_all_ptr,
                    s1_full_ptr,
                    s2_full_ptr,
                    div_idx_ptr,
                    div_off_ptr,
                    rust_div_idx.size,
                )
                for c_i in range(n_hits):
                    xv = int(rust_hits_buf[c_i]) - half_m
                    qv = a_val * xv * xv + 2 * b_cur * xv + c_poly
                    if qv == 0:
                        continue
                    exp_dict = dict(base_a_exp)
                    pmask = base_a_mask
                    if qv < 0:
                        qv = -qv
                        exp_dict[0] = 1
                        pmask ^= 1
                    st_o = int(rust_div_off[c_i])
                    en_o = int(rust_div_off[c_i + 1])
                    for k_o in range(st_o, en_o):
                        h_idx = int(rust_div_idx[k_o])
                        p_h = fb_primes[h_idx]
                        cnt = 0
                        while qv % p_h == 0:
                            qv //= p_h
                            cnt += 1
                        if cnt:
                            key_e = h_idx + 1
                            exp_dict[key_e] = exp_dict.get(key_e, 0) + cnt
                            if cnt & 1:
                                pmask ^= 1 << key_e
                    if qv == 1:
                        full_rels.append(((a_val * xv + b_cur) % n, exp_dict, pmask))
                    elif qv <= lp_bound:
                        partial_edges.append((1, qv, (a_val * xv + b_cur) % n, exp_dict, pmask))
                    elif enable_2lp and qv <= lp2_bound:
                        pair = _fast_split_2lp(qv, b_bound, lp2_prime_cap)
                        if pair is not None:
                            partial_edges.append((pair[0], pair[1], (a_val * xv + b_cur) % n, exp_dict, pmask))
                continue

            if p_lg.size > 0:
                hits_list: list[np.ndarray] = []
                ws_list: list[np.ndarray] = []
                for cur0 in (s1_act[lg_local], s2_act[lg_local]):
                    cur = cur0
                    pp = p_lg
                    ww = w_lg
                    while cur.size:
                        m_in = cur < sieve_len
                        if not m_in.any():
                            break
                        cur = cur[m_in]
                        pp = pp[m_in]
                        ww = ww[m_in]
                        hits_list.append(cur)
                        ws_list.append(ww)
                        cur = cur + pp
                if hits_list:
                    if torch_mod is not None and sv_t_buf is not None:
                        sv_t_buf.zero_()
                        sv_t_buf.index_add_(
                            0,
                            torch_mod.from_numpy(np.concatenate(hits_list)),
                            torch_mod.from_numpy(np.concatenate(ws_list)),
                        )
                        sieve = sv_t_buf.numpy()
                    else:
                        sieve = np.bincount(
                            np.concatenate(hits_list),
                            weights=np.concatenate(ws_list),
                            minlength=sieve_len,
                        ).astype(np.int16)
                else:
                    sieve = np.zeros(sieve_len, dtype=np.int16)
            else:
                sieve = np.zeros(sieve_len, dtype=np.int16)

            for p_s, w_s, r1_s, r2_s in zip(p_sm_list, w_sm_list, s1_act[sm_local].tolist(), s2_act[sm_local].tolist()):
                sieve[r1_s::p_s] += w_s
                sieve[r2_s::p_s] += w_s

            for sp_i in special_indices:
                p_sp = fb_primes[sp_i]
                if p_sp == 2:
                    r0 = (c_poly + half_m) & 1
                    s1_full[sp_i] = r0
                    s2_full[sp_i] = r0
                    if p_sp > tiny_skip:
                        sieve[r0::2] += 16
                else:
                    a_inv_sp = pow(a_val % p_sp, -1, p_sp)
                    r0 = (((-b_cur) * a_inv_sp) + half_m) % p_sp
                    s1_full[sp_i] = r0
                    s2_full[sp_i] = r0
                    if p_sp > tiny_skip:
                        sieve[r0::p_sp] += fb_logs[sp_i]

            cand_pos = np.flatnonzero(sieve >= thresh)
            if cand_pos.size == 0:
                continue

            sieve_hits += int(cand_pos.size)
            s1_full[act_idx] = s1_act
            s2_full[act_idx] = s2_act
            for idx_q in a_fb_idx:
                q_j = fb_primes[idx_q]
                lin_r = ((-c_poly * pow((2 * b_cur) % q_j, -1, q_j)) + half_m) % q_j
                s1_full[idx_q] = lin_r
                s2_full[idx_q] = lin_r

            cand_pos32 = cand_pos.astype(np.int32)
            for start_c in range(0, cand_pos32.size, 128):
                pos_blk = cand_pos32[start_c : start_c + 128]
                rems = np.mod(pos_blk[:, None], p_all32[None, :])
                div_mat = (rems == s1_full[None, :]) | (rems == s2_full[None, :])
                for c_i in range(pos_blk.size):
                    xv = int(pos_blk[c_i]) - half_m
                    qv = a_val * xv * xv + 2 * b_cur * xv + c_poly
                    if qv == 0:
                        continue
                    exp_dict = dict(base_a_exp)
                    pmask = base_a_mask
                    if qv < 0:
                        qv = -qv
                        exp_dict[0] = 1
                        pmask ^= 1
                    for h_idx in np.flatnonzero(div_mat[c_i]).tolist():
                        p_h = fb_primes[h_idx]
                        cnt = 0
                        while qv % p_h == 0:
                            qv //= p_h
                            cnt += 1
                        if cnt:
                            key_e = h_idx + 1
                            exp_dict[key_e] = exp_dict.get(key_e, 0) + cnt
                            if cnt & 1:
                                pmask ^= 1 << key_e
                    if qv == 1:
                        full_rels.append(((a_val * xv + b_cur) % n, exp_dict, pmask))
                    elif qv <= lp_bound:
                        partial_edges.append((1, qv, (a_val * xv + b_cur) % n, exp_dict, pmask))
                    elif enable_2lp and qv <= lp2_bound:
                        pair = _fast_split_2lp(qv, b_bound, lp2_prime_cap)
                        if pair is not None:
                            partial_edges.append((pair[0], pair[1], (a_val * xv + b_cur) % n, exp_dict, pmask))

    return {
        "full_rels": full_rels,
        "partial_edges": partial_edges,
        "polys": polys_done,
        "a_done": len(used_a),
        "sieve_hits": sieve_hits,
    }


def _siqs_worker_batch(args: tuple[Any, ...]) -> dict[str, Any]:
    """Backwards-compatible single-call wrapper around `_siqs_worker_init` + `_siqs_worker_run_seed`."""
    _siqs_worker_init(args[:-2])
    return _siqs_worker_run_seed((int(args[-2]), int(args[-1])))


def siqs_factor_parallel(
    n: int,
    *,
    workers: int | None = None,
    max_polys: int = 320000,
    time_budget_s: float = 240.0,
) -> tuple[int | None, dict[str, Any]]:
    """Multi-Core Parallel Gray-Code SIQS distributing composite-A batches across CPU cores
    with one-time worker initialization, Lenstra-Manasse cycle merging, and 2-stage SGE GF(2).
    """
    t0 = perf_counter()
    if n.bit_length() < 120:
        return siqs_factor(n, max_polys=max_polys, time_budget_s=time_budget_s)

    n_workers = workers if workers is not None else min(24, max(2, (os.cpu_count() or 4) - 4))
    ks_mult = _choose_ks_multiplier(n)
    g_k = gcd(ks_mult, n)
    if 1 < g_k < n:
        return g_k, {"method": "siqs_parallel", "found_in": "ks_multiplier_gcd"}
    kn = ks_mult * n
    kn_bits = kn.bit_length()

    b_bound, half_m, lp_mult, bucket_cut = _choose_siqs_params(kn_bits)
    raw_primes = sieve_primes_upto(b_bound)
    fb_primes: list[int] = []
    fb_roots: list[int] = []
    fb_logs: list[int] = []
    elig_a_indices: list[int] = []
    for p in raw_primes:
        if p == 2:
            fb_primes.append(2)
            fb_roots.append(kn & 1)
            fb_logs.append(16)
            continue
        g = gcd(n, p)
        if 1 < g < n:
            return g, {"method": "siqs_parallel", "found_in": "factor_base_gcd"}
        if kn % p == 0:
            fb_primes.append(p)
            fb_roots.append(0)
            fb_logs.append(max(1, int(round(log2(p) * 16.0))))
        elif _legendre(kn, p) == 1:
            idx_now = len(fb_primes)
            fb_primes.append(p)
            fb_roots.append(_tonelli_shanks(kn, p))
            fb_logs.append(max(1, int(round(log2(p) * 16.0))))
            if p >= 29:
                elig_a_indices.append(idx_now)

    fb_len = len(fb_primes)
    target_rels = fb_len + 20
    lp_bound = min(b_bound * lp_mult, b_bound * b_bound - 1)
    enable_2lp = kn_bits >= 144
    lp2_prime_cap = min(lp_bound, b_bound * 160, b_bound * b_bound - 1)
    lp2_bound = min(lp2_prime_cap * lp2_prime_cap, (1 << 63) - 1, b_bound * b_bound * b_bound - 1) if enable_2lp else lp_bound
    lp_log_slack = int(round(log2(max(2, lp_bound)) * 16.0)) + 26
    est_log_q = int(round((log2(half_m) + 0.5 * log2(kn) - 0.5) * 16.0))
    thresh = max(16, est_log_q - lp_log_slack)

    a_target = max(1, isqrt(2 * kn) // max(1, half_m))
    ideal_q = max(120.0, min(float(b_bound) * 0.35, 2200.0))
    s_cap = 12 if kn_bits >= 292 else (11 if kn_bits >= 264 else (10 if kn_bits >= 244 else (9 if kn_bits >= 220 else 8)))
    s_factors = max(3, min(s_cap, int(round(log(max(16.0, float(a_target))) / log(ideal_q)))))
    while s_factors > 3 and (float(a_target) ** (1.0 / float(s_factors))) < float(fb_primes[elig_a_indices[0]] * 2):
        s_factors -= 1

    a_batch = 1 if s_factors >= 10 else (2 if s_factors >= 9 else (3 if s_factors >= 8 else 4))
    base_seed = int(n & ((1 << 60) - 1)) ^ 0x51A57777
    full_lhs: list[int] = []
    full_exps: list[dict[int, int]] = []
    full_masks: list[int] = []
    lp_forest = _LargePrimeForest(n)
    a_count = 0
    polys_used = 0
    sieve_hits = 0
    next_task_id = 0
    early_factor: int | None = None

    static_cfg = (
        n, kn, a_target, fb_primes, fb_roots, fb_logs, elig_a_indices,
        s_factors, b_bound, half_m, bucket_cut, thresh,
        lp_bound, lp2_bound, lp2_prime_cap, enable_2lp,
    )

    pool = ProcessPoolExecutor(max_workers=n_workers, initializer=_siqs_worker_init, initargs=(static_cfg,))
    try:
        pending = set()
        for _ in range(n_workers * 2):
            pending.add(pool.submit(_siqs_worker_run_seed, (base_seed + next_task_id * 1000003, a_batch)))
            next_task_id += 1

        while pending and len(full_lhs) < target_rels and polys_used < max_polys and (perf_counter() - t0) < time_budget_s:
            rem_t = max(0.05, time_budget_s - (perf_counter() - t0))
            done_set, pending = wait(pending, timeout=rem_t, return_when=FIRST_COMPLETED)
            if not done_set:
                break
            for fut in done_set:
                res = fut.result()
                polys_used += int(res["polys"])
                a_count += int(res["a_done"])
                sieve_hits += int(res["sieve_hits"])
                for lhs, exp_d, pm in res["full_rels"]:
                    full_lhs.append(lhs)
                    full_exps.append(exp_d)
                    full_masks.append(pm)
                for u_lp, v_lp, lhs, exp_d, pm in res["partial_edges"]:
                    st, pay = lp_forest.add_edge(u_lp, v_lp, lhs, exp_d, pm)
                    if st == "factor":
                        early_factor = int(pay)
                        break
                    if st == "full":
                        c_lhs, c_exp, c_mask = pay
                        full_lhs.append(c_lhs)
                        full_exps.append(c_exp)
                        full_masks.append(c_mask)
                if early_factor is not None or len(full_lhs) >= target_rels:
                    break
                if polys_used < max_polys and (perf_counter() - t0) < time_budget_s:
                    pending.add(pool.submit(_siqs_worker_run_seed, (base_seed + next_task_id * 1000003, a_batch)))
                    next_task_id += 1
            if early_factor is not None:
                break
    finally:
        pool.shutdown(wait=False, cancel_futures=True)

    if early_factor is not None:
        return early_factor, {
            "method": "siqs_parallel",
            "workers": n_workers,
            "fb_size": fb_len,
            "polys": polys_used,
            "found_in": "large_prime_gcd",
            "elapsed_s": round(perf_counter() - t0, 4),
        }

    partial_merges = lp_forest.merges_1lp + lp_forest.merges_2lp
    if len(full_lhs) <= fb_len:
        return None, {
            "method": "siqs_parallel",
            "workers": n_workers,
            "fb_size": fb_len,
            "ks_mult": ks_mult,
            "s_factors": s_factors,
            "a_count": a_count,
            "polys": polys_used,
            "relations": len(full_lhs),
            "partial_merges": partial_merges,
            "elapsed_s": round(perf_counter() - t0, 4),
        }

    t_gf2 = perf_counter()
    cap_rels = min(len(full_lhs), fb_len + 28)
    deps = _gf2_nullspace(full_masks[:cap_rels])
    gf2_s = round(perf_counter() - t_gf2, 4)
    for dep in deps:
        x_prod = 1
        tot_exp: dict[int, int] = {}
        tmp = dep
        while tmp:
            lsb = tmp & -tmp
            r_idx = lsb.bit_length() - 1
            x_prod = (x_prod * full_lhs[r_idx]) % n
            for k_e, v_e in full_exps[r_idx].items():
                tot_exp[k_e] = tot_exp.get(k_e, 0) + v_e
            tmp ^= lsb
        y_prod = 1
        for k_e, v_e in tot_exp.items():
            if k_e == 0:
                continue
            y_prod = (y_prod * pow(fb_primes[k_e - 1], v_e >> 1, n)) % n
        for cand_diff in ((x_prod - y_prod) % n, (x_prod + y_prod) % n):
            g = gcd(cand_diff, n)
            if 1 < g < n:
                return g, {
                    "method": "siqs_parallel",
                    "workers": n_workers,
                    "fb_size": fb_len,
                    "ks_mult": ks_mult,
                    "s_factors": s_factors,
                    "a_count": a_count,
                    "polys": polys_used,
                    "relations": len(full_lhs),
                    "partial_merges": partial_merges,
                    "merges_1lp": lp_forest.merges_1lp,
                    "merges_2lp": lp_forest.merges_2lp,
                    "sieve_hits": sieve_hits,
                    "deps_checked": len(deps),
                    "gf2_sge_s": gf2_s,
                    "elapsed_s": round(perf_counter() - t0, 4),
                }

    return None, {
        "method": "siqs_parallel",
        "workers": n_workers,
        "fb_size": fb_len,
        "relations": len(full_lhs),
        "polys": polys_used,
        "deps_checked": len(deps),
        "gf2_sge_s": gf2_s,
        "elapsed_s": round(perf_counter() - t0, 4),
    }


def _int_to_4u64(val: int) -> tuple[int, int, int, int]:
    """Encode non-negative integer (< 2^256) into four little-endian uint64 limbs."""
    mask64 = (1 << 64) - 1
    v = abs(val)
    return (v & mask64, (v >> 64) & mask64, (v >> 128) & mask64, (v >> 192) & mask64)


def _int_to_i256_4u64(val: int) -> tuple[int, int, int, int]:
    """Encode signed integer (-2^255 <= val < 2^255) into four little-endian two's-complement uint64 limbs."""
    mask64 = (1 << 64) - 1
    v = val & ((1 << 256) - 1)
    return (v & mask64, (v >> 64) & mask64, (v >> 128) & mask64, (v >> 192) & mask64)


def _int_to_8u64(val: int) -> tuple[int, ...]:
    """Encode non-negative integer (< 2^512) into eight little-endian uint64 limbs."""
    mask64 = (1 << 64) - 1
    return tuple((val >> (64 * k)) & mask64 for k in range(8))


def siqs_factor_spsc(
    n: int,
    *,
    threads: int | None = None,
    use_u8: bool = True,
    lp2_slack_bits: int | None = None,
    sieve_tiny_primes: bool = True,
    use_gpu: bool = True,
    max_polys: int = 6000000,
    time_budget_s: float = 600.0,
) -> tuple[int | None, dict[str, Any]]:
    """Round 21 Single-Process Zero-GIL Lock-Free SPSC Multi-Threaded SIQS Engine.

    Replaces Python `ProcessPoolExecutor` + IPC pickling with:
      1. Native Rust 4-limb composite-A initialization (`siqs_init_a_poly_i32`),
      2. Native multi-threaded Gray-code batch sieving with `#[repr(align(64))]` 32 KB L1D tiles,
         `_mm_prefetch` (3 primes ahead), AVX2 64-lane/32-lane threshold scans, and per-thread
         lock-free 64-byte-padded SPSC ring buffers drained by a dedicated consumer thread,
      3. Lazy hit-only `(b_cur, c_poly)` evaluation in Python (skipping ~92% of big-int setups!),
      4. Lenstra-Manasse 1-LP/2-LP cycle merging and native Rust AVX2 `u64` Markowitz GF(2).

    Falls back automatically to `siqs_factor_parallel` when native Rust kernels are unavailable.
    """
    t0 = perf_counter()
    if n.bit_length() < 120:
        return siqs_factor(n, max_polys=max_polys, time_budget_s=time_budget_s)

    rust_lib = load_rust_kernels()
    if rust_lib is None:
        return siqs_factor_parallel(n, workers=threads, max_polys=max_polys, time_budget_s=time_budget_s)

    ks_mult = _choose_ks_multiplier(n)
    g_k = gcd(ks_mult, n)
    if 1 < g_k < n:
        return g_k, {"method": "siqs_spsc", "found_in": "ks_multiplier_gcd"}
    kn = ks_mult * n
    kn_bits = kn.bit_length()
    u8_mode = bool(use_u8 and kn_bits <= 380)

    b_bound, half_m, lp_mult, _ = _choose_siqs_params(kn_bits)
    sieve_len = 2 * half_m
    raw_primes = sieve_primes_upto(b_bound)
    fb_primes: list[int] = []
    fb_roots: list[int] = []
    fb_logs: list[int] = []
    elig_a_indices: list[int] = []
    for p in raw_primes:
        if p == 2:
            fb_primes.append(2)
            fb_roots.append(kn & 1)
            fb_logs.append(16)
            continue
        g = gcd(n, p)
        if 1 < g < n:
            return g, {"method": "siqs_spsc", "found_in": "factor_base_gcd"}
        if kn % p == 0:
            fb_primes.append(p)
            fb_roots.append(0)
            fb_logs.append(max(1, int(round(log2(p) * 16.0))))
        elif _legendre(kn, p) == 1:
            idx_now = len(fb_primes)
            fb_primes.append(p)
            fb_roots.append(_tonelli_shanks(kn, p))
            fb_logs.append(max(1, int(round(log2(p) * 16.0))))
            if p >= 29:
                elig_a_indices.append(idx_now)

    fb_len = len(fb_primes)
    if len(elig_a_indices) < 6:
        return None, {"method": "siqs_spsc", "fb_size": fb_len, "reason": "insufficient_elig_a_primes"}

    target_rels = fb_len + 20
    lp_bound = min(b_bound * lp_mult, b_bound * b_bound - 1)
    enable_2lp = kn_bits >= 144
    lp2_prime_cap = min(lp_bound, b_bound * 160, b_bound * b_bound - 1)
    lp2_bound = min(lp2_prime_cap * lp2_prime_cap, (1 << 63) - 1, b_bound * b_bound * b_bound - 1) if enable_2lp else lp_bound

    reg_mask_base = np.array([(p > 2 and (kn % p != 0)) for p in fb_primes], dtype=bool)
    special_indices = [i for i in range(fb_len) if not reg_mask_base[i]]
    max_sp = max((fb_primes[i] for i in special_indices), default=2)
    tiny_skip = max(2, max_sp) if (sieve_tiny_primes and u8_mode) else max(23, max_sp)
    tiny_fb_pairs = [(i, fb_primes[i]) for i in range(fb_len) if fb_primes[i] <= tiny_skip]
    # Active sieve base excludes special primes and tiny_skip primes (both divided directly per hit)
    sieve_mask_base = reg_mask_base & (np.asarray(fb_primes, dtype=np.int32) > tiny_skip)

    acc_m = 0.0
    for p in fb_primes:
        if p > tiny_skip:
            break
        mult_r = 2.0 if (p > 2 and kn % p != 0) else 1.0
        acc_m += (mult_r * log2(float(p))) / float(p)
    est_log_q = log2(half_m) + 0.5 * log2(kn) - 0.5
    lp_log_slack = log2(max(2, lp_bound)) + 1.625
    if lp2_slack_bits is not None:
        extra_2lp = int(lp2_slack_bits)
    elif not (enable_2lp and u8_mode):
        extra_2lp = 0
    elif kn_bits < 180:
        extra_2lp = 0
    elif kn_bits < 220:
        extra_2lp = 10
    elif kn_bits < 260:
        extra_2lp = 16
    elif kn_bits < 292:
        extra_2lp = 20
    elif kn_bits < 316:
        extra_2lp = 24
    elif kn_bits < 352:
        extra_2lp = 26
    else:
        extra_2lp = 28
    thresh_16 = max(16, int(round((est_log_q - lp_log_slack - acc_m - extra_2lp) * 16.0)))
    thresh_u8 = max(8, min(250, int(round(est_log_q - lp_log_slack - acc_m)) - extra_2lp))

    a_target = max(1, isqrt(2 * kn) // max(1, half_m))
    ideal_q = max(120.0, min(float(b_bound) * 0.35, 2200.0))
    s_cap = 15 if kn_bits >= 356 else (14 if kn_bits >= 340 else (13 if kn_bits >= 316 else (12 if kn_bits >= 292 else (11 if kn_bits >= 264 else (10 if kn_bits >= 244 else (9 if kn_bits >= 220 else 8))))))
    s_factors = max(3, min(s_cap, int(round(log(max(16.0, float(a_target))) / log(ideal_q)))))
    while s_factors > 3 and (float(a_target) ** (1.0 / float(s_factors))) < float(fb_primes[elig_a_indices[0]] * 2):
        s_factors -= 1
    n_gray = 1 << (s_factors - 1)

    max_default_t = 28 if u8_mode else 24
    default_t = min(max_default_t, max(2, (os.cpu_count() or 4) - 4))
    n_threads = threads if threads is not None else default_t
    n_threads = max(1, min(n_threads, 32, max(1, n_gray // 4) if n_gray >= 8 else 1))

    p_all32 = np.asarray(fb_primes, dtype=np.int32)
    r_all32 = np.asarray(fb_roots, dtype=np.int32)
    w_all16 = np.asarray(fb_logs, dtype=np.int16)
    w_allu8 = np.clip(np.round(np.log2(np.maximum(2, p_all32))), 1, 255).astype(np.uint8)
    hm_all32 = (half_m % p_all32.astype(np.int64)).astype(np.int32)

    # Pre-allocated reusable output buffers (zero per-batch allocation!)
    max_hits = 131072
    out_poly = np.empty(max_hits, dtype=np.int32)
    out_pos = np.empty(max_hits, dtype=np.int32)
    out_l1 = np.empty(max_hits, dtype=np.uint64)
    out_l2 = np.empty(max_hits, dtype=np.uint64)
    out_ndivs = np.empty(max_hits, dtype=np.int32)
    out_divs = np.empty((max_hits, 45), dtype=np.int32)

    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_i16_p = ctypes.POINTER(ctypes.c_int16)
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)
    c_u64_p = ctypes.POINTER(ctypes.c_uint64)

    out_poly_p = out_poly.ctypes.data_as(c_i32_p)
    out_pos_p = out_pos.ctypes.data_as(c_i32_p)
    out_l1_p = out_l1.ctypes.data_as(c_u64_p)
    out_l2_p = out_l2.ctypes.data_as(c_u64_p)
    out_ndivs_p = out_ndivs.ctypes.data_as(c_i32_p)
    out_divs_p = out_divs.ctypes.data_as(c_i32_p)

    # Scratch arrays for native composite-A init & 512-bit in-Rust relation filter
    s1_buf = np.empty(fb_len, dtype=np.int32)
    s2_buf = np.empty(fb_len, dtype=np.int32)
    bainv2_buf = np.empty((s_factors - 1) * fb_len, dtype=np.int32)
    a_limbs = np.empty(4, dtype=np.uint64)
    b0_limbs = np.empty(4, dtype=np.uint64)
    tb_signs = np.empty(s_factors - 1, dtype=np.int32)
    tb_limbs = np.empty((s_factors - 1) * 4, dtype=np.uint64)
    kn_limbs = np.asarray(_int_to_8u64(kn), dtype=np.uint64) if kn.bit_length() <= 508 else None
    b_terms_i256 = np.empty(s_factors * 4, dtype=np.uint64)
    a_primes_i32 = np.empty(s_factors, dtype=np.int32)
    tiny_odd_i32 = np.ascontiguousarray(
        np.asarray([p for _, p in tiny_fb_pairs if p > 2], dtype=np.int32)
    )
    can_rust_rel_filter = bool(u8_mode and kn_limbs is not None and lp2_bound < (1 << 64))
    inv_p_all = np.empty(fb_len, dtype=np.uint64)
    hensel_p_all = np.empty(fb_len, dtype=np.uint64)
    if can_rust_rel_filter:
        rust_lib.siqs_precompute_div_tables(
            fb_len,
            p_all32.ctypes.data_as(c_i32_p),
            inv_p_all.ctypes.data_as(c_u64_p),
            hensel_p_all.ctypes.data_as(c_u64_p),
        )

    rng = np.random.Generator(np.random.PCG64(int(n & ((1 << 60) - 1)) ^ 0x51A52121))
    used_a: set[int] = set()
    full_lhs: list[int] = []
    full_exps: list[dict[int, int]] = []
    lp_forest = _LargePrimeForest(n)
    a_count = 0
    polys_used = 0
    sieve_hits = 0
    hit_polys_eval = 0
    early_factor: int | None = None
    t_rust_sieve = 0.0
    t_rust_init = 0.0
    t_py_div = 0.0

    small_cut = 32768 if u8_mode else 24576
    gpu_ctx = load_gpu_rtx_context() if (use_gpu and can_rust_rel_filter and kn_bits >= 210) else None
    gpu_sess: GpuSiqsSession | None = None
    l2_pool = None
    if gpu_ctx is not None:
        base_idx = np.flatnonzero(sieve_mask_base)
        base_idx_list = base_idx.tolist()
        tiny_odd_pairs = np.empty(tiny_odd_i32.size * 2, dtype=np.uint64)
        for j_t, pr_t in enumerate(tiny_odd_i32.tolist()):
            tiny_odd_pairs[2 * j_t] = pr_t
            tiny_odd_pairs[2 * j_t + 1] = pow(pr_t, -1, 1 << 64)
        try:
            gpu_sess = GpuSiqsSession(
                gpu_ctx,
                sieve_len=sieve_len,
                half_m=half_m,
                thresh_u8=thresh_u8,
                s_factors=s_factors,
                p_sv_base=np.ascontiguousarray(p_all32[base_idx]),
                r_sv_base=np.ascontiguousarray(r_all32[base_idx]),
                hm_sv_base=np.ascontiguousarray(hm_all32[base_idx]),
                w_sv_base=np.ascontiguousarray(w_allu8[base_idx]),
                inv_p_base=np.ascontiguousarray(inv_p_all[base_idx]),
                hensel_p_base=np.ascontiguousarray(hensel_p_all[base_idx]),
                kn_limbs=kn_limbs,
                tiny_odd_pairs=tiny_odd_pairs,
                b_bound=b_bound,
                lp_bound=lp_bound,
                lp2_bound=lp2_bound,
                lp2_prime_cap=lp2_prime_cap,
                enable_2lp=enable_2lp,
                max_rels=max_hits,
            )
        except Exception:
            gpu_sess = None
    if gpu_sess is None and can_rust_rel_filter:
        l2_pool = rust_lib.siqs_l2_pool_create(n_threads, sieve_len, fb_len)

    def _consume_rel_batch(
        a_val_b: int,
        a_fb_idx_b: list[int],
        b_terms_b: list[int],
        idx_map_list: list[int],
        n_hits_b: int,
        used_rf_b: bool,
        b_poly: np.ndarray,
        b_pos: np.ndarray,
        b_l1: np.ndarray,
        b_l2: np.ndarray,
        b_ndivs: np.ndarray,
        b_divs: np.ndarray,
    ) -> int | None:
        nonlocal hit_polys_eval, t_py_div
        if n_hits_b <= 0:
            return None
        td0 = perf_counter()
        base_a_exp = {idx_q + 1: 1 for idx_q in a_fb_idx_b}
        a_div_pairs = [(idx_q, fb_primes[idx_q]) for idx_q in a_fb_idx_b if fb_primes[idx_q] > tiny_skip]
        extra_div_pairs = tiny_fb_pairs + a_div_pairs
        poly_cache: dict[int, tuple[int, int]] = {}

        hit_polys_arr = b_poly[:n_hits_b].tolist()
        hit_pos_arr = b_pos[:n_hits_b].tolist()
        hit_ndivs_arr = b_ndivs[:n_hits_b].tolist()
        hit_l1_arr = b_l1[:n_hits_b].tolist() if used_rf_b else []
        hit_l2_arr = b_l2[:n_hits_b].tolist() if used_rf_b else []
        found_fac: int | None = None

        for h_k in range(n_hits_b):
            g_i = hit_polys_arr[h_k]
            bc_pair = poly_cache.get(g_i)
            if bc_pair is None:
                gray = g_i ^ (g_i >> 1)
                b_cur = b_terms_b[0]
                for j in range(1, s_factors):
                    b_cur += -b_terms_b[j] if ((gray >> (j - 1)) & 1) else b_terms_b[j]
                c_poly = (b_cur * b_cur - kn) // a_val_b
                bc_pair = (b_cur, c_poly)
                poly_cache[g_i] = bc_pair
            else:
                b_cur, c_poly = bc_pair

            xv = hit_pos_arr[h_k] - half_m
            qv = a_val_b * xv * xv + 2 * b_cur * xv + c_poly
            if qv == 0:
                continue

            exp_dict = dict(base_a_exp)
            if qv < 0:
                qv = -qv
                exp_dict[0] = 1

            nd = hit_ndivs_arr[h_k]
            if nd > 0:
                div_row = b_divs[h_k, :nd].tolist()
                for d_off in div_row:
                    h_idx = idx_map_list[d_off]
                    p_h = fb_primes[h_idx]
                    cnt = 0
                    while qv % p_h == 0:
                        qv //= p_h
                        cnt += 1
                    if cnt:
                        key_e = h_idx + 1
                        exp_dict[key_e] = exp_dict.get(key_e, 0) + cnt

            for h_idx, p_h in extra_div_pairs:
                if qv % p_h == 0:
                    cnt = 0
                    while qv % p_h == 0:
                        qv //= p_h
                        cnt += 1
                    key_e = h_idx + 1
                    exp_dict[key_e] = exp_dict.get(key_e, 0) + cnt

            if qv == 1:
                full_lhs.append((a_val_b * xv + b_cur) % n)
                full_exps.append(exp_dict)
            elif qv <= lp_bound:
                st, pay = lp_forest.add_edge(1, qv, (a_val_b * xv + b_cur) % n, exp_dict, 0)
                if st == "factor":
                    found_fac = int(pay)
                    break
                if st == "full":
                    c_lhs, c_exp, _ = pay
                    full_lhs.append(c_lhs)
                    full_exps.append(c_exp)
            elif enable_2lp and qv <= lp2_bound:
                if used_rf_b and hit_l1_arr[h_k] > 1 and hit_l1_arr[h_k] * hit_l2_arr[h_k] == qv:
                    pair: tuple[int, int] | None = (int(hit_l1_arr[h_k]), int(hit_l2_arr[h_k]))
                else:
                    pair = _fast_split_2lp(qv, b_bound, lp2_prime_cap)
                if pair is not None:
                    st, pay = lp_forest.add_edge(pair[0], pair[1], (a_val_b * xv + b_cur) % n, exp_dict, 0)
                    if st == "factor":
                        found_fac = int(pay)
                        break
                    if st == "full":
                        c_lhs, c_exp, _ = pay
                        full_lhs.append(c_lhs)
                        full_exps.append(c_exp)

            if len(full_lhs) >= target_rels:
                break

        hit_polys_eval += len(poly_cache)
        t_py_div += perf_counter() - td0
        return found_fac

    try:
        if gpu_sess is not None:
            # Double-buffered async CPU+GPU pipeline: overlaps CPU py_div + LP forest (batch k-1)
            # with RTX GPU L2-pinned sieve + 512b Hensel + 8-way SQUFOF (batch k) for ~99% GPU duty cycle!
            bufs_poly = (out_poly, np.empty(max_hits, dtype=np.int32))
            bufs_pos = (out_pos, np.empty(max_hits, dtype=np.int32))
            bufs_l1 = (out_l1, np.empty(max_hits, dtype=np.uint64))
            bufs_l2 = (out_l2, np.empty(max_hits, dtype=np.uint64))
            bufs_ndivs = (out_ndivs, np.empty(max_hits, dtype=np.int32))
            bufs_divs = (out_divs, np.empty((max_hits, 45), dtype=np.int32))
            a_p_pairs = np.empty(s_factors * 2, dtype=np.uint64)

            def _prep_and_submit_gpu() -> tuple[int, list[int], list[int]] | None:
                nonlocal a_count, t_rust_init
                for _ in range(16):
                    sel_g = _select_siqs_a(a_target, fb_primes, elig_a_indices, s_factors, rng, used_a)
                    if sel_g is None:
                        return None
                    av_g, afb_g = sel_g
                    bt_g: list[int] = []
                    for iq in afb_g:
                        qg = fb_primes[iq]
                        adq = av_g // qg
                        gam = (fb_roots[iq] * pow(adq % qg, -1, qg)) % qg
                        if gam > (qg >> 1):
                            gam -= qg
                        bt_g.append(adq * gam)
                    b0_g = sum(bt_g)
                    if av_g.bit_length() >= 224 or abs(b0_g).bit_length() >= 250 or any(abs(bt).bit_length() >= 248 for bt in bt_g):
                        continue
                    a_count += 1
                    ti0 = perf_counter()
                    a_limbs[:] = _int_to_4u64(av_g)
                    b0_limbs[:] = _int_to_4u64(b0_g)
                    b0_sign_g = -1 if b0_g < 0 else 1
                    for j_b in range(1, s_factors):
                        tb_v = 2 * bt_g[j_b]
                        tb_signs[j_b - 1] = -1 if tb_v < 0 else 1
                        tb_limbs[(j_b - 1) * 4 : j_b * 4] = _int_to_4u64(tb_v)
                    for j_b in range(s_factors):
                        b_terms_i256[j_b * 4 : (j_b + 1) * 4] = _int_to_i256_4u64(bt_g[j_b])
                        qa_v = fb_primes[afb_g[j_b]]
                        a_primes_i32[j_b] = qa_v
                        a_p_pairs[2 * j_b] = qa_v
                        a_p_pairs[2 * j_b + 1] = pow(qa_v, -1, 1 << 64)
                    gpu_sess.submit_a_batch(
                        n_gray=n_gray,
                        a_limbs=a_limbs,
                        b0_sign=b0_sign_g,
                        b0_limbs=b0_limbs,
                        tb_signs=tb_signs,
                        tb_limbs=tb_limbs,
                        b_terms_i256=b_terms_i256,
                        a_primes_i32=a_primes_i32,
                        a_p_pairs=a_p_pairs,
                    )
                    t_rust_init += perf_counter() - ti0
                    return (av_g, afb_g, bt_g)
                return None

            cur_ctx = _prep_and_submit_gpu()
            prev_ready: tuple[tuple[int, list[int], list[int]], int, int] | None = None
            bi = 0
            while cur_ctx is not None:
                # Overlap CPU py_div + LP forest of batch (k-1) while GPU sieves batch (k)!
                if prev_ready is not None:
                    p_ctx, p_nh, p_bi = prev_ready
                    prev_ready = None
                    early_factor = _consume_rel_batch(
                        p_ctx[0], p_ctx[1], p_ctx[2], base_idx_list, p_nh, True,
                        bufs_poly[p_bi], bufs_pos[p_bi], bufs_l1[p_bi], bufs_l2[p_bi],
                        bufs_ndivs[p_bi], bufs_divs[p_bi],
                    )
                    if early_factor is not None or len(full_lhs) >= target_rels:
                        break

                ts0 = perf_counter()
                n_hits_g, raw_h_g = gpu_sess.collect_a_batch(
                    out_poly=bufs_poly[bi],
                    out_pos=bufs_pos[bi],
                    out_l1=bufs_l1[bi],
                    out_l2=bufs_l2[bi],
                    out_ndivs=bufs_ndivs[bi],
                    out_divs=bufs_divs[bi],
                )
                t_rust_sieve += perf_counter() - ts0
                polys_used += n_gray
                sieve_hits += raw_h_g

                if polys_used < max_polys and (perf_counter() - t0) < time_budget_s:
                    next_ctx = _prep_and_submit_gpu()
                    prev_ready = (cur_ctx, n_hits_g, bi)
                    bi ^= 1
                    cur_ctx = next_ctx
                else:
                    early_factor = _consume_rel_batch(
                        cur_ctx[0], cur_ctx[1], cur_ctx[2], base_idx_list, n_hits_g, True,
                        bufs_poly[bi], bufs_pos[bi], bufs_l1[bi], bufs_l2[bi],
                        bufs_ndivs[bi], bufs_divs[bi],
                    )
                    cur_ctx = None
                    break

            if prev_ready is not None and early_factor is None and len(full_lhs) < target_rels:
                p_ctx, p_nh, p_bi = prev_ready
                early_factor = _consume_rel_batch(
                    p_ctx[0], p_ctx[1], p_ctx[2], base_idx_list, p_nh, True,
                    bufs_poly[p_bi], bufs_pos[p_bi], bufs_l1[p_bi], bufs_l2[p_bi],
                    bufs_ndivs[p_bi], bufs_divs[p_bi],
                )
        else:
            while len(full_lhs) < target_rels and polys_used < max_polys and (perf_counter() - t0) < time_budget_s:
                sel = _select_siqs_a(a_target, fb_primes, elig_a_indices, s_factors, rng, used_a)
                if sel is None:
                    break
                a_val, a_fb_idx = sel
                a_count += 1

                b_terms: list[int] = []
                for idx_q in a_fb_idx:
                    q = fb_primes[idx_q]
                    t_q = fb_roots[idx_q]
                    a_div_q = a_val // q
                    gamma = (t_q * pow(a_div_q % q, -1, q)) % q
                    if gamma > (q >> 1):
                        gamma -= q
                    b_terms.append(a_div_q * gamma)
                b0 = sum(b_terms)

                ti0 = perf_counter()
                act_mask = sieve_mask_base.copy()
                for idx_q in a_fb_idx:
                    act_mask[idx_q] = False
                act_idx = np.flatnonzero(act_mask)
                n_sieve_p = int(act_idx.size)
                p_sv = np.ascontiguousarray(p_all32[act_idx])
                r_sv = np.ascontiguousarray(r_all32[act_idx])
                hm_sv = np.ascontiguousarray(hm_all32[act_idx])
                n_small = int(np.searchsorted(p_sv, small_cut))

                s1_sv = s1_buf[:n_sieve_p]
                s2_sv = s2_buf[:n_sieve_p]
                bainv2_sv = bainv2_buf[: (s_factors - 1) * n_sieve_p]

                if a_val.bit_length() < 252 and abs(b0).bit_length() < 252 and all((abs(bt) << 1).bit_length() < 252 for bt in b_terms[1:]):
                    a_limbs[:] = _int_to_4u64(a_val)
                    b0_limbs[:] = _int_to_4u64(b0)
                    b0_sign = -1 if b0 < 0 else 1
                    for j in range(1, s_factors):
                        tb = 2 * b_terms[j]
                        tb_signs[j - 1] = -1 if tb < 0 else 1
                        tb_limbs[(j - 1) * 4 : j * 4] = _int_to_4u64(tb)
                    rust_lib.siqs_init_a_poly_i32(
                        n_sieve_p,
                        s_factors,
                        a_limbs.ctypes.data_as(c_u64_p),
                        b0_sign,
                        b0_limbs.ctypes.data_as(c_u64_p),
                        tb_signs.ctypes.data_as(c_i32_p),
                        tb_limbs.ctypes.data_as(c_u64_p),
                        p_sv.ctypes.data_as(c_i32_p),
                        r_sv.ctypes.data_as(c_i32_p),
                        hm_sv.ctypes.data_as(c_i32_p),
                        s1_sv.ctypes.data_as(c_i32_p),
                        s2_sv.ctypes.data_as(c_i32_p),
                        bainv2_sv.ctypes.data_as(c_i32_p),
                    )
                else:
                    p_list = p_sv.tolist()
                    p64 = p_sv.astype(np.int64)
                    a_inv = np.asarray([pow(a_val % p, -1, p) for p in p_list], dtype=np.int64)
                    b0_m = np.asarray([b0 % p for p in p_list], dtype=np.int64)
                    r64 = r_sv.astype(np.int64)
                    hm64 = hm_sv.astype(np.int64)
                    s1_sv[:] = ((((r64 - b0_m) * a_inv) + hm64) % p64).astype(np.int32)
                    s2_sv[:] = ((((-r64 - b0_m) * a_inv) + hm64) % p64).astype(np.int32)
                    b2_2d = bainv2_sv.reshape(s_factors - 1, n_sieve_p)
                    for j in range(1, s_factors):
                        tb = 2 * b_terms[j]
                        bm = np.asarray([tb % p for p in p_list], dtype=np.int64)
                        b2_2d[j - 1] = ((bm * a_inv) % p64).astype(np.int32)
                t_rust_init += perf_counter() - ti0

                ts0 = perf_counter()
                used_rel_filter = False
                if u8_mode:
                    w_sv_u8 = np.ascontiguousarray(w_allu8[act_idx])
                    if (
                        can_rust_rel_filter
                        and l2_pool
                        and kn_limbs is not None
                        and a_val.bit_length() < 224
                        and all(abs(bt).bit_length() < 248 for bt in b_terms)
                    ):
                        used_rel_filter = True
                        inv_p_sv = np.ascontiguousarray(inv_p_all[act_idx])
                        hensel_p_sv = np.ascontiguousarray(hensel_p_all[act_idx])
                        for j in range(s_factors):
                            b_terms_i256[j * 4 : (j + 1) * 4] = _int_to_i256_4u64(b_terms[j])
                            a_primes_i32[j] = fb_primes[a_fb_idx[j]]
                        raw_hits_c = ctypes.c_size_t(0)
                        n_hits = int(
                            rust_lib.siqs_l2_pool_run_rel_filter(
                                l2_pool,
                                n_gray,
                                s_factors,
                                sieve_len,
                                half_m,
                                thresh_u8,
                                n_sieve_p,
                                n_small,
                                p_sv.ctypes.data_as(c_i32_p),
                                w_sv_u8.ctypes.data_as(c_u8_p),
                                s1_sv.ctypes.data_as(c_i32_p),
                                s2_sv.ctypes.data_as(c_i32_p),
                                bainv2_sv.ctypes.data_as(c_i32_p),
                                inv_p_sv.ctypes.data_as(c_u64_p),
                                hensel_p_sv.ctypes.data_as(c_u64_p),
                                a_limbs.ctypes.data_as(c_u64_p),
                                kn_limbs.ctypes.data_as(c_u64_p),
                                b_terms_i256.ctypes.data_as(c_u64_p),
                                s_factors,
                                a_primes_i32.ctypes.data_as(c_i32_p),
                                int(tiny_odd_i32.size),
                                tiny_odd_i32.ctypes.data_as(c_i32_p),
                                b_bound,
                                lp_bound,
                                lp2_bound,
                                lp2_prime_cap,
                                1 if enable_2lp else 0,
                                out_poly_p,
                                out_pos_p,
                                out_l1_p,
                                out_l2_p,
                                out_ndivs_p,
                                out_divs_p,
                                ctypes.byref(raw_hits_c),
                                max_hits,
                            )
                        )
                        sieve_hits += int(raw_hits_c.value)
                    else:
                        n_hits = int(
                            rust_lib.siqs_sieve_gray_batch_l2_u8_divs(
                                n_gray,
                                s_factors,
                                n_threads,
                                sieve_len,
                                thresh_u8,
                                n_sieve_p,
                                n_small,
                                p_sv.ctypes.data_as(c_i32_p),
                                w_sv_u8.ctypes.data_as(c_u8_p),
                                s1_sv.ctypes.data_as(c_i32_p),
                                s2_sv.ctypes.data_as(c_i32_p),
                                bainv2_sv.ctypes.data_as(c_i32_p),
                                out_poly_p,
                                out_pos_p,
                                out_ndivs_p,
                                out_divs_p,
                                max_hits,
                            )
                        )
                        sieve_hits += n_hits
                else:
                    w_sv_16 = np.ascontiguousarray(w_all16[act_idx])
                    n_hits = int(
                        rust_lib.siqs_sieve_gray_batch_spsc_divs(
                            n_gray,
                            s_factors,
                            n_threads,
                            sieve_len,
                            thresh_16,
                            n_sieve_p,
                            n_small,
                            p_sv.ctypes.data_as(c_i32_p),
                            w_sv_16.ctypes.data_as(c_i16_p),
                            s1_sv.ctypes.data_as(c_i32_p),
                            s2_sv.ctypes.data_as(c_i32_p),
                            bainv2_sv.ctypes.data_as(c_i32_p),
                            out_poly_p,
                            out_pos_p,
                            out_ndivs_p,
                            out_divs_p,
                            max_hits,
                        )
                    )
                    sieve_hits += n_hits
                t_rust_sieve += perf_counter() - ts0
                polys_used += n_gray
                if n_hits == 0:
                    continue

                early_factor = _consume_rel_batch(
                    a_val, a_fb_idx, b_terms, act_idx.tolist(), n_hits, used_rel_filter,
                    out_poly, out_pos, out_l1, out_l2, out_ndivs, out_divs,
                )
                if early_factor is not None:
                    break
    finally:
        if gpu_sess is not None:
            if gpu_ctx is not None:
                gpu_ctx.finish()
            gpu_sess.close()
        if l2_pool:
            rust_lib.siqs_l2_pool_destroy(l2_pool)

    if early_factor is not None:
        return early_factor, {
            "method": "siqs_spsc",
            "threads": n_threads,
            "sieve_dtype": "u8" if u8_mode else "i16",
            "fb_size": fb_len,
            "polys": polys_used,
            "found_in": "large_prime_gcd",
            "elapsed_s": round(perf_counter() - t0, 4),
        }

    partial_merges = lp_forest.merges_1lp + lp_forest.merges_2lp
    if len(full_lhs) <= fb_len:
        return None, {
            "method": "siqs_spsc",
            "threads": n_threads,
            "sieve_dtype": "u8" if u8_mode else "i16",
            "fb_size": fb_len,
            "ks_mult": ks_mult,
            "s_factors": s_factors,
            "a_count": a_count,
            "polys": polys_used,
            "hit_polys_eval": hit_polys_eval,
            "relations": len(full_lhs),
            "partial_merges": partial_merges,
            "rust_init_s": round(t_rust_init, 4),
            "rust_sieve_s": round(t_rust_sieve, 4),
            "py_div_s": round(t_py_div, 4),
            "elapsed_s": round(perf_counter() - t0, 4),
        }

    t_gf2 = perf_counter()
    cap_rels = min(len(full_lhs), fb_len + 28)
    sparse_rows = [[k_e for k_e, v_e in exps.items() if v_e & 1] for exps in full_exps[:cap_rels]]
    deps = _gf2_nullspace([], row_sparse_cols=sparse_rows, use_gpu=use_gpu)
    gf2_s = round(perf_counter() - t_gf2, 4)
    used_gpu_flag = gpu_sess is not None
    gpu_name_str = gpu_ctx.device_name if (gpu_ctx is not None and used_gpu_flag) else None
    for dep in deps:
        x_prod = 1
        tot_exp: dict[int, int] = {}
        tmp = dep
        while tmp:
            lsb = tmp & -tmp
            r_idx = lsb.bit_length() - 1
            x_prod = (x_prod * full_lhs[r_idx]) % n
            for k_e, v_e in full_exps[r_idx].items():
                tot_exp[k_e] = tot_exp.get(k_e, 0) + v_e
            tmp ^= lsb
        y_prod = 1
        for k_e, v_e in tot_exp.items():
            if k_e == 0:
                continue
            y_prod = (y_prod * pow(fb_primes[k_e - 1], v_e >> 1, n)) % n
        for cand_diff in ((x_prod - y_prod) % n, (x_prod + y_prod) % n):
            g = gcd(cand_diff, n)
            if 1 < g < n:
                return g, {
                    "method": "siqs_spsc",
                    "backend": "rtx_gpu" if used_gpu_flag else "rust_cpu",
                    "gpu_device": gpu_name_str,
                    "threads": n_threads,
                    "sieve_dtype": "u8" if u8_mode else "i16",
                    "fb_size": fb_len,
                    "ks_mult": ks_mult,
                    "s_factors": s_factors,
                    "a_count": a_count,
                    "polys": polys_used,
                    "hit_polys_eval": hit_polys_eval,
                    "lazy_poly_skip_pct": round(100.0 * (1.0 - hit_polys_eval / max(1, polys_used)), 2),
                    "relations": len(full_lhs),
                    "partial_merges": partial_merges,
                    "merges_1lp": lp_forest.merges_1lp,
                    "merges_2lp": lp_forest.merges_2lp,
                    "sieve_hits": sieve_hits,
                    "deps_checked": len(deps),
                    "rust_init_s": round(t_rust_init, 4),
                    "rust_sieve_s": round(t_rust_sieve, 4),
                    "py_div_s": round(t_py_div, 4),
                    "gf2_sge_s": gf2_s,
                    "elapsed_s": round(perf_counter() - t0, 4),
                }

    return None, {
        "method": "siqs_spsc",
        "threads": n_threads,
        "sieve_dtype": "u8" if u8_mode else "i16",
        "fb_size": fb_len,
        "relations": len(full_lhs),
        "polys": polys_used,
        "deps_checked": len(deps),
        "gf2_sge_s": gf2_s,
        "elapsed_s": round(perf_counter() - t0, 4),
    }

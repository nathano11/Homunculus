"""Hardened Persistent JSON-Lines CLI for `HomonculusHub` (Zero Static Policy Globals).

Supports both one-shot `--json '<payload>'` and persistent streaming `stdin -> stdout`
JSONL sessions (`python -B -m homonculus.hub_cli`), enforcing strict production guards:
  * Strict `bool != int` rejection on all integer & numeric fields
  * Magnitude-before-conversion guard (refuses > 250-digit factoring or > 1024-bit tower DoS
    BEFORE any float conversion or giant allocation, matching Hardlong weights_v2 discipline!)
  * Exact decimal-string serialization for all integers > 2^53 (zero IEEE-754 rounding loss!)
  * Strict finite-float validation (`math.isfinite`) rejecting NaN/Inf on all skill arrays
  * Zero static uppercase numeric globals (`audit_zero_static_policy` 100% clean)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from typing import Any

import numpy as np

from .unified_hub import HomonculusHub


def _parse_strict_int(val: Any, *, field: str, min_val: int = 0, max_digits: int = 250) -> int:
    """Parse an exact integer from int or base-10 string, rejecting bools and oversized integers."""
    if isinstance(val, bool):
        raise ValueError(f"{field}: bool is not a valid integer")
    if isinstance(val, int):
        if val < min_val:
            raise ValueError(f"{field}: integer must be >= {min_val}")
        # Magnitude-before-string-conversion check via bit_length (3.3219 bits/digit!)
        if val.bit_length() > int(max_digits * 3.322) + 4:
            raise ValueError(f"{field}: integer exceeds {max_digits}-digit magnitude limit")
        return val
    if isinstance(val, str):
        s = val.strip()
        if not s:
            raise ValueError(f"{field}: empty integer string")
        sign_neg = s.startswith("-")
        digits = s[1:] if (sign_neg or s.startswith("+")) else s
        if not digits.isdigit():
            raise ValueError(f"{field}: invalid base-10 integer string")
        if len(digits) > max_digits:
            raise ValueError(f"{field}: integer exceeds {max_digits}-digit magnitude limit")
        num = -int(digits) if sign_neg else int(digits)
        if num < min_val:
            raise ValueError(f"{field}: integer must be >= {min_val}")
        return num
    raise ValueError(f"{field}: expected exact int or decimal string")


def _parse_strict_float(val: Any, *, field: str, min_val: float | None = None, max_val: float | None = None) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{field}: expected finite number (not bool)")
    if isinstance(val, int) and val.bit_length() > 1000:
        raise ValueError(f"{field}: integer magnitude overflows float range")
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"{field}: non-finite float rejected")
    if min_val is not None and f < min_val:
        raise ValueError(f"{field}: value {f} < {min_val}")
    if max_val is not None and f > max_val:
        raise ValueError(f"{field}: value {f} > {max_val}")
    return f


def _parse_matrix(val: Any, *, field: str) -> np.ndarray:
    if not isinstance(val, list) or len(val) == 0:
        raise ValueError(f"{field}: expected non-empty 2D list of finite numbers")
    rows: list[list[float]] = []
    width: int | None = None
    for r_idx, row in enumerate(val):
        if not isinstance(row, list) or len(row) == 0:
            raise ValueError(f"{field}[{r_idx}]: expected non-empty list")
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise ValueError(f"{field}[{r_idx}]: ragged matrix row length")
        rows.append([_parse_strict_float(v, field=f"{field}[{r_idx}][{c_idx}]") for c_idx, v in enumerate(row)])
    return np.asarray(rows, dtype=np.float64)


def _encode_safe_int(val: int) -> int | str:
    return str(val) if val.bit_length() > 53 else val


class HomonculusHubCLI:
    """Stateful JSON-Lines request dispatcher wrapping `HomonculusHub`."""

    def __init__(self, *, seed: int = 0) -> None:
        self.meta: dict[str, Any] = {
            "max_factor_digits": 250,
            "max_tower_bits": 256,
            "max_budget_s": 60.0,
            "requests_handled": 0,
            "requests_rejected": 0,
        }
        self.hub = HomonculusHub(seed=seed)

    def handle_request(self, req: Any) -> dict[str, Any]:
        self.meta["requests_handled"] += 1
        try:
            if not isinstance(req, dict):
                raise ValueError("request must be a JSON object")
            op = req.get("op")
            if not isinstance(op, str):
                raise ValueError("missing string 'op' field")

            max_dig = int(self.meta["max_factor_digits"])
            max_tb = int(self.meta["max_tower_bits"])
            max_b = float(self.meta["max_budget_s"])

            if op == "factor":
                n = _parse_strict_int(req.get("n"), field="n", min_val=2, max_digits=max_dig)
                budget = _parse_strict_float(req.get("budget_s", 15.0), field="budget_s", min_val=0.05, max_val=max_b)
                res = self.hub.factor(n, time_budget_s=budget)
                return {
                    "ok": True,
                    "op": op,
                    "n": _encode_safe_int(n),
                    "bits": res["bits"],
                    "complete": res["complete"],
                    "factors": [_encode_safe_int(f) for f in res["factors"]],
                    "residuals": [_encode_safe_int(r) for r in res["residuals"]],
                    "stages_used": res["stages_used"],
                    "elapsed_ms": res["elapsed_ms"],
                }

            if op == "route_factor":
                n = _parse_strict_int(req.get("n"), field="n", min_val=2, max_digits=max_dig)
                budget = _parse_strict_float(req.get("budget_s", 15.0), field="budget_s", min_val=0.05, max_val=max_b)
                res = self.hub.route_factor(n, time_budget_s=budget)
                return {
                    "ok": True,
                    "op": op,
                    "n": _encode_safe_int(n),
                    "bits": res["bits"],
                    "complete": res["complete"],
                    "factors": [_encode_safe_int(f) for f in res["factors"]],
                    "residuals": [_encode_safe_int(r) for r in res["residuals"]],
                    "predicted_arm": res.get("predicted_arm"),
                    "router_hit": res.get("router_hit"),
                    "stages_used": res["stages_used"],
                    "elapsed_ms": res["elapsed_ms"],
                }

            if op == "small_factor":
                n = _parse_strict_int(req.get("n"), field="n", min_val=2, max_digits=7)
                if n > 1000000:
                    raise ValueError("small_factor supports n <= 1000000")
                res = self.hub.find_small_factor(n)
                return {"ok": True, "op": op, "result": res}

            if op == "invert_tower":
                n_bits = _parse_strict_int(req.get("n"), field="n", min_val=1, max_digits=4)
                if n_bits > max_tb:
                    raise ValueError(f"n exceeds max_tower_bits={max_tb}")
                target_sum = _parse_strict_int(req.get("target_sum"), field="target_sum", min_val=0, max_digits=max_dig)
                raw_obs = req.get("observations")
                if not isinstance(raw_obs, list):
                    raise ValueError("observations must be a list of [j, e] pairs")
                obs: list[tuple[int, int]] = []
                for idx, pair in enumerate(raw_obs):
                    if not isinstance(pair, list) or len(pair) != 2:
                        raise ValueError(f"observations[{idx}] must be [j, e]")
                    j_val = _parse_strict_int(pair[0], field=f"observations[{idx}][0]", min_val=0, max_digits=max_dig)
                    e_val = _parse_strict_int(pair[1], field=f"observations[{idx}][1]", min_val=0, max_digits=1)
                    if e_val not in (0, 1):
                        raise ValueError(f"observations[{idx}][1] must be 0 or 1")
                    obs.append((j_val, e_val))
                max_sol = req.get("max_solutions")
                ms_int = _parse_strict_int(max_sol, field="max_solutions", min_val=1, max_digits=6) if max_sol is not None else None
                res = self.hub.invert_tower(n_bits, target_sum, obs, max_solutions=ms_int)
                return {
                    "ok": True,
                    "op": op,
                    "complete": res["complete"],
                    "nodes": res["nodes"],
                    "preproc_forced_bits": res["preproc_forced_bits"],
                    "solutions": [[_encode_safe_int(u), _encode_safe_int(v)] for u, v in res["solutions"]],
                }

            if op == "learn_skill":
                name = req.get("name")
                if not isinstance(name, str) or not name.strip():
                    raise ValueError("name must be a non-empty string")
                x = _parse_matrix(req.get("x"), field="x")
                y = _parse_matrix(req.get("y"), field="y")
                if x.shape[0] != y.shape[0]:
                    raise ValueError("x and y must have identical row count")
                sweeps = _parse_strict_int(req.get("sweeps", 12), field="sweeps", min_val=1, max_digits=3)
                q4 = bool(req.get("quantize_4bit", False))
                rec = self.hub.learn_neural_skill(name, x, y, sweeps=sweeps, quantize_1byte=True, quantize_4bit=q4)
                return {
                    "ok": True,
                    "op": op,
                    "name": name,
                    "train_mse_f64": round(rec["train_mse_f64"], 8),
                    "train_mse_int8": round(rec["train_mse_int8"], 8) if rec["train_mse_int8"] is not None else None,
                    "train_mse_int4": round(rec["train_mse_int4"], 8) if rec["train_mse_int4"] is not None else None,
                    "weight_bytes_int8": rec["weights_int8"]["weight_bytes_int8"] if rec["weights_int8"] else None,
                    "weight_bytes_int4": rec["weights_int4"]["weight_bytes_int4"] if rec["weights_int4"] else None,
                }

            if op == "predict_skill":
                name = req.get("name")
                if not isinstance(name, str) or name not in self.hub.skills:
                    raise ValueError(f"unknown skill: {name!r}")
                x = _parse_matrix(req.get("x"), field="x")
                prec = req.get("precision", "int8")
                if prec not in ("float64", "int8", "int4"):
                    raise ValueError("precision must be 'float64', 'int8', or 'int4'")
                pred = self.hub.predict_skill(name, x, precision=prec)
                return {"ok": True, "op": op, "name": name, "precision": prec, "predictions": pred.tolist()}

            if op == "factor_and_prove":
                n = _parse_strict_int(req.get("n"), field="n", min_val=2, max_digits=max_dig)
                budget = _parse_strict_float(req.get("budget_s", 15.0), field="budget_s", min_val=0.05, max_val=max_b)
                res = self.hub.factor_and_prove(n, time_budget_s=budget)
                return {
                    "ok": True,
                    "op": op,
                    "n": _encode_safe_int(n),
                    "bits": res["bits"],
                    "complete": res["complete"],
                    "all_factors_ecpp_proven": res["all_factors_ecpp_proven"],
                    "factors": [_encode_safe_int(f) for f in res["factors"]],
                    "residuals": [_encode_safe_int(r) for r in res["residuals"]],
                    "certificate_steps": [len(c.get("steps", [])) for c in res["primality_certificates"]],
                    "stages_used": res["stages_used"],
                    "total_elapsed_ms": res["total_elapsed_ms"],
                }

            if op == "mersenne_certificate":
                exponent = _parse_strict_int(req.get("exponent"), field="exponent", min_val=2, max_digits=8)
                if exponent > 1500000:
                    raise ValueError("exponent exceeds the supported 1500000 bound")
                include_n = bool(req.get("include_n", False))
                if include_n and exponent > 30000:
                    raise ValueError("include_n is bounded to exponent <= 30000; use the summary fields above that")
                cert = self.hub.mersenne_certificate(exponent)
                out = {
                    "ok": True,
                    "op": op,
                    "exponent": exponent,
                    "bits": cert.get("bits"),
                    "digits": cert.get("digits"),
                    "proven": cert["proven"],
                    "certificate_verified": cert["certificate_verified"],
                    "method": cert.get("method"),
                    "step_count": len(cert.get("steps", [])),
                    "chain": [s.get("step_type") for s in cert.get("steps", [])],
                    "elapsed_ms": cert["elapsed_ms"],
                }
                if include_n:
                    out["certificate"] = cert
                return out

            if op == "frontier_factor":
                n = _parse_strict_int(req.get("n"), field="n", min_val=2, max_digits=104)
                if n.bit_length() > 340:
                    raise ValueError("frontier_factor supports at most 340 bits")
                budget = _parse_strict_float(req.get("budget_s", 300.0), field="budget_s", min_val=1.0, max_val=1800.0)
                res = self.hub.factor(n, time_budget_s=budget)
                return {
                    "ok": True,
                    "op": op,
                    "n": _encode_safe_int(n),
                    "bits": res["bits"],
                    "complete": res["complete"],
                    "factors": [_encode_safe_int(f) for f in res["factors"]],
                    "residuals": [_encode_safe_int(r) for r in res["residuals"]],
                    "stages_used": res["stages_used"],
                    "elapsed_ms": res["elapsed_ms"],
                }

            if op == "engine_report":
                return {"ok": True, "op": op, "report": self.hub.engine_report()}

            if op == "frontier_prove":
                n = _parse_strict_int(req.get("n"), field="n", min_val=2, max_digits=400)
                budget = _parse_strict_float(req.get("budget_s", 60.0), field="budget_s", min_val=1.0, max_val=300.0)
                cert = self.hub.prove_prime(n, time_budget_s=budget)
                return {
                    "ok": True,
                    "op": op,
                    "n": _encode_safe_int(n),
                    "bits": n.bit_length(),
                    "proven": bool(cert["proven"]),
                    "certificate_verified": bool(cert["certificate_verified"]),
                    "method": cert.get("method"),
                    "path": cert.get("path"),
                    "steps": len(cert.get("steps") or []),
                    "chain": [s.get("d", s.get("step_type")) for s in (cert.get("steps") or [])],
                    "elapsed_ms": cert.get("elapsed_ms"),
                }

            if op == "prove_prime":
                n = _parse_strict_int(req.get("n"), field="n", min_val=2, max_digits=max_dig)
                budget = _parse_strict_float(req.get("budget_s", 10.0), field="budget_s", min_val=0.05, max_val=max_b)
                cert = self.hub.prove_prime(n, time_budget_s=budget)
                return {
                    "ok": True,
                    "op": op,
                    "n": _encode_safe_int(n),
                    "proven": cert["proven"],
                    "certificate_verified": cert["certificate_verified"],
                    "method": cert["method"],
                    "step_count": len(cert.get("steps", [])),
                    "discriminants": [s.get("d", s.get("step_type")) for s in cert.get("steps", [])],
                    "elapsed_ms": cert["elapsed_ms"],
                }

            if op == "coppersmith_factor":
                n = _parse_strict_int(req.get("n"), field="n", min_val=4, max_digits=max_dig)
                p_tilde = _parse_strict_int(req.get("p_tilde"), field="p_tilde", min_val=2, max_digits=max_dig)
                xb_raw = req.get("x_bound")
                xb = _parse_strict_int(xb_raw, field="x_bound", min_val=2, max_digits=max_dig) if xb_raw is not None else None
                res = self.hub.coppersmith_factor(n, p_tilde, x_bound=xb)
                return {
                    "ok": True,
                    "op": op,
                    "found": res["found"],
                    "p": _encode_safe_int(res["p"]) if res["found"] else None,
                    "q": _encode_safe_int(res["q"]) if res["found"] else None,
                    "offset_x0": _encode_safe_int(res["offset_x0"]) if res["found"] else None,
                    "elapsed_ms": res["elapsed_ms"],
                }

            if op == "dyadic_cube":
                n = _parse_strict_int(req.get("n"), field="n", min_val=2, max_digits=max_dig)
                rot = _parse_strict_int(req.get("rotation", 0), field="rotation", min_val=0, max_digits=2)
                geo = self.hub.dyadic_cube(n, rotation=rot)
                return {
                    "ok": True,
                    "op": op,
                    "n": geo["n"],
                    "rotation_id": geo["rotation_id"],
                    "survivor_count_mod8": geo["survivor_count_mod8"],
                    "diagonal_distinct_positions": geo["diagonal_distinct_positions"],
                    "tetrahedra_count": geo["tetrahedra_count"],
                    "native_wheel_cycle_length": geo["native_wheel_cycle_length"],
                    "tower_applicable": geo["tower_angle_sum_slice"]["applicable"],
                    "packed_lcm_64_96_survival": geo["packed_lcm_64_96"]["survival_fraction"],
                }

            if op == "entropic_learn_skill":
                name = req.get("name")
                if not isinstance(name, str) or not name.strip():
                    raise ValueError("name must be a non-empty string")
                x = _parse_matrix(req.get("x"), field="x")
                y = _parse_matrix(req.get("y"), field="y")
                if x.shape[0] != y.shape[0]:
                    raise ValueError("x and y must have identical row count")
                sweeps = _parse_strict_int(req.get("sweeps", 10), field="sweeps", min_val=1, max_digits=3)
                rec = self.hub.entropic_learn_skill_4bit(name, x, y, sweeps=sweeps)
                return {
                    "ok": True,
                    "op": op,
                    "name": name,
                    "train_mse_f64": round(rec["train_mse_f64"], 8),
                    "train_mse_int4": round(rec["train_mse_int4"], 8),
                    "norm_dissolution_ratio": rec["norm_dissolution_ratio"],
                    "weight_bytes_int4": rec["weights_int4"]["weight_bytes_int4"],
                }

            if op == "gnfs_factor":
                n = _parse_strict_int(req.get("n"), field="n", min_val=4, max_digits=20)
                deg = _parse_strict_int(req.get("degree", 3), field="degree", min_val=2, max_digits=1)
                res = self.hub.gnfs_factor(n, degree=deg)
                return {
                    "ok": True,
                    "op": op,
                    "n": _encode_safe_int(n),
                    "found": res["found"],
                    "factor": _encode_safe_int(res["factor"]) if res.get("found") else None,
                    "cofactor": _encode_safe_int(res["cofactor"]) if res.get("found") else None,
                    "verified": res.get("verified", False),
                    "relations": res.get("relations", 0),
                    "elapsed_ms": res["elapsed_ms"],
                }

            if op == "shor_factor":
                n = _parse_strict_int(req.get("n"), field="n", min_val=5, max_digits=12)
                a_raw = req.get("a")
                a_val = _parse_strict_int(a_raw, field="a", min_val=2, max_digits=12) if a_raw is not None else None
                res = self.hub.shor_order_factor(n, a=a_val)
                return {
                    "ok": True,
                    "op": op,
                    "n": _encode_safe_int(n),
                    "solved": res["solved"],
                    "verified": res["verified"],
                    "a": res.get("a"),
                    "period": res.get("period"),
                    "cf_exact_match": res.get("cf_exact_match"),
                    "factors": [_encode_safe_int(f) for f in res.get("factors", [])],
                    "resource_estimate": res["resource_estimate"],
                }

            if op == "solve_pattern":
                raw_tr = req.get("training")
                raw_va = req.get("validation")
                raw_px = req.get("predict_x")
                if not isinstance(raw_tr, list) or not isinstance(raw_va, list) or not isinstance(raw_px, list):
                    raise ValueError("training, validation, and predict_x must be lists")
                tr = [(_parse_strict_int(p[0], field="tx", min_val=-10000, max_digits=6), _parse_strict_int(p[1], field="ty", min_val=-10**9, max_digits=12)) for p in raw_tr]
                va = [(_parse_strict_int(p[0], field="vx", min_val=-10000, max_digits=6), _parse_strict_int(p[1], field="vy", min_val=-10**9, max_digits=12)) for p in raw_va]
                px = [_parse_strict_int(x, field="px", min_val=-10000, max_digits=6) for x in raw_px]
                deg = _parse_strict_int(req.get("max_degree", 3), field="max_degree", min_val=0, max_digits=1)
                res = self.hub.solve_pattern(tr, va, px, max_degree=deg)
                return {"ok": True, "op": op, **res}

            if op == "batched_ecm":
                mod = _parse_strict_int(req.get("mod"), field="mod", min_val=3, max_digits=10)
                a_p = _parse_strict_int(req.get("a", 4), field="a", min_val=1, max_digits=10)
                b1 = _parse_strict_int(req.get("b1", 256), field="b1", min_val=2, max_digits=4)
                raw_seeds = req.get("seeds")
                if not isinstance(raw_seeds, list) or not 1 <= len(raw_seeds) <= 256:
                    raise ValueError("seeds must be a list of 1..256 integers")
                seeds = [_parse_strict_int(s, field="seed", min_val=1, max_digits=10) for s in raw_seeds]
                res = self.hub.batched_ecm(mod, a_p, b1, seeds)
                return {
                    "ok": True,
                    "op": op,
                    "device": res["device"],
                    "curves": res["curves"],
                    "bit_identical_to_ref": res["bit_identical_to_ref"],
                    "factors_found": res["factors_found"],
                    "elapsed_ms": res["elapsed_ms"],
                }

            if op == "calibrate":
                raw_pairs = req.get("pairs")
                if not isinstance(raw_pairs, list) or not raw_pairs:
                    raise ValueError("pairs must be a non-empty list of [confidence, outcome]")
                pairs = [
                    (
                        _parse_strict_float(p[0], field="conf", min_val=0.0, max_val=1.0),
                        _parse_strict_int(p[1], field="outcome", min_val=0, max_digits=1),
                    )
                    for p in raw_pairs
                ]
                res = self.hub.calibrate_confidence(pairs)
                return {"ok": True, "op": op, **res}

            if op == "inspect":
                return {
                    "ok": True,
                    "op": op,
                    "cli_meta": dict(self.meta),
                    "hub_meta": {k: v for k, v in self.hub.meta.items()},
                    "factor_stage_wins": dict(self.hub.factor_portfolio.meta["stage_wins"]),
                    "skills": {
                        k: {
                            "weight_bytes_int8": v["weights_int8"]["weight_bytes_int8"] if v["weights_int8"] else None,
                            "weight_bytes_int4": v["weights_int4"]["weight_bytes_int4"] if v["weights_int4"] else None,
                        }
                        for k, v in self.hub.skills.items()
                    },
                }

            if op == "self_test":
                f_res = self.hub.factor(1000000007 * 1000000009, time_budget_s=5.0)
                s_res = self.hub.find_small_factor(999983)
                # Valid observations for (u=2, v=7, S=9): E[1]=0, E[2]=0, E[4]=1, E[8]=1
                t_res = self.hub.invert_tower(4, 9, [(1, 0), (2, 0), (4, 1), (8, 1)])
                return {
                    "ok": True,
                    "op": op,
                    "factor_ok": f_res["complete"] and f_res["factors"] == [1000000007, 1000000009],
                    "small_ok": s_res["status"] == "prime",
                    "tower_ok": t_res["complete"] and (2, 7) in t_res["solutions"],
                }

            raise ValueError(f"unsupported op: {op!r}")
        except Exception as exc:
            self.meta["requests_rejected"] += 1
            return {"ok": False, "error": str(exc)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="HomonculusHub Hardened JSONL CLI")
    parser.add_argument("--json", dest="single_json", type=str, default=None, help="Execute one JSON request")
    parser.add_argument("--seed", type=int, default=0, help="Deterministic hub seed")
    args = parser.parse_args(argv)

    cli = HomonculusHubCLI(seed=args.seed)
    if args.single_json is not None:
        try:
            payload = json.loads(args.single_json)
        except json.JSONDecodeError as exc:
            print(json.dumps({"ok": False, "error": f"invalid JSON: {exc}"}))
            return 2
        resp = cli.handle_request(payload)
        print(json.dumps(resp))
        return 0 if resp.get("ok") else 2

    any_err = False
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            print(json.dumps({"ok": False, "error": f"invalid JSON: {exc}"}), flush=True)
            any_err = True
            continue
        resp = cli.handle_request(payload)
        if not resp.get("ok"):
            any_err = True
        print(json.dumps(resp), flush=True)
    return 2 if any_err else 0


if __name__ == "__main__":
    raise SystemExit(main())

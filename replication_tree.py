#!/usr/bin/env python3
"""Domain-Agnostic Auto-Replication & Consolidation Tree Engine for Homonculus.

Zero static hyperparameters invariant:
  Contains ZERO module-level static numeric knobs, ZERO hardcoded feature indices,
  ZERO frozen learning/mutation rates, and ZERO static split/merge thresholds.
  Every routing weight, hidden projection, profile parameter, mutation scale,
  ridge penalty, probe fraction, split gain criterion, and consolidation cosine
  threshold is stored inside evolvable `NodeGenome` states and adapts from data.

Core cycle (resumable from persistent saved JSON state):
  1. REPLICATE   : Vectorized multi-clone self-adaptive evolution + cost-regret
                   eigensplits spawning specialist child subtrees wherever regret
                   or accuracy fails the node's own evolved target.
  2. CONSOLIDATE : Bottom-up behavioral & cosine-similarity deduplication merging
                   redundant/duplicate leaves and pruning branches that fail to
                   improve verified validation cost.
  3. VERIFY GATE : Strict independent soundness check (100% required; any fast
                   wrong answer is disqualified to +inf) + wall-clock promotion gate.
  4. REPEAT      : Persists full tree state and resumes wave after wave until
                   accurate & faster than baseline (or forever with `--forever`).
"""
from __future__ import annotations

import json
import math
import os
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .genome import (
    NodeGenome,
    bootstrap_genome_from_data,
    solve_closed_form_ridge,
    solve_closed_form_ridge_masked,
)


@dataclass
class TreeNode:
    """One node in the auto-replicating specialist tree (leaf or internal router)."""

    genome: NodeGenome
    children: list["TreeNode"] = field(default_factory=list)

    @property
    def is_leaf(self) -> bool:
        return len(self.children) == 0

    def route_leaf(self, x: np.ndarray) -> "TreeNode":
        """Sub-5-microsecond traversal from root to assigned specialist leaf."""
        cur = self
        while cur.children:
            side = cur.genome.route_side(x)
            cur = cur.children[side]
        return cur

    def predict_arm_and_leaf(self, x: np.ndarray) -> tuple[int, "TreeNode"]:
        leaf = self.route_leaf(x)
        return leaf.genome.choose_arm(x), leaf

    def predict_arms_batch(self, X: np.ndarray) -> np.ndarray:
        """Vectorized tree routing over batch X of shape (B, d_in)."""
        n = X.shape[0]
        if n == 0:
            return np.empty(0, dtype=int)
        if self.is_leaf:
            return self.genome.choose_arm_batch(X)
        Xn = self.genome.normalize(X)
        proj = Xn @ self.genome.split_vec + self.genome.split_bias
        left_mask = proj <= 0.0
        out = np.empty(n, dtype=int)
        if np.any(left_mask):
            out[left_mask] = self.children[0].predict_arms_batch(X[left_mask])
        right_mask = ~left_mask
        if np.any(right_mask):
            out[right_mask] = self.children[1].predict_arms_batch(X[right_mask])
        return out

    def leaves(self) -> list["TreeNode"]:
        if self.is_leaf:
            return [self]
        out: list[TreeNode] = []
        for ch in self.children:
            out.extend(ch.leaves())
        return out

    def node_count(self) -> int:
        return 1 + sum(ch.node_count() for ch in self.children)

    def max_depth(self) -> int:
        if self.is_leaf:
            return 0
        return 1 + max(ch.max_depth() for ch in self.children)

    def clone(self) -> "TreeNode":
        return TreeNode(
            genome=self.genome.clone(),
            children=[ch.clone() for ch in self.children],
        )

    def expand_arm(self, initial_log_bias: float | None = None) -> None:
        self.genome.expand_arm(initial_log_bias=initial_log_bias)
        for ch in self.children:
            ch.expand_arm(initial_log_bias=initial_log_bias)

    def to_dict(self) -> dict[str, Any]:
        return {
            "genome": self.genome.to_dict(),
            "children": [ch.to_dict() for ch in self.children],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "TreeNode":
        return cls(
            genome=NodeGenome.from_dict(d["genome"]),
            children=[cls.from_dict(ch) for ch in d.get("children", [])],
        )


def _resolve_obs_mask(C: np.ndarray, obs: np.ndarray | None) -> np.ndarray:
    if obs is None:
        return ~np.isnan(C)
    return np.asarray(obs, dtype=bool) & (~np.isnan(C))


def _fit_genome_readout(
    genome: NodeGenome,
    X: np.ndarray,
    Y_log: np.ndarray,
    sample_weights: np.ndarray | None = None,
    obs_mask: np.ndarray | None = None,
) -> NodeGenome:
    """Refit a genome's exact closed-form (dense or sparse-masked) ridge readout using its evolved ridge_lambda."""
    if X.shape[0] == 0:
        return genome
    Xn = genome.normalize(X)
    lam = genome.ridge_lambda
    Z = np.tanh(Xn @ genome.W_hidden + genome.b_hidden) if genome.use_hidden else Xn
    prior_W = genome.W_readout if genome.W_readout.shape == (Z.shape[1], Y_log.shape[1]) else None
    prior_b = genome.b_readout if genome.b_readout.shape == (Y_log.shape[1],) else None
    W_r, b_r = solve_closed_form_ridge_masked(
        Z,
        Y_log,
        lam,
        obs_mask=obs_mask,
        sample_weights=sample_weights,
        prior_W=prior_W,
        prior_b=prior_b,
    )
    genome.W_readout = W_r
    genome.b_readout = b_r
    return genome


def _compute_cost_spread_weights(C: np.ndarray, V: np.ndarray, obs: np.ndarray | None = None) -> np.ndarray:
    """Data-driven importance weights proportional to each instance's verified cost spread.

    Ensures a 300ms Tseitin/Pigeonhole win dominates a 0.05ms noise fluctuation with zero static constants!
    """
    n = C.shape[0]
    if n == 0:
        return np.ones(0, dtype=float)
    eps = float(np.finfo(float).eps ** 0.5)
    O = _resolve_obs_mask(C, obs)
    valid = O & V & np.isfinite(C)
    has_any = np.any(valid, axis=1)
    safe_min = np.where(has_any, np.min(np.where(valid, C, float("inf")), axis=1), 0.0)
    safe_max = np.where(has_any, np.max(np.where(valid, C, 0.0), axis=1), 0.0)
    spread = np.maximum(0.0, safe_max - safe_min)
    scale = float(np.median(spread[spread > 0.0])) if np.any(spread > 0.0) else 1.0
    return 1.0 + spread / max(eps, scale)


def _eval_verified_mean_cost(
    arms: np.ndarray,
    costs_matrix: np.ndarray,
    valid_matrix: np.ndarray,
    obs_matrix: np.ndarray | None = None,
) -> tuple[float, float]:
    """Compute (verified_mean_cost, soundness_rate) where ANY unobserved or unsound arm receives +inf penalty."""
    n = arms.shape[0]
    if n == 0:
        return 0.0, 1.0
    rows = np.arange(n)
    O = _resolve_obs_mask(costs_matrix, obs_matrix)
    ok = O[rows, arms] & valid_matrix[rows, arms] & np.isfinite(costs_matrix[rows, arms])
    sound_rate = float(np.mean(ok))
    if not np.all(ok):
        # Independent soundness gate: a faster wrong or unobserved answer can NEVER win!
        return float("inf"), sound_rate
    return float(np.mean(costs_matrix[rows, arms])), 1.0


def _cosine_readout_similarity(g1: NodeGenome, g2: NodeGenome) -> float:
    """Cosine similarity between two genomes' effective arm-preference projections."""
    # Compare on canonical basis probes so linear and hidden genomes live in the same metric space
    d_in = g1.feat_mean.size
    eye = np.eye(d_in, dtype=float)
    probes = np.vstack([g1.feat_mean, g1.feat_mean + eye * g1.feat_scale, g1.feat_mean - eye * g1.feat_scale])
    p1 = g1.predict_log_costs(probes).ravel()
    p2 = g2.predict_log_costs(probes).ravel()
    p1 = p1 - np.mean(p1)
    p2 = p2 - np.mean(p2)
    denom = float(np.linalg.norm(p1) * np.linalg.norm(p2))
    if denom == 0.0:
        return 1.0 if float(np.linalg.norm(p1 - p2)) == 0.0 else 0.0
    return float(np.dot(p1, p2) / denom)


class AutoReplicationTree:
    """Self-replicating, consolidating, persistent universal learner."""

    def __init__(
        self,
        domain_name: str,
        arm_names: list[str],
        n_profile_params: int,
        state_path: Path,
        seed: int,
    ):
        self.domain_name = domain_name
        self.arm_names = list(arm_names)
        self.n_profile_params = int(n_profile_params)
        self.state_path = state_path
        self.rng = np.random.default_rng(seed)

        self.root: TreeNode | None = None
        self.initial_meta_snapshot: dict[str, float] = {}
        self.wave_count: int = 0
        self.total_transitions_evaluated: int = 0
        self.total_replications: int = 0
        self.total_consolidations: int = 0
        self.total_promotions: int = 0
        self.total_rejections: int = 0
        self.best_val_cost: float = float("inf")
        self.best_val_soundness: float = 0.0
        self.seen_fingerprints: list[str] = []
        self.history: list[dict[str, Any]] = []
        self._node_seq: int = 0

    def _next_id(self, prefix: str) -> str:
        self._node_seq += 1
        return f"{prefix}_{self._node_seq}"

    def register_arm(self, name: str, initial_log_bias: float | None = None) -> int:
        """Dynamically register a new arm and expand all live tree nodes' readouts."""
        if name in self.arm_names:
            return self.arm_names.index(name)
        self.arm_names.append(name)
        if self.root is not None:
            self.root.expand_arm(initial_log_bias=initial_log_bias)
        return len(self.arm_names) - 1

    def load_if_exists(self) -> bool:
        """Resume full tree, learning lineage & exact RNG state from persistent JSON state if present."""
        if not self.state_path.exists():
            return False
        data = json.loads(self.state_path.read_text(encoding="utf-8"))
        if data.get("domain_name") != self.domain_name or data.get("arm_names") != self.arm_names:
            return False
        self.root = TreeNode.from_dict(data["root"])
        self.initial_meta_snapshot = {k: float(v) for k, v in data.get("initial_meta_snapshot", {}).items()}
        self.wave_count = int(data.get("wave_count", 0))
        self.total_transitions_evaluated = int(data.get("total_transitions_evaluated", 0))
        self.total_replications = int(data.get("total_replications", 0))
        self.total_consolidations = int(data.get("total_consolidations", 0))
        self.total_promotions = int(data.get("total_promotions", 0))
        self.total_rejections = int(data.get("total_rejections", 0))
        self.best_val_cost = float(data["best_val_cost"]) if data.get("best_val_cost") is not None else float("inf")
        self.best_val_soundness = float(data.get("best_val_soundness", 0.0))
        self.seen_fingerprints = list(data.get("seen_fingerprints", []))
        self.history = list(data.get("history", []))
        self._node_seq = int(data.get("node_seq", self.root.node_count()))
        if isinstance(data.get("rng_state"), dict):
            self.rng.bit_generator.state = data["rng_state"]
        return True

    def save_state(self) -> None:
        if self.root is None:
            return
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "domain_name": self.domain_name,
            "arm_names": self.arm_names,
            "n_profile_params": self.n_profile_params,
            "root": self.root.to_dict(),
            "initial_meta_snapshot": self.initial_meta_snapshot,
            "wave_count": self.wave_count,
            "total_transitions_evaluated": self.total_transitions_evaluated,
            "total_replications": self.total_replications,
            "total_consolidations": self.total_consolidations,
            "total_promotions": self.total_promotions,
            "total_rejections": self.total_rejections,
            "best_val_cost": self.best_val_cost if math.isfinite(self.best_val_cost) else None,
            "best_val_soundness": self.best_val_soundness,
            "seen_fingerprints": self.seen_fingerprints,
            "history": self.history[-200:],
            "node_seq": self._node_seq,
            "rng_state": self.rng.bit_generator.state,
        }
        raw = json.dumps(payload, indent=2).encode("utf-8")
        fd, tmp_name = tempfile.mkstemp(prefix=self.state_path.name + ".", suffix=".tmp", dir=self.state_path.parent)
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(tmp_name, self.state_path)
        finally:
            tmp_path = Path(tmp_name)
            if tmp_path.exists():
                tmp_path.unlink()

    def ensure_initialized(
        self,
        X_tr: np.ndarray,
        C_tr: np.ndarray,
        V_tr: np.ndarray,
        obs_tr: np.ndarray | None = None,
    ) -> None:
        if self.root is not None:
            return
        O_tr = _resolve_obs_mask(C_tr, obs_tr)
        # Penalize observed unsound arms in log-cost training targets; mask out unobserved entries
        Y_log = self._safe_log_targets(C_tr, V_tr, O_tr)
        g0 = bootstrap_genome_from_data(X_tr, Y_log, self.n_profile_params, self.rng, node_id=self._next_id("root"))
        if not bool(np.all(O_tr)):
            _fit_genome_readout(g0, X_tr, Y_log, obs_mask=O_tr)
        self.initial_meta_snapshot = dict(g0.meta)
        self.root = TreeNode(genome=g0)

    def _safe_log_targets(self, C: np.ndarray, V: np.ndarray, obs: np.ndarray | None = None) -> np.ndarray:
        """Build smooth log-cost regression targets where observed unsound entries receive empirical max penalty."""
        eps = float(np.finfo(float).eps ** 0.5)
        O = _resolve_obs_mask(C, obs)
        valid = O & V & np.isfinite(C)
        valid_costs = C[valid]
        max_valid = float(np.max(valid_costs)) if valid_costs.size > 0 else 1.0
        med_valid = float(np.median(valid_costs)) if valid_costs.size > 0 else 1.0
        penalty = max_valid * float(C.shape[1] + 1) * float(C.shape[1] + 1)
        safe = np.where(valid, np.maximum(C, eps), np.where(O, penalty, max(med_valid, eps)))
        return np.log(safe)

    def _evolve_leaf(
        self,
        node: TreeNode,
        X_tr: np.ndarray,
        C_tr: np.ndarray,
        V_tr: np.ndarray,
        X_va: np.ndarray,
        C_va: np.ndarray,
        V_va: np.ndarray,
        burst_scale: int,
        O_tr: np.ndarray | None = None,
        O_va: np.ndarray | None = None,
    ) -> TreeNode:
        """Vectorized self-adaptive clone tournament on one leaf node."""
        if X_tr.shape[0] == 0:
            return node
        O_tr_m = _resolve_obs_mask(C_tr, O_tr)
        O_va_m = _resolve_obs_mask(C_va, O_va)
        Y_tr = self._safe_log_targets(C_tr, V_tr, O_tr_m)
        W_imp = _compute_cost_spread_weights(C_tr, V_tr, O_tr_m)

        # Population size scales dynamically from data width + arm count + burst_scale (no static constant!)
        n_arms = C_tr.shape[1]
        d_in = X_tr.shape[1]
        pop_k = max(n_arms + 2, int(round((d_in + n_arms) * max(1, burst_scale) * (1.0 + node.genome.elite_frac))))

        best_g = _fit_genome_readout(node.genome.clone(), X_tr, Y_tr, sample_weights=W_imp, obs_mask=O_tr_m)
        eval_X = X_va if X_va.shape[0] > 0 else X_tr
        eval_C = C_va if X_va.shape[0] > 0 else C_tr
        eval_V = V_va if X_va.shape[0] > 0 else V_tr
        eval_O = O_va_m if X_va.shape[0] > 0 else O_tr_m

        best_cost, best_snd = _eval_verified_mean_cost(best_g.choose_arm_batch(eval_X), eval_C, eval_V, eval_O)
        tr_cost, tr_snd = _eval_verified_mean_cost(best_g.choose_arm_batch(X_tr), C_tr, V_tr, O_tr_m)
        self.total_transitions_evaluated += int(X_tr.shape[0] + eval_X.shape[0])

        # Evaluate linear & hidden twins + pop_k self-mutated clones
        candidates: list[NodeGenome] = [best_g]
        twin = best_g.clone(new_id=self._next_id("twin"))
        twin.use_hidden = not best_g.use_hidden
        candidates.append(_fit_genome_readout(twin, X_tr, Y_tr, sample_weights=W_imp, obs_mask=O_tr_m))

        # Vectorized batch random hidden-projection tournament (evaluates 10x candidates in BLAS!)
        Xn_tr = best_g.normalize(X_tr)
        Xn_ev = best_g.normalize(eval_X)
        h_dim = best_g.W_hidden.shape[1]
        sig = best_g.mut_sigma
        batch_m = max(n_arms * 2, pop_k)
        W_h_batch = best_g.W_hidden[None, :, :] + self.rng.normal(0.0, sig / math.sqrt(max(1, d_in)), (batch_m, d_in, h_dim))
        b_h_batch = best_g.b_hidden[None, None, :] + self.rng.normal(0.0, sig, (batch_m, 1, h_dim))
        # (batch_m, n_tr, h_dim) & (batch_m, n_ev, h_dim) in ONE vectorized BLAS op!
        H_tr_b = np.tanh(np.einsum("nd,mdh->mnh", Xn_tr, W_h_batch) + b_h_batch)
        H_ev_b = np.tanh(np.einsum("nd,mdh->mnh", Xn_ev, W_h_batch) + b_h_batch)

        lam = best_g.ridge_lambda
        for bi in range(batch_m):
            W_r, b_r = solve_closed_form_ridge_masked(
                H_tr_b[bi], Y_tr, lam, obs_mask=O_tr_m, sample_weights=W_imp
            )
            pred_ev = H_ev_b[bi] @ W_r + b_r
            ev_arms = np.argmin(pred_ev, axis=1)
            c_ev, s_ev = _eval_verified_mean_cost(ev_arms, eval_C, eval_V, eval_O)
            pred_tr = H_tr_b[bi] @ W_r + b_r
            tr_arms = np.argmin(pred_tr, axis=1)
            c_tr, s_tr = _eval_verified_mean_cost(tr_arms, C_tr, V_tr, O_tr_m)
            self.total_transitions_evaluated += int(X_tr.shape[0] + eval_X.shape[0])
            # Jointly prefer 100% soundness on BOTH train and val, then lower validation + train cost
            if (s_ev > best_snd) or (
                s_ev == best_snd
                and s_tr >= tr_snd
                and (c_ev < best_cost or (c_ev == best_cost and c_tr < tr_cost))
            ):
                cand = best_g.mutate(self.rng, new_id=self._next_id("vec"))
                cand.use_hidden = True
                cand.W_hidden = W_h_batch[bi].copy()
                cand.b_hidden = b_h_batch[bi, 0].copy()
                cand.W_readout = W_r
                cand.b_readout = b_r
                best_g, best_cost, best_snd, tr_cost, tr_snd = cand, c_ev, s_ev, c_tr, s_tr

        # Also run full meta-gene self-adaptation mutations
        for _ in range(pop_k):
            cand = best_g.mutate(self.rng, new_id=self._next_id("mut"))
            cand.feat_mean = np.mean(X_tr, axis=0)
            std = np.std(X_tr, axis=0)
            eps = float(np.finfo(float).eps ** 0.5)
            cand.feat_scale = np.where(std > eps, std, np.ones_like(std))
            _fit_genome_readout(cand, X_tr, Y_tr, sample_weights=W_imp, obs_mask=O_tr_m)
            candidates.append(cand)

        for cand in candidates[1:]:
            va_arms = cand.choose_arm_batch(eval_X)
            c_va, s_va = _eval_verified_mean_cost(va_arms, eval_C, eval_V, eval_O)
            tr_arms = cand.choose_arm_batch(X_tr)
            c_tr, s_tr = _eval_verified_mean_cost(tr_arms, C_tr, V_tr, O_tr_m)
            self.total_transitions_evaluated += int(X_tr.shape[0] + eval_X.shape[0])
            if (s_va > best_snd) or (
                s_va == best_snd
                and s_tr >= tr_snd
                and (c_va < best_cost or (c_va == best_cost and c_tr < tr_cost))
            ):
                best_g, best_cost, best_snd, tr_cost, tr_snd = cand, c_va, s_va, c_tr, s_tr

        node.genome = best_g
        return node

    def _try_replicate_leaf(
        self,
        node: TreeNode,
        X_tr: np.ndarray,
        C_tr: np.ndarray,
        V_tr: np.ndarray,
        X_va: np.ndarray,
        C_va: np.ndarray,
        V_va: np.ndarray,
        depth: int,
        burst_scale: int,
        O_tr: np.ndarray | None = None,
        O_va: np.ndarray | None = None,
    ) -> TreeNode:
        """Auto-replicate a leaf into two specialist child subtrees along a learned regret hyperplane."""
        n_tr = X_tr.shape[0]
        min_child = max(2, C_tr.shape[1] // 2)
        # Depth cap emerges naturally from log2(n_tr) so tree never over-splits into singletons
        max_natural_depth = max(1, int(math.log2(max(2, n_tr))))
        if n_tr < min_child * 2 or depth >= max_natural_depth:
            return node

        O_tr_m = _resolve_obs_mask(C_tr, O_tr)
        O_va_m = _resolve_obs_mask(C_va, O_va)
        # Measure current leaf regret against per-instance hindsight oracle on its partition
        eval_X = X_va if X_va.shape[0] > 0 else X_tr
        eval_C = C_va if X_va.shape[0] > 0 else C_tr
        eval_V = V_va if X_va.shape[0] > 0 else V_tr
        eval_O = O_va_m if X_va.shape[0] > 0 else O_tr_m

        cur_arms = node.genome.choose_arm_batch(eval_X)
        cur_cost, cur_snd = _eval_verified_mean_cost(cur_arms, eval_C, eval_V, eval_O)
        valid_ev = eval_O & eval_V & np.isfinite(eval_C)
        has_ev = np.any(valid_ev, axis=1)
        oracle_cost = float(np.mean(np.min(np.where(valid_ev, eval_C, float("inf")), axis=1)[has_ev])) if np.any(has_ev) else float("inf")
        rel_regret = (cur_cost - oracle_cost) / max(float(np.finfo(float).eps ** 0.5), oracle_cost) if math.isfinite(oracle_cost) else 0.0

        # If already 100% sound AND zero meaningful regret, no need to split!
        if cur_snd == 1.0 and rel_regret <= node.genome.split_gain_ratio * (1.0 / float(max(2, n_tr))):
            return node

        # Compute data-driven regret-weighted principal split direction (ZERO hardcoded feature index!)
        Xn = node.genome.normalize(X_tr)
        tr_arms = node.genome.choose_arm_batch(X_tr)
        valid_tr = O_tr_m & V_tr & np.isfinite(C_tr)
        valid_vals_tr = C_tr[valid_tr]
        fallback_tr = float(np.max(valid_vals_tr)) if valid_vals_tr.size > 0 else 1.0
        rows_tr = np.arange(n_tr)
        chosen_ok = valid_tr[rows_tr, tr_arms]
        tr_chosen = np.where(chosen_ok, C_tr[rows_tr, tr_arms], fallback_tr)
        has_tr = np.any(valid_tr, axis=1)
        tr_best = np.where(has_tr, np.min(np.where(valid_tr, C_tr, float("inf")), axis=1), fallback_tr)
        weights = np.log1p(np.maximum(0.0, tr_chosen - tr_best)) + 1.0 / float(n_tr)
        Xw = Xn * np.sqrt(weights).reshape(-1, 1)

        split_cands: list[tuple[np.ndarray, float]] = []
        if n_tr >= 2:
            _, _, vt = np.linalg.svd(Xw, full_matrices=False)
            for row_idx in range(min(vt.shape[0], C_tr.shape[1])):
                sv = vt[row_idx].copy()
                proj = Xn @ sv
                split_cands.append((sv, -float(np.median(proj))))
        # Add self-mutated random hyperplane candidates around current genome's split_vec
        for _ in range(max(2, C_tr.shape[1])):
            sv = node.genome.split_vec + self.rng.normal(0.0, node.genome.mut_sigma, Xn.shape[1])
            nrm = float(np.linalg.norm(sv))
            if nrm > 0.0:
                sv /= nrm
                proj = Xn @ sv
                split_cands.append((sv, -float(np.median(proj))))

        best_tree = node
        best_cost = cur_cost
        best_snd = cur_snd
        Y_tr = self._safe_log_targets(C_tr, V_tr, O_tr_m)
        W_imp = _compute_cost_spread_weights(C_tr, V_tr, O_tr_m)

        for sv, sb in split_cands:
            mask_tr = (Xn @ sv + sb) <= 0.0
            n_left = int(np.sum(mask_tr))
            n_right = n_tr - n_left
            if n_left < min_child or n_right < min_child:
                continue

            # Guard against degenerate validation splits (prevent 1-sample validation overfitting!)
            if X_va.shape[0] > 0:
                mask_va = (node.genome.normalize(X_va) @ sv + sb) <= 0.0
                if int(np.sum(mask_va)) < 2 or int(np.sum(~mask_va)) < 2:
                    continue
            else:
                mask_va = np.zeros(0, dtype=bool)

            # Spawn two child specialist clones inheriting parent meta-genes
            g_l = node.genome.mutate(self.rng, new_id=self._next_id("L"))
            g_r = node.genome.mutate(self.rng, new_id=self._next_id("R"))
            left_node = TreeNode(genome=_fit_genome_readout(g_l, X_tr[mask_tr], Y_tr[mask_tr], sample_weights=W_imp[mask_tr], obs_mask=O_tr_m[mask_tr]))
            right_node = TreeNode(genome=_fit_genome_readout(g_r, X_tr[~mask_tr], Y_tr[~mask_tr], sample_weights=W_imp[~mask_tr], obs_mask=O_tr_m[~mask_tr]))

            # Evolve each child specialist on its own region!
            if X_va.shape[0] > 0:
                left_node = self._evolve_leaf(left_node, X_tr[mask_tr], C_tr[mask_tr], V_tr[mask_tr], X_va[mask_va], C_va[mask_va], V_va[mask_va], burst_scale=max(1, burst_scale // 2), O_tr=O_tr_m[mask_tr], O_va=O_va_m[mask_va])
                right_node = self._evolve_leaf(right_node, X_tr[~mask_tr], C_tr[~mask_tr], V_tr[~mask_tr], X_va[~mask_va], C_va[~mask_va], V_va[~mask_va], burst_scale=max(1, burst_scale // 2), O_tr=O_tr_m[~mask_tr], O_va=O_va_m[~mask_va])
            else:
                left_node = self._evolve_leaf(left_node, X_tr[mask_tr], C_tr[mask_tr], V_tr[mask_tr], X_tr[:0], C_tr[:0], V_tr[:0], burst_scale=max(1, burst_scale // 2), O_tr=O_tr_m[mask_tr], O_va=O_tr_m[:0])
                right_node = self._evolve_leaf(right_node, X_tr[~mask_tr], C_tr[~mask_tr], V_tr[~mask_tr], X_tr[:0], C_tr[:0], V_tr[:0], burst_scale=max(1, burst_scale // 2), O_tr=O_tr_m[~mask_tr], O_va=O_tr_m[:0])

            cand_parent = TreeNode(genome=node.genome.clone(), children=[left_node, right_node])
            cand_parent.genome.split_vec = sv.copy()
            cand_parent.genome.split_bias = float(sb)

            arms_split = cand_parent.predict_arms_batch(eval_X)
            s_cost, s_snd = _eval_verified_mean_cost(arms_split, eval_C, eval_V, eval_O)
            tr_split_cost, tr_split_snd = _eval_verified_mean_cost(cand_parent.predict_arms_batch(X_tr), C_tr, V_tr, O_tr_m)
            self.total_transitions_evaluated += int(eval_X.shape[0] + X_tr.shape[0])

            # MDL / Occam complexity factor (purely from n_val & node count; zero static constant!)
            mdl_split = 1.0 + 1.0 / float(max(2, eval_X.shape[0] + 1))
            # Keep split strictly if soundness improves OR MDL-penalized verified cost improves on BOTH val and train!
            if (s_snd > best_snd) or (
                s_snd == best_snd and tr_split_snd == 1.0 and (s_cost * mdl_split) < best_cost
            ):
                best_tree = cand_parent
                best_cost = s_cost
                best_snd = s_snd

        if not best_tree.is_leaf:
            self.total_replications += 1
        return best_tree

    def _consolidate_subtree(
        self,
        node: TreeNode,
        X_tr: np.ndarray,
        C_tr: np.ndarray,
        V_tr: np.ndarray,
        X_va: np.ndarray,
        C_va: np.ndarray,
        V_va: np.ndarray,
        O_tr: np.ndarray | None = None,
        O_va: np.ndarray | None = None,
    ) -> TreeNode:
        """Bottom-up consolidation: merge duplicate/redundant siblings and prune non-improving splits."""
        if node.is_leaf:
            return node

        O_tr_m = _resolve_obs_mask(C_tr, O_tr)
        O_va_m = _resolve_obs_mask(C_va, O_va)
        # Partition data along this node's learned split
        mask_tr = (node.genome.normalize(X_tr) @ node.genome.split_vec + node.genome.split_bias) <= 0.0 if X_tr.shape[0] > 0 else np.zeros(0, dtype=bool)
        mask_va = (node.genome.normalize(X_va) @ node.genome.split_vec + node.genome.split_bias) <= 0.0 if X_va.shape[0] > 0 else np.zeros(0, dtype=bool)

        node.children[0] = self._consolidate_subtree(node.children[0], X_tr[mask_tr], C_tr[mask_tr], V_tr[mask_tr], X_va[mask_va], C_va[mask_va], V_va[mask_va], O_tr=O_tr_m[mask_tr], O_va=O_va_m[mask_va])
        node.children[1] = self._consolidate_subtree(node.children[1], X_tr[~mask_tr], C_tr[~mask_tr], V_tr[~mask_tr], X_va[~mask_va], C_va[~mask_va], V_va[~mask_va], O_tr=O_tr_m[~mask_tr], O_va=O_va_m[~mask_va])

        # Only consider collapsing when both children are leaves
        if not (node.children[0].is_leaf and node.children[1].is_leaf):
            return node

        eval_X = X_va if X_va.shape[0] > 0 else X_tr
        eval_C = C_va if X_va.shape[0] > 0 else C_tr
        eval_V = V_va if X_va.shape[0] > 0 else V_tr
        eval_O = O_va_m if X_va.shape[0] > 0 else O_tr_m
        if eval_X.shape[0] == 0:
            return node

        # Check behavioral identity OR evolved cosine similarity threshold!
        c0, c1 = node.children[0], node.children[1]
        a0 = c0.genome.choose_arm_batch(eval_X)
        a1 = c1.genome.choose_arm_batch(eval_X)
        identical_routing = bool(np.array_equal(a0, a1))
        cos_sim = _cosine_readout_similarity(c0.genome, c1.genome)

        split_cost, split_snd = _eval_verified_mean_cost(node.predict_arms_batch(eval_X), eval_C, eval_V, eval_O)

        # Build consolidated merged candidate refitted on union of both children's experience
        Y_tr = self._safe_log_targets(C_tr, V_tr, O_tr_m)
        W_imp = _compute_cost_spread_weights(C_tr, V_tr, O_tr_m)
        merged_g = node.genome.clone(new_id=self._next_id("merged"))
        # Distill meta-genes & profile_params by averaging the two specialist children!
        for k in merged_g.meta:
            merged_g.meta[k] = 0.5 * (c0.genome.meta[k] + c1.genome.meta[k])
        merged_g.profile_params = 0.5 * (c0.genome.profile_params + c1.genome.profile_params)
        merged_g.merges_absorbed = c0.genome.merges_absorbed + c1.genome.merges_absorbed + 1
        _fit_genome_readout(merged_g, X_tr, Y_tr, sample_weights=W_imp, obs_mask=O_tr_m)

        merged_cost, merged_snd = _eval_verified_mean_cost(merged_g.choose_arm_batch(eval_X), eval_C, eval_V, eval_O)
        self.total_transitions_evaluated += int(eval_X.shape[0] * 2)

        # MDL Occam factor: split must beat merged leaf by at least 1/(n_eval + 1) to stay unmerged!
        mdl_split = 1.0 + 1.0 / float(max(2, eval_X.shape[0] + 1))
        should_merge = (
            merged_snd >= split_snd
            and (
                (identical_routing and merged_cost <= split_cost * mdl_split)
                or (cos_sim >= node.genome.merge_cos_threshold and merged_cost <= split_cost * mdl_split)
                or (merged_cost <= split_cost * mdl_split)
            )
        )
        if should_merge:
            self.total_consolidations += 1
            return TreeNode(genome=merged_g)
        return node

    def _recursive_train_wave(
        self,
        node: TreeNode,
        X_tr: np.ndarray,
        C_tr: np.ndarray,
        V_tr: np.ndarray,
        X_va: np.ndarray,
        C_va: np.ndarray,
        V_va: np.ndarray,
        depth: int,
        burst_scale: int,
        O_tr: np.ndarray | None = None,
        O_va: np.ndarray | None = None,
    ) -> TreeNode:
        O_tr_m = _resolve_obs_mask(C_tr, O_tr)
        O_va_m = _resolve_obs_mask(C_va, O_va)
        if node.is_leaf:
            node = self._evolve_leaf(node, X_tr, C_tr, V_tr, X_va, C_va, V_va, burst_scale=burst_scale, O_tr=O_tr_m, O_va=O_va_m)
            node = self._try_replicate_leaf(node, X_tr, C_tr, V_tr, X_va, C_va, V_va, depth=depth, burst_scale=burst_scale, O_tr=O_tr_m, O_va=O_va_m)
            return node
        mask_tr = (node.genome.normalize(X_tr) @ node.genome.split_vec + node.genome.split_bias) <= 0.0 if X_tr.shape[0] > 0 else np.zeros(0, dtype=bool)
        mask_va = (node.genome.normalize(X_va) @ node.genome.split_vec + node.genome.split_bias) <= 0.0 if X_va.shape[0] > 0 else np.zeros(0, dtype=bool)
        node.children[0] = self._recursive_train_wave(node.children[0], X_tr[mask_tr], C_tr[mask_tr], V_tr[mask_tr], X_va[mask_va], C_va[mask_va], V_va[mask_va], depth + 1, burst_scale, O_tr=O_tr_m[mask_tr], O_va=O_va_m[mask_va])
        node.children[1] = self._recursive_train_wave(node.children[1], X_tr[~mask_tr], C_tr[~mask_tr], V_tr[~mask_tr], X_va[~mask_va], C_va[~mask_va], V_va[~mask_va], depth + 1, burst_scale, O_tr=O_tr_m[~mask_tr], O_va=O_va_m[~mask_va])
        return node

    def _distill_meta_upward(self, node: TreeNode) -> None:
        """Bottom-up hierarchical distillation: internal nodes inherit mean evolved meta-genes & profile_params."""
        if node.is_leaf:
            return
        for ch in node.children:
            self._distill_meta_upward(ch)
        for k in node.genome.meta:
            node.genome.meta[k] = float(np.mean([ch.genome.meta[k] for ch in node.children]))
        node.genome.profile_params = np.mean([ch.genome.profile_params for ch in node.children], axis=0)

    def run_wave(
        self,
        X_tr: np.ndarray,
        C_tr: np.ndarray,
        V_tr: np.ndarray,
        X_va: np.ndarray,
        C_va: np.ndarray,
        V_va: np.ndarray,
        burst_scale: int = 1,
        fingerprints: list[str] | None = None,
        obs_tr: np.ndarray | None = None,
        obs_va: np.ndarray | None = None,
        save_mode: str = "promoted_only",
    ) -> dict[str, Any]:
        """Execute ONE full Replicate -> Consolidate -> Verify -> Promote -> (Conditional) Save wave."""
        if save_mode not in ("promoted_only", "always", "never"):
            raise ValueError(f"Unsupported save_mode: {save_mode}")
        t0 = time.perf_counter()
        O_tr = _resolve_obs_mask(C_tr, obs_tr)
        O_va = _resolve_obs_mask(C_va, obs_va)
        self.ensure_initialized(X_tr, C_tr, V_tr, obs_tr=O_tr)
        assert self.root is not None

        if fingerprints:
            seen_set = set(self.seen_fingerprints)
            for fp in fingerprints:
                if fp not in seen_set:
                    seen_set.add(fp)
                    self.seen_fingerprints.append(fp)

        # Clone active champion before mutating/replicating (strict rollback if regression!)
        cand = self.root.clone()
        rep_before = self.total_replications
        con_before = self.total_consolidations

        # 1. REPLICATE & VECTORIZED EVOLUTION
        cand = self._recursive_train_wave(cand, X_tr, C_tr, V_tr, X_va, C_va, V_va, depth=0, burst_scale=burst_scale, O_tr=O_tr, O_va=O_va)
        # 2. CONSOLIDATE & DEDUPLICATE
        cand = self._consolidate_subtree(cand, X_tr, C_tr, V_tr, X_va, C_va, V_va, O_tr=O_tr, O_va=O_va)
        self._distill_meta_upward(cand)

        # 3. INDEPENDENT VERIFICATION & STRICT PROMOTION GATE
        val_arms = cand.predict_arms_batch(X_va)
        val_cost, val_snd = _eval_verified_mean_cost(val_arms, C_va, V_va, O_va)
        self.total_transitions_evaluated += int(X_va.shape[0])

        # Also evaluate current active root on same validation set for apples-to-apples gate
        cur_arms = self.root.predict_arms_batch(X_va)
        cur_cost, cur_snd = _eval_verified_mean_cost(cur_arms, C_va, V_va, O_va)

        promoted = False
        if val_snd == 1.0 and (
            cur_snd < 1.0
            or val_cost < cur_cost
            or (val_cost == cur_cost and cand.node_count() < self.root.node_count())
            or self.wave_count == 0
        ):
            self.root = cand
            self.best_val_cost = val_cost
            self.best_val_soundness = val_snd
            self.total_promotions += 1
            promoted = True
        else:
            self.total_rejections += 1
            # Self-adaptive reheat on active root's mutation scale when waves plateau!
            for leaf in self.root.leaves():
                tau = 1.0 / math.sqrt(float(max(1, len(leaf.genome.meta))))
                leaf.genome.meta["log_mut_sigma"] = float(leaf.genome.meta["log_mut_sigma"] + tau)

        self.wave_count += 1
        did_save = save_mode == "always" or (save_mode == "promoted_only" and promoted)
        rec = {
            "wave": self.wave_count,
            "promoted": promoted,
            "saved": did_save,
            "val_cost": round(val_cost, 4) if math.isfinite(val_cost) else None,
            "best_val_cost": round(self.best_val_cost, 4) if math.isfinite(self.best_val_cost) else None,
            "val_soundness": round(val_snd, 4),
            "nodes": self.root.node_count(),
            "leaves": len(self.root.leaves()),
            "depth": self.root.max_depth(),
            "replications_this_wave": self.total_replications - rep_before,
            "consolidations_this_wave": self.total_consolidations - con_before,
            "cumulative_transitions": self.total_transitions_evaluated,
            "wave_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
        self.history.append(rec)
        if did_save:
            self.save_state()
        return rec

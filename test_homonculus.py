#!/usr/bin/env python3
"""Independent Verification, Reload, Consolidation, 1-Byte Growth & Zero-Static Audit Suite for Homonculus."""
from __future__ import annotations

from pathlib import Path
import tempfile

import numpy as np

from .byte_organism import (
    ByteTreeNode,
    UnlimitedByteTree,
    encode_raw_bytes_to_tokens,
)
from .genome import audit_zero_static_policy
from .omni_solver import OMNI_SKILLS, OmniHomonculus, OmniProblem
from .replication_tree import AutoReplicationTree, TreeNode
from .run_homonculus import SAT_PROFILES_WITH_LIAR
from .verifier import (
    verify_amo_pigeonhole_certificate,
    verify_gf2_unsat_certificate,
    verify_sat_assignment,
)


def main() -> int:
    root_dir = Path(__file__).resolve().parent
    sat_state = root_dir / "results" / "sat_homonculus_state.json"
    omni_state = root_dir / "results" / "omni_1byte_state.json"

    # 1. Persistent state reload verification (SAT Tree + 1-Byte Omni Tree)
    t = AutoReplicationTree("sat_picosat", SAT_PROFILES_WITH_LIAR, 6, sat_state, seed=1)
    assert t.load_if_exists(), f"Missing saved state at {sat_state}"
    assert t.root is not None and t.wave_count >= 12
    print(f"[PASS] Persistent SAT tree reload: wave={t.wave_count}, nodes={t.root.node_count()}, transitions={t.total_transitions_evaluated:,}")

    bt = UnlimitedByteTree("omni_10domain_1byte", OMNI_SKILLS, omni_state, seed=2)
    assert bt.load_if_exists() and bt.root is not None
    print(f"[PASS] Persistent 1-byte Omni tree reload: wave={bt.wave_count}, layers={bt.root.total_layers()}, "
          f"neurons={bt.root.total_neurons()}, weight_bytes={bt.root.total_weight_bytes():,} B")

    # 2. Explicit duplicate-sibling consolidation verification
    dup_root = TreeNode(
        genome=t.root.genome.clone(),
        children=[t.root.leaves()[0].clone(), t.root.leaves()[0].clone()],
    )
    X_toy = np.random.default_rng(0).normal(0.0, 1.0, (16, t.root.genome.feat_mean.size))
    C_toy = np.ones((16, len(SAT_PROFILES_WITH_LIAR)), dtype=float)
    V_toy = np.ones((16, len(SAT_PROFILES_WITH_LIAR)), dtype=bool)
    cons_before = t.total_consolidations
    merged = t._consolidate_subtree(dup_root, X_toy, C_toy, V_toy, X_toy, C_toy, V_toy)
    assert merged.is_leaf and t.total_consolidations == cons_before + 1
    print(f"[PASS] Duplicate sibling tree consolidation: 3 nodes -> 1 leaf (merges_absorbed={merged.genome.merges_absorbed})")

    # 3. Unlimited 1-byte layer & neuron growth + strict uint8/int8 dtype & neuron consolidation proof!
    rng = np.random.default_rng(99)
    toks = encode_raw_bytes_to_tokens("any arbitrary universal byte stream 12345")
    assert toks.dtype == np.uint8 and toks.nbytes == toks.size
    g_grow = bt.root.leaves()[0].genome.clone()
    start_layers = g_grow.total_layers
    for _ in range(15):
        g_grow.grow_byte_layer(rng)
    g_grow.grow_byte_neurons(rng, add_k=512)
    assert g_grow.total_layers == start_layers + 15
    assert g_grow.layers[-1].out_dim >= 512
    for ly in g_grow.layers:
        assert ly.W_i8.dtype == np.int8 and ly.b_i8.dtype == np.int8
        assert ly.W_i8.nbytes == ly.W_i8.size
    X_b = rng.normal(0.0, 1.0, (8, g_grow.feat_mean.size))
    h_i8, _ = g_grow.forward_hidden_i8(X_b)
    assert h_i8.dtype == np.int8 and h_i8.nbytes == h_i8.size
    # Verify duplicate 1-byte neuron consolidation on explicit cloned column
    ly_last = g_grow.layers[-1]
    ly_last.W_i8[:, -1] = ly_last.W_i8[:, 0]
    ly_last.b_i8[-1] = ly_last.b_i8[0]
    n_merged = g_grow.consolidate_duplicate_neurons()
    assert n_merged >= 1
    print(f"[PASS] Unlimited 1-byte growth & dtype check: grew to {g_grow.total_layers} int8 layers & "
          f"{g_grow.total_neurons} int8 neurons (strict 1.00 B/weight, merged {n_merged} dup neurons!)")

    # 4. Hot-plug custom skill registration, tree arm/readout expansion, dispatch & verified answer return
    omni = OmniHomonculus(state_path=omni_state, seed=3)
    assert omni.tree.load_if_exists() and omni.tree.root is not None
    arms_before = len(omni.tree.arm_names)
    assert all(lf.genome.W_out_i8.shape[1] == arms_before for lf in omni.tree.root.leaves())
    custom_idx = omni.register_skill(
        "custom_double_skill",
        lambda p: p.payload["x"] * 2,
        lambda p, ans: ans == p.payload["x"] * 2,
        initial_log_bias=-1e3,
    )
    assert custom_idx == arms_before
    assert omni.skills == omni.tree.arm_names
    assert all(
        lf.genome.W_out_i8.shape[1] == arms_before + 1
        and lf.genome.W_out_i8.dtype == np.int8
        and lf.genome.b_out_f.size == arms_before + 1
        for lf in omni.tree.root.leaves()
    )
    custom_prob = OmniProblem(
        problem_id="custom_1",
        family="custom_double",
        raw_bytes=b"double:21",
        payload={"x": 21},
        fingerprint="custom_fp_1",
    )
    res_ok = omni.solve_anything(custom_prob)
    assert res_ok["skill_chosen"] == "custom_double_skill"
    assert res_ok["verified_ok"] is True
    assert res_ok["answer"] == 42

    # Unverified custom skill must NEVER leak an unverified answer!
    omni.register_skill(
        "custom_liar_skill",
        lambda p: 999,
        lambda p, ans: ans == p.payload["x"] * 2,
        initial_log_bias=-1e6,
    )
    res_bad = omni.solve_anything(custom_prob)
    assert res_bad["skill_chosen"] == "custom_liar_skill"
    assert res_bad["verified_ok"] is False
    assert res_bad["answer"] is None
    print("[PASS] Marlowe Fix #1 & #2: register_skill expands tree readouts; solve_anything dispatches custom_skills & returns verified answer")

    # 4b. Sparse/bandit run_wave + save_mode="promoted_only" + exact RNG checkpoint round-trip (both trees!)
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_root = Path(tmp_dir)
        rng_data = np.random.default_rng(777)
        X_tr = rng_data.normal(0.0, 1.0, (24, 6))
        X_va = rng_data.normal(0.0, 1.0, (12, 6))
        # Sparse observations: arm 0 observed on half, arm 1 observed on other half, arm 2 sparsely observed with NaN elsewhere!
        C_tr = np.full((24, 3), np.nan, dtype=float)
        V_tr = np.zeros((24, 3), dtype=bool)
        O_tr = np.zeros((24, 3), dtype=bool)
        for i in range(24):
            a_good = 0 if X_tr[i, 0] <= 0.0 else 1
            a_other = 1 - a_good
            C_tr[i, a_good] = 0.5
            V_tr[i, a_good] = True
            O_tr[i, a_good] = True
            C_tr[i, a_other] = 5.0
            V_tr[i, a_other] = True
            O_tr[i, a_other] = True
            if i % 3 == 0:
                C_tr[i, 2] = 9.0
                V_tr[i, 2] = False
                O_tr[i, 2] = True

        C_va = np.full((12, 3), np.nan, dtype=float)
        V_va = np.zeros((12, 3), dtype=bool)
        O_va = np.zeros((12, 3), dtype=bool)
        for i in range(12):
            a_good = 0 if X_va[i, 0] <= 0.0 else 1
            a_other = 1 - a_good
            C_va[i, a_good] = 0.5
            V_va[i, a_good] = True
            O_va[i, a_good] = True
            C_va[i, a_other] = 5.0
            V_va[i, a_other] = True
            O_va[i, a_other] = True

        # Test UnlimitedByteTree: sparse observations + conditional save + exact RNG & wave-resume parity!
        b_path = tmp_root / "byte_sparse.json"
        b1 = UnlimitedByteTree("sparse_test", ["a0", "a1", "a2"], b_path, seed=12345)
        w0 = b1.run_wave(X_tr, C_tr, V_tr, X_va, C_va, V_va, burst_scale=1, obs_tr=O_tr, obs_va=O_va, save_mode="promoted_only")
        assert w0["promoted"] is True and w0["saved"] is True and w0["val_soundness"] == 1.0
        assert b_path.exists()
        snap_after_w0 = b_path.read_bytes()
        rng_state_after_w0 = b1.rng.bit_generator.state

        # Verify exact continuous-vs-resumed wave parity from saved RNG + tree checkpoint!
        b_resumed = UnlimitedByteTree("sparse_test", ["a0", "a1", "a2"], b_path, seed=999999)
        assert b_resumed.load_if_exists()
        assert b_resumed.rng.bit_generator.state == rng_state_after_w0
        w1_cont = b1.run_wave(X_tr, C_tr, V_tr, X_va, C_va, V_va, burst_scale=1, obs_tr=O_tr, obs_va=O_va, save_mode="never")
        w1_res = b_resumed.run_wave(X_tr, C_tr, V_tr, X_va, C_va, V_va, burst_scale=1, obs_tr=O_tr, obs_va=O_va, save_mode="never")
        assert b1.root is not None and b_resumed.root is not None
        assert b1.root.to_dict() == b_resumed.root.to_dict()
        assert b1.rng.bit_generator.state == b_resumed.rng.bit_generator.state
        assert w1_cont["promoted"] == w1_res["promoted"] and w1_cont["val_cost"] == w1_res["val_cost"]
        assert w1_cont["saved"] is False and w1_res["saved"] is False
        assert b_path.read_bytes() == snap_after_w0

        # Verify rejected wave does NOT overwrite disk checkpoint under save_mode="promoted_only"!
        V_va_all_bad = np.zeros_like(V_va)
        w_rej = b1.run_wave(X_tr, C_tr, V_tr, X_va, C_va, V_va_all_bad, burst_scale=1, obs_tr=O_tr, obs_va=O_va, save_mode="promoted_only")
        assert w_rej["promoted"] is False and w_rej["saved"] is False
        assert b_path.read_bytes() == snap_after_w0

        # Test AutoReplicationTree: sparse observations + conditional save + exact RNG & wave-resume parity!
        r_path = tmp_root / "rep_sparse.json"
        r1 = AutoReplicationTree("sparse_rep", ["a0", "a1", "a2"], 2, r_path, seed=54321)
        rw0 = r1.run_wave(X_tr, C_tr, V_tr, X_va, C_va, V_va, burst_scale=1, obs_tr=O_tr, obs_va=O_va, save_mode="promoted_only")
        assert rw0["promoted"] is True and rw0["saved"] is True and rw0["val_soundness"] == 1.0
        snap_r0 = r_path.read_bytes()
        r_rng_after_w0 = r1.rng.bit_generator.state

        r_resumed = AutoReplicationTree("sparse_rep", ["a0", "a1", "a2"], 2, r_path, seed=111111)
        assert r_resumed.load_if_exists()
        assert r_resumed.rng.bit_generator.state == r_rng_after_w0
        rw1_cont = r1.run_wave(X_tr, C_tr, V_tr, X_va, C_va, V_va, burst_scale=1, obs_tr=O_tr, obs_va=O_va, save_mode="never")
        rw1_res = r_resumed.run_wave(X_tr, C_tr, V_tr, X_va, C_va, V_va, burst_scale=1, obs_tr=O_tr, obs_va=O_va, save_mode="never")
        assert r1.root is not None and r_resumed.root is not None
        assert r1.root.to_dict() == r_resumed.root.to_dict()
        assert r1.rng.bit_generator.state == r_resumed.rng.bit_generator.state
        assert rw1_cont["promoted"] == rw1_res["promoted"] and rw1_cont["val_cost"] == rw1_res["val_cost"]

        rw_rej = r1.run_wave(X_tr, C_tr, V_tr, X_va, C_va, V_va_all_bad, burst_scale=1, obs_tr=O_tr, obs_va=O_va, save_mode="promoted_only")
        assert rw_rej["promoted"] is False and rw_rej["saved"] is False
        assert r_path.read_bytes() == snap_r0
    print("[PASS] Marlowe Fix #3 & #4: sparse obs_mask run_wave, save_mode='promoted_only', atomic save & exact continuous-vs-resumed RNG/tree parity")

    # 5. Independent forgery rejection tests (SAT + GF2 + AMO)
    assert not verify_sat_assignment(3, [[1, 2], [-1, -2]], [1, 2])
    assert not verify_sat_assignment(3, [[1, 2]], [1, -1])
    assert not verify_gf2_unsat_certificate([[1, 2], [-1, -2]], {"kind": "gf2_xor", "equations": [((1, 2), 1)]})
    assert not verify_amo_pigeonhole_certificate(
        [[1, 2], [-1, -2]], {"kind": "amo_pigeonhole", "pigeons": [[1, 2], [1, 2]], "holes": [[1, 2]]}
    )
    print("[PASS] Independent forgery rejection (SAT assignment + GF(2) XOR + AMO Pigeonhole)")

    # 6. Zero-static-knob AST + live meta-gene adaptation audit across ALL 4 core modules!
    for fn, init_m, fin_m in (
        ("genome.py", t.initial_meta_snapshot, t.root.genome.meta),
        ("replication_tree.py", t.initial_meta_snapshot, t.root.genome.meta),
        ("multipath_engine.py", t.initial_meta_snapshot, t.root.genome.meta),
        ("byte_organism.py", bt.initial_meta_snapshot, bt.root.genome.meta),
    ):
        rep = audit_zero_static_policy(root_dir / fn, init_m, fin_m)
        assert rep["passed"], f"Zero-static audit failed on {fn}: {rep}"
        print(
            f"[PASS] Zero-static audit ({fn}): static_globals={len(rep['static_uppercase_numeric_globals_found'])}, "
            f"meta_genes_adapted={rep['meta_genes_adapted_count']}/{rep['meta_genes_total']}"
        )

    print("ALL HOMONCULUS INTEGRITY & 1-BYTE AUDITS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

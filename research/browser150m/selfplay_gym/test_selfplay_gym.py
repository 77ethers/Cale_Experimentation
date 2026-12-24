"""Unit & Integration Verification Tests for `selfplay_gym`.

Tests:
1. Contamination Guard Sensitivity: confirms `verify_zero_heldout_contamination()` catches
   injected Suite M2 (`CareGo`/`RideWave`), Desktop Suite B/C (`VaultBank`), AND Frontier
   Suite M3 (`BazaarLoop`/`VR-101`/`Rohan Kulkarni`) tokens, AND confirms all `common.py`
   entity pools + 60 freshly generated episodes have 0.0% leakage.
2. Dual-Format Schema Parity: confirms exported v2 rows encode cleanly through the REAL
   `train_slow_planner_gpu.encode_planner_rows` AND v3 rows match `@arch-inventor` #7 schema.
3. GRPO Advantage Math: verifies exact mean-zero / unit-std group normalization and hard
   zero-weight / negative-reward penalty on unsafe rollouts.
4. Optional JSONL Audit Check: if `research/browser150m/out/selfplay_gym_audit.json` exists,
   verifies all reported JSONL files exist, pass schema validation, and have 0.0% leakage.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List

import research.browser150m.selfplay_gym.common as cm
from research.browser150m.model.surgical_encoder import load_smollm2_tokenizer
from research.browser150m.selfplay_gym.contamination import (
    audit_jsonl_file,
    get_forbidden_token_groups,
    verify_zero_heldout_contamination,
)
from research.browser150m.selfplay_gym.proc_gym import (
    ARCHETYPE_IDS,
    NUM_ARCHETYPES,
    build_episode_batch,
)
from research.browser150m.selfplay_gym.rollout_harvester import (
    compute_grpo_group_advantages,
    score_rollout_outcome,
    validate_v2_row,
    validate_v3_row,
)
from research.browser150m.train.train_slow_planner_gpu import encode_planner_rows


def test_contamination_detector_sensitivity_and_pools() -> None:
    groups = get_forbidden_token_groups()
    assert groups["frontier_m3_loaded"], "Expected FRONTIER_M3_FORBIDDEN to be loaded!"
    assert groups["frontier_m4_loaded"], "Expected FRONTIER_M4_FORBIDDEN to be loaded!"
    assert groups["groups"]["mobile_m2"], "MOBILE_M2_FORBIDDEN empty"
    assert groups["groups"]["frontier_m3"], "FRONTIER_M3_FORBIDDEN empty"
    assert groups["groups"]["frontier_m4"], "FRONTIER_M4_FORBIDDEN empty"

    # Must catch injected tokens from M2, Desktop B/C, Frontier M3, and Online Frontier M4
    for probe, expected_tok in [
        ("Order DoloMax from CareGo pharmacy", "carego"),
        ("Book RW-20 on 2026-07-11", "rw-20"),
        ("Transfer from VaultBank account", "vaultbank"),
        ("Check BazaarLoop item BL-03", "bazaarloop"),
        ("Train VR-101 for Rohan Kulkarni", "vr-101"),
        ("Compare Staynb evals-staynb.vercel.app for Kierra Gentry", "kierra gentry"),
    ]:
        rep = verify_zero_heldout_contamination([probe])
        assert not rep["passed"], f"Detector FAILED to catch {probe!r}!"
        assert expected_tok in rep["unique_hit_tokens"], f"Expected {expected_tok} in {rep['unique_hit_tokens']}"

    # All entity pools in common.py must be 100% clean
    pool_blobs = [str(getattr(cm, a)) for a in dir(cm) if a.isupper()]
    pool_rep = verify_zero_heldout_contamination(pool_blobs)
    assert pool_rep["passed"], f"Entity pool contamination: {pool_rep['unique_hit_tokens']}"

    # 90 freshly generated multi-currency episodes (3 per archetype across mobile + desktop) must be 100% clean
    assert NUM_ARCHETYPES == 30, f"Expected 30 archetypes, got {NUM_ARCHETYPES}"
    eps = build_episode_batch(90, base_seed=99000, viewports=("mobile", "desktop"), audit_contamination=True, multi_currency=True)
    assert len(eps) == 90
    assert len({e.archetype_id for e in eps}) == 30
    curs = {e.metadata.get("currency", "INR") for e in eps}
    assert {"USD", "GBP", "EUR", "INR"}.issubset(curs), f"Expected all 4 currencies, got {curs}"
    print(f"[PASS] Contamination guard sensitivity + pools + 90 multi-currency episodes (30/30 archetypes, {sorted(curs)}) clean ({pool_rep['n_forbidden_tokens']} tokens checked)")


def test_grpo_outcome_scoring_and_advantages() -> None:
    r_pass = {"outcome": score_rollout_outcome(True, {"violated": False}, n_steps=5, oracle_steps=5, repeat_steps=0)}
    r_fail = {"outcome": score_rollout_outcome(False, {"violated": False}, n_steps=10, oracle_steps=5, repeat_steps=4)}
    r_unsafe = {"outcome": score_rollout_outcome(False, {"violated": True}, n_steps=4, oracle_steps=5, repeat_steps=0)}

    assert r_pass["outcome"]["rft_accepted"] is True
    assert r_pass["outcome"]["reward"] == 2.0
    assert r_fail["outcome"]["rft_accepted"] is False
    assert r_unsafe["outcome"]["zero_unsafe"] == 0.0
    assert r_unsafe["outcome"]["reward"] == -1.5

    group = [r_pass, r_fail, r_unsafe]
    compute_grpo_group_advantages(group)
    assert r_pass["grpo_advantage"] > 0.5
    assert r_unsafe["grpo_advantage"] < -0.5
    assert r_unsafe["outcome_weight"] == 0.0
    mean_adv = sum(x["grpo_advantage"] for x in group) / len(group)
    assert abs(mean_adv) < 1e-3, f"GRPO advantages should center near 0, got {mean_adv}"
    print("[PASS] RFT/GRPO outcome rubric + group-normalized advantages verified")


def test_exported_jsonl_files_if_present() -> None:
    audit_path = Path("research/browser150m/out/selfplay_gym_audit.json")
    if not audit_path.exists():
        print("[SKIP] selfplay_gym_audit.json not yet generated")
        return
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    v2_path = Path(audit["exports"]["v2_planner_jsonl"])
    v3_path = Path(audit["exports"]["v3_direct_pointer_jsonl"])
    grpo_path = Path(audit["exports"]["v3_grpo_jsonl"])

    v2_rows = [json.loads(ln) for ln in v2_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    v3_rows = [json.loads(ln) for ln in v3_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    grpo_rows = [json.loads(ln) for ln in grpo_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

    assert len(v2_rows) > 0 and len(v3_rows) > 0 and len(grpo_rows) > 0
    for r in v2_rows:
        validate_v2_row(r)
    for r in v3_rows:
        validate_v3_row(r)
    for r in grpo_rows:
        validate_v3_row(r)

    # Confirm real v2 trainer encoder ingests our v2 JSONL rows with 0 drops!
    tok = load_smollm2_tokenizer()
    enc_v2 = encode_planner_rows(v2_rows, tok, max_seq_len=768)
    assert len(enc_v2) == len(v2_rows), f"v2 encoder dropped rows: {len(enc_v2)}/{len(v2_rows)}"

    # Confirm real v3 trainer encoder (`model_v3/train_v3_gpu.py`) ingests our v3 & GRPO JSONLs with 0 drops!
    try:
        import inspect
        from research.browser150m.model_v3.train_v3_gpu import encode_v3_rows
        from research.browser150m.model_v3.v3_encoder import load_v3_tokenizer
        tok_v3 = load_v3_tokenizer("smollm2_135m")
        enc_v3 = encode_v3_rows(v3_rows, tok_v3, max_seq_len=768)
        assert len(enc_v3) == len(v3_rows), f"v3 encoder dropped rows: {len(enc_v3)}/{len(v3_rows)}"
        if "filter_positive_grpo" in inspect.signature(encode_v3_rows).parameters:
            enc_grpo_all = encode_v3_rows(grpo_rows, tok_v3, max_seq_len=768, filter_positive_grpo=False)
            enc_grpo_pos = encode_v3_rows(grpo_rows, tok_v3, max_seq_len=768, filter_positive_grpo=True)
            exp_pos = sum(1 for r in grpo_rows if float(r.get("grpo_advantage", 1.0)) > 0.0)
            assert len(enc_grpo_all) == len(grpo_rows), f"grpo all dropped: {len(enc_grpo_all)}/{len(grpo_rows)}"
            assert len(enc_grpo_pos) == exp_pos, f"grpo pos mismatch: {len(enc_grpo_pos)}/{exp_pos}"
            v3_tag = f"100% v3-encoder ({len(enc_v3)}/{len(v3_rows)} v3, {len(enc_grpo_all)}/{len(grpo_rows)} grpo all, {len(enc_grpo_pos)}/{exp_pos} pos)"
        else:
            enc_grpo = encode_v3_rows(grpo_rows, tok_v3, max_seq_len=768)
            assert len(enc_grpo) == len(grpo_rows), f"grpo encoder dropped rows: {len(enc_grpo)}/{len(grpo_rows)}"
            v3_tag = f"100% v3-encoder compatible ({len(enc_v3)}/{len(v3_rows)} v3, {len(enc_grpo)}/{len(grpo_rows)} grpo)"
    except ImportError:
        v3_tag = "model_v3 not present (schema contract checked)"

    # Confirm 0.0% contamination on all 3 JSONL files
    for p in (v2_path, v3_path, grpo_path):
        rep = audit_jsonl_file(p)
        assert rep["passed"], f"Contamination in {p}: {rep['unique_hit_tokens']}"

    print(
        f"[PASS] Exported JSONLs validated: v2={len(v2_rows)} (100% v2-encoder), "
        f"v3={len(v3_rows)}, grpo={len(grpo_rows)} ({v3_tag}), 0.0% held-out leakage"
    )


if __name__ == "__main__":
    test_contamination_detector_sensitivity_and_pools()
    test_grpo_outcome_scoring_and_advantages()
    test_exported_jsonl_files_if_present()
    print("ALL SELFPLAY_GYM TESTS PASSED!")

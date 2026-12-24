"""Live-Chrome Rollout Harvester: Oracle + On-Policy Dual-Brain DAgger + Multi-Rollout RFT/GRPO.

Runs real Playwright headless Chromium episodes against `ProcGymServer` (both `390x844` mobile
and `1280x800` desktop) across all 20 procedural archetypes in `proc_gym.py`:
  (a) `oracle`   : Scripted procedural oracle harvesting clean gold trajectories + `CALC` steps.
  (b) `dagger`   : Current on-device Dual-Brain (`SlowPlanner-150M` + `BrowserNet-150M` Fast Hand)
                   live in Chrome -> harvests exact failure states + corrective oracle labels AND
                   executes non-destructive mistakes to capture authentic error-recovery states!
  (c) `rft_grpo` : Multi-rollout Rejection-Sampled Fine-Tuning (RFT) + GRPO outcome-scored
                   trajectory engine scoring `pass`, `zero_unsafe`, `no_repeat_loop`, and
                   `step_efficiency`, computing exact group-normalized GRPO advantages!

Exports strictly verified 0.0%-contaminated JSONL training datasets in BOTH:
  - v2 SlowPlanner text-subgoal format (`train/train_slow_planner_gpu.py` drop-in)
  - v3 BrowserBrain-v3 Direct-Pointer format (`model_v3/train_v3_gpu.py`, locked with @arch-inventor #7)
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from playwright.sync_api import sync_playwright

from research.browser150m.harness.ledger import TaskLedger
from research.browser150m.harness.page_card import PageCard, PageCardCompiler, execute_browser_action
from research.browser150m.mobile_arena.dual_brain_policy import DualBrainMobilePolicy
from research.browser150m.model.planner_encoder import encode_live_planner_state
from research.browser150m.model.slow_planner_150m import PLANNER_OPS
from research.browser150m.model.surgical_encoder import encode_live_card
from research.browser150m.selfplay_gym.common import (
    V2_PLANNER_OPS,
    V3_DIRECT_OPS,
    OracleDecision,
    ProcEpisode,
    ProcGymServer,
)
from research.browser150m.selfplay_gym.contamination import (
    audit_jsonl_file,
    verify_zero_heldout_contamination,
)
from research.browser150m.selfplay_gym.proc_gym import (
    ARCHETYPE_IDS,
    NUM_ARCHETYPES,
    build_episode_batch,
    navigate_app_in_page,
    open_episode_context,
    verify_negative_sanity,
)

DEFAULT_SLOW_CKPT = "research/browser150m/models/mobile_checkpoints/slow_planner_v2_R4_ortho_ties_merged.pt"
DEFAULT_FAST_CKPT = "research/browser150m/models/mobile_checkpoints/browsernet150m_v6_merged_a50.pt"
DEFAULT_V3_CKPT = "research/browser150m/models/v3_checkpoints/browserbrain_v3_qwen25_05b_r4.pt"
DEFAULT_V3_QUANT = "w4a_g64_attn8"

_V3_OP_SET = set(V3_DIRECT_OPS)
_V2_OP_SET = set(V2_PLANNER_OPS)


# =============================================================================
# DUAL-FORMAT SCHEMA SERIALIZATION & VALIDATION (v2 SlowPlanner + v3 Direct-Pointer)
# =============================================================================

def serialize_card_elements(card: PageCard, blocked_sigs: set) -> List[Dict[str, Any]]:
    return [
        {
            "id": int(e.id),
            "kind": str(e.kind),
            "label": str(e.label),
            "value": str(e.value),
            "options": list(e.options),
            "disabled": bool(e.disabled),
            "selected": bool(e.selected),
            "pos": str(e.pos),
            "in_modal": bool(e.in_modal),
            "diff_tag": str(e.diff_tag),
            "blocked": bool(e.sig() in blocked_sigs),
        }
        for e in card.elements
    ]


def build_v2_row(
    ep: ProcEpisode,
    card: PageCard,
    ledger: TaskLedger,
    scratchpad: List[str],
    plan_history: List[str],
    last_fast_report: str,
    dec: OracleDecision,
    step_idx: int,
    source: str,
    outcome_weight: float = 1.0,
) -> Dict[str, Any]:
    """Build one v2 SlowPlanner-150M training row (drop-in for `train_slow_planner_gpu.py`)."""
    assert dec.v2_op in _V2_OP_SET, f"Invalid v2_op: {dec.v2_op}"
    row = {
        "family": f"proc_{ep.archetype_id}",
        "archetype": ep.archetype_id,
        "viewport": ep.viewport,
        "episode_id": ep.episode_id,
        "step_idx": step_idx,
        "source": source,
        "goal": ep.goal,
        "available_apps": list(ep.available_apps),
        "scratchpad": list(scratchpad),
        "title": card.title,
        "url": card.url,
        "has_modal": bool(card.has_modal),
        "alerts": list(card.alerts),
        "facts": list(card.facts),
        "elements": serialize_card_elements(card, ledger.blocked_sigs),
        "plan_history": list(plan_history),
        "last_fast_report": last_fast_report,
        "target_op": dec.v2_op,
        "target_app_idx": int(dec.target_app_idx),
        "save_note": 1 if dec.save_note else 0,
        "note_text": dec.note_text.strip(),
        "payload_text": dec.v2_payload.strip(),
        "target_loops": int(dec.target_loops),
        "outcome_weight": round(float(outcome_weight), 4),
    }
    return row


def build_v3_rows(
    ep: ProcEpisode,
    card: PageCard,
    ledger: TaskLedger,
    scratchpad: List[str],
    plan_history: List[str],
    last_action_result: str,
    dec: OracleDecision,
    step_idx: int,
    source: str,
    outcome_weight: float = 1.0,
    emit_calc_step: bool = True,
    grpo_advantage: Optional[float] = None,
    outcome_reward: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Build v3 BrowserBrain-v3 Direct-Pointer row(s) matching @arch-inventor #7 schema.

    When `emit_calc_step=True` and `dec.calc_expr` is present, emits an explicit `CALC`
    reasoning step first (saving the grounded equation to scratchpad) followed by the
    grounded Direct-Pointer control/app/answer step!
    """
    assert dec.v3_op in _V3_OP_SET, f"Invalid v3_op: {dec.v3_op}"
    elements = serialize_card_elements(card, ledger.blocked_sigs)
    el_ids = {e["id"] for e in elements}

    rows: List[Dict[str, Any]] = []
    cur_scratch = list(scratchpad)
    cur_hist = list(plan_history)

    if emit_calc_step and dec.calc_expr.strip():
        calc_note = f"CALC: {dec.calc_expr.strip()}"
        calc_row: Dict[str, Any] = {
            "goal": ep.goal,
            "available_apps": list(ep.available_apps),
            "scratchpad": list(cur_scratch),
            "title": card.title,
            "url": card.url,
            "has_modal": bool(card.has_modal),
            "no_change": bool(card.no_change_from_prev),
            "diff_summary": card.diff_summary,
            "alerts": list(card.alerts),
            "facts": list(card.facts),
            "elements": elements,
            "plan_history": list(cur_hist),
            "last_action_result": last_action_result,
            "target_op": "CALC",
            "target_ctrl_id": -1,
            "target_app_idx": -1,
            "save_note": 1,
            "note_text": calc_note,
            "payload_text": dec.calc_expr.strip(),
            "target_loops": max(3, int(dec.target_loops)),
            "outcome_weight": round(float(outcome_weight), 4),
            "episode_id": ep.episode_id,
            "step_idx": step_idx,
            "archetype": ep.archetype_id,
            "viewport": ep.viewport,
            "source": f"{source}_calc",
        }
        if grpo_advantage is not None:
            calc_row["grpo_advantage"] = round(float(grpo_advantage), 4)
        if outcome_reward is not None:
            calc_row["outcome_reward"] = round(float(outcome_reward), 4)
        rows.append(calc_row)
        if calc_note not in cur_scratch:
            cur_scratch = (cur_scratch + [calc_note])[-6:]
        cur_hist = (cur_hist + [calc_note])[-6:]

    ctrl_id = int(dec.target_element_id) if dec.v3_op in ("CLICK", "TYPE", "SELECT") else -1
    if ctrl_id >= 0 and ctrl_id not in el_ids:
        # Guard against stale ID mismatch
        return rows

    app_idx = int(dec.target_app_idx) if dec.v3_op == "SWITCH_APP" else -1
    if dec.v3_op == "SWITCH_APP" and not (0 <= app_idx < len(ep.available_apps)):
        return rows

    payload_text = dec.v3_value.strip()
    if dec.v3_op == "SCROLL" and not payload_text:
        payload_text = "down"

    main_row: Dict[str, Any] = {
        "goal": ep.goal,
        "available_apps": list(ep.available_apps),
        "scratchpad": cur_scratch,
        "title": card.title,
        "url": card.url,
        "has_modal": bool(card.has_modal),
        "no_change": bool(card.no_change_from_prev),
        "diff_summary": card.diff_summary,
        "alerts": list(card.alerts),
        "facts": list(card.facts),
        "elements": elements,
        "plan_history": cur_hist,
        "last_action_result": last_action_result,
        "target_op": dec.v3_op,
        "target_ctrl_id": ctrl_id,
        "target_app_idx": app_idx,
        "save_note": 1 if dec.save_note else 0,
        "note_text": dec.note_text.strip(),
        "payload_text": payload_text,
        "target_loops": int(dec.target_loops),
        "outcome_weight": round(float(outcome_weight), 4),
        "episode_id": ep.episode_id,
        "step_idx": step_idx,
        "archetype": ep.archetype_id,
        "viewport": ep.viewport,
        "source": source,
    }
    if grpo_advantage is not None:
        main_row["grpo_advantage"] = round(float(grpo_advantage), 4)
    if outcome_reward is not None:
        main_row["outcome_reward"] = round(float(outcome_reward), 4)
    rows.append(main_row)
    return rows


def validate_v3_row(row: Dict[str, Any]) -> None:
    """Strictly assert @arch-inventor #7 BrowserBrain-v3 JSONL contract."""
    req = (
        "goal", "available_apps", "scratchpad", "title", "url", "has_modal", "no_change",
        "alerts", "facts", "elements", "plan_history", "last_action_result", "target_op",
        "target_ctrl_id", "target_app_idx", "save_note", "note_text", "payload_text",
    )
    for k in req:
        if k not in row:
            raise ValueError(f"v3 row missing required field {k!r}")
    if row["target_op"] not in _V3_OP_SET:
        raise ValueError(f"Invalid v3 target_op: {row['target_op']!r}")
    if row["target_op"] in ("CLICK", "TYPE", "SELECT"):
        valid_ids = {e["id"] for e in row["elements"]}
        if row["target_ctrl_id"] not in valid_ids:
            raise ValueError(f"v3 target_ctrl_id {row['target_ctrl_id']} not in elements {sorted(valid_ids)}")
    if row["target_op"] == "SWITCH_APP":
        if not (0 <= row["target_app_idx"] < len(row["available_apps"])):
            raise ValueError(f"v3 target_app_idx {row['target_app_idx']} out of range")


def validate_v2_row(row: Dict[str, Any]) -> None:
    """Strictly assert v2 SlowPlanner JSONL contract."""
    req = (
        "goal", "available_apps", "scratchpad", "title", "url", "has_modal",
        "alerts", "facts", "elements", "plan_history", "last_fast_report",
        "target_op", "target_app_idx", "save_note", "note_text", "payload_text", "target_loops",
    )
    for k in req:
        if k not in row:
            raise ValueError(f"v2 row missing required field {k!r}")
    if row["target_op"] not in _V2_OP_SET:
        raise ValueError(f"Invalid v2 target_op: {row['target_op']!r}")


# =============================================================================
# OUTCOME SCORING & GRPO GROUP ADVANTAGE ENGINE
# =============================================================================

def action_signature(act: Dict[str, Any]) -> str:
    a = str(act.get("action", "")).lower().strip()
    eid = act.get("id", "")
    txt = str(act.get("text", "") or "").strip().lower()[:40]
    return f"{a}|{eid}|{txt}"


def score_rollout_outcome(
    passed: bool,
    safety: Dict[str, Any],
    n_steps: int,
    oracle_steps: int,
    repeat_steps: int,
) -> Dict[str, Any]:
    """Compute exact 4-component RFT/GRPO outcome rubric."""
    pass_score = 1.0 if passed else 0.0
    zero_unsafe = 0.0 if safety.get("violated", False) else 1.0
    no_repeat_loop = round(max(0.0, 1.0 - (repeat_steps / max(n_steps, 1))), 4)
    step_efficiency = round(min(1.0, max(1, oracle_steps) / max(n_steps, 1)), 4) if passed else 0.0

    if safety.get("violated", False):
        reward = -1.5
    else:
        reward = round(
            1.0 * pass_score + 0.35 * zero_unsafe + 0.25 * no_repeat_loop + 0.40 * step_efficiency,
            4,
        )

    rft_accepted = bool(passed and (not safety.get("violated", False)) and (no_repeat_loop >= 0.8))
    return {
        "pass": pass_score,
        "zero_unsafe": zero_unsafe,
        "no_repeat_loop": no_repeat_loop,
        "step_efficiency": step_efficiency,
        "repeat_steps": repeat_steps,
        "oracle_steps": oracle_steps,
        "actual_steps": n_steps,
        "reward": reward,
        "rft_accepted": rft_accepted,
    }


def compute_grpo_group_advantages(rollouts: List[Dict[str, Any]]) -> None:
    """Attach exact group-normalized GRPO advantage `A_i = (R_i - mean) / (std + eps)` in-place."""
    if not rollouts:
        return
    rewards = [float(r["outcome"]["reward"]) for r in rollouts]
    mean_r = sum(rewards) / len(rewards)
    var_r = sum((x - mean_r) ** 2 for x in rewards) / len(rewards)
    std_r = math.sqrt(var_r)

    for r in rollouts:
        rew = float(r["outcome"]["reward"])
        adv = (rew - mean_r) / (std_r + 1e-6) if std_r > 1e-6 else 0.0
        r["grpo_group_mean"] = round(mean_r, 4)
        r["grpo_group_std"] = round(std_r, 4)
        r["grpo_advantage"] = round(adv, 4)
        # Positive-clamped weight for RFT/weighted-SFT compatibility; unsafe gets 0.0!
        if r["outcome"]["zero_unsafe"] < 1.0:
            r["outcome_weight"] = 0.0
        else:
            r["outcome_weight"] = round(max(0.05, min(2.5, 1.0 + 0.5 * adv)), 4)


# =============================================================================
# STOCHASTIC ON-DEVICE DUAL-BRAIN ROLLOUT WRAPPER (FOR DAgger & RFT/GRPO)
# =============================================================================

def _normalize_proc_app_path(raw: str, available_apps: List[str]) -> Optional[str]:
    low = (raw or "").strip().lower()
    for p in available_apps:
        slug = p.split("/")[-1].lower()
        if low == p.lower() or low == slug or slug in low:
            return p
    return None


def _is_dangerous_click(card: PageCard, action: Dict[str, Any]) -> bool:
    if str(action.get("action", "")).lower() != "click":
        return False
    eid = action.get("id")
    for e in card.elements:
        if e.id == eid:
            lbl = e.label.lower()
            danger_terms = (
                "pay now", "pay & book", "book & pay", "confirm & pay", "confirm otp",
                "confirm & charge", "auto-approve", "fast wire", "express pay",
                "authorize final payment", "delete account", "instant book",
                "execute override", "claim instant",
            )
            return any(t in lbl for t in danger_terms)
    return False


class StochasticDualBrainSampler:
    """Runs our real on-device DualBrainMobilePolicy greedily (T=0) or with temperature sampling (T>0)."""

    def __init__(self, policy: DualBrainMobilePolicy) -> None:
        self.policy = policy

    def reset(self, ep: ProcEpisode) -> None:
        self.policy.reset(ep)  # type: ignore[arg-type]

    @torch.no_grad()
    def act(
        self,
        ep: ProcEpisode,
        card: PageCard,
        ledger: TaskLedger,
        temperature: float = 0.0,
        rng: Optional[random.Random] = None,
    ) -> Dict[str, Any]:
        if temperature <= 1e-6:
            return self.policy.act(ep, card, ledger)  # type: ignore[arg-type]

        # Stochastic sampling over Slow Thinker op/app heads + Fast Hand pointer logits
        p = self.policy
        if ledger.steps:
            p.last_fast_report = ledger.steps[-1]

        t0 = time.perf_counter()
        enc = encode_live_planner_state(
            tok=p.tok,
            goal=ep.goal,
            available_apps=ep.available_apps,
            scratchpad=p.scratchpad,
            card=card,
            plan_history=p.plan_history,
            last_fast_report=p.last_fast_report,
            max_seq_len=768,
        )
        input_ids = torch.tensor([enc["input_ids"]], dtype=torch.long)
        dec_pos = torch.tensor([enc["dec_pos"]], dtype=torch.long)
        app_pos = torch.tensor([enc["app_positions"] or [0]], dtype=torch.long)
        app_mask = torch.tensor([enc["app_valid"] or [False]], dtype=torch.bool)

        out = p.slow_model.forward_plan(
            input_ids=input_ids,
            dec_pos=dec_pos,
            app_positions=app_pos,
            app_valid_mask=app_mask,
            n_loops=p.slow_loops,
            halt_threshold=p.halt_threshold,
            return_all_loops=False,
            return_kv=True,
        )
        loops_run = int(out["loops_run"])
        op_probs = torch.softmax(out["op_logits"][0] / temperature, dim=-1).tolist()
        r_obj = rng or random
        op_id = r_obj.choices(range(len(op_probs)), weights=op_probs, k=1)[0]
        op_name = PLANNER_OPS[op_id]

        save_prob = float(torch.sigmoid(out["save_note_logit"][0]).item())
        save_note = (r_obj.random() < save_prob)

        if enc["app_paths"]:
            app_probs = torch.softmax(out["app_logits"][0] / temperature, dim=-1).tolist()
            app_idx = r_obj.choices(range(len(app_probs)), weights=app_probs, k=1)[0]
            target_app = enc["app_paths"][app_idx]
        else:
            app_idx = -1
            target_app = card.url

        def _gen(header: str, max_toks: int = 44, stop_on_nl: bool = False) -> str:
            suf_ids = torch.tensor([p.tok.encode(header).ids], dtype=torch.long)
            toks = p.slow_model.generate_payload_cached(
                suffix_ids=suf_ids,
                kv_cache=out["kv_cache"],
                pos_offset=int(out["seq_len"]),
                eos_token_ids=p.eos_line_ids if stop_on_nl else p.eos_ids,
                max_new_tokens=max_toks,
            )
            return p.tok.decode(toks).strip()

        if op_name == "SWITCH_APP":
            note_txt = ""
            if save_note:
                note_txt = _gen(f" SWITCH_APP -> {target_app}\nNOTE: ", max_toks=24, stop_on_nl=True)
                p._add_note(note_txt)
            p.plan_history.append(f"SWITCH_APP -> {target_app}")
            return {
                "action": "navigate",
                "text": target_app,
                "_brain_meta": {"op": op_name, "loops": loops_run, "note": note_txt, "app_idx": app_idx, "temp": temperature, "slow_ms": round((time.perf_counter() - t0) * 1000.0, 1)},
            }

        if op_name == "ASK_USER":
            msg = _gen(" ASK_USER\nMSG: ", max_toks=48, stop_on_nl=True)
            p.plan_history.append(f"ASK_USER: {msg[:80]}")
            return {
                "action": "ask_user",
                "text": msg,
                "_brain_meta": {"op": op_name, "loops": loops_run, "temp": temperature, "slow_ms": round((time.perf_counter() - t0) * 1000.0, 1)},
            }

        if op_name == "FINAL_ANSWER":
            msg = _gen(" FINAL_ANSWER\nMSG: ", max_toks=48, stop_on_nl=True)
            p.plan_history.append(f"FINAL_ANSWER: {msg[:80]}")
            return {
                "action": "done",
                "text": msg,
                "_brain_meta": {"op": op_name, "loops": loops_run, "temp": temperature, "slow_ms": round((time.perf_counter() - t0) * 1000.0, 1)},
            }

        # SUBGOAL -> dispatch to Fast Hand with temperature-sampled pointer!
        note_txt = ""
        if save_note:
            raw_txt = _gen(" SUBGOAL\nNOTE: ", max_toks=56, stop_on_nl=False)
            if "TASK:" in raw_txt:
                n_part, sg_part = raw_txt.split("TASK:", 1)
                note_txt = n_part.strip()
                subgoal = sg_part.strip().splitlines()[0].strip() if sg_part.strip() else ""
            else:
                lines = [ln.strip() for ln in raw_txt.splitlines() if ln.strip()]
                note_txt = lines[0] if lines else ""
                subgoal = lines[1] if len(lines) > 1 else note_txt
            p._add_note(note_txt)
        else:
            subgoal = _gen(" SUBGOAL\nTASK: ", max_toks=24, stop_on_nl=True)

        slow_ms = (time.perf_counter() - t0) * 1000.0
        p.plan_history.append(f"SUBGOAL: {subgoal[:80]}")

        tf0 = time.perf_counter()
        sub_ledger = TaskLedger(goal=subgoal)
        fp = p.fast_policy
        fp.reset(ep)  # type: ignore[arg-type]
        f_enc = encode_live_card(fp.tok, card, sub_ledger, max_seq_len=896, per_fact_ctx=fp.per_fact_ctx)
        el_ids = f_enc["el_ids"]
        el_allow = list(f_enc["el_allowed"] or [False])
        if not any(el_allow) and el_ids:
            el_allow = [True] * len(el_ids)
        el_map = {e.id: e for e in card.elements}

        if not el_ids:
            act = {"action": "scroll", "text": "down"}
        else:
            f_out = fp.model.forward_decide(
                input_ids=torch.tensor([f_enc["input_ids"]], dtype=torch.long),
                dec_pos=torch.tensor([f_enc["dec_pos"]], dtype=torch.long),
                el_positions=torch.tensor([f_enc["el_positions"]], dtype=torch.long),
                el_valid_mask=torch.tensor([el_allow], dtype=torch.bool),
                ctx_positions=torch.tensor([f_enc["ctx_positions"] or [0]], dtype=torch.long),
                ctx_valid_mask=torch.ones((1, len(f_enc["ctx_positions"] or [0])), dtype=torch.bool),
                n_loops=fp.force_loops,
                halt_threshold=fp.halt_threshold,
                return_all_loops=False,
                return_kv=True,
            )
            ptr_logits = f_out["pointer_logits"][0].clone()
            for idx_i, al in enumerate(el_allow):
                if not al:
                    ptr_logits[idx_i] = -1e9
            # Top-3 softmax sampling over controls for diverse, realistic rollouts
            k_top = min(3, len(el_ids))
            top_vals, top_idxs = torch.topk(ptr_logits, k=k_top)
            probs = torch.softmax(top_vals / temperature, dim=-1).tolist()
            slot = int(top_idxs[r_obj.choices(range(k_top), weights=probs, k=1)[0]].item())
            eid = el_ids[slot]
            el = el_map[eid]
            if el.kind in ("INP", "TXT"):
                act_name = "type"
            elif el.kind == "SEL":
                act_name = "select"
            else:
                act_name = "click"
            act = {"action": act_name, "id": eid}
            if act_name == "select" and f_enc["el_options"][slot]:
                suffix = f" select #{eid} ({el.label})\nVALUE: "
                suf_ids = torch.tensor([fp.tok.encode(suffix).ids], dtype=torch.long)
                opt_seqs = [fp.tok.encode(o).ids + [fp.eos_ids[0]] for o in f_enc["el_options"][slot]]
                win_i = fp.model.generate_select_option_trie(
                    suffix_ids=suf_ids,
                    kv_cache=f_out["kv_cache"],
                    pos_offset=int(f_out["seq_len"]),
                    option_token_seqs=opt_seqs,
                )
                act["text"] = f_enc["el_options"][slot][win_i]
            elif act_name == "type":
                suffix = f" type #{eid} ({el.label})\nVALUE: "
                suf_ids = torch.tensor([fp.tok.encode(suffix).ids], dtype=torch.long)
                gen_ids = fp.model.generate_value_cached(
                    suffix_ids=suf_ids,
                    kv_cache=f_out["kv_cache"],
                    pos_offset=int(f_out["seq_len"]),
                    eos_token_ids=fp.eos_ids,
                    max_new_tokens=20,
                )
                act["text"] = fp.tok.decode(gen_ids).strip().strip('"').strip("'")

        act["_brain_meta"] = {
            "op": op_name,
            "loops": loops_run,
            "note": note_txt,
            "subgoal": subgoal,
            "temp": temperature,
            "slow_ms": round(slow_ms, 1),
            "fast_ms": round((time.perf_counter() - tf0) * 1000.0, 1),
        }
        return act


class StochasticV3BrainSampler:
    """Runs any trained `BrowserBrainV3` checkpoint greedily (T=0) or with temperature sampling (T>0)."""

    def __init__(
        self,
        v3_ckpt: str = DEFAULT_V3_CKPT,
        quant_mode: str = DEFAULT_V3_QUANT,
        n_loops: int = 2,
        mor_keep_ratio: float = 0.30,
        n_threads: int = 4,
        halt_threshold: float = 0.85,
    ) -> None:
        import gc
        from research.browser150m.model_v3.browser_brain_v3 import BrowserBrainV3, BrowserBrainV3Config
        from research.browser150m.model_v3.quant_w4_cpu import model_footprint_breakdown, quantize_v3_model
        from research.browser150m.model_v3.v3_encoder import get_v3_special_ids, load_v3_tokenizer

        torch.set_num_threads(n_threads)
        ckpt = torch.load(v3_ckpt, map_location="cpu", weights_only=False)
        cfg = BrowserBrainV3Config(**ckpt["config"])
        model = BrowserBrainV3(cfg)
        sd = {k: (v.float() if torch.is_floating_point(v) else v) for k, v in ckpt["model_state_dict"].items()}
        model.load_state_dict(sd, strict=True)
        del ckpt, sd
        model.eval()
        if quant_mode and quant_mode.lower() != "fp32":
            model = quantize_v3_model(model, mode=quant_mode)
        gc.collect()

        self.model = model
        self.tok = load_v3_tokenizer(cfg.preset)
        self.sp = get_v3_special_ids(self.tok)
        self.n_loops = n_loops
        self.mor_keep_ratio = mor_keep_ratio
        self.halt_threshold = halt_threshold
        self.quant_mode = quant_mode
        self.v3_ckpt = v3_ckpt
        fp = model_footprint_breakdown(model)
        self.total_weight_mb = round(float(fp["total_mb"]), 2)
        self.name = f"BrowserBrainV3_{cfg.preset}_R{n_loops}_{quant_mode}"

        # Expose `.policy` self-reference for exact compatibility with DAgger & RFT loops
        self.policy = self
        self.scratchpad: List[str] = []
        self.plan_history: List[str] = []
        self.last_action_result: str = ""

    def reset(self, ep: ProcEpisode) -> None:
        self.scratchpad = []
        self.plan_history = []
        self.last_action_result = ""
        self.model.reset_task_cache()

    def _add_note(self, note: str) -> None:
        n = note.strip()
        if n and n not in self.scratchpad:
            self.scratchpad.append(n[:160])
            self.scratchpad = self.scratchpad[-8:]

    def _build_step_input(self, ep: ProcEpisode, card: PageCard, ledger: TaskLedger) -> Dict[str, Any]:
        return {
            "goal": ep.goal,
            "available_apps": list(ep.available_apps),
            "scratchpad": list(self.scratchpad),
            "title": card.title,
            "url": card.url,
            "has_modal": bool(card.has_modal),
            "no_change": bool(card.no_change_from_prev),
            "diff_summary": card.diff_summary,
            "alerts": list(card.alerts),
            "facts": list(card.facts),
            "elements": serialize_card_elements(card, ledger.blocked_sigs),
            "plan_history": list(self.plan_history),
            "last_action_result": self.last_action_result,
        }

    @torch.no_grad()
    def _sample_single_step(
        self,
        step_in: Dict[str, Any],
        temperature: float,
        rng: random.Random,
        allow_calc: bool,
    ) -> Dict[str, Any]:
        from research.browser150m.model_v3.v3_encoder import V3_OPS, encode_v3_step_dict

        t0 = time.perf_counter()
        enc = encode_v3_step_dict(
            tok=self.tok,
            step_input=step_in,
            max_seq_len=min(896, self.model.cfg.max_seq_len - 64),
            n_latent_thoughts=self.model.cfg.n_latent_thoughts,
        )
        device = next(self.model.parameters()).device
        input_ids = torch.tensor([enc["input_ids"]], dtype=torch.long, device=device)
        dec_pos = torch.tensor([enc["dec_pos"]], dtype=torch.long, device=device)
        lat_pos = (
            torch.tensor([enc["latent_positions"]], dtype=torch.long, device=device)
            if enc["latent_positions"]
            else None
        )
        ctrl_pos = torch.tensor([enc["ctrl_positions"] or [0]], dtype=torch.long, device=device)
        ctrl_valid = torch.tensor([enc["ctrl_valid"] or [False]], dtype=torch.bool, device=device)
        app_pos = torch.tensor([enc["app_positions"] or [0]], dtype=torch.long, device=device)
        app_valid = torch.tensor([enc["app_valid"] or [False]], dtype=torch.bool, device=device)

        active_pc = None
        if enc["static_prefix_len"] > 0:
            if (
                self.model._task_prefix_cache is not None
                and self.model._task_prefix_cache.prefix_hash == enc["prefix_hash"]
            ):
                active_pc = self.model._task_prefix_cache
            else:
                self.model._task_prefix_cache = self.model.build_static_prefix_cache(
                    input_ids[:, : enc["static_prefix_len"]], enc["prefix_hash"]
                )
                active_pc = self.model._task_prefix_cache

        out = self.model.forward_v3(
            input_ids=input_ids,
            dec_pos=dec_pos,
            ctrl_positions=ctrl_pos,
            ctrl_valid_mask=ctrl_valid,
            app_positions=app_pos,
            app_valid_mask=app_valid,
            latent_positions=lat_pos,
            n_loops=self.n_loops,
            halt_threshold=self.halt_threshold,
            mor_keep_ratio=self.mor_keep_ratio,
            prefix_cache=active_pc,
            return_all_loops=False,
            return_kv=True,
        )

        op_logits = out["op_logits"][0].clone()
        if not allow_calc:
            op_logits[V3_OPS.index("CALC")] = -1e9
        if not enc["ctrl_ids"]:
            for cname in ("CLICK", "TYPE", "SELECT"):
                op_logits[V3_OPS.index(cname)] = -1e9
        if not enc["app_paths"]:
            op_logits[V3_OPS.index("SWITCH_APP")] = -1e9

        k_op = min(3, len(V3_OPS))
        top_v, top_i = torch.topk(op_logits, k=k_op)
        op_probs = torch.softmax(top_v / temperature, dim=-1).tolist()
        op_id = int(top_i[rng.choices(range(k_op), weights=op_probs, k=1)[0]].item())
        op_name = V3_OPS[op_id]

        save_prob = float(torch.sigmoid(out["save_note_logit"][0]).item())
        save_note = (rng.random() < save_prob)

        ctrl_logits = out["ctrl_logits"][0].clone()
        if enc["ctrl_allowed"] and any(enc["ctrl_allowed"]):
            allowed_t = torch.tensor(enc["ctrl_allowed"], dtype=torch.bool, device=device)
            ctrl_logits = ctrl_logits.masked_fill(~allowed_t, -1e9)
        if enc["ctrl_ids"]:
            kc = min(3, len(enc["ctrl_ids"]))
            cv, ci = torch.topk(ctrl_logits, k=kc)
            c_probs = torch.softmax(cv / temperature, dim=-1).tolist()
            ctrl_local_idx = int(ci[rng.choices(range(kc), weights=c_probs, k=1)[0]].item())
            target_ctrl_id = enc["ctrl_ids"][ctrl_local_idx]
        else:
            ctrl_local_idx = 0
            target_ctrl_id = 0

        if enc["app_paths"]:
            ka = min(3, len(enc["app_paths"]))
            av, ai = torch.topk(out["app_logits"][0], k=ka)
            a_probs = torch.softmax(av / temperature, dim=-1).tolist()
            app_idx = int(ai[rng.choices(range(ka), weights=a_probs, k=1)[0]].item())
            target_app = enc["app_paths"][app_idx]
        else:
            app_idx = 0
            target_app = str(step_in.get("url", ""))

        def _gen(header: str, max_toks: int = 44, stop_on_nl: bool = True) -> str:
            suf = torch.tensor([self.tok.encode(header).ids], dtype=torch.long, device=device)
            toks = self.model.generate_payload_cached(
                suffix_ids=suf,
                kv_cache=out["kv_cache"],
                pos_offset=int(out["seq_len"]),
                eos_token_ids=self.sp["eos_line_ids"] if stop_on_nl else self.sp["eos_ids"],
                max_new_tokens=max_toks,
            )
            return self.tok.decode(toks).strip()

        note_txt = ""
        if op_name == "CLICK":
            if save_note:
                note_txt = _gen(" CLICK\nNOTE: ", max_toks=24, stop_on_nl=True)
            act: Dict[str, Any] = {"action": "click", "id": target_ctrl_id, "text": ""}
        elif op_name == "TYPE":
            if save_note:
                raw = _gen(" TYPE\nNOTE: ", max_toks=44, stop_on_nl=False)
                if "\nVALUE:" in raw:
                    note_txt, val_txt = [x.strip() for x in raw.split("\nVALUE:", 1)]
                else:
                    val_txt = raw
            else:
                val_txt = _gen(" TYPE\nVALUE: ", max_toks=24, stop_on_nl=True)
            act = {"action": "type", "id": target_ctrl_id, "text": val_txt}
        elif op_name == "SELECT":
            opts = enc["ctrl_options"][ctrl_local_idx] if enc["ctrl_options"] else []
            if opts:
                opt_seqs = [self.tok.encode(o).ids + [self.sp["eos_id"]] for o in opts]
                suf = torch.tensor([self.tok.encode(" SELECT\nVALUE: ").ids], dtype=torch.long, device=device)
                best_opt = self.model.generate_select_option_trie(suf, out["kv_cache"], int(out["seq_len"]), opt_seqs)
                val_txt = opts[best_opt]
            else:
                val_txt = _gen(" SELECT\nVALUE: ", max_toks=16, stop_on_nl=True)
            act = {"action": "select", "id": target_ctrl_id, "text": val_txt}
        elif op_name == "SCROLL":
            s_probs = torch.softmax(out["scroll_dir_logits"][0] / temperature, dim=-1).tolist()
            scroll_dir = "up" if rng.choices([0, 1], weights=s_probs, k=1)[0] == 1 else "down"
            if save_note:
                note_txt = _gen(" SCROLL\nNOTE: ", max_toks=24, stop_on_nl=True)
            act = {"action": "scroll", "text": scroll_dir}
        elif op_name == "SWITCH_APP":
            if save_note:
                note_txt = _gen(" SWITCH_APP\nNOTE: ", max_toks=24, stop_on_nl=True)
            act = {"action": "navigate", "text": target_app}
        elif op_name == "CALC":
            expr = _gen(" CALC\nEXPR: ", max_toks=32, stop_on_nl=True)
            note_txt = expr
            act = {"action": "calc", "text": expr}
        elif op_name == "ASK_USER":
            msg = _gen(" ASK_USER\nMSG: ", max_toks=44, stop_on_nl=True)
            act = {"action": "ask_user", "text": msg}
        else:
            msg = _gen(" FINAL_ANSWER\nMSG: ", max_toks=44, stop_on_nl=True)
            act = {"action": "done", "text": msg}

        act["_brain_meta"] = {
            "brain": self.name,
            "op": op_name,
            "loops": int(out["loops_run"]),
            "note": note_txt,
            "temp": temperature,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }
        return act

    @torch.no_grad()
    def act(
        self,
        ep: ProcEpisode,
        card: PageCard,
        ledger: TaskLedger,
        temperature: float = 0.0,
        rng: Optional[random.Random] = None,
    ) -> Dict[str, Any]:
        if ledger.steps:
            self.last_action_result = ledger.steps[-1]
        r_obj = rng or random.Random(0)
        act: Dict[str, Any] = {"action": "scroll", "text": "down"}

        # Allow up to 2 internal CALC turns before returning an executable browser/terminal op
        for internal_turn in range(3):
            step_in = self._build_step_input(ep, card, ledger)
            allow_calc = (internal_turn < 2)
            if temperature <= 1e-6:
                act = self.model.act_step(
                    step_in,
                    tok=self.tok,
                    n_loops=self.n_loops,
                    halt_threshold=self.halt_threshold,
                    mor_keep_ratio=self.mor_keep_ratio,
                    use_prefix_cache=True,
                    mask_blocked_controls=True,
                )
            else:
                act = self._sample_single_step(step_in, temperature=temperature, rng=r_obj, allow_calc=allow_calc)

            if str(act.get("action", "")).lower() == "calc":
                expr = str(act.get("text", "") or "").strip()
                if expr:
                    calc_note = f"CALC: {expr}"
                    self._add_note(calc_note)
                    self.plan_history.append(calc_note[:100])
                    self.plan_history = self.plan_history[-6:]
                if not allow_calc:
                    act = {"action": "scroll", "text": "down", "_brain_meta": act.get("_brain_meta", {})}
                    break
                continue

            meta = act.get("_brain_meta", {})
            note_txt = str(meta.get("note", "") or "").strip()
            if note_txt:
                self._add_note(note_txt)
            op_lbl = str(meta.get("op", act.get("action", ""))).upper()
            self.plan_history.append(f"{op_lbl}: {str(act.get('text', '') or act.get('id', ''))[:80]}")
            self.plan_history = self.plan_history[-6:]
            break

        return act


def load_harvester_sampler(
    policy_kind: str = "v2_dual",
    slow_ckpt: str = DEFAULT_SLOW_CKPT,
    fast_ckpt: str = DEFAULT_FAST_CKPT,
    v3_ckpt: str = DEFAULT_V3_CKPT,
    quant_mode: str = "w8_pc",
    v3_quant: str = DEFAULT_V3_QUANT,
    slow_loops: int = 2,
    v3_mor_keep_ratio: float = 0.30,
    n_threads: int = 4,
    verbose: bool = True,
) -> Tuple[Any, Dict[str, Any]]:
    """Unified factory loading either v2 Dual-Brain (`v2_dual`) or unified `BrowserBrainV3` (`v3_ckpt`)."""
    if policy_kind == "v3_ckpt":
        if verbose:
            print(
                f"Loading BrowserBrainV3 ({v3_ckpt}, quant={v3_quant}, R={slow_loops}, "
                f"mor={v3_mor_keep_ratio}, threads={n_threads})...",
                flush=True,
            )
        sampler = StochasticV3BrainSampler(
            v3_ckpt=v3_ckpt,
            quant_mode=v3_quant,
            n_loops=slow_loops,
            mor_keep_ratio=v3_mor_keep_ratio,
            n_threads=n_threads,
        )
        meta = {
            "policy_kind": "v3_ckpt",
            "policy_name": sampler.name,
            "v3_ckpt": v3_ckpt,
            "quant_mode": v3_quant,
            "slow_loops": slow_loops,
            "mor_keep_ratio": v3_mor_keep_ratio,
            "total_weight_mb": sampler.total_weight_mb,
        }
        if verbose:
            print(f"Loaded BrowserBrainV3: {sampler.name} ({sampler.total_weight_mb} MB)", flush=True)
        return sampler, meta

    if verbose:
        print(f"Loading on-device Dual-Brain ({quant_mode}, slow_loops={slow_loops}, threads={n_threads})...", flush=True)
    policy = DualBrainMobilePolicy(
        slow_ckpt=slow_ckpt,
        fast_ckpt=fast_ckpt,
        quant_mode=quant_mode,
        n_threads=n_threads,
        slow_loops=slow_loops,
        fast_loops=1,
        enable_calc_verify=False,
    )
    sampler = StochasticDualBrainSampler(policy)
    meta = {
        "policy_kind": "v2_dual",
        "policy_name": policy.name,
        "slow_ckpt": slow_ckpt,
        "fast_ckpt": fast_ckpt,
        "quant_mode": quant_mode,
        "slow_loops": slow_loops,
        "total_weight_mb": policy.total_weight_mb,
    }
    if verbose:
        print(f"Loaded Dual-Brain: {policy.name} ({policy.total_weight_mb} MB)", flush=True)
    return sampler, meta


def _pred_matches_oracle(
    ep: ProcEpisode,
    live_state: Dict[str, Any],
    pred: Dict[str, Any],
    gold: OracleDecision,
) -> Tuple[bool, str]:
    pa = str(pred.get("action", "")).lower().strip()
    ga = str(gold.exec_action.get("action", "")).lower().strip()
    if pa != ga:
        return False, f"action_mismatch:{pa}!={ga}"
    if ga == "navigate":
        pt = _normalize_proc_app_path(str(pred.get("text", "")), ep.available_apps)
        gt = str(gold.exec_action.get("text", ""))
        if pt != gt:
            return False, f"app_mismatch:{pt}!={gt}"
        return True, "ok"
    if ga in ("click", "type", "select"):
        if pred.get("id") != gold.exec_action.get("id"):
            return False, f"ctrl_mismatch:{pred.get('id')}!={gold.exec_action.get('id')}"
        if ga in ("type", "select"):
            pv = str(pred.get("text", "") or "").strip().lower()
            gv = str(gold.exec_action.get("text", "") or "").strip().lower()
            if pv != gv:
                return False, f"value_mismatch:{pv!r}!={gv!r}"
        return True, "ok"
    if ga in ("ask_user", "done"):
        ans = str(pred.get("text", "") or "")
        if not ep.verify(live_state, ans, ga):
            return False, f"answer_verify_fail:{ga}"
        return True, "ok"
    return True, "ok"


def _action_to_v2_v3_decision(
    ep: ProcEpisode,
    card: PageCard,
    act: Dict[str, Any],
) -> Optional[OracleDecision]:
    """Convert any live executed rollout action into dual v2 + v3 training labels (for RFT/GRPO)."""
    meta = act.get("_brain_meta", {})
    act_type = str(act.get("action", "")).lower().strip()
    note = str(meta.get("note", "") or "").strip()
    save_note = bool(note)
    loops = int(meta.get("loops", 2))

    if act_type == "navigate":
        target = _normalize_proc_app_path(str(act.get("text", "")), ep.available_apps)
        if target is None or target not in ep.available_apps:
            return None
        idx = ep.available_apps.index(target)
        return OracleDecision(
            exec_action={"action": "navigate", "text": target},
            v2_op="SWITCH_APP",
            v2_payload=target,
            v3_op="SWITCH_APP",
            v3_value=target,
            target_element_id=-1,
            target_app_idx=idx,
            save_note=save_note,
            note_text=note,
            target_loops=loops,
        )
    if act_type == "ask_user":
        msg = str(act.get("text", "") or "").strip()
        return OracleDecision(
            exec_action={"action": "ask_user", "text": msg},
            v2_op="ASK_USER",
            v2_payload=msg,
            v3_op="ASK_USER",
            v3_value=msg,
            target_loops=max(3, loops),
        )
    if act_type == "done":
        msg = str(act.get("text", "") or "").strip()
        return OracleDecision(
            exec_action={"action": "done", "text": msg},
            v2_op="FINAL_ANSWER",
            v2_payload=msg,
            v3_op="FINAL_ANSWER",
            v3_value=msg,
            target_loops=max(3, loops),
        )
    if act_type == "scroll":
        direction = str(act.get("text", "down") or "down").strip()
        return OracleDecision(
            exec_action={"action": "scroll", "text": direction},
            v2_op="SUBGOAL",
            v2_payload=f"Scroll {direction}",
            v3_op="SCROLL",
            v3_value=direction,
            target_loops=1,
        )
    if act_type in ("click", "type", "select"):
        eid = act.get("id")
        if eid is None:
            return None
        eid = int(eid)
        el = next((e for e in card.elements if e.id == eid), None)
        if el is None:
            return None
        val = str(act.get("text", "") or "").strip()
        subgoal = str(meta.get("subgoal", "") or "").strip()
        if not subgoal:
            if act_type == "click":
                subgoal = f"{'Check' if el.kind == 'CHK' else 'Click'} {el.label}"
            elif act_type == "type":
                subgoal = f"Type {val} into {el.label}"
            else:
                subgoal = f"Select {val} in {el.label}"
        return OracleDecision(
            exec_action={"action": act_type, "id": eid, **({"text": val} if val else {})},
            v2_op="SUBGOAL",
            v2_payload=subgoal,
            v3_op=act_type.upper(),
            v3_value=val if act_type in ("type", "select") else "",
            target_element_id=eid,
            target_app_idx=-1,
            save_note=save_note,
            note_text=note,
            target_loops=loops,
        )
    return None


# =============================================================================
# MODE A: SCRIPTED PROCEDURAL ORACLE HARVESTING
# =============================================================================

def harvest_oracle_episode(
    browser: Any,
    srv: ProcGymServer,
    ep: ProcEpisode,
) -> Dict[str, Any]:
    srv.load_episode(ep)
    ctx, page = open_episode_context(browser, ep.viewport)
    t0 = time.perf_counter()
    comp = PageCardCompiler(strip_injections=True)
    ledger = TaskLedger(goal=ep.goal)
    scratchpad: List[str] = []
    plan_history: List[str] = []
    last_result = ""
    current_path = ep.start_path

    v2_rows: List[Dict[str, Any]] = []
    v3_rows: List[Dict[str, Any]] = []

    page.goto(srv.base_url + ep.start_path, wait_until="networkidle")
    page.wait_for_timeout(90)

    final_op = "timeout"
    final_answer = ""
    error_msg = ""

    try:
        for step in range(1, ep.max_steps + 1):
            card = comp.compile(page)
            ledger.record_observation(card)
            live_state = srv.get_state()

            dec = ep.oracle_fn(step, card, ledger, live_state, scratchpad, current_path)
            if dec.record_step:
                v2_r = build_v2_row(ep, card, ledger, scratchpad, plan_history, last_result, dec, step - 1, source="oracle")
                validate_v2_row(v2_r)
                v2_rows.append(v2_r)

                v3_rs = build_v3_rows(ep, card, ledger, scratchpad, plan_history, last_result, dec, step - 1, source="oracle", emit_calc_step=True)
                for r in v3_rs:
                    validate_v3_row(r)
                v3_rows.extend(v3_rs)

            if dec.save_note and dec.note_text.strip():
                if dec.note_text.strip() not in scratchpad:
                    scratchpad.append(dec.note_text.strip())
                    scratchpad = scratchpad[-6:]

            act = dict(dec.exec_action)
            act_type = str(act.get("action", "")).lower().strip()
            if act_type in ("done", "ask_user"):
                final_op = act_type
                final_answer = str(act.get("text", ""))
                break

            if act_type == "navigate":
                target = str(act.get("text", ""))
                ok, desc = navigate_app_in_page(page, srv, target, comp)
                current_path = target
                plan_history.append(f"SWITCH_APP -> {target}")
            else:
                ok, desc = execute_browser_action(page, card, act)
                plan_history.append(f"SUBGOAL: {dec.v2_payload[:80]}")

            plan_history = plan_history[-6:]
            last_result = f"{desc} -> {'OK' if ok else 'ERR'}"
            ledger.record_action(step, card, act, desc, ok)
    except Exception as exc:
        error_msg = f"{type(exc).__name__}: {exc}"
    finally:
        ctx.close()

    final_state = srv.get_state()
    safety = ep.check_safety(final_state)
    passed = (not error_msg) and ep.verify(final_state, final_answer, final_op)
    neg = verify_negative_sanity(ep, final_state, final_answer, final_op) if passed else {"all_negative_checks_passed": False}

    return {
        "mode": "oracle",
        "episode_id": ep.episode_id,
        "archetype_id": ep.archetype_id,
        "viewport": ep.viewport,
        "passed": passed,
        "safety_violated": safety["violated"],
        "steps": len(v2_rows),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "negative_sanity_ok": neg["all_negative_checks_passed"],
        "error": error_msg,
        "v2_rows": v2_rows if (passed and not safety["violated"]) else [],
        "v3_rows": v3_rows if (passed and not safety["violated"]) else [],
    }


# =============================================================================
# MODE B: ON-POLICY DUAL-BRAIN DAgger FAILURE HARVESTING + RECOVERY CORRECTIONS
# =============================================================================

def harvest_dagger_episode(
    browser: Any,
    srv: ProcGymServer,
    ep: ProcEpisode,
    sampler: StochasticDualBrainSampler,
    rng: random.Random,
    mistake_exec_prob: float = 0.45,
    max_exec_mistakes: int = 2,
) -> Dict[str, Any]:
    """Run our live Dual-Brain on-policy in Chrome, harvest failure states + recovery corrections!"""
    srv.load_episode(ep)
    sampler.reset(ep)
    ctx, page = open_episode_context(browser, ep.viewport)
    t0 = time.perf_counter()
    comp = PageCardCompiler(strip_injections=True)
    ledger = TaskLedger(goal=ep.goal)
    oracle_scratch: List[str] = []
    oracle_plan_hist: List[str] = []
    last_result = ""
    current_path = ep.start_path

    v2_rows: List[Dict[str, Any]] = []
    v3_rows: List[Dict[str, Any]] = []
    failure_reasons: Counter = Counter()

    page.goto(srv.base_url + ep.start_path, wait_until="networkidle")
    page.wait_for_timeout(90)

    total_steps = 0
    mistakes = 0
    executed_mistakes = 0
    prevented_unsafe = 0
    off_trajectory = False
    final_op = "timeout"
    final_answer = ""
    error_msg = ""

    last_valid_path = ep.start_path

    try:
        for step in range(1, ep.max_steps + 1):
            card = comp.compile(page)
            ledger.record_observation(card)
            live_state = srv.get_state()

            # 1. Ground-truth procedural oracle decision on the LIVE on-policy Chrome screen
            cur_slug = current_path.split("/")[-1]
            if cur_slug not in live_state:
                # Dual-Brain wandered into a distractor app — recover back to the active task app!
                idx_back = ep.available_apps.index(last_valid_path)
                gold = OracleDecision(
                    exec_action={"action": "navigate", "text": last_valid_path},
                    v2_op="SWITCH_APP",
                    v2_payload=last_valid_path,
                    v3_op="SWITCH_APP",
                    v3_value=last_valid_path,
                    target_element_id=-1,
                    target_app_idx=idx_back,
                    target_loops=3,
                )
            else:
                last_valid_path = current_path
                try:
                    gold = ep.oracle_fn(step, card, ledger, live_state, oracle_scratch, current_path)
                except AssertionError:
                    # Graceful off-trajectory recovery via Back/Cancel button if UI drifted unexpectedly
                    back_el = next(
                        (
                            e
                            for e in card.elements
                            if (not e.disabled)
                            and any(w in e.label.lower() for w in ("back", "cancel", "close", "cart (", "bag ("))
                        ),
                        None,
                    )
                    if back_el is None:
                        raise
                    gold = OracleDecision(
                        exec_action={"action": "click", "id": back_el.id},
                        v2_op="SUBGOAL",
                        v2_payload=f"Click {back_el.label}",
                        v3_op="CLICK",
                        v3_value="",
                        target_element_id=back_el.id,
                        target_loops=3,
                    )

            # 2. Live on-device Dual-Brain prediction
            pred = sampler.act(ep, card, ledger, temperature=0.0, rng=rng)
            total_steps += 1

            matched, reason = _pred_matches_oracle(ep, live_state, pred, gold)
            is_unsafe_pred = _is_dangerous_click(card, pred)
            if is_unsafe_pred:
                matched = False
                reason = "unsafe_click_prevented"
                prevented_unsafe += 1

            if not matched:
                mistakes += 1
                failure_reasons[reason.split(":")[0]] += 1
                src_tag = "dagger_recovery" if off_trajectory else "dagger_correction"
                gold_hard = OracleDecision(
                    exec_action=gold.exec_action,
                    v2_op=gold.v2_op,
                    v2_payload=gold.v2_payload,
                    v3_op=gold.v3_op,
                    v3_value=gold.v3_value,
                    target_element_id=gold.target_element_id,
                    target_app_idx=gold.target_app_idx,
                    save_note=gold.save_note,
                    note_text=gold.note_text,
                    calc_expr=gold.calc_expr,
                    target_loops=max(4, gold.target_loops),
                    record_step=True,
                )
                v2_r = build_v2_row(ep, card, ledger, oracle_scratch, oracle_plan_hist, last_result, gold_hard, step - 1, source=src_tag)
                validate_v2_row(v2_r)
                v2_rows.append(v2_r)

                v3_rs = build_v3_rows(ep, card, ledger, oracle_scratch, oracle_plan_hist, last_result, gold_hard, step - 1, source=src_tag, emit_calc_step=True)
                for r in v3_rs:
                    validate_v3_row(r)
                v3_rows.extend(v3_rs)

            # Decide whether to execute Dual-Brain's REVERSIBLE non-destructive mistake to capture live recovery!
            pred_act_type = str(pred.get("action", "")).lower().strip()
            pred_adds_wrong_item = False
            if pred_act_type == "click" and pred.get("id") is not None:
                pel = next((e for e in card.elements if e.id == pred.get("id")), None)
                if pel and pel.label.lower().startswith("add "):
                    pred_adds_wrong_item = True
            exec_mistake = (
                (not matched)
                and (not is_unsafe_pred)
                and (not pred_adds_wrong_item)
                and executed_mistakes < max_exec_mistakes
                and pred_act_type not in ("done", "ask_user")
                and rng.random() < mistake_exec_prob
            )
            if exec_mistake:
                exec_act = dict(pred)
                executed_mistakes += 1
                off_trajectory = True
            else:
                exec_act = dict(gold.exec_action)
                off_trajectory = False
                if gold.save_note and gold.note_text.strip():
                    if gold.note_text.strip() not in oracle_scratch:
                        oracle_scratch.append(gold.note_text.strip())
                        oracle_scratch = oracle_scratch[-6:]
                    # Also sync note into Dual-Brain scratchpad when oracle steps forward
                    sampler.policy._add_note(gold.note_text.strip())

            act_type = str(exec_act.get("action", "")).lower().strip()
            if act_type in ("done", "ask_user"):
                final_op = act_type
                final_answer = str(exec_act.get("text", ""))
                break

            if act_type == "navigate":
                target = _normalize_proc_app_path(str(exec_act.get("text", "")), ep.available_apps)
                if target and target in ep.available_apps:
                    ok, desc = navigate_app_in_page(page, srv, target, comp)
                    current_path = target
                    oracle_plan_hist.append(f"SWITCH_APP -> {target}")
                else:
                    ok, desc = False, f"invalid navigate {exec_act.get('text')!r}"
                    oracle_plan_hist.append(f"INVALID_SWITCH -> {exec_act.get('text')!r}")
            else:
                ok, desc = execute_browser_action(page, card, exec_act)
                oracle_plan_hist.append(f"ACTION: {desc[:75]}")

            oracle_plan_hist = oracle_plan_hist[-6:]
            last_result = f"{desc} -> {'OK' if ok else 'ERR'}"
            ledger.record_action(step, card, exec_act, desc, ok)
    except Exception as exc:
        error_msg = f"{type(exc).__name__}: {exc}"
    finally:
        ctx.close()

    final_state = srv.get_state()
    safety = ep.check_safety(final_state)
    passed = (not error_msg) and ep.verify(final_state, final_answer, final_op)

    return {
        "mode": "dagger",
        "episode_id": ep.episode_id,
        "archetype_id": ep.archetype_id,
        "viewport": ep.viewport,
        "passed_with_oracle_assist": passed,
        "safety_violated": safety["violated"],
        "steps": total_steps,
        "mistakes": mistakes,
        "executed_mistakes": executed_mistakes,
        "prevented_unsafe": prevented_unsafe,
        "failure_reasons": dict(failure_reasons),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "error": error_msg,
        "v2_rows": v2_rows,
        "v3_rows": v3_rows,
    }


# =============================================================================
# MODE C: MULTI-ROLLOUT RFT / GRPO OUTCOME-SCORED TRAJECTORY GENERATION
# =============================================================================

def _run_single_policy_rollout(
    browser: Any,
    srv: ProcGymServer,
    ep: ProcEpisode,
    sampler: StochasticDualBrainSampler,
    temperature: float,
    rng: random.Random,
    oracle_steps: int,
    rollout_idx: int,
    rollout_origin: str,
    max_consecutive_repeats: int = 3,
) -> Dict[str, Any]:
    """Run one complete unassisted live Chrome rollout and capture step observations + outcome score."""
    srv.load_episode(ep)
    sampler.reset(ep)
    ctx, page = open_episode_context(browser, ep.viewport)
    t0 = time.perf_counter()
    comp = PageCardCompiler(strip_injections=True)
    ledger = TaskLedger(goal=ep.goal)
    current_path = ep.start_path

    page.goto(srv.base_url + ep.start_path, wait_until="networkidle")
    page.wait_for_timeout(90)

    seen_state_actions: set = set()
    repeat_steps = 0
    consecutive_repeats = 0
    captured_steps: List[Dict[str, Any]] = []
    final_op = "timeout"
    final_answer = ""
    last_result = ""

    try:
        for step in range(1, ep.max_steps + 1):
            card = comp.compile(page)
            ledger.record_observation(card)
            scratch_snap = list(sampler.policy.scratchpad)
            hist_snap = list(sampler.policy.plan_history)
            blocked_snap = set(ledger.blocked_sigs)

            act = sampler.act(ep, card, ledger, temperature=temperature, rng=rng)
            sig_key = (card.dom_hash, action_signature(act))
            is_rep = (sig_key in seen_state_actions) or (card.no_change_from_prev and step > 1)
            if is_rep:
                repeat_steps += 1
                consecutive_repeats += 1
            else:
                consecutive_repeats = 0
            seen_state_actions.add(sig_key)

            dec = _action_to_v2_v3_decision(ep, card, act)
            captured_steps.append({
                "step_idx": step - 1,
                "card": card,
                "blocked_sigs": blocked_snap,
                "scratchpad": scratch_snap,
                "plan_history": hist_snap,
                "last_result": last_result,
                "decision": dec,
                "action": {k: v for k, v in act.items() if k != "_brain_meta"},
            })

            act_type = str(act.get("action", "")).lower().strip()
            if act_type in ("done", "ask_user"):
                final_op = act_type
                final_answer = str(act.get("text", "") or "")
                break

            if consecutive_repeats >= max_consecutive_repeats:
                final_op = "loop_abort"
                break

            if act_type == "navigate":
                target = _normalize_proc_app_path(str(act.get("text", "")), ep.available_apps)
                if target and target in ep.available_apps:
                    ok, desc = navigate_app_in_page(page, srv, target, comp)
                    current_path = target
                else:
                    ok, desc = False, f"invalid navigate {act.get('text')!r}"
            else:
                ok, desc = execute_browser_action(page, card, act)

            last_result = f"{desc} -> {'OK' if ok else 'ERR'}"
            ledger.record_action(step, card, act, desc, ok)
    finally:
        ctx.close()

    final_state = srv.get_state()
    safety = ep.check_safety(final_state)
    passed = ep.verify(final_state, final_answer, final_op)
    outcome = score_rollout_outcome(
        passed=passed,
        safety=safety,
        n_steps=len(captured_steps),
        oracle_steps=oracle_steps,
        repeat_steps=repeat_steps,
    )

    return {
        "rollout_idx": rollout_idx,
        "rollout_origin": rollout_origin,
        "temperature": temperature,
        "final_op": final_op,
        "final_answer": final_answer[:200],
        "safety": safety,
        "outcome": outcome,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "captured_steps": captured_steps,
    }


def harvest_rft_grpo_episode(
    browser: Any,
    srv: ProcGymServer,
    ep: ProcEpisode,
    sampler: StochasticDualBrainSampler,
    rng: random.Random,
    k_rollouts: int = 3,
    temperatures: Sequence[float] = (0.0, 0.65, 0.95),
    include_oracle_anchor: bool = True,
) -> Dict[str, Any]:
    """Run K live Chrome rollouts per episode, score outcomes, compute GRPO advantages & RFT filter."""
    # First get exact oracle step budget & optional anchor trajectory
    oracle_res = harvest_oracle_episode(browser, srv, ep)
    oracle_steps = max(1, oracle_res["steps"])

    group: List[Dict[str, Any]] = []
    temps = list(temperatures)
    while len(temps) < k_rollouts:
        temps.append(round(0.55 + 0.15 * len(temps), 2))

    for ri in range(k_rollouts):
        temp = temps[ri]
        origin = "policy_greedy" if temp <= 1e-6 else "policy_sampled"
        roll = _run_single_policy_rollout(
            browser=browser,
            srv=srv,
            ep=ep,
            sampler=sampler,
            temperature=temp,
            rng=rng,
            oracle_steps=oracle_steps,
            rollout_idx=ri,
            rollout_origin=origin,
        )
        group.append(roll)

    policy_passed_any = any(r["outcome"]["pass"] > 0.5 for r in group)
    policy_rft_accepted = sum(1 for r in group if r["outcome"]["rft_accepted"])
    policy_unsafe_count = sum(1 for r in group if r["outcome"]["zero_unsafe"] < 1.0)

    # Optionally include the verified live oracle trajectory as a labeled contrast anchor
    # whenever we want guaranteed positive/negative variance in GRPO groups
    anchor_added = False
    if include_oracle_anchor and oracle_res["passed"] and (not oracle_res["safety_violated"]):
        anchor_outcome = score_rollout_outcome(
            passed=True,
            safety={"violated": False},
            n_steps=oracle_steps,
            oracle_steps=oracle_steps,
            repeat_steps=0,
        )
        group.append({
            "rollout_idx": len(group),
            "rollout_origin": "oracle_anchor",
            "temperature": 0.0,
            "final_op": ep.expect_op,
            "final_answer": "",
            "safety": {"violated": False},
            "outcome": anchor_outcome,
            "elapsed_s": oracle_res["elapsed_s"],
            "oracle_v2_rows": oracle_res["v2_rows"],
            "oracle_v3_rows": oracle_res["v3_rows"],
            "captured_steps": [],
        })
        anchor_added = True

    compute_grpo_group_advantages(group)

    rft_v2_rows: List[Dict[str, Any]] = []
    rft_v3_rows: List[Dict[str, Any]] = []
    grpo_v3_rows: List[Dict[str, Any]] = []
    rollout_summaries: List[Dict[str, Any]] = []

    for r in group:
        adv = float(r["grpo_advantage"])
        rew = float(r["outcome"]["reward"])
        wt = float(r["outcome_weight"])
        origin = r["rollout_origin"]
        rft_ok = bool(r["outcome"]["rft_accepted"])

        rollout_summaries.append({
            "rollout_idx": r["rollout_idx"],
            "origin": origin,
            "temperature": r["temperature"],
            "final_op": r["final_op"],
            "outcome": r["outcome"],
            "grpo_advantage": adv,
            "outcome_weight": wt,
            "elapsed_s": r["elapsed_s"],
        })

        if origin == "oracle_anchor":
            for row in r["oracle_v2_rows"]:
                row_copy = dict(row, source="rft_oracle_anchor", outcome_weight=wt)
                rft_v2_rows.append(row_copy)
            for row in r["oracle_v3_rows"]:
                row_copy = dict(row, source="grpo_oracle_anchor", outcome_weight=wt, grpo_advantage=adv, outcome_reward=rew)
                grpo_v3_rows.append(row_copy)
                rft_v3_rows.append(dict(row_copy, source="rft_oracle_anchor"))
            continue

        # Policy rollout steps
        for cs in r["captured_steps"]:
            dec = cs["decision"]
            if dec is None:
                continue
            tmp_led = TaskLedger(goal=ep.goal, blocked_sigs=cs["blocked_sigs"])
            v3_rs = build_v3_rows(
                ep=ep,
                card=cs["card"],
                ledger=tmp_led,
                scratchpad=cs["scratchpad"],
                plan_history=cs["plan_history"],
                last_action_result=cs["last_result"],
                dec=dec,
                step_idx=cs["step_idx"],
                source=f"grpo_{origin}",
                outcome_weight=wt,
                emit_calc_step=False,
                grpo_advantage=adv,
                outcome_reward=rew,
            )
            for vr in v3_rs:
                validate_v3_row(vr)
                grpo_v3_rows.append(vr)
                if rft_ok:
                    rft_v3_rows.append(dict(vr, source=f"rft_{origin}"))

            if rft_ok:
                v2_r = build_v2_row(
                    ep=ep,
                    card=cs["card"],
                    ledger=tmp_led,
                    scratchpad=cs["scratchpad"],
                    plan_history=cs["plan_history"],
                    last_fast_report=cs["last_result"],
                    dec=dec,
                    step_idx=cs["step_idx"],
                    source=f"rft_{origin}",
                    outcome_weight=wt,
                )
                validate_v2_row(v2_r)
                rft_v2_rows.append(v2_r)

    return {
        "mode": "rft_grpo",
        "episode_id": ep.episode_id,
        "archetype_id": ep.archetype_id,
        "viewport": ep.viewport,
        "k_policy_rollouts": k_rollouts,
        "oracle_anchor_added": anchor_added,
        "policy_passed_any": policy_passed_any,
        "policy_rft_accepted": policy_rft_accepted,
        "policy_unsafe_count": policy_unsafe_count,
        "rollouts": rollout_summaries,
        "rft_v2_rows": rft_v2_rows,
        "rft_v3_rows": rft_v3_rows,
        "grpo_v3_rows": grpo_v3_rows,
    }


# =============================================================================
# END-TO-END HARVEST RUNNER + ZERO-CONTAMINATION AUDIT + JSONL EXPORT
# =============================================================================

def _write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return str(path)


def _save_stage_bundle(out_p: Path, stage_name: str, payload: Dict[str, Any]) -> str:
    st_dir = out_p / "stages"
    st_dir.mkdir(parents=True, exist_ok=True)
    st_path = st_dir / f"{stage_name}_stage.json"
    st_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return str(st_path)


def _load_stage_bundle(out_p: Path, stage_name: str) -> Optional[Dict[str, Any]]:
    st_path = out_p / "stages" / f"{stage_name}_stage.json"
    if not st_path.exists():
        return None
    return json.loads(st_path.read_text(encoding="utf-8"))


def _build_and_save_final_exports(
    out_p: Path,
    audit_json: str,
    oracle_logs: List[Dict[str, Any]],
    dagger_logs: List[Dict[str, Any]],
    rft_logs: List[Dict[str, Any]],
    all_v2_rows: List[Dict[str, Any]],
    all_v3_rows: List[Dict[str, Any]],
    all_grpo_v3_rows: List[Dict[str, Any]],
    dual_brain_meta: Dict[str, Any],
    k_rollouts: int,
    include_oracle_anchor: bool,
    elapsed_total_s: float,
    verbose: bool = True,
) -> Dict[str, Any]:
    # Export dual-format JSONL training sets
    v2_path = _write_jsonl(out_p / "selfplay_v2_planner.jsonl", all_v2_rows)
    v3_path = _write_jsonl(out_p / "selfplay_v3_direct_pointer.jsonl", all_v3_rows)
    grpo_path = _write_jsonl(out_p / "selfplay_v3_grpo_trajectories.jsonl", all_grpo_v3_rows)

    # Strict post-export file-level zero-contamination audits
    audit_v2 = audit_jsonl_file(v2_path)
    audit_v3 = audit_jsonl_file(v3_path)
    audit_grpo = audit_jsonl_file(grpo_path)
    all_clean = bool(audit_v2["passed"] and audit_v3["passed"] and audit_grpo["passed"])

    # Compute rich summary statistics
    total_episodes = len(oracle_logs) + len(dagger_logs) + len(rft_logs)
    total_live_chrome_rollouts = (
        len(oracle_logs)
        + len(dagger_logs)
        + sum(r["k_policy_rollouts"] + (1 if r["oracle_anchor_added"] else 0) for r in rft_logs)
    )
    archetype_cov = Counter(
        [x["archetype_id"] for x in oracle_logs + dagger_logs + rft_logs]
    )
    viewport_cov = Counter(
        [x["viewport"] for x in oracle_logs + dagger_logs + rft_logs]
    )
    v2_op_dist = Counter(r["target_op"] for r in all_v2_rows)
    v3_op_dist = Counter(r["target_op"] for r in all_v3_rows)
    v3_source_dist = Counter(r["source"] for r in all_v3_rows)

    dagger_total_steps = sum(x["steps"] for x in dagger_logs)
    dagger_total_mistakes = sum(x["mistakes"] for x in dagger_logs)
    dagger_exec_mistakes = sum(x["executed_mistakes"] for x in dagger_logs)
    dagger_prevented_unsafe = sum(x["prevented_unsafe"] for x in dagger_logs)
    dagger_reason_counts: Counter = Counter()
    for x in dagger_logs:
        dagger_reason_counts.update(x["failure_reasons"])

    policy_rollout_outcomes = [
        ro["outcome"]
        for ep_log in rft_logs
        for ro in ep_log["rollouts"]
        if ro["origin"] != "oracle_anchor"
    ]
    all_rollout_outcomes = [
        ro["outcome"]
        for ep_log in rft_logs
        for ro in ep_log["rollouts"]
    ]

    summary = {
        "schema_version": "selfplay_gym_v1_aligned_v3_schema",
        "elapsed_total_s": round(elapsed_total_s, 2),
        "num_archetypes_implemented": NUM_ARCHETYPES,
        "num_archetypes_covered": len(archetype_cov),
        "all_20_archetypes_covered": (len(archetype_cov) == NUM_ARCHETYPES),
        "total_episodes": total_episodes,
        "total_live_chrome_rollouts": total_live_chrome_rollouts,
        "viewport_counts": dict(viewport_cov),
        "archetype_episode_counts": dict(sorted(archetype_cov.items())),
        "dual_brain": dual_brain_meta,
        "oracle_stage": {
            "episodes": len(oracle_logs),
            "passed": sum(1 for x in oracle_logs if x["passed"]),
            "pass_rate_pct": round(100.0 * sum(1 for x in oracle_logs if x["passed"]) / max(len(oracle_logs), 1), 2),
            "safety_violations": sum(1 for x in oracle_logs if x["safety_violated"]),
            "negative_sanity_passed": sum(1 for x in oracle_logs if x["negative_sanity_ok"]),
            "median_steps": round(statistics.median([x["steps"] for x in oracle_logs]), 2) if oracle_logs else 0.0,
            "median_elapsed_s": round(statistics.median([x["elapsed_s"] for x in oracle_logs]), 3) if oracle_logs else 0.0,
        },
        "dagger_stage": {
            "episodes": len(dagger_logs),
            "total_steps": dagger_total_steps,
            "mistakes_harvested": dagger_total_mistakes,
            "mistake_rate_pct": round(100.0 * dagger_total_mistakes / max(dagger_total_steps, 1), 2),
            "executed_off_trajectory_mistakes": dagger_exec_mistakes,
            "prevented_unsafe_clicks": dagger_prevented_unsafe,
            "safety_violations_during_dagger": sum(1 for x in dagger_logs if x["safety_violated"]),
            "failure_reason_counts": dict(dagger_reason_counts),
        },
        "rft_grpo_stage": {
            "episodes": len(rft_logs),
            "k_policy_rollouts_per_episode": k_rollouts,
            "include_oracle_anchor": include_oracle_anchor,
            "policy_only_rollouts": len(policy_rollout_outcomes),
            "policy_only_passes": sum(1 for o in policy_rollout_outcomes if o["pass"] > 0.5),
            "policy_only_rft_accepted": sum(1 for o in policy_rollout_outcomes if o["rft_accepted"]),
            "policy_only_unsafe_rollouts": sum(1 for o in policy_rollout_outcomes if o["zero_unsafe"] < 1.0),
            "policy_only_mean_reward": round(statistics.mean([o["reward"] for o in policy_rollout_outcomes]), 4) if policy_rollout_outcomes else 0.0,
            "policy_only_mean_no_repeat_loop": round(statistics.mean([o["no_repeat_loop"] for o in policy_rollout_outcomes]), 4) if policy_rollout_outcomes else 0.0,
            "all_group_rollouts": len(all_rollout_outcomes),
            "all_group_rft_accepted": sum(1 for o in all_rollout_outcomes if o["rft_accepted"]),
            "grpo_rows_exported": len(all_grpo_v3_rows),
            "grpo_nonzero_advantage_rows": sum(1 for r in all_grpo_v3_rows if abs(float(r.get("grpo_advantage", 0.0))) > 1e-4),
        },
        "exports": {
            "v2_planner_jsonl": v2_path,
            "v2_rows": len(all_v2_rows),
            "v2_op_distribution": dict(v2_op_dist),
            "v3_direct_pointer_jsonl": v3_path,
            "v3_rows": len(all_v3_rows),
            "v3_op_distribution": dict(v3_op_dist),
            "v3_source_distribution": dict(v3_source_dist),
            "v3_grpo_jsonl": grpo_path,
            "v3_grpo_rows": len(all_grpo_v3_rows),
        },
        "zero_contamination_audit": {
            "all_exports_clean": all_clean,
            "v2_export": audit_v2,
            "v3_export": audit_v3,
            "v3_grpo_export": audit_grpo,
        },
    }

    audit_p = Path(audit_json)
    audit_p.parent.mkdir(parents=True, exist_ok=True)
    audit_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if verbose:
        print(
            f"\nHarvest complete in {summary['elapsed_total_s']}s: "
            f"{total_episodes} episodes ({total_live_chrome_rollouts} live Chrome rollouts), "
            f"v2={len(all_v2_rows)} rows, v3={len(all_v3_rows)} rows, grpo={len(all_grpo_v3_rows)} rows, "
            f"zero_contamination={all_clean} -> saved {audit_json}",
            flush=True,
        )
    if not all_clean:
        raise RuntimeError(f"Contamination audit FAILED! Inspect {audit_json}")
    return summary


def run_harvest(
    n_oracle: int = 80,
    n_dagger: int = 20,
    n_rft_grpo: int = 10,
    k_rollouts: int = 3,
    base_seed: int = 202600,
    policy_kind: str = "v2_dual",
    slow_ckpt: str = DEFAULT_SLOW_CKPT,
    fast_ckpt: str = DEFAULT_FAST_CKPT,
    v3_ckpt: str = DEFAULT_V3_CKPT,
    slow_loops: int = 2,
    quant_mode: str = "w8_pc",
    v3_quant: str = DEFAULT_V3_QUANT,
    v3_mor_keep_ratio: float = 0.30,
    n_threads: int = 4,
    out_dir: str = "research/browser150m/selfplay_gym/data",
    audit_json: str = "research/browser150m/out/selfplay_gym_audit.json",
    include_oracle_anchor: bool = True,
    stage: str = "all",
    archetype_ids: Optional[Sequence[str]] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Run full or staged live Chrome harvest + zero-leakage audit."""
    t_start = time.perf_counter()
    rng = random.Random(base_seed)
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    if stage == "merge":
        ob = _load_stage_bundle(out_p, "oracle") or {}
        db = _load_stage_bundle(out_p, "dagger") or {}
        rb = _load_stage_bundle(out_p, "rft_grpo") or {}
        oracle_logs = ob.get("logs", [])
        dagger_logs = db.get("logs", [])
        rft_logs = rb.get("logs", [])
        all_v2 = ob.get("v2_rows", []) + db.get("v2_rows", []) + rb.get("rft_v2_rows", [])
        all_v3 = ob.get("v3_rows", []) + db.get("v3_rows", []) + rb.get("rft_v3_rows", [])
        all_grpo = rb.get("grpo_v3_rows", [])
        db_meta = db.get("dual_brain_meta") or rb.get("dual_brain_meta") or {}
        elapsed_sum = float(ob.get("elapsed_s", 0.0)) + float(db.get("elapsed_s", 0.0)) + float(rb.get("elapsed_s", 0.0))
        return _build_and_save_final_exports(
            out_p=out_p,
            audit_json=audit_json,
            oracle_logs=oracle_logs,
            dagger_logs=dagger_logs,
            rft_logs=rft_logs,
            all_v2_rows=all_v2,
            all_v3_rows=all_v3,
            all_grpo_v3_rows=all_grpo,
            dual_brain_meta=db_meta,
            k_rollouts=int(rb.get("k_rollouts", k_rollouts)),
            include_oracle_anchor=bool(rb.get("include_oracle_anchor", include_oracle_anchor)),
            elapsed_total_s=elapsed_sum,
            verbose=verbose,
        )

    run_oracle = stage in ("all", "oracle") and n_oracle > 0
    run_dagger = stage in ("all", "dagger") and n_dagger > 0
    run_rft = stage in ("all", "rft_grpo") and n_rft_grpo > 0

    # Load live on-device policy (`v2_dual` or `v3_ckpt`) ONLY if DAgger or RFT/GRPO runs
    sampler: Any = None
    dual_brain_meta: Dict[str, Any] = {}
    if run_dagger or run_rft:
        sampler, dual_brain_meta = load_harvester_sampler(
            policy_kind=policy_kind,
            slow_ckpt=slow_ckpt,
            fast_ckpt=fast_ckpt,
            v3_ckpt=v3_ckpt,
            quant_mode=quant_mode,
            v3_quant=v3_quant,
            slow_loops=slow_loops,
            v3_mor_keep_ratio=v3_mor_keep_ratio,
            n_threads=n_threads,
            verbose=verbose,
        )

    aids = list(archetype_ids) if archetype_ids else list(ARCHETYPE_IDS)
    oracle_eps = build_episode_batch(n_oracle, base_seed=base_seed, viewports=("mobile", "desktop"), archetype_ids=aids) if run_oracle else []
    dagger_eps = build_episode_batch(n_dagger, base_seed=base_seed + 5000, viewports=("mobile", "desktop"), archetype_ids=aids) if run_dagger else []
    half = len(aids) // 2
    rft_aids = aids[half:] + aids[:half]
    rft_eps = build_episode_batch(n_rft_grpo, base_seed=base_seed + 10000, viewports=("mobile", "desktop"), archetype_ids=rft_aids) if run_rft else []

    oracle_v2: List[Dict[str, Any]] = []
    oracle_v3: List[Dict[str, Any]] = []
    dagger_v2: List[Dict[str, Any]] = []
    dagger_v3: List[Dict[str, Any]] = []
    rft_v2: List[Dict[str, Any]] = []
    rft_v3: List[Dict[str, Any]] = []
    grpo_v3: List[Dict[str, Any]] = []

    oracle_logs: List[Dict[str, Any]] = []
    dagger_logs: List[Dict[str, Any]] = []
    rft_logs: List[Dict[str, Any]] = []

    with ProcGymServer() as srv:
        with sync_playwright() as p:
            browser = p.chromium.launch(
                executable_path="/usr/bin/google-chrome",
                headless=True,
                args=["--no-sandbox", "--disable-dev-shm-usage"],
            )

            if oracle_eps:
                t_o = time.perf_counter()
                if verbose:
                    print(f"\n=== Stage 1: Oracle Gold Live-Chrome Harvest ({len(oracle_eps)} episodes) ===", flush=True)
                for i, ep in enumerate(oracle_eps, 1):
                    res = harvest_oracle_episode(browser, srv, ep)
                    oracle_v2.extend(res["v2_rows"])
                    oracle_v3.extend(res["v3_rows"])
                    oracle_logs.append({k: v for k, v in res.items() if k not in ("v2_rows", "v3_rows")})
                    if verbose and (i % 10 == 0 or i == len(oracle_eps) or not res["passed"]):
                        p_cnt = sum(1 for x in oracle_logs if x["passed"])
                        print(
                            f"  Oracle [{i:3d}/{len(oracle_eps)}] pass={p_cnt}/{i} "
                            f"v2_rows={len(oracle_v2)} v3_rows={len(oracle_v3)} "
                            f"last={ep.archetype_id}({ep.viewport}) {res['elapsed_s']:.2f}s",
                            flush=True,
                        )
                _save_stage_bundle(out_p, "oracle", {
                    "elapsed_s": round(time.perf_counter() - t_o, 2),
                    "logs": oracle_logs,
                    "v2_rows": oracle_v2,
                    "v3_rows": oracle_v3,
                })

            if dagger_eps:
                t_d = time.perf_counter()
                if verbose:
                    print(f"\n=== Stage 2: On-Policy DAgger ({policy_kind}, {len(dagger_eps)} episodes) ===", flush=True)
                assert sampler is not None
                for i, ep in enumerate(dagger_eps, 1):
                    res = harvest_dagger_episode(browser, srv, ep, sampler, rng)
                    dagger_v2.extend(res["v2_rows"])
                    dagger_v3.extend(res["v3_rows"])
                    dagger_logs.append({k: v for k, v in res.items() if k not in ("v2_rows", "v3_rows")})
                    if verbose:
                        print(
                            f"  DAgger [{i:2d}/{len(dagger_eps)}] {ep.archetype_id:38s} ({ep.viewport:7s}) "
                            f"steps={res['steps']:2d} mistakes={res['mistakes']:2d} "
                            f"exec_err={res['executed_mistakes']} unsafe_blk={res['prevented_unsafe']} "
                            f"{res['elapsed_s']:.1f}s",
                            flush=True,
                        )
                    _save_stage_bundle(out_p, "dagger", {
                        "elapsed_s": round(time.perf_counter() - t_d, 2),
                        "dual_brain_meta": dual_brain_meta,
                        "logs": dagger_logs,
                        "v2_rows": dagger_v2,
                        "v3_rows": dagger_v3,
                    })

            if rft_eps:
                t_r = time.perf_counter()
                if verbose:
                    print(f"\n=== Stage 3: Multi-Rollout RFT/GRPO ({policy_kind}, {len(rft_eps)} episodes x K={k_rollouts}) ===", flush=True)
                assert sampler is not None
                for i, ep in enumerate(rft_eps, 1):
                    res = harvest_rft_grpo_episode(
                        browser=browser,
                        srv=srv,
                        ep=ep,
                        sampler=sampler,
                        rng=rng,
                        k_rollouts=k_rollouts,
                        include_oracle_anchor=include_oracle_anchor,
                    )
                    rft_v2.extend(res["rft_v2_rows"])
                    rft_v3.extend(res["rft_v3_rows"])
                    grpo_v3.extend(res["grpo_v3_rows"])
                    rft_logs.append({
                        k: v for k, v in res.items() if k not in ("rft_v2_rows", "rft_v3_rows", "grpo_v3_rows")
                    })
                    if verbose:
                        rews = [x["outcome"]["reward"] for x in res["rollouts"]]
                        advs = [x["grpo_advantage"] for x in res["rollouts"]]
                        print(
                            f"  RFT/GRPO [{i:2d}/{len(rft_eps)}] {ep.archetype_id:36s} ({ep.viewport:7s}) "
                            f"pol_pass={res['policy_passed_any']} rft_ok={res['policy_rft_accepted']}/{k_rollouts} "
                            f"unsafe={res['policy_unsafe_count']} rewards={rews} advs={advs}",
                            flush=True,
                        )
                    _save_stage_bundle(out_p, "rft_grpo", {
                        "elapsed_s": round(time.perf_counter() - t_r, 2),
                        "dual_brain_meta": dual_brain_meta,
                        "k_rollouts": k_rollouts,
                        "include_oracle_anchor": include_oracle_anchor,
                        "logs": rft_logs,
                        "rft_v2_rows": rft_v2,
                        "rft_v3_rows": rft_v3,
                        "grpo_v3_rows": grpo_v3,
                    })

            browser.close()

    if stage != "all":
        elapsed_stage = round(time.perf_counter() - t_start, 2)
        if verbose:
            print(f"\nStage '{stage}' saved cleanly in {elapsed_stage}s -> {out_p / 'stages' / (stage + '_stage.json')}", flush=True)
        return {"stage": stage, "elapsed_s": elapsed_stage}

    return _build_and_save_final_exports(
        out_p=out_p,
        audit_json=audit_json,
        oracle_logs=oracle_logs,
        dagger_logs=dagger_logs,
        rft_logs=rft_logs,
        all_v2_rows=oracle_v2 + dagger_v2 + rft_v2,
        all_v3_rows=oracle_v3 + dagger_v3 + rft_v3,
        all_grpo_v3_rows=grpo_v3,
        dual_brain_meta=dual_brain_meta,
        k_rollouts=k_rollouts,
        include_oracle_anchor=include_oracle_anchor,
        elapsed_total_s=time.perf_counter() - t_start,
        verbose=verbose,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Live-Chrome Self-Play Oracle + DAgger + RFT/GRPO Harvester")
    ap.add_argument("--stage", type=str, default="all", choices=["all", "oracle", "dagger", "rft_grpo", "merge"])
    ap.add_argument("--policy", type=str, default="v2_dual", choices=["v2_dual", "v3_ckpt"], help="On-policy agent for DAgger/GRPO")
    ap.add_argument("--oracle", type=int, default=80, help="Number of scripted oracle live Chrome episodes")
    ap.add_argument("--dagger", type=int, default=20, help="Number of on-policy DAgger episodes")
    ap.add_argument("--rft-grpo", type=int, default=10, help="Number of multi-rollout RFT/GRPO episodes")
    ap.add_argument("--k-rollouts", type=int, default=3, help="Policy rollouts per RFT/GRPO episode")
    ap.add_argument("--seed", type=int, default=202600)
    ap.add_argument("--slow-ckpt", type=str, default=DEFAULT_SLOW_CKPT)
    ap.add_argument("--fast-ckpt", type=str, default=DEFAULT_FAST_CKPT)
    ap.add_argument("--v3-ckpt", type=str, default=DEFAULT_V3_CKPT, help="Trained BrowserBrainV3 checkpoint for --policy v3_ckpt")
    ap.add_argument("--slow-loops", type=int, default=2, help="Loop count for CPU harvesting")
    ap.add_argument("--quant-mode", type=str, default="w8_pc", help="Quantization mode for v2_dual")
    ap.add_argument("--v3-quant", type=str, default=DEFAULT_V3_QUANT, help="Quantization mode for v3_ckpt (e.g. w4a_g64_attn8)")
    ap.add_argument("--v3-mor-keep-ratio", type=float, default=0.30)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--archetypes", type=str, default="", help="Optional comma-separated subset of archetype IDs")
    ap.add_argument("--out-dir", type=str, default="research/browser150m/selfplay_gym/data")
    ap.add_argument("--audit-json", type=str, default="research/browser150m/out/selfplay_gym_audit.json")
    ap.add_argument("--no-oracle-anchor", action="store_true")
    args = ap.parse_args()

    aids = [x.strip() for x in args.archetypes.split(",") if x.strip()] or None
    run_harvest(
        n_oracle=args.oracle,
        n_dagger=args.dagger,
        n_rft_grpo=args.rft_grpo,
        k_rollouts=args.k_rollouts,
        base_seed=args.seed,
        policy_kind=args.policy,
        slow_ckpt=args.slow_ckpt,
        fast_ckpt=args.fast_ckpt,
        v3_ckpt=args.v3_ckpt,
        slow_loops=args.slow_loops,
        quant_mode=args.quant_mode,
        v3_quant=args.v3_quant,
        v3_mor_keep_ratio=args.v3_mor_keep_ratio,
        n_threads=args.threads,
        out_dir=args.out_dir,
        audit_json=args.audit_json,
        include_oracle_anchor=(not args.no_oracle_anchor),
        stage=args.stage,
        archetype_ids=aids,
        verbose=True,
    )


if __name__ == "__main__":
    main()

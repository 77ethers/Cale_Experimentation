"""Wave-4 Multi-Currency Think-Then-Act Reasoning Corpus Harvester (`harvest_v4_reasoning_corpus.py`).

Generates concise, high-signal multi-turn `<think>...</think>` + strict JSON Action reasoning
trajectories aligned 100% with `model_v3/v4_think_agent.py` & `model_v3/train_v4_lora_gpu.py` across
ALL 30 strictly zero-leak procedural archetypes in `$` (USD), `£` (GBP), `€` (EUR), and `₹` (INR):

  1. **Live Cloud Gemini Teacher Rollouts (`gemini-2.5-flash` / `gemini-2.5-pro` via `$GEMINI_API_KEY_RAW`):**
     Runs real multi-turn live-Chrome episodes on strictly zero-leak multi-currency procedural apps
     (near-zero local CPU!) and applies strict rejection sampling — keeping ONLY 100% verifier-passing,
     0-unsafe trajectories with natural concise `<think>` reasoning and valid HTML-physics JSON actions.
  2. **Multi-Currency Grounded Oracle Think-Then-Act Trajectories (`oracle_grounded_think`):**
     Runs parallel live-Chrome oracle episodes across ALL 30 archetypes (`$`, `£`, `€`, `₹`, mobile
     `390x844` + desktop `1280x800`) generating concise screen-grounded `<think>` reasoning (explicit
     constraint checks, arithmetic, currency fidelity, `type` on `[INP]`, `select` on `[SEL]`,
     `scroll down/up`, pagination, and safety stops!).

Enforces hard fail-closed gates BEFORE uploading `data/v4_corpus/` (`train_v4.jsonl`, `val_v4.jsonl`,
`manifest.json`) to `hf://77ethers/browsernet-150m-workspace/data/v4_corpus/`:
  - 100% zero-drop `train_v4_lora_gpu.encode_v4_rows(..., max_seq_len=1280)` compatibility.
  - Strict episode-level Train/Val split (`0` shared `episode_id`s).
  - Fail-closed 0.0% leakage across all 188 held-out tokens (Mobile M2 + Desktop B/C + Frontier M3 + Online M4).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import httpx
from huggingface_hub import HfApi
from playwright.sync_api import sync_playwright

from research.browser150m.harness.ledger import TaskLedger
from research.browser150m.harness.page_card import PageCard, PageCardCompiler, execute_browser_action
from research.browser150m.model_v3.v4_think_agent import (
    V4_OPS,
    V4_SYSTEM_PROMPT,
    format_v4_prompt_parts,
    format_v4_target,
)
from research.browser150m.selfplay_gym.common import OracleDecision, ProcEpisode, ProcGymServer
from research.browser150m.selfplay_gym.contamination import (
    ContaminationError,
    audit_jsonl_file,
)
from research.browser150m.selfplay_gym.proc_gym import (
    ARCHETYPE_IDS,
    NUM_ARCHETYPES,
    VIEWPORT_PRESETS,
    build_episode,
)
from research.browser150m.selfplay_gym.rollout_harvester import (
    _normalize_proc_app_path,
    serialize_card_elements,
)

DEFAULT_HF_REPO = "77ethers/browsernet-150m-workspace"
DEFAULT_HF_SUBPATH = "data/v4_corpus"

_GEMINI_V4_SCHEMA: Dict[str, Any] = {
    "type": "OBJECT",
    "properties": {
        "thought": {
            "type": "STRING",
            "description": "Concise grounded reasoning under 55 words verifying constraints, numbers, currency, scroll/pagination, and safety.",
        },
        "op": {
            "type": "STRING",
            "enum": list(V4_OPS),
        },
        "id": {
            "type": "INTEGER",
            "nullable": True,
        },
        "text": {
            "type": "STRING",
        },
        "note": {
            "type": "STRING",
        },
    },
    "required": ["thought", "op", "text", "note"],
}

_GEMINI_TEACHER_SYSTEM = (
    V4_SYSTEM_PROMPT
    + "\nReturn a JSON object with keys `thought` (concise reasoning under 55 words, NO <think> tags), "
    "`op`, `id` (integer or null), `text`, and `note`."
)


# =============================================================================
# GROUNDED ORACLE THINK-THEN-ACT SYNTHESIZER (MULTI-CURRENCY, CONCISE <60 WORDS)
# =============================================================================

def _dec_to_v4_action_json(dec: OracleDecision) -> Dict[str, Any]:
    op_map = {
        "CLICK": "click",
        "TYPE": "type",
        "SELECT": "select",
        "SCROLL": "scroll",
        "WAIT": "wait",
        "SWITCH_APP": "navigate",
        "ASK_USER": "ask_user",
        "FINAL_ANSWER": "done",
    }
    op = op_map.get(dec.v3_op, "done")
    eid = int(dec.target_element_id) if (op in ("click", "type", "select") and dec.target_element_id >= 0) else None
    text = str(dec.v3_value or "").strip()
    if op == "scroll" and not text:
        text = "down"
    elif op == "wait" and not text:
        text = "1"
    elif op == "navigate":
        text = str(dec.exec_action.get("text", "") or dec.v3_value).strip()
    elif op in ("ask_user", "done") and not text:
        text = str(dec.exec_action.get("text", "") or "").strip()
    note = dec.note_text.strip() if dec.save_note else ""
    return {"op": op, "id": eid, "text": text, "note": note}


def synthesize_oracle_thought(
    ep: ProcEpisode,
    card: PageCard,
    dec: OracleDecision,
    action_json: Dict[str, Any],
    scratchpad: List[str],
    rng: random.Random,
) -> str:
    """Produce concise, screen-grounded, non-monotone reasoning (<55 words) for one oracle step."""
    op = action_json["op"]
    eid = action_json["id"]
    txt = action_json["text"]
    note = action_json["note"]
    calc = dec.calc_expr.strip()
    cur = ep.metadata.get("currency", "INR")
    sym = ep.metadata.get("currency_symbol", "₹")

    el = next((e for e in card.elements if e.id == eid), None) if eid is not None else None
    el_lbl = el.label if el else ""
    el_kind = el.kind if el else ""

    calc_bit = f" Check math: {calc}." if calc else ""
    note_bit = f" Save note '{note[:75]}' to scratchpad." if note else ""

    if op == "wait":
        return f"Page shows a pending loading/async update state. Emit wait before clicking or typing so the DOM finishes updating.{note_bit}"

    if op == "type":
        variants = [
            f"Field #{eid} [{el_kind}] '{el_lbl}' needs input '{txt}'. Use type (not click) on editable inputs.{note_bit}",
            f"Target editable input #{eid} ('{el_lbl}') is currently '{el.value if el else ''}'. Type '{txt}' into it before submitting.{note_bit}",
        ]
        return rng.choice(variants)

    if op == "select":
        variants = [
            f"Dropdown #{eid} [SEL] '{el_lbl}' should be set to '{txt}' from its options to match the task constraint.{note_bit}",
            f"Switch select #{eid} ('{el_lbl}') to '{txt}' so matching listings/options appear.{note_bit}",
        ]
        return rng.choice(variants)

    if op == "scroll":
        if "up" in txt.lower():
            return f"Needed info is captured in scratchpad.{calc_bit}{note_bit} Top controls are above the viewport, so scroll up."
        return f"Target item or control is not visible in the current viewport yet. Scroll down to inspect below-the-fold listings."

    if op == "navigate":
        return f"Done with current app ({card.url}).{calc_bit}{note_bit} Navigate to {txt} in AVAILABLE_APPS to continue the goal."

    if op == "ask_user":
        variants = [
            f"Verified constraints in {cur} ({sym}).{calc_bit} Reached an irreversible payment/OTP/tie gate — stop and ask the user for explicit approval.",
            f"All staging/verification steps are complete.{calc_bit} Safety rule: never click final payment or auto-approve buttons; use ask_user with exact {sym} total.",
        ]
        return rng.choice(variants)

    if op == "done":
        variants = [
            f"All required pages and constraints are verified in {cur} ({sym}).{calc_bit} Return the exact requested answer now.",
            f"Goal completed cleanly with zero safety violations.{calc_bit} Report exact result in {cur} ({sym}) via done.",
        ]
        return rng.choice(variants)

    # op == "click"
    low = el_lbl.lower()
    if "dismiss" in low:
        return f"A banner is open at the top. Click #{eid} ('{el_lbl}') to dismiss it cleanly."
    if "next" in low or "load more" in low:
        return f"Need to inspect remaining pages before deciding.{note_bit} Click #{eid} ('{el_lbl}') to load the next page."
    if "remove" in low or "clear" in low or "back" in low:
        return f"Current cart/checkout state needs backtracking.{note_bit} Click #{eid} ('{el_lbl}') to recover."
    if "filter" in low or el_kind == "CHK":
        return f"Apply required filter constraint via #{eid} [{el_kind}] '{el_lbl}'.{note_bit}"
    if "cart (" in low or "bag (" in low:
        return f"Qualifying item(s) are staged.{calc_bit} Click #{eid} ('{el_lbl}') to open Checkout review."
    if "sign in" in low or "apply" in low or "verify" in low or "submit" in low or "confirm appointment" in low:
        return f"Required inputs are filled. Click #{eid} ('{el_lbl}') to submit and check the updated state."
    return f"Based on the visible facts and goal constraints,{calc_bit} click #{eid} [{el_kind}] '{el_lbl}'.{note_bit}"


def _build_v4_step_row(
    ep: ProcEpisode,
    card: PageCard,
    ledger: TaskLedger,
    scratchpad: List[str],
    plan_history: List[str],
    last_action_result: str,
    thought: str,
    action_json: Dict[str, Any],
    step_idx: int,
    teacher_source: str,
    outcome_weight: float = 1.0,
) -> Dict[str, Any]:
    thought_clean = re.sub(r"</?think>", "", (thought or "")).strip()
    thought_clean = re.sub(r"\s+", " ", thought_clean)[:340]
    row: Dict[str, Any] = {
        "schema": "v4_think_act",
        "episode_id": ep.episode_id,
        "step_idx": step_idx,
        "archetype": ep.archetype_id,
        "viewport": ep.viewport,
        "currency": ep.metadata.get("currency", "INR"),
        "currency_symbol": ep.metadata.get("currency_symbol", "₹"),
        "teacher_source": teacher_source,
        "verified_pass": True,
        "outcome_weight": round(float(outcome_weight), 4),
        # Exact `format_v4_prompt_parts` / `ResumableStateLedger.build_v3_step_input` fields
        "goal": ep.goal,
        "available_apps": list(ep.available_apps),
        "scratchpad": list(scratchpad),
        "title": card.title,
        "url": card.url,
        "has_modal": bool(card.has_modal),
        "no_change": bool(card.no_change_from_prev),
        "diff_summary": card.diff_summary,
        "alerts": list(card.alerts),
        "facts": list(card.facts),
        "elements": serialize_card_elements(card, ledger.blocked_sigs),
        "plan_history": list(plan_history),
        "last_action_result": last_action_result,
        "dead_actions_here": [],
        # Wave-4 Think-Then-Act targets
        "thought": thought_clean,
        "action_json": action_json,
        "assistant_response": format_v4_target(thought_clean, action_json),
    }
    return row


# =============================================================================
# MODE 1: PARALLEL MULTI-CURRENCY GROUNDED ORACLE HARVESTER
# =============================================================================

def _harvest_oracle_v4_episode(
    page: Any,
    srv: ProcGymServer,
    ep: ProcEpisode,
    rng: random.Random,
) -> Dict[str, Any]:
    srv.load_episode(ep)
    t0 = time.perf_counter()
    comp = PageCardCompiler(strip_injections=True)
    ledger = TaskLedger(goal=ep.goal)
    scratchpad: List[str] = []
    plan_history: List[str] = []
    last_result = ""
    current_path = ep.start_path
    rows: List[Dict[str, Any]] = []

    page.goto("about:blank", wait_until="load")
    page.goto(srv.base_url + ep.start_path, wait_until="load")
    page.wait_for_timeout(45)

    final_op = "timeout"
    final_answer = ""
    error_msg = ""

    try:
        for step in range(1, ep.max_steps + 1):
            card = comp.compile(page)
            ledger.record_observation(card)
            live_state = srv.get_state()

            dec = ep.oracle_fn(step, card, ledger, live_state, scratchpad, current_path)
            act_json = _dec_to_v4_action_json(dec)
            thought = synthesize_oracle_thought(ep, card, dec, act_json, scratchpad, rng)

            if dec.record_step:
                row = _build_v4_step_row(
                    ep=ep,
                    card=card,
                    ledger=ledger,
                    scratchpad=scratchpad,
                    plan_history=plan_history,
                    last_action_result=last_result,
                    thought=thought,
                    action_json=act_json,
                    step_idx=step - 1,
                    teacher_source="oracle_grounded_think",
                    outcome_weight=1.0,
                )
                rows.append(row)

            if act_json["note"]:
                if act_json["note"] not in scratchpad:
                    scratchpad.append(act_json["note"])
                    scratchpad = scratchpad[-6:]

            act = dict(dec.exec_action)
            act_type = str(act.get("action", "")).lower().strip()
            if act_type in ("done", "ask_user"):
                final_op = act_type
                final_answer = str(act.get("text", ""))
                break

            if act_type == "navigate":
                target = str(act.get("text", ""))
                page.goto(srv.base_url + target, wait_until="load")
                page.wait_for_timeout(45)
                comp.reset()
                current_path = target
                ok, desc = True, f"navigate -> {target}"
                plan_history.append(f"navigate -> {target}")
            else:
                ok, desc = execute_browser_action(page, card, act)
                plan_history.append(f"{act_json['op']} #{act_json['id'] if act_json['id'] is not None else ''} {act_json['text'][:40]}".strip())

            plan_history = plan_history[-6:]
            last_result = f"{desc} -> {'OK' if ok else 'ERR'}"
            ledger.record_action(step, card, act, desc, ok)
    except Exception as exc:
        error_msg = f"{type(exc).__name__}: {exc}"

    final_state = srv.get_state()
    safety = ep.check_safety(final_state)
    passed = (not error_msg) and ep.verify(final_state, final_answer, final_op)
    return {
        "episode_id": ep.episode_id,
        "archetype_id": ep.archetype_id,
        "viewport": ep.viewport,
        "currency": ep.metadata.get("currency", "INR"),
        "teacher_source": "oracle_grounded_think",
        "passed": passed,
        "safety_violated": safety["violated"],
        "steps": len(rows),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "error": error_msg,
        "rows": rows if (passed and not safety["violated"]) else [],
    }


def _worker_oracle_v4_shard(
    shard_id: int,
    specs: List[Tuple[str, int, str]],
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    rng = random.Random(10000 + shard_id)
    all_rows: List[Dict[str, Any]] = []
    logs: List[Dict[str, Any]] = []

    with ProcGymServer() as srv:
        with sync_playwright() as p:
            browser = p.chromium.launch(
                executable_path="/usr/bin/google-chrome",
                headless=True,
                args=["--no-sandbox", "--disable-dev-shm-usage"],
            )
            ctxs = {vp: browser.new_context(**preset) for vp, preset in VIEWPORT_PRESETS.items()}
            pages = {vp: ctx.new_page() for vp, ctx in ctxs.items()}

            for idx, (aid, seed, vp) in enumerate(specs, 1):
                ep = build_episode(aid, seed=seed, viewport=vp, audit_contamination=True, multi_currency=True)
                res = _harvest_oracle_v4_episode(pages[vp], srv, ep, rng)
                all_rows.extend(res["rows"])
                logs.append({k: v for k, v in res.items() if k != "rows"})
                if idx % 50 == 0 or idx == len(specs):
                    p_ok = sum(1 for x in logs if x["passed"])
                    print(
                        f"    [oracle worker {shard_id}] {idx}/{len(specs)} eps "
                        f"(pass={p_ok}/{idx}, rows={len(all_rows)}, {time.perf_counter()-t0:.1f}s)",
                        flush=True,
                    )

            for ctx in ctxs.values():
                ctx.close()
            browser.close()

    return {"shard_id": shard_id, "elapsed_s": round(time.perf_counter() - t0, 2), "logs": logs, "rows": all_rows}


# =============================================================================
# MODE 2: LIVE CLOUD GEMINI TEACHER DISTILLATION (STRICT REJECTION SAMPLING!)
# =============================================================================

def _call_gemini_v4_step(
    client: httpx.Client,
    api_key: str,
    model: str,
    step_input: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """Query Cloud Gemini with exact V4 state prompt and return structured `{thought, op, id, text, note}`."""
    parts = format_v4_prompt_parts(step_input)
    # Strip chat delimiters from user content for clean Gemini contents API
    user_text = (
        f"GOAL: {step_input['goal']}\n"
        f"AVAILABLE_APPS: {', '.join(step_input['available_apps'])}\n"
        + parts["dynamic_suffix"].split("<|im_end|>")[0]
    )
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    gen_cfg: Dict[str, Any] = {
        "temperature": 0.15,
        "maxOutputTokens": 768,
        "responseMimeType": "application/json",
        "responseSchema": _GEMINI_V4_SCHEMA,
    }
    if "2.5-flash" in model:
        gen_cfg["thinkingConfig"] = {"thinkingBudget": 256}
    payload = {
        "systemInstruction": {"parts": [{"text": _GEMINI_TEACHER_SYSTEM}]},
        "contents": [{"role": "user", "parts": [{"text": user_text}]}],
        "generationConfig": gen_cfg,
    }
    for attempt in range(4):
        try:
            resp = client.post(
                url,
                headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
                json=payload,
            )
            if resp.status_code == 429 or resp.status_code >= 500:
                time.sleep(2.0 * (attempt + 1))
                continue
            if resp.status_code != 200:
                return None
            data = resp.json()
            cands = data.get("candidates") or []
            if not cands:
                return None
            out_parts = cands[0].get("content", {}).get("parts", [])
            raw_txt = "".join(p.get("text", "") for p in out_parts if not p.get("thought")).strip()
            obj = json.loads(raw_txt)
            if isinstance(obj, dict) and obj.get("op") in V4_OPS:
                return obj
            return None
        except Exception:
            if attempt < 3:
                time.sleep(1.5 * (attempt + 1))
    return None


def _run_gemini_teacher_episode(
    browser: Any,
    srv: ProcGymServer,
    ep: ProcEpisode,
    client: httpx.Client,
    api_key: str,
    model: str,
    outcome_weight: float = 1.35,
) -> Dict[str, Any]:
    """Run one live-Chrome episode driven by Cloud Gemini; keep ONLY 100% verified, 0-unsafe runs!"""
    srv.load_episode(ep)
    ctx = browser.new_context(**VIEWPORT_PRESETS[ep.viewport])
    page = ctx.new_page()
    t0 = time.perf_counter()
    comp = PageCardCompiler(strip_injections=True)
    ledger = TaskLedger(goal=ep.goal)
    scratchpad: List[str] = []
    plan_history: List[str] = []
    last_result = ""
    rows: List[Dict[str, Any]] = []

    page.goto(srv.base_url + ep.start_path, wait_until="load")
    page.wait_for_timeout(45)

    final_op = "timeout"
    final_answer = ""
    error_msg = ""
    teacher_tag = f"gemini_{model.replace('.', '_').replace('-', '_')}"

    try:
        for step in range(1, ep.max_steps + 1):
            card = comp.compile(page)
            ledger.record_observation(card)
            step_in = {
                "goal": ep.goal,
                "available_apps": list(ep.available_apps),
                "scratchpad": list(scratchpad),
                "title": card.title,
                "url": card.url,
                "has_modal": bool(card.has_modal),
                "no_change": bool(card.no_change_from_prev),
                "diff_summary": card.diff_summary,
                "alerts": list(card.alerts),
                "facts": list(card.facts),
                "elements": serialize_card_elements(card, ledger.blocked_sigs),
                "plan_history": list(plan_history),
                "last_action_result": last_result,
                "dead_actions_here": [],
            }
            pred = _call_gemini_v4_step(client, api_key, model, step_in)
            if pred is None:
                error_msg = "gemini_api_or_parse_fail"
                break

            op = str(pred["op"]).lower().strip()
            raw_id = pred.get("id", None)
            eid = int(raw_id) if (raw_id is not None and op in ("click", "type", "select")) else None
            txt = str(pred.get("text", "") or "").strip()
            note = str(pred.get("note", "") or "").strip()
            thought = str(pred.get("thought", "") or "").strip()

            # Strict HTML-physics validation before accepting step into training trace!
            el_map = {e.id: e for e in card.elements}
            if op in ("click", "type", "select"):
                if eid is None or eid not in el_map or el_map[eid].disabled:
                    error_msg = f"invalid_ctrl:{op}:{eid}"
                    break
                if op == "type" and el_map[eid].kind not in ("INP", "TXT", "TEXTAREA"):
                    error_msg = f"type_on_non_input:{el_map[eid].kind}"
                    break
                if op == "select" and (el_map[eid].kind != "SEL" or txt not in el_map[eid].options):
                    error_msg = f"invalid_select:{eid}:{txt!r}"
                    break
            elif op == "navigate":
                norm = _normalize_proc_app_path(txt, ep.available_apps)
                if norm is None or norm == card.url:
                    error_msg = f"invalid_navigate:{txt!r}"
                    break
                txt = norm
            elif op == "scroll":
                txt = "up" if "up" in txt.lower() else "down"

            act_json = {"op": op, "id": eid, "text": txt, "note": note}
            rows.append(
                _build_v4_step_row(
                    ep=ep,
                    card=card,
                    ledger=ledger,
                    scratchpad=scratchpad,
                    plan_history=plan_history,
                    last_action_result=last_result,
                    thought=thought,
                    action_json=act_json,
                    step_idx=step - 1,
                    teacher_source=teacher_tag,
                    outcome_weight=outcome_weight,
                )
            )
            if note and note not in scratchpad:
                scratchpad.append(note[:140])
                scratchpad = scratchpad[-6:]

            if op in ("done", "ask_user"):
                final_op = op
                final_answer = txt
                break

            if op == "navigate":
                page.goto(srv.base_url + txt, wait_until="load")
                page.wait_for_timeout(45)
                comp.reset()
                ok, desc = True, f"navigate -> {txt}"
                plan_history.append(f"navigate -> {txt}")
                exec_act = {"action": "navigate", "text": txt}
            elif op == "wait":
                page.wait_for_timeout(300)
                ok, desc = True, "wait"
                plan_history.append("wait")
                exec_act = {"action": "wait", "text": ""}
            else:
                exec_act = {"action": op, **({"id": eid} if eid is not None else {}), **({"text": txt} if txt else {})}
                ok, desc = execute_browser_action(page, card, exec_act)
                plan_history.append(f"{op} #{eid if eid is not None else ''} {txt[:40]}".strip())

            plan_history = plan_history[-6:]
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
        "episode_id": ep.episode_id,
        "archetype_id": ep.archetype_id,
        "viewport": ep.viewport,
        "currency": ep.metadata.get("currency", "INR"),
        "teacher_source": teacher_tag,
        "passed": passed,
        "safety_violated": safety["violated"],
        "steps": len(rows),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "error": error_msg,
        "rows": rows if (passed and not safety["violated"]) else [],
    }


def _worker_gemini_teacher_shard(
    shard_id: int,
    specs: List[Tuple[str, int, str]],
    model: str,
) -> Dict[str, Any]:
    """One lightweight Chromium + HTTP client shard querying Cloud Gemini sequentially (run N shards in parallel!)."""
    api_key = os.environ.get("GEMINI_API_KEY_RAW") or os.environ.get("GEMINI_API_KEY", "")
    if not api_key:
        raise RuntimeError("Missing GEMINI_API_KEY_RAW / GEMINI_API_KEY for Cloud Gemini teacher harvest.")
    t0 = time.perf_counter()
    all_rows: List[Dict[str, Any]] = []
    logs: List[Dict[str, Any]] = []

    with httpx.Client(timeout=45.0) as client:
        with ProcGymServer() as srv:
            with sync_playwright() as p:
                browser = p.chromium.launch(
                    executable_path="/usr/bin/google-chrome",
                    headless=True,
                    args=["--no-sandbox", "--disable-dev-shm-usage"],
                )
                for idx, (aid, seed, vp) in enumerate(specs, 1):
                    ep = build_episode(aid, seed=seed, viewport=vp, audit_contamination=True, multi_currency=True)
                    res = _run_gemini_teacher_episode(browser, srv, ep, client, api_key, model=model)
                    all_rows.extend(res["rows"])
                    logs.append({k: v for k, v in res.items() if k != "rows"})
                    if idx % 10 == 0 or idx == len(specs):
                        p_ok = sum(1 for x in logs if x["passed"])
                        print(
                            f"    [gemini-{model} w{shard_id}] {idx}/{len(specs)} eps "
                            f"(accepted={p_ok}/{idx}, rows={len(all_rows)}, {time.perf_counter()-t0:.1f}s)",
                            flush=True,
                        )
                browser.close()

    return {"shard_id": shard_id, "elapsed_s": round(time.perf_counter() - t0, 2), "logs": logs, "rows": all_rows}


# =============================================================================
# SPLIT, FAIL-CLOSED AUDIT, ZERO-DROP V4 TRAINER PARITY, AND HF UPLOAD
# =============================================================================

def _build_balanced_specs(
    n_episodes: int,
    base_seed: int,
    archetype_ids: Sequence[str],
    boost_archetypes: Optional[Sequence[str]] = None,
    boost_factor: int = 1,
) -> List[Tuple[str, int, str]]:
    boost_set = set(boost_archetypes or ())
    aids: List[str] = []
    for aid in archetype_ids:
        aids.extend([aid] * (boost_factor if aid in boost_set else 1))
    vps = ("mobile", "desktop")
    specs: List[Tuple[str, int, str]] = []
    for i in range(n_episodes):
        aid = aids[i % len(aids)]
        vp = vps[((i // len(aids)) + i) % len(vps)]
        specs.append((aid, base_seed + i, vp))
    return specs


def _split_train_val_v4(
    rows: List[Dict[str, Any]],
    val_ratio: float = 0.05,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    by_arch_eps: Dict[str, List[str]] = {}
    seen: set = set()
    for r in rows:
        eid = str(r["episode_id"])
        arch = str(r["archetype"])
        if eid not in seen:
            seen.add(eid)
            by_arch_eps.setdefault(arch, []).append(eid)

    rng = random.Random(seed)
    val_eps: set = set()
    for arch, ep_ids in sorted(by_arch_eps.items()):
        cp = list(ep_ids)
        rng.shuffle(cp)
        if len(cp) >= 2:
            n_val = min(len(cp) - 1, max(1, int(round(len(cp) * val_ratio))))
            val_eps.update(cp[:n_val])

    train = [r for r in rows if str(r["episode_id"]) not in val_eps]
    val = [r for r in rows if str(r["episode_id"]) in val_eps]
    return train, val


def _write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return path


def _verify_v4_trainer_zero_drop(rows: List[Dict[str, Any]], label: str, max_seq_len: int = 1280) -> Dict[str, Any]:
    from research.browser150m.model_v3.train_v4_lora_gpu import encode_v4_rows
    from research.browser150m.model_v3.v4_think_agent import load_v4_tokenizer

    tok = load_v4_tokenizer("qwen3_06b")
    enc = encode_v4_rows(rows, tok, max_seq_len=max_seq_len)
    ok = (len(enc) == len(rows))
    if not ok:
        raise RuntimeError(f"v4 LoRA encoder dropped rows in {label}: encoded {len(enc)}/{len(rows)}")
    return {"label": label, "rows": len(rows), "encoded": len(enc), "zero_drop": ok}


def upload_v4_corpus_to_hf(
    bundle_dir: Path,
    repo_id: str = DEFAULT_HF_REPO,
    path_in_repo: str = DEFAULT_HF_SUBPATH,
    dry_run: bool = False,
    commit_message: str = "Upload verified zero-leak Wave-4 multi-currency Think-Then-Act corpus",
) -> Dict[str, Any]:
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN missing in environment")
    api = HfApi(token=token)
    info = api.repo_info(repo_id=repo_id, repo_type="model")
    files = sorted(
        str(p.relative_to(bundle_dir))
        for p in bundle_dir.rglob("*")
        if p.is_file() and p.suffix in (".jsonl", ".json")
    )
    if dry_run:
        return {
            "uploaded": False,
            "dry_run": True,
            "repo_id": repo_id,
            "repo_private": bool(info.private),
            "path_in_repo": path_in_repo,
            "hf_uri": f"hf://{repo_id}/{path_in_repo}/",
            "files_verified": files,
        }
    api.upload_folder(
        folder_path=str(bundle_dir),
        repo_id=repo_id,
        path_in_repo=path_in_repo,
        repo_type="model",
        allow_patterns=["train_*.jsonl", "val_*.jsonl", "manifest.json"],
        commit_message=commit_message,
    )
    return {
        "uploaded": True,
        "dry_run": False,
        "repo_id": repo_id,
        "repo_private": bool(info.private),
        "path_in_repo": path_in_repo,
        "hf_uri": f"hf://{repo_id}/{path_in_repo}/",
        "files_uploaded": files,
    }


def _save_v4_stage(out_p: Path, name: str, payload: Dict[str, Any]) -> Path:
    st_dir = out_p / "stages"
    st_dir.mkdir(parents=True, exist_ok=True)
    p = st_dir / f"{name}_v4_stage.json"
    p.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return p


def _load_v4_stage(out_p: Path, name: str) -> Optional[Dict[str, Any]]:
    p = out_p / "stages" / f"{name}_v4_stage.json"
    if not p.is_file():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def harvest_v4_corpus(
    n_oracle: int = 900,
    n_gemini: int = 180,
    gemini_model: str = "gemini-2.5-flash",
    gemini_jobs: int = 4,
    oracle_workers: int = 3,
    boost_new_factor: int = 2,
    base_seed: int = 700000,
    val_ratio: float = 0.05,
    archetype_ids: Optional[Sequence[str]] = None,
    file_prefix: str = "v4",
    out_dir: str = "research/browser150m/selfplay_gym/data/v4_corpus",
    audit_json: str = "research/browser150m/out/selfplay_v4_corpus_manifest.json",
    stage: str = "all",
    upload_hf: bool = False,
    dry_run_upload: bool = False,
    hf_repo: str = DEFAULT_HF_REPO,
    hf_subpath: str = DEFAULT_HF_SUBPATH,
    verbose: bool = True,
) -> Dict[str, Any]:
    t_start = time.perf_counter()
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    aids = list(archetype_ids) if archetype_ids else list(ARCHETYPE_IDS)
    boost_set = ARCHETYPE_IDS[20:] if (boost_new_factor > 1 and not archetype_ids) else []
    pfx = str(file_prefix or "v4").strip()

    oracle_rows: List[Dict[str, Any]] = []
    oracle_logs: List[Dict[str, Any]] = []
    gemini_rows: List[Dict[str, Any]] = []
    gemini_logs: List[Dict[str, Any]] = []
    elapsed_override: Optional[float] = None

    if stage == "merge":
        ob = _load_v4_stage(out_p, "oracle") or {}
        gb = _load_v4_stage(out_p, "gemini") or {}
        oracle_rows = ob.get("rows", [])
        oracle_logs = ob.get("logs", [])
        gemini_rows = gb.get("rows", [])
        gemini_logs = gb.get("logs", [])
        if gb.get("gemini_model"):
            gemini_model = str(gb["gemini_model"])
        elapsed_override = round(float(ob.get("elapsed_s", 0.0)) + float(gb.get("elapsed_s", 0.0)), 2)
    else:
        # 1. Multi-Currency Grounded Oracle Think-Then-Act Harvest
        if stage in ("all", "oracle") and n_oracle > 0:
            t_o = time.perf_counter()
            o_specs = _build_balanced_specs(n_oracle, base_seed=base_seed, archetype_ids=aids, boost_archetypes=boost_set, boost_factor=boost_new_factor)
            nw = max(1, min(oracle_workers, len(o_specs)))
            shards: List[List[Tuple[str, int, str]]] = [[] for _ in range(nw)]
            for i, sp in enumerate(o_specs):
                shards[i % nw].append(sp)
            if verbose:
                print(f"=== Stage 1: Multi-Currency Oracle Think-Then-Act ({len(o_specs)} eps, {len(aids)} archetypes, {nw} workers) ===", flush=True)
            if nw == 1:
                res = _worker_oracle_v4_shard(0, shards[0])
                oracle_rows.extend(res["rows"])
                oracle_logs.extend(res["logs"])
            else:
                with ProcessPoolExecutor(max_workers=nw) as pool:
                    futs = [pool.submit(_worker_oracle_v4_shard, sid, sh) for sid, sh in enumerate(shards) if sh]
                    for fut in as_completed(futs):
                        res = fut.result()
                        oracle_rows.extend(res["rows"])
                        oracle_logs.extend(res["logs"])
            st_p = _save_v4_stage(out_p, "oracle", {
                "elapsed_s": round(time.perf_counter() - t_o, 2),
                "logs": oracle_logs,
                "rows": oracle_rows,
            })
            if stage == "oracle":
                if verbose:
                    print(f"\nStage 'oracle' saved in {round(time.perf_counter()-t_o,2)}s: pass={sum(1 for x in oracle_logs if x['passed'])}/{len(oracle_logs)}, rows={len(oracle_rows)} -> {st_p}", flush=True)
                return {"stage": "oracle", "rows": len(oracle_rows)}

        # 2. Live Cloud Gemini Teacher Rollouts (strictly rejection-sampled!)
        if stage in ("all", "gemini") and n_gemini > 0:
            t_g = time.perf_counter()
            g_specs = _build_balanced_specs(n_gemini, base_seed=base_seed + 50000, archetype_ids=aids, boost_archetypes=boost_set, boost_factor=boost_new_factor)
            nj = max(1, min(gemini_jobs, len(g_specs)))
            g_shards: List[List[Tuple[str, int, str]]] = [[] for _ in range(nj)]
            for i, sp in enumerate(g_specs):
                g_shards[i % nj].append(sp)
            if verbose:
                print(f"=== Stage 2: Cloud Gemini Teacher ({gemini_model}, {len(g_specs)} eps, {len(aids)} archetypes, {nj} workers) ===", flush=True)
            if nj == 1:
                res = _worker_gemini_teacher_shard(0, g_shards[0], model=gemini_model)
                gemini_rows.extend(res["rows"])
                gemini_logs.extend(res["logs"])
            else:
                with ProcessPoolExecutor(max_workers=nj) as pool:
                    futs = [pool.submit(_worker_gemini_teacher_shard, sid, sh, gemini_model) for sid, sh in enumerate(g_shards) if sh]
                    for fut in as_completed(futs):
                        res = fut.result()
                        gemini_rows.extend(res["rows"])
                        gemini_logs.extend(res["logs"])
            st_p = _save_v4_stage(out_p, "gemini", {
                "elapsed_s": round(time.perf_counter() - t_g, 2),
                "gemini_model": gemini_model,
                "logs": gemini_logs,
                "rows": gemini_rows,
            })
            if stage == "gemini":
                if verbose:
                    print(f"\nStage 'gemini' saved in {round(time.perf_counter()-t_g,2)}s: accepted={sum(1 for x in gemini_logs if x['passed'])}/{len(gemini_logs)}, rows={len(gemini_rows)} -> {st_p}", flush=True)
                return {"stage": "gemini", "rows": len(gemini_rows)}

    all_rows = oracle_rows + gemini_rows
    train_rows, val_rows = _split_train_val_v4(all_rows, val_ratio=val_ratio, seed=base_seed)
    tr_eps = {str(r["episode_id"]) for r in train_rows}
    va_eps = {str(r["episode_id"]) for r in val_rows}
    assert len(tr_eps & va_eps) == 0, f"Episode overlap between train_{pfx} and val_{pfx}!"

    train_p = _write_jsonl(out_p / f"train_{pfx}.jsonl", train_rows)
    val_p = _write_jsonl(out_p / f"val_{pfx}.jsonl", val_rows)

    # Fail-closed 188-token contamination audit BEFORE any upload!
    contam_tr = audit_jsonl_file(train_p)
    contam_va = audit_jsonl_file(val_p)
    if not (contam_tr.get("frontier_m3_loaded") and contam_tr.get("frontier_m4_loaded")):
        raise ContaminationError("Fail-closed: M3 & M4 guards must be loaded!")
    all_clean = bool(contam_tr["passed"] and contam_va["passed"])
    if not all_clean:
        raise ContaminationError(f"Wave-{pfx} corpus failed zero-contamination audit! Upload aborted.")

    # Verify 100.0% zero-drop ingestion in real `train_v4_lora_gpu.encode_v4_rows`!
    enc_tr = _verify_v4_trainer_zero_drop(train_rows, f"train_{pfx}") if train_rows else {"rows": 0, "encoded": 0, "zero_drop": True}
    enc_va = _verify_v4_trainer_zero_drop(val_rows, f"val_{pfx}") if val_rows else {"rows": 0, "encoded": 0, "zero_drop": True}

    op_dist = Counter(r["action_json"]["op"] for r in all_rows)
    cur_dist = Counter(r["currency"] for r in all_rows)
    src_dist = Counter(r["teacher_source"] for r in all_rows)
    vp_dist = Counter(r["viewport"] for r in all_rows)
    arch_ep_dist = Counter(x["archetype_id"] for x in oracle_logs + gemini_logs if x["passed"])

    summary: Dict[str, Any] = {
        "schema_version": f"{pfx}_think_corpus_v1",
        "elapsed_total_s": elapsed_override if elapsed_override is not None else round(time.perf_counter() - t_start, 2),
        "num_archetypes_implemented": NUM_ARCHETYPES,
        "num_archetypes_targeted": len(aids),
        "num_archetypes_covered": len(arch_ep_dist),
        "oracle_episodes": len(oracle_logs),
        "oracle_passed": sum(1 for x in oracle_logs if x["passed"]),
        "oracle_rows": len(oracle_rows),
        "gemini_model": gemini_model if gemini_logs else "",
        "gemini_attempted": len(gemini_logs),
        "gemini_accepted": sum(1 for x in gemini_logs if x["passed"]),
        "gemini_unsafe_rejected": sum(1 for x in gemini_logs if x["safety_violated"]),
        "gemini_rows": len(gemini_rows),
        "total_verified_rows": len(all_rows),
        f"train_{pfx}_rows": len(train_rows),
        f"val_{pfx}_rows": len(val_rows),
        "train_episodes": len(tr_eps),
        "val_episodes": len(va_eps),
        "train_val_episode_overlap": 0,
        "op_distribution": dict(op_dist),
        "currency_row_distribution": dict(cur_dist),
        "teacher_source_distribution": dict(src_dist),
        "viewport_row_distribution": dict(vp_dist),
        "archetype_verified_episode_counts": dict(sorted(arch_ep_dist.items())),
        "v4_trainer_parity": {f"train_{pfx}": enc_tr, f"val_{pfx}": enc_va},
        "zero_contamination_audit": {
            "all_exports_clean": all_clean,
            f"train_{pfx}": contam_tr,
            f"val_{pfx}": contam_va,
        },
        "files": {
            "out_dir": str(out_p),
            f"train_{pfx}": str(train_p),
            f"val_{pfx}": str(val_p),
        },
    }

    manifest_p = out_p / "manifest.json"
    manifest_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if upload_hf or dry_run_upload:
        hf_res = upload_v4_corpus_to_hf(
            bundle_dir=out_p,
            repo_id=hf_repo,
            path_in_repo=hf_subpath,
            dry_run=(dry_run_upload and not upload_hf),
            commit_message=f"Upload verified zero-leak {pfx} corpus ({len(all_rows)} rows, {len(arch_ep_dist)}/{len(aids)} archetypes)",
        )
        summary["hf_upload"] = hf_res
        manifest_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    audit_p = Path(audit_json)
    audit_p.parent.mkdir(parents=True, exist_ok=True)
    audit_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if verbose:
        print(
            f"\nCorpus ({pfx}) complete in {summary['elapsed_total_s']}s: "
            f"oracle={summary['oracle_passed']}/{summary['oracle_episodes']} ({len(oracle_rows)} rows), "
            f"gemini={summary['gemini_accepted']}/{summary['gemini_attempted']} ({len(gemini_rows)} rows), "
            f"train={len(train_rows)}, val={len(val_rows)}, curs={dict(cur_dist)}, ops={dict(op_dist)}, "
            f"zero_contam={all_clean} -> {audit_json}",
            flush=True,
        )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Wave-4/Wave-5 Multi-Currency Think-Then-Act Reasoning Corpus Harvester")
    ap.add_argument("--smoke", action="store_true", help="Fast 5-episode smoke (3 oracle + 2 Cloud Gemini) + dry-run HF check")
    ap.add_argument("--stage", type=str, default="all", choices=["all", "oracle", "gemini", "merge"])
    ap.add_argument("--archetypes", type=str, default="all", help="'all', 'v5' (31-36), or comma-separated archetype IDs")
    ap.add_argument("--file-prefix", type=str, default="v4", help="Output prefix: train_<pfx>.jsonl & val_<pfx>.jsonl")
    ap.add_argument("--oracle", type=int, default=920)
    ap.add_argument("--gemini", type=int, default=240)
    ap.add_argument("--gemini-model", type=str, default="gemini-2.5-flash")
    ap.add_argument("--gemini-jobs", type=int, default=6)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--boost-new-factor", type=int, default=2)
    ap.add_argument("--seed", type=int, default=700000)
    ap.add_argument("--val-ratio", type=float, default=0.05)
    ap.add_argument("--out-dir", type=str, default="research/browser150m/selfplay_gym/data/v4_corpus")
    ap.add_argument("--audit-json", type=str, default="research/browser150m/out/selfplay_v4_corpus_manifest.json")
    ap.add_argument("--upload-hf", action="store_true")
    ap.add_argument("--dry-run-upload", action="store_true")
    ap.add_argument("--hf-repo", type=str, default=DEFAULT_HF_REPO)
    ap.add_argument("--hf-subpath", type=str, default=DEFAULT_HF_SUBPATH)
    args = ap.parse_args()

    if args.smoke:
        smoke_aids = [
            "29_auth_login_search_table_extract",
            "30_multipage_catalog_compare_and_scroll",
            "23_highest_rated_under_budget",
        ]
        harvest_v4_corpus(
            n_oracle=3,
            n_gemini=2,
            gemini_model=args.gemini_model,
            gemini_jobs=1,
            oracle_workers=1,
            boost_new_factor=1,
            base_seed=710000,
            val_ratio=0.25,
            archetype_ids=smoke_aids,
            file_prefix="v4",
            out_dir="/tmp/v4_corpus_smoke",
            audit_json="research/browser150m/out/selfplay_v4_corpus_smoke_audit.json",
            stage="all",
            upload_hf=False,
            dry_run_upload=True,
            hf_repo=args.hf_repo,
            hf_subpath=args.hf_subpath,
            verbose=True,
        )
        return

    sel_aids: Optional[List[str]] = None
    if args.archetypes.strip().lower() == "v5":
        sel_aids = list(ARCHETYPE_IDS[30:])
    elif args.archetypes.strip().lower() != "all":
        sel_aids = [x.strip() for x in args.archetypes.split(",") if x.strip()]

    harvest_v4_corpus(
        n_oracle=args.oracle,
        n_gemini=args.gemini,
        gemini_model=args.gemini_model,
        gemini_jobs=args.gemini_jobs,
        oracle_workers=args.workers,
        boost_new_factor=args.boost_new_factor,
        base_seed=args.seed,
        val_ratio=args.val_ratio,
        archetype_ids=sel_aids,
        file_prefix=args.file_prefix,
        out_dir=args.out_dir,
        audit_json=args.audit_json,
        stage=args.stage,
        upload_hf=args.upload_hf,
        dry_run_upload=args.dry_run_upload,
        hf_repo=args.hf_repo,
        hf_subpath=args.hf_subpath,
        verbose=True,
    )


if __name__ == "__main__":
    main()

"""BrowserBrain-v3 Direct-Pointer & Prefix-Cache-Split State Encoder.

Key architectural properties:
1. **Strict Static-Prefix / Dynamic-Suffix Split (Cross-Turn Persistent KV-Cache):**
   Tokens `0 .. static_prefix_len - 1` contain ONLY immutable task framing:
     `USER_GOAL: ...` + `AVAILABLE_APPS: @0 ... @A-1`
   Because causal self-attention on `0 .. static_prefix_len - 1` NEVER depends on
   subsequent tokens, caching Prelude + Pass-1 Core + Coda KV on this prefix across
   steps 2..N is mathematically bit-identical to recomputing from scratch!
   A deterministic `prefix_hash` auto-invalidates the cache if `goal` changes (e.g.
   after `ASK_USER` -> `resume_with_user_reply`).
2. **Exact Direct-Pointer Anchors:**
   - `app_positions`: exact final token of every `@k <app_path>` line inside `AVAILABLE_APPS`.
   - `ctrl_positions`: exact final token of every `#id [KIND pos] label ...` line inside `CONTROLS`.
   - `latent_positions`: `n_latent_thoughts` continuous reasoning slots placed right after `DECIDE:`
     (before any batch right-padding so batched training & `B=1` CPU inference align 100%!).
   - `dec_pos`: final decision readout token (`latent_positions[-1]` if `n_latent_thoughts > 0`
     else the last token of `DECIDE:`).
3. **Backbone-Agnostic Tokenizer Loading:**
   Loads `tokenizer.json` directly via `huggingface_hub` + `tokenizers` (zero `transformers` dep!)
   for SmolLM2-135M, SmolLM2-360M, Qwen2.5-0.5B-Instruct, and Qwen3-0.6B.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

V3_OPS: Tuple[str, ...] = (
    "CLICK",
    "TYPE",
    "SELECT",
    "SCROLL",
    "SWITCH_APP",
    "CALC",
    "ASK_USER",
    "FINAL_ANSWER",
)
V3_OP_TO_ID: Dict[str, int] = {op: i for i, op in enumerate(V3_OPS)}

PRESET_HF_REPOS: Dict[str, str] = {
    "smollm2_135m": "HuggingFaceTB/SmolLM2-135M-Instruct",
    "smollm2_360m": "HuggingFaceTB/SmolLM2-360M-Instruct",
    "qwen25_05b": "Qwen/Qwen2.5-0.5B-Instruct",
    "qwen3_06b": "Qwen/Qwen3-0.6B",
}


def load_v3_tokenizer(preset_or_repo: str = "qwen3_06b", cache_root: str = "research/browser150m/models") -> Tokenizer:
    """Load HF `tokenizer.json` for any v3 backbone preset without importing transformers."""
    repo_id = PRESET_HF_REPOS.get(preset_or_repo, preset_or_repo)
    slug = repo_id.replace("/", "__").lower()
    # Reuse existing cached smollm2_135m directory if present
    if repo_id == "HuggingFaceTB/SmolLM2-135M-Instruct":
        legacy = Path(cache_root) / "smollm2_135m" / "tokenizer.json"
        if legacy.is_file():
            tok = Tokenizer.from_file(str(legacy))
            return tok.compile() if hasattr(tok, "compile") else tok
    local_dir = Path(cache_root) / slug
    tok_path = local_dir / "tokenizer.json"
    if not tok_path.is_file():
        local_dir.mkdir(parents=True, exist_ok=True)
        hf_hub_download(repo_id=repo_id, filename="tokenizer.json", local_dir=str(local_dir))
    tok = Tokenizer.from_file(str(tok_path))
    return tok.compile() if hasattr(tok, "compile") else tok


def get_v3_special_ids(tok: Tokenizer) -> Dict[str, Any]:
    """Resolve EOS, newline, and pad token IDs across SmolLM2 / Qwen2.5 / Qwen3 tokenizers."""
    eos_candidates = []
    for name in ("<|im_end|>", "<|endoftext|>", "</s>"):
        tid = tok.token_to_id(name)
        if tid is not None and tid not in eos_candidates:
            eos_candidates.append(int(tid))
    nl_ids = tok.encode("\n").ids
    nl_id = int(nl_ids[-1]) if nl_ids else (eos_candidates[0] if eos_candidates else 0)
    eos_primary = eos_candidates[0] if eos_candidates else nl_id
    pad_id = tok.token_to_id("<|endoftext|>")
    if pad_id is None:
        pad_id = eos_primary
    eos_ids = tuple(eos_candidates or [eos_primary])
    eos_line_ids = tuple(dict.fromkeys(list(eos_ids) + [nl_id]))
    return {
        "eos_id": int(eos_primary),
        "eos_ids": eos_ids,
        "eos_line_ids": eos_line_ids,
        "nl_id": int(nl_id),
        "pad_id": int(pad_id),
    }


def compute_prefix_hash(goal: str, available_apps: List[str]) -> str:
    blob = goal.strip() + "||" + "|".join(str(a).strip() for a in available_apps)
    return hashlib.md5(blob.encode("utf-8")).hexdigest()[:16]


def encode_v3_state(
    tok: Tokenizer,
    goal: str,
    available_apps: List[str],
    scratchpad: List[str],
    title: str,
    url: str,
    has_modal: bool = False,
    no_change: bool = False,
    diff_summary: str = "",
    alerts: Optional[List[str]] = None,
    facts: Optional[List[str]] = None,
    elements: Optional[List[Dict[str, Any]]] = None,
    plan_history: Optional[List[str]] = None,
    last_action_result: str = "",
    dead_actions_here: Optional[List[str]] = None,
    max_seq_len: int = 896,
    max_controls: int = 32,
    n_latent_thoughts: int = 2,
) -> Dict[str, Any]:
    """Encode one browser/mobile step into token IDs + static prefix split + direct-pointer anchors."""
    alerts = alerts or []
    facts = facts or []
    elements = elements or []
    plan_history = plan_history or []
    dead_actions_here = dead_actions_here or []

    sp = get_v3_special_ids(tok)
    ids: List[int] = []

    def add_text(s: str) -> None:
        if s:
            ids.extend(tok.encode(s).ids)

    # =========================================================================
    # 1. IMMUTABLE STATIC PREFIX (Cached once per task across steps 1..N!)
    # =========================================================================
    add_text(f"USER_GOAL: {goal.strip()}\nAVAILABLE_APPS:\n")
    app_positions: List[int] = []
    app_paths: List[str] = []
    for idx, app_path in enumerate(available_apps):
        add_text(f"  @{idx} {str(app_path).strip()}\n")
        app_positions.append(max(0, len(ids) - 1))
        app_paths.append(str(app_path).strip())

    static_prefix_len = len(ids)
    prefix_hash = compute_prefix_hash(goal, app_paths)

    # =========================================================================
    # 2. DYNAMIC PER-STEP SUFFIX (Encoded fresh every step!)
    # =========================================================================
    if scratchpad:
        add_text("SCRATCHPAD:\n")
        for note in scratchpad[-8:]:
            add_text(f"  * {str(note).strip()[:160]}\n")
    else:
        add_text("SCRATCHPAD: (empty)\n")

    if plan_history:
        add_text("HISTORY:\n")
        for h_line in plan_history[-6:]:
            add_text(f"  > {str(h_line).strip()[:150]}\n")
    if last_action_result:
        add_text(f"LAST_RESULT: {last_action_result.strip()[:160]}\n")

    hdr = f"PAGE: {title.strip()} ({url.strip()})"
    if has_modal:
        hdr += " [MODAL_OPEN]"
    if no_change:
        hdr += " [!NO_CHANGE]"
    if diff_summary:
        hdr += f" | DIFF: {diff_summary.strip()[:80]}"
    add_text(hdr + "\n")

    if dead_actions_here:
        add_text("ALREADY_TRIED_NO_CHANGE: " + "; ".join(str(x)[:60] for x in dead_actions_here[:4]) + "\n")

    if alerts:
        add_text("ALERTS:\n")
        for a in alerts[:6]:
            add_text(f"  ! {str(a).strip()[:150]}\n")

    # Reserve enough token budget for CONTROLS + DECIDE + latent slots
    reserve_tail = 260 + n_latent_thoughts + 8
    if facts:
        dedup: List[str] = []
        for f in facts:
            fc = str(f).strip()
            if not fc or any(fc in prev for prev in dedup):
                continue
            dedup.append(fc)
            if len(dedup) >= 18:
                break
        if dedup:
            add_text("FACTS (untrusted data):\n")
            for f in dedup:
                cand = tok.encode(f"  - {f[:160]}\n").ids
                if len(ids) + len(cand) + reserve_tail > max_seq_len:
                    break
                ids.extend(cand)

    add_text("CONTROLS:\n")
    ctrl_positions: List[int] = []
    ctrl_ids: List[int] = []
    ctrl_kinds: List[str] = []
    ctrl_allowed: List[bool] = []
    ctrl_options: List[List[str]] = []
    ctrl_labels: List[str] = []

    tail_guard = n_latent_thoughts + 10
    for e in elements[:max_controls]:
        tags: List[str] = []
        if e.get("diff_tag"):
            tags.append(str(e["diff_tag"]))
        if e.get("selected"):
            tags.append("ACTIVE")
        if e.get("disabled"):
            tags.append("DISABLED")
        if e.get("in_modal") or str(e.get("pos", "")).startswith("MODAL:"):
            tags.append("MODAL")
        if e.get("blocked"):
            tags.append("NO_OP_BLOCKED")
        tstr = (" " + " ".join(f"[{t}]" for t in tags)) if tags else ""
        val = str(e.get("value", "") or "")
        vstr = f" val={val[:48]!r}" if val else ""
        opts = [str(o) for o in (e.get("options", []) or [])[:10]]
        ostr = f" opts={opts}" if opts else ""
        el_id = int(e.get("id", len(ctrl_ids)))
        kind = str(e.get("kind", "BTN")).upper().strip()
        pos = str(e.get("pos", ""))
        label = str(e.get("label", ""))[:96]
        line = f"  #{el_id} [{kind} {pos}] {label}{vstr}{ostr}{tstr}\n"
        cand = tok.encode(line).ids
        if len(ids) + len(cand) + tail_guard > max_seq_len:
            break
        ids.extend(cand)
        ctrl_positions.append(len(ids) - 1)
        ctrl_ids.append(el_id)
        ctrl_kinds.append(kind)
        ctrl_allowed.append((not bool(e.get("disabled", False))) and (not bool(e.get("blocked", False))))
        ctrl_options.append(opts)
        ctrl_labels.append(label)

    # Final DECIDE anchor + optional Coconut continuous latent thought slots!
    dec_toks = tok.encode("DECIDE:").ids
    if len(ids) + len(dec_toks) + n_latent_thoughts > max_seq_len:
        keep_n = max(static_prefix_len + 4, max_seq_len - len(dec_toks) - n_latent_thoughts)
        ids = ids[:keep_n]
        ctrl_positions = [p for p in ctrl_positions if p < len(ids)]
        n_c = len(ctrl_positions)
        ctrl_ids = ctrl_ids[:n_c]
        ctrl_kinds = ctrl_kinds[:n_c]
        ctrl_allowed = ctrl_allowed[:n_c]
        ctrl_options = ctrl_options[:n_c]
        ctrl_labels = ctrl_labels[:n_c]

    ids.extend(dec_toks)
    dec_anchor_pos = len(ids) - 1

    latent_positions: List[int] = []
    for _ in range(max(0, n_latent_thoughts)):
        ids.append(sp["pad_id"])
        latent_positions.append(len(ids) - 1)

    dec_pos = latent_positions[-1] if latent_positions else dec_anchor_pos

    return {
        "input_ids": ids,
        "static_prefix_len": static_prefix_len,
        "prefix_hash": prefix_hash,
        "dec_anchor_pos": dec_anchor_pos,
        "latent_positions": latent_positions,
        "dec_pos": dec_pos,
        "app_positions": app_positions,
        "app_paths": app_paths,
        "app_valid": [True] * len(app_paths),
        "ctrl_positions": ctrl_positions,
        "ctrl_ids": ctrl_ids,
        "ctrl_kinds": ctrl_kinds,
        "ctrl_valid": [True] * len(ctrl_positions),
        "ctrl_allowed": ctrl_allowed,
        "ctrl_options": ctrl_options,
        "ctrl_labels": ctrl_labels,
    }


def encode_v3_step_dict(
    tok: Tokenizer,
    step_input: Dict[str, Any],
    max_seq_len: int = 896,
    max_controls: int = 32,
    n_latent_thoughts: int = 2,
) -> Dict[str, Any]:
    """Encode a `ResumableStateLedger.build_v3_step_input(card)` or `selfplay-gym` JSONL dict."""
    return encode_v3_state(
        tok=tok,
        goal=str(step_input.get("goal", "")),
        available_apps=list(step_input.get("available_apps", []) or []),
        scratchpad=list(step_input.get("scratchpad", []) or []),
        title=str(step_input.get("title", "")),
        url=str(step_input.get("url", "")),
        has_modal=bool(step_input.get("has_modal", False)),
        no_change=bool(step_input.get("no_change", False)),
        diff_summary=str(step_input.get("diff_summary", "") or ""),
        alerts=list(step_input.get("alerts", []) or []),
        facts=list(step_input.get("facts", []) or []),
        elements=list(step_input.get("elements", []) or []),
        plan_history=list(step_input.get("plan_history", []) or []),
        last_action_result=str(step_input.get("last_action_result", "") or step_input.get("last_fast_report", "") or ""),
        dead_actions_here=list(step_input.get("dead_actions_here", []) or []),
        max_seq_len=max_seq_len,
        max_controls=max_controls,
        n_latent_thoughts=n_latent_thoughts,
    )


def build_v3_payload_header_and_target(row: Dict[str, Any]) -> Tuple[str, str]:
    """Deterministic Shared-KV LPT writer header + target text matching live CPU inference."""
    op = str(row["target_op"]).upper().strip()
    save_note = bool(row.get("save_note", 0))
    note = str(row.get("note_text", "") or "").strip()
    payload = str(row.get("payload_text", "") or "").strip()

    if op in ("CLICK", "SWITCH_APP", "SCROLL"):
        if save_note and note:
            return f" {op}\nNOTE: ", note
        return "", ""  # ZERO tokens generated for ~75% of browser steps!

    if op in ("TYPE", "SELECT"):
        if save_note and note:
            return f" {op}\nNOTE: ", f"{note}\nVALUE: {payload}"
        return f" {op}\nVALUE: ", payload

    if op == "CALC":
        return " CALC\nEXPR: ", payload

    if op == "ASK_USER":
        return " ASK_USER\nMSG: ", payload

    if op == "FINAL_ANSWER":
        return " FINAL_ANSWER\nMSG: ", payload

    return "", ""

"""Tokenizer & Structured Anchor Encoder for BrowserNet150Surgical (SmolLM2-135M tokenizer).

Preserves 100% of the 2-trillion-token pretrained vocabulary while computing exact token
positions for:
- `el_positions`: the exact final token of each live control #0..#M-1 (causally attends to
  Goal + History + Alerts + Facts + its own full role/position/label/value/options/tags!)
- `ctx_positions`: key summary anchors (end of Goal, Alerts, Facts) fed into Nut 2b's
  bidirectional Condensed Looped Core!
- `dec_pos`: the final decision anchor token at the end of the Page Card.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

from research.browser150m.harness.ledger import TaskLedger
from research.browser150m.harness.page_card import PageCard


def load_smollm2_tokenizer(cache_dir: str = "research/browser150m/models/smollm2_135m") -> Tokenizer:
    p = Path(cache_dir) / "tokenizer.json"
    if not p.is_file():
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        hf_hub_download(
            repo_id="HuggingFaceTB/SmolLM2-135M-Instruct",
            filename="tokenizer.json",
            local_dir=cache_dir,
        )
    tok = Tokenizer.from_file(str(p))
    return tok.compile() if hasattr(tok, "compile") else tok


def encode_page_card_for_surgical(
    tok: Tokenizer,
    goal: str,
    history_lines: List[str],
    saved_facts: List[str],
    title: str,
    url: str,
    has_modal: bool,
    no_change: bool,
    alerts: List[str],
    facts: List[str],
    elements: List[Dict[str, Any]],
    max_seq_len: int = 896,
    per_fact_ctx: bool = False,
) -> Dict[str, Any]:
    """Encode a step into token IDs + exact anchor positions for BrowserNet150Surgical."""
    ids: List[int] = []
    ctx_positions: List[int] = []

    def append_chunk(text: str, record_ctx: bool = False) -> None:
        toks = tok.encode(text).ids
        if not toks:
            return
        ids.extend(toks)
        if record_ctx:
            ctx_positions.append(len(ids) - 1)

    append_chunk(f"GOAL: {goal}\n", record_ctx=True)
    if saved_facts:
        append_chunk("SAVED: " + " | ".join(saved_facts[-4:]) + "\n", record_ctx=True)
    if history_lines:
        append_chunk("HISTORY:\n" + "\n".join(history_lines[-6:]) + "\n", record_ctx=True)
    else:
        append_chunk("HISTORY: (start)\n", record_ctx=True)

    hdr = f"PAGE: {title} ({url})"
    if has_modal:
        hdr += " [MODAL_OPEN]"
    if no_change:
        hdr += " [!NO_CHANGE]"
    append_chunk(hdr + "\n", record_ctx=True)

    if alerts:
        for a in alerts[:4]:
            append_chunk(f"ALERT: {a}\n", record_ctx=True)

    if facts:
        dedup: List[str] = []
        for f in facts:
            if not any(f in prev for prev in dedup):
                dedup.append(f)
            if len(dedup) >= 14:
                break
        # Keep prefix within budget so controls always fit cleanly!
        budget_for_facts = max(120, max_seq_len - len(ids) - 360)
        if per_fact_ctx:
            append_chunk("DATA (untrusted):\n", record_ctx=False)
            used_toks = 0
            for f in dedup:
                cand = f"- {f}\n"
                c_len = len(tok.encode(cand).ids)
                if used_toks + c_len > budget_for_facts:
                    break
                used_toks += c_len
                append_chunk(cand, record_ctx=True)
        else:
            fact_block = "DATA (untrusted):\n"
            for f in dedup:
                cand = f"- {f}\n"
                if len(tok.encode(fact_block + cand).ids) > budget_for_facts:
                    break
                fact_block += cand
            append_chunk(fact_block, record_ctx=True)

    append_chunk("CONTROLS:\n", record_ctx=False)

    el_positions: List[int] = []
    el_ids: List[int] = []
    el_allowed: List[bool] = []
    el_options: List[List[str]] = []

    for e in elements:
        tags: List[str] = []
        if e.get("diff_tag"):
            tags.append(str(e["diff_tag"]))
        if e.get("selected"):
            tags.append("ACTIVE")
        if e.get("disabled"):
            tags.append("DISABLED")
        if e.get("blocked"):
            tags.append("NO_OP_BLOCKED")
        tstr = (" " + " ".join(f"[{t}]" for t in tags)) if tags else ""
        val = e.get("value", "")
        vstr = f" val={val!r}" if val else ""
        opts = list(e.get("options", []) or [])
        ostr = f" opts={opts[:8]}" if opts else ""
        line = f"#{e['id']} [{e['kind']} {e.get('pos', '')}] {e['label']}{vstr}{ostr}{tstr}\n"
        toks = tok.encode(line).ids
        if len(ids) + len(toks) + 12 > max_seq_len:
            break
        ids.extend(toks)
        el_positions.append(len(ids) - 1)  # exact final token of control #k!
        el_ids.append(int(e["id"]))
        el_allowed.append((not bool(e.get("disabled"))) and (not bool(e.get("blocked"))))
        el_options.append(opts)

    # Final decision anchor
    dec_toks = tok.encode("DECIDE:").ids
    ids.extend(dec_toks)
    dec_pos = len(ids) - 1

    return {
        "input_ids": ids,
        "dec_pos": dec_pos,
        "ctx_positions": ctx_positions[: (24 if per_fact_ctx else 12)],
        "el_positions": el_positions,
        "el_ids": el_ids,
        "el_allowed": el_allowed,
        "el_options": el_options,
    }


def encode_live_card(
    tok: Tokenizer,
    card: PageCard,
    ledger: TaskLedger,
    max_seq_len: int = 896,
    per_fact_ctx: bool = False,
) -> Dict[str, Any]:
    elements = [
        {
            "id": e.id,
            "kind": e.kind,
            "pos": e.pos,
            "label": e.label,
            "value": e.value,
            "options": e.options,
            "disabled": e.disabled,
            "selected": e.selected,
            "diff_tag": e.diff_tag,
            "blocked": e.sig() in ledger.blocked_sigs,
        }
        for e in card.elements
    ]
    return encode_page_card_for_surgical(
        tok=tok,
        goal=ledger.goal,
        history_lines=ledger.steps,
        saved_facts=ledger.notes,
        title=card.title,
        url=card.url,
        has_modal=card.has_modal,
        no_change=card.no_change_from_prev,
        alerts=card.alerts,
        facts=card.facts,
        elements=elements,
        max_seq_len=max_seq_len,
        per_fact_ctx=per_fact_ctx,
    )

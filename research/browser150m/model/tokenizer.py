"""Nut 1: Tight 24k Browser-Native Tokenizer + Structured Page-Card Encoder.

Replaces bloated 150k-250k multilingual dictionaries (which steal >50% of a 150M budget)
with a razor-sharp 24,576-token browser vocabulary + dedicated structural tokens so every
clickable element begins with an exact [EL] anchor token for the Nut 4 Element Pointer Head.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from research.browser150m.harness.ledger import TaskLedger
from research.browser150m.harness.page_card import PageCard

SPECIAL_TOKENS = [
    "[PAD]",
    "[UNK]",
    "[BOS]",
    "[EOS]",
    "[DEC]",          # Decision summary token (feeds Action, Pointer query, Critic, Halting heads)
    "[GOAL]",
    "[HIST]",
    "[FACTS]",
    "[ALERT]",
    "[PAGE]",
    "[EL]",           # Exact pointer anchor placed right before every live control #0..#63
    "[BTN]",
    "[INP]",
    "[SEL]",
    "[CHK]",
    "[RAD]",
    "[LNK]",
    "[TXT]",
    "[MODAL]",
    "[NEW]",
    "[CHG]",
    "[ACTIVE]",
    "[DISABLED]",
    "[BLOCKED]",
    "[NO_CHANGE]",
    "[TYPE_VAL]",     # Prefix when waking the on-demand micro-text writer for `type`/`select`
    "[DONE_ANS]",     # Prefix when waking the on-demand micro-text writer for `done`
]

KIND_TOKEN = {
    "BTN": "[BTN]",
    "INP": "[INP]",
    "SEL": "[SEL]",
    "CHK": "[CHK]",
    "RAD": "[RAD]",
    "LNK": "[LNK]",
    "TXT": "[TXT]",
}

ACTION_NAMES = ["click", "type", "select", "scroll", "done"]
ACTION_TO_ID = {a: i for i, a in enumerate(ACTION_NAMES)}


def train_browser_tokenizer(
    corpus_texts: List[str],
    save_path: str,
    vocab_size: int = 24576,
) -> Tokenizer:
    """Train a compact byte-level BPE tokenizer tuned to English + browser Page Cards."""
    tok = Tokenizer(models.BPE(unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(corpus_texts, trainer=trainer)
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    tok.save(save_path)
    return tok


def load_or_build_default_tokenizer(save_path: str = "research/browser150m/model/browser_tok_24k.json") -> Tokenizer:
    p = Path(save_path)
    if p.is_file():
        return Tokenizer.from_file(str(p))
    # Bootstrap seed corpus covering UI, web forms, dates, numbers, URLs, and English syntax
    seed = [
        "Search products filter sort price low to high rating in stock out of stock add to cart checkout promo code apply",
        "Flight nonstop baggage included departure arrival passenger seat window aisle confirm booking confirmation code",
        "Issue ticket priority critical high medium low assignee status open resolved in progress save changes settings",
        "Account balance checking savings transfer amount memo confirm dialog transactions category month card freeze unfreeze",
        "Kanban board backlog review done owner tag blocked admin security rotate api key expiry days accordion expand",
        "Doctor specialty insurance member id appointment slot afternoon morning clinic hours phone reschedule cancel",
        "Accept essential cookies dismiss close popup modal subscribe spam validation error required format date checkbox",
        "Submit claim reimbursement register domain compliance policy refurbished archive discontinued backtrack order sku",
        "Display name profile save delete account price monthly pin note refresh sync list email zip phone address",
        "0 1 2 3 4 5 6 7 8 9 $ % @ . / - _ : # + = ( ) [ ] { } , ; ! ? ' \" true false yes no OK ERR NEW CHG",
        "January February March April May June July August September October November December Monday Tuesday Wednesday Thursday Friday Saturday Sunday",
    ] * 40
    return train_browser_tokenizer(seed, save_path, vocab_size=8192)


def encode_step(
    tok: Tokenizer,
    card: PageCard,
    ledger: TaskLedger,
    max_seq_len: int = 512,
) -> Dict[str, object]:
    """Encode (Goal + Task Ledger + Page Card) into exact token IDs + [EL] pointer anchor indices.

    Returns:
      input_ids: List[int]
      dec_pos: int (index of [DEC] summary token)
      el_positions: List[int] (exact token index of each control's [EL] anchor, aligned with card.elements)
      el_ids: List[int] (element.id corresponding to each pointer slot)
      el_allowed: List[bool] (False if DISABLED or NO_OP_BLOCKED)
    """
    el_tok_id = tok.token_to_id("[EL]")
    dec_tok_id = tok.token_to_id("[DEC]")
    bos_id = tok.token_to_id("[BOS]")

    parts: List[str] = []
    parts.append(f"[GOAL] {ledger.goal}")
    if ledger.notes:
        parts.append("[FACTS] " + " | ".join(ledger.notes[-4:]))
    if ledger.steps:
        parts.append("[HIST] " + " ; ".join(ledger.steps[-5:]))
    hdr = f"[PAGE] {card.title}"
    if card.has_modal:
        hdr += " [MODAL]"
    if card.no_change_from_prev:
        hdr += " [NO_CHANGE]"
    parts.append(hdr)
    if card.alerts:
        parts.append("[ALERT] " + " | ".join(card.alerts[:4]))
    if card.facts:
        dedup = []
        for f in card.facts:
            if not any(f in prev for prev in dedup):
                dedup.append(f)
            if len(dedup) >= 12:
                break
        parts.append("[FACTS] " + " | ".join(dedup))

    prefix_ids = [bos_id] + tok.encode("\n".join(parts)).ids
    # Reserve space for controls + [DEC]
    max_prefix = max(128, max_seq_len - 260)
    if len(prefix_ids) > max_prefix:
        prefix_ids = prefix_ids[:max_prefix]

    ids = list(prefix_ids)
    el_positions: List[int] = []
    el_ids: List[int] = []
    el_allowed: List[bool] = []

    for e in card.elements:
        kind_t = KIND_TOKEN.get(e.kind, "[BTN]")
        flags = []
        if e.diff_tag == "+NEW":
            flags.append("[NEW]")
        elif e.diff_tag == "~CHG":
            flags.append("[CHG]")
        if e.selected:
            flags.append("[ACTIVE]")
        if e.disabled:
            flags.append("[DISABLED]")
        if e.sig() in ledger.blocked_sigs:
            flags.append("[BLOCKED]")
        val_part = f" ={e.value}" if e.value else ""
        opt_part = f" ({','.join(e.options[:6])})" if e.options else ""
        seg = f" {kind_t} {e.pos} {e.label}{val_part}{opt_part}" + (" " + " ".join(flags) if flags else "")
        seg_ids = tok.encode(seg).ids
        if len(ids) + 1 + len(seg_ids) + 2 > max_seq_len:
            break
        el_positions.append(len(ids))
        el_ids.append(e.id)
        el_allowed.append((not e.disabled) and (e.sig() not in ledger.blocked_sigs))
        ids.append(el_tok_id)
        ids.extend(seg_ids)

    dec_pos = len(ids)
    ids.append(dec_tok_id)

    return {
        "input_ids": ids,
        "dec_pos": dec_pos,
        "el_positions": el_positions,
        "el_ids": el_ids,
        "el_allowed": el_allowed,
    }

"""General Unicode-to-ASCII UI Icon & Symbol Normalizer for Compiled Page Cards.

Small on-device language models (135M-600M) often split rare UI pictographs (like `☰`, `🔍`,
`✕`, `★`, `⚙`, `🛒`, `→`, `·`) into unfamiliar multi-byte UTF-8 tokens, causing subgoal
mis-spellings or missed controls. This module performs 100% domain-agnostic, pure
Unicode-to-ASCII normalization on PageCard text while preserving element IDs, DOM bindings,
currency symbols (`$`, `₹`, `€`, `£`, `¥`), and exact numeric/option values.
"""
from __future__ import annotations

import copy
import re
import unicodedata
from typing import Dict, List, Tuple

from research.browser150m.harness.page_card import PageCard, PageElement

# Pure Unicode UI pictograph / icon -> clean ASCII equivalents (always normalized, 100% domain-agnostic).
UNICODE_ICON_MAP: Dict[str, str] = {
    # Navigation / menu / drawer / action pictographs (rare multi-byte UTF-8 tokens!)
    "\u2630": "Menu",      # ☰ TRIGRAM FOR HEAVEN (hamburger menu)
    "\u2261": "Menu",      # ≡ IDENTICAL TO (alternate hamburger)
    "\u22ee": "More",      # ⋮ VERTICAL ELLIPSIS (kebab menu)
    "\u22ef": "More",      # ⋯ MIDLINE HORIZONTAL ELLIPSIS (meatball menu)
    "\u2699": "Settings",  # ⚙ GEAR
    "\U0001f50d": "Search",  # 🔍
    "\U0001f50e": "Search",  # 🔎
    "\U0001f3e0": "Home",    # 🏠
    "\U0001f6d2": "Cart",    # 🛒
    "\U0001f6cd": "Bag",     # 🛍
    "\U0001f514": "Alerts",  # 🔔
    "\U0001f464": "Account", # 👤
    "\U0001f5d1": "Delete",  # 🗑
    "\U0001f512": "Lock",    # 🔒
    "\U0001f513": "Unlock",  # 🔓
    "\U0001f4cd": "Location",# 📍
    "\U0001f4c5": "Calendar",# 📅
    "\u23f0": "Time",        # ⏰
    "\U0001f4de": "Call",    # 📞
    "\u2709": "Mail",        # ✉
    "\U0001f4ac": "Chat",    # 💬
    "\u26a0": "Warning",     # ⚠
    "\u2139": "Info",        # ℹ
    "\u270f": "Edit",        # ✏
    "\u270e": "Edit",        # ✎
    # Status / close / check pictographs
    "\u2715": "Close",     # ✕ MULTIPLICATION X
    "\u2716": "Close",     # ✖ HEAVY MULTIPLICATION X
    "\u2718": "Close",     # ✘ HEAVY BALLOT X
    "\u274c": "Close",     # ❌ CROSS MARK
    "\u2713": "OK",        # ✓ CHECK MARK
    "\u2714": "OK",        # ✔ HEAVY CHECK MARK
    "\u2705": "OK",        # ✅ WHITE HEAVY CHECK MARK
    "\u2b50": "Rating",    # ⭐ EMOJI STAR
    "\u2764": "Favorite",  # ❤ HEAVY BLACK HEART
    "\u2665": "Favorite",  # ♥ BLACK HEART SUIT
    # UI directional triangles / chevrons
    "\u25b2": "Up",        # ▲
    "\u25bc": "Down",      # ▼
    "\u25b8": ">",         # ▸
    "\u25be": "v",         # ▾
    "\u25c0": "<",         # ◀
    "\u25b6": ">",         # ▶
    "\u2039": "<",         # ‹
    "\u203a": ">",         # ›
    "\u00ab": "<<",        # «
    "\u00bb": ">>",        # »
    # Invisible / whitespace control characters (always stripped/normalized)
    "\u00a0": " ",         # NBSP
    "\ufe0f": "",          # VARIATION SELECTOR-16
    "\ufe0e": "",          # VARIATION SELECTOR-15
    "\u200b": "",          # ZERO WIDTH SPACE
}

# Optional typographic punctuation folding (used when strict_ascii_punctuation=True)
UNICODE_TYPOGRAPHY_MAP: Dict[str, str] = {
    "\u2605": "Rating",    # ★ BLACK STAR
    "\u2606": "Rating",    # ☆ WHITE STAR
    "\u2192": "->",        # →
    "\u2190": "<-",        # ←
    "\u2191": "Up",        # ↑
    "\u2193": "Down",      # ↓
    "\u00b7": "|",         # · MIDDLE DOT
    "\u2022": "-",         # • BULLET
    "\u2014": "-",         # — EM DASH
    "\u2013": "-",         # – EN DASH
    "\u2026": "...",       # … HORIZONTAL ELLIPSIS
    "\u2265": ">=",        # ≥ GREATER-THAN OR EQUAL TO
    "\u2264": "<=",        # ≤ LESS-THAN OR EQUAL TO
    "\u2260": "!=",        # ≠ NOT EQUAL TO
    "\u2018": "'",         # ‘
    "\u2019": "'",         # ’
    "\u201c": '"',         # “
    "\u201d": '"',         # ”
}

# Currency symbols & standard typography preserved intact by default (in-vocab for SmolLM2/Qwen!)
PRESERVED_UNICODE_CHARS = {"\u20b9", "\u20ac", "\u00a3", "\u00a5"}  # ₹ € £ ¥

_MULTI_SPACE_RE = re.compile(r"\s+")
# Numeric dimension/multiplication sign `×` (e.g., 390×844 -> 390x844)
_NUMERIC_CROSS_RE = re.compile(r"(?<=\d)\u00d7(?=\d)")
# Standalone close-cross `×` (e.g. "×" -> "Close", "× Close" -> "Close")
_STANDALONE_CROSS_CLOSE_RE = re.compile(r"(?<!\d)\u00d7\s*(?=close\b)", re.I)
_STANDALONE_CROSS_RE = re.compile(r"(?<!\d)\u00d7(?!\d)")


def normalize_ascii_text(
    text: str,
    drop_redundant_icon_prefix: bool = False,
    strict_ascii_punctuation: bool = False,
) -> Tuple[str, int]:
    """Normalize rare Unicode UI icons and pictographs to clean ASCII.

    Args:
        text: Input label, alert, or fact line.
        drop_redundant_icon_prefix: If True and a UI control starts with a mapped icon
            followed by descriptive ASCII text (e.g. `☰ Filters`), emit `Filters`
            instead of `Menu Filters`.
        strict_ascii_punctuation: If True, also fold standard typography (`·`, `★`, `≥`,
            `→`, smart quotes) to pure ASCII. Default False preserves in-vocabulary
            punctuation while still replacing all rare UI icons (`☰`, `🔍`, `✕`, emojis).

    Returns:
        (normalized_text, num_replacements)
    """
    if not text:
        return "", 0

    replacements = 0
    s = text

    # Handle numeric × -> ASCII 'x' and standalone close-cross × -> 'Close'
    if "\u00d7" in s:
        s_num = _NUMERIC_CROSS_RE.sub("x", s)
        if s_num != s:
            replacements += 1
            s = s_num
        s_cls = _STANDALONE_CROSS_CLOSE_RE.sub("", s)
        if s_cls != s:
            replacements += 1
            s = s_cls
        s_std = _STANDALONE_CROSS_RE.sub(" Close ", s)
        if s_std != s:
            replacements += 1
            s = s_std

    out_chars: List[str] = []
    for idx, ch in enumerate(s):
        if ch in UNICODE_ICON_MAP:
            mapped = UNICODE_ICON_MAP[ch]
            replacements += 1
            if drop_redundant_icon_prefix and idx == 0 and mapped in ("Menu", "More", "Search", "Settings"):
                rest = s[idx + 1 :].strip()
                if rest and any(c.isalpha() for c in rest):
                    continue
            if mapped:
                if mapped[0].isalnum():
                    out_chars.append(f" {mapped} ")
                else:
                    out_chars.append(mapped)
            continue

        if ch in UNICODE_TYPOGRAPHY_MAP:
            if strict_ascii_punctuation:
                mapped = UNICODE_TYPOGRAPHY_MAP[ch]
                replacements += 1
                if mapped[0].isalnum():
                    out_chars.append(f" {mapped} ")
                else:
                    out_chars.append(f" {mapped} " if mapped in ("|", "->", "<-", ">=", "<=", "!=") else mapped)
            else:
                out_chars.append(ch)
            continue

        if ord(ch) < 128 or ch in PRESERVED_UNICODE_CHARS:
            out_chars.append(ch)
            continue

        # Fallback: NFKD ASCII fold for accented letters; drop unmapped symbol/emoji codepoints
        decomposed = unicodedata.normalize("NFKD", ch)
        ascii_part = "".join(c for c in decomposed if ord(c) < 128)
        if ascii_part:
            out_chars.append(ascii_part)
            replacements += 1
        else:
            out_chars.append(" ")
            replacements += 1

    cleaned = _MULTI_SPACE_RE.sub(" ", "".join(out_chars)).strip()
    cleaned = re.sub(r"\s+([,.;:?!\)\]])", r"\1", cleaned)
    cleaned = re.sub(r"([\(\[])\s+", r"\1", cleaned)
    return cleaned, replacements


def normalize_page_card(
    card: PageCard,
    drop_redundant_icon_prefix: bool = False,
    strict_ascii_punctuation: bool = False,
) -> Tuple[PageCard, int]:
    """Return a clean normalized copy of `PageCard` with ASCII-sanitized icons/symbols.

    Preserves element IDs, DOM IDs, bounding boxes, select option values, dom_hash, and
    diff metadata so Playwright execution via `data-b150-id` stays 100% aligned.
    """
    total_reps = 0
    norm_title, r = normalize_ascii_text(
        card.title, drop_redundant_icon_prefix=False, strict_ascii_punctuation=strict_ascii_punctuation
    )
    total_reps += r

    norm_alerts: List[str] = []
    for a in card.alerts:
        na, r = normalize_ascii_text(
            a, drop_redundant_icon_prefix=False, strict_ascii_punctuation=strict_ascii_punctuation
        )
        total_reps += r
        norm_alerts.append(na)

    norm_facts: List[str] = []
    for f in card.facts:
        nf, r = normalize_ascii_text(
            f, drop_redundant_icon_prefix=False, strict_ascii_punctuation=strict_ascii_punctuation
        )
        total_reps += r
        norm_facts.append(nf)

    norm_elements: List[PageElement] = []
    for e in card.elements:
        nl, r = normalize_ascii_text(
            e.label,
            drop_redundant_icon_prefix=drop_redundant_icon_prefix,
            strict_ascii_punctuation=strict_ascii_punctuation,
        )
        total_reps += r
        ne = copy.copy(e)
        ne.label = nl or e.label
        norm_elements.append(ne)

    norm_card = PageCard(
        title=norm_title or card.title,
        url=card.url,
        raw_html_len=card.raw_html_len,
        has_modal=card.has_modal,
        alerts=norm_alerts,
        facts=norm_facts,
        elements=norm_elements,
        dom_hash=card.dom_hash,
        compile_ms=card.compile_ms,
        injection_stripped=card.injection_stripped,
        no_change_from_prev=card.no_change_from_prev,
        diff_summary=card.diff_summary,
        blocked_el_ids=list(card.blocked_el_ids),
    )
    return norm_card, total_reps

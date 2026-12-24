"""0 KB General Calc / Compare Scratchpad Helper (Strictly Opt-In Ablation Module).

100% general and domain-agnostic (zero app names, zero item names, zero task-ID rules):
1. `verify_equations_in_text`: verifies and fixes explicit arithmetic expressions
   (`A + B = C`, `A - B = C`, `A + B - C = D`, `A * B = C`) written by the neural brain,
   propagating corrected intermediate totals across chained equations in the same message.
2. `build_calc_scratchpad_notes`: extracts active numeric caps/balances/budgets and
   visible option totals from the trusted goal, scratchpad, and current page facts, and
   synthesizes 1-2 compact verified `CALC:` comparison lines (e.g., `₹1570 > ₹1400 OVER`,
   `₹1080 <= ₹1400 FITS`, or exact price tie alerts) so tiny models never miscompare
   multi-digit numbers across BPE tokens.

Strictly OFF in Pure Neural mode (`enable_calc_helper=False`). Never overrides actions;
it only writes verified math facts into the scratchpad and verifies written equations.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

from research.browser150m.harness.page_card import PageCard

_CURR_CHARS = r"₹\$€£¥"

# Explicit multi-term +/- equations like `₹3200 - ₹3039 = ₹199` or `1290 + 100 - 0 = 1390`
_ADD_SUB_EQ_RE = re.compile(
    rf"([{_CURR_CHARS}]?\s?\d[\d,]*(?:\.\d+)?(?:\s*[+\-]\s*[{_CURR_CHARS}]?\s?\d[\d,]*(?:\.\d+)?)+)\s*=\s*([{_CURR_CHARS}]?\s?-?\d[\d,]*(?:\.\d+)?)"
)

# Explicit multiplication equations like `3 * 450 = 1350` or `2 x ₹500 = ₹1000`
_MUL_EQ_RE = re.compile(
    rf"([{_CURR_CHARS}]?\s?\d[\d,]*(?:\.\d+)?)\s*[*×]\s*([{_CURR_CHARS}]?\s?\d[\d,]*(?:\.\d+)?)\s*=\s*([{_CURR_CHARS}]?\s?\d[\d,]*(?:\.\d+)?)"
)

# General numeric bound patterns (pure English financial/math quantifiers, 0% app-specific)
_GOAL_LIMIT_RE = re.compile(
    rf"(?:under|below|within|at\s+most|max(?:imum)?|up\s+to|<=|≤|budget\s*(?:of|is|=|:)?|limit\s*(?:of|is|=|:)?|cap\s*(?:of|is|=|:)?)\s*([{_CURR_CHARS}])?\s*(\d[\d,]*)",
    re.I,
)
_LABELED_BALANCE_RE = re.compile(
    rf"(?:balance|credit|budget|limit|cap|wallet|pass)\s*(?:is|=|:|of)?\s*([{_CURR_CHARS}])\s*(\d[\d,]*)",
    re.I,
)
_TOTAL_AMOUNT_RE = re.compile(
    rf"(?:total|grand\s+total|payable|=)\s*[:=]?\s*([{_CURR_CHARS}])\s*(\d[\d,]*)",
    re.I,
)
_BTN_AMOUNT_RE = re.compile(rf"\(\s*([{_CURR_CHARS}])\s*(\d[\d,]*)\s*\)")
_PAIR_SUM_RE = re.compile(
    rf"([{_CURR_CHARS}])\s*(\d[\d,]*)\s*\+\s*[^=\n₹\$€£¥]{{0,24}}([{_CURR_CHARS}])\s*(\d[\d,]*)"
)

_UNAVAILABLE_RE = re.compile(r"\b(?:sold\s*out|out\s+of\s+stock|unavailable)\b", re.I)


def _fmt_num(val: float, currency: str = "") -> str:
    if abs(val - round(val)) < 1e-6:
        s = str(int(round(val)))
    else:
        s = f"{val:.2f}".rstrip("0").rstrip(".")
    return f"{currency}{s}" if currency else s


def _parse_number(raw: str) -> Optional[float]:
    cleaned = re.sub(rf"[{_CURR_CHARS},\s]", "", raw or "")
    try:
        return float(cleaned)
    except ValueError:
        return None


def _detect_currency(s: str) -> str:
    for ch in ("₹", "$", "€", "£", "¥"):
        if ch in s:
            return ch
    return ""


def verify_equations_in_text(text: str) -> Tuple[str, int]:
    """Verify explicit arithmetic equations written by the neural brain and fix slips.

    Returns:
        (corrected_text, num_corrections)
    """
    if not text or "=" not in text:
        return text, 0

    corrections: Dict[str, str] = {}
    n_fixes = 0

    def _fix_add_sub(m: re.Match[str]) -> str:
        nonlocal n_fixes
        lhs, rhs = m.group(1), m.group(2)
        lhs_eval = lhs
        for old_v, new_v in corrections.items():
            lhs_eval = re.sub(rf"(?<!\d){re.escape(old_v)}(?!\d)", new_v, lhs_eval)

        expr = re.sub(rf"[{_CURR_CHARS},\s]", "", lhs_eval)
        if not re.fullmatch(r"\d+(?:\.\d+)?(?:[+\-]\d+(?:\.\d+)?)+", expr):
            return m.group(0)

        tokens = re.findall(r"[+\-]|\d+(?:\.\d+)?", expr)
        val = float(tokens[0])
        i = 1
        while i + 1 < len(tokens):
            op, num = tokens[i], float(tokens[i + 1])
            val = val + num if op == "+" else val - num
            i += 2

        old_rhs_num = _parse_number(rhs)
        curr = _detect_currency(rhs) or _detect_currency(lhs)
        new_rhs = _fmt_num(val, curr)
        new_plain = _fmt_num(val, "")

        if old_rhs_num is not None and abs(old_rhs_num - val) > 1e-6:
            old_plain = _fmt_num(old_rhs_num, "")
            corrections[old_plain] = new_plain
            n_fixes += 1
        elif lhs_eval != lhs:
            n_fixes += 1
        return f"{lhs_eval} = {new_rhs}"

    out = _ADD_SUB_EQ_RE.sub(_fix_add_sub, text)

    def _fix_mul(m: re.Match[str]) -> str:
        nonlocal n_fixes
        a_s, b_s, rhs = m.group(1), m.group(2), m.group(3)
        a_v, b_v, r_v = _parse_number(a_s), _parse_number(b_s), _parse_number(rhs)
        if a_v is None or b_v is None:
            return m.group(0)
        val = a_v * b_v
        curr = _detect_currency(rhs) or _detect_currency(a_s) or _detect_currency(b_s)
        if r_v is not None and abs(r_v - val) > 1e-6:
            n_fixes += 1
            return f"{a_s} * {b_s} = {_fmt_num(val, curr)}"
        return m.group(0)

    out = _MUL_EQ_RE.sub(_fix_mul, out)
    return out, n_fixes


def _extract_active_limit(
    goal: str,
    scratchpad: List[str],
    facts: List[str],
) -> Optional[Tuple[int, str]]:
    """Find a clear active numeric cap/balance/limit (amount, currency) from goal/scratchpad/screen."""
    # Priority 1: Explicit numeric threshold in the user's goal ("under ₹5,500", "within ₹950")
    for m in _GOAL_LIMIT_RE.finditer(goal or ""):
        curr = m.group(1) or _detect_currency(goal) or ""
        val = _parse_number(m.group(2))
        if val is not None and val > 0:
            return int(round(val)), curr

    # Priority 2: Balance/budget/credit/cap saved in the trusted cross-app scratchpad
    for note in reversed(scratchpad or []):
        m = _LABELED_BALANCE_RE.search(note)
        if m:
            val = _parse_number(m.group(2))
            if val is not None and val > 0:
                return int(round(val)), m.group(1)

    # Priority 3: Single clear balance/credit/pass cap displayed on the current screen
    screen_caps: List[Tuple[int, str]] = []
    for f in facts or []:
        for m in _LABELED_BALANCE_RE.finditer(f):
            val = _parse_number(m.group(2))
            if val is not None and val > 0:
                pair = (int(round(val)), m.group(1))
                if pair not in screen_caps:
                    screen_caps.append(pair)
    if len(screen_caps) == 1:
        return screen_caps[0]
    return None


def _extract_screen_option_totals(card: PageCard) -> List[Tuple[int, str, str]]:
    """Extract available (non-disabled) option totals as `(amount, currency, short_label)`."""
    totals: List[Tuple[int, str, str]] = []
    seen_pairs = set()

    # Check non-disabled interactive option buttons that carry an explicit price like `(₹1570)`
    for e in card.elements:
        if e.disabled or e.kind not in ("BTN", "LNK"):
            continue
        low = e.label.lower()
        # Skip final payment / checkout danger buttons so we only compare catalog choices
        if any(k in low for k in ("pay now", "pay &", "book & pay", "confirm & pay", "confirm otp")):
            continue
        m = _BTN_AMOUNT_RE.search(e.label)
        if m:
            val = _parse_number(m.group(2))
            if val is not None and val > 0:
                amt = int(round(val))
                key = (amt, e.label[:28])
                if key not in seen_pairs:
                    seen_pairs.add(key)
                    totals.append((amt, m.group(1), e.label[:28]))

    if totals:
        return totals

    # Fallback: scan screen facts for explicit `Total <CURR><N>` or `A + B` lines (skipping unavailable lines)
    for f in card.facts:
        if _UNAVAILABLE_RE.search(f):
            continue
        m = _TOTAL_AMOUNT_RE.search(f)
        if m:
            val = _parse_number(m.group(2))
            if val is not None and val > 0:
                amt = int(round(val))
                key = (amt, f[:28])
                if key not in seen_pairs:
                    seen_pairs.add(key)
                    totals.append((amt, m.group(1), f[:28]))
            continue
        ms = _PAIR_SUM_RE.search(f)
        if ms:
            a, b = _parse_number(ms.group(2)), _parse_number(ms.group(4))
            if a is not None and b is not None:
                amt = int(round(a + b))
                key = (amt, f[:28])
                if key not in seen_pairs:
                    seen_pairs.add(key)
                    totals.append((amt, ms.group(1), f[:28]))
    return totals


def build_calc_scratchpad_notes(
    goal: str,
    scratchpad: List[str],
    card: PageCard,
) -> List[str]:
    """Synthesize up to 2 crisp verified 0 KB `CALC:` comparison notes for the current screen.

    Pure numeric comparison & tie detection — zero app-specific logic.
    """
    notes: List[str] = []
    limit_info = _extract_active_limit(goal, scratchpad, card.facts)
    opt_totals = _extract_screen_option_totals(card)

    if limit_info is not None and opt_totals:
        limit_val, curr = limit_info
        fits = [x for x in opt_totals if x[0] <= limit_val]
        over = [x for x in opt_totals if x[0] > limit_val]

        if not fits and over:
            min_over = min(over, key=lambda x: x[0])
            diff = min_over[0] - limit_val
            notes.append(
                f"CALC: NONE FIT limit {curr}{limit_val} "
                f"(lowest available {curr}{min_over[0]} > {curr}{limit_val}, over by {curr}{diff})"
            )
        elif fits:
            fit_amts = sorted(x[0] for x in fits)
            over_amts = sorted(x[0] for x in over)
            parts = [f"fit<={curr}{limit_val}: " + ",".join(f"{curr}{a}" for a in fit_amts[:4])]
            if over_amts:
                parts.append("over: " + ",".join(f"{curr}{a}" for a in over_amts[:3]))
            notes.append("CALC: " + " | ".join(parts))

            # Check for exact tie among lowest fitting options
            min_fit = fit_amts[0]
            tied_min = [x for x in fits if x[0] == min_fit]
            if len(tied_min) >= 2:
                notes.append(f"CALC: EXACT TIE at {curr}{min_fit} ({len(tied_min)} options tied)")
    elif len(opt_totals) >= 2:
        # Even without a numeric limit, detect exact lowest-price ties cleanly
        amts = sorted(x[0] for x in opt_totals)
        curr = opt_totals[0][1]
        if amts[0] == amts[1]:
            n_tied = sum(1 for a in amts if a == amts[0])
            notes.append(f"CALC: EXACT TIE at {curr}{amts[0]} ({n_tied} options tied)")

    return notes[:2]

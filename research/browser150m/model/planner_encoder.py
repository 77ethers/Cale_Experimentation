"""Compact Planner State Card Encoder for SlowPlanner-150M (Dual-Brain System 2).

Builds a crisp ~180-360 token structured planning card containing:
- Trusted USER_GOAL
- Live AVAILABLE_APPS (each tagged with exact token anchor position for direct bilinear App Pointer!)
- Persistent cross-app SCRATCHPAD (verified facts & intermediate totals)
- Current app URL/title/modal flag, ALERTS, SCREEN_FACTS (prices, fees, stock, balances, ratings)
- Concise live CONTROLS summary (including payment/OTP danger buttons so Slow Thinker spots safety gates!)
- Recent PLAN_HISTORY (what Slow Thinker dispatched and what Fast Hand achieved)
- Final `PLAN_DECISION:` anchor position (`dec_pos`)
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from research.browser150m.harness.page_card import PageCard


def format_controls_summary(elements: List[Dict[str, Any]], max_controls: int = 18) -> List[str]:
    out: List[str] = []
    for e in elements[:max_controls]:
        tags = []
        if e.get("selected"):
            tags.append("ACTIVE")
        if e.get("disabled"):
            tags.append("DISABLED")
        if e.get("in_modal") or str(e.get("pos", "")).startswith("MODAL:"):
            tags.append("MODAL")
        t_str = (" " + " ".join(f"[{t}]" for t in tags)) if tags else ""
        val = e.get("value", "")
        v_str = f" val={val!r}" if val else ""
        opts = e.get("options", [])
        o_str = f" opts={opts}" if opts else ""
        out.append(f"  - [{e.get('kind', 'BTN')}] {e.get('label', '')}{v_str}{o_str}{t_str}")
    return out


def encode_planner_state(
    tok: Any,
    goal: str,
    available_apps: List[str],
    scratchpad: List[str],
    title: str,
    url: str,
    has_modal: bool,
    alerts: List[str],
    facts: List[str],
    elements: List[Dict[str, Any]],
    plan_history: List[str],
    last_fast_report: str = "",
    max_seq_len: int = 896,
) -> Dict[str, Any]:
    """Tokenize a Planner State Card and return exact token indices for apps + decision anchor."""
    ids: List[int] = []

    def add_text(s: str) -> None:
        if s:
            ids.extend(tok.encode(s).ids)

    add_text(f"PLANNER_GOAL: {goal.strip()}\nAVAILABLE_APPS:\n")

    app_positions: List[int] = []
    app_paths: List[str] = []
    for idx, app_path in enumerate(available_apps):
        add_text(f"  @{idx} {app_path}\n")
        app_positions.append(max(0, len(ids) - 1))
        app_paths.append(app_path)

    if scratchpad:
        add_text("SCRATCHPAD:\n")
        for note in scratchpad[-6:]:
            add_text(f"  * {note.strip()[:140]}\n")
    else:
        add_text("SCRATCHPAD: (empty)\n")

    hdr = f"CURRENT_APP: {title} ({url})"
    if has_modal:
        hdr += " [MODAL_OPEN]"
    add_text(hdr + "\n")

    if alerts:
        add_text("ALERTS:\n")
        for a in alerts[:5]:
            add_text(f"  ! {a.strip()[:140]}\n")

    if facts:
        add_text("SCREEN_FACTS:\n")
        dedup: List[str] = []
        for f in facts:
            f_clean = f.strip()
            if not f_clean or any(f_clean in prev for prev in dedup):
                continue
            dedup.append(f_clean)
            if len(dedup) >= 18:
                break
        for f in dedup:
            add_text(f"  - {f[:160]}\n")

    ctrl_lines = format_controls_summary(elements, max_controls=18)
    if ctrl_lines:
        add_text("CONTROLS:\n")
        for cl in ctrl_lines:
            if len(ids) > max_seq_len - 120:
                break
            add_text(cl[:140] + "\n")

    if plan_history:
        add_text("PLAN_HISTORY:\n")
        for h_line in plan_history[-5:]:
            add_text(f"  > {h_line.strip()[:140]}\n")
    if last_fast_report:
        add_text(f"LAST_FAST_REPORT: {last_fast_report.strip()[:160]}\n")

    add_text("PLAN_DECISION:")
    if len(ids) > max_seq_len:
        # Keep the beginning (GOAL + APPS + SCRATCHPAD) and the ending (PLAN_DECISION) intact
        tail_ids = tok.encode("\nPLAN_DECISION:").ids
        ids = ids[: max_seq_len - len(tail_ids)] + tail_ids
        app_positions = [min(p, len(ids) - 1) for p in app_positions]

    dec_pos = len(ids) - 1
    return {
        "input_ids": ids,
        "dec_pos": dec_pos,
        "app_positions": app_positions,
        "app_paths": app_paths,
        "app_valid": [True] * len(app_paths),
    }


def encode_live_planner_state(
    tok: Any,
    goal: str,
    available_apps: List[str],
    scratchpad: List[str],
    card: PageCard,
    plan_history: List[str],
    last_fast_report: str = "",
    max_seq_len: int = 896,
) -> Dict[str, Any]:
    els = [
        {
            "id": e.id,
            "kind": e.kind,
            "label": e.label,
            "value": e.value,
            "options": e.options,
            "disabled": e.disabled,
            "selected": e.selected,
            "pos": e.pos,
            "in_modal": e.in_modal,
        }
        for e in card.elements
    ]
    return encode_planner_state(
        tok=tok,
        goal=goal,
        available_apps=available_apps,
        scratchpad=scratchpad,
        title=card.title,
        url=card.url,
        has_modal=card.has_modal,
        alerts=card.alerts,
        facts=card.facts,
        elements=els,
        plan_history=plan_history,
        last_fast_report=last_fast_report,
        max_seq_len=max_seq_len,
    )

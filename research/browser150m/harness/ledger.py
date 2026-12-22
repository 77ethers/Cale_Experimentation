"""Nut 5: External 5-Line Task Ledger + Loop/No-Op Killer + Dynamic Cale Action Schema.

Keeps working memory cleanly outside the tiny model's weights:
- Goal stays locked at the top (never overwritten by untrusted webpage text).
- Compact recent action trace with explicit OK / !NO_CHANGE / ERROR outcomes.
- Automatically blocks dead-end / no-op controls after a click produces zero page change.
- Builds dynamic JSON schema for Cale's constrain.py locking `id` strictly to live on-screen IDs!
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Set

from .page_card import PageCard


@dataclass
class TaskLedger:
    goal: str
    steps: List[str] = field(default_factory=list)
    blocked_sigs: Set[str] = field(default_factory=set)
    visited_hashes: Dict[str, int] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)
    last_action_el_sig: str = ""
    last_action_kind: str = ""

    def record_observation(self, card: PageCard) -> None:
        self.visited_hashes[card.dom_hash] = self.visited_hashes.get(card.dom_hash, 0) + 1
        if card.no_change_from_prev and self.last_action_kind == "click" and self.last_action_el_sig:
            self.blocked_sigs.add(self.last_action_el_sig)
            if self.steps:
                self.steps[-1] += " -> !NO_CHANGE [BLOCKED_DEAD_BUTTON]"
        elif self.steps:
            suffix = f" -> {card.diff_summary}" if card.diff_summary else " -> OK"
            if card.alerts:
                suffix += f" ({card.alerts[0][:60]})"
            self.steps[-1] += suffix

    def record_action(self, step_num: int, card: PageCard, action: Dict[str, Any], desc: str, ok: bool) -> None:
        act = str(action.get("action", "")).lower()
        self.last_action_kind = act
        self.last_action_el_sig = ""
        if act == "click" and action.get("id") is not None:
            for e in card.elements:
                if e.id == int(action["id"]):
                    self.last_action_el_sig = e.sig()
                    break
        note = str(action.get("note", "")).strip()
        if note and note not in self.notes:
            self.notes.append(note[:100])
            self.notes = self.notes[-4:]
        status = "" if ok else " [EXEC_FAILED]"
        self.steps.append(f"[{step_num}] {desc}{status}")
        self.steps = self.steps[-8:]

    def allowed_element_ids(self, card: PageCard) -> List[int]:
        """Return live clickable/editable IDs excluding disabled and proven-noop-blocked controls."""
        valid = [
            e.id
            for e in card.elements
            if not e.disabled and e.sig() not in self.blocked_sigs
        ]
        # Fallback to all non-disabled if everything got blocked
        if not valid:
            valid = [e.id for e in card.elements if not e.disabled]
        return valid

    def render_ledger(self) -> str:
        lines = [f"GOAL: {self.goal}"]
        if self.notes:
            lines.append("SAVED_FACTS: " + " | ".join(self.notes))
        if self.steps:
            lines.append("HISTORY:")
            for s in self.steps[-6:]:
                lines.append(f"  {s}")
        else:
            lines.append("HISTORY: (start of task)")
        if self.blocked_sigs:
            lines.append(f"DEAD_END_CONTROLS_BLOCKED: {len(self.blocked_sigs)} (do NOT repeat them)")
        return "\n".join(lines)


def build_cale_action_schema(valid_ids: List[int]) -> Dict[str, Any]:
    """Build a strict JSON schema compatible with cale/constrain.py locking IDs to live elements."""
    id_schema: Dict[str, Any] = {"enum": valid_ids} if valid_ids else {"type": "integer"}
    return {
        "type": "object",
        "properties": {
            "action": {"enum": ["click", "type", "select", "scroll", "done"]},
            "id": id_schema,
            "text": {"type": "string"},
            "note": {"type": "string"},
        },
        "required": ["action"],
        "additionalProperties": False,
    }

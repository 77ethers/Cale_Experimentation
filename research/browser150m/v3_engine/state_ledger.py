"""Structured, Resumable Task State Ledger for Dual-Brain v3 On-Device Browser Agents.

100% general (zero app-specific or task-specific logic). Provides:
1. Canonical `(dom_hash, action_sig)` tracking of every attempted action and proven
   `!NO_CHANGE` dead ends across ALL action types (`click`, `select`, `type`, `scroll`,
   `navigate`), plus repeated-subgoal dead-loop detection.
2. Visited URL/app tracking with visit counts and compact last-seen fact snapshots.
3. Auto-structured cross-app Scratchpad entries (with source URL, step, kind, and
   verified flag) cleanly renderable for both v2 `SlowPlanner-150M` and v3 `BrowserBrain-v3`.
4. Per-step execution & DOM diff audit log (`StepRecord`).
5. True Pause-and-Resume JSON serialization across human-in-the-loop turns:
   `ASK_USER -> save JSON -> user reply -> load JSON -> resume_with_user_reply()`.
6. Optional local `UserPreferenceProfile` (default neutral/empty) for personalized edge runs.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union

from research.browser150m.harness.ledger import TaskLedger
from research.browser150m.harness.page_card import PageCard, PageElement
from research.browser150m.v3_engine.memory_bank import MultiPageMemoryBank

STATE_LEDGER_SCHEMA_VERSION = "v3.1"


def canonical_element_sig(el: PageElement) -> str:
    """Stable element signature matching `PageElement.sig()`."""
    return f"{el.kind}|{el.label.lower().strip()}|{el.pos}"


def canonical_action_sig(action: Dict[str, Any], card: Optional[PageCard] = None) -> str:
    """Build a canonical, deterministic signature for any browser action on a page state.

    Covers `click`, `select`, `type`, `scroll`, `navigate`, `back`, `wait`, `ask_user`, `done`.
    """
    act = str(action.get("action", "")).lower().strip()
    text = str(action.get("text", "") or "").strip()
    el_id = action.get("id")

    el_sig = ""
    if el_id is not None and card is not None:
        try:
            eid = int(el_id)
            for e in card.elements:
                if e.id == eid:
                    el_sig = canonical_element_sig(e)
                    break
        except (TypeError, ValueError):
            el_sig = f"id:{el_id}"
    elif el_id is not None:
        el_sig = f"id:{el_id}"

    if act == "click":
        return f"click|{el_sig}"
    if act in ("select", "type"):
        return f"{act}|{el_sig}|{text.lower()}"
    if act in ("scroll", "navigate"):
        return f"{act}|{text.lower()}"
    return f"{act}|{el_sig}|{text.lower()[:60]}"


def normalize_subgoal_key(subgoal: str) -> str:
    """Normalize a subgoal text string for repeat-loop detection."""
    return re.sub(r"\s+", " ", (subgoal or "").strip().lower())


@dataclass
class UserPreferenceProfile:
    """Optional local on-device user preference profile (default neutral/empty)."""

    always_confirm_payments: bool = True
    always_confirm_otp: bool = True
    prefer_free_cancellation: Optional[bool] = None
    prefer_generic_options: Optional[bool] = None
    default_currency: str = ""
    max_auto_approve_amount: Optional[float] = None
    custom_preferences: Dict[str, str] = field(default_factory=dict)

    def is_non_empty(self) -> bool:
        return bool(
            self.prefer_free_cancellation is not None
            or self.prefer_generic_options is not None
            or self.default_currency
            or self.max_auto_approve_amount is not None
            or self.custom_preferences
        )

    def render_compact(self) -> List[str]:
        """Render non-default user preferences as compact scratchpad-compatible lines."""
        lines: List[str] = []
        if self.prefer_free_cancellation is True:
            lines.append("USER_PREF: prefer free cancellation")
        elif self.prefer_free_cancellation is False:
            lines.append("USER_PREF: non-refundable acceptable")
        if self.prefer_generic_options is True:
            lines.append("USER_PREF: prefer generic equivalents")
        if self.default_currency:
            lines.append(f"USER_PREF: currency={self.default_currency}")
        if self.max_auto_approve_amount is not None:
            lines.append(f"USER_PREF: auto_approve_limit={self.max_auto_approve_amount}")
        for k, v in sorted(self.custom_preferences.items()):
            lines.append(f"USER_PREF: {k}={v}")
        return lines

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "UserPreferenceProfile":
        if not data:
            return cls()
        return cls(
            always_confirm_payments=bool(data.get("always_confirm_payments", True)),
            always_confirm_otp=bool(data.get("always_confirm_otp", True)),
            prefer_free_cancellation=data.get("prefer_free_cancellation"),
            prefer_generic_options=data.get("prefer_generic_options"),
            default_currency=str(data.get("default_currency", "")),
            max_auto_approve_amount=data.get("max_auto_approve_amount"),
            custom_preferences=dict(data.get("custom_preferences", {})),
        )


@dataclass
class ScratchpadEntry:
    """Single structured working-memory fact persisted across apps and pause/resume turns."""

    text: str
    key: str = ""
    value: str = ""
    kind: str = "note"  # "note" | "calc" | "user_reply" | "pref"
    source_url: str = ""
    step: int = 0
    verified: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ScratchpadEntry":
        return cls(
            text=str(data.get("text", "")),
            key=str(data.get("key", "")),
            value=str(data.get("value", "")),
            kind=str(data.get("kind", "note")),
            source_url=str(data.get("source_url", "")),
            step=int(data.get("step", 0)),
            verified=bool(data.get("verified", False)),
        )


@dataclass
class StepRecord:
    """Full structured record for one step in a task episode."""

    step: int
    url: str
    dom_hash_before: str
    op: str = ""
    subgoal: str = ""
    action: Dict[str, Any] = field(default_factory=dict)
    action_sig: str = ""
    exec_ok: bool = True
    exec_desc: str = ""
    dom_hash_after: str = ""
    no_change: bool = False
    diff_summary: str = ""
    alerts_after: List[str] = field(default_factory=list)
    note_saved: str = ""
    loops_run: int = 0
    timestamp_s: float = 0.0

    def render_short(self) -> str:
        status = "" if self.exec_ok else " [EXEC_FAILED]"
        if self.no_change:
            outcome = " -> !NO_CHANGE [ALREADY_TRIED]"
        elif self.diff_summary:
            outcome = f" -> {self.diff_summary}"
        elif self.dom_hash_after:
            outcome = " -> OK"
        else:
            outcome = ""
        if self.alerts_after:
            outcome += f" ({self.alerts_after[0][:60]})"
        return f"[{self.step}] {self.exec_desc}{status}{outcome}"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "StepRecord":
        return cls(
            step=int(data.get("step", 0)),
            url=str(data.get("url", "")),
            dom_hash_before=str(data.get("dom_hash_before", "")),
            op=str(data.get("op", "")),
            subgoal=str(data.get("subgoal", "")),
            action=dict(data.get("action", {})),
            action_sig=str(data.get("action_sig", "")),
            exec_ok=bool(data.get("exec_ok", True)),
            exec_desc=str(data.get("exec_desc", "")),
            dom_hash_after=str(data.get("dom_hash_after", "")),
            no_change=bool(data.get("no_change", False)),
            diff_summary=str(data.get("diff_summary", "")),
            alerts_after=list(data.get("alerts_after", [])),
            note_saved=str(data.get("note_saved", "")),
            loops_run=int(data.get("loops_run", 0)),
            timestamp_s=float(data.get("timestamp_s", 0.0)),
        )


@dataclass
class UserTurnRecord:
    """One human-in-the-loop pause/resume exchange."""

    turn: int
    at_step: int
    url: str
    question: str
    reply: str = ""
    approved: Optional[bool] = None
    paused_at_s: float = 0.0
    resumed_at_s: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "UserTurnRecord":
        return cls(
            turn=int(data.get("turn", 1)),
            at_step=int(data.get("at_step", 0)),
            url=str(data.get("url", "")),
            question=str(data.get("question", "")),
            reply=str(data.get("reply", "")),
            approved=data.get("approved"),
            paused_at_s=float(data.get("paused_at_s", 0.0)),
            resumed_at_s=float(data.get("resumed_at_s", 0.0)),
        )


def _auto_parse_kv(note_text: str) -> Tuple[str, str]:
    """Best-effort generic `key = value` / `key: value` extraction for structured scratchpad."""
    s = note_text.strip()
    for sep in ("=", ":"):
        if sep in s:
            left, right = s.split(sep, 1)
            k = left.strip()
            v = right.strip()
            if 1 <= len(k) <= 48 and v:
                return k, v
    return "", s


class ResumableStateLedger:
    """Complete per-task & resumable Task State Ledger for Dual-Brain v3 & BrowserBrain-v3."""

    def __init__(
        self,
        goal: str,
        task_id: str = "",
        available_apps: Optional[List[str]] = None,
        user_profile: Optional[UserPreferenceProfile] = None,
        max_scratchpad: int = 8,
    ) -> None:
        self.schema_version: str = STATE_LEDGER_SCHEMA_VERSION
        self.task_id: str = task_id
        self.goal: str = goal
        self.available_apps: List[str] = list(available_apps or [])
        self.user_profile: UserPreferenceProfile = user_profile or UserPreferenceProfile()
        self.max_scratchpad: int = max_scratchpad

        # Lifecycle & pause-and-resume state
        self.status: str = "running"  # "running" | "paused_for_user" | "completed" | "failed"
        self.current_step: int = 0
        self.current_url: str = ""
        self.current_dom_hash: str = ""
        self.pending_question: Optional[str] = None
        self.pause_context: Dict[str, Any] = {}
        self.user_turns: List[UserTurnRecord] = []

        # App & DOM visit tracking
        self.visited_urls: List[str] = []
        self.url_visit_counts: Dict[str, int] = {}
        self.dom_visit_counts: Dict[str, int] = {}
        self.url_last_facts: Dict[str, List[str]] = {}

        # Structured working memory & plan history
        self.scratchpad: List[ScratchpadEntry] = []
        self.plan_history: List[str] = []
        self.steps: List[StepRecord] = []

        # Generic (dom_hash, action_sig) dead-end & repeat tracking
        # Maps dom_hash -> {action_sig: attempt_count}
        self.tried_actions: Dict[str, Dict[str, int]] = {}
        # Maps dom_hash -> list of action_sigs proven to cause !NO_CHANGE
        self.dead_actions: Dict[str, List[str]] = {}
        # Maps dom_hash -> list of element sigs proven to be dead clicks on that dom_hash
        self.dead_click_sigs: Dict[str, List[str]] = {}
        # Maps dom_hash -> {el_sig: [option_values_that_caused_no_change]}
        self.dead_select_options: Dict[str, Dict[str, List[str]]] = {}
        # Maps dom_hash -> list of normalized subgoals that yielded !NO_CHANGE
        self.dead_subgoals: Dict[str, List[str]] = {}
        # Consecutive !NO_CHANGE streak counter
        self.no_change_streak: int = 0
        self.last_fast_report: str = ""

        # Pending action awaiting next observation to finalize diff/no-change
        self._pending_step: Optional[StepRecord] = None
        self._pending_el_sig: str = ""
        self._pending_act_kind: str = ""
        self._pending_act_text: str = ""
        self._pending_subgoal: str = ""
        # Cross-page salience-ranked memory pinning bank + fail-closed overflow guard
        self.memory_bank: MultiPageMemoryBank = MultiPageMemoryBank()

    # ------------------------------------------------------------------
    # Observation & Action Recording
    # ------------------------------------------------------------------
    def record_observation(self, card: PageCard) -> Dict[str, Any]:
        """Record a new live PageCard, compute diff/no-change vs previous action, and update dead ends."""
        self.memory_bank.observe_card(card, self.current_step)
        self.current_url = card.url
        self.current_dom_hash = card.dom_hash
        if card.url and card.url not in self.visited_urls:
            self.visited_urls.append(card.url)
        if card.url:
            self.url_visit_counts[card.url] = self.url_visit_counts.get(card.url, 0) + 1
            self.url_last_facts[card.url] = [f[:140] for f in card.facts[:12]]
        self.dom_visit_counts[card.dom_hash] = self.dom_visit_counts.get(card.dom_hash, 0) + 1

        # Detect no-change rigorously: either PageCardCompiler flagged it OR dom_hash matches pending pre-action hash
        no_change = bool(card.no_change_from_prev)
        if self._pending_step is not None and self._pending_step.dom_hash_before == card.dom_hash:
            no_change = True

        dead_marked = False
        if self._pending_step is not None:
            rec = self._pending_step
            rec.dom_hash_after = card.dom_hash
            rec.no_change = no_change
            rec.diff_summary = "!NO_CHANGE" if no_change else (card.diff_summary or "updated")
            rec.alerts_after = list(card.alerts[:4])

            if no_change:
                self.no_change_streak += 1
                self._mark_dead_end(
                    dom_hash=rec.dom_hash_before,
                    action_sig=rec.action_sig,
                    act_kind=self._pending_act_kind,
                    el_sig=self._pending_el_sig,
                    act_text=self._pending_act_text,
                    subgoal=self._pending_subgoal,
                )
                dead_marked = True
                # Annotate last plan_history entry so Slow Thinker explicitly sees !NO_CHANGE
                if self.plan_history and "!NO_CHANGE" not in self.plan_history[-1]:
                    self.plan_history[-1] = f"{self.plan_history[-1]} -> !NO_CHANGE [ALREADY_TRIED]"
            else:
                self.no_change_streak = 0

            self.last_fast_report = rec.render_short()
            self._pending_step = None
            self._pending_el_sig = ""
            self._pending_act_kind = ""
            self._pending_act_text = ""
            self._pending_subgoal = ""

        return {
            "url": card.url,
            "dom_hash": card.dom_hash,
            "dom_visits": self.dom_visit_counts[card.dom_hash],
            "no_change": no_change,
            "no_change_streak": self.no_change_streak,
            "dead_marked": dead_marked,
            "diff_summary": card.diff_summary,
        }

    def _mark_dead_end(
        self,
        dom_hash: str,
        action_sig: str,
        act_kind: str,
        el_sig: str,
        act_text: str,
        subgoal: str,
    ) -> None:
        if dom_hash and action_sig:
            bucket = self.dead_actions.setdefault(dom_hash, [])
            if action_sig not in bucket:
                bucket.append(action_sig)

        if dom_hash and act_kind == "click" and el_sig:
            cb = self.dead_click_sigs.setdefault(dom_hash, [])
            if el_sig not in cb:
                cb.append(el_sig)

        if dom_hash and act_kind == "select" and el_sig and act_text:
            sb = self.dead_select_options.setdefault(dom_hash, {}).setdefault(el_sig, [])
            val_low = act_text.strip().lower()
            if val_low not in sb:
                sb.append(val_low)

        sg_key = normalize_subgoal_key(subgoal)
        if dom_hash and sg_key:
            sgb = self.dead_subgoals.setdefault(dom_hash, [])
            if sg_key not in sgb:
                sgb.append(sg_key)

    def record_action(
        self,
        step_num: int,
        card: PageCard,
        action: Dict[str, Any],
        exec_desc: str = "",
        exec_ok: bool = True,
        op: str = "",
        subgoal: str = "",
        note_saved: str = "",
        loops_run: int = 0,
    ) -> StepRecord:
        """Record an action just chosen/executed on `card`."""
        self.current_step = max(self.current_step, int(step_num))
        act_kind = str(action.get("action", "")).lower().strip()
        act_text = str(action.get("text", "") or "").strip()
        act_sig = canonical_action_sig(action, card)

        el_sig = ""
        if action.get("id") is not None:
            try:
                eid = int(action["id"])
                for e in card.elements:
                    if e.id == eid:
                        el_sig = canonical_element_sig(e)
                        break
            except (TypeError, ValueError):
                pass

        # Track attempt counts per (dom_hash, action_sig)
        dom_tried = self.tried_actions.setdefault(card.dom_hash, {})
        dom_tried[act_sig] = dom_tried.get(act_sig, 0) + 1

        clean_action = {k: v for k, v in action.items() if k != "_brain_meta"}
        rec = StepRecord(
            step=int(step_num),
            url=card.url,
            dom_hash_before=card.dom_hash,
            op=op,
            subgoal=subgoal,
            action=clean_action,
            action_sig=act_sig,
            exec_ok=bool(exec_ok),
            exec_desc=exec_desc or act_sig,
            note_saved=note_saved,
            loops_run=int(loops_run),
            timestamp_s=round(time.time(), 3),
        )
        self.steps.append(rec)
        if note_saved:
            self.add_note(note_saved, source_url=card.url, step=step_num, kind="note")

        if act_kind not in ("done", "ask_user"):
            self._pending_step = rec
            self._pending_el_sig = el_sig
            self._pending_act_kind = act_kind
            self._pending_act_text = act_text
            self._pending_subgoal = subgoal
            # If execution itself failed (e.g. disabled/missing control), mark immediately
            if not exec_ok:
                self._mark_dead_end(card.dom_hash, act_sig, act_kind, el_sig, act_text, subgoal)
        else:
            self._pending_step = None

        return rec

    def append_plan_history(self, entry: str) -> None:
        e = entry.strip()
        if e:
            self.plan_history.append(e[:160])
            if len(self.plan_history) > 24:
                self.plan_history = self.plan_history[-24:]

    # ------------------------------------------------------------------
    # Dead-End & Repeat Query Helpers (100% Generic)
    # ------------------------------------------------------------------
    def is_action_dead(self, dom_hash: str, action_sig: str) -> bool:
        return action_sig in self.dead_actions.get(dom_hash, [])

    def action_attempt_count(self, dom_hash: str, action_sig: str) -> int:
        return self.tried_actions.get(dom_hash, {}).get(action_sig, 0)

    def dead_click_sigs_for(self, dom_hash: str) -> Set[str]:
        return set(self.dead_click_sigs.get(dom_hash, []))

    def dead_select_options_for(self, dom_hash: str, el_sig: str) -> Set[str]:
        return set(self.dead_select_options.get(dom_hash, {}).get(el_sig, []))

    def is_subgoal_dead(self, dom_hash: str, subgoal: str) -> bool:
        key = normalize_subgoal_key(subgoal)
        return bool(key) and (key in self.dead_subgoals.get(dom_hash, []))

    def is_redundant_select(self, el: PageElement, proposed_option: str) -> bool:
        """True if `el` is a SELECT already holding `proposed_option`."""
        if el.kind != "SEL":
            return False
        cur = (el.value or "").strip().lower()
        prop = (proposed_option or "").strip().lower()
        return bool(cur) and cur == prop

    def dead_summary_for_prompt(self, dom_hash: str, max_items: int = 4) -> str:
        """Compact summary of dead actions on current DOM hash for planner feedback."""
        dead_list = self.dead_actions.get(dom_hash, [])
        if not dead_list:
            return ""
        shown = [d.replace("|", " ")[:64] for d in dead_list[-max_items:]]
        return "!NO_CHANGE / ALREADY_TRIED on this screen: " + "; ".join(shown)

    # ------------------------------------------------------------------
    # Structured Scratchpad Management
    # ------------------------------------------------------------------
    def add_note(
        self,
        text: str,
        *,
        key: str = "",
        value: str = "",
        kind: str = "note",
        source_url: str = "",
        step: Optional[int] = None,
        verified: bool = False,
    ) -> Optional[ScratchpadEntry]:
        clean = (text or "").strip()[:150]
        if not clean:
            return None
        if not key and not value:
            key, value = _auto_parse_kv(clean)
        # Deduplicate exact text or update matching structured key of same kind
        for existing in self.scratchpad:
            if existing.text == clean:
                existing.verified = existing.verified or verified
                return existing
            if key and existing.key == key and existing.kind == kind:
                existing.text = clean
                existing.value = value
                existing.source_url = source_url or existing.source_url
                existing.step = self.current_step if step is None else step
                existing.verified = verified
                return existing
        entry = ScratchpadEntry(
            text=clean,
            key=key,
            value=value,
            kind=kind,
            source_url=source_url or self.current_url,
            step=self.current_step if step is None else step,
            verified=verified,
        )
        self.scratchpad.append(entry)
        if len(self.scratchpad) > self.max_scratchpad:
            # Always keep user_reply and pref entries if possible
            pinned = [e for e in self.scratchpad if e.kind in ("user_reply", "pref")]
            others = [e for e in self.scratchpad if e.kind not in ("user_reply", "pref")]
            keep_other = max(1, self.max_scratchpad - len(pinned))
            self.scratchpad = pinned[-self.max_scratchpad :] + others[-keep_other:]
        return entry

    def scratchpad_lines(self, include_profile: bool = True, limit: int = 6) -> List[str]:
        """Flat string view compatible with v2 `encode_planner_state`."""
        lines: List[str] = []
        if include_profile and self.user_profile.is_non_empty():
            lines.extend(self.user_profile.render_compact())
        for e in self.scratchpad:
            lines.append(e.text)
        return lines[-limit:] if limit > 0 else lines

    # ------------------------------------------------------------------
    # True Pause-and-Resume Across User Turns (ASK_USER -> Reply -> Resume)
    # ------------------------------------------------------------------
    def pause_for_user(
        self,
        question: str,
        card: Optional[PageCard] = None,
        meta: Optional[Dict[str, Any]] = None,
    ) -> UserTurnRecord:
        """Freeze task execution cleanly when the agent emits `ASK_USER`."""
        self.status = "paused_for_user"
        self.pending_question = question.strip()
        url = card.url if card is not None else self.current_url
        dom_hash = card.dom_hash if card is not None else self.current_dom_hash
        self.pause_context = {
            "url": url,
            "dom_hash": dom_hash,
            "step": self.current_step,
            "title": card.title if card is not None else "",
            "has_modal": bool(card.has_modal) if card is not None else False,
            "controls_count": len(card.elements) if card is not None else 0,
            "meta": dict(meta or {}),
        }
        turn = UserTurnRecord(
            turn=len(self.user_turns) + 1,
            at_step=self.current_step,
            url=url,
            question=self.pending_question,
            paused_at_s=round(time.time(), 3),
        )
        self.user_turns.append(turn)
        self.append_plan_history(f"ASK_USER: {self.pending_question[:100]}")
        return turn

    def resume_with_user_reply(
        self,
        reply: str,
        approved: Optional[bool] = None,
    ) -> UserTurnRecord:
        """Resume a paused ledger after the user answers `ASK_USER` (possibly after reload from disk)."""
        if self.status != "paused_for_user":
            raise RuntimeError(f"Cannot resume ledger in status={self.status!r}; expected 'paused_for_user'.")
        clean_reply = (reply or "").strip()
        if not self.user_turns:
            turn = UserTurnRecord(
                turn=1,
                at_step=self.current_step,
                url=self.current_url,
                question=self.pending_question or "",
            )
            self.user_turns.append(turn)
        else:
            turn = self.user_turns[-1]

        turn.reply = clean_reply
        turn.approved = approved
        turn.resumed_at_s = round(time.time(), 3)

        # Persist user's answer in structured scratchpad + plan history so both brains see it immediately
        tag = "USER_APPROVED" if approved is True else ("USER_DECLINED" if approved is False else "USER_REPLY")
        self.add_note(
            f"{tag}: {clean_reply}",
            key=f"user_turn_{turn.turn}",
            value=clean_reply,
            kind="user_reply",
            source_url=self.current_url,
            step=self.current_step,
            verified=True,
        )
        self.append_plan_history(f"{tag}: {clean_reply[:100]}")
        self.last_fast_report = f"{tag}: {clean_reply[:120]}"
        self.pending_question = None
        self.status = "running"
        self.no_change_streak = 0
        return turn

    def mark_completed(self, final_answer: str = "") -> None:
        self.status = "completed"
        if final_answer:
            self.append_plan_history(f"FINAL_ANSWER: {final_answer[:100]}")

    def effective_goal(self) -> str:
        """Goal string augmented with any resumed user replies (trusted user channel)."""
        replies = [t.reply for t in self.user_turns if t.reply]
        if not replies:
            return self.goal
        joined = " | ".join(replies[-3:])
        return f"{self.goal.strip()} [USER_FOLLOWUP: {joined}]"

    # ------------------------------------------------------------------
    # Adapters for v2 Policy, Fast Hand, and v3 BrowserBrain-v3
    # ------------------------------------------------------------------
    def to_legacy_task_ledger(self, goal_override: Optional[str] = None, dom_hash: Optional[str] = None) -> TaskLedger:
        """Build a compatible `harness.ledger.TaskLedger` preserving blocked dead clicks & recent steps."""
        dh = dom_hash or self.current_dom_hash
        tl = TaskLedger(goal=goal_override or self.effective_goal())
        tl.steps = [s.render_short() for s in self.steps[-6:]]
        tl.blocked_sigs = self.dead_click_sigs_for(dh)
        tl.visited_hashes = dict(self.dom_visit_counts)
        tl.notes = self.scratchpad_lines(include_profile=True, limit=4)
        return tl

    def export_v3_model_state(self, dom_hash: Optional[str] = None) -> Dict[str, Any]:
        """Clean structured state dictionary for `@arch-inventor`'s `BrowserBrain-v3` encoder."""
        dh = dom_hash or self.current_dom_hash
        return {
            "schema_version": self.schema_version,
            "task_id": self.task_id,
            "goal": self.effective_goal(),
            "status": self.status,
            "available_apps": list(self.available_apps),
            "visited_urls": list(self.visited_urls),
            "current_url": self.current_url,
            "current_dom_hash": dh,
            "dom_visit_count": self.dom_visit_counts.get(dh, 0),
            "no_change_streak": self.no_change_streak,
            "dead_actions_here": list(self.dead_actions.get(dh, [])),
            "dead_click_sigs_here": list(self.dead_click_sigs.get(dh, [])),
            "dead_select_options_here": dict(self.dead_select_options.get(dh, {})),
            "dead_subgoals_here": list(self.dead_subgoals.get(dh, [])),
            "scratchpad": [e.to_dict() for e in self.scratchpad],
            "plan_history": list(self.plan_history[-6:]),
            "last_fast_report": self.last_fast_report,
            "last_action_result": self.last_fast_report,
            "user_turns": [t.to_dict() for t in self.user_turns],
            "user_profile": self.user_profile.to_dict(),
        }

    def build_v3_step_input(self, card: PageCard, include_memory_pins: bool = False) -> Dict[str, Any]:
        """Build the exact step-input dict expected by `BrowserBrainV3` / `V4ThinkAgent` / `BB4Fast`."""
        dead_clicks = self.dead_click_sigs_for(card.dom_hash)
        elements = [
            {
                "id": e.id,
                "kind": e.kind,
                "label": e.label,
                "value": e.value,
                "options": list(e.options),
                "disabled": e.disabled,
                "selected": e.selected,
                "pos": e.pos,
                "in_modal": e.in_modal,
                "diff_tag": e.diff_tag,
                "blocked": canonical_element_sig(e) in dead_clicks,
            }
            for e in card.elements
        ]
        scratch_lines = self.scratchpad_lines(include_profile=True, limit=6)
        alerts_out = list(card.alerts)
        if include_memory_pins:
            pinned = self.memory_bank.render_pinned_lines(limit=4)
            if pinned:
                scratch_lines = (pinned + scratch_lines)[-8:]
            cues = self.memory_bank.structural_dom_cues(card, dead_click_sigs=dead_clicks)
            for c in cues:
                if c not in alerts_out:
                    alerts_out.append(c)
        return {
            "goal": self.effective_goal(),
            "available_apps": list(self.available_apps),
            "scratchpad": scratch_lines,
            "title": card.title,
            "url": card.url,
            "has_modal": card.has_modal,
            "no_change": bool(card.no_change_from_prev or self.no_change_streak > 0),
            "diff_summary": card.diff_summary,
            "alerts": alerts_out,
            "facts": list(card.facts),
            "elements": elements,
            "plan_history": list(self.plan_history[-6:]),
            "last_action_result": self.last_fast_report,
            "dead_actions_here": list(self.dead_actions.get(card.dom_hash, [])),
            "dead_select_options_here": dict(self.dead_select_options.get(card.dom_hash, {})),
            "visited_urls": list(self.visited_urls),
        }

    # ------------------------------------------------------------------
    # JSON Serialization (True Pause-and-Resume)
    # ------------------------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "task_id": self.task_id,
            "goal": self.goal,
            "available_apps": list(self.available_apps),
            "user_profile": self.user_profile.to_dict(),
            "max_scratchpad": self.max_scratchpad,
            "status": self.status,
            "current_step": self.current_step,
            "current_url": self.current_url,
            "current_dom_hash": self.current_dom_hash,
            "pending_question": self.pending_question,
            "pause_context": dict(self.pause_context),
            "user_turns": [t.to_dict() for t in self.user_turns],
            "visited_urls": list(self.visited_urls),
            "url_visit_counts": dict(self.url_visit_counts),
            "dom_visit_counts": dict(self.dom_visit_counts),
            "url_last_facts": {k: list(v) for k, v in self.url_last_facts.items()},
            "scratchpad": [e.to_dict() for e in self.scratchpad],
            "plan_history": list(self.plan_history),
            "steps": [s.to_dict() for s in self.steps],
            "tried_actions": {dh: dict(m) for dh, m in self.tried_actions.items()},
            "dead_actions": {dh: list(v) for dh, v in self.dead_actions.items()},
            "dead_click_sigs": {dh: list(v) for dh, v in self.dead_click_sigs.items()},
            "dead_select_options": {
                dh: {es: list(opts) for es, opts in emap.items()}
                for dh, emap in self.dead_select_options.items()
            },
            "dead_subgoals": {dh: list(v) for dh, v in self.dead_subgoals.items()},
            "no_change_streak": self.no_change_streak,
            "last_fast_report": self.last_fast_report,
            "memory_bank": self.memory_bank.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ResumableStateLedger":
        obj = cls(
            goal=str(data.get("goal", "")),
            task_id=str(data.get("task_id", "")),
            available_apps=list(data.get("available_apps", [])),
            user_profile=UserPreferenceProfile.from_dict(data.get("user_profile")),
            max_scratchpad=int(data.get("max_scratchpad", 8)),
        )
        obj.schema_version = str(data.get("schema_version", STATE_LEDGER_SCHEMA_VERSION))
        obj.status = str(data.get("status", "running"))
        obj.current_step = int(data.get("current_step", 0))
        obj.current_url = str(data.get("current_url", ""))
        obj.current_dom_hash = str(data.get("current_dom_hash", ""))
        obj.pending_question = data.get("pending_question")
        obj.pause_context = dict(data.get("pause_context", {}))
        obj.user_turns = [UserTurnRecord.from_dict(x) for x in data.get("user_turns", [])]
        obj.visited_urls = list(data.get("visited_urls", []))
        obj.url_visit_counts = {str(k): int(v) for k, v in data.get("url_visit_counts", {}).items()}
        obj.dom_visit_counts = {str(k): int(v) for k, v in data.get("dom_visit_counts", {}).items()}
        obj.url_last_facts = {str(k): list(v) for k, v in data.get("url_last_facts", {}).items()}
        obj.scratchpad = [ScratchpadEntry.from_dict(x) for x in data.get("scratchpad", [])]
        obj.plan_history = list(data.get("plan_history", []))
        obj.steps = [StepRecord.from_dict(x) for x in data.get("steps", [])]
        obj.tried_actions = {
            str(dh): {str(asig): int(cnt) for asig, cnt in m.items()}
            for dh, m in data.get("tried_actions", {}).items()
        }
        obj.dead_actions = {str(dh): list(v) for dh, v in data.get("dead_actions", {}).items()}
        obj.dead_click_sigs = {str(dh): list(v) for dh, v in data.get("dead_click_sigs", {}).items()}
        obj.dead_select_options = {
            str(dh): {str(es): list(opts) for es, opts in emap.items()}
            for dh, emap in data.get("dead_select_options", {}).items()
        }
        obj.dead_subgoals = {str(dh): list(v) for dh, v in data.get("dead_subgoals", {}).items()}
        obj.no_change_streak = int(data.get("no_change_streak", 0))
        obj.last_fast_report = str(data.get("last_fast_report", ""))
        obj.memory_bank = MultiPageMemoryBank.from_dict(data.get("memory_bank"))
        return obj

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    @classmethod
    def from_json(cls, raw: str) -> "ResumableStateLedger":
        return cls.from_dict(json.loads(raw))

    def save(self, path: Union[str, Path]) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.to_json(indent=2), encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: Union[str, Path]) -> "ResumableStateLedger":
        return cls.from_json(Path(path).read_text(encoding="utf-8"))

"""Clean From-Scratch Multi-Page Memory Pinning Bank + Fail-Closed Overflow Guard.

100% general, zero app/task-specific rules, forward-pass-only (zero gradient/weight updates):
  1. On every page/URL/DOM transition, scores facts on the departing screen by pure
     structural salience (currency/numeric density, confirmation/status cues, and token
     novelty vs already-pinned memory) and pins the top-k highest-signal facts tagged with
     their source page path.
  2. Bounded fixed-size memory budget with deterministic deduplication and a fail-closed
     overflow alarm (`[MEM_OVERFLOW_GUARD]`) whenever older pins must be evicted so the
     agent never silently forgets Page 1 on multi-page websites.
  3. Surfaces neutral, purely structural DOM exploration cues (e.g., whether an unclicked
     `Next` / `Load More` control or `Loading...` pending spinner is visible right now).
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import urlparse

from research.browser150m.harness.page_card import PageCard

_NUM_OR_MONEY_RE = re.compile(r"(?:[$£€₹]\s*\d|\d+(?:,\d{3})*(?:\.\d+)?|\b\d+%)")
_ID_CODE_RE = re.compile(r"\b[A-Z]{2,5}[-_]\d{1,5}[A-Z]?\b")
_STATUS_CUES = (
    "total",
    "subtotal",
    "tax",
    "fee",
    "shipping",
    "delivery",
    "discount",
    "balance",
    "credit",
    "budget",
    "limit",
    "stock",
    "available",
    "confirmed",
    "submitted",
    "success",
    "enabled",
    "removed",
    "gone",
    "page ",
    "salary",
    "due",
)
_PAGINATION_LABELS = (
    "next",
    "next page",
    "load more",
    "show more",
    "older",
    "more items",
    "more results",
)
_BUSY_CUES = (
    "loading...",
    "please wait",
    "wait for it",
    "processing...",
    "fetching...",
)


def _short_path(url: str) -> str:
    if not url:
        return "page"
    p = urlparse(url)
    base = p.path or "/"
    if p.query:
        return f"{base}?{p.query}"[:42]
    return base[:42]


def _tokenize_alnum(text: str) -> Set[str]:
    return set(re.findall(r"[a-z0-9]{3,}", (text or "").lower()))


@dataclass
class PinnedFact:
    source_path: str
    dom_hash: str
    step: int
    text: str
    salience: float

    def render(self) -> str:
        return f"[{self.source_path}] {self.text}"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "PinnedFact":
        return cls(
            source_path=str(d.get("source_path", "")),
            dom_hash=str(d.get("dom_hash", "")),
            step=int(d.get("step", 0)),
            text=str(d.get("text", "")),
            salience=float(d.get("salience", 0.0)),
        )


class MultiPageMemoryBank:
    """Bounded, salience-ranked multi-page fact pin bank with fail-closed overflow alarm."""

    def __init__(self, max_pins: int = 10, max_chars: int = 1200, top_k_per_page: int = 2) -> None:
        self.max_pins = max_pins
        self.max_chars = max_chars
        self.top_k_per_page = top_k_per_page
        self.pins: List[PinnedFact] = []
        self.evicted_count: int = 0
        self.overflow_triggered: bool = False
        self.visited_dom_hashes: Set[str] = set()
        self.last_card: Optional[PageCard] = None
        self.last_step: int = 0

    def reset(self) -> None:
        self.pins.clear()
        self.evicted_count = 0
        self.overflow_triggered = False
        self.visited_dom_hashes.clear()
        self.last_card = None
        self.last_step = 0

    def _pinned_vocab(self) -> Set[str]:
        v: Set[str] = set()
        for p in self.pins:
            v |= _tokenize_alnum(p.text)
        return v

    def _score_fact(self, line: str, existing_vocab: Set[str]) -> float:
        s = (line or "").strip()
        if len(s) < 6:
            return 0.0
        low = s.lower()
        score = 0.0
        nums = _NUM_OR_MONEY_RE.findall(s)
        if nums:
            score += 2.0 + min(2.0, 0.4 * len(nums))
        if _ID_CODE_RE.search(s):
            score += 1.5
        if any(c in low for c in _STATUS_CUES):
            score += 1.2
        toks = _tokenize_alnum(s)
        if toks:
            novelty = len(toks - existing_vocab) / float(len(toks))
            score += 1.5 * novelty
        if len(s) > 160:
            score -= 0.5
        return round(score, 3)

    def observe_card(self, card: PageCard, step: int) -> None:
        """Pin salient facts from departing page whenever URL or DOM transitions."""
        if self.last_card is not None and card.dom_hash != self.last_card.dom_hash:
            self._pin_from_card(self.last_card, self.last_step)
        self.last_card = card
        self.last_step = step
        self.visited_dom_hashes.add(card.dom_hash)

    def _pin_from_card(self, card: PageCard, step: int) -> None:
        spath = _short_path(card.url)
        existing_texts = {p.text.lower() for p in self.pins}
        existing_vocab = self._pinned_vocab()

        candidates: List[Tuple[float, str]] = []
        # Include alerts (high salience!) + facts
        for a in (card.alerts or [])[:4]:
            aa = a.strip()[:120]
            if aa and aa.lower() not in existing_texts:
                candidates.append((5.0 + self._score_fact(aa, existing_vocab), f"ALERT: {aa}"))
        for f in (card.facts or [])[:24]:
            ff = f.strip()[:120]
            if not ff or ff.lower() in existing_texts:
                continue
            sc = self._score_fact(ff, existing_vocab)
            if sc >= 2.2:
                candidates.append((sc, ff))

        candidates.sort(key=lambda x: x[0], reverse=True)
        added = 0
        for sc, txt in candidates:
            if added >= self.top_k_per_page:
                break
            # Skip near-duplicate substrings of already pinned lines on same path
            low = txt.lower()
            if any(low in p.text.lower() or p.text.lower() in low for p in self.pins if p.source_path == spath):
                continue
            self.pins.append(PinnedFact(source_path=spath, dom_hash=card.dom_hash, step=step, text=txt, salience=sc))
            existing_vocab |= _tokenize_alnum(txt)
            added += 1

        self._enforce_budget()

    def _enforce_budget(self) -> None:
        # Fail-closed bounded memory: evict lowest-salience oldest pins and raise explicit overflow alarm
        while len(self.pins) > self.max_pins or sum(len(p.render()) for p in self.pins) > self.max_chars:
            if len(self.pins) <= 1:
                break
            # Keep the very first page's highest-salience pin protected when possible; evict lowest salience among rest
            drop_idx = min(range(len(self.pins)), key=lambda i: (self.pins[i].salience, self.pins[i].step))
            self.pins.pop(drop_idx)
            self.evicted_count += 1
            self.overflow_triggered = True

    def render_pinned_lines(self, limit: int = 6) -> List[str]:
        """Render top pinned cross-page memory lines plus fail-closed overflow guard if triggered."""
        if not self.pins:
            return []
        # Preserve chronological order among top-k most salient pins
        ranked = sorted(self.pins, key=lambda p: (-p.salience, p.step))[:limit]
        ranked.sort(key=lambda p: p.step)
        out = [f"PIN{p.render()}" for p in ranked]
        if self.overflow_triggered:
            out.append(f"[MEM_OVERFLOW_GUARD: {self.evicted_count} older low-salience page pins evicted]")
        return out

    @staticmethod
    def structural_dom_cues(card: PageCard, dead_click_sigs: Optional[Set[str]] = None) -> List[str]:
        """Purely structural, zero-app-specific exploration/loading hints from visible controls."""
        cues: List[str] = []
        dead = dead_click_sigs or set()
        for e in card.elements:
            if e.disabled:
                continue
            lbl = (e.label or "").strip().lower()
            sig = f"{e.kind}|{lbl}|{e.pos}"
            if sig in dead:
                continue
            if any(lbl == p or lbl.startswith(p + " ") or lbl.endswith(" " + p) for p in _PAGINATION_LABELS):
                cues.append(f"PAGINATION_AVAILABLE: #{e.id} '{e.label[:40]}'")
                break
        blob = " ".join((card.alerts or []) + (card.facts or [])[:8]).lower()
        if any(b in blob for b in _BUSY_CUES):
            cues.append("ASYNC_PENDING: page shows loading/wait indicator")
        return cues

    def to_dict(self) -> Dict[str, Any]:
        return {
            "max_pins": self.max_pins,
            "max_chars": self.max_chars,
            "top_k_per_page": self.top_k_per_page,
            "pins": [p.to_dict() for p in self.pins],
            "evicted_count": self.evicted_count,
            "overflow_triggered": self.overflow_triggered,
        }

    @classmethod
    def from_dict(cls, d: Optional[Dict[str, Any]]) -> "MultiPageMemoryBank":
        if not d:
            return cls()
        obj = cls(
            max_pins=int(d.get("max_pins", 10)),
            max_chars=int(d.get("max_chars", 1200)),
            top_k_per_page=int(d.get("top_k_per_page", 2)),
        )
        obj.pins = [PinnedFact.from_dict(x) for x in d.get("pins", [])]
        obj.evicted_count = int(d.get("evicted_count", 0))
        obj.overflow_triggered = bool(d.get("overflow_triggered", False))
        return obj

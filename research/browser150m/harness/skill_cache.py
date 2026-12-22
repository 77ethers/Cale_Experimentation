"""Nut 6b: Self-Compiling Semantic Skill Cache ("Plan Once -> Replay in 5ms, Fallback to 150M Brain").

Records verified successful trajectories as lightweight semantic recipes anchored on
(url_path, control_kind, normalized_label) rather than brittle CSS selectors.
When a recurring workflow matches:
- Replays routine clicks/selects in <5 ms with ZERO model compute!
- Immediately drops back to BrowserNet-150M if an unexpected modal, error alert,
  missing control, or !NO_CHANGE occurs!

NOTE: Always benchmarked strictly SEPARATELY from cold zero-shot Arena runs so there is
zero confusion between cold generalization and warm skill-replay speed!
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from research.browser150m.harness.page_card import PageCard


def _norm_label(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower())


class SemanticSkillCache:
    def __init__(self, path: str = "research/browser150m/runs/skill_cache.json") -> None:
        self.path = Path(path)
        self.recipes: Dict[str, List[Dict[str, Any]]] = {}
        if self.path.is_file():
            try:
                self.recipes = json.loads(self.path.read_text(encoding="utf-8"))
            except Exception:
                self.recipes = {}

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.recipes, indent=2), encoding="utf-8")

    def compile_from_trace(self, skill_key: str, trace: List[Dict[str, Any]]) -> int:
        """Compile a verified passing trace into a semantic step recipe."""
        steps: List[Dict[str, Any]] = []
        for s in trace:
            act = s.get("action", {})
            sc = s.get("structured_card")
            if not sc:
                continue
            act_name = str(act.get("action", "")).lower()
            rec: Dict[str, Any] = {
                "url": sc.get("url", ""),
                "has_modal": bool(sc.get("has_modal", False)),
                "action": act_name,
                "text": str(act.get("text", "") or ""),
            }
            if act_name in ("click", "type", "select") and act.get("id") is not None:
                eid = int(act["id"])
                el = next((e for e in sc.get("elements", []) if int(e["id"]) == eid), None)
                if el is None:
                    return 0
                rec["kind"] = el["kind"]
                rec["label_norm"] = _norm_label(el["label"])
            steps.append(rec)
        if steps:
            self.recipes[skill_key] = steps
            self.save()
        return len(steps)

    def try_replay_step(self, skill_key: str, step_idx: int, card: PageCard) -> Optional[Dict[str, Any]]:
        """Attempt a 1ms semantic replay; returns None immediately if page deviated (fallback to 150M!)."""
        recipe = self.recipes.get(skill_key)
        if not recipe or step_idx >= len(recipe):
            return None
        if card.no_change_from_prev or any(a.startswith("ERR:") for a in card.alerts):
            return None
        step = recipe[step_idx]
        if step["url"] != card.url or step["has_modal"] != card.has_modal:
            return None
        act = step["action"]
        if act in ("done", "scroll"):
            return {"action": act, "text": step["text"], "_replayed": True}
        want_kind = step.get("kind", "")
        want_lbl = step.get("label_norm", "")
        for e in card.elements:
            if not e.disabled and e.kind == want_kind and _norm_label(e.label) == want_lbl:
                out: Dict[str, Any] = {"action": act, "id": e.id, "_replayed": True}
                if act in ("type", "select"):
                    out["text"] = step["text"]
                return out
        return None

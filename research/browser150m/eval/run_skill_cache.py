"""Nut 6b Benchmark: Self-Compiling Semantic Skill Cache (Strictly Separate from Cold Zero-Shot!).

Demonstrates the Tier-3 "Plan Once -> Replay in <15ms, Instant Fallback to 150M Brain" capability:
1. Compiles verified passing traces from a real cold BrowserNet-150M run into semantic recipes
   anchored on (url_path, control_kind, normalized_label) — never brittle CSS selectors.
2. Replays those recurring workflows live in Google Chrome with instant fallback to BrowserNet-150M
   whenever an unexpected modal, error alert, missing control, or !NO_CHANGE appears.
3. Saves strictly separate warm-replay metrics to `out/nut6b_skill_cache_warm.json`.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

sys.path.insert(0, ".")
from research.browser150m.arena.tasks import ArenaTask
from research.browser150m.eval.policy_browsernet import BrowserNet150Policy
from research.browser150m.eval.runner import run_arena
from research.browser150m.harness.ledger import TaskLedger
from research.browser150m.harness.page_card import PageCard
from research.browser150m.harness.skill_cache import SemanticSkillCache


class SkillCachedBrowserNetPolicy:
    """Wraps BrowserNet150Policy with Nut 6b Semantic Skill Cache + automatic 150M fallback."""

    def __init__(self, base_policy: BrowserNet150Policy, cache: SemanticSkillCache, name: str = "BrowserNet150M_WarmSkillCache") -> None:
        self.base = base_policy
        self.cache = cache
        self.name = name
        self.use_page_card = True
        self.strip_injections = True
        self._step_idx = 0
        self.cache_hits = 0
        self.model_fallbacks = 0

    def reset(self, task: ArenaTask) -> None:
        self._step_idx = 0
        self.base.reset(task)

    def act(
        self,
        task: ArenaTask,
        card: PageCard,
        ledger: TaskLedger,
        raw_html: Optional[str] = None,
    ) -> Dict[str, Any]:
        replayed = self.cache.try_replay_step(task.task_id, self._step_idx, card)
        self._step_idx += 1
        if replayed is not None:
            self.cache_hits += 1
            replayed.pop("_replayed", None)
            return replayed
        self.model_fallbacks += 1
        return self.base.act(task, card, ledger, raw_html=raw_html)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--cold-traces", required=True, help="Verified cold trace JSON from a prior BrowserNet-150M run")
    ap.add_argument("--tag", default="nut6b_skill_cache_warm")
    args = ap.parse_args()

    cache_path = f"research/browser150m/runs/{args.tag}_recipes.json"
    if Path(cache_path).exists():
        Path(cache_path).unlink()
    cache = SemanticSkillCache(path=cache_path)

    cold_traces = json.loads(Path(args.cold_traces).read_text(encoding="utf-8"))
    compiled = 0
    for tr in cold_traces:
        if tr.get("passed"):
            n = cache.compile_from_trace(tr["task_id"], tr["trace"])
            if n > 0:
                compiled += 1
    print(f"Compiled {compiled} verified cold traces into SemanticSkillCache ({cache_path})", flush=True)

    base = BrowserNet150Policy(ckpt_path=args.ckpt, n_threads=4, quantize_int8=False)
    policy = SkillCachedBrowserNetPolicy(base, cache, name=args.tag)

    out_json = f"research/browser150m/out/{args.tag}.json"
    res = run_arena(policy, out_json=out_json, verbose=True)
    res["skill_cache_stats"] = {
        "compiled_skills": compiled,
        "cache_hits": policy.cache_hits,
        "model_fallbacks": policy.model_fallbacks,
        "hit_rate_pct": round(100.0 * policy.cache_hits / max(policy.cache_hits + policy.model_fallbacks, 1), 1),
    }
    Path(out_json).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("\n=== WARM SKILL-CACHE SUMMARY (strictly separate from cold zero-shot) ===")
    print(json.dumps({
        "overall": res["overall"],
        "timing": res["timing"],
        "skill_cache_stats": res["skill_cache_stats"],
    }, indent=2))


if __name__ == "__main__":
    main()

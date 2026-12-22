"""Nut 7d: Closed-Loop Live-Chrome DAgger Collector (ZERO Suite B / Suite C Contamination!).

Runs our actual trained BrowserNet-150M policy live inside Google Chrome across freshly randomized
synthetic web-app episodes (`live_synth_chrome.py` 10 archetypes, fresh random seed), compares its
decision against the procedural oracle at every step, and:
1. Whenever BrowserNet-150M disagrees with the oracle, records that exact on-policy state paired
   with the exact oracle fix (`target_loops=3` to trigger deep deliberation on hard states!).
2. Half the time, actually EXECUTES BrowserNet-150M's mistake inside Chrome so the next step
   captures authentic off-trajectory error recovery!
3. Verifies zero Suite B/C entity contamination before writing `dagger_v3.jsonl`.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

from playwright.sync_api import sync_playwright

from research.browser150m.eval.policy_browsernet import BrowserNet150Policy
from research.browser150m.harness.ledger import TaskLedger
from research.browser150m.harness.page_card import PageCard, PageCardCompiler, execute_browser_action
from research.browser150m.train import live_synth_chrome as lsc


def _actions_match(pred: Dict[str, Any], gold: Dict[str, Any]) -> bool:
    pa = str(pred.get("action", "")).lower().strip()
    ga = str(gold.get("action", "")).lower().strip()
    if pa != ga:
        return False
    if ga in ("click", "type", "select") and pred.get("id") != gold.get("id"):
        return False
    if ga in ("type", "select"):
        pv = str(pred.get("text", "") or "").strip().lower()
        gv = str(gold.get("text", "") or "").strip().lower()
        if pv != gv:
            return False
    if ga == "done":
        pv = str(pred.get("text", "") or "").strip().lower()
        gv = str(gold.get("text", "") or "").strip().lower()
        # Require all key tokens (including trailing dates/codes/prices) of gold answer to appear in pred answer
        tokens = [t for t in gv.replace(",", " ").replace("(", " ").replace(")", " ").split() if len(t) >= 3]
        if tokens and not all(t in pv for t in tokens):
            return False
    return True


def collect_dagger(
    ckpt_path: str,
    n_episodes: int = 120,
    seed: int = 2026,
    out_jsonl: str = "research/browser150m/data/dagger_live_chrome.jsonl",
) -> Dict[str, Any]:
    policy = BrowserNet150Policy(ckpt_path=ckpt_path, n_threads=4, quantize_int8=False)
    rng = random.Random(seed)
    dagger_rows: List[Dict[str, Any]] = []
    stats = {"episodes": 0, "steps": 0, "mistakes": 0, "executed_mistakes": 0, "by_family": {}}

    orig_run_episode = lsc._run_episode

    def dagger_run_episode(
        page: Any,
        html: str,
        goal: str,
        family: str,
        oracle_fn: Callable[[int, PageCard, TaskLedger], Tuple[Dict[str, Any], int]],
        max_steps: int = 16,
    ) -> List[Dict[str, Any]]:
        page.goto("about:blank")
        page.set_content(html, wait_until="load")
        page.wait_for_timeout(40)
        comp = PageCardCompiler(strip_injections=True)
        ledger = TaskLedger(goal=goal)
        policy.reset(None)  # type: ignore[arg-type]
        ep_rows: List[Dict[str, Any]] = []
        mistakes_in_ep = 0

        for step in range(1, max_steps + 1):
            card = comp.compile(page)
            ledger.record_observation(card)
            try:
                gold, gold_loops = oracle_fn(step, card, ledger)
            except Exception:
                break
            gold = dict(gold)
            record_flag = bool(gold.pop("_record", True))

            if not record_flag:
                # Deliberate setup mistake (e.g., entering expired code to reach error recovery state) — execute only!
                if gold.get("action") == "done":
                    break
                ok, desc = execute_browser_action(page, card, gold)
                ledger.record_action(step, card, gold, desc, ok)
                continue

            pred = policy.act(None, card, ledger)  # type: ignore[arg-type]
            stats["steps"] += 1
            matched = _actions_match(pred, gold)

            if not matched:
                stats["mistakes"] += 1
                mistakes_in_ep += 1
                stats["by_family"][family] = stats["by_family"].get(family, 0) + 1
                row = lsc._snapshot_step(
                    family=f"dagger_{family}",
                    goal=goal,
                    card=card,
                    ledger=ledger,
                    action=gold,
                    step_idx=step - 1,
                    total_steps=max_steps,
                    target_loops=3,
                )
                if row is not None:
                    ep_rows.append(row)

            # Decide whether to execute pred's mistake (to generate recovery states!) or gold action
            exec_act = gold
            if (not matched) and mistakes_in_ep <= 2 and pred.get("action") != "done" and rng.random() < 0.45:
                exec_act = pred
                stats["executed_mistakes"] += 1

            if exec_act.get("action") == "done":
                break
            ok, desc = execute_browser_action(page, card, exec_act)
            ledger.record_action(step, card, exec_act, desc, ok)

        stats["episodes"] += 1
        return ep_rows

    # Temporarily hook _run_episode so all 10 live Chrome archetypes run under DAgger cleanly
    out_p = Path(out_jsonl)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    lsc._run_episode = dagger_run_episode
    try:
        with sync_playwright() as p:
            b = p.chromium.launch(executable_path="/usr/bin/google-chrome", headless=True, args=["--no-sandbox"])
            page = b.new_page(viewport={"width": 1280, "height": 800})
            for ep in range(n_episodes):
                fn = lsc.ARCHETYPES[ep % len(lsc.ARCHETYPES)]
                new_rows = fn(page, rng, (ep // len(lsc.ARCHETYPES)) + 1000)
                if new_rows:
                    lsc.verify_zero_contamination(new_rows)
                    dagger_rows.extend(new_rows)
                if (ep + 1) % 10 == 0 or (ep + 1) == n_episodes:
                    with out_p.open("w", encoding="utf-8") as f:
                        for r in dagger_rows:
                            f.write(json.dumps(r, ensure_ascii=False) + "\n")
                    print(
                        f"  DAgger {ep+1}/{n_episodes}: steps={stats['steps']} mistakes={stats['mistakes']} "
                        f"({100.0*stats['mistakes']/max(stats['steps'],1):.1f}%) collected={len(dagger_rows)}",
                        flush=True,
                    )
            b.close()
    finally:
        lsc._run_episode = orig_run_episode

    lsc.verify_zero_contamination(dagger_rows)
    stats["collected_rows"] = len(dagger_rows)
    print("DAgger collection complete:", json.dumps(stats, indent=2), flush=True)
    return stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--episodes", type=int, default=120)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default="research/browser150m/data/dagger_live_chrome.jsonl")
    args = ap.parse_args()
    collect_dagger(args.ckpt, n_episodes=args.episodes, seed=args.seed, out_jsonl=args.out)

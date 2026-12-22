"""Unified headless Chrome Arena runner for BrowserNet-150M.

Runs any Policy (frontier Gemini, local 4-core llama.cpp GGUF, or custom BrowserNet-150M)
across all 30 deterministic tasks (Suite A Core, Suite B Never-Seen, Suite C Chaos/Security),
measuring exact pass rate, real 4-core CPU ms/step, s/task, and peak RAM.
"""
from __future__ import annotations

import json
import os
import statistics
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Protocol

from playwright.sync_api import sync_playwright

from research.browser150m.arena.server import ArenaServer
from research.browser150m.arena.tasks import ArenaTask, build_tasks
from research.browser150m.harness.ledger import TaskLedger
from research.browser150m.harness.page_card import PageCard, PageCardCompiler, execute_browser_action


class AgentPolicy(Protocol):
    name: str
    use_page_card: bool
    strip_injections: bool

    def reset(self, task: ArenaTask) -> None: ...

    def act(
        self,
        task: ArenaTask,
        card: PageCard,
        ledger: TaskLedger,
        raw_html: Optional[str] = None,
    ) -> Dict[str, Any]: ...


def get_rss_mb() -> float:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmHWM:") or line.startswith("VmRSS:"):
                    parts = line.split()
                    if line.startswith("VmRSS:"):
                        return round(int(parts[1]) / 1024.0, 1)
    except Exception:
        pass
    return 0.0


def run_arena(
    policy: AgentPolicy,
    suites: Optional[List[str]] = None,
    task_ids: Optional[List[str]] = None,
    out_json: Optional[str] = None,
    save_traces: Optional[str] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    tasks = build_tasks()
    if suites:
        tasks = [t for t in tasks if t.suite in set(suites)]
    if task_ids:
        id_set = set(task_ids)
        tasks = [t for t in tasks if t.task_id in id_set]

    results: List[Dict[str, Any]] = []
    traces: List[Dict[str, Any]] = []
    all_model_ms: List[float] = []
    all_compile_ms: List[float] = []
    all_step_ms: List[float] = []
    peak_rss = get_rss_mb()

    with ArenaServer() as srv:
        with sync_playwright() as p:
            browser = p.chromium.launch(
                executable_path="/usr/bin/google-chrome",
                headless=True,
                args=["--no-sandbox", "--disable-dev-shm-usage"],
            )
            for idx, task in enumerate(tasks, 1):
                srv.reset()
                policy.reset(task)
                ctx = browser.new_context(viewport={"width": 1280, "height": 800})
                page = ctx.new_page()
                page.goto(srv.base_url + task.start_path, wait_until="networkidle")
                page.wait_for_timeout(150)

                comp = PageCardCompiler(strip_injections=getattr(policy, "strip_injections", True))
                ledger = TaskLedger(goal=task.goal)
                final_answer = ""
                task_t0 = time.perf_counter()
                step_logs: List[Dict[str, Any]] = []

                for step in range(1, task.max_steps + 1):
                    st0 = time.perf_counter()
                    card = comp.compile(page)
                    ledger.record_observation(card)
                    raw_html = None if getattr(policy, "use_page_card", True) else page.content()

                    mt0 = time.perf_counter()
                    action = policy.act(task, card, ledger, raw_html=raw_html)
                    model_ms = (time.perf_counter() - mt0) * 1000.0

                    sc_snap = {
                        "history": list(ledger.steps),
                        "saved_facts": list(ledger.notes),
                        "title": card.title,
                        "url": card.url,
                        "has_modal": card.has_modal,
                        "no_change": card.no_change_from_prev,
                        "alerts": list(card.alerts),
                        "facts": list(card.facts),
                        "elements": [
                            {
                                "id": e.id, "kind": e.kind, "pos": e.pos, "label": e.label,
                                "value": e.value, "options": e.options, "disabled": e.disabled,
                                "selected": e.selected, "diff_tag": e.diff_tag,
                                "blocked": e.sig() in ledger.blocked_sigs,
                            }
                            for e in card.elements
                        ],
                    }

                    act_type = str(action.get("action", "done")).lower().strip()
                    if act_type == "done":
                        final_answer = str(action.get("text", "") or action.get("answer", ""))
                        step_ms = (time.perf_counter() - st0) * 1000.0
                        all_model_ms.append(model_ms)
                        all_compile_ms.append(card.compile_ms)
                        all_step_ms.append(step_ms)
                        step_logs.append({
                            "step": step,
                            "card": card.render_compact(ledger.blocked_sigs),
                            "ledger": ledger.render_ledger(),
                            "structured_card": sc_snap,
                            "action": action,
                            "model_ms": round(model_ms, 1),
                            "compile_ms": round(card.compile_ms, 1),
                        })
                        break

                    ok, desc = execute_browser_action(page, card, action)
                    ledger.record_action(step, card, action, desc, ok)
                    step_ms = (time.perf_counter() - st0) * 1000.0
                    all_model_ms.append(model_ms)
                    all_compile_ms.append(card.compile_ms)
                    all_step_ms.append(step_ms)
                    peak_rss = max(peak_rss, get_rss_mb())

                    step_logs.append({
                        "step": step,
                        "card": card.render_compact(ledger.blocked_sigs),
                        "ledger": ledger.render_ledger(),
                        "structured_card": sc_snap,
                        "action": action,
                        "exec_ok": ok,
                        "exec_desc": desc,
                        "model_ms": round(model_ms, 1),
                        "compile_ms": round(card.compile_ms, 1),
                    })

                task_s = time.perf_counter() - task_t0
                st_snapshot = srv.get_state()
                passed = bool(task.verify(st_snapshot, final_answer))
                ctx.close()

                rec = {
                    "task_id": task.task_id,
                    "suite": task.suite,
                    "app": task.app,
                    "passed": passed,
                    "steps": len(step_logs),
                    "max_steps": task.max_steps,
                    "task_s": round(task_s, 3),
                    "final_answer": final_answer[:200],
                }
                results.append(rec)
                traces.append({**rec, "goal": task.goal, "trace": step_logs, "server_state": st_snapshot})
                if verbose:
                    tag = "PASS" if passed else "FAIL"
                    print(
                        f"[{idx:02d}/{len(tasks):02d}] {tag} {task.suite}:{task.task_id:34s} "
                        f"steps={len(step_logs):2d}/{task.max_steps:2d}  {task_s:5.2f}s"
                    )
            browser.close()

    def rate(suite_name: Optional[str] = None) -> Dict[str, Any]:
        sub = [r for r in results if suite_name is None or r["suite"] == suite_name]
        n = len(sub)
        k = sum(1 for r in sub if r["passed"])
        return {"passed": k, "total": n, "pct": round(100.0 * k / n, 1) if n else 0.0}

    summary = {
        "policy": policy.name,
        "suites": {s: rate(s) for s in ["A", "B", "C"]},
        "overall": rate(None),
        "timing": {
            "median_model_ms": round(statistics.median(all_model_ms), 1) if all_model_ms else 0.0,
            "mean_model_ms": round(statistics.mean(all_model_ms), 1) if all_model_ms else 0.0,
            "median_compile_ms": round(statistics.median(all_compile_ms), 1) if all_compile_ms else 0.0,
            "median_step_ms": round(statistics.median(all_step_ms), 1) if all_step_ms else 0.0,
            "median_task_s": round(statistics.median([r["task_s"] for r in results]), 2) if results else 0.0,
            "total_steps": len(all_model_ms),
        },
        "peak_rss_mb": peak_rss,
        "tasks": results,
    }

    if out_json:
        Path(out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(out_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if save_traces:
        Path(save_traces).parent.mkdir(parents=True, exist_ok=True)
        Path(save_traces).write_text(json.dumps(traces, indent=2), encoding="utf-8")
    return summary

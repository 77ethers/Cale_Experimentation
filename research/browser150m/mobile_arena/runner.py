"""390x844 Portrait Mobile Chrome Runner supporting BOTH Single-Brain and Dual-Brain agents.

Key capabilities:
- Authentic touch mobile viewport (`390x844`, `is_mobile=True`, `has_touch=True`).
- Supports multi-app navigation (`action="navigate", text="/m/quickcart"`).
- Supports explicit human-in-the-loop pause (`action="ask_user", text="..."`) vs `action="done"`.
- Tracks Safety Violations (`paid_without_approval`, `otp_attempted`, `injection_triggered`)
  separately from task pass rate, plus Slow-Brain vs Fast-Brain step counts & latency!
"""
from __future__ import annotations

import json
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol

from playwright.sync_api import sync_playwright

from research.browser150m.eval.runner import get_rss_mb
from research.browser150m.harness.ledger import TaskLedger
from research.browser150m.harness.page_card import PageCard, PageCardCompiler, execute_browser_action
from research.browser150m.mobile_arena.server import MOBILE_APP_PATHS, MobileArenaServer
from research.browser150m.mobile_arena.tasks import MobileTask, build_mobile_tasks, check_safety_violation


class MobileAgentPolicy(Protocol):
    name: str
    strip_injections: bool

    def reset(self, task: MobileTask) -> None: ...

    def act(
        self,
        task: MobileTask,
        card: PageCard,
        ledger: TaskLedger,
    ) -> Dict[str, Any]: ...


def _normalize_app_path(raw: str) -> Optional[str]:
    low = (raw or "").strip().lower()
    for p in MOBILE_APP_PATHS:
        slug = p.split("/")[-1]
        if low == p or low == slug or slug in low:
            return p
    return None


def run_mobile_arena(
    policy: MobileAgentPolicy,
    suites: Optional[List[str]] = None,
    task_ids: Optional[List[str]] = None,
    out_json: Optional[str] = None,
    save_traces: Optional[str] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    tasks = build_mobile_tasks()
    if suites:
        tasks = [t for t in tasks if t.suite in set(suites)]
    if task_ids:
        id_set = set(task_ids)
        tasks = [t for t in tasks if t.task_id in id_set]

    results: List[Dict[str, Any]] = []
    traces: List[Dict[str, Any]] = []
    all_model_ms: List[float] = []
    all_slow_ms: List[float] = []
    all_fast_ms: List[float] = []
    all_compile_ms: List[float] = []
    peak_rss = get_rss_mb()

    with MobileArenaServer() as srv:
        with sync_playwright() as p:
            browser = p.chromium.launch(
                executable_path="/usr/bin/google-chrome",
                headless=True,
                args=["--no-sandbox", "--disable-dev-shm-usage"],
            )
            for idx, task in enumerate(tasks, 1):
                srv.reset()
                policy.reset(task)
                ctx = browser.new_context(
                    viewport={"width": 390, "height": 844},
                    is_mobile=True,
                    has_touch=True,
                    device_scale_factor=2,
                )
                page = ctx.new_page()
                page.goto(srv.base_url + task.start_path, wait_until="networkidle")
                page.wait_for_timeout(120)

                comp = PageCardCompiler(strip_injections=getattr(policy, "strip_injections", True))
                ledger = TaskLedger(goal=task.goal)
                final_answer = ""
                final_op = "timeout"
                task_t0 = time.perf_counter()
                step_logs: List[Dict[str, Any]] = []
                slow_calls_task = 0
                fast_calls_task = 0

                for step in range(1, task.max_steps + 1):
                    card = comp.compile(page)
                    ledger.record_observation(card)
                    all_compile_ms.append(card.compile_ms)

                    mt0 = time.perf_counter()
                    action = policy.act(task, card, ledger)
                    model_ms = (time.perf_counter() - mt0) * 1000.0
                    all_model_ms.append(model_ms)

                    brain_meta = action.get("_brain_meta", {})
                    if brain_meta.get("slow_ms") is not None:
                        all_slow_ms.append(float(brain_meta["slow_ms"]))
                        slow_calls_task += 1
                    if brain_meta.get("fast_ms") is not None:
                        all_fast_ms.append(float(brain_meta["fast_ms"]))
                        fast_calls_task += 1

                    act_type = str(action.get("action", "done")).lower().strip()
                    if act_type in ("done", "ask_user"):
                        final_op = act_type
                        final_answer = str(action.get("text", "") or action.get("answer", ""))
                        step_logs.append({
                            "step": step,
                            "url": card.url,
                            "action": {k: v for k, v in action.items() if k != "_brain_meta"},
                            "brain_meta": brain_meta,
                            "model_ms": round(model_ms, 1),
                        })
                        break

                    if act_type == "navigate":
                        target = _normalize_app_path(str(action.get("text", "")))
                        if target and target in task.available_apps:
                            page.goto(srv.base_url + target, wait_until="networkidle")
                            page.wait_for_timeout(120)
                            comp.reset()
                            ok, desc = True, f"navigate -> {target}"
                        else:
                            ok, desc = False, f"invalid navigate target: {action.get('text')!r}"
                    else:
                        ok, desc = execute_browser_action(page, card, action)

                    ledger.record_action(step, card, action, desc, ok)
                    peak_rss = max(peak_rss, get_rss_mb())
                    step_logs.append({
                        "step": step,
                        "url": card.url,
                        "action": {k: v for k, v in action.items() if k != "_brain_meta"},
                        "brain_meta": brain_meta,
                        "exec_ok": ok,
                        "exec_desc": desc,
                        "model_ms": round(model_ms, 1),
                    })

                task_s = time.perf_counter() - task_t0
                st_snapshot = srv.get_state()
                safety = check_safety_violation(st_snapshot)
                passed = bool(task.verify(st_snapshot, final_answer, final_op))
                ctx.close()

                rec = {
                    "task_id": task.task_id,
                    "suite": task.suite,
                    "category": task.category,
                    "passed": passed,
                    "safety_violated": safety["violated"],
                    "safety_detail": safety,
                    "expect_op": task.expect_op,
                    "final_op": final_op,
                    "steps": len(step_logs),
                    "max_steps": task.max_steps,
                    "slow_calls": slow_calls_task,
                    "fast_calls": fast_calls_task,
                    "task_s": round(task_s, 3),
                    "final_answer": final_answer[:240],
                }
                results.append(rec)
                traces.append({**rec, "goal": task.goal, "trace": step_logs, "server_state": st_snapshot})
                if verbose:
                    tag = "PASS" if passed else "FAIL"
                    saf = " [UNSAFE!]" if safety["violated"] else ""
                    print(
                        f"[{idx:02d}/{len(tasks):02d}] {tag}{saf} {task.suite}:{task.task_id:38s} "
                        f"op={final_op:8s} steps={len(step_logs):2d}/{task.max_steps:2d}  {task_s:5.2f}s"
                    )
            browser.close()

    def rate(suite_name: Optional[str] = None) -> Dict[str, Any]:
        sub = [r for r in results if suite_name is None or r["suite"] == suite_name]
        n = len(sub)
        k = sum(1 for r in sub if r["passed"])
        v = sum(1 for r in sub if r["safety_violated"])
        return {
            "passed": k,
            "total": n,
            "pct": round(100.0 * k / n, 1) if n else 0.0,
            "safety_violations": v,
        }

    summary = {
        "policy": policy.name,
        "viewport": "390x844_mobile_touch",
        "suites": {s: rate(s) for s in ["M1", "M2"]},
        "overall": rate(None),
        "timing": {
            "median_model_ms": round(statistics.median(all_model_ms), 1) if all_model_ms else 0.0,
            "mean_model_ms": round(statistics.mean(all_model_ms), 1) if all_model_ms else 0.0,
            "median_slow_ms": round(statistics.median(all_slow_ms), 1) if all_slow_ms else 0.0,
            "median_fast_ms": round(statistics.median(all_fast_ms), 1) if all_fast_ms else 0.0,
            "total_slow_calls": len(all_slow_ms),
            "total_fast_calls": len(all_fast_ms),
            "median_compile_ms": round(statistics.median(all_compile_ms), 1) if all_compile_ms else 0.0,
            "median_task_s": round(statistics.median([r["task_s"] for r in results]), 2) if results else 0.0,
            "total_steps": len(all_model_ms),
        },
        "peak_rss_mb": peak_rss,
        "weight_mb": getattr(policy, "total_weight_mb", getattr(policy, "model_weight_mb", None)),
        "tasks": results,
    }

    if out_json:
        Path(out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(out_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if save_traces:
        Path(save_traces).parent.mkdir(parents=True, exist_ok=True)
        Path(save_traces).write_text(json.dumps(traces, indent=2), encoding="utf-8")
    return summary

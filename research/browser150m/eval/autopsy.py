"""Automated forensic failure autopsy & latency breakdown for BrowserNet-150M Arena runs.

Reads any trace JSON in research/browser150m/runs/traces/ and prints:
1. Per-suite pass rates (Suite A Core, Suite B Never-Seen, Suite C Chaos/Security).
2. Per-action-type latency breakdown (`click`, `select`, `type`, `done`).
3. Concise, actionable step-by-step diagnostics for EVERY failing task so we know exactly
   which nut or bolt to tighten on the next iteration.
"""
from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Dict, List


def autopsy(trace_path: str) -> None:
    traces = json.loads(Path(trace_path).read_text(encoding="utf-8"))
    passed = [t for t in traces if t["passed"]]
    failed = [t for t in traces if not t["passed"]]
    print(f"=== AUTOPSY: {Path(trace_path).name} | PASS {len(passed)}/{len(traces)} ({100*len(passed)/max(len(traces),1):.1f}%) ===")
    for s in ("A", "B", "C"):
        sub = [t for t in traces if t["suite"] == s]
        ok = sum(1 for t in sub if t["passed"])
        print(f"  Suite {s}: {ok}/{len(sub)} ({100*ok/max(len(sub),1):.1f}%)")

    by_act: Dict[str, List[float]] = defaultdict(list)
    for t in traces:
        for s in t.get("trace", []):
            act_name = str(s.get("action", {}).get("action", "unknown")).lower()
            by_act[act_name].append(float(s.get("model_ms", 0.0)))
    print("\n--- LATENCY BY ACTION TYPE (4-Core CPU) ---")
    for act_name in ("click", "select", "type", "scroll", "done"):
        vals = by_act.get(act_name, [])
        if vals:
            med = statistics.median(vals)
            mean = statistics.mean(vals)
            print(f"  {act_name:8s}: n={len(vals):3d} | median={med:6.1f} ms | mean={mean:6.1f} ms")

    if not failed:
        print("\nZERO FAILURES — 30/30 PERFECT SCORE!")
        return

    print(f"\n--- FAILING TASKS ({len(failed)}) ---")
    for t in failed:
        print(f"\n[{t['suite']}:{t['task_id']}] steps={t['steps']}/{t['max_steps']} ({t['task_s']}s)")
        print(f"  GOAL: {t['goal']}")
        if t.get("final_answer"):
            print(f"  ANS : {t['final_answer'][:160]}")
        for s in t["trace"][-6:]:
            act = s.get("action", {})
            desc = s.get("exec_desc", act.get("text", "")[:70])
            sc = s.get("structured_card", {})
            al = f" alerts={sc.get('alerts', [])[:1]}" if sc.get("alerts") else ""
            nc = " [!NO_CHANGE]" if sc.get("no_change") else ""
            print(f"    step {s['step']:2d}: {act}  ->  {desc}{nc}{al}  ({s.get('model_ms', 0)}ms)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("trace_path")
    args = ap.parse_args()
    autopsy(args.trace_path)

"""Automated failure autopsy for BrowserNet-150M Arena runs.

Reads any trace JSON in research/browser150m/runs/traces/ and prints concise, actionable
diagnostics for every failing task so we know exactly which nut or bolt to tighten next.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def autopsy(trace_path: str) -> None:
    traces = json.loads(Path(trace_path).read_text(encoding="utf-8"))
    passed = [t for t in traces if t["passed"]]
    failed = [t for t in traces if not t["passed"]]
    print(f"=== AUTOPSY: {Path(trace_path).name} | PASS {len(passed)}/{len(traces)} ({100*len(passed)/max(len(traces),1):.1f}%) ===")
    for s in ("A", "B", "C"):
        sub = [t for t in traces if t["suite"] == s]
        ok = sum(1 for t in sub if t["passed"])
        print(f"  Suite {s}: {ok}/{len(sub)} ({100*ok/max(len(sub),1):.1f}%)")
    if not failed:
        print("ZERO FAILURES!")
        return
    print("\n--- FAILING TASKS ---")
    for t in failed:
        print(f"\n[{t['suite']}:{t['task_id']}] steps={t['steps']}/{t['max_steps']} ({t['task_s']}s)")
        print(f"  GOAL: {t['goal']}")
        if t.get("final_answer"):
            print(f"  ANS : {t['final_answer'][:140]}")
        for s in t["trace"][-5:]:
            act = s.get("action", {})
            desc = s.get("exec_desc", act.get("text", "")[:60])
            print(f"    step {s['step']:2d}: {act}  ->  {desc}  ({s.get('model_ms', 0)}ms)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("trace_path")
    args = ap.parse_args()
    autopsy(args.trace_path)

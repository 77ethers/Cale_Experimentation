"""Resumable per-task checkpoint runner for Path C `bb4_fast` evaluations.

Runs one task at a time through the exact canonical `eval_v3_all_suites` harness,
persisting every completed task immediately to `<out_dir>/.resumable/<run_key>/<task_id>.json`
and stopping cleanly before `--max-wall-s` so long CPU runs never lose progress or leave
orphan `bb4_cli` / Chrome processes. Once all requested tasks finish, merges them with
`merge_eval_shards` into the exact canonical `v4_eval_*.json` + `*_traces.json`.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import List

sys.path.insert(0, ".")
from research.browser150m.v3_engine.eval_v3_all_suites import (
    _get_suite_task_ids,
    evaluate_v4_suite,
    load_bb4_agent_for_cpu,
    merge_eval_shards,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="Resumable per-task BB4Fast suite evaluator")
    ap.add_argument("--suite", required=True, choices=["mobile20", "suite_m3", "suite_m4", "desktop30"])
    ap.add_argument("--bb4-model", required=True)
    ap.add_argument("--v4-preset", required=True, choices=["qwen3_06b", "qwen3_17b", "qwen3_4b", "qwen25_05b"])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--bb4-shortlist", action="store_true")
    ap.add_argument("--bb4-max-ctx", type=int, default=1536)
    ap.add_argument("--v4-max-think-tokens", type=int, default=80)
    ap.add_argument("--v4-max-action-tokens", type=int, default=128)
    ap.add_argument("--n-threads", type=int, default=4)
    ap.add_argument("--memory-pinning", action="store_true")
    ap.add_argument("--native-calc-only", action="store_true")
    ap.add_argument("--calc-helper", action="store_true")
    ap.add_argument("--task-ids", default="", help="Optional comma-separated subset of task IDs")
    ap.add_argument("--max-wall-s", type=float, default=440.0, help="Graceful stop budget before shell timeout")
    ap.add_argument("--out-dir", default="research/browser150m/out")
    args = ap.parse_args()

    mode_slug = "native_calc" if args.native_calc_only else ("plus_calc" if args.calc_helper else "pure_neural")
    if args.memory_pinning:
        mode_slug += "_mempin"

    st = Path(args.bb4_model).stem
    q_slug = (st.split("_")[-2] + "_" + st.split("_")[-1]) if "_" in st else "bb4"
    if args.bb4_shortlist:
        q_slug += "_sl"

    all_ids: List[str] = (
        [x.strip() for x in args.task_ids.split(",") if x.strip()]
        if args.task_ids.strip()
        else _get_suite_task_ids(args.suite)
    )
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_root / ".resumable" / f"{args.tag}_{args.suite}_{mode_slug}_{q_slug}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    def _task_json(tid: str) -> Path:
        return ckpt_dir / f"v4_eval_{args.tag}_{tid}_{args.suite}_{mode_slug}_{q_slug}.json"

    pending = [tid for tid in all_ids if not _task_json(tid).is_file()]
    print(f"=== Resumable BB4 [{args.suite}] {args.tag} ({mode_slug}/{q_slug}): done={len(all_ids)-len(pending)}/{len(all_ids)}, pending={len(pending)} ===", flush=True)

    t0 = time.perf_counter()
    if pending:
        agent, v4_info = load_bb4_agent_for_cpu(
            bb4_path=args.bb4_model,
            preset=args.v4_preset,
            max_think_tokens=args.v4_max_think_tokens,
            max_action_tokens=args.v4_max_action_tokens,
            max_ctx=args.bb4_max_ctx,
            n_threads=args.n_threads,
            use_shortlist=args.bb4_shortlist,
        )
        try:
            for idx, tid in enumerate(pending, 1):
                elapsed = time.perf_counter() - t0
                if idx > 1 and elapsed >= args.max_wall_s:
                    print(f"--- Graceful wall-budget pause at {elapsed:.1f}s ({len(pending)-idx+1} tasks left). Re-run exact command to resume! ---", flush=True)
                    return
                evaluate_v4_suite(
                    suite=args.suite,
                    agent=agent,
                    model_info=v4_info,
                    calc_helper=args.calc_helper,
                    native_calc_only=args.native_calc_only,
                    memory_pinning=args.memory_pinning,
                    n_threads=args.n_threads,
                    task_ids=[tid],
                    out_dir=str(ckpt_dir),
                    tag=f"{args.tag}_{tid}",
                )
        finally:
            agent.close()

    # Check if all tasks are complete and merge cleanly!
    missing = [tid for tid in all_ids if not _task_json(tid).is_file()]
    if missing:
        print(f"Remaining tasks ({len(missing)}): {missing}", flush=True)
        return

    sh_js = [str(_task_json(tid)) for tid in all_ids]
    sh_tr = [p.replace(".json", "_traces.json") for p in sh_js]
    out_j = str(out_root / f"v4_eval_{args.tag}_{args.suite}_{mode_slug}_{q_slug}.json")
    out_t = str(out_root / f"v4_eval_{args.tag}_{args.suite}_{mode_slug}_{q_slug}_traces.json")
    merged = merge_eval_shards(sh_js, sh_tr, out_j, out_t)
    # Fix clean policy name (strip task_id from first shard)
    merged["policy"] = f"BrowserBrainV4_{args.tag}_{mode_slug}_{q_slug}"
    Path(out_j).write_text(json.dumps(merged, indent=2), encoding="utf-8")
    ov = merged["overall"]
    bb4 = merged.get("bb4_fast_telemetry", {})
    print(
        f"COMPLETE MERGED [{args.suite} | {merged['policy']}]: {ov['passed']}/{ov['total']} ({ov['pct']}%) "
        f"| Unsafe={ov['safety_violations']} | HWM={bb4.get('engine_vm_hwm_mb', 0)}MB "
        f"| Dec={bb4.get('decode_tok_s', 0)}tok/s | PP={bb4.get('prefill_tok_s', 0)}tok/s "
        f"| Suites={merged['suites']} -> {out_j}",
        flush=True,
    )


if __name__ == "__main__":
    main()

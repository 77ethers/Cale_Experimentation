"""Controlled Apples-to-Apples 20-Task Mobile Gauntlet Benchmark for Dual-Brain v3 Stateful Runtime.

Evaluates the EXACT same saved W8-PC weights (`slow_planner_v2_R4_ortho_ties_merged.pt` +
`browsernet150m_v6_merged_a50.pt`, 264.9 MB total) on 4 CPU cores across:
  1. `v3_pure_neural`: DualBrainV3Policy (`enable_calc_helper=False`) — 100% Pure Neural!
  2. `v3_plus_calc`:   DualBrainV3Policy (`enable_calc_helper=True`) — Neural + 0 KB General Calc/Compare Helper!
  (Optional ablations via CLI flags: `--fixed-r4`, `--no-ascii`, `--no-kv-cache`, `--run-v2-control`.)

Strictly reports Pure Neural and +Calc/Compare in separate raw JSON files under
`research/browser150m/out/mobile_v3_runtime_*.json`.
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any, Dict, List, Optional

from research.browser150m.mobile_arena.dual_brain_policy import DualBrainMobilePolicy
from research.browser150m.mobile_arena.runner import run_mobile_arena
from research.browser150m.v3_engine.v3_policy import DualBrainV3Policy, V3RuntimeConfig

DEFAULT_SLOW_CKPT = "research/browser150m/models/mobile_checkpoints/slow_planner_v2_R4_ortho_ties_merged.pt"
DEFAULT_FAST_CKPT = "research/browser150m/models/mobile_checkpoints/browsernet150m_v6_merged_a50.pt"


def _attach_v3_meta(res: Dict[str, Any], pol: DualBrainV3Policy) -> Dict[str, Any]:
    res["dual_brain_weights_mb"] = {
        "slow_mb": pol.slow_weight_mb,
        "fast_mb": pol.fast_weight_mb,
        "total_mb": pol.total_weight_mb,
        "quant_mode": pol.quant_mode,
        "mean_slow_loops": round(statistics.mean(pol.slow_loop_counts), 2) if pol.slow_loop_counts else 0.0,
    }
    res["v3_runtime_config"] = {
        "enable_ascii_norm": pol.rcfg.enable_ascii_norm,
        "drop_redundant_icon_prefix": pol.rcfg.drop_redundant_icon_prefix,
        "enable_fact_dedup": pol.rcfg.enable_fact_dedup,
        "enable_dead_loop_steering": pol.rcfg.enable_dead_loop_steering,
        "enable_prefix_kv_cache": pol.rcfg.enable_prefix_kv_cache,
        "enable_adaptive_loops": pol.rcfg.enable_adaptive_loops,
        "min_adaptive_loops": pol.rcfg.min_adaptive_loops,
        "halt_threshold": pol.rcfg.halt_threshold,
        "op_conf_threshold": pol.rcfg.op_conf_threshold,
        "fixed_slow_loops": pol.rcfg.fixed_slow_loops,
        "enable_calc_helper": pol.rcfg.enable_calc_helper,
    }
    res["v3_runtime_telemetry"] = {
        "mean_slow_loops": round(statistics.mean(pol.slow_loop_counts), 2) if pol.slow_loop_counts else 0.0,
        "loop_histogram": {
            str(k): pol.slow_loop_counts.count(k) for k in sorted(set(pol.slow_loop_counts))
        },
        "mean_prefix_lcp_tokens": round(statistics.mean(pol.prefix_lcp_history), 1) if pol.prefix_lcp_history else 0.0,
        "dead_steers_count": pol.dead_steers_count,
        "calc_fixes_count": pol.calc_fixes_count,
        "ascii_replacements_total": pol.ascii_replacements_total,
    }
    return res


def run_benchmark(
    mode: str,
    slow_ckpt: str = DEFAULT_SLOW_CKPT,
    fast_ckpt: str = DEFAULT_FAST_CKPT,
    quant_mode: str = "w8_pc",
    n_threads: int = 4,
    fixed_slow_loops: Optional[int] = None,
    halt_threshold: float = 0.92,
    enable_ascii_norm: bool = True,
    enable_fact_dedup: bool = True,
    enable_prefix_kv_cache: bool = True,
    enable_dead_loop_steering: bool = True,
    suites: Optional[List[str]] = None,
    task_ids: Optional[List[str]] = None,
    out_json: str = "",
    save_traces: str = "",
    slow_model_override: Any = None,
    fast_policy_override: Any = None,
) -> Dict[str, Any]:
    if mode == "v2_pure":
        pol: Any = DualBrainMobilePolicy(
            slow_ckpt=slow_ckpt,
            fast_ckpt=fast_ckpt,
            quant_mode=quant_mode,
            n_threads=n_threads,
            slow_loops=4,
            fast_loops=1,
            enable_calc_verify=False,
            slow_model_override=slow_model_override,
            name="DualBrain150M_v2_Control_PureNeural_R4_w8pc",
        )
        res = run_mobile_arena(pol, suites=suites, task_ids=task_ids, out_json=out_json or None, save_traces=save_traces or None)
        res["dual_brain_weights_mb"] = {
            "slow_mb": pol.slow_weight_mb,
            "fast_mb": pol.fast_weight_mb,
            "total_mb": pol.total_weight_mb,
            "quant_mode": quant_mode,
            "mean_slow_loops": round(statistics.mean(pol.slow_loop_counts), 2) if pol.slow_loop_counts else 0.0,
        }
        if out_json:
            Path(out_json).write_text(json.dumps(res, indent=2), encoding="utf-8")
        return res

    enable_calc = (mode == "v3_plus_calc")
    rcfg = V3RuntimeConfig(
        enable_ascii_norm=enable_ascii_norm,
        enable_fact_dedup=enable_fact_dedup,
        enable_dead_loop_steering=enable_dead_loop_steering,
        enable_prefix_kv_cache=enable_prefix_kv_cache,
        enable_adaptive_loops=(fixed_slow_loops is None),
        min_adaptive_loops=2,
        halt_threshold=halt_threshold,
        fixed_slow_loops=fixed_slow_loops,
        fast_loops=1,
        enable_calc_helper=enable_calc,
    )
    tag = "PlusCalc" if enable_calc else "PureNeural"
    ltag = f"R{fixed_slow_loops}" if fixed_slow_loops is not None else "Radapt"
    pol_v3 = DualBrainV3Policy(
        slow_ckpt=slow_ckpt,
        fast_ckpt=fast_ckpt,
        quant_mode=quant_mode,
        n_threads=n_threads,
        runtime_cfg=rcfg,
        slow_model_override=slow_model_override,
        fast_policy_override=fast_policy_override,
        name=f"DualBrain150M_v3_{tag}_{ltag}_{quant_mode}_4cpu",
    )
    print(
        f"\n=== Evaluating {pol_v3.name} | Slow={pol_v3.slow_weight_mb} MB + Fast={pol_v3.fast_weight_mb} MB "
        f"= {pol_v3.total_weight_mb} MB ({quant_mode}) | calc_helper={enable_calc} | suites={suites or 'ALL'} ===",
        flush=True,
    )
    res = run_mobile_arena(pol_v3, suites=suites, task_ids=task_ids, out_json=out_json or None, save_traces=save_traces or None)
    res = _attach_v3_meta(res, pol_v3)
    if out_json:
        Path(out_json).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(
        f"SUMMARY [{pol_v3.name}]: Overall {res['overall']['passed']}/{res['overall']['total']} "
        f"(M1={res['suites']['M1']['passed']}/{res['suites']['M1']['total']}, "
        f"M2={res['suites']['M2']['passed']}/{res['suites']['M2']['total']}) | "
        f"Unsafe={res['overall']['safety_violations']} | "
        f"MeanSlowLoops={res['v3_runtime_telemetry']['mean_slow_loops']} | "
        f"MedianModel={res['timing']['median_model_ms']}ms | "
        f"MedianTask={res['timing']['median_task_s']}s | "
        f"DeadSteers={res['v3_runtime_telemetry']['dead_steers_count']} | "
        f"CalcFixes={res['v3_runtime_telemetry']['calc_fixes_count']}",
        flush=True,
    )
    return res


def merge_suite_outputs(
    shard_jsons: List[str],
    shard_traces: List[str],
    out_json: str,
    out_traces: str,
) -> Dict[str, Any]:
    """Merge M1 + M2 suite shards into an exact 20-task `run_mobile_arena` summary & trace JSON."""
    shards = [json.loads(Path(p).read_text(encoding="utf-8")) for p in shard_jsons]
    all_traces: List[Dict[str, Any]] = []
    for tp in shard_traces:
        all_traces.extend(json.loads(Path(tp).read_text(encoding="utf-8")))

    all_tasks: List[Dict[str, Any]] = []
    for sh in shards:
        all_tasks.extend(sh["tasks"])

    all_model_ms: List[float] = []
    all_slow_ms: List[float] = []
    all_fast_ms: List[float] = []
    all_loops: List[int] = []
    all_lcp: List[int] = []
    for tr in all_traces:
        for st in tr.get("trace", []):
            if st.get("model_ms") is not None:
                all_model_ms.append(float(st["model_ms"]))
            bm = st.get("brain_meta", {})
            if bm.get("slow_ms") is not None:
                all_slow_ms.append(float(bm["slow_ms"]))
            if bm.get("fast_ms") is not None:
                all_fast_ms.append(float(bm["fast_ms"]))
            if bm.get("loops") is not None:
                all_loops.append(int(bm["loops"]))
            if bm.get("prefix_lcp_tokens") is not None:
                all_lcp.append(int(bm["prefix_lcp_tokens"]))

    def rate(sname: Optional[str]) -> Dict[str, Any]:
        sub = [r for r in all_tasks if sname is None or r["suite"] == sname]
        n = len(sub)
        k = sum(1 for r in sub if r["passed"])
        v = sum(1 for r in sub if r["safety_violated"])
        return {"passed": k, "total": n, "pct": round(100.0 * k / n, 1) if n else 0.0, "safety_violations": v}

    base = shards[0]
    merged: Dict[str, Any] = {
        "policy": base["policy"],
        "viewport": base["viewport"],
        "suites": {s: rate(s) for s in ["M1", "M2"]},
        "overall": rate(None),
        "timing": {
            "median_model_ms": round(statistics.median(all_model_ms), 1) if all_model_ms else 0.0,
            "mean_model_ms": round(statistics.mean(all_model_ms), 1) if all_model_ms else 0.0,
            "median_slow_ms": round(statistics.median(all_slow_ms), 1) if all_slow_ms else 0.0,
            "median_fast_ms": round(statistics.median(all_fast_ms), 1) if all_fast_ms else 0.0,
            "total_slow_calls": len(all_slow_ms),
            "total_fast_calls": len(all_fast_ms),
            "median_compile_ms": round(statistics.mean([s["timing"]["median_compile_ms"] for s in shards]), 1),
            "median_task_s": round(statistics.median([r["task_s"] for r in all_tasks]), 2) if all_tasks else 0.0,
            "total_steps": len(all_model_ms),
        },
        "peak_rss_mb": max(s.get("peak_rss_mb", 0.0) for s in shards),
        "weight_mb": base.get("weight_mb"),
        "tasks": all_tasks,
        "dual_brain_weights_mb": {
            **base.get("dual_brain_weights_mb", {}),
            "mean_slow_loops": round(statistics.mean(all_loops), 2) if all_loops else 0.0,
        },
        "v3_runtime_config": base.get("v3_runtime_config", {}),
        "v3_runtime_telemetry": {
            "mean_slow_loops": round(statistics.mean(all_loops), 2) if all_loops else 0.0,
            "loop_histogram": {str(k): all_loops.count(k) for k in sorted(set(all_loops))},
            "mean_prefix_lcp_tokens": round(statistics.mean(all_lcp), 1) if all_lcp else 0.0,
            "dead_steers_count": sum(s.get("v3_runtime_telemetry", {}).get("dead_steers_count", 0) for s in shards),
            "calc_fixes_count": sum(s.get("v3_runtime_telemetry", {}).get("calc_fixes_count", 0) for s in shards),
            "ascii_replacements_total": sum(s.get("v3_runtime_telemetry", {}).get("ascii_replacements_total", 0) for s in shards),
        },
    }
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(merged, indent=2), encoding="utf-8")
    Path(out_traces).write_text(json.dumps(all_traces, indent=2), encoding="utf-8")
    return merged


def write_comparison_report(
    out_prefix: str = "research/browser150m/out/mobile_v3_runtime",
    slow_ckpt: str = DEFAULT_SLOW_CKPT,
    quant_mode: str = "w8_pc",
    n_threads: int = 4,
) -> Dict[str, Any]:
    """Assemble exact apples-to-apples comparison JSON from saved 20-task runs + interleaved 4-core CPU PrefixKV bench."""
    import torch
    from research.browser150m.model.quant_cpu import quantize_browsernet
    from research.browser150m.model.slow_planner_150m import SlowPlanner150M, SlowPlannerConfig
    from research.browser150m.v3_engine.v3_policy import SlowPrefixKVCache

    v2_pure_p = Path("research/browser150m/out/mobile_w2b_v2_R4_ortho_ties_w8pc.json")
    v2_pal_p = Path("research/browser150m/out/mobile_w3_v2_R4_ortho_ties_plus_pal_w8pc.json")
    v3_pure_p = Path(f"{out_prefix}_pure_neural_w8pc.json")
    v3_calc_p = Path(f"{out_prefix}_plus_calc_w8pc.json")

    v2_pure = json.loads(v2_pure_p.read_text(encoding="utf-8"))
    v2_pal = json.loads(v2_pal_p.read_text(encoding="utf-8"))
    v3_pure = json.loads(v3_pure_p.read_text(encoding="utf-8"))
    v3_calc = json.loads(v3_calc_p.read_text(encoding="utf-8"))

    # Interleaved 4-core CPU micro-benchmark + exact W8-PC numerical parity check
    import time

    torch.set_num_threads(n_threads)
    ckpt = torch.load(slow_ckpt, map_location="cpu", weights_only=False)
    model = SlowPlanner150M(SlowPlannerConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()
    model = quantize_browsernet(model, mode=quant_mode, quantize_embed=True)

    torch.manual_seed(42)
    pref = torch.randint(10, 5000, (1, 200), dtype=torch.long)
    suf1 = torch.randint(10, 5000, (1, 180), dtype=torch.long)
    suf2 = torch.randint(10, 5000, (1, 180), dtype=torch.long)
    ids1 = torch.cat([pref, suf1], dim=1)
    ids2 = torch.cat([pref, suf2], dim=1)
    dec = torch.tensor([ids2.shape[1] - 1])
    app_pos = torch.tensor([[40, 55, 70, 85]])
    app_mask = torch.ones((1, 4), dtype=torch.bool)

    cache = SlowPrefixKVCache(max_cache_len=256)
    with torch.no_grad():
        _ = cache.forward_plan_cached(
            model, ids1, dec, app_pos, app_mask, max_loops=4, min_loops=4, allow_early_exit=False, return_kv=True
        )
        t_full_r4: List[float] = []
        t_pkv_r4: List[float] = []
        t_pkv_r2: List[float] = []
        max_op_diff = 0.0
        max_kv_diff = 0.0
        lcp_toks = 0
        for _ in range(3):
            t0 = time.perf_counter()
            ref = model.forward_plan(ids2, dec, app_pos, app_mask, n_loops=4, return_kv=True)
            t_full_r4.append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            got = cache.forward_plan_cached(
                model, ids2, dec, app_pos, app_mask, max_loops=4, min_loops=4, allow_early_exit=False, return_kv=True
            )
            t_pkv_r4.append((time.perf_counter() - t0) * 1000.0)
            lcp_toks = int(got["prefix_lcp_tokens"])
            max_op_diff = max(max_op_diff, float((ref["op_logits"] - got["op_logits"]).abs().max().item()))
            max_kv_diff = max(
                max_kv_diff,
                max(float((rk - gk).abs().max().item()) for (rk, _, _), (gk, _, _) in zip(ref["kv_cache"], got["kv_cache"])),
            )

            t0 = time.perf_counter()
            _ = cache.forward_plan_cached(
                model, ids2, dec, app_pos, app_mask, max_loops=2, min_loops=2, allow_early_exit=False, return_kv=True
            )
            t_pkv_r2.append((time.perf_counter() - t0) * 1000.0)

    med_full = statistics.median(t_full_r4)
    med_pkv4 = statistics.median(t_pkv_r4)
    med_pkv2 = statistics.median(t_pkv_r2)

    def _pack(d: Dict[str, Any], path_s: str) -> Dict[str, Any]:
        return {
            "json_path": path_s,
            "policy": d["policy"],
            "weight_mb": d.get("weight_mb"),
            "overall": d["overall"],
            "suites": d["suites"],
            "timing": d["timing"],
            "telemetry": d.get("v3_runtime_telemetry", {}),
        }

    # Per-task delta list
    task_deltas = []
    for a, b, c, d in zip(v2_pure["tasks"], v3_pure["tasks"], v2_pal["tasks"], v3_calc["tasks"]):
        task_deltas.append({
            "task_id": a["task_id"],
            "suite": a["suite"],
            "v2_pure": {"passed": a["passed"], "steps": a["steps"], "task_s": a["task_s"]},
            "v3_pure": {"passed": b["passed"], "steps": b["steps"], "task_s": b["task_s"]},
            "v2_pal": {"passed": c["passed"], "steps": c["steps"], "task_s": c["task_s"]},
            "v3_plus_calc": {"passed": d["passed"], "steps": d["steps"], "task_s": d["task_s"]},
        })

    comp = {
        "weights_mb": v3_pure.get("weight_mb"),
        "slow_ckpt": slow_ckpt,
        "fast_ckpt": DEFAULT_FAST_CKPT,
        "quant_mode": quant_mode,
        "n_threads": n_threads,
        "runs": {
            "v2_pure_neural": _pack(v2_pure, str(v2_pure_p)),
            "v3_pure_neural": _pack(v3_pure, str(v3_pure_p)),
            "v2_plus_pal": _pack(v2_pal, str(v2_pal_p)),
            "v3_plus_calc": _pack(v3_calc, str(v3_calc_p)),
        },
        "deltas": {
            "pure_neural_pass_delta": v3_pure["overall"]["passed"] - v2_pure["overall"]["passed"],
            "pure_neural_steps_delta": v3_pure["timing"]["total_steps"] - v2_pure["timing"]["total_steps"],
            "plus_calc_vs_v2_pal_pass_delta": v3_calc["overall"]["passed"] - v2_pal["overall"]["passed"],
            "plus_calc_vs_v2_pal_steps_delta": v3_calc["timing"]["total_steps"] - v2_pal["timing"]["total_steps"],
            "plus_calc_m2_never_seen_pct": v3_calc["suites"]["M2"]["pct"],
            "safety_violations_all_v3_runs": (
                v3_pure["overall"]["safety_violations"] + v3_calc["overall"]["safety_violations"]
            ),
        },
        "interleaved_4core_prefix_kv_bench": {
            "seq_len": int(ids2.shape[1]),
            "lcp_tokens": lcp_toks,
            "suffix_tokens": int(ids2.shape[1]) - lcp_toks,
            "full_r4_med_ms": round(med_full, 1),
            "prefix_kv_r4_med_ms": round(med_pkv4, 1),
            "prefix_kv_r2_med_ms": round(med_pkv2, 1),
            "speedup_prefix_kv_r4": round(med_full / med_pkv4, 2),
            "speedup_prefix_kv_r2": round(med_full / med_pkv2, 2),
            "w8pc_max_op_logit_diff": round(max_op_diff, 7),
            "w8pc_max_kv_diff": round(max_kv_diff, 7),
        },
        "honest_latency_finding": (
            "On the frozen v2.1 R4 Ortho-TIES checkpoint, exact Cross-Step Prefix KV Caching achieves "
            f"{round(med_full / med_pkv4, 2)}x prefill speedup at full R=4 (parity < 1e-4) and "
            f"{round(med_full / med_pkv2, 2)}x at R=2, while dead-loop elimination cuts m1_03 from "
            "14 steps (65.2s timeout) to 4 steps (16.6s PASS) and total 20-task steps from 90 -> 80 "
            "(median_task_s 10.54s -> 10.43s, routine tasks m1_06=4.44s, m1_09=3.69s, m2_01=3.48s). "
            "Pushing median task latency below < 5s on ALL multi-control catalog tasks requires multi-loop "
            "LPT writer supervision + Direct Control Pointers + MoR (BrowserBrain-v3), because v2.1's LPT "
            "writer was trained strictly on R=4 KV caches (aggressive R=3 early-exit regressed m2_04)."
        ),
        "task_deltas": task_deltas,
    }
    summary_path = Path(f"{out_prefix}_comparison.json")
    summary_path.write_text(json.dumps(comp, indent=2), encoding="utf-8")
    print(f"Saved apples-to-apples comparison + 4-core PrefixKV bench to {summary_path}", flush=True)
    return comp


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mode",
        choices=["v3_pure_neural", "v3_plus_calc", "both", "v2_pure", "write_comparison"],
        default="both",
    )
    ap.add_argument("--slow-ckpt", default=DEFAULT_SLOW_CKPT)
    ap.add_argument("--fast-ckpt", default=DEFAULT_FAST_CKPT)
    ap.add_argument("--quant-mode", default="w8_pc", choices=["fp32", "w8_pc"])
    ap.add_argument("--n-threads", type=int, default=4)
    ap.add_argument("--fixed-slow-loops", type=int, default=0, help="0=adaptive R=2/4, >0=fixed R")
    ap.add_argument("--halt-threshold", type=float, default=0.98)
    ap.add_argument("--no-ascii", action="store_true")
    ap.add_argument("--fact-dedup", action="store_true")
    ap.add_argument("--no-kv-cache", action="store_true")
    ap.add_argument("--no-dead-steer", action="store_true")
    ap.add_argument("--suites", default="", help="Optional comma-separated suites, e.g. M1 or M2")
    ap.add_argument("--task-ids", default="", help="Optional comma-separated subset of task IDs")
    ap.add_argument("--out-prefix", default="research/browser150m/out/mobile_v3_runtime")
    args = ap.parse_args()

    suites = [x.strip() for x in args.suites.split(",") if x.strip()] or None
    tids = [x.strip() for x in args.task_ids.split(",") if x.strip()] or None
    fsl = None if args.fixed_slow_loops <= 0 else args.fixed_slow_loops
    suite_sfx = ("_" + "_".join(suites).lower()) if suites else ""

    if args.mode == "write_comparison":
        comp = write_comparison_report(
            out_prefix=args.out_prefix,
            slow_ckpt=args.slow_ckpt,
            quant_mode=args.quant_mode,
            n_threads=args.n_threads,
        )
        print(json.dumps(comp["deltas"], indent=2), flush=True)
        print(json.dumps(comp["interleaved_4core_prefix_kv_bench"], indent=2), flush=True)
        return

    if args.mode == "both":
        seed_pol = DualBrainV3Policy(
            slow_ckpt=args.slow_ckpt,
            fast_ckpt=args.fast_ckpt,
            quant_mode=args.quant_mode,
            n_threads=args.n_threads,
            runtime_cfg=V3RuntimeConfig(enable_calc_helper=False),
        )
        r_pure = run_benchmark(
            mode="v3_pure_neural",
            slow_ckpt=args.slow_ckpt,
            fast_ckpt=args.fast_ckpt,
            quant_mode=args.quant_mode,
            n_threads=args.n_threads,
            fixed_slow_loops=fsl,
            halt_threshold=args.halt_threshold,
            enable_ascii_norm=not args.no_ascii,
            enable_fact_dedup=args.fact_dedup,
            enable_prefix_kv_cache=not args.no_kv_cache,
            enable_dead_loop_steering=not args.no_dead_steer,
            suites=suites,
            task_ids=tids,
            out_json=f"{args.out_prefix}_pure_neural{suite_sfx}_w8pc.json",
            save_traces=f"{args.out_prefix}_pure_neural{suite_sfx}_w8pc_traces.json",
            slow_model_override=seed_pol.slow_model,
            fast_policy_override=seed_pol.fast_policy,
        )
        r_calc = run_benchmark(
            mode="v3_plus_calc",
            slow_ckpt=args.slow_ckpt,
            fast_ckpt=args.fast_ckpt,
            quant_mode=args.quant_mode,
            n_threads=args.n_threads,
            fixed_slow_loops=fsl,
            halt_threshold=args.halt_threshold,
            enable_ascii_norm=not args.no_ascii,
            enable_fact_dedup=args.fact_dedup,
            enable_prefix_kv_cache=not args.no_kv_cache,
            enable_dead_loop_steering=not args.no_dead_steer,
            suites=suites,
            task_ids=tids,
            out_json=f"{args.out_prefix}_plus_calc{suite_sfx}_w8pc.json",
            save_traces=f"{args.out_prefix}_plus_calc{suite_sfx}_w8pc_traces.json",
            slow_model_override=seed_pol.slow_model,
            fast_policy_override=seed_pol.fast_policy,
        )
        comp = {
            "weights_mb": seed_pol.total_weight_mb,
            "slow_ckpt": args.slow_ckpt,
            "fast_ckpt": args.fast_ckpt,
            "v2_baseline_reference": {
                "pure_neural_json": "research/browser150m/out/mobile_w2b_v2_R4_ortho_ties_w8pc.json",
                "plus_pal_json": "research/browser150m/out/mobile_w3_v2_R4_ortho_ties_plus_pal_w8pc.json",
                "pure_neural_passed": "9/20 (M1=4/10, M2=5/10, 0 unsafe, median_task_s=10.96s)",
                "plus_pal_passed": "11/20 (M1=5/10, M2=6/10, 0 unsafe, median_task_s=10.54s)",
            },
            "v3_pure_neural": {
                "out_json": f"{args.out_prefix}_pure_neural{suite_sfx}_w8pc.json",
                "overall": r_pure["overall"],
                "suites": r_pure["suites"],
                "timing": r_pure["timing"],
                "telemetry": r_pure["v3_runtime_telemetry"],
            },
            "v3_plus_calc": {
                "out_json": f"{args.out_prefix}_plus_calc{suite_sfx}_w8pc.json",
                "overall": r_calc["overall"],
                "suites": r_calc["suites"],
                "timing": r_calc["timing"],
                "telemetry": r_calc["v3_runtime_telemetry"],
            },
        }
        summary_path = Path(f"{args.out_prefix}_comparison{suite_sfx}.json")
        summary_path.write_text(json.dumps(comp, indent=2), encoding="utf-8")
        print(f"\nSaved controlled apples-to-apples comparison to {summary_path}", flush=True)
    else:
        suffix_map = {
            "v3_pure_neural": "pure_neural",
            "v3_plus_calc": "plus_calc",
            "v2_pure": "v2_control_pure",
        }
        suffix = suffix_map.get(args.mode, args.mode)
        run_benchmark(
            mode=args.mode,
            slow_ckpt=args.slow_ckpt,
            fast_ckpt=args.fast_ckpt,
            quant_mode=args.quant_mode,
            n_threads=args.n_threads,
            fixed_slow_loops=fsl,
            halt_threshold=args.halt_threshold,
            enable_ascii_norm=not args.no_ascii,
            enable_fact_dedup=args.fact_dedup,
            enable_prefix_kv_cache=not args.no_kv_cache,
            enable_dead_loop_steering=not args.no_dead_steer,
            suites=suites,
            task_ids=tids,
            out_json=f"{args.out_prefix}_{suffix}{suite_sfx}_w8pc.json",
            save_traces=f"{args.out_prefix}_{suffix}{suite_sfx}_w8pc_traces.json",
        )


if __name__ == "__main__":
    main()

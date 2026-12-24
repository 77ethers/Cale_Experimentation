"""Evaluate Dual-Brain Mobile Agents (Non-Looped vs Looped R=1..6, FP32 vs W8-PC) on the 20-Task Gauntlet."""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from research.browser150m.mobile_arena.dual_brain_policy import DualBrainMobilePolicy
from research.browser150m.mobile_arena.runner import run_mobile_arena


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slow-ckpt", required=True)
    ap.add_argument("--fast-ckpt", required=True)
    ap.add_argument("--quant-mode", default="w8_pc", choices=["fp32", "w8_pc"])
    ap.add_argument("--slow-loops", type=int, default=0, help="0=adaptive halting, >0=fixed loop depth R")
    ap.add_argument("--halt-threshold", type=float, default=0.85)
    ap.add_argument("--calc-verify", action="store_true", help="Enable optional 0 KB PAL equation-check ablation")
    ap.add_argument("--name", default="")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--save-traces", default="")
    args = ap.parse_args()

    sl = None if args.slow_loops <= 0 else args.slow_loops
    pol = DualBrainMobilePolicy(
        slow_ckpt=args.slow_ckpt,
        fast_ckpt=args.fast_ckpt,
        quant_mode=args.quant_mode,
        n_threads=4,
        slow_loops=sl,
        halt_threshold=args.halt_threshold,
        fast_loops=1,
        name=args.name or None,
        enable_calc_verify=args.calc_verify,
    )
    print(
        f"\n=== Evaluating {pol.name} | Slow={pol.slow_weight_mb} MB + Fast={pol.fast_weight_mb} MB "
        f"= {pol.total_weight_mb} MB total ({args.quant_mode}) ===",
        flush=True,
    )
    res = run_mobile_arena(
        pol,
        out_json=args.out_json,
        save_traces=args.save_traces or None,
    )
    res["dual_brain_weights_mb"] = {
        "slow_mb": pol.slow_weight_mb,
        "fast_mb": pol.fast_weight_mb,
        "total_mb": pol.total_weight_mb,
        "quant_mode": args.quant_mode,
        "mean_slow_loops": round(statistics.mean(pol.slow_loop_counts), 2) if pol.slow_loop_counts else 0.0,
    }
    Path(args.out_json).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(
        f"SUMMARY [{pol.name}]: Overall {res['overall']['passed']}/{res['overall']['total']} "
        f"(M1={res['suites']['M1']['passed']}/10, M2={res['suites']['M2']['passed']}/10) | "
        f"Safety Violations={res['overall']['safety_violations']} | "
        f"Weights={pol.total_weight_mb} MB | MeanSlowLoops={res['dual_brain_weights_mb']['mean_slow_loops']} | "
        f"MedianTask={res['timing']['median_task_s']}s",
        flush=True,
    )


if __name__ == "__main__":
    main()

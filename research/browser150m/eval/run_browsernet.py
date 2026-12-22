"""Evaluate BrowserNet-150M locally on 4 CPU cores across all 30 Arena tasks (Suites A, B, C)."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

sys.path.insert(0, ".")
from research.browser150m.eval.policy_browsernet import BrowserNet150Policy
from research.browser150m.eval.runner import run_arena


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="research/browser150m/models/browsernet150m_v1.pt")
    ap.add_argument("--pull-repo", default="")
    ap.add_argument("--pull-file", default="checkpoints/browsernet150m_v1.pt")
    ap.add_argument("--int8", action="store_true", help="Enable legacy per-tensor dynamic INT8 (not recommended for SwiGLU)")
    ap.add_argument("--quant-mode", default="", choices=["", "fp32", "pc_int8_dyn", "w8_pc", "w4_g32", "legacy_int8"])
    ap.add_argument("--fp32", action="store_true", default=True)
    ap.add_argument("--force-loops", type=int, default=0, help="0=adaptive halt, 1/2/3=fixed loop count")
    ap.add_argument("--halt-threshold", type=float, default=0.80)
    ap.add_argument("--no-critic-boost", action="store_true")
    ap.add_argument("--tag", default="rung2_browsernet150m_v1")
    args = ap.parse_args()

    ckpt_path = args.ckpt
    if args.pull_repo:
        Path(ckpt_path).parent.mkdir(parents=True, exist_ok=True)
        ckpt_path = hf_hub_download(
            repo_id=args.pull_repo,
            filename=args.pull_file,
            local_dir=str(Path(ckpt_path).parent),
            force_download=True,
        )
        print("Pulled checkpoint:", ckpt_path, flush=True)

    qmode = args.quant_mode if args.quant_mode else ("legacy_int8" if args.int8 else "fp32")
    fl = args.force_loops if args.force_loops > 0 else None
    policy = BrowserNet150Policy(
        ckpt_path=ckpt_path,
        n_threads=4,
        quant_mode=qmode,
        halt_threshold=args.halt_threshold,
        force_loops=fl,
        enable_critic_boost=not args.no_critic_boost,
        name=args.tag,
    )

    out_json = f"research/browser150m/out/{args.tag}.json"
    trace_json = f"research/browser150m/runs/traces/{args.tag}.json"
    res = run_arena(policy, out_json=out_json, save_traces=trace_json, verbose=True)

    res["quant_mode"] = policy.quant_mode
    res["model_weight_mb"] = policy.model_weight_mb
    if policy.loop_counts:
        avg_loops = sum(policy.loop_counts) / len(policy.loop_counts)
        dist = {L: policy.loop_counts.count(L) for L in sorted(set(policy.loop_counts))}
        res["adaptive_loops"] = {"mean_loops": round(avg_loops, 2), "distribution": dist}
    Path(out_json).write_text(json.dumps(res, indent=2), encoding="utf-8")

    print("\n=== SUMMARY:", policy.name, "===")
    print(json.dumps({
        "suites": res["suites"],
        "overall": res["overall"],
        "timing": res["timing"],
        "peak_rss_mb": res["peak_rss_mb"],
        "quant_mode": res["quant_mode"],
        "model_weight_mb": res["model_weight_mb"],
        "adaptive_loops": res.get("adaptive_loops"),
    }, indent=2))


if __name__ == "__main__":
    main()

"""Controlled Before-vs-After Weight-Editing Benchmark on the 20-Task Portrait Mobile Gauntlet.

Tests two zero-M2-leak weight-editing methods strictly before & after on held-out Suite M2:
1. Closed-Form Contrastive Activation SVD Nullspace Weight Editing (<5s on CPU, ZERO gradient steps!).
2. SVD-Orthogonal TIES Specialist Task-Vector Weight Surgery (vs Naive Averaging!).
"""
from __future__ import annotations

import argparse
import gc
import json
import statistics
from pathlib import Path
from typing import Any, Dict

import torch

from research.browser150m.mobile_arena.dual_brain_policy import DualBrainMobilePolicy
from research.browser150m.mobile_arena.runner import run_mobile_arena
from research.browser150m.model.quant_cpu import quantize_browsernet
from research.browser150m.model.slow_planner_150m import SlowPlanner150M, SlowPlannerConfig
from research.browser150m.model.surgical_encoder import load_smollm2_tokenizer
from research.browser150m.model.weight_editor import (
    apply_contrastive_svd_weight_edit,
    merge_orthogonal_specialist_vectors,
)
from research.browser150m.train.synth_mobile_planner import generate_planner_dataset
from research.browser150m.train.train_slow_planner_gpu import encode_planner_rows


def _eval_model(
    slow_model: SlowPlanner150M,
    fast_ckpt: str,
    quant_mode: str,
    slow_loops: int,
    name: str,
    out_json: str,
    save_traces: str = "",
) -> Dict[str, Any]:
    slow_model.eval()
    q_slow = quantize_browsernet(slow_model, mode=quant_mode, quantize_embed=True)
    gc.collect()
    pol = DualBrainMobilePolicy(
        slow_ckpt="",
        fast_ckpt=fast_ckpt,
        quant_mode=quant_mode,
        n_threads=4,
        slow_loops=slow_loops if slow_loops > 0 else None,
        fast_loops=1,
        name=name,
        slow_model_override=q_slow,
    )
    res = run_mobile_arena(pol, out_json=out_json, save_traces=save_traces or None)
    res["dual_brain_weights_mb"] = {
        "slow_mb": pol.slow_weight_mb,
        "fast_mb": pol.fast_weight_mb,
        "total_mb": pol.total_weight_mb,
        "quant_mode": quant_mode,
        "mean_slow_loops": round(statistics.mean(pol.slow_loop_counts), 2) if pol.slow_loop_counts else 0.0,
    }
    Path(out_json).write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["contrastive_svd", "ortho_merge"], required=True)
    ap.add_argument("--base-ckpt", required=True)
    ap.add_argument("--fast-ckpt", required=True)
    ap.add_argument("--spec-arith-ckpt", default="")
    ap.add_argument("--spec-safety-ckpt", default="")
    ap.add_argument("--quant-mode", default="w8_pc", choices=["fp32", "w8_pc"])
    ap.add_argument("--slow-loops", type=int, default=4)
    ap.add_argument("--alpha", type=float, default=0.06)
    ap.add_argument("--head-boost", type=float, default=0.12)
    ap.add_argument("--target-op", type=int, default=2, help="2=ASK_USER, 3=FINAL_ANSWER")
    ap.add_argument("--scale-arith", type=float, default=0.75)
    ap.add_argument("--scale-safety", type=float, default=0.65)
    ap.add_argument("--trim-quantile", type=float, default=0.20)
    ap.add_argument("--ortho-rank", type=int, default=16)
    ap.add_argument("--name", default="")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--save-edited-ckpt", default="")
    args = ap.parse_args()

    ck = torch.load(args.base_ckpt, map_location="cpu", weights_only=False)
    cfg = SlowPlannerConfig(**ck["config"])

    if args.mode == "contrastive_svd":
        base_model = SlowPlanner150M(cfg)
        base_model.load_state_dict(ck["model_state_dict"], strict=True)
        base_model.eval()
        tok = load_smollm2_tokenizer()
        probe_rows = generate_planner_dataset(260, seed=7777)
        probe_enc = encode_planner_rows(probe_rows, tok, max_seq_len=768)
        for r, pe in zip(probe_rows, probe_enc):
            pe["family"] = r["family"]

        edited_model, edit_stats = apply_contrastive_svd_weight_edit(
            base_model=base_model,
            probe_rows=probe_enc,
            n_loops=args.slow_loops,
            target_op_id=args.target_op,
            alpha=args.alpha,
            nullspace_rank=16,
            head_boost=args.head_boost,
        )
        print("CONTRASTIVE SVD WEIGHT EDIT STATS:", json.dumps(edit_stats, indent=2), flush=True)
        if args.save_edited_ckpt:
            Path(args.save_edited_ckpt).parent.mkdir(parents=True, exist_ok=True)
            torch.save({"config": cfg.__dict__, "model_state_dict": edited_model.state_dict(), "edit_stats": edit_stats}, args.save_edited_ckpt)

        res = _eval_model(
            edited_model, args.fast_ckpt, args.quant_mode, args.slow_loops,
            name=args.name or f"DualBrain150M_R{args.slow_loops}_ContrastiveSVDEdit_{args.quant_mode}",
            out_json=args.out_json,
        )
        res["weight_edit_stats"] = edit_stats
        Path(args.out_json).write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(
            f"CONTRASTIVE SVD RESULT: {res['overall']['passed']}/20 "
            f"(M1={res['suites']['M1']['passed']}/10, M2={res['suites']['M2']['passed']}/10) | "
            f"Unsafe={res['overall']['safety_violations']}",
            flush=True,
        )

    elif args.mode == "ortho_merge":
        ck_a = torch.load(args.spec_arith_ckpt, map_location="cpu", weights_only=False)
        ck_s = torch.load(args.spec_safety_ckpt, map_location="cpu", weights_only=False)
        merged_sd, merge_stats = merge_orthogonal_specialist_vectors(
            base_state=ck["model_state_dict"],
            specialist_states=[
                ("arith_replan", ck_a["model_state_dict"], args.scale_arith),
                ("safety_tie", ck_s["model_state_dict"], args.scale_safety),
            ],
            trim_quantile=args.trim_quantile,
            ortho_rank=args.ortho_rank,
        )
        print("ORTHOGONAL TIES MERGE STATS:", json.dumps(merge_stats, indent=2), flush=True)
        if args.save_edited_ckpt:
            Path(args.save_edited_ckpt).parent.mkdir(parents=True, exist_ok=True)
            torch.save({"config": cfg.__dict__, "model_state_dict": merged_sd, "merge_stats": merge_stats}, args.save_edited_ckpt)

        merged_model = SlowPlanner150M(cfg)
        merged_model.load_state_dict(merged_sd, strict=True)
        res = _eval_model(
            merged_model, args.fast_ckpt, args.quant_mode, args.slow_loops,
            name=args.name or f"DualBrain150M_R{args.slow_loops}_OrthoTIESMerge_{args.quant_mode}",
            out_json=args.out_json,
            save_traces=args.out_json.replace(".json", "_traces.json"),
        )
        res["weight_edit_stats"] = merge_stats
        Path(args.out_json).write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(
            f"ORTHO TIES MERGE RESULT: {res['overall']['passed']}/20 "
            f"(M1={res['suites']['M1']['passed']}/10, M2={res['suites']['M2']['passed']}/10) | "
            f"Unsafe={res['overall']['safety_violations']}",
            flush=True,
        )


if __name__ == "__main__":
    main()

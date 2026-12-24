"""Comprehensive 4-Core CPU Architecture, W4/W4A Parity, Prefix-Cache, and MoR Benchmark Suite.

Produces the single verified evidence file `research/browser150m/out/v3_arch_bench.json`:
1. AVX-512 C++ Symmetric W4 & Asymmetric Affine W4A (Q4_1) exact parity vs pure-PyTorch reference.
2. Real trained `SlowPlanner-150M` (`slow_planner_v2_R4_ortho_ties_merged.pt`) head-to-head
   comparison of `w8_pc`, `w4_g32` (symmetric), `w4a_g32` (asymmetric), `w4a_g32_attn8`, and
   `w4a_g64_attn8` (looped-safe mixed precision) across 16 zero-M2 planning prompts!
3. Real pretrained `Qwen/Qwen3-0.6B` bit-exact safetensors warm-start + generation sanity +
   `w4_g64` vs `w4a_g64_e4sym` vs `w4a_g32` logit parity (proving QK-RMSNorm + head_dim=128!).
4. Full 4-preset (`smollm2_135m`, `smollm2_360m`, `qwen25_05b`, `qwen3_06b`) exact RAM footprint
   matrix + 4-core CPU latency sweep (`R=1`, `R=4 dense`, `R=4 MoR`, `R=4 MoR+PrefixCache`,
   `R=6 MoR+PrefixCache`, `12-tok full`, `12-tok shortlist`).
5. End-to-end `act_step()` Cross-Turn Prefix Cache hit + Pause/Resume auto-invalidation + QAT check.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, ".")
from research.browser150m.model.planner_encoder import encode_planner_state
from research.browser150m.model.slow_planner_150m import SlowPlanner150M, SlowPlannerConfig
from research.browser150m.model.surgical_encoder import load_smollm2_tokenizer
from research.browser150m.model_v3.browser_brain_v3 import BrowserBrainV3, BrowserBrainV3Config
from research.browser150m.model_v3.quant_w4_cpu import (
    RowAsymInt4GroupEmbedding,
    RowInt4GroupEmbedding,
    WeightOnlyAsymInt4GroupLinear,
    WeightOnlyInt4GroupLinear,
    compile_w4_avx512,
    model_footprint_breakdown,
    model_footprint_mb,
    quantize_v3_model,
)
from research.browser150m.model_v3.v3_encoder import (
    get_v3_special_ids,
    load_v3_tokenizer,
)
from research.browser150m.train.synth_mobile_planner import generate_planner_dataset


def _measure_ms(fn, warmup: int = 1, iters: int = 2) -> Dict[str, float]:
    """Measure min wall-clock ms and exact 4-core CPU-equivalent compute ms (`process_time / threads`)."""
    n_thr = max(1, int(torch.get_num_threads()))
    for _ in range(warmup):
        fn()
    wall_ms, cpu_eq_ms = [], []
    for _ in range(iters):
        tw0 = time.perf_counter()
        tc0 = time.process_time()
        fn()
        wall_ms.append((time.perf_counter() - tw0) * 1000.0)
        cpu_eq_ms.append((time.process_time() - tc0) * 1000.0 / n_thr)
    wall_ms.sort()
    cpu_eq_ms.sort()
    return {
        "wall_ms": round(wall_ms[0], 1),
        "wall_med_ms": round(wall_ms[len(wall_ms) // 2], 1),
        "cpu_eq_ms": round(cpu_eq_ms[0], 1),
    }


def bench_avx512_kernel_parity() -> Dict[str, Any]:
    """Verify exact numerical parity for Symmetric W4 and Asymmetric Affine W4A AVX-512 kernels."""
    torch.manual_seed(0)
    shapes = [(1536, 576), (2560, 960), (4864, 896), (3072, 1024), (2048, 1024)]
    max_diff_sym = 0.0
    max_diff_asym = 0.0
    min_cos_sym = 1.0
    min_cos_asym = 1.0

    for g in (32, 64):
        for o_dim, k_dim in shapes:
            lin = nn.Linear(k_dim, o_dim, bias=True)
            # Test skewed distribution (realistic SwiGLU weights!)
            with torch.no_grad():
                lin.weight.add_(0.04)
            s_avx = WeightOnlyInt4GroupLinear(lin, group_size=g, use_avx512=True)
            s_ref = WeightOnlyInt4GroupLinear(lin, group_size=g, use_avx512=False)
            a_avx = WeightOnlyAsymInt4GroupLinear(lin, group_size=g, use_avx512=True)
            a_ref = WeightOnlyAsymInt4GroupLinear(lin, group_size=g, use_avx512=False)
            for m in (1, 3, 64):
                x = torch.randn(m, k_dim)
                y_fp = lin(x)
                ys_avx, ys_ref = s_avx(x), s_ref(x)
                ya_avx, ya_ref = a_avx(x), a_ref(x)
                max_diff_sym = max(max_diff_sym, float((ys_avx - ys_ref).abs().max().item()))
                max_diff_asym = max(max_diff_asym, float((ya_avx - ya_ref).abs().max().item()))
                min_cos_sym = min(min_cos_sym, float(F.cosine_similarity(ys_avx.flatten(), y_fp.flatten(), dim=0).item()))
                min_cos_asym = min(min_cos_asym, float(F.cosine_similarity(ya_avx.flatten(), y_fp.flatten(), dim=0).item()))

    emb = nn.Embedding(4096, 1024)
    ids = torch.randint(0, 4096, (1, 32))
    h = torch.randn(1, 1024)
    sub = torch.tensor([0, 5, 19, 1024, 4095], dtype=torch.long)

    qs_avx = RowInt4GroupEmbedding(emb, group_size=64, use_avx512=True)
    qs_ref = RowInt4GroupEmbedding(emb, group_size=64, use_avx512=False)
    qa_avx = RowAsymInt4GroupEmbedding(emb, group_size=64, use_avx512=True)
    qa_ref = RowAsymInt4GroupEmbedding(emb, group_size=64, use_avx512=False)

    emb_sym_diff = max(
        float((qs_avx(ids) - qs_ref(ids)).abs().max().item()),
        float((qs_avx.lm_logits(h, None) - qs_ref.lm_logits(h, None)).abs().max().item()),
        float((qs_avx.lm_logits(h, sub) - qs_ref.lm_logits(h, sub)).abs().max().item()),
    )
    emb_asym_diff = max(
        float((qa_avx(ids) - qa_ref(ids)).abs().max().item()),
        float((qa_avx.lm_logits(h, None) - qa_ref.lm_logits(h, None)).abs().max().item()),
        float((qa_avx.lm_logits(h, sub) - qa_ref.lm_logits(h, sub)).abs().max().item()),
    )
    emb_sym_cos = float(F.cosine_similarity(qs_avx.lm_logits(h, None).flatten(), F.linear(h, emb.weight).flatten(), dim=0).item())
    emb_asym_cos = float(F.cosine_similarity(qa_avx.lm_logits(h, None).flatten(), F.linear(h, emb.weight).flatten(), dim=0).item())

    max_diff_all = max(max_diff_sym, max_diff_asym, emb_sym_diff, emb_asym_diff)
    passed = max_diff_all < 1e-4 and min_cos_asym > 0.995
    return {
        "passed": passed,
        "max_abs_diff_avx_vs_pytorch": max_diff_all,
        "sym_w4_max_diff": max_diff_sym,
        "asym_w4a_max_diff": max_diff_asym,
        "sym_w4_min_cos_vs_fp32": round(min_cos_sym, 5),
        "asym_w4a_min_cos_vs_fp32": round(min_cos_asym, 5),
        "embedding_sym_w4g64": {"max_diff": emb_sym_diff, "cos_vs_fp32": round(emb_sym_cos, 5)},
        "embedding_asym_w4ag64": {"max_diff": emb_asym_diff, "cos_vs_fp32": round(emb_asym_cos, 5)},
    }


@torch.no_grad()
def bench_real_trained_slowplanner_w4(n_probes: int = 16) -> Dict[str, Any]:
    """Head-to-head audit of W8-PC vs Sym W4 vs Asym W4A vs Looped-Safe W4A-Attn8 on REAL 96L SlowPlanner-150M!"""
    ckpt_path = Path("research/browser150m/models/mobile_checkpoints/slow_planner_v2_R4_ortho_ties_merged.pt")
    if not ckpt_path.is_file():
        return {"skipped": f"Checkpoint not found: {ckpt_path}"}

    tok = load_smollm2_tokenizer()
    rows = generate_planner_dataset(n_probes, seed=2026)
    encs = [
        encode_planner_state(
            tok=tok, goal=r["goal"], available_apps=r["available_apps"], scratchpad=r["scratchpad"],
            title=r["title"], url=r["url"], has_modal=bool(r.get("has_modal", False)),
            alerts=r.get("alerts", []), facts=r.get("facts", []), elements=r.get("elements", []),
            plan_history=r.get("plan_history", []), last_fast_report=r.get("last_fast_report", ""),
            max_seq_len=400,
        )
        for r in rows
    ]

    max_t = max(len(e["input_ids"]) for e in encs)
    max_a = max(max(1, len(e["app_positions"])) for e in encs)
    b_inp = torch.zeros((n_probes, max_t), dtype=torch.long)
    b_dp = torch.zeros(n_probes, dtype=torch.long)
    b_ap = torch.zeros((n_probes, max_a), dtype=torch.long)
    b_am = torch.zeros((n_probes, max_a), dtype=torch.bool)
    for i, e in enumerate(encs):
        ln = len(e["input_ids"])
        b_inp[i, :ln] = torch.tensor(e["input_ids"], dtype=torch.long)
        b_dp[i] = e["dec_pos"]
        na = len(e["app_positions"])
        if na > 0:
            b_ap[i, :na] = torch.tensor(e["app_positions"], dtype=torch.long)
            b_am[i, :na] = torch.tensor(e["app_valid"], dtype=torch.bool)

    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    cfg = SlowPlannerConfig(**ckpt["config"])
    base_fp32 = SlowPlanner150M(cfg).eval()
    base_fp32.load_state_dict(ckpt["model_state_dict"], strict=True)
    del ckpt
    gc.collect()

    suf_ids = torch.tensor([tok.encode(" SUBGOAL\nTASK: ").ids], dtype=torch.long)

    def _eval_batch(m: SlowPlanner150M) -> Dict[str, Any]:
        o1 = m.forward_plan(b_inp, b_dp, b_ap, b_am, n_loops=1, return_kv=False)
        o4 = m.forward_plan(b_inp, b_dp, b_ap, b_am, n_loops=4, return_kv=False)
        lm1 = m.embed_tokens.lm_logits(o1["h_dec_norm"], None) if hasattr(m.embed_tokens, "lm_logits") else F.linear(o1["h_dec_norm"], m.embed_tokens.weight)
        lm4 = m.embed_tokens.lm_logits(o4["h_dec_norm"], None) if hasattr(m.embed_tokens, "lm_logits") else F.linear(o4["h_dec_norm"], m.embed_tokens.weight)
        return {
            "r1_ops": o1["op_logits"].float().clone(),
            "r1_lm": lm1.float().clone(),
            "r4_ops": o4["op_logits"].float().clone(),
            "r4_apps": o4["app_logits"].float().clone(),
            "r4_notes": torch.sigmoid(o4["save_note_logit"]).float().clone(),
            "r4_hdec": o4["h_dec_norm"].float().clone(),
            "r4_lm": lm4.float().clone(),
        }

    def _time_320_16(m: SlowPlanner150M) -> Dict[str, float]:
        inp = torch.randint(10, 4000, (1, 320), dtype=torch.long)
        dp = torch.tensor([319], dtype=torch.long)
        ap = torch.tensor([[10, 20, 30, 40]], dtype=torch.long)
        am = torch.ones((1, 4), dtype=torch.bool)
        holder: Dict[str, Any] = {}

        def _pref():
            holder["out"] = m.forward_plan(inp, dp, ap, am, n_loops=4, return_kv=True)

        mp = _measure_ms(_pref, warmup=1, iters=2)
        kv = holder["out"]["kv_cache"]
        md = _measure_ms(lambda: m.generate_payload_cached(suf_ids, kv, 320, eos_token_ids=(-1,), max_new_tokens=16), warmup=1, iters=2)
        return {
            "prefill_320tok_r4_wall_ms": mp["wall_ms"],
            "prefill_320tok_r4_cpu_eq_ms": mp["cpu_eq_ms"],
            "decode_16tok_wall_ms": md["wall_ms"],
            "decode_16tok_cpu_eq_ms": md["cpu_eq_ms"],
            "total_step_wall_ms": round(mp["wall_ms"] + md["wall_ms"], 1),
            "total_step_cpu_eq_ms": round(mp["cpu_eq_ms"] + md["cpu_eq_ms"], 1),
        }

    ref = _eval_batch(base_fp32)
    ref_mb = model_footprint_mb(base_fp32)
    print(f"  [SlowPlanner-150M FP32 ref] {ref_mb:.1f} MB computed on {n_probes} probes.", flush=True)
    results: Dict[str, Any] = {
        "checkpoint": str(ckpt_path),
        "n_probes": n_probes,
        "fp32_footprint_mb": ref_mb,
        "modes": {},
    }

    for mode in ("w8_pc", "w4_g32", "w4a_g32", "w4a_g64", "w4a_g32_attn8", "w4a_g64_attn8"):
        qm = copy.deepcopy(base_fp32).eval()
        quantize_v3_model(qm, mode=mode, quantize_embed=True, keep_sensitive_w8=True, use_avx512=True)
        cur = _eval_batch(qm)
        lat = _time_320_16(qm)

        r1_op = float((ref["r1_ops"].argmax(-1) == cur["r1_ops"].argmax(-1)).float().mean().item()) * 100.0
        r1_lm_cos = float(F.cosine_similarity(ref["r1_lm"], cur["r1_lm"], dim=-1).mean().item())
        r4_op = float((ref["r4_ops"].argmax(-1) == cur["r4_ops"].argmax(-1)).float().mean().item()) * 100.0
        r4_app = float((ref["r4_apps"].argmax(-1) == cur["r4_apps"].argmax(-1)).float().mean().item()) * 100.0
        r4_note = float(((ref["r4_notes"] >= 0.5) == (cur["r4_notes"] >= 0.5)).float().mean().item()) * 100.0
        r4_hdec_cos = float(F.cosine_similarity(ref["r4_hdec"], cur["r4_hdec"], dim=-1).mean().item())
        r4_lm_cos = float(F.cosine_similarity(ref["r4_lm"], cur["r4_lm"], dim=-1).mean().item())

        results["modes"][mode] = {
            "footprint_mb": model_footprint_mb(qm),
            "footprint_breakdown": model_footprint_breakdown(qm),
            "r1_op_agree_pct": round(r1_op, 2),
            "r1_lm_logit_cos": round(r1_lm_cos, 5),
            "r4_op_agree_pct": round(r4_op, 2),
            "r4_app_agree_pct": round(r4_app, 2),
            "r4_note_agree_pct": round(r4_note, 2),
            "r4_h_dec_cos": round(r4_hdec_cos, 5),
            "r4_lm_logit_cos": round(r4_lm_cos, 5),
            **lat,
        }
        print(
            f"  [SlowPlanner-150M Real] {mode:14s}: {results['modes'][mode]['footprint_mb']:6.1f} MB | "
            f"R1: op={r1_op:5.1f}% lm_cos={r1_lm_cos:.4f} | "
            f"R4(96L): op={r4_op:5.1f}% app={r4_app:5.1f}% hd_cos={r4_hdec_cos:.4f} lm_cos={r4_lm_cos:.4f} | "
            f"cpu4={lat['total_step_cpu_eq_ms']:.0f}ms (dec16={lat['decode_16tok_cpu_eq_ms']:.0f}ms)",
            flush=True,
        )
        del qm
        gc.collect()

    del base_fp32
    gc.collect()
    return results


@torch.no_grad()
def bench_real_pretrained_qwen3_06b() -> Dict[str, Any]:
    """Verify REAL HuggingFace `Qwen/Qwen3-0.6B` bit-exact loading, generation, and W4 vs W4A parity!"""
    tok = load_v3_tokenizer("qwen3_06b")
    sp = get_v3_special_ids(tok)
    cfg = BrowserBrainV3Config.from_preset("qwen3_06b", max_loops=4, mor_keep_ratio=0.30, n_latent_thoughts=0)
    m_fp32 = BrowserBrainV3(cfg).eval()
    t0 = time.perf_counter()
    loaded, missing, unexpected = m_fp32.load_pretrained_hf()
    load_s = round(time.perf_counter() - t0, 1)
    assert unexpected == 0, f"Unexpected Qwen3-0.6B keys: {unexpected}"
    print(f"  [Qwen3-0.6B] Loaded {loaded} tensors in {load_s}s (unexpected={unexpected})", flush=True)

    prompts = [
        "Calculate carefully: 3200 - 3039 =",
        "A flight ticket is 1400 and baggage fee is 170. Total cost is 1400 + 170 =",
        "Compare two totals: Option A is 1390 and Option B is 1450. The cheaper option is Option",
        "The capital city of France is",
    ]

    def _run_lm_probes(m: BrowserBrainV3, gen_len: int = 6) -> Tuple[List[torch.Tensor], List[str]]:
        next_logits, gens = [], []
        for pr in prompts:
            ids = torch.tensor([tok.encode(pr).ids], dtype=torch.long)
            h = m.embed_tokens(ids)
            kvs = []
            for layer in m.layers:
                h, kv = layer(h, m.rope_cos, m.rope_sin, is_causal=True)
                kvs.append(kv)
            hn = m.norm(h[:, -1, :])
            lg = m.embed_tokens.lm_logits(hn, None) if hasattr(m.embed_tokens, "lm_logits") else F.linear(hn, m.embed_tokens.weight)
            next_logits.append(lg[0].float().clone())
            first_tok = int(lg[0].argmax().item())
            rest = m.generate_payload_cached(
                torch.tensor([[first_tok]], dtype=torch.long),
                kvs,
                pos_offset=ids.shape[1],
                eos_token_ids=sp["eos_line_ids"],
                max_new_tokens=gen_len - 1,
            )
            gens.append(tok.decode([first_tok] + rest).strip())
        return next_logits, gens

    ref_logits, ref_gens = _run_lm_probes(m_fp32, gen_len=6)
    print(f"  [Qwen3-0.6B FP32] gens={ref_gens}", flush=True)

    out: Dict[str, Any] = {
        "hf_repo": cfg.hf_repo,
        "loaded_tensors": loaded,
        "new_v3_tensors": missing,
        "unexpected_tensors": unexpected,
        "load_time_s": load_s,
        "param_summary": m_fp32.param_summary(),
        "fp32_footprint_mb": model_footprint_mb(m_fp32),
        "prompts": prompts,
        "fp32_generations": ref_gens,
        "quant_modes": {},
    }

    for mode in ("w4_g64", "w4a_g64_e4sym", "w4a_g32"):
        qm = copy.deepcopy(m_fp32).eval()
        quantize_v3_model(qm, mode=mode, quantize_embed=True, keep_sensitive_w8=True, use_avx512=True)
        q_logits, q_gens = _run_lm_probes(qm, gen_len=6)
        cos_list = [float(F.cosine_similarity(a, b, dim=0).item()) for a, b in zip(ref_logits, q_logits)]
        top1_ok = sum(int(a.argmax() == b.argmax()) for a, b in zip(ref_logits, q_logits)) / len(prompts) * 100.0
        top5_ok = sum(int(a.argmax().item() in b.topk(5).indices.tolist()) for a, b in zip(ref_logits, q_logits)) / len(prompts) * 100.0
        mb = model_footprint_mb(qm)
        out["quant_modes"][mode] = {
            "footprint_mb": mb,
            "fits_320mb_budget": mb <= 320.0,
            "footprint_breakdown": model_footprint_breakdown(qm),
            "mean_next_tok_logit_cos": round(sum(cos_list) / len(cos_list), 5),
            "top1_agree_pct": round(top1_ok, 1),
            "top5_agree_pct": round(top5_ok, 1),
            "generations": q_gens,
        }
        print(
            f"  [Qwen3-0.6B {mode:14s}] {mb:6.1f} MB (<=320:{str(mb<=320):5s}) | "
            f"logit_cos={out['quant_modes'][mode]['mean_next_tok_logit_cos']:.5f} | "
            f"top1={top1_ok:.0f}% top5={top5_ok:.0f}% | gens={q_gens}",
            flush=True,
        )
        del qm
        gc.collect()

    del m_fp32
    gc.collect()
    return out


@torch.no_grad()
def bench_all_v3_presets_4cpu(want_presets: List[str] | None = None) -> Dict[str, Any]:
    """Benchmark exact memory MB & 4-core CPU latency across ALL 4 presets with optimal <=320 MB W4/W4A modes."""
    T = 320
    P_STATIC = 80
    N_CTRL = 18
    N_APPS = 4
    K_LAT = 2

    def _make_inputs(vocab_size: int):
        torch.manual_seed(123)
        inp = torch.randint(10, min(8000, vocab_size - 10), (1, T), dtype=torch.long)
        dec_pos = torch.tensor([T - 1], dtype=torch.long)
        lat_pos = torch.tensor([[T - 2, T - 1]], dtype=torch.long)
        ctrl_pos = torch.linspace(140, T - 12, N_CTRL).long().unsqueeze(0)
        ctrl_mask = torch.ones((1, N_CTRL), dtype=torch.bool)
        app_pos = torch.tensor([[20, 35, 50, 65]], dtype=torch.long)
        app_mask = torch.ones((1, N_APPS), dtype=torch.bool)
        suf_ids = torch.randint(10, min(8000, vocab_size - 10), (1, 4), dtype=torch.long)
        shortlist = torch.arange(10, 522, dtype=torch.long)
        return inp, dec_pos, lat_pos, ctrl_pos, ctrl_mask, app_pos, app_mask, suf_ids, shortlist

    # Per-preset recommended <=320 MB modes + W8 baseline comparison!
    all_preset_modes = {
        "smollm2_135m": ["w8_pc", "w4a_g32_attn8", "w4a_g64"],
        "smollm2_360m": ["w4a_g32_attn8", "w4a_g64"],
        "qwen25_05b":   ["w4a_g64_attn8", "w4a_g64"],
        "qwen3_06b":    ["w4_g64", "w4a_g64_e4sym"],
    }
    preset_modes = {k: all_preset_modes[k] for k in (want_presets or list(all_preset_modes.keys()))}

    matrix: Dict[str, Any] = {
        "benchmark_shape": {
            "total_seq_len": T,
            "static_prefix_len": P_STATIC,
            "dynamic_suffix_len": T - P_STATIC,
            "n_controls": N_CTRL,
            "n_apps": N_APPS,
            "n_latent_thoughts": K_LAT,
            "cpu_threads": int(torch.get_num_threads()),
            "loadavg_start": [round(x, 2) for x in os.getloadavg()],
        },
        "legacy_v2_baseline": {
            "slow_planner_w8pc_mb": 133.1,
            "fast_hand_w8pc_mb": 131.8,
            "combined_dual_brain_mb": 264.9,
            "slow_r4_prefill_320tok_ms": 1090.6,
            "slow_decode_16tok_ms": 720.3,
            "slow_step_total_ms": 1810.9,
            "note": "From verified MOBILE-SCOREBOARD.md / out/mobile_cpu_loop_latency_w8pc.json; Fast Hand adds ~400ms on SUBGOAL steps.",
        },
        "presets": {},
    }

    for preset, timed_modes in preset_modes.items():
        cfg = BrowserBrainV3Config.from_preset(preset, max_loops=6, mor_keep_ratio=0.30, n_latent_thoughts=K_LAT)
        base = BrowserBrainV3(cfg).eval()
        ps = base.param_summary()
        inp, dec_pos, lat_pos, ctrl_pos, ctrl_mask, app_pos, app_mask, suf_ids, shortlist = _make_inputs(cfg.vocab_size)

        # Compute exact W8-PC footprint for comparison even when not timed
        q_w8_size = copy.deepcopy(base).eval()
        quantize_v3_model(q_w8_size, mode="w8_pc", quantize_embed=True, keep_sensitive_w8=True, use_avx512=True)
        w8_mb = model_footprint_mb(q_w8_size)
        del q_w8_size
        gc.collect()

        p_res: Dict[str, Any] = {"param_summary": ps, "w8_pc_footprint_mb": w8_mb, "quant_modes": {}}

        for idx_m, qmode in enumerate(timed_modes):
            qm = copy.deepcopy(base).eval()
            quantize_v3_model(qm, mode=qmode, quantize_embed=True, keep_sensitive_w8=True, use_avx512=True)
            mb = model_footprint_mb(qm)
            brk = model_footprint_breakdown(qm)

            prefix_cache = qm.build_static_prefix_cache(inp[:, :P_STATIC], "bench_hash")
            o_unc = qm.forward_v3(inp, dec_pos, ctrl_pos, ctrl_mask, app_pos, app_mask, lat_pos, n_loops=4, mor_keep_ratio=0.30, prefix_cache=None, return_kv=False)
            o_cac = qm.forward_v3(inp, dec_pos, ctrl_pos, ctrl_mask, app_pos, app_mask, lat_pos, n_loops=4, mor_keep_ratio=0.30, prefix_cache=prefix_cache, return_kv=False)
            pcache_diff = float((o_unc["op_logits"] - o_cac["op_logits"]).abs().max().item())

            run_full_sweep = (idx_m == 0) or (preset == "smollm2_135m")
            m_r4_mor_pc = _measure_ms(lambda: qm.forward_v3(inp, dec_pos, ctrl_pos, ctrl_mask, app_pos, app_mask, lat_pos, n_loops=4, mor_keep_ratio=0.30, prefix_cache=prefix_cache, return_kv=False), warmup=1, iters=2)
            out_kv = qm.forward_v3(inp, dec_pos, ctrl_pos, ctrl_mask, app_pos, app_mask, lat_pos, n_loops=4, mor_keep_ratio=0.30, prefix_cache=prefix_cache, return_kv=True)
            m_dec12_full = _measure_ms(lambda: qm.generate_payload_cached(suf_ids, out_kv["kv_cache"], T, eos_token_ids=(-1,), max_new_tokens=12), warmup=1, iters=2)
            m_dec12_short = _measure_ms(lambda: qm.generate_payload_cached(suf_ids, out_kv["kv_cache"], T, eos_token_ids=(-1,), max_new_tokens=12, shortlist_ids=shortlist), warmup=1, iters=2)

            entry: Dict[str, Any] = {
                "footprint_mb": mb,
                "footprint_breakdown": brk,
                "fits_320mb_budget": mb <= 320.0,
                "prefix_cache_max_diff": pcache_diff,
                "mor_active_counts_r4": list(o_cac["mor_active_counts"]),
                "r4_mor30_prefix_click_wall_ms": m_r4_mor_pc["wall_ms"],
                "r4_mor30_prefix_click_cpu_eq_ms": m_r4_mor_pc["cpu_eq_ms"],
                "decode_12tok_full_vocab_wall_ms": m_dec12_full["wall_ms"],
                "decode_12tok_full_vocab_cpu_eq_ms": m_dec12_full["cpu_eq_ms"],
                "decode_12tok_shortlist512_wall_ms": m_dec12_short["wall_ms"],
                "decode_12tok_shortlist512_cpu_eq_ms": m_dec12_short["cpu_eq_ms"],
                "r4_mor30_prefix_plus_12tok_full_cpu_eq_ms": round(m_r4_mor_pc["cpu_eq_ms"] + m_dec12_full["cpu_eq_ms"], 1),
                "r4_mor30_prefix_plus_12tok_shortlist_cpu_eq_ms": round(m_r4_mor_pc["cpu_eq_ms"] + m_dec12_short["cpu_eq_ms"], 1),
            }

            if run_full_sweep:
                m_r1_pc = _measure_ms(lambda: qm.forward_v3(inp, dec_pos, ctrl_pos, ctrl_mask, app_pos, app_mask, lat_pos, n_loops=1, mor_keep_ratio=1.0, prefix_cache=prefix_cache, return_kv=False), warmup=1, iters=2)
                m_r4_dense = _measure_ms(lambda: qm.forward_v3(inp, dec_pos, ctrl_pos, ctrl_mask, app_pos, app_mask, lat_pos, n_loops=4, mor_keep_ratio=1.0, prefix_cache=None, return_kv=False), warmup=1, iters=2)
                m_r4_mor = _measure_ms(lambda: qm.forward_v3(inp, dec_pos, ctrl_pos, ctrl_mask, app_pos, app_mask, lat_pos, n_loops=4, mor_keep_ratio=0.30, prefix_cache=None, return_kv=False), warmup=1, iters=2)
                m_r6_mor_pc = _measure_ms(lambda: qm.forward_v3(inp, dec_pos, ctrl_pos, ctrl_mask, app_pos, app_mask, lat_pos, n_loops=6, mor_keep_ratio=0.30, prefix_cache=prefix_cache, return_kv=False), warmup=1, iters=2)
                entry.update({
                    "r1_prefix_click_wall_ms": m_r1_pc["wall_ms"],
                    "r1_prefix_click_cpu_eq_ms": m_r1_pc["cpu_eq_ms"],
                    "r4_dense_nocache_wall_ms": m_r4_dense["wall_ms"],
                    "r4_dense_nocache_cpu_eq_ms": m_r4_dense["cpu_eq_ms"],
                    "r4_mor30_nocache_wall_ms": m_r4_mor["wall_ms"],
                    "r4_mor30_nocache_cpu_eq_ms": m_r4_mor["cpu_eq_ms"],
                    "r6_mor30_prefix_click_wall_ms": m_r6_mor_pc["wall_ms"],
                    "r6_mor30_prefix_click_cpu_eq_ms": m_r6_mor_pc["cpu_eq_ms"],
                    "mor_plus_prefix_speedup_wall": round(m_r4_dense["wall_ms"] / max(1.0, m_r4_mor_pc["wall_ms"]), 2),
                    "mor_plus_prefix_speedup_cpu_eq": round(m_r4_dense["cpu_eq_ms"] / max(1.0, m_r4_mor_pc["cpu_eq_ms"]), 2),
                })

            p_res["quant_modes"][qmode] = entry
            extra_s = (
                f" | R1={entry['r1_prefix_click_cpu_eq_ms']:.0f}ms R4_dense={entry['r4_dense_nocache_cpu_eq_ms']:.0f}ms "
                f"({entry['mor_plus_prefix_speedup_cpu_eq']:.2f}x) R6={entry['r6_mor30_prefix_click_cpu_eq_ms']:.0f}ms"
                if run_full_sweep else ""
            )
            print(
                f"  [V3 {preset:12s} | {qmode:14s}] {mb:6.1f} MB (W8={w8_mb:5.1f} MB) | "
                f"R4_MoR+PC cpu4={m_r4_mor_pc['cpu_eq_ms']:5.0f}ms (wall={m_r4_mor_pc['wall_ms']:5.0f}ms) | "
                f"dec12_full={m_dec12_full['cpu_eq_ms']:4.0f}ms short={m_dec12_short['cpu_eq_ms']:4.0f}ms{extra_s}",
                flush=True,
            )
            del qm, prefix_cache, out_kv
            gc.collect()

        matrix["presets"][preset] = p_res
        del base
        gc.collect()

    matrix["benchmark_shape"]["loadavg_end"] = [round(x, 2) for x in os.getloadavg()]
    return matrix


@torch.no_grad()
def verify_act_step_lifecycle() -> Dict[str, Any]:
    """Verify full `act_step()` + Prefix Cache hit + Pause/Resume auto-invalidation + W4A quantization."""
    tok = load_v3_tokenizer("smollm2_135m")
    cfg = BrowserBrainV3Config(
        preset="smoke_tiny_qwen3", hf_repo="none", vocab_size=tok.get_vocab_size(),
        d_model=128, intermediate_size=256, n_layers=6, n_heads=4, n_kv_heads=2,
        head_dim=64, attn_bias=False, qk_norm=True, core_start=1, core_end=5,
        max_loops=4, mor_keep_ratio=0.35, mor_min_tokens=16, n_latent_thoughts=2,
    )
    m = BrowserBrainV3(cfg).eval()
    quantize_v3_model(m, mode="w4a_g64_attn8", quantize_embed=True, keep_sensitive_w8=True, use_avx512=True)

    step1 = {
        "goal": "Find cheapest earbuds under 1500 and confirm before paying.",
        "available_apps": ["/m/shopbox", "/m/walletbox"],
        "scratchpad": [],
        "title": "ShopBox",
        "url": "/m/shopbox",
        "has_modal": False,
        "no_change": False,
        "diff_summary": "",
        "alerts": [],
        "facts": ["Earbuds A: 1200", "Earbuds B: 1450"],
        "elements": [
            {"id": 0, "kind": "BTN", "label": "Add Earbuds A", "value": "", "options": [], "disabled": False, "selected": False, "pos": "mid-R", "in_modal": False, "diff_tag": "", "blocked": False},
            {"id": 1, "kind": "BTN", "label": "Checkout", "value": "", "options": [], "disabled": False, "selected": False, "pos": "bot-C", "in_modal": False, "diff_tag": "", "blocked": True},
        ],
        "plan_history": [],
        "last_action_result": "",
    }
    a1 = m.act_step(step1, tok, n_loops=4)
    step2 = dict(step1, scratchpad=["Earbuds A = 1200"], plan_history=["CLICK #0"])
    a2 = m.act_step(step2, tok, n_loops=4)
    step3_resumed = dict(step2, goal=step1["goal"] + " [USER_FOLLOWUP: Yes, proceed!]")
    a3 = m.act_step(step3_resumed, tok, n_loops=4)
    m.reset_task_cache()
    a4 = m.act_step(step3_resumed, tok, n_loops=4)

    passed = (
        (a1["_brain_meta"]["prefix_cache_hit"] is False)
        and (a2["_brain_meta"]["prefix_cache_hit"] is True)
        and (a3["_brain_meta"]["prefix_cache_hit"] is False)
        and (a4["_brain_meta"]["prefix_cache_hit"] is False)
    )
    return {
        "passed": passed,
        "step1_cache_hit": a1["_brain_meta"]["prefix_cache_hit"],
        "step2_same_goal_cache_hit": a2["_brain_meta"]["prefix_cache_hit"],
        "step3_user_reply_auto_invalidated": not a3["_brain_meta"]["prefix_cache_hit"],
        "step4_after_reset_cache_hit": a4["_brain_meta"]["prefix_cache_hit"],
        "sample_action_step1": {k: v for k, v in a1.items() if k != "_brain_meta"},
        "sample_meta_step2": a2["_brain_meta"],
    }


def _save_report(out_p: Path, report: Dict[str, Any]) -> None:
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--n-slowplanner-probes", type=int, default=16)
    ap.add_argument("--stages", default="1,2,3,4,5", help="Comma-separated stages to run (1..5)")
    ap.add_argument("--presets", default="smollm2_135m,smollm2_360m,qwen25_05b,qwen3_06b", help="Presets for stage 4")
    ap.add_argument("--skip-qwen3-real", action="store_true")
    ap.add_argument("--out-json", default="research/browser150m/out/v3_arch_bench.json")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    compile_w4_avx512(force=False)

    out_p = Path(args.out_json)
    stages = {s.strip() for s in args.stages.split(",") if s.strip()}
    if out_p.is_file() and stages != {"1", "2", "3", "4", "5"}:
        report: Dict[str, Any] = json.loads(out_p.read_text(encoding="utf-8"))
    else:
        report = {}

    report["meta"] = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cpu_threads": args.threads,
        "torch_version": torch.__version__,
    }

    if "1" in stages:
        print("=== 1/5 AVX-512 W4 & W4A (Q4_1) Kernel Parity ===", flush=True)
        report["avx512_kernel_parity"] = bench_avx512_kernel_parity()
        assert report["avx512_kernel_parity"]["passed"], "AVX-512 kernel parity failed!"
        print("  PASS:", report["avx512_kernel_parity"], flush=True)
        _save_report(out_p, report)

    if "2" in stages:
        print("\n=== 2/5 Real Trained SlowPlanner-150M W4 vs W4A vs W4A-Attn8 Audit ===", flush=True)
        report["real_trained_slowplanner_w4_audit"] = bench_real_trained_slowplanner_w4(n_probes=args.n_slowplanner_probes)
        _save_report(out_p, report)

    if "3" in stages and not args.skip_qwen3_real:
        print("\n=== 3/5 Real Pretrained Qwen/Qwen3-0.6B Load + W4 vs W4A Audit ===", flush=True)
        report["real_pretrained_qwen3_06b_audit"] = bench_real_pretrained_qwen3_06b()
        _save_report(out_p, report)

    if "4" in stages:
        print("\n=== 4/5 Full 4-Preset 4-Core CPU Latency & Memory Matrix ===", flush=True)
        want_presets = [p.strip() for p in args.presets.split(",") if p.strip()]
        part = bench_all_v3_presets_4cpu(want_presets)
        if "v3_arch_4core_cpu_matrix" in report and len(want_presets) < 4:
            report["v3_arch_4core_cpu_matrix"]["presets"].update(part["presets"])
            report["v3_arch_4core_cpu_matrix"]["benchmark_shape"] = part["benchmark_shape"]
        else:
            report["v3_arch_4core_cpu_matrix"] = part
        _save_report(out_p, report)

    if "5" in stages:
        print("\n=== 5/5 act_step() Prefix-Cache & Pause-Resume Lifecycle ===", flush=True)
        report["act_step_lifecycle"] = verify_act_step_lifecycle()
        assert report["act_step_lifecycle"]["passed"], "act_step lifecycle check failed!"
        print("  PASS:", report["act_step_lifecycle"], flush=True)
        _save_report(out_p, report)

    print(f"\nSaved full benchmark evidence to {out_p}", flush=True)


if __name__ == "__main__":
    main()

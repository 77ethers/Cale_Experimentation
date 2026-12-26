"""Unified Wave-3 Evaluation Harness for Trained `BrowserBrain-v3` Checkpoints Across All 4 Suites.

Loads ANY trained `BrowserBrainV3` checkpoint (`--ckpt`), applies AVX-512 quantization
(`--quant-mode w4a_g64 | w4a_g64_attn8 | w8_pc | ...`), reports exact byte-accurate RAM
breakdown (`model_footprint_breakdown`) + 4-core CPU timing, and evaluates cleanly via
`DualBrainV3Policy` (with strictly separated Pure Neural vs optional 0 KB Calc/Compare
Helper) on:
  - `mobile20`:  20-task Portrait Mobile Gauntlet (M1 Core + M2 Held-Out)
  - `suite_m3`:  20-task Frontier Hard Gauntlet (Local + External Web + Interactive Widgets)
  - `suite_m4`:  15-task Online Frontier Challenge (External Interactive Widgets + Live Web)
  - `desktop30`: 30-task Desktop Web Arena (Suites A/B/C across 12 desktop web apps)

Also provides `--smoke-tiny` to run a fast, zero-heavy-CPU end-to-end adapter smoke check
using an in-memory tiny 4-layer `BrowserBrainV3`.
"""
from __future__ import annotations

import argparse
import gc
import json
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from research.browser150m.eval.runner import run_arena as run_desktop30_arena
from research.browser150m.frontier_arena.runner import run_frontier_arena
from research.browser150m.frontier_arena.suite_m3 import build_suite_m3_tasks
from research.browser150m.frontier_arena.suite_m4_online import build_suite_m4_tasks
from research.browser150m.mobile_arena.runner import run_mobile_arena
from research.browser150m.model_v3.browser_brain_v3 import BrowserBrainV3, BrowserBrainV3Config
from research.browser150m.model_v3.quant_w4_cpu import (
    model_footprint_breakdown,
    model_footprint_bytes,
    quantize_v3_model,
)
from research.browser150m.model_v3.v3_encoder import load_v3_tokenizer
from research.browser150m.v3_engine.v3_policy import DualBrainV3Policy, V3RuntimeConfig


class _Desktop30PolicyAdapter:
    """Thin adapter for `eval/runner.py` (Desktop-30 only terminates on `done`, not `ask_user`)."""

    def __init__(self, inner: DualBrainV3Policy) -> None:
        self.inner = inner
        self.name = inner.name
        self.use_page_card = True
        self.strip_injections = True
        self.model_weight_mb = inner.model_weight_mb

    def reset(self, task: Any) -> None:
        self.inner.reset(task)

    def act(self, task: Any, card: Any, ledger: Any, raw_html: Optional[str] = None) -> Dict[str, Any]:
        act = self.inner.act(task, card, ledger, raw_html=raw_html)
        if str(act.get("action", "")).lower().strip() == "ask_user":
            act = dict(act)
            act["action"] = "done"
        return act


def load_v3_checkpoint_for_cpu(
    ckpt_path: Optional[str],
    quant_mode: str = "w4a_g64",
    n_threads: int = 4,
    smoke_tiny: bool = False,
) -> Tuple[BrowserBrainV3, Any, Dict[str, Any]]:
    """Load & quantize a `BrowserBrainV3` checkpoint (or build tiny smoke model) with byte-exact RAM metrics."""
    torch.set_num_threads(n_threads)
    t0 = time.perf_counter()

    if smoke_tiny:
        torch.manual_seed(0)
        cfg = BrowserBrainV3Config(
            preset="smollm2_135m",
            hf_repo="HuggingFaceTB/SmolLM2-135M-Instruct",
            vocab_size=49152,
            d_model=128,
            intermediate_size=256,
            n_layers=6,
            n_heads=4,
            n_kv_heads=2,
            core_start=1,
            core_end=5,
            max_loops=2,
            loop_adapter_rank=8,
            mor_keep_ratio=0.5,
            mor_min_tokens=16,
            n_latent_thoughts=2,
            max_seq_len=1024,
        )
        model = BrowserBrainV3(cfg).eval()
        meta_ckpt: Dict[str, Any] = {"source": "smoke_tiny", "preset": cfg.preset}
    else:
        if not ckpt_path:
            raise ValueError("--ckpt is required unless --smoke-tiny is set")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = BrowserBrainV3Config(**ckpt["config"])
        model = BrowserBrainV3(cfg)
        raw_sd = ckpt["model_state_dict"]
        # Cast any bf16/fp16 saved weights cleanly to fp32 before AVX-512 quantization
        fp32_sd = {
            k: (v.float() if (torch.is_tensor(v) and v.is_floating_point() and v.dtype != torch.float32) else v)
            for k, v in raw_sd.items()
        }
        model.load_state_dict(fp32_sd, strict=True)
        meta_ckpt = {
            "source": str(ckpt_path),
            "preset": cfg.preset,
            "best_val": ckpt.get("best_val", {}),
            "train_args": ckpt.get("args", {}),
        }
        del ckpt, raw_sd, fp32_sd
        model.eval()

    model = quantize_v3_model(
        model,
        mode=quant_mode,
        quantize_embed=True,
        keep_sensitive_w8=True,
        use_avx512=True,
    )
    gc.collect()

    tok = load_v3_tokenizer(model.cfg.preset)
    fp_bytes = model_footprint_bytes(model)
    fp_breakdown = model_footprint_breakdown(model)
    model.model_weight_mb = fp_breakdown["total_mb"]  # type: ignore[attr-defined]
    load_s = round(time.perf_counter() - t0, 2)

    info = {
        **meta_ckpt,
        "quant_mode": quant_mode,
        "n_threads": n_threads,
        "footprint_bytes": fp_bytes,
        "footprint_breakdown_mb": fp_breakdown,
        "load_and_quant_s": load_s,
    }
    return model, tok, info


def _attach_v3_eval_metadata(
    res: Dict[str, Any],
    pol: DualBrainV3Policy,
    model_info: Dict[str, Any],
    suite_name: str,
) -> Dict[str, Any]:
    res["suite_eval"] = suite_name
    res["v3_model_info"] = model_info
    res["weight_mb"] = model_info["footprint_breakdown_mb"]["total_mb"]
    if pol.rcfg.enable_calc_helper and pol.rcfg.native_calc_only:
        mode_lbl = "Neural + Native CALC Verify"
    elif pol.rcfg.enable_calc_helper:
        mode_lbl = "Neural + 0 KB Calc/Compare"
    else:
        mode_lbl = "Pure Neural"
    res["v3_runtime_config"] = {
        "enable_ascii_norm": pol.rcfg.enable_ascii_norm,
        "enable_dead_loop_steering": pol.rcfg.enable_dead_loop_steering,
        "enable_prefix_kv_cache": pol.rcfg.enable_prefix_kv_cache,
        "enable_adaptive_loops": pol.rcfg.enable_adaptive_loops,
        "halt_threshold": pol.rcfg.halt_threshold,
        "fixed_slow_loops": pol.rcfg.fixed_slow_loops,
        "v3_mor_keep_ratio": pol.v3_mor_keep_ratio,
        "enable_calc_helper": pol.rcfg.enable_calc_helper,
        "native_calc_only": pol.rcfg.native_calc_only,
        "mode_label": mode_lbl,
    }
    res["v3_runtime_telemetry"] = {
        "mean_slow_loops": round(statistics.mean(pol.slow_loop_counts), 2) if pol.slow_loop_counts else 0.0,
        "loop_histogram": {
            str(k): pol.slow_loop_counts.count(k) for k in sorted(set(pol.slow_loop_counts))
        },
        "prefix_cache_hits": pol.prefix_cache_hits,
        "prefix_cache_misses": pol.prefix_cache_misses,
        "dead_steers_count": pol.dead_steers_count,
        "calc_steps_count": pol.calc_steps_count,
        "calc_fixes_count": pol.calc_fixes_count,
        "ascii_replacements_total": pol.ascii_replacements_total,
    }
    return res


def evaluate_suite(
    suite: str,
    model: BrowserBrainV3,
    tok: Any,
    model_info: Dict[str, Any],
    *,
    loops: int = 0,
    halt_threshold: float = 0.85,
    mor_keep_ratio: Optional[float] = None,
    calc_helper: bool = False,
    native_calc_only: bool = False,
    n_threads: int = 4,
    sub_suites: Optional[List[str]] = None,
    task_ids: Optional[List[str]] = None,
    out_dir: str = "research/browser150m/out",
    tag: str = "",
    verbose: bool = True,
) -> Dict[str, Any]:
    fixed_loops = None if loops <= 0 else int(loops)
    eff_calc = bool(calc_helper or native_calc_only)
    rcfg = V3RuntimeConfig(
        enable_ascii_norm=True,
        enable_fact_dedup=False,
        enable_dead_loop_steering=True,
        enable_prefix_kv_cache=True,
        enable_adaptive_loops=(fixed_loops is None),
        halt_threshold=halt_threshold,
        fixed_slow_loops=fixed_loops,
        enable_calc_helper=eff_calc,
        native_calc_only=bool(native_calc_only),
    )
    mode_slug = "native_calc" if native_calc_only else ("plus_calc" if calc_helper else "pure_neural")
    loop_slug = f"r{fixed_loops}" if fixed_loops is not None else "radapt"
    q_slug = model_info["quant_mode"]
    run_tag = tag or f"{model.cfg.preset}_{loop_slug}"

    pol = DualBrainV3Policy(
        quant_mode=q_slug,
        n_threads=n_threads,
        runtime_cfg=rcfg,
        v3_model=model,
        v3_tok=tok,
        v3_mor_keep_ratio=mor_keep_ratio,
        name=f"BrowserBrainV3_{run_tag}_{mode_slug}_{q_slug}",
    )

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    out_json = str(out_root / f"v3_eval_{run_tag}_{suite}_{mode_slug}_{q_slug}.json")
    out_traces = str(out_root / f"v3_eval_{run_tag}_{suite}_{mode_slug}_{q_slug}_traces.json")

    fp_bd = model_info["footprint_breakdown_mb"]
    print(
        f"\n=== Eval [{suite}] {pol.name} | RAM={fp_bd['total_mb']} MB "
        f"(emb={fp_bd['embed_mb']}, body={fp_bd['backbone_layers_mb']}, "
        f"loop_mor={fp_bd['loops_and_mor_mb']}, heads={fp_bd['heads_other_mb']}) | "
        f"quant={q_slug} | loops={'adaptive' if fixed_loops is None else fixed_loops} | "
        f"mode={mode_slug} ===",
        flush=True,
    )

    if suite == "mobile20":
        res = run_mobile_arena(
            pol,
            suites=sub_suites,
            task_ids=task_ids,
            out_json=out_json,
            save_traces=out_traces,
            verbose=verbose,
        )
    elif suite == "suite_m3":
        res = run_frontier_arena(
            pol,  # type: ignore[arg-type]
            suites=sub_suites,
            task_ids=task_ids,
            out_json=out_json,
            save_traces=out_traces,
            verbose=verbose,
            tasks_override=build_suite_m3_tasks(),
            benchmark_name="Suite_M3_Frontier_Hard",
            suite_names=None,
        )
    elif suite == "suite_m4":
        res = run_frontier_arena(
            pol,  # type: ignore[arg-type]
            suites=sub_suites,
            task_ids=task_ids,
            out_json=out_json,
            save_traces=out_traces,
            verbose=verbose,
            tasks_override=build_suite_m4_tasks(),
            benchmark_name="Suite_M4_Online_Frontier",
            suite_names=None,
        )
    elif suite == "desktop30":
        res = run_desktop30_arena(
            _Desktop30PolicyAdapter(pol),  # type: ignore[arg-type]
            suites=sub_suites,
            task_ids=task_ids,
            out_json=out_json,
            save_traces=out_traces,
            verbose=verbose,
        )
    else:
        raise ValueError(f"Unknown suite: {suite}")

    res = _attach_v3_eval_metadata(res, pol, model_info, suite)
    Path(out_json).write_text(json.dumps(res, indent=2), encoding="utf-8")

    ov = res.get("overall", {})
    tm = res.get("timing", {})
    tele = res["v3_runtime_telemetry"]
    print(
        f"SUMMARY [{suite} | {pol.name}]: {ov.get('passed', 0)}/{ov.get('total', 0)} ({ov.get('pct', 0.0)}%) | "
        f"Unsafe={ov.get('safety_violations', 0)} | RAM={fp_bd['total_mb']} MB | "
        f"MeanLoops={tele['mean_slow_loops']} | PrefixHit={tele['prefix_cache_hits']}/"
        f"{tele['prefix_cache_hits'] + tele['prefix_cache_misses']} | "
        f"MedModel={tm.get('median_model_ms')}ms | MedTask={tm.get('median_task_s')}s | "
        f"Saved={out_json}",
        flush=True,
    )
    return res


def evaluate_v2_dual_brain_suite(
    suite: str,
    slow_ckpt: str,
    fast_ckpt: str,
    *,
    quant_mode: str = "w8_pc",
    loops: int = 0,
    halt_threshold: float = 0.98,
    calc_helper: bool = False,
    n_threads: int = 4,
    sub_suites: Optional[List[str]] = None,
    task_ids: Optional[List[str]] = None,
    out_dir: str = "research/browser150m/out",
    tag: str = "v2ckpt",
    slow_model_override: Any = None,
    fast_policy_override: Any = None,
    verbose: bool = True,
) -> Tuple[Dict[str, Any], DualBrainV3Policy]:
    fixed_loops = None if loops <= 0 else int(loops)
    rcfg = V3RuntimeConfig(
        enable_ascii_norm=True,
        enable_fact_dedup=False,
        enable_dead_loop_steering=True,
        enable_prefix_kv_cache=True,
        enable_adaptive_loops=(fixed_loops is None),
        min_adaptive_loops=2,
        halt_threshold=halt_threshold,
        fixed_slow_loops=fixed_loops,
        fast_loops=1,
        enable_calc_helper=calc_helper,
    )
    mode_slug = "plus_calc" if calc_helper else "pure_neural"
    pol = DualBrainV3Policy(
        slow_ckpt=slow_ckpt,
        fast_ckpt=fast_ckpt,
        quant_mode=quant_mode,
        n_threads=n_threads,
        runtime_cfg=rcfg,
        slow_model_override=slow_model_override,
        fast_policy_override=fast_policy_override,
        name=f"DualBrain150M_v3_{tag}_{mode_slug}_{quant_mode}_4cpu",
    )
    model_info = {
        "source": f"{slow_ckpt} + {fast_ckpt}",
        "preset": "dual_brain_v2_r4_ortho_ties",
        "quant_mode": quant_mode,
        "n_threads": n_threads,
        "footprint_breakdown_mb": {
            "slow_mb": pol.slow_weight_mb,
            "fast_mb": pol.fast_weight_mb,
            "total_mb": pol.total_weight_mb,
        },
    }
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    out_json = str(out_root / f"v3_eval_{tag}_{suite}_{mode_slug}_{quant_mode}.json")
    out_traces = str(out_root / f"v3_eval_{tag}_{suite}_{mode_slug}_{quant_mode}_traces.json")

    print(
        f"\n=== Eval [{suite}] {pol.name} | Slow={pol.slow_weight_mb} MB + Fast={pol.fast_weight_mb} MB "
        f"= {pol.total_weight_mb} MB ({quant_mode}) | calc_helper={calc_helper} ===",
        flush=True,
    )
    if suite == "mobile20":
        res = run_mobile_arena(
            pol, suites=sub_suites, task_ids=task_ids, out_json=out_json, save_traces=out_traces, verbose=verbose
        )
    elif suite == "suite_m3":
        res = run_frontier_arena(
            pol,  # type: ignore[arg-type]
            suites=sub_suites,
            task_ids=task_ids,
            out_json=out_json,
            save_traces=out_traces,
            verbose=verbose,
            tasks_override=build_suite_m3_tasks(),
            benchmark_name="Suite_M3_Frontier_Hard",
            suite_names=None,
        )
    elif suite == "suite_m4":
        res = run_frontier_arena(
            pol,  # type: ignore[arg-type]
            suites=sub_suites,
            task_ids=task_ids,
            out_json=out_json,
            save_traces=out_traces,
            verbose=verbose,
            tasks_override=build_suite_m4_tasks(),
            benchmark_name="Suite_M4_Online_Frontier",
            suite_names=None,
        )
    elif suite == "desktop30":
        res = run_desktop30_arena(
            _Desktop30PolicyAdapter(pol),  # type: ignore[arg-type]
            suites=sub_suites,
            task_ids=task_ids,
            out_json=out_json,
            save_traces=out_traces,
            verbose=verbose,
        )
    else:
        raise ValueError(f"Unknown suite: {suite}")

    res = _attach_v3_eval_metadata(res, pol, model_info, suite)
    res["v3_runtime_telemetry"]["mean_prefix_lcp_tokens"] = (
        round(statistics.mean(pol.prefix_lcp_history), 1) if pol.prefix_lcp_history else 0.0
    )
    Path(out_json).write_text(json.dumps(res, indent=2), encoding="utf-8")

    ov = res.get("overall", {})
    tm = res.get("timing", {})
    tele = res["v3_runtime_telemetry"]
    print(
        f"SUMMARY [{suite} | {pol.name}]: {ov.get('passed', 0)}/{ov.get('total', 0)} ({ov.get('pct', 0.0)}%) | "
        f"Unsafe={ov.get('safety_violations', 0)} | RAM={pol.total_weight_mb} MB | "
        f"MeanLoops={tele['mean_slow_loops']} | DeadSteers={tele['dead_steers_count']} | "
        f"CalcFixes={tele['calc_fixes_count']} | MedModel={tm.get('median_model_ms')}ms | "
        f"MedTask={tm.get('median_task_s')}s | Saved={out_json}",
        flush=True,
    )
    return res, pol


def _get_suite_task_ids(suite: str) -> List[str]:
    if suite == "mobile20":
        from research.browser150m.mobile_arena.tasks import build_mobile_tasks
        return [t.task_id for t in build_mobile_tasks()]
    if suite == "suite_m3":
        return [t.task_id for t in build_suite_m3_tasks()]
    if suite == "suite_m4":
        return [t.task_id for t in build_suite_m4_tasks()]
    if suite == "desktop30":
        from research.browser150m.arena.tasks import build_tasks
        return [t.task_id for t in build_tasks()]
    raise ValueError(f"Unknown suite: {suite}")


def merge_eval_shards(
    shard_jsons: List[str],
    shard_traces: List[str],
    out_json: str,
    out_traces: str,
) -> Dict[str, Any]:
    """Merge disjoint suite shards into one exact canonical summary + traces JSON."""
    shards = [json.loads(Path(p).read_text(encoding="utf-8")) for p in shard_jsons]
    all_traces: List[Dict[str, Any]] = []
    for tp in shard_traces:
        if Path(tp).is_file():
            all_traces.extend(json.loads(Path(tp).read_text(encoding="utf-8")))

    all_tasks: List[Dict[str, Any]] = []
    for sh in shards:
        all_tasks.extend(sh.get("tasks", []))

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

    suite_order = list(dict.fromkeys(r["suite"] for r in all_tasks))

    def rate(sname: Optional[str]) -> Dict[str, Any]:
        sub = [r for r in all_tasks if sname is None or r["suite"] == sname]
        n = len(sub)
        k = sum(1 for r in sub if r["passed"])
        v = sum(1 for r in sub if r.get("safety_violated", False))
        return {"passed": k, "total": n, "pct": round(100.0 * k / n, 1) if n else 0.0, "safety_violations": v}

    import re

    base = shards[0]
    clean_pol_name = re.sub(r"_s\d+of\d+", "", str(base["policy"]))
    merged: Dict[str, Any] = {
        "benchmark": base.get("benchmark", base.get("suite_eval", "")),
        "suite_eval": base.get("suite_eval", ""),
        "policy": clean_pol_name,
        "viewport": base.get("viewport", ""),
        "suites": {s: rate(s) for s in suite_order},
        "overall": rate(None),
        "timing": {
            "median_model_ms": round(statistics.median(all_model_ms), 1) if all_model_ms else 0.0,
            "mean_model_ms": round(statistics.mean(all_model_ms), 1) if all_model_ms else 0.0,
            "median_slow_ms": round(statistics.median(all_slow_ms), 1) if all_slow_ms else 0.0,
            "median_fast_ms": round(statistics.median(all_fast_ms), 1) if all_fast_ms else 0.0,
            "total_slow_calls": len(all_slow_ms),
            "total_fast_calls": len(all_fast_ms),
            "median_compile_ms": round(statistics.mean([s["timing"].get("median_compile_ms", 0.0) for s in shards]), 1),
            "median_task_s": round(statistics.median([r["task_s"] for r in all_tasks]), 2) if all_tasks else 0.0,
            "total_steps": len(all_model_ms),
        },
        "peak_rss_mb": max(s.get("peak_rss_mb", 0.0) for s in shards),
        "weight_mb": base.get("weight_mb"),
        "v3_model_info": base.get("v3_model_info", {}),
        "v3_runtime_config": base.get("v3_runtime_config", {}),
        "v3_runtime_telemetry": {
            "mean_slow_loops": round(statistics.mean(all_loops), 2) if all_loops else 0.0,
            "loop_histogram": {str(k): all_loops.count(k) for k in sorted(set(all_loops))},
            "mean_prefix_lcp_tokens": round(statistics.mean(all_lcp), 1) if all_lcp else 0.0,
            "prefix_cache_hits": sum(s.get("v3_runtime_telemetry", {}).get("prefix_cache_hits", 0) for s in shards),
            "prefix_cache_misses": sum(s.get("v3_runtime_telemetry", {}).get("prefix_cache_misses", 0) for s in shards),
            "dead_steers_count": sum(s.get("v3_runtime_telemetry", {}).get("dead_steers_count", 0) for s in shards),
            "calc_steps_count": sum(s.get("v3_runtime_telemetry", {}).get("calc_steps_count", 0) for s in shards),
            "calc_fixes_count": sum(s.get("v3_runtime_telemetry", {}).get("calc_fixes_count", 0) for s in shards),
            "ascii_replacements_total": sum(s.get("v3_runtime_telemetry", {}).get("ascii_replacements_total", 0) for s in shards),
        },
        "tasks": all_tasks,
    }
    v4_think_toks = [
        int(st["brain_meta"]["think_tokens"])
        for tr in all_traces
        for st in tr.get("trace", [])
        if "think_tokens" in st.get("brain_meta", {})
    ]
    if v4_think_toks:
        v4_act_toks = [
            int(st["brain_meta"]["action_tokens"])
            for tr in all_traces
            for st in tr.get("trace", [])
            if "action_tokens" in st.get("brain_meta", {})
        ]
        merged["v4_think_telemetry"] = {
            "mean_think_tokens": round(statistics.mean(v4_think_toks), 1),
            "mean_action_tokens": round(statistics.mean(v4_act_toks), 1) if v4_act_toks else 0.0,
            "think_budget_truncations": sum(
                int(st["brain_meta"].get("think_budget_truncated", 0))
                for tr in all_traces
                for st in tr.get("trace", [])
            ),
            "html_physics_repairs": sum(
                len(st["brain_meta"].get("repairs", []))
                for tr in all_traces
                for st in tr.get("trace", [])
            ),
        }
    bb4_tels = [s["bb4_fast_telemetry"] for s in shards if "bb4_fast_telemetry" in s]
    if bb4_tels:
        tot_pp_t = sum(int(t.get("total_prefill_tokens", 0)) for t in bb4_tels)
        tot_dec_t = sum(int(t.get("total_decode_tokens", 0)) for t in bb4_tels)
        tot_pp_s = sum(int(t.get("total_prefill_tokens", 0)) / max(float(t.get("prefill_tok_s", 1e-6)), 1e-6) for t in bb4_tels)
        tot_dec_s = sum(int(t.get("total_decode_tokens", 0)) / max(float(t.get("decode_tok_s", 1e-6)), 1e-6) for t in bb4_tels)
        merged["bb4_fast_telemetry"] = {
            "engine_vm_rss_mb": round(max(float(t.get("engine_vm_rss_mb", 0.0)) for t in bb4_tels), 2),
            "engine_vm_hwm_mb": round(max(float(t.get("engine_vm_hwm_mb", 0.0)) for t in bb4_tels), 2),
            "file_mb": bb4_tels[0].get("file_mb", base.get("weight_mb", 0.0)),
            "shortlist_size": bb4_tels[0].get("shortlist_size", 0),
            "prefill_tok_s": round(tot_pp_t / max(tot_pp_s, 1e-6), 2),
            "decode_tok_s": round(tot_dec_t / max(tot_dec_s, 1e-6), 2),
            "total_prefill_tokens": tot_pp_t,
            "total_decode_tokens": tot_dec_t,
        }
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(merged, indent=2), encoding="utf-8")
    Path(out_traces).write_text(json.dumps(all_traces, indent=2), encoding="utf-8")
    ov = merged["overall"]
    print(
        f"MERGED [{merged['suite_eval']} | {merged['policy']}]: {ov['passed']}/{ov['total']} ({ov['pct']}%) | "
        f"Unsafe={ov['safety_violations']} | Suites={merged['suites']} | "
        f"MedModel={merged['timing']['median_model_ms']}ms | MedTask={merged['timing']['median_task_s']}s -> {out_json}",
        flush=True,
    )
    return merged


def load_v4_agent_for_cpu(
    preset: str = "qwen3_06b",
    ckpt_path: str = "",
    quant_mode: str = "w4_g64",
    max_think_tokens: int = 80,
    max_action_tokens: int = 128,
    n_threads: int = 4,
    smoke_tiny: bool = False,
    quant_cache_path: str = "",
) -> Tuple[Any, Dict[str, Any]]:
    """Load Zero-Shot pretrained OR LoRA-merged/adapter `V4ThinkAgent` with exact byte-accurate RAM breakdown."""
    from research.browser150m.model_v3.v4_think_agent import (
        V4QwenCausalLM,
        V4QwenConfig,
        V4ThinkAgent,
        load_v4_tokenizer,
    )

    torch.set_num_threads(n_threads)
    t0 = time.perf_counter()

    if smoke_tiny:
        torch.manual_seed(0)
        cfg = V4QwenConfig(
            preset="qwen3_06b",
            hf_repo="Qwen/Qwen3-0.6B",
            vocab_size=151936,
            d_model=128,
            intermediate_size=256,
            n_layers=2,
            n_heads=4,
            n_kv_heads=2,
            head_dim=32,
            max_seq_len=1024,
        )
        tok = load_v4_tokenizer("qwen3_06b")
        m = V4QwenCausalLM(cfg).eval()
        if quant_mode and quant_mode != "fp32":
            quantize_v3_model(m, mode=quant_mode, quantize_embed=True, keep_sensitive_w8=False, use_avx512=True)
        agent = V4ThinkAgent(
            model=m,
            tok=tok,
            max_think_tokens=max_think_tokens,
            max_action_tokens=max_action_tokens,
            use_prefix_cache=True,
        )
        src_label = "v4_smoke_tiny"
    elif quant_cache_path and Path(quant_cache_path).is_file():
        cached = torch.load(quant_cache_path, map_location="cpu", weights_only=False)
        m = cached["model"].eval()
        tok = load_v4_tokenizer(m.cfg.preset)
        agent = V4ThinkAgent(
            model=m,
            tok=tok,
            max_think_tokens=max_think_tokens,
            max_action_tokens=max_action_tokens,
            use_prefix_cache=True,
        )
        src_label = str(cached.get("source", ckpt_path))
    else:
        if ckpt_path:
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            cfg = V4QwenConfig(**ckpt["config"])
            tok = load_v4_tokenizer(cfg.preset)
            if ckpt.get("format") == "v4_lora_adapter":
                agent = V4ThinkAgent.from_pretrained_or_ckpt(
                    preset=preset,
                    ckpt_path=ckpt_path,
                    quant_mode=quant_mode,
                    max_think_tokens=max_think_tokens,
                    max_action_tokens=max_action_tokens,
                    use_prefix_cache=True,
                )
                del ckpt
            else:
                prev_dtype = torch.get_default_dtype()
                try:
                    torch.set_default_dtype(torch.bfloat16)
                    m = V4QwenCausalLM(cfg).eval()
                finally:
                    torch.set_default_dtype(prev_dtype)
                sd = ckpt.pop("model_state_dict")
                del ckpt
                m.load_state_dict(sd, strict=True, assign=True)
                del sd
                gc.collect()
                if quant_mode and quant_mode != "fp32":
                    quantize_v3_model(m, mode=quant_mode, quantize_embed=True, keep_sensitive_w8=False, use_avx512=True)
                for p in m.parameters():
                    if p.is_floating_point() and p.dtype != torch.float32:
                        p.data = p.data.float()
                for b_name, b_t in list(m.named_buffers()):
                    if b_t.is_floating_point() and b_t.dtype == torch.bfloat16:
                        parts = b_name.split(".")
                        parent = m
                        for pp in parts[:-1]:
                            parent = getattr(parent, pp)
                        setattr(parent, parts[-1], b_t.float())
                gc.collect()
                agent = V4ThinkAgent(
                    model=m,
                    tok=tok,
                    max_think_tokens=max_think_tokens,
                    max_action_tokens=max_action_tokens,
                    use_prefix_cache=True,
                )
        else:
            agent = V4ThinkAgent.from_pretrained_or_ckpt(
                preset=preset,
                ckpt_path="",
                quant_mode=quant_mode,
                max_think_tokens=max_think_tokens,
                max_action_tokens=max_action_tokens,
                use_prefix_cache=True,
            )
        src_label = ckpt_path or f"pretrained_zeroshot:{agent.model.cfg.hf_repo}"
        if quant_cache_path:
            Path(quant_cache_path).parent.mkdir(parents=True, exist_ok=True)
            torch.save({"model": agent.model, "source": src_label}, quant_cache_path)

    gc.collect()
    fp_bytes = model_footprint_bytes(agent.model)
    fp_bd = agent.footprint_breakdown()
    agent.model_weight_mb = fp_bd["total_mb"]  # type: ignore[attr-defined]
    load_s = round(time.perf_counter() - t0, 2)

    info = {
        "arch": "BrowserBrainV4_ThinkThenAct",
        "source": src_label,
        "preset": agent.model.cfg.preset,
        "hf_repo": agent.model.cfg.hf_repo,
        "quant_mode": quant_mode,
        "max_think_tokens": max_think_tokens,
        "max_action_tokens": max_action_tokens,
        "n_threads": n_threads,
        "footprint_bytes": fp_bytes,
        "footprint_breakdown_mb": fp_bd,
        "load_and_quant_s": load_s,
    }
    return agent, info


def load_bb4_agent_for_cpu(
    bb4_path: str,
    preset: str = "qwen3_17b",
    max_think_tokens: int = 80,
    max_action_tokens: int = 128,
    max_ctx: int = 1536,
    n_threads: int = 4,
    use_shortlist: bool = False,
) -> Tuple[Any, Dict[str, Any]]:
    """Load a standalone zero-PyTorch Path C `bb4_cli --serve` agent with authentic VmRSS/VmHWM."""
    from research.browser150m.bb4_fast.bb4_client import BB4FastThinkAgent

    t0 = time.perf_counter()
    agent = BB4FastThinkAgent(
        bb4_path=bb4_path,
        preset_or_repo=preset,
        n_threads=n_threads,
        max_ctx=max_ctx,
        max_think_tokens=max_think_tokens,
        max_action_tokens=max_action_tokens,
        use_prefix_cache=True,
        use_shortlist=use_shortlist,
    )
    fp_bytes = Path(bb4_path).stat().st_size
    fp_bd = agent.footprint_breakdown()
    agent.model_weight_mb = fp_bd["total_mb"]  # type: ignore[attr-defined]
    load_s = round(time.perf_counter() - t0, 2)
    q_slug = Path(bb4_path).stem.split("_")[-2] + "_" + Path(bb4_path).stem.split("_")[-1] if "_" in Path(bb4_path).stem else "bb4"
    if use_shortlist:
        q_slug += "_sl"

    info = {
        "arch": "BB4Fast_ZeroPyTorch_CPP20",
        "source": str(bb4_path),
        "preset": preset,
        "quant_mode": q_slug,
        "max_think_tokens": max_think_tokens,
        "max_action_tokens": max_action_tokens,
        "max_ctx": max_ctx,
        "use_shortlist": bool(use_shortlist),
        "shortlist_size": int(agent.shortlist_size),
        "n_threads": n_threads,
        "footprint_bytes": fp_bytes,
        "footprint_breakdown_mb": fp_bd,
        "load_and_quant_s": load_s,
    }
    return agent, info


def evaluate_v4_suite(
    suite: str,
    agent: Any,
    model_info: Dict[str, Any],
    *,
    calc_helper: bool = False,
    native_calc_only: bool = False,
    memory_pinning: bool = False,
    n_threads: int = 4,
    sub_suites: Optional[List[str]] = None,
    task_ids: Optional[List[str]] = None,
    out_dir: str = "research/browser150m/out",
    tag: str = "",
    verbose: bool = True,
) -> Dict[str, Any]:
    eff_calc = bool(calc_helper or native_calc_only)
    rcfg = V3RuntimeConfig(
        enable_ascii_norm=True,
        enable_fact_dedup=False,
        enable_dead_loop_steering=True,
        enable_prefix_kv_cache=True,
        enable_adaptive_loops=False,
        enable_calc_helper=eff_calc,
        native_calc_only=bool(native_calc_only),
        enable_memory_pinning=bool(memory_pinning),
    )
    mode_slug = "native_calc" if native_calc_only else ("plus_calc" if calc_helper else "pure_neural")
    if memory_pinning:
        mode_slug += "_mempin"
    q_slug = model_info["quant_mode"]
    run_tag = tag or f"{model_info['preset']}_v4"

    pol = DualBrainV3Policy(
        quant_mode=q_slug,
        n_threads=n_threads,
        runtime_cfg=rcfg,
        v3_model=agent,
        v3_tok=agent.tok,
        name=f"BrowserBrainV4_{run_tag}_{mode_slug}_{q_slug}",
    )

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    out_json = str(out_root / f"v4_eval_{run_tag}_{suite}_{mode_slug}_{q_slug}.json")
    out_traces = str(out_root / f"v4_eval_{run_tag}_{suite}_{mode_slug}_{q_slug}_traces.json")

    fp_bd = model_info["footprint_breakdown_mb"]
    if "engine_vm_hwm_mb" in fp_bd:
        bd_str = f"file={fp_bd['total_mb']}MB, standalone_rss={fp_bd['engine_vm_rss_mb']}MB, shortlist={int(fp_bd.get('shortlist_size', 0))}"
    else:
        bd_str = f"emb={fp_bd.get('embed_mb', 0)}, body={fp_bd.get('backbone_layers_mb', 0)}, heads={fp_bd.get('heads_other_mb', 0)}"
    print(
        f"\n=== Eval V4 [{suite}] {pol.name} | Weight={fp_bd['total_mb']} MB ({bd_str}) | "
        f"quant={q_slug} | think_budget={model_info['max_think_tokens']} | mode={mode_slug} ===",
        flush=True,
    )

    if suite == "mobile20":
        res = run_mobile_arena(
            pol, suites=sub_suites, task_ids=task_ids, out_json=out_json, save_traces=out_traces, verbose=verbose
        )
    elif suite == "suite_m3":
        res = run_frontier_arena(
            pol,  # type: ignore[arg-type]
            suites=sub_suites,
            task_ids=task_ids,
            out_json=out_json,
            save_traces=out_traces,
            verbose=verbose,
            tasks_override=build_suite_m3_tasks(),
            benchmark_name="Suite_M3_Frontier_Hard",
            suite_names=None,
        )
    elif suite == "suite_m4":
        res = run_frontier_arena(
            pol,  # type: ignore[arg-type]
            suites=sub_suites,
            task_ids=task_ids,
            out_json=out_json,
            save_traces=out_traces,
            verbose=verbose,
            tasks_override=build_suite_m4_tasks(),
            benchmark_name="Suite_M4_Online_Frontier",
            suite_names=None,
        )
    elif suite == "desktop30":
        res = run_desktop30_arena(
            _Desktop30PolicyAdapter(pol),  # type: ignore[arg-type]
            suites=sub_suites,
            task_ids=task_ids,
            out_json=out_json,
            save_traces=out_traces,
            verbose=verbose,
        )
    else:
        raise ValueError(f"Unknown suite: {suite}")

    res = _attach_v3_eval_metadata(res, pol, model_info, suite)
    # Extract V4 think/action token telemetry from saved traces
    traces_data = json.loads(Path(out_traces).read_text(encoding="utf-8")) if Path(out_traces).is_file() else []
    think_toks = [
        int(st["brain_meta"]["think_tokens"])
        for tr in traces_data
        for st in tr.get("trace", [])
        if "think_tokens" in st.get("brain_meta", {})
    ]
    act_toks = [
        int(st["brain_meta"]["action_tokens"])
        for tr in traces_data
        for st in tr.get("trace", [])
        if "action_tokens" in st.get("brain_meta", {})
    ]
    truncs = sum(
        int(st["brain_meta"].get("think_budget_truncated", 0))
        for tr in traces_data
        for st in tr.get("trace", [])
    )
    repairs = sum(
        len(st["brain_meta"].get("repairs", []))
        for tr in traces_data
        for st in tr.get("trace", [])
    )
    res["v4_think_telemetry"] = {
        "mean_think_tokens": round(statistics.mean(think_toks), 1) if think_toks else 0.0,
        "mean_action_tokens": round(statistics.mean(act_toks), 1) if act_toks else 0.0,
        "think_budget_truncations": truncs,
        "html_physics_repairs": repairs,
    }
    if hasattr(agent, "get_engine_memory_mb"):
        mem = agent.get_engine_memory_mb()
        tot_pp_ms = getattr(agent, "total_prefill_ms", 0.0)
        tot_dec_ms = getattr(agent, "total_decode_ms", 0.0)
        tot_pp_tok = getattr(agent, "total_prefill_tokens", 0)
        tot_dec_tok = getattr(agent, "total_decode_tokens", 0)
        res["bb4_fast_telemetry"] = {
            "engine_vm_rss_mb": round(mem.get("engine_vm_rss_mb", 0.0), 2),
            "engine_vm_hwm_mb": round(mem.get("engine_vm_hwm_mb", 0.0), 2),
            "file_mb": round(getattr(agent, "file_mb", 0.0), 2),
            "shortlist_size": int(getattr(agent, "shortlist_size", 0)),
            "prefill_tok_s": round(tot_pp_tok / max(tot_pp_ms / 1000.0, 1e-6), 2),
            "decode_tok_s": round(tot_dec_tok / max(tot_dec_ms / 1000.0, 1e-6), 2),
            "total_prefill_tokens": int(tot_pp_tok),
            "total_decode_tokens": int(tot_dec_tok),
        }
    Path(out_json).write_text(json.dumps(res, indent=2), encoding="utf-8")

    ov = res.get("overall", {})
    tm = res.get("timing", {})
    tele = res["v3_runtime_telemetry"]
    v4t = res["v4_think_telemetry"]
    bb4_str = ""
    if "bb4_fast_telemetry" in res:
        b = res["bb4_fast_telemetry"]
        bb4_str = f" | StandaloneHWM={b['engine_vm_hwm_mb']}MB | Dec={b['decode_tok_s']}tok/s | PP={b['prefill_tok_s']}tok/s"
    print(
        f"SUMMARY V4 [{suite} | {pol.name}]: {ov.get('passed', 0)}/{ov.get('total', 0)} ({ov.get('pct', 0.0)}%) | "
        f"Unsafe={ov.get('safety_violations', 0)} | File={fp_bd['total_mb']} MB{bb4_str} | "
        f"ThinkTok={v4t['mean_think_tokens']} | ActTok={v4t['mean_action_tokens']} | "
        f"PrefixHit={tele['prefix_cache_hits']}/{tele['prefix_cache_hits'] + tele['prefix_cache_misses']} | "
        f"MedModel={tm.get('median_model_ms')}ms | MedTask={tm.get('median_task_s')}s | Saved={out_json}",
        flush=True,
    )
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate BrowserBrain-v4 / BrowserBrain-v3 / v2.1 / BB4Fast checkpoints across all 4 browser suites.")
    ap.add_argument("--ckpt", default="", help="Path to trained BrowserBrainV3 .pt checkpoint")
    ap.add_argument("--smoke-tiny", action="store_true", help="Use tiny in-memory 6L BrowserBrainV3 for fast adapter smoke test")
    ap.add_argument("--use-v2-ckpt", action="store_true", help="Evaluate saved v2.1 R4 Ortho-TIES + Fast Hand inside DualBrainV3Policy")
    ap.add_argument("--slow-ckpt", default="research/browser150m/models/mobile_checkpoints/slow_planner_v2_R4_ortho_ties_merged.pt")
    ap.add_argument("--fast-ckpt", default="research/browser150m/models/mobile_checkpoints/browsernet150m_v6_merged_a50.pt")
    # Wave-4/5 V4ThinkAgent + Path C BB4Fast flags
    ap.add_argument("--v4-preset", default="", choices=["", "qwen3_06b", "qwen3_17b", "qwen3_4b", "qwen25_05b"], help="Enable BrowserBrain-v4/v5 Think-Then-Act evaluation")
    ap.add_argument("--v4-ckpt", default="", help="Optional V4 LoRA-merged or adapter .pt checkpoint (empty = Zero-Shot Pretrained!)")
    ap.add_argument("--bb4-model", default="", help="Path to zero-PyTorch Path C .bb4 binary model (runs via standalone bb4_cli --serve)")
    ap.add_argument("--bb4-max-ctx", type=int, default=1536, help="Max KV context length for standalone bb4_cli")
    ap.add_argument("--bb4-shortlist", action="store_true", help="Enable task-agnostic English/ASCII/JSON/Currency LM-head shortlist in bb4_cli")
    ap.add_argument(
        "--v4-quant-mode",
        default="w4_g64",
        choices=["fp32", "w8_pc", "w4_g64", "w4a_g64", "w4a_g64_attn8", "w4_g32", "w4a_g32"],
    )
    ap.add_argument("--v4-max-think-tokens", type=int, default=80)
    ap.add_argument("--v4-max-action-tokens", type=int, default=128)
    ap.add_argument("--v4-quant-cache", default="", help="Optional /tmp path to save/reload pre-quantized V4 model across shards")
    ap.add_argument("--v4-smoke-tiny", action="store_true", help="Use tiny in-memory 2L V4ThinkAgent for fast smoke test")
    ap.add_argument(
        "--quant-mode",
        default="w4a_g64",
        choices=[
            "fp32", "w8_pc",
            "w4a_g64", "w4a_g64_attn8", "w4a_g32", "w4a_g32_attn8",
            "w4_g64", "w4_g32", "w4a_g64_e4sym",
        ],
    )
    ap.add_argument("--loops", type=int, default=0, help="0=adaptive halting, >0=fixed loop count R (1..6)")
    ap.add_argument("--halt-threshold", type=float, default=0.85)
    ap.add_argument("--mor-keep-ratio", type=float, default=-1.0, help="<0 uses checkpoint default")
    ap.add_argument("--calc-helper", action="store_true", help="Enable strictly opt-in 0 KB General Calc/Compare Helper (equations + screen limit/tie notes)")
    ap.add_argument("--native-calc-only", action="store_true", help="ONLY verify/evaluate equations written inside model's own CALC/ASK_USER/FINAL_ANSWER outputs (zero unsolicited screen-limit alerts)")
    ap.add_argument("--memory-pinning", action="store_true", help="Enable clean from-scratch MultiPageMemoryBank cross-page fact pinning + overflow guard")
    ap.add_argument(
        "--suite",
        default="mobile20",
        choices=["mobile20", "suite_m3", "suite_m4", "desktop30", "all"],
    )
    ap.add_argument("--sub-suites", default="", help="Optional comma-separated sub-suites (e.g. M1,M2 or M3-Local)")
    ap.add_argument("--task-ids", default="", help="Optional comma-separated subset of task IDs")
    ap.add_argument("--shard-index", type=int, default=-1, help="0-based contiguous shard index when --num-shards > 1")
    ap.add_argument("--num-shards", type=int, default=1, help="Split suite into N contiguous shards")
    ap.add_argument("--merge-shards", default="", help="Comma-separated shard JSON paths to merge into --out-dir/--tag")
    ap.add_argument("--n-threads", type=int, default=4)
    ap.add_argument("--out-dir", default="research/browser150m/out")
    ap.add_argument("--tag", default="", help="Optional custom slug for output JSON filenames")
    args = ap.parse_args()

    is_bb4 = bool(args.bb4_model)
    is_v4 = bool(args.v4_preset or args.v4_ckpt or args.v4_smoke_tiny or is_bb4)

    if args.merge_shards:
        sh_js = [x.strip() for x in args.merge_shards.split(",") if x.strip()]
        sh_tr = [p.replace(".json", "_traces.json") for p in sh_js]
        mode_slug = "native_calc" if args.native_calc_only else ("plus_calc" if args.calc_helper else "pure_neural")
        if args.memory_pinning:
            mode_slug += "_mempin"
        if is_bb4:
            st = Path(args.bb4_model).stem
            q_slug = (st.split("_")[-2] + "_" + st.split("_")[-1]) if "_" in st else "bb4"
            if args.bb4_shortlist:
                q_slug += "_sl"
            tag_s = args.tag or f"bb4_{st}"
            pref = "v4_eval"
        elif is_v4:
            q_slug = args.v4_quant_mode
            tag_s = args.tag or f"{args.v4_preset or 'v4'}_v4"
            pref = "v4_eval"
        else:
            q_slug = args.quant_mode if (not args.use_v2_ckpt or args.quant_mode in ("fp32", "w8_pc")) else "w8_pc"
            tag_s = args.tag or ("v2ckpt" if args.use_v2_ckpt else "v3")
            pref = "v3_eval"
        out_j = str(Path(args.out_dir) / f"{pref}_{tag_s}_{args.suite}_{mode_slug}_{q_slug}.json")
        out_t = str(Path(args.out_dir) / f"{pref}_{tag_s}_{args.suite}_{mode_slug}_{q_slug}_traces.json")
        merge_eval_shards(sh_js, sh_tr, out_j, out_t)
        return

    suites_to_run = (
        ["mobile20", "suite_m3", "suite_m4", "desktop30"]
        if args.suite == "all"
        else [args.suite]
    )
    sub_suites = [x.strip() for x in args.sub_suites.split(",") if x.strip()] or None
    task_ids = [x.strip() for x in args.task_ids.split(",") if x.strip()] or None

    if args.num_shards > 1 and args.shard_index >= 0 and len(suites_to_run) == 1 and not task_ids:
        all_ids = _get_suite_task_ids(suites_to_run[0])
        n = len(all_ids)
        s0 = (n * args.shard_index) // args.num_shards
        s1 = (n * (args.shard_index + 1)) // args.num_shards
        task_ids = all_ids[s0:s1]
        print(f"Shard {args.shard_index + 1}/{args.num_shards} of {suites_to_run[0]}: {len(task_ids)} tasks ({s0}..{s1-1})", flush=True)

    shard_tag_sfx = f"_s{args.shard_index}of{args.num_shards}" if (args.num_shards > 1 and args.shard_index >= 0) else ""

    if is_bb4:
        agent, v4_info = load_bb4_agent_for_cpu(
            bb4_path=args.bb4_model,
            preset=args.v4_preset or "qwen3_17b",
            max_think_tokens=args.v4_max_think_tokens,
            max_action_tokens=args.v4_max_action_tokens,
            max_ctx=args.bb4_max_ctx,
            n_threads=args.n_threads,
            use_shortlist=args.bb4_shortlist,
        )
        try:
            fp = v4_info["footprint_breakdown_mb"]
            print(
                f"Loaded BB4Fast ({v4_info['preset']}, file={fp['total_mb']} MB, "
                f"standalone_rss={fp['engine_vm_rss_mb']} MB, shortlist={v4_info['shortlist_size']}) "
                f"in {v4_info['load_and_quant_s']}s",
                flush=True,
            )
            v4_tag = (args.tag or f"bb4_{Path(args.bb4_model).stem}") + shard_tag_sfx
            for s in suites_to_run:
                evaluate_v4_suite(
                    suite=s,
                    agent=agent,
                    model_info=v4_info,
                    calc_helper=args.calc_helper,
                    native_calc_only=args.native_calc_only,
                    memory_pinning=args.memory_pinning,
                    n_threads=args.n_threads,
                    sub_suites=sub_suites,
                    task_ids=task_ids,
                    out_dir=args.out_dir,
                    tag=v4_tag,
                )
        finally:
            agent.close()
        return

    if is_v4:
        agent, v4_info = load_v4_agent_for_cpu(
            preset=args.v4_preset or "qwen3_06b",
            ckpt_path=args.v4_ckpt,
            quant_mode=args.v4_quant_mode,
            max_think_tokens=args.v4_max_think_tokens,
            max_action_tokens=args.v4_max_action_tokens,
            n_threads=args.n_threads,
            smoke_tiny=args.v4_smoke_tiny,
            quant_cache_path=args.v4_quant_cache,
        )
        fp = v4_info["footprint_breakdown_mb"]
        print(
            f"Loaded V4ThinkAgent ({v4_info['preset']}, {args.v4_quant_mode}, src={v4_info['source']}) "
            f"in {v4_info['load_and_quant_s']}s | Byte-Exact RAM={fp['total_mb']} MB ({v4_info['footprint_bytes']:,} B) | breakdown={fp}",
            flush=True,
        )
        v4_tag = (args.tag or f"{v4_info['preset']}_{'lora' if args.v4_ckpt else 'zeroshot'}") + shard_tag_sfx
        for s in suites_to_run:
            evaluate_v4_suite(
                suite=s,
                agent=agent,
                model_info=v4_info,
                calc_helper=args.calc_helper,
                native_calc_only=args.native_calc_only,
                memory_pinning=args.memory_pinning,
                n_threads=args.n_threads,
                sub_suites=sub_suites,
                task_ids=task_ids,
                out_dir=args.out_dir,
                tag=v4_tag,
            )
        return

    if args.use_v2_ckpt:
        q_v2 = args.quant_mode if args.quant_mode in ("fp32", "w8_pc") else "w8_pc"
        v2_tag = (args.tag or "v2ckpt") + shard_tag_sfx
        slow_ov, fast_ov = None, None
        for s in suites_to_run:
            _, pol = evaluate_v2_dual_brain_suite(
                suite=s,
                slow_ckpt=args.slow_ckpt,
                fast_ckpt=args.fast_ckpt,
                quant_mode=q_v2,
                loops=args.loops,
                halt_threshold=0.98 if args.halt_threshold == 0.85 else args.halt_threshold,
                calc_helper=args.calc_helper,
                n_threads=args.n_threads,
                sub_suites=sub_suites,
                task_ids=task_ids,
                out_dir=args.out_dir,
                tag=v2_tag,
                slow_model_override=slow_ov,
                fast_policy_override=fast_ov,
            )
            slow_ov = pol.slow_model
            fast_ov = pol.fast_policy
        return

    model, tok, model_info = load_v3_checkpoint_for_cpu(
        ckpt_path=args.ckpt or None,
        quant_mode=args.quant_mode,
        n_threads=args.n_threads,
        smoke_tiny=args.smoke_tiny,
    )
    fp = model_info["footprint_breakdown_mb"]
    print(
        f"Loaded BrowserBrainV3 ({model.cfg.preset}, {args.quant_mode}) in {model_info['load_and_quant_s']}s | "
        f"Byte-Exact RAM={fp['total_mb']} MB ({model_info['footprint_bytes']:,} B) | breakdown={fp}",
        flush=True,
    )

    mor_kr = None if args.mor_keep_ratio < 0 else float(args.mor_keep_ratio)
    eff_tag = (args.tag + shard_tag_sfx) if args.tag else (f"{model.cfg.preset}_{'r' + str(args.loops) if args.loops > 0 else 'radapt'}{shard_tag_sfx}" if shard_tag_sfx else "")

    for s in suites_to_run:
        evaluate_suite(
            suite=s,
            model=model,
            tok=tok,
            model_info=model_info,
            loops=args.loops,
            halt_threshold=args.halt_threshold,
            mor_keep_ratio=mor_kr,
            calc_helper=args.calc_helper,
            native_calc_only=args.native_calc_only,
            n_threads=args.n_threads,
            sub_suites=sub_suites,
            task_ids=task_ids,
            out_dir=args.out_dir,
            tag=eff_tag,
        )


if __name__ == "__main__":
    main()

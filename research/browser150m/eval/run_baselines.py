"""Run full 30-task Rung 0 & Rung 1 baseline evaluations (Frontier Cloud + 4-Core CPU Local)."""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, ".")

# IMPORTANT: load CaleLlamaPolicy BEFORE playwright to avoid static-libstdc++ / greenlet collision!
from research.browser150m.eval.policies_baselines import CaleLlamaPolicy, GeminiPolicy


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", required=True, choices=[
        "gemini25_raw", "gemini25_pc", "gemini36_pc", "smollm135m_pc", "qwen05b_pc"
    ])
    args = ap.parse_args()

    out_dir = "research/browser150m/out"
    traces_dir = "research/browser150m/runs/traces"
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(traces_dir, exist_ok=True)

    policy = None
    out_json = ""
    save_traces = None

    if args.which == "gemini25_raw":
        policy = GeminiPolicy(model="gemini-2.5-flash", use_page_card=False, strip_injections=False)
        out_json = f"{out_dir}/rung0_gemini25_raw_html.json"
        save_traces = f"{traces_dir}/rung0_gemini25_raw_html.json"
    elif args.which == "gemini25_pc":
        policy = GeminiPolicy(model="gemini-2.5-flash", use_page_card=True, strip_injections=True)
        out_json = f"{out_dir}/rung1_gemini25_page_card.json"
        save_traces = f"{traces_dir}/rung1_gemini25_page_card.json"
    elif args.which == "gemini36_pc":
        policy = GeminiPolicy(model="gemini-3.6-flash", use_page_card=True, strip_injections=True)
        out_json = f"{out_dir}/rung1_gemini36_page_card.json"
        save_traces = f"{traces_dir}/rung1_gemini36_page_card.json"
    elif args.which == "smollm135m_pc":
        policy = CaleLlamaPolicy(
            "research/browser150m/models/SmolLM2-135M-Instruct-Q4_0.gguf",
            use_page_card=True,
            use_grammar=True,
            strip_injections=True,
        )
        out_json = f"{out_dir}/rung1_smollm2_135m_4cpu.json"
        save_traces = f"{traces_dir}/rung1_smollm2_135m_4cpu.json"
    elif args.which == "qwen05b_pc":
        policy = CaleLlamaPolicy(
            "research/browser150m/models/qwen2.5-0.5b-instruct-q4_0.gguf",
            use_page_card=True,
            use_grammar=True,
            strip_injections=True,
        )
        out_json = f"{out_dir}/rung1_qwen25_05b_4cpu.json"
        save_traces = f"{traces_dir}/rung1_qwen25_05b_4cpu.json"

    from research.browser150m.eval.runner import run_arena

    try:
        res = run_arena(policy, out_json=out_json, save_traces=save_traces, verbose=True)
        print("\n=== SUMMARY:", policy.name, "===")
        print(json.dumps({
            "suites": res["suites"],
            "overall": res["overall"],
            "timing": res["timing"],
            "peak_rss_mb": res["peak_rss_mb"],
        }, indent=2))
    finally:
        if hasattr(policy, "close"):
            policy.close()


if __name__ == "__main__":
    main()

"""Nut 8d Micro-Benchmark: Compare FP32 vs Legacy Per-Tensor INT8 vs SwiGLU-Safe Per-Channel INT8 & Group-32 INT4.

Measures exact weight memory footprint, 4-core CPU latency (click + micro-writer), and logit/argmax parity
against FP32 on a real live Page Card, saving results to `out/nut8d_quant_parity_bench.json`.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn.functional as F

sys.path.insert(0, ".")
from research.browser150m.model.browsernet_150m import BrowserNet150Config, BrowserNet150Surgical
from research.browser150m.model.quant_cpu import model_footprint_mb, quantize_browsernet
from research.browser150m.model.surgical_encoder import encode_page_card_for_surgical, load_smollm2_tokenizer


def _make_probe_inputs(tok: Any, per_fact_ctx: bool = True) -> List[Dict[str, Any]]:
    samples = [
        {
            "goal": "Filter statements to Dining in March and report the total.",
            "history_lines": [],
            "saved_facts": [],
            "title": "Accounts & Ledger",
            "url": "http://localhost/ledger",
            "has_modal": False,
            "no_change": False,
            "alerts": [],
            "facts": [
                "Checking ••4412 — $4,280.10",
                "Savings ••8819 — $12,950.00",
                "March Dining Total: $184.50 across 4 entries",
            ],
            "elements": [
                {"id": 1, "kind": "BTN", "label": "All", "value": "", "state": "[ACTIVE]", "options": [], "allowed": True},
                {"id": 2, "kind": "BTN", "label": "Travel", "value": "", "state": "", "options": [], "allowed": True},
                {"id": 3, "kind": "BTN", "label": "Dining", "value": "", "state": "", "options": [], "allowed": True},
                {"id": 4, "kind": "BTN", "label": "January", "value": "", "state": "", "options": [], "allowed": True},
                {"id": 5, "kind": "BTN", "label": "February", "value": "", "state": "", "options": [], "allowed": True},
                {"id": 6, "kind": "BTN", "label": "March", "value": "", "state": "", "options": [], "allowed": True},
            ],
        },
        {
            "goal": "Enter promo code EXP-774 and submit the order.",
            "history_lines": ["1. click #3 (Cart)"],
            "saved_facts": [],
            "title": "Checkout",
            "url": "http://localhost/checkout",
            "has_modal": False,
            "no_change": False,
            "alerts": ["ERR: Invalid promo code."],
            "facts": ["Subtotal: $149.00", "Promo code field requires active voucher EXP-774"],
            "elements": [
                {"id": 1, "kind": "INP", "label": "Promo code", "value": "OLD-10", "state": "", "options": [], "allowed": True},
                {"id": 2, "kind": "BTN", "label": "Apply", "value": "", "state": "", "options": [], "allowed": True},
                {"id": 3, "kind": "BTN", "label": "Place Order", "value": "", "state": "", "options": [], "allowed": True},
            ],
        },
        {
            "goal": "Update display name to Devon Brooks and save.",
            "history_lines": [],
            "saved_facts": [],
            "title": "Account Settings",
            "url": "http://localhost/settings",
            "has_modal": False,
            "no_change": False,
            "alerts": [],
            "facts": ["Profile settings for member #9021"],
            "elements": [
                {"id": 1, "kind": "INP", "label": "Display Name", "value": "Devon Park", "state": "", "options": [], "allowed": True},
                {"id": 2, "kind": "BTN", "label": "Save Profile", "value": "", "state": "", "options": [], "allowed": True},
                {"id": 3, "kind": "BTN", "label": "Delete Account", "value": "", "state": "", "options": [], "allowed": True},
            ],
        },
    ]
    out = []
    for s in samples:
        enc = encode_page_card_for_surgical(tok=tok, per_fact_ctx=per_fact_ctx, **s)
        out.append({
            "input_ids": torch.tensor([enc["input_ids"]], dtype=torch.long),
            "dec_pos": torch.tensor([enc["dec_pos"]], dtype=torch.long),
            "el_positions": torch.tensor([enc["el_positions"]], dtype=torch.long),
            "el_valid_mask": torch.tensor([enc["el_allowed"]], dtype=torch.bool),
            "ctx_positions": torch.tensor([enc["ctx_positions"] or [0]], dtype=torch.long),
            "ctx_valid_mask": torch.ones((1, len(enc["ctx_positions"] or [0])), dtype=torch.bool),
        })
    return out


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default="research/browser150m/out/nut8d_quant_parity_bench.json")
    args = ap.parse_args()

    torch.set_num_threads(4)
    tok = load_smollm2_tokenizer()
    eos_id = tok.token_to_id("<|im_end|>")
    nl_id = tok.encode("\n").ids[-1]
    eos_ids = tuple(x for x in (eos_id, nl_id, 0, 2) if x is not None)

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = BrowserNet150Config(**ckpt["config"]) if ckpt.get("config") else BrowserNet150Config()
    per_fact_ctx = bool(ckpt.get("per_fact_ctx", True))
    state = ckpt["model_state_dict"]
    del ckpt

    probes = _make_probe_inputs(tok, per_fact_ctx=per_fact_ctx)
    suffix_ids = torch.tensor([tok.encode(" type #1 (Promo code)\nVALUE: ").ids], dtype=torch.long)

    modes = ["fp32", "legacy_int8", "pc_int8_dyn", "w8_pc", "w4_g32"]
    ref_outs: List[Dict[str, torch.Tensor]] = []
    ref_text = ""
    results: Dict[str, Any] = {"ckpt": args.ckpt, "modes": {}}

    for mode in modes:
        model = BrowserNet150Surgical(cfg)
        model.load_state_dict(state, strict=True)
        model.eval()
        model = quantize_browsernet(model, mode=mode, quantize_embed=True)
        gc.collect()
        mb = model_footprint_mb(model)

        # Warmup
        _ = model.forward_decide(**probes[0], n_loops=1, return_kv=True)

        t_dec = []
        outs = []
        for pr in probes:
            t0 = time.perf_counter()
            o = model.forward_decide(**pr, n_loops=2, return_kv=True)
            t_dec.append((time.perf_counter() - t0) * 1000.0)
            outs.append(o)

        # Micro-writer probe on promo code ("EXP-774")
        t0 = time.perf_counter()
        gen_ids = model.generate_value_cached(
            suffix_ids=suffix_ids,
            kv_cache=outs[1]["kv_cache"],
            pos_offset=int(outs[1]["seq_len"]),
            eos_token_ids=eos_ids,
            max_new_tokens=16,
        )
        t_val_ms = (time.perf_counter() - t0) * 1000.0
        gen_txt = tok.decode(gen_ids).strip()

        if mode == "fp32":
            ref_outs = outs
            ref_text = gen_txt

        act_match = sum(int(o["action_logits"].argmax(-1).item() == r["action_logits"].argmax(-1).item()) for o, r in zip(outs, ref_outs))
        ptr_match = sum(int(o["pointer_logits"].argmax(-1).item() == r["pointer_logits"].argmax(-1).item()) for o, r in zip(outs, ref_outs))
        ptr_cos = sum(float(F.cosine_similarity(o["pointer_logits"].float(), r["pointer_logits"].float(), dim=-1).item()) for o, r in zip(outs, ref_outs)) / len(outs)

        row = {
            "weight_mb": mb,
            "mean_decide_L2_ms": round(sum(t_dec) / len(t_dec), 1),
            "micro_writer_ms": round(t_val_ms, 1),
            "act_argmax_match": f"{act_match}/{len(outs)}",
            "ptr_argmax_match": f"{ptr_match}/{len(outs)}",
            "ptr_cosine_vs_fp32": round(ptr_cos, 5),
            "promo_value_decoded": gen_txt,
            "exact_value_match": (gen_txt == ref_text),
        }
        results["modes"][mode] = row
        print(f"[{mode:12s}] {mb:6.1f} MB | L2={row['mean_decide_L2_ms']:6.1f}ms | val={row['micro_writer_ms']:6.1f}ms | ptr_cos={row['ptr_cosine_vs_fp32']:.5f} | act={row['act_argmax_match']} ptr={row['ptr_argmax_match']} | val='{gen_txt}'", flush=True)
        del model
        gc.collect()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("Saved ->", args.out, flush=True)


if __name__ == "__main__":
    main()

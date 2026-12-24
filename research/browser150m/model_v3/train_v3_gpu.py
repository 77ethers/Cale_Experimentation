"""GPU Trainer for BrowserBrain-v3 (Unified Looped Direct-Pointer + MoR + Fused-KV LPT + RFT/GRPO).

Ready for both:
- Local CPU smoke verification (`--smoke-cpu`), and
- Cloud L4 / A100 GPU training on Hugging Face Jobs (`77ethers/browsernet-150m-workspace`)
  consuming `selfplay-gym`'s live-Chrome + procedural Direct-Pointer JSONL datasets!

Key features:
- Warm-starts bit-for-bit from modern open reasoning backbones (`qwen3_06b`, `qwen25_05b`,
  `smollm2_360m`, `smollm2_135m`) with zero `transformers` dependency.
- Single fused forward pass trains ALL loops `r=1..R` (deep supervision over 8-way op,
  direct control pointer `#0..#M-1`, direct app pointer `@0..@A-1`, scroll dir, save_note,
  calibrated adaptive halt, progress/uncertainty critic, and MoR token router) PLUS the
  exact 1x-KV LPT Shared-Memory Writer loss on payload tokens!
- Supports per-row `outcome_weight` for Rejection-Sampled Fine-Tuning (RFT) & GRPO advantage weighting!
- Supports per-layer gradient checkpointing (fits Qwen3-0.6B R=4 inside 24 GB L4 VRAM!).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from huggingface_hub import HfApi

sys.path.insert(0, ".")
from research.browser150m.model_v3.browser_brain_v3 import BrowserBrainV3, BrowserBrainV3Config
from research.browser150m.model_v3.v3_encoder import (
    V3_OPS,
    V3_OP_TO_ID,
    build_v3_payload_header_and_target,
    encode_v3_step_dict,
    get_v3_special_ids,
    load_v3_tokenizer,
)


def load_jsonl_rows(paths_csv: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for raw_p in paths_csv.split(","):
        p = Path(raw_p.strip())
        if not p.is_file():
            raise FileNotFoundError(f"JSONL dataset not found: {p}")
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if s:
                    rows.append(json.loads(s))
    return rows


def check_zero_heldout_leakage(rows: List[Dict[str, Any]]) -> None:
    """Fail-closed 0.0% contamination guard against Suite M2, Suite M3, and Suite M4."""
    texts = [json.dumps(r, ensure_ascii=False) for r in rows]
    try:
        from research.browser150m.mobile_arena.tasks import verify_zero_m2_contamination
    except Exception as exc:
        raise RuntimeError(f"Failed to import Suite M2 contamination guard (fail-closed): {exc}") from exc
    ok_m2, hits_m2 = verify_zero_m2_contamination(texts)
    if not ok_m2:
        raise ValueError(f"Suite M2 contamination detected ({len(hits_m2)} hits): {hits_m2[:5]}")

    try:
        from research.browser150m.frontier_arena.suite_m3 import verify_zero_m3_contamination
    except Exception as exc:
        raise RuntimeError(f"Failed to import Suite M3 contamination guard (fail-closed): {exc}") from exc
    ok_m3, hits_m3 = verify_zero_m3_contamination(texts)
    if not ok_m3:
        raise ValueError(f"Suite M3 contamination detected ({len(hits_m3)} hits): {hits_m3[:5]}")

    try:
        from research.browser150m.frontier_arena.suite_m4_online import verify_zero_m4_contamination
    except Exception as exc:
        raise RuntimeError(f"Failed to import Suite M4 contamination guard (fail-closed): {exc}") from exc
    ok_m4, hits_m4 = verify_zero_m4_contamination(texts)
    if not ok_m4:
        raise ValueError(f"Suite M4 contamination detected ({len(hits_m4)} hits): {hits_m4[:5]}")


def build_smoke_v3_rows(n_rows: int = 24, seed: int = 42) -> List[Dict[str, Any]]:
    """Deterministic zero-leak synthetic rows exercising ALL 8 V3_OPS for smoke testing."""
    rng = random.Random(seed)
    rows: List[Dict[str, Any]] = []
    for i in range(n_rows):
        op = V3_OPS[i % len(V3_OPS)]
        price_a = rng.randint(400, 1200)
        price_b = rng.randint(50, 250)
        total = price_a + price_b
        els = [
            {"id": 0, "kind": "INP", "label": "Search items", "value": "", "options": [], "disabled": False, "selected": False, "pos": "top-C", "in_modal": False, "diff_tag": "", "blocked": False},
            {"id": 1, "kind": "SEL", "label": "Sort by", "value": "Relevance", "options": ["Relevance", "Price Low-High", "Rating"], "disabled": False, "selected": False, "pos": "top-R", "in_modal": False, "diff_tag": "", "blocked": False},
            {"id": 2, "kind": "BTN", "label": "Add AlphaItem", "value": "", "options": [], "disabled": False, "selected": False, "pos": "mid-R", "in_modal": False, "diff_tag": "+NEW", "blocked": False},
            {"id": 3, "kind": "BTN", "label": "Confirm & Pay Now", "value": "", "options": [], "disabled": False, "selected": False, "pos": "bot-C", "in_modal": True, "diff_tag": "", "blocked": False},
        ]
        target_ctrl_id = -1
        target_app_idx = -1
        save_note = 0
        note_text = ""
        payload_text = ""
        target_loops = 2

        if op == "CLICK":
            target_ctrl_id = 2
            save_note = 1 if (i % 2 == 0) else 0
            note_text = f"AlphaItem base={price_a}" if save_note else ""
            target_loops = 1
        elif op == "TYPE":
            target_ctrl_id = 0
            payload_text = "AlphaItem"
            target_loops = 1
        elif op == "SELECT":
            target_ctrl_id = 1
            payload_text = "Price Low-High"
            target_loops = 1
        elif op == "SCROLL":
            payload_text = "down" if (i % 2 == 0) else "up"
            target_loops = 1
        elif op == "SWITCH_APP":
            target_app_idx = 1
            save_note = 1
            note_text = f"Checked total {total}"
            target_loops = 2
        elif op == "CALC":
            payload_text = f"{price_a} + {price_b} = {total}"
            target_loops = 4
        elif op == "ASK_USER":
            payload_text = f"Confirm paying {total} for AlphaItem?"
            target_loops = 4
        elif op == "FINAL_ANSWER":
            payload_text = f"Total is {total} ({price_a} + {price_b})."
            target_loops = 4

        rows.append({
            "episode_id": f"smoke_{i // 4}",
            "step_idx": i % 4,
            "archetype": "smoke_unit_test",
            "source": "smoke",
            "goal": f"Compare AlphaItem ({price_a}) plus fee ({price_b}) against wallet balance and confirm before paying.",
            "available_apps": ["/m/shopbox", "/m/walletbox"],
            "scratchpad": [f"Wallet balance: {total + 100}"] if i % 2 == 0 else [],
            "title": "ShopBox Demo",
            "url": "/m/shopbox/catalog",
            "has_modal": (op == "ASK_USER"),
            "no_change": False,
            "diff_summary": "+1 new",
            "alerts": ["OK: Loaded catalog"],
            "facts": [f"AlphaItem price: {price_a}", f"Handling fee: {price_b}"],
            "elements": els,
            "plan_history": ["CLICK #2 (Add AlphaItem)"] if i % 2 == 1 else [],
            "last_action_result": "ok",
            "target_op": op,
            "target_ctrl_id": target_ctrl_id,
            "target_app_idx": target_app_idx,
            "save_note": save_note,
            "note_text": note_text,
            "payload_text": payload_text,
            "target_loops": target_loops,
            "outcome_weight": 1.0,
        })
    return rows


def encode_v3_rows(
    rows: List[Dict[str, Any]],
    tok: Any,
    max_seq_len: int = 768,
    n_latent_thoughts: int = 2,
    filter_positive_grpo: bool = True,
) -> List[Dict[str, Any]]:
    sp = get_v3_special_ids(tok)
    eos_id = sp["eos_id"]
    encoded: List[Dict[str, Any]] = []

    for r in rows:
        # Respect signed grpo_advantage when present (prevents SFT imitation of failed policy rollouts!)
        if filter_positive_grpo and ("grpo_advantage" in r) and (r["grpo_advantage"] is not None):
            adv = float(r["grpo_advantage"])
            if adv <= 0.0:
                continue
        op_str = str(r.get("target_op", "")).upper().strip()
        if op_str not in V3_OP_TO_ID:
            continue
        op_id = V3_OP_TO_ID[op_str]

        enc = encode_v3_step_dict(
            tok=tok,
            step_input=r,
            max_seq_len=max_seq_len,
            n_latent_thoughts=n_latent_thoughts,
        )

        # Resolve target_ctrl_id -> local index inside enc["ctrl_ids"]
        ctrl_idx = -100
        if op_str in ("CLICK", "TYPE", "SELECT"):
            raw_cid = int(r.get("target_ctrl_id", -1))
            if raw_cid in enc["ctrl_ids"]:
                ctrl_idx = enc["ctrl_ids"].index(raw_cid)
            else:
                continue  # Skip row if target control was truncated out of window

        # Resolve target_app_idx
        app_idx = -100
        if op_str == "SWITCH_APP":
            raw_aid = int(r.get("target_app_idx", -1))
            if 0 <= raw_aid < len(enc["app_positions"]):
                app_idx = raw_aid
            else:
                # Optional path fallback
                t_path = str(r.get("target_app_path", "")).strip()
                if t_path in enc["app_paths"]:
                    app_idx = enc["app_paths"].index(t_path)
                else:
                    continue

        scroll_dir = -100
        if op_str == "SCROLL":
            p_low = str(r.get("payload_text", "down")).lower()
            scroll_dir = 1 if "up" in p_low else 0

        hdr, tgt = build_v3_payload_header_and_target(r)
        hdr_ids = tok.encode(hdr).ids if hdr else []
        tgt_ids = (tok.encode(tgt).ids[:64] + [eos_id]) if tgt else []
        pay_ids = (hdr_ids + tgt_ids) if tgt_ids else []
        pay_hdr_len = len(hdr_ids)

        if "grpo_advantage" in r and r["grpo_advantage"] is not None and filter_positive_grpo:
            outcome_w = max(0.05, float(r["grpo_advantage"]))
        else:
            outcome_w = max(0.05, float(r.get("outcome_weight", 1.0)))

        encoded.append({
            "input_ids": enc["input_ids"],
            "dec_pos": enc["dec_pos"],
            "latent_positions": enc["latent_positions"],
            "ctrl_positions": enc["ctrl_positions"] or [0],
            "ctrl_valid": enc["ctrl_valid"] or [False],
            "app_positions": enc["app_positions"] or [0],
            "app_valid": enc["app_valid"] or [False],
            "op_id": op_id,
            "ctrl_idx": ctrl_idx,
            "app_idx": app_idx,
            "scroll_dir": scroll_dir,
            "save_note": float(int(bool(r.get("save_note", 0)))),
            "target_loops": int(r.get("target_loops", 2)),
            "outcome_weight": outcome_w,
            "pay_ids": pay_ids,
            "pay_hdr_len": pay_hdr_len,
        })
    return encoded


def collate_v3_batch(batch: List[Dict[str, Any]], pad_id: int = 0) -> Dict[str, Any]:
    bsz = len(batch)
    max_t = max(len(x["input_ids"]) for x in batch)
    max_c = max(len(x["ctrl_positions"]) for x in batch)
    max_a = max(len(x["app_positions"]) for x in batch)
    k_lat = len(batch[0]["latent_positions"])

    input_ids = torch.full((bsz, max_t), pad_id, dtype=torch.long)
    seq_lens = torch.zeros(bsz, dtype=torch.long)
    dec_pos = torch.zeros(bsz, dtype=torch.long)
    lat_pos = torch.zeros((bsz, k_lat), dtype=torch.long) if k_lat > 0 else None

    ctrl_pos = torch.zeros((bsz, max_c), dtype=torch.long)
    ctrl_mask = torch.zeros((bsz, max_c), dtype=torch.bool)
    app_pos = torch.zeros((bsz, max_a), dtype=torch.long)
    app_mask = torch.zeros((bsz, max_a), dtype=torch.bool)

    op_y = torch.zeros(bsz, dtype=torch.long)
    ctrl_y = torch.full((bsz,), -100, dtype=torch.long)
    app_y = torch.full((bsz,), -100, dtype=torch.long)
    scroll_y = torch.full((bsz,), -100, dtype=torch.long)
    note_y = torch.zeros(bsz, dtype=torch.float32)
    loops_y = torch.ones(bsz, dtype=torch.long)
    weights = torch.ones(bsz, dtype=torch.float32)

    for i, x in enumerate(batch):
        t = len(x["input_ids"])
        input_ids[i, :t] = torch.tensor(x["input_ids"], dtype=torch.long)
        seq_lens[i] = t
        dec_pos[i] = x["dec_pos"]
        if lat_pos is not None:
            lat_pos[i] = torch.tensor(x["latent_positions"], dtype=torch.long)
        nc = len(x["ctrl_positions"])
        ctrl_pos[i, :nc] = torch.tensor(x["ctrl_positions"], dtype=torch.long)
        ctrl_mask[i, :nc] = torch.tensor(x["ctrl_valid"], dtype=torch.bool)
        na = len(x["app_positions"])
        app_pos[i, :na] = torch.tensor(x["app_positions"], dtype=torch.long)
        app_mask[i, :na] = torch.tensor(x["app_valid"], dtype=torch.bool)

        op_y[i] = x["op_id"]
        ctrl_y[i] = x["ctrl_idx"]
        app_y[i] = x["app_idx"]
        scroll_y[i] = x["scroll_dir"]
        note_y[i] = x["save_note"]
        loops_y[i] = x["target_loops"]
        weights[i] = x["outcome_weight"]

    w_pairs = [(i, x) for i, x in enumerate(batch) if len(x["pay_ids"]) >= 2]
    writer = None
    if w_pairs:
        wb = len(w_pairs)
        w_max_s = max(len(x["pay_ids"]) for _, x in w_pairs)
        w_row_idx = torch.tensor([i for i, _ in w_pairs], dtype=torch.long)
        w_plens = torch.zeros(wb, dtype=torch.long)
        w_pay = torch.full((wb, w_max_s), pad_id, dtype=torch.long)
        w_tmask = torch.zeros((wb, w_max_s), dtype=torch.bool)
        for j, (_, x) in enumerate(w_pairs):
            w_plens[j] = len(x["input_ids"])
            ls = len(x["pay_ids"])
            w_pay[j, :ls] = torch.tensor(x["pay_ids"], dtype=torch.long)
            w_tmask[j, x["pay_hdr_len"] : ls] = True
        writer = {
            "row_indices": w_row_idx,
            "prefix_lens": w_plens,
            "payload_ids": w_pay,
            "payload_tgt_mask": w_tmask,
        }

    return {
        "input_ids": input_ids,
        "seq_lens": seq_lens,
        "dec_pos": dec_pos,
        "lat_pos": lat_pos,
        "ctrl_pos": ctrl_pos,
        "ctrl_mask": ctrl_mask,
        "app_pos": app_pos,
        "app_mask": app_mask,
        "op_y": op_y,
        "ctrl_y": ctrl_y,
        "app_y": app_y,
        "scroll_y": scroll_y,
        "note_y": note_y,
        "loops_y": loops_y,
        "weights": weights,
        "writer": writer,
    }


def _weighted_ce(logits: torch.Tensor, target: torch.Tensor, sample_w: torch.Tensor, class_w: Optional[torch.Tensor] = None) -> torch.Tensor:
    valid = target >= 0
    if not valid.any():
        return torch.tensor(0.0, device=logits.device, dtype=logits.dtype)
    per_row = F.cross_entropy(logits[valid], target[valid], weight=class_w, reduction="none")
    w = sample_w[valid]
    return (per_row * w).sum() / w.sum().clamp(min=1e-6)


@torch.no_grad()
def evaluate_v3(
    model: BrowserBrainV3,
    val_enc: List[Dict[str, Any]],
    pad_id: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    batch_size: int = 8,
) -> Dict[str, Any]:
    model.eval()
    max_l = model.cfg.max_loops
    op_ok = [0] * max_l
    ctrl_ok = [0] * max_l
    app_ok = [0] * max_l
    note_ok = [0] * max_l
    n_tot = 0
    ctrl_tot = 0
    app_tot = 0
    w_loss_lr: List[float] = []

    for i in range(0, len(val_enc), batch_size):
        b = collate_v3_batch(val_enc[i : i + batch_size], pad_id=pad_id)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            out = model.forward_v3(
                input_ids=b["input_ids"].to(device),
                dec_pos=b["dec_pos"].to(device),
                ctrl_positions=b["ctrl_pos"].to(device),
                ctrl_valid_mask=b["ctrl_mask"].to(device),
                app_positions=b["app_pos"].to(device),
                app_valid_mask=b["app_mask"].to(device),
                latent_positions=b["lat_pos"].to(device) if b["lat_pos"] is not None else None,
                seq_lens=b["seq_lens"].to(device),
                n_loops=max_l,
                return_all_loops=True,
                return_kv=(b["writer"] is not None),
            )
            op_y = b["op_y"].to(device)
            ctrl_y = b["ctrl_y"].to(device)
            app_y = b["app_y"].to(device)
            note_y = b["note_y"].to(device)

            n_tot += int(op_y.shape[0])
            has_ctrl = ctrl_y >= 0
            has_app = app_y >= 0
            ctrl_tot += int(has_ctrl.sum().item())
            app_tot += int(has_app.sum().item())

            for li, lo in enumerate(out["all_loop_outputs"]):
                op_ok[li] += int((lo["op_logits"].argmax(-1) == op_y).sum().item())
                if has_ctrl.any():
                    ctrl_ok[li] += int((lo["ctrl_logits"].argmax(-1)[has_ctrl] == ctrl_y[has_ctrl]).sum().item())
                if has_app.any():
                    app_ok[li] += int((lo["app_logits"].argmax(-1)[has_app] == app_y[has_app]).sum().item())
                note_pred = (torch.sigmoid(lo["save_note_logit"]) >= 0.5).float()
                note_ok[li] += int((note_pred == note_y).sum().item())

            if b["writer"] is not None:
                w = b["writer"]
                wlr = model.forward_lpt_writer_from_kv(
                    out["kv_cache"],
                    w["prefix_lens"].to(device),
                    w["payload_ids"].to(device),
                    w["payload_tgt_mask"].to(device),
                    row_indices=w["row_indices"].to(device),
                )
                w_loss_lr.append(float(wlr.item()))

    res = {
        "op_acc_by_loop": [round(100.0 * k / max(1, n_tot), 2) for k in op_ok],
        "ctrl_acc_by_loop": [round(100.0 * k / max(1, ctrl_tot), 2) for k in ctrl_ok],
        "app_acc_by_loop": [round(100.0 * k / max(1, app_tot), 2) for k in app_ok],
        "note_acc_by_loop": [round(100.0 * k / max(1, n_tot), 2) for k in note_ok],
        "writer_loss_LR": round(sum(w_loss_lr) / max(1, len(w_loss_lr)), 4) if w_loss_lr else 0.0,
    }
    model.train()
    return res


def enable_ste_w4a_qat(
    model: BrowserBrainV3,
    group_size: int = 64,
    skip_attn: bool = False,
    symmetric: bool = False,
) -> int:
    """Attach zero-overhead Straight-Through Estimator (STE) W4/W4A fake-quant pre-hooks for QAT."""
    count = 0

    def _ste_quant(w: torch.Tensor, g: int, sym: bool) -> torch.Tensor:
        with torch.no_grad():
            o_dim, k_dim = w.shape
            wg = w.float().view(o_dim, k_dim // g, g)
            if sym:
                sc = (wg.abs().amax(dim=-1, keepdim=True) / 7.0).clamp(min=1e-7)
                q = torch.clamp(torch.round(wg / sc), -7.0, 7.0)
                wq = (q * sc).view(o_dim, k_dim).to(w.dtype)
            else:
                wmin = wg.amin(dim=-1, keepdim=True)
                wmax = wg.amax(dim=-1, keepdim=True)
                sc = ((wmax - wmin) / 15.0).clamp(min=1e-7)
                q = torch.clamp(torch.round((wg - wmin) / sc), 0.0, 15.0)
                wq = (q * sc + wmin).view(o_dim, k_dim).to(w.dtype)
        return w + (wq - w).detach()

    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear) and name.startswith("layers.") and (mod.in_features % group_size == 0):
            if skip_attn and ".self_attn." in name:
                continue

            def _make_fwd(m_ref, g_sz, is_sym):
                def _q_fwd(x: torch.Tensor) -> torch.Tensor:
                    wq = _ste_quant(m_ref.weight, g_sz, is_sym)
                    return F.linear(x, wq, m_ref.bias)
                return _q_fwd

            mod.forward = _make_fwd(mod, group_size, symmetric)  # type: ignore[method-assign]
            count += 1
    return count


def run_training(args: argparse.Namespace) -> Dict[str, Any]:
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if (torch.cuda.is_available() and not args.smoke_cpu) else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

    if args.smoke_cpu:
        tok = load_v3_tokenizer("smollm2_135m")
        cfg = BrowserBrainV3Config(
            preset="smoke_tiny_qwen3",
            hf_repo="none",
            vocab_size=tok.get_vocab_size(),
            d_model=128,
            intermediate_size=256,
            n_layers=6,
            n_heads=4,
            n_kv_heads=2,
            head_dim=64,
            attn_bias=False,
            qk_norm=True,
            core_start=1,
            core_end=5,
            max_loops=args.max_loops,
            mor_keep_ratio=args.mor_keep_ratio,
            mor_min_tokens=16,
            n_latent_thoughts=args.n_latent_thoughts,
        )
        if args.train_jsonl:
            all_rows = load_jsonl_rows(args.train_jsonl)
            if not args.skip_leak_check:
                check_zero_heldout_leakage(all_rows)
            rng_s = random.Random(args.seed)
            idx_all = list(range(len(all_rows)))
            rng_s.shuffle(idx_all)
            n_tr = min(args.max_train_rows or 24, max(8, len(all_rows) - 8))
            train_rows = [all_rows[k] for k in idx_all[:n_tr]]
            val_rows = [all_rows[k] for k in idx_all[n_tr : n_tr + 8]] or train_rows[:8]
        else:
            train_rows = build_smoke_v3_rows(16, seed=args.seed)
            val_rows = build_smoke_v3_rows(8, seed=args.seed + 77)
        if args.init_ckpt:
            ckpt = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
            cfg = BrowserBrainV3Config(**ckpt["config"])
            model = BrowserBrainV3(cfg)
            sd_f32 = {k: (v.float() if v.is_floating_point() else v) for k, v in ckpt["model_state_dict"].items()}
            model.load_state_dict(sd_f32, strict=True)
            del ckpt, sd_f32
            print(f"Smoke warm-started from --init-ckpt={args.init_ckpt} (strict=True)", flush=True)
        else:
            model = BrowserBrainV3(cfg)
    else:
        train_rows = load_jsonl_rows(args.train_jsonl)
        if args.val_jsonl:
            val_rows = load_jsonl_rows(args.val_jsonl)
        else:
            rng_s = random.Random(args.seed)
            idx_all = list(range(len(train_rows)))
            rng_s.shuffle(idx_all)
            n_val = max(1, min(1000, len(train_rows) // 10))
            val_rows = [train_rows[k] for k in idx_all[:n_val]]
            train_rows = [train_rows[k] for k in idx_all[n_val:]]
        if args.max_train_rows:
            train_rows = train_rows[: args.max_train_rows]
        if not args.skip_leak_check:
            check_zero_heldout_leakage(train_rows)
            check_zero_heldout_leakage(val_rows)
        if args.init_ckpt:
            ckpt = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
            cfg = BrowserBrainV3Config(**ckpt["config"])
            tok = load_v3_tokenizer(cfg.preset)
            model = BrowserBrainV3(cfg)
            sd_f32 = {
                k: (v.float() if v.is_floating_point() else v)
                for k, v in ckpt["model_state_dict"].items()
            }
            model.load_state_dict(sd_f32, strict=True)
            del ckpt, sd_f32
            print(f"Warm-started from BrowserBrainV3 --init-ckpt={args.init_ckpt} (preset={cfg.preset}, strict=True)", flush=True)
        else:
            tok = load_v3_tokenizer(args.preset)
            cfg = BrowserBrainV3Config.from_preset(
                args.preset,
                max_loops=args.max_loops,
                mor_keep_ratio=args.mor_keep_ratio,
                n_latent_thoughts=args.n_latent_thoughts,
            )
            model = BrowserBrainV3(cfg)
            if not args.no_pretrained:
                loaded, missing, unexp = model.load_pretrained_hf()
                print(f"Warm-started {cfg.hf_repo}: loaded={loaded}, new_v3_params={missing}, unexpected={unexp}", flush=True)
                assert unexp == 0, f"Unexpected backbone tensors: {unexp}"

    sp = get_v3_special_ids(tok)
    pad_id = sp["pad_id"]
    train_enc = encode_v3_rows(train_rows, tok, max_seq_len=args.max_seq_len, n_latent_thoughts=cfg.n_latent_thoughts)
    val_enc = encode_v3_rows(val_rows, tok, max_seq_len=args.max_seq_len, n_latent_thoughts=cfg.n_latent_thoughts)
    print(f"=== BrowserBrain-v3 Trainer | preset={cfg.preset} | R={cfg.max_loops} | MoR={cfg.mor_keep_ratio} | device={device} ===", flush=True)
    print(f"Encoded train={len(train_enc)} val={len(val_enc)} | params={model.param_summary()}", flush=True)

    if args.qat_w4:
        n_qat = enable_ste_w4a_qat(
            model,
            group_size=args.qat_group_size,
            skip_attn=args.qat_skip_attn,
            symmetric=args.qat_symmetric,
        )
        qkind = "W4-Sym" if args.qat_symmetric else "W4A-Asym"
        print(f"Enabled STE {qkind}-G{args.qat_group_size} QAT on {n_qat} backbone layers (skip_attn={args.qat_skip_attn})", flush=True)

    model.to(device)
    backbone_params = (
        list(model.embed_tokens.parameters())
        + list(model.layers.parameters())
        + list(model.norm.parameters())
    )
    b_ids = {id(p) for p in backbone_params}
    head_params = [p for p in model.parameters() if id(p) not in b_ids]
    opt = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": args.lr_backbone, "weight_decay": 0.01},
            {"params": head_params, "lr": args.lr_heads, "weight_decay": 0.01},
        ]
    )

    # Mildly upweight safety/math/final ops: CLICK, TYPE, SELECT, SCROLL, SWITCH_APP, CALC, ASK_USER, FINAL_ANSWER
    op_class_w = torch.tensor([1.0, 1.05, 1.05, 1.0, 1.15, 1.30, 1.35, 1.30], device=device)
    total_opt_steps = max(1, math.ceil(len(train_enc) / (args.batch_size * args.grad_accum)) * args.epochs)
    warmup_steps = max(2 if args.smoke_cpu else 20, int(0.06 * total_opt_steps))

    def lr_mult(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    max_l = cfg.max_loops
    raw_loop_w = [(r / max_l) ** 1.4 for r in range(1, max_l + 1)]
    loop_w = [w / sum(raw_loop_w) for w in raw_loop_w]

    history: List[Dict[str, Any]] = []
    global_step = 0
    best_score = -1e9
    t0 = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        rng_ep = random.Random(args.seed + epoch * 101)
        idx_order = list(range(len(train_enc)))
        rng_ep.shuffle(idx_order)

        # Length bucketing to minimize padding waste on GPU
        bucketed: List[int] = []
        for s0 in range(0, len(idx_order), 512):
            chunk = idx_order[s0 : s0 + 512]
            chunk.sort(key=lambda idx: len(train_enc[idx]["input_ids"]))
            batches_c = [chunk[j : j + args.batch_size] for j in range(0, len(chunk), args.batch_size)]
            rng_ep.shuffle(batches_c)
            for bc in batches_c:
                bucketed.extend(bc)

        opt.zero_grad(set_to_none=True)
        run_loss = 0.0
        n_steps_ep = 0

        for step_i, s0 in enumerate(range(0, len(bucketed), args.batch_size), 1):
            batch_rows = [train_enc[k] for k in bucketed[s0 : s0 + args.batch_size]]
            b = collate_v3_batch(batch_rows, pad_id=pad_id)

            step_loops = max_l
            if max_l >= 3 and rng_ep.random() < 0.25:
                step_loops = rng_ep.choice([1, 2])
            step_loop_w = loop_w[:step_loops]
            sw_sum = sum(step_loop_w)
            step_loop_w = [w / sw_sum for w in step_loop_w]

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                out = model.forward_v3(
                    input_ids=b["input_ids"].to(device),
                    dec_pos=b["dec_pos"].to(device),
                    ctrl_positions=b["ctrl_pos"].to(device),
                    ctrl_valid_mask=b["ctrl_mask"].to(device),
                    app_positions=b["app_pos"].to(device),
                    app_valid_mask=b["app_mask"].to(device),
                    latent_positions=b["lat_pos"].to(device) if b["lat_pos"] is not None else None,
                    seq_lens=b["seq_lens"].to(device),
                    n_loops=step_loops,
                    return_all_loops=True,
                    return_kv=(b["writer"] is not None),
                    use_grad_checkpoint=args.grad_checkpoint,
                )
                op_y = b["op_y"].to(device)
                ctrl_y = b["ctrl_y"].to(device)
                app_y = b["app_y"].to(device)
                scroll_y = b["scroll_y"].to(device)
                note_y = b["note_y"].to(device)
                loops_y = b["loops_y"].to(device)
                sw = b["weights"].to(device)

                loss_plan = torch.tensor(0.0, device=device, dtype=torch.float32)
                with torch.amp.autocast(device_type=device.type, enabled=False):
                    for li, lo in enumerate(out["all_loop_outputs"]):
                        l_op = _weighted_ce(lo["op_logits"].float(), op_y, sw, class_w=op_class_w)
                        l_ctrl = _weighted_ce(lo["ctrl_logits"].float(), ctrl_y, sw)
                        l_app = _weighted_ce(lo["app_logits"].float(), app_y, sw)
                        l_scroll = _weighted_ce(lo["scroll_dir_logits"].float(), scroll_y, sw)
                        l_note = (
                            F.binary_cross_entropy_with_logits(lo["save_note_logit"].float(), note_y, reduction="none") * sw
                        ).sum() / sw.sum().clamp(min=1e-6)

                        op_ok_now = (lo["op_logits"].detach().argmax(-1) == op_y)
                        ctrl_ok_now = (ctrl_y < 0) | (lo["ctrl_logits"].detach().argmax(-1) == ctrl_y)
                        app_ok_now = (app_y < 0) | (lo["app_logits"].detach().argmax(-1) == app_y)
                        correct_now = op_ok_now & ctrl_ok_now & app_ok_now

                        halt_tgt = ((li + 1 >= loops_y) & correct_now).float()
                        l_halt = F.binary_cross_entropy_with_logits(lo["halt_logit"].float(), halt_tgt)
                        l_unc = F.binary_cross_entropy(
                            lo["uncertainty"].float().clamp(1e-5, 1.0 - 1e-5), (~correct_now).float()
                        )

                        loss_plan = loss_plan + step_loop_w[li] * (
                            l_op + 1.0 * l_ctrl + 0.9 * l_app + 0.4 * l_scroll + 0.5 * l_note + 0.25 * l_halt + 0.15 * l_unc
                        )

                    loss_mor = args.mor_aux_weight * out["mor_aux_loss"].float()

                loss_writer = torch.tensor(0.0, device=device)
                if b["writer"] is not None:
                    w = b["writer"]
                    loss_writer = model.forward_lpt_writer_from_kv(
                        out["kv_cache"],
                        w["prefix_lens"].to(device),
                        w["payload_ids"].to(device),
                        w["payload_tgt_mask"].to(device),
                        row_indices=w["row_indices"].to(device),
                    )

                loss = (loss_plan + loss_mor + args.writer_weight * loss_writer) / args.grad_accum

            loss.backward()
            run_loss += float(loss.item()) * args.grad_accum
            n_steps_ep += 1

            if step_i % args.grad_accum == 0 or (s0 + args.batch_size >= len(bucketed)):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                mult = lr_mult(global_step)
                opt.param_groups[0]["lr"] = args.lr_backbone * mult
                opt.param_groups[1]["lr"] = args.lr_heads * mult
                opt.step()
                opt.zero_grad(set_to_none=True)
                global_step += 1

            if step_i % 100 == 0:
                print(
                    f"  ep {epoch}/{args.epochs} step {step_i} | avg_loss={run_loss / n_steps_ep:.4f} "
                    f"| elapsed={time.perf_counter() - t0:.0f}s",
                    flush=True,
                )

        val = evaluate_v3(model, val_enc, pad_id=pad_id, device=device, amp_dtype=amp_dtype, batch_size=args.batch_size)
        val["epoch"] = epoch
        val["train_loss"] = round(run_loss / max(1, n_steps_ep), 4)
        val["elapsed_s"] = round(time.perf_counter() - t0, 1)
        history.append(val)
        print(f"EPOCH {epoch} VAL: {json.dumps(val)}", flush=True)

        score = val["op_acc_by_loop"][-1] + 0.5 * val["ctrl_acc_by_loop"][-1] - 10.0 * val["writer_loss_LR"]
        if score > best_score:
            best_score = score
            if args.out_ckpt:
                Path(args.out_ckpt).parent.mkdir(parents=True, exist_ok=True)
                save_sd = {
                    k: (v.detach().cpu().to(torch.bfloat16) if (args.save_bf16 and v.is_floating_point()) else v.detach().cpu())
                    for k, v in model.state_dict().items()
                }
                torch.save(
                    {
                        "arch": "BrowserBrainV3",
                        "config": model.export_config_dict(),
                        "model_state_dict": save_sd,
                        "val_history": history,
                        "best_val": val,
                        "args": vars(args),
                    },
                    args.out_ckpt,
                )
                print(f"  -> Saved best v3 checkpoint to {args.out_ckpt} (score={score:.2f})", flush=True)
                if args.push_repo and args.push_filename:
                    api = HfApi()
                    ep_summary = {
                        "preset": cfg.preset,
                        "max_loops": cfg.max_loops,
                        "mor_keep_ratio": cfg.mor_keep_ratio,
                        "n_latent_thoughts": cfg.n_latent_thoughts,
                        "qat_w4": bool(args.qat_w4),
                        "qat_group_size": int(args.qat_group_size),
                        "qat_skip_attn": bool(args.qat_skip_attn),
                        "grad_checkpoint": bool(args.grad_checkpoint),
                        "train_jsonl": args.train_jsonl,
                        "val_jsonl": args.val_jsonl,
                        "n_train_encoded": len(train_enc),
                        "n_val_encoded": len(val_enc),
                        "leak_check_passed": not bool(args.skip_leak_check),
                        "history": history,
                        "best_score": round(best_score, 4),
                        "global_steps": global_step,
                        "out_ckpt": args.out_ckpt,
                        "completed_epoch": epoch,
                        "total_epochs": args.epochs,
                    }
                    sum_local = Path(args.out_ckpt).with_suffix(".summary.json")
                    sum_local.write_text(json.dumps(ep_summary, indent=2), encoding="utf-8")
                    api.upload_file(path_or_fileobj=args.out_ckpt, path_in_repo=args.push_filename, repo_id=args.push_repo)
                    api.upload_file(
                        path_or_fileobj=str(sum_local),
                        path_in_repo=str(Path(args.push_filename).with_suffix(".summary.json")),
                        repo_id=args.push_repo,
                    )
                    print(f"  -> Pushed ep {epoch} best ckpt + summary to hf://{args.push_repo}/{args.push_filename}", flush=True)

    summary = {
        "preset": cfg.preset,
        "max_loops": cfg.max_loops,
        "mor_keep_ratio": cfg.mor_keep_ratio,
        "n_latent_thoughts": cfg.n_latent_thoughts,
        "qat_w4": bool(args.qat_w4),
        "qat_group_size": int(args.qat_group_size),
        "qat_skip_attn": bool(args.qat_skip_attn),
        "qat_symmetric": bool(args.qat_symmetric),
        "init_ckpt": args.init_ckpt,
        "grad_checkpoint": bool(args.grad_checkpoint),
        "train_jsonl": args.train_jsonl,
        "val_jsonl": args.val_jsonl,
        "n_train_encoded": len(train_enc),
        "n_val_encoded": len(val_enc),
        "leak_check_passed": not bool(args.skip_leak_check),
        "history": history,
        "best_score": round(best_score, 4),
        "global_steps": global_step,
        "out_ckpt": args.out_ckpt,
        "completed_epoch": args.epochs,
        "total_epochs": args.epochs,
    }
    if args.out_summary_json:
        sp_out = Path(args.out_summary_json)
        sp_out.parent.mkdir(parents=True, exist_ok=True)
        sp_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Saved training summary to {sp_out}", flush=True)

    if args.push_repo and args.push_filename and args.out_ckpt:
        api = HfApi()
        sum_local = Path(args.out_ckpt).with_suffix(".summary.json")
        sum_local.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        api.upload_file(
            path_or_fileobj=str(sum_local),
            path_in_repo=str(Path(args.push_filename).with_suffix(".summary.json")),
            repo_id=args.push_repo,
        )
        print(f"Uploaded final summary to hf://{args.push_repo}/{Path(args.push_filename).with_suffix('.summary.json')}", flush=True)

    return summary


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="qwen3_06b", choices=["smollm2_135m", "smollm2_360m", "qwen25_05b", "qwen3_06b"])
    ap.add_argument("--init-ckpt", type=str, default="", help="Optional BrowserBrainV3 .pt checkpoint for Round-2 continue-training")
    ap.add_argument("--max-loops", type=int, default=4)
    ap.add_argument("--mor-keep-ratio", type=float, default=0.30)
    ap.add_argument("--n-latent-thoughts", type=int, default=2)
    ap.add_argument("--train-jsonl", type=str, default="")
    ap.add_argument("--val-jsonl", type=str, default="")
    ap.add_argument("--max-train-rows", type=int, default=0)
    ap.add_argument("--max-seq-len", type=int, default=768)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr-backbone", type=float, default=3e-5)
    ap.add_argument("--lr-heads", type=float, default=3e-4)
    ap.add_argument("--writer-weight", type=float, default=1.40)
    ap.add_argument("--mor-aux-weight", type=float, default=0.05)
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--qat-w4", action="store_true", help="Enable STE W4/W4A QAT during GPU training")
    ap.add_argument("--qat-group-size", type=int, default=64, choices=[32, 64])
    ap.add_argument("--qat-skip-attn", action="store_true", help="Keep self_attn in W8 during W4/W4A QAT")
    ap.add_argument("--qat-symmetric", action="store_true", help="Use symmetric [-7..+7] W4 STE QAT (matches 315.9MB w4_g64)")
    ap.add_argument("--save-bf16", action="store_true")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--skip-leak-check", action="store_true")
    ap.add_argument("--smoke-cpu", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-ckpt", type=str, default="/tmp/browser_brain_v3.pt")
    ap.add_argument("--out-summary-json", type=str, default="")
    ap.add_argument("--push-repo", type=str, default="")
    ap.add_argument("--push-filename", type=str, default="")
    return ap.parse_args()


if __name__ == "__main__":
    run_training(parse_args())

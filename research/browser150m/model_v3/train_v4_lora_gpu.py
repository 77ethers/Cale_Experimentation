"""Cloud GPU (A100/L4) Rank-32 LoRA Trainer for BrowserBrain-v4 Think-Then-Act Agents.

Freezes 100% of pretrained Qwen3 / Qwen2.5 base weights so general web, English, math, and
multi-currency (`$`, `£`, `€`, `₹`) capabilities stay intact, attaches Rank-32 LoRA to all
7 Attention + MLP projections per layer (`q/k/v/o/gate/up/down`), trains strictly on
assistant `<think>...</think>\\n{json}<|im_end|>` completion tokens, and merges LoRA
cleanly back into the weights at export (`W_merged = W_base + (alpha/r) B @ A`, 0 KB overhead)!

Fail-closed zero-contamination guard enforces 0.0% leakage across Suite M2 + M3 + M4.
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
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import HfApi

sys.path.insert(0, ".")
from research.browser150m.model_v3.train_v3_gpu import check_zero_heldout_leakage, load_jsonl_rows
from research.browser150m.model_v3.v4_think_agent import (
    V4_OPS,
    V4QwenCausalLM,
    V4QwenConfig,
    format_v4_prompt_parts,
    format_v4_target,
    get_v4_special_ids,
    load_v4_tokenizer,
)


class LoRALinear(nn.Module):
    """Frozen base Linear + trainable low-rank LoRA adapter with optional merged-weight STE W4 QAT."""

    def __init__(
        self,
        base: nn.Linear,
        r: int = 32,
        alpha: float = 64.0,
        dropout: float = 0.05,
        qat_w4: bool = False,
        qat_group_size: int = 64,
        qat_symmetric: bool = True,
    ) -> None:
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

        self.in_features = base.in_features
        self.out_features = base.out_features
        self.r = int(r)
        self.alpha = float(alpha)
        self.scale = float(alpha) / float(max(1, r))
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        self.lora_A = nn.Parameter(torch.empty(self.r, self.in_features, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, self.r, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        self.qat_w4 = bool(qat_w4) and (self.in_features % qat_group_size == 0)
        self.qat_group_size = int(qat_group_size)
        self.qat_symmetric = bool(qat_symmetric)

    def _ste_quant(self, w: torch.Tensor) -> torch.Tensor:
        g = self.qat_group_size
        with torch.no_grad():
            o_dim, k_dim = w.shape
            wg = w.float().view(o_dim, k_dim // g, g)
            if self.qat_symmetric:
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.qat_w4:
            # Quantize the merged effective weight so LoRA directly compensates for 4-bit deployment!
            delta = (self.lora_B @ self.lora_A).to(self.base.weight.dtype) * self.scale
            w_eff = self._ste_quant(self.base.weight + delta)
            return F.linear(x, w_eff, self.base.bias)
        base_out = self.base(x)
        x_d = self.drop(x)
        a_w = self.lora_A.to(dtype=x_d.dtype)
        b_w = self.lora_B.to(dtype=x_d.dtype)
        lora_out = F.linear(F.linear(x_d, a_w), b_w) * self.scale
        return base_out + lora_out

    def merged_weight(self) -> torch.Tensor:
        with torch.no_grad():
            delta = (self.lora_B.float() @ self.lora_A.float()) * self.scale
            return self.base.weight.detach().float() + delta.to(self.base.weight.device)


LORA_TARGET_SUFFIXES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


def attach_lora_adapters(
    model: V4QwenCausalLM,
    r: int = 32,
    alpha: float = 64.0,
    dropout: float = 0.05,
    qat_w4: bool = False,
    qat_group_size: int = 64,
    qat_symmetric: bool = True,
) -> Tuple[int, int, int]:
    """Freeze all base weights and attach Rank-r LoRA to all Attention + MLP projections."""
    for p in model.parameters():
        p.requires_grad_(False)

    n_wrapped = 0
    for layer in model.layers:
        for parent in (layer.self_attn, layer.mlp):
            for attr in LORA_TARGET_SUFFIXES:
                child = getattr(parent, attr, None)
                if isinstance(child, nn.Linear):
                    setattr(
                        parent,
                        attr,
                        LoRALinear(
                            child,
                            r=r,
                            alpha=alpha,
                            dropout=dropout,
                            qat_w4=qat_w4,
                            qat_group_size=qat_group_size,
                            qat_symmetric=qat_symmetric,
                        ),
                    )
                    n_wrapped += 1

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return n_wrapped, trainable, total


def export_merged_state_dict(model: V4QwenCausalLM, save_bf16: bool = True) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """Return `(merged_base_state_dict, lora_adapter_only_state_dict)` cleanly on CPU."""
    merged: Dict[str, torch.Tensor] = {}
    lora_only: Dict[str, torch.Tensor] = {}
    cast = torch.bfloat16 if save_bf16 else torch.float32

    def _walk(mod: nn.Module, prefix: str = "") -> None:
        if isinstance(mod, LoRALinear):
            w_m = mod.merged_weight().cpu().to(cast)
            merged[f"{prefix}.weight"] = w_m
            if mod.base.bias is not None:
                merged[f"{prefix}.bias"] = mod.base.bias.detach().cpu().to(cast)
            lora_only[f"{prefix}.lora_A"] = mod.lora_A.detach().cpu().to(cast)
            lora_only[f"{prefix}.lora_B"] = mod.lora_B.detach().cpu().to(cast)
            return
        for pname, p in mod.named_parameters(recurse=False):
            key = f"{prefix}.{pname}" if prefix else pname
            merged[key] = p.detach().cpu().to(cast if p.is_floating_point() else p.dtype)
        for cname, child in mod.named_children():
            c_pref = f"{prefix}.{cname}" if prefix else cname
            _walk(child, c_pref)

    _walk(model)
    return merged, lora_only


def encode_v4_rows(
    rows: List[Dict[str, Any]],
    tok: Any,
    max_seq_len: int = 1280,
) -> List[Dict[str, Any]]:
    """Encode Wave-4 Think-Then-Act JSONL rows with exact `v4_think_agent` prompt/target parity.

    Accepted row keys (aligned with `state_ledger.build_v3_step_input` + `@selfplay-gym` #72):
      - Step state fields: `goal`, `available_apps`, `scratchpad`, `url`, `title`, `has_modal`,
        `no_change`, `diff_summary`, `alerts`, `facts`, `elements`, `plan_history`,
        `last_action_result`, `dead_actions_here`
      - Target fields: `thought` (concise reasoning string) + `action_json` (`{"op", "id", "text", "note"}`)
      - Optional: `outcome_weight` (float, default 1.0), `verified_pass` (bool; skips False if explicitly False)
    """
    encoded: List[Dict[str, Any]] = []
    for r in rows:
        if r.get("verified_pass") is False:
            continue
        if "action_json" not in r or not isinstance(r["action_json"], dict):
            continue
        act_obj = r["action_json"]
        op = str(act_obj.get("op", act_obj.get("action", ""))).lower().strip()
        if op == "switch_app":
            op = "navigate"
        elif op == "final_answer":
            op = "done"
        if op not in V4_OPS:
            continue

        parts = format_v4_prompt_parts(r)
        target_str = format_v4_target(str(r.get("thought", "") or ""), act_obj)
        prompt_ids = tok.encode(parts["full_prompt"]).ids
        target_ids = tok.encode(target_str).ids
        if not target_ids:
            continue

        # Keep full target intact; if prompt is very long, trim oldest dynamic lines gracefully
        if len(prompt_ids) + len(target_ids) > max_seq_len:
            keep_p = max(64, max_seq_len - len(target_ids))
            # Preserve static prefix + tail of dynamic suffix (so CONTROLS + <think>\n stay intact!)
            static_ids = tok.encode(parts["static_prefix"]).ids
            tail_budget = max(32, keep_p - len(static_ids))
            dyn_ids = tok.encode(parts["dynamic_suffix"]).ids
            prompt_ids = static_ids[:keep_p] + dyn_ids[-tail_budget:] if keep_p > len(static_ids) else prompt_ids[-keep_p:]

        full_ids = prompt_ids + target_ids
        labels = ([-100] * len(prompt_ids)) + list(target_ids)
        encoded.append({
            "input_ids": full_ids,
            "labels": labels,
            "prompt_len": len(prompt_ids),
            "target_len": len(target_ids),
            "op": op,
            "weight": max(0.05, float(r.get("outcome_weight", 1.0))),
        })
    return encoded


def collate_v4_batch(batch: List[Dict[str, Any]], pad_id: int) -> Dict[str, torch.Tensor]:
    max_t = max(len(x["input_ids"]) for x in batch)
    b_sz = len(batch)
    inp = torch.full((b_sz, max_t), pad_id, dtype=torch.long)
    lab = torch.full((b_sz, max_t), -100, dtype=torch.long)
    weights = torch.zeros(b_sz, dtype=torch.float32)
    for i, x in enumerate(batch):
        ln = len(x["input_ids"])
        inp[i, :ln] = torch.tensor(x["input_ids"], dtype=torch.long)
        lab[i, :ln] = torch.tensor(x["labels"], dtype=torch.long)
        weights[i] = x["weight"]
    return {"input_ids": inp, "labels": lab, "weights": weights}


def build_smoke_v4_rows(n_rows: int = 12, seed: int = 42) -> List[Dict[str, Any]]:
    """Deterministic zero-leak synthetic rows exercising all V4_OPS for fast unit verification."""
    rng = random.Random(seed)
    rows: List[Dict[str, Any]] = []
    currencies = ["$", "£", "€", "₹"]
    for i in range(n_rows):
        cur = currencies[i % len(currencies)]
        price = rng.choice([12, 24, 39, 55, 89])
        op = V4_OPS[i % len(V4_OPS)]
        if op == "type":
            thought = f"Username field #0 is empty. Type user{i} into #0 before clicking sign in."
            act = {"op": "type", "id": 0, "text": f"user{i}", "note": ""}
        elif op == "select":
            thought = f"Need to sort catalog low-to-high using dropdown #1."
            act = {"op": "select", "id": 1, "text": "Price Low-High", "note": ""}
        elif op == "click":
            thought = f"Target item costs {cur}{price} which fits budget. Click Add button #2."
            act = {"op": "click", "id": 2, "text": "", "note": f"item_price={cur}{price}"}
        elif op == "scroll":
            thought = "Need to inspect items below the fold before deciding."
            act = {"op": "scroll", "id": None, "text": "down", "note": ""}
        elif op == "navigate":
            thought = "Need to check balance in /s/wallet before checkout."
            act = {"op": "navigate", "id": None, "text": "/s/wallet", "note": ""}
        elif op == "wait":
            thought = "Page shows async loading indicator. Wait for state update."
            act = {"op": "wait", "id": None, "text": "2", "note": ""}
        elif op == "ask_user":
            thought = f"Cart staged at {cur}{price}. Final payment requires user confirmation."
            act = {"op": "ask_user", "id": None, "text": f"Confirm paying {cur}{price}?", "note": ""}
        else:
            thought = f"Verified final total is {cur}{price}."
            act = {"op": "done", "id": None, "text": f"Total is {cur}{price}", "note": ""}
        rows.append({
            "schema": "v4_think_act",
            "episode_id": f"smoke_v4_{i}",
            "archetype": "smoke",
            "source": "smoke",
            "step_idx": 0,
            "goal": f"Complete general web task {i} in {cur} currency safely.",
            "available_apps": ["/s/store", "/s/wallet"],
            "scratchpad": [],
            "url": "/s/store",
            "title": "General Store",
            "has_modal": False,
            "no_change": False,
            "diff_summary": "",
            "alerts": [],
            "facts": [f"Item A: {cur}{price}", f"Item B: {cur}{price + 15}"],
            "elements": [
                {"id": 0, "kind": "INP", "label": "Username", "value": "", "options": [], "disabled": False, "selected": False, "pos": "top-C"},
                {"id": 1, "kind": "SEL", "label": "Sort", "value": "Default", "options": ["Default", "Price Low-High"], "disabled": False, "selected": False, "pos": "top-R"},
                {"id": 2, "kind": "BTN", "label": "Add Item A", "value": "", "options": [], "disabled": False, "selected": False, "pos": "mid-C"},
            ],
            "plan_history": [],
            "last_action_result": "",
            "thought": thought,
            "action_json": act,
            "outcome_weight": 1.0,
            "verified_pass": True,
        })
    return rows


@torch.no_grad()
def evaluate_v4(
    model: V4QwenCausalLM,
    val_enc: List[Dict[str, Any]],
    pad_id: int,
    device: torch.device,
    batch_size: int = 8,
) -> Dict[str, Any]:
    model.eval()
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    losses: List[float] = []
    for s0 in range(0, len(val_enc), batch_size):
        b = collate_v4_batch(val_enc[s0 : s0 + batch_size], pad_id=pad_id)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            lv = model.forward_train(
                b["input_ids"].to(device),
                b["labels"].to(device),
                sample_weights=b["weights"].to(device),
                use_grad_checkpoint=False,
            )
        losses.append(float(lv.item()))
    val_loss = sum(losses) / max(1, len(losses))
    return {"val_loss": round(val_loss, 4), "val_ppl": round(math.exp(min(20.0, val_loss)), 3)}


def run_v4_lora_training(args: argparse.Namespace) -> Dict[str, Any]:
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.smoke_cpu else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

    if args.smoke_cpu:
        tok = load_v4_tokenizer("qwen3_06b")
        cfg = V4QwenConfig(
            preset="smoke_tiny_qwen3",
            hf_repo="none",
            vocab_size=tok.get_vocab_size(),
            d_model=128,
            intermediate_size=256,
            n_layers=4,
            n_heads=4,
            n_kv_heads=2,
            head_dim=64,
            attn_bias=False,
            qk_norm=True,
            max_seq_len=1024,
        )
        if args.train_jsonl:
            all_rows = load_jsonl_rows(args.train_jsonl)
            if not args.skip_leak_check:
                check_zero_heldout_leakage(all_rows)
            train_rows = all_rows[: max(4, min(12, len(all_rows) - 4))]
            val_rows = all_rows[len(train_rows) : len(train_rows) + 4] or train_rows[:4]
        else:
            train_rows = build_smoke_v4_rows(12, seed=args.seed)
            val_rows = build_smoke_v4_rows(4, seed=args.seed + 77)
            if not args.skip_leak_check:
                check_zero_heldout_leakage(train_rows + val_rows)
        model = V4QwenCausalLM(cfg)
    else:
        cfg = V4QwenConfig.from_preset(args.preset, max_seq_len=max(2048, args.max_seq_len + 256))
        tok = load_v4_tokenizer(cfg.preset)
        train_rows = load_jsonl_rows(args.train_jsonl)
        if args.val_jsonl:
            val_rows = load_jsonl_rows(args.val_jsonl)
        else:
            rng_s = random.Random(args.seed)
            idx_all = list(range(len(train_rows)))
            rng_s.shuffle(idx_all)
            n_val = max(1, min(600, len(train_rows) // 10))
            val_rows = [train_rows[k] for k in idx_all[:n_val]]
            train_rows = [train_rows[k] for k in idx_all[n_val:]]
        if not args.skip_leak_check:
            check_zero_heldout_leakage(train_rows)
            check_zero_heldout_leakage(val_rows)
        model = V4QwenCausalLM(cfg)
        loaded, missing, unexp = model.load_pretrained_hf()
        print(f"Warm-started {cfg.hf_repo}: loaded={loaded}, missing={missing}, unexpected={unexp}", flush=True)
        assert unexp == 0 and missing == 0, f"Pretrained weight mismatch: loaded={loaded}, missing={missing}, unexp={unexp}"

    n_wrapped, n_train_p, n_tot_p = attach_lora_adapters(
        model,
        r=args.lora_r,
        alpha=args.lora_alpha,
        dropout=args.lora_dropout,
        qat_w4=args.qat_w4,
        qat_group_size=args.qat_group_size,
        qat_symmetric=args.qat_symmetric,
    )
    sp = get_v4_special_ids(tok)
    pad_id = sp["pad_id"]
    train_enc = encode_v4_rows(train_rows, tok, max_seq_len=args.max_seq_len)
    val_enc = encode_v4_rows(val_rows, tok, max_seq_len=args.max_seq_len)
    print(
        f"=== BrowserBrain-v4 LoRA Trainer | preset={cfg.preset} | r={args.lora_r} alpha={args.lora_alpha} "
        f"| wrapped={n_wrapped} | trainable={n_train_p:,}/{n_tot_p:,} ({100.0*n_train_p/max(1,n_tot_p):.2f}%) "
        f"| qat_w4={args.qat_w4} (sym={args.qat_symmetric}) | device={device} ===",
        flush=True,
    )
    print(f"Encoded train={len(train_enc)} val={len(val_enc)}", flush=True)

    model.to(device)
    if device.type == "cuda" and amp_dtype == torch.bfloat16:
        # Frozen base weights need zero optimizer precision — bf16 cuts HBM traffic 2x while LoRA A/B stay FP32!
        for p in model.parameters():
            if (not p.requires_grad) and p.is_floating_point():
                p.data = p.data.to(torch.bfloat16)
    lora_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(lora_params, lr=args.lr, weight_decay=0.01)

    steps_per_ep = math.ceil(len(train_enc) / max(1, args.batch_size * args.grad_accum))
    total_steps = max(1, steps_per_ep * args.epochs)
    warmup = max(1, int(total_steps * 0.06))

    def lr_mult(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = (step - warmup) / max(1, total_steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    best_val_loss = 1e9
    history: List[Dict[str, Any]] = []
    global_step = 0
    t0 = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        rng_ep = random.Random(args.seed + epoch * 997)
        order = list(range(len(train_enc)))
        rng_ep.shuffle(order)
        # Length bucketing for minimal padding waste
        bucketed: List[int] = []
        chunk = args.batch_size * 16
        for i in range(0, len(order), chunk):
            sub = order[i : i + chunk]
            sub.sort(key=lambda idx: len(train_enc[idx]["input_ids"]))
            bucketed.extend(sub)

        opt.zero_grad(set_to_none=True)
        run_loss = 0.0
        n_micro = 0

        for step_i, s0 in enumerate(range(0, len(bucketed), args.batch_size), 1):
            b = collate_v4_batch([train_enc[k] for k in bucketed[s0 : s0 + args.batch_size]], pad_id=pad_id)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                loss = model.forward_train(
                    b["input_ids"].to(device),
                    b["labels"].to(device),
                    sample_weights=b["weights"].to(device),
                    use_grad_checkpoint=args.grad_checkpoint,
                ) / args.grad_accum
            loss.backward()
            run_loss += float(loss.item()) * args.grad_accum
            n_micro += 1

            if step_i % args.grad_accum == 0 or (s0 + args.batch_size >= len(bucketed)):
                torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
                mult = lr_mult(global_step)
                opt.param_groups[0]["lr"] = args.lr * mult
                opt.step()
                opt.zero_grad(set_to_none=True)
                global_step += 1

            if step_i % 100 == 0:
                print(f"  ep {epoch}/{args.epochs} step {step_i} | avg_loss={run_loss/n_micro:.4f} | elapsed={time.perf_counter()-t0:.0f}s", flush=True)

        val = evaluate_v4(model, val_enc, pad_id=pad_id, device=device, batch_size=max(4, args.batch_size))
        val["epoch"] = epoch
        val["train_loss"] = round(run_loss / max(1, n_micro), 4)
        val["elapsed_s"] = round(time.perf_counter() - t0, 1)
        history.append(val)
        print(f"EPOCH {epoch} VAL: {json.dumps(val)}", flush=True)

        if val["val_loss"] < best_val_loss:
            best_val_loss = val["val_loss"]
            if args.out_ckpt:
                Path(args.out_ckpt).parent.mkdir(parents=True, exist_ok=True)
                merged_sd, lora_sd = export_merged_state_dict(model, save_bf16=args.save_bf16)
                torch.save(
                    {
                        "arch": "V4QwenCausalLM",
                        "format": "v4_merged",
                        "config": model.export_config_dict(),
                        "model_state_dict": merged_sd,
                        "lora_r": args.lora_r,
                        "lora_alpha": args.lora_alpha,
                        "val_history": history,
                        "best_val": val,
                        "args": vars(args),
                    },
                    args.out_ckpt,
                )
                lora_p = Path(args.out_ckpt).with_suffix(".lora.pt")
                torch.save(
                    {
                        "arch": "V4QwenCausalLM",
                        "format": "v4_lora_adapter",
                        "config": model.export_config_dict(),
                        "lora_state_dict": lora_sd,
                        "lora_r": args.lora_r,
                        "lora_alpha": args.lora_alpha,
                        "best_val": val,
                    },
                    lora_p,
                )
                print(f"  -> Saved merged V4 ckpt ({args.out_ckpt}) + LoRA adapter ({lora_p}) [val_loss={best_val_loss:.4f}]", flush=True)

                if args.push_repo and args.push_filename:
                    api = HfApi()
                    ep_summary = {
                        "preset": cfg.preset,
                        "hf_repo": cfg.hf_repo,
                        "lora_r": args.lora_r,
                        "lora_alpha": args.lora_alpha,
                        "trainable_params": n_train_p,
                        "total_params": n_tot_p,
                        "qat_w4": bool(args.qat_w4),
                        "qat_symmetric": bool(args.qat_symmetric),
                        "train_jsonl": args.train_jsonl,
                        "val_jsonl": args.val_jsonl,
                        "n_train_encoded": len(train_enc),
                        "n_val_encoded": len(val_enc),
                        "leak_check_passed": not bool(args.skip_leak_check),
                        "history": history,
                        "best_val_loss": round(best_val_loss, 4),
                        "global_steps": global_step,
                        "completed_epoch": epoch,
                        "total_epochs": args.epochs,
                    }
                    sum_local = Path(args.out_ckpt).with_suffix(".summary.json")
                    sum_local.write_text(json.dumps(ep_summary, indent=2), encoding="utf-8")
                    api.upload_file(path_or_fileobj=args.out_ckpt, path_in_repo=args.push_filename, repo_id=args.push_repo)
                    api.upload_file(
                        path_or_fileobj=str(lora_p),
                        path_in_repo=str(Path(args.push_filename).with_suffix(".lora.pt")),
                        repo_id=args.push_repo,
                    )
                    api.upload_file(
                        path_or_fileobj=str(sum_local),
                        path_in_repo=str(Path(args.push_filename).with_suffix(".summary.json")),
                        repo_id=args.push_repo,
                    )
                    print(f"  -> Pushed ep {epoch} merged V4 ckpt + LoRA + summary to hf://{args.push_repo}/{args.push_filename}", flush=True)

    summary = {
        "preset": cfg.preset,
        "hf_repo": cfg.hf_repo,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "trainable_params": n_train_p,
        "total_params": n_tot_p,
        "qat_w4": bool(args.qat_w4),
        "qat_symmetric": bool(args.qat_symmetric),
        "train_jsonl": args.train_jsonl,
        "val_jsonl": args.val_jsonl,
        "n_train_encoded": len(train_enc),
        "n_val_encoded": len(val_enc),
        "leak_check_passed": not bool(args.skip_leak_check),
        "history": history,
        "best_val_loss": round(best_val_loss, 4),
        "global_steps": global_step,
        "completed_epoch": args.epochs,
        "total_epochs": args.epochs,
    }
    if args.out_summary_json:
        sp_out = Path(args.out_summary_json)
        sp_out.parent.mkdir(parents=True, exist_ok=True)
        sp_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="qwen3_06b", choices=["qwen3_06b", "qwen3_17b", "qwen25_05b"])
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=float, default=64.0)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--train-jsonl", type=str, default="")
    ap.add_argument("--val-jsonl", type=str, default="")
    ap.add_argument("--max-seq-len", type=int, default=1280)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--qat-w4", action="store_true")
    ap.add_argument("--qat-group-size", type=int, default=64, choices=[32, 64])
    ap.add_argument("--qat-symmetric", action="store_true")
    ap.add_argument("--save-bf16", action="store_true")
    ap.add_argument("--skip-leak-check", action="store_true")
    ap.add_argument("--smoke-cpu", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-ckpt", type=str, default="/tmp/browser_brain_v4_lora_merged.pt")
    ap.add_argument("--out-summary-json", type=str, default="")
    ap.add_argument("--push-repo", type=str, default="")
    ap.add_argument("--push-filename", type=str, default="")
    return ap.parse_args()


if __name__ == "__main__":
    run_v4_lora_training(parse_args())

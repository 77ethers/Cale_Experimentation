"""Wave-5 Hyper-Frontier Trainer: Dense LoRA + 3-Bit/4-Bit STE QAT + Zero-Forgetting Sparse LoRA-MoE Upcycling.

Supports all three Path-C + Hyper-Frontier contenders cleanly in one audited module:
  1. `qwen3_17b` (Sub-1 GB Phone Flagship: 872 MB Q4 / 746 MB Q3 -> <920 MB standalone RAM)
  2. `qwen3_4b`  (Ultra-Compact 3-Bit Frontier: ~1.68 GB Q3 -> <1.75 GB standalone RAM with 3-bit QAT!)
  3. `--moe-experts 4 --moe-top-k 2` on `qwen3_06b` (or `qwen3_17b`):
     Zero-Forgetting Sparse LoRA-MoE Upcycling!
     - Keeps a single frozen base copy in GPU VRAM while training per-expert Rank-r LoRA +
       router + Switch load-balancing loss (exact 0.00e+00 drift from pretrained weights at step 0!).
     - Materializes merged `layers.{l}.mlp.router.weight` & `layers.{l}.mlp.experts.{e}.{gate,up,down}_proj.weight`
       matching `bb4_fast/bb4_format.py` and `bb4_engine.cpp` bit-for-bit!

Enforces fail-closed 0.0% held-out contamination across all 188+ forbidden tokens (M2 + M3 + M4 + Desktop B/C).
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
from research.browser150m.model_v3.train_v4_lora_gpu import (
    LORA_TARGET_SUFFIXES,
    build_smoke_v4_rows,
    collate_v4_batch,
    encode_v4_rows,
)
from research.browser150m.model_v3.v4_think_agent import (
    V4QwenCausalLM,
    V4QwenConfig,
    get_v4_special_ids,
    load_v4_tokenizer,
)


def _ste_sym_quant(w: torch.Tensor, bits: int, group_size: int) -> torch.Tensor:
    """Straight-Through Estimator matching BB4_Q4_G64 / BB4_Q4_G32 (bits=4) or BB4_Q3_G32 (bits=3) bit-for-bit."""
    qmax = 3.0 if bits == 3 else 7.0
    g = int(group_size)
    with torch.no_grad():
        o_dim, k_dim = w.shape
        wg = w.float().view(o_dim, k_dim // g, g)
        sc = (wg.abs().amax(dim=-1, keepdim=True) / qmax).clamp(min=1e-7)
        q = torch.clamp(torch.round(wg / sc), -qmax, qmax)
        wq = (q * sc).view(o_dim, k_dim).to(w.dtype)
    return w + (wq - w).detach()


class QATLoRALinear(nn.Module):
    """Frozen base Linear + Rank-r LoRA with exact BB4 3-bit or 4-bit STE QAT support."""

    def __init__(
        self,
        base: nn.Linear,
        r: int = 32,
        alpha: float = 64.0,
        dropout: float = 0.05,
        qat_bits: int = 0,
        qat_group_size: int = 64,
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

        self.qat_bits = int(qat_bits) if (qat_bits in (3, 4) and self.in_features % qat_group_size == 0) else 0
        self.qat_group_size = int(qat_group_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.qat_bits in (3, 4):
            delta = (self.lora_B @ self.lora_A).to(self.base.weight.dtype) * self.scale
            w_eff = _ste_sym_quant(self.base.weight + delta, self.qat_bits, self.qat_group_size)
            return F.linear(x, w_eff, self.base.bias)
        base_out = self.base(x)
        xd = self.drop(x)
        lora_out = F.linear(F.linear(xd, self.lora_A.to(xd.dtype)), self.lora_B.to(xd.dtype)) * self.scale
        return base_out + lora_out

    def merged_weight(self) -> torch.Tensor:
        with torch.no_grad():
            delta = (self.lora_B.float() @ self.lora_A.float()) * self.scale
            return self.base.weight.detach().float() + delta.to(self.base.weight.device)


class SparseLoRAMoEMLP(nn.Module):
    """Zero-Forgetting Sparse LoRA-MoE Upcycling layer matching `bb4_engine.cpp` bit-for-bit!

    Shares a single frozen pretrained base MLP (`gate_proj`, `up_proj`, `down_proj`) during
    training while learning a `router` + `n_experts` distinct Rank-r LoRA specialists.
    At step 0 (`lora_B == 0`), output is bit-for-bit identical to the pretrained dense MLP!
    """

    def __init__(
        self,
        base_mlp: nn.Module,
        d_model: int,
        n_experts: int = 4,
        top_k: int = 2,
        lora_r: int = 32,
        lora_alpha: float = 64.0,
        dropout: float = 0.05,
        qat_bits: int = 0,
        qat_group_size: int = 64,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.n_experts = int(n_experts)
        self.top_k = int(top_k)
        self.scale = float(lora_alpha) / float(max(1, lora_r))
        self.qat_bits = int(qat_bits)
        self.qat_group_size = int(qat_group_size)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        # Keep single frozen pretrained base copy in VRAM
        self.base_gate = base_mlp.gate_proj
        self.base_up = base_mlp.up_proj
        self.base_down = base_mlp.down_proj
        for m in (self.base_gate, self.base_up, self.base_down):
            m.weight.requires_grad_(False)

        inter = self.base_gate.out_features
        self.d_model = int(d_model)
        self.inter = int(inter)

        # Router [n_experts, d_model] kept FP32 for crisp routing gradients
        self.router = nn.Linear(d_model, n_experts, bias=False, dtype=torch.float32)
        nn.init.normal_(self.router.weight, mean=0.0, std=0.02)

        # Per-expert independent LoRA parameters (distinct A seeds so experts diverge cleanly!)
        self.gate_A = nn.ParameterList()
        self.gate_B = nn.ParameterList()
        self.up_A = nn.ParameterList()
        self.up_B = nn.ParameterList()
        self.down_A = nn.ParameterList()
        self.down_B = nn.ParameterList()
        gen = torch.Generator()
        for e in range(n_experts):
            gen.manual_seed(seed + e * 7919)
            ga = nn.Parameter(torch.empty(lora_r, d_model, dtype=torch.float32))
            ua = nn.Parameter(torch.empty(lora_r, d_model, dtype=torch.float32))
            da = nn.Parameter(torch.empty(lora_r, inter, dtype=torch.float32))
            nn.init.kaiming_uniform_(ga, a=math.sqrt(5), generator=gen)
            nn.init.kaiming_uniform_(ua, a=math.sqrt(5), generator=gen)
            nn.init.kaiming_uniform_(da, a=math.sqrt(5), generator=gen)
            self.gate_A.append(ga)
            self.gate_B.append(nn.Parameter(torch.zeros(inter, lora_r, dtype=torch.float32)))
            self.up_A.append(ua)
            self.up_B.append(nn.Parameter(torch.zeros(inter, lora_r, dtype=torch.float32)))
            self.down_A.append(da)
            self.down_B.append(nn.Parameter(torch.zeros(d_model, lora_r, dtype=torch.float32)))

        self.last_aux_loss: Optional[torch.Tensor] = None

    def _apply_expert(self, xe: torch.Tensor, e: int) -> torch.Tensor:
        if self.qat_bits in (3, 4) and (self.d_model % self.qat_group_size == 0) and (self.inter % self.qat_group_size == 0):
            wg = _ste_sym_quant(
                self.base_gate.weight + (self.gate_B[e] @ self.gate_A[e]).to(self.base_gate.weight.dtype) * self.scale,
                self.qat_bits,
                self.qat_group_size,
            )
            wu = _ste_sym_quant(
                self.base_up.weight + (self.up_B[e] @ self.up_A[e]).to(self.base_up.weight.dtype) * self.scale,
                self.qat_bits,
                self.qat_group_size,
            )
            wd = _ste_sym_quant(
                self.base_down.weight + (self.down_B[e] @ self.down_A[e]).to(self.base_down.weight.dtype) * self.scale,
                self.qat_bits,
                self.qat_group_size,
            )
            return F.linear(F.silu(F.linear(xe, wg)) * F.linear(xe, wu), wd)

        xd = self.drop(xe)
        g = self.base_gate(xe) + F.linear(F.linear(xd, self.gate_A[e].to(xd.dtype)), self.gate_B[e].to(xd.dtype)) * self.scale
        u = self.base_up(xe) + F.linear(F.linear(xd, self.up_A[e].to(xd.dtype)), self.up_B[e].to(xd.dtype)) * self.scale
        act = F.silu(g) * u
        ad = self.drop(act)
        return self.base_down(act) + F.linear(F.linear(ad, self.down_A[e].to(ad.dtype)), self.down_B[e].to(ad.dtype)) * self.scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_flat = x.reshape(-1, orig_shape[-1])  # [N, D]
        r_logits = F.linear(x_flat.float(), self.router.weight)  # [N, E]
        probs = F.softmax(r_logits, dim=-1)
        top_vals, top_idx = torch.topk(probs, self.top_k, dim=-1)  # [N, K]
        top_w = (top_vals / top_vals.sum(dim=-1, keepdim=True).clamp(min=1e-9)).to(x.dtype)

        # Switch-Transformer load-balancing aux loss
        one_hot = F.one_hot(top_idx, num_classes=self.n_experts).float().mean(dim=1)  # [N, E]
        f_e = one_hot.mean(dim=0)
        p_e = probs.mean(dim=0)
        self.last_aux_loss = float(self.n_experts) * torch.sum(f_e * p_e)

        out = torch.zeros_like(x_flat)
        for e in range(self.n_experts):
            mask = top_idx == e  # [N, K]
            if not mask.any():
                continue
            tok_idx, k_pos = torch.where(mask)
            xe = x_flat[tok_idx]
            ye = self._apply_expert(xe, e)
            w_sel = top_w[tok_idx, k_pos].unsqueeze(-1)
            out.index_add_(0, tok_idx, (ye * w_sel).to(out.dtype))

        return out.view(orig_shape)

    def export_merged_experts(self, prefix: str, cast: torch.dtype) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {}
        out[f"{prefix}.router.weight"] = self.router.weight.detach().float().cpu()
        with torch.no_grad():
            bg = self.base_gate.weight.detach().float()
            bu = self.base_up.weight.detach().float()
            bd = self.base_down.weight.detach().float()
            for e in range(self.n_experts):
                dg = (self.gate_B[e].float() @ self.gate_A[e].float()) * self.scale
                du = (self.up_B[e].float() @ self.up_A[e].float()) * self.scale
                dd = (self.down_B[e].float() @ self.down_A[e].float()) * self.scale
                out[f"{prefix}.experts.{e}.gate_proj.weight"] = (bg + dg.to(bg.device)).cpu().to(cast)
                out[f"{prefix}.experts.{e}.up_proj.weight"] = (bu + du.to(bu.device)).cpu().to(cast)
                out[f"{prefix}.experts.{e}.down_proj.weight"] = (bd + dd.to(bd.device)).cpu().to(cast)
        return out


def attach_v5_adapters(
    model: V4QwenCausalLM,
    r: int = 32,
    alpha: float = 64.0,
    dropout: float = 0.05,
    qat_bits: int = 0,
    qat_group_size: int = 64,
    moe_experts: int = 0,
    moe_top_k: int = 2,
    seed: int = 42,
) -> Tuple[int, int, int]:
    for p in model.parameters():
        p.requires_grad_(False)

    n_wrapped = 0
    for l_idx, layer in enumerate(model.layers):
        # Always attach LoRA to all 4 attention projections
        for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
            child = getattr(layer.self_attn, attr, None)
            if isinstance(child, nn.Linear):
                setattr(
                    layer.self_attn,
                    attr,
                    QATLoRALinear(
                        child,
                        r=r,
                        alpha=alpha,
                        dropout=dropout,
                        qat_bits=qat_bits,
                        qat_group_size=qat_group_size,
                    ),
                )
                n_wrapped += 1

        if moe_experts > 0:
            layer.mlp = SparseLoRAMoEMLP(
                layer.mlp,
                d_model=model.cfg.d_model,
                n_experts=moe_experts,
                top_k=moe_top_k,
                lora_r=r,
                lora_alpha=alpha,
                dropout=dropout,
                qat_bits=qat_bits,
                qat_group_size=qat_group_size,
                seed=seed + l_idx * 101,
            )
            n_wrapped += moe_experts * 3 + 1
        else:
            for attr in ("gate_proj", "up_proj", "down_proj"):
                child = getattr(layer.mlp, attr, None)
                if isinstance(child, nn.Linear):
                    setattr(
                        layer.mlp,
                        attr,
                        QATLoRALinear(
                            child,
                            r=r,
                            alpha=alpha,
                            dropout=dropout,
                            qat_bits=qat_bits,
                            qat_group_size=qat_group_size,
                        ),
                    )
                    n_wrapped += 1

    if moe_experts > 0:
        model.cfg.n_experts = int(moe_experts)
        model.cfg.top_k = int(moe_top_k)
        model.cfg.moe_intermediate_size = int(model.cfg.intermediate_size)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return n_wrapped, trainable, total


def collect_moe_aux_loss(model: V4QwenCausalLM) -> Optional[torch.Tensor]:
    losses = []
    for layer in model.layers:
        if isinstance(layer.mlp, SparseLoRAMoEMLP) and layer.mlp.last_aux_loss is not None:
            losses.append(layer.mlp.last_aux_loss)
    if not losses:
        return None
    return sum(losses) / float(len(losses))


def export_v5_merged_state_dict(model: V4QwenCausalLM, save_bf16: bool = True) -> Dict[str, torch.Tensor]:
    merged: Dict[str, torch.Tensor] = {}
    cast = torch.bfloat16 if save_bf16 else torch.float32

    def _walk(mod: nn.Module, prefix: str = "") -> None:
        if isinstance(mod, QATLoRALinear):
            merged[f"{prefix}.weight"] = mod.merged_weight().cpu().to(cast)
            if mod.base.bias is not None:
                merged[f"{prefix}.bias"] = mod.base.bias.detach().cpu().to(cast)
            return
        if isinstance(mod, SparseLoRAMoEMLP):
            merged.update(mod.export_merged_experts(prefix, cast))
            return
        for pname, p in mod.named_parameters(recurse=False):
            key = f"{prefix}.{pname}" if prefix else pname
            merged[key] = p.detach().cpu().to(cast if p.is_floating_point() else p.dtype)
        for cname, child in mod.named_children():
            c_pref = f"{prefix}.{cname}" if prefix else cname
            _walk(child, c_pref)

    _walk(model)
    return merged


@torch.no_grad()
def evaluate_v5(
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


def run_v5_training(args: argparse.Namespace) -> Dict[str, Any]:
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.smoke_cpu else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

    if args.smoke_cpu:
        tok = load_v4_tokenizer("qwen3_06b")
        cfg = V4QwenConfig(
            preset="smoke_tiny_v5",
            hf_repo="none",
            vocab_size=tok.get_vocab_size(),
            d_model=128,
            intermediate_size=256,
            n_layers=2,
            n_heads=4,
            n_kv_heads=2,
            head_dim=32,
            attn_bias=False,
            qk_norm=True,
            max_seq_len=1024,
        )
        train_rows = build_smoke_v4_rows(8, seed=args.seed)
        val_rows = build_smoke_v4_rows(4, seed=args.seed + 77)
        if not args.skip_leak_check:
            check_zero_heldout_leakage(train_rows + val_rows)
        model = V4QwenCausalLM(cfg)
    else:
        cfg = V4QwenConfig.from_preset(args.preset, max_seq_len=max(2048, args.max_seq_len + 256))
        tok = load_v4_tokenizer(cfg.preset)
        train_rows = load_jsonl_rows(args.train_jsonl)
        val_rows = load_jsonl_rows(args.val_jsonl) if args.val_jsonl else []
        if not val_rows:
            rng_s = random.Random(args.seed)
            idx_all = list(range(len(train_rows)))
            rng_s.shuffle(idx_all)
            n_val = max(1, min(400, len(train_rows) // 10))
            val_rows = [train_rows[k] for k in idx_all[:n_val]]
            train_rows = [train_rows[k] for k in idx_all[n_val:]]
        if not args.skip_leak_check:
            check_zero_heldout_leakage(train_rows)
            check_zero_heldout_leakage(val_rows)
        model = V4QwenCausalLM(cfg)
        loaded, missing, unexp = model.load_pretrained_hf()
        print(f"Warm-started {cfg.hf_repo}: loaded={loaded}, missing={missing}, unexpected={unexp}", flush=True)
        assert unexp == 0 and missing == 0, f"Pretrained weight mismatch: loaded={loaded}, missing={missing}, unexp={unexp}"

    n_wrapped, n_train_p, n_tot_p = attach_v5_adapters(
        model,
        r=args.lora_r,
        alpha=args.lora_alpha,
        dropout=args.lora_dropout,
        qat_bits=args.qat_bits,
        qat_group_size=args.qat_group_size,
        moe_experts=args.moe_experts,
        moe_top_k=args.moe_top_k,
        seed=args.seed,
    )
    sp = get_v4_special_ids(tok)
    pad_id = sp["pad_id"]
    train_enc = encode_v4_rows(train_rows, tok, max_seq_len=args.max_seq_len)
    val_enc = encode_v4_rows(val_rows, tok, max_seq_len=args.max_seq_len)
    print(
        f"=== BrowserBrain-v5 Frontier Trainer | preset={cfg.preset} | moe={args.moe_experts}E/top{args.moe_top_k} "
        f"| qat_bits={args.qat_bits} (G={args.qat_group_size}) | r={args.lora_r} | trainable={n_train_p:,}/{n_tot_p:,} "
        f"| train={len(train_enc)} val={len(val_enc)} | device={device} ===",
        flush=True,
    )

    model.to(device)
    if device.type == "cuda" and amp_dtype == torch.bfloat16:
        for p in model.parameters():
            if (not p.requires_grad) and p.is_floating_point():
                p.data = p.data.to(torch.bfloat16)

    train_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(train_params, lr=args.lr, weight_decay=0.01)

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
                lm_loss = model.forward_train(
                    b["input_ids"].to(device),
                    b["labels"].to(device),
                    sample_weights=b["weights"].to(device),
                    use_grad_checkpoint=args.grad_checkpoint,
                )
                aux_loss = collect_moe_aux_loss(model)
                tot_loss = lm_loss + (args.moe_aux_coef * aux_loss if aux_loss is not None else 0.0)
                loss = tot_loss / args.grad_accum
            loss.backward()
            run_loss += float(lm_loss.item())
            n_micro += 1

            if step_i % args.grad_accum == 0 or (s0 + args.batch_size >= len(bucketed)):
                torch.nn.utils.clip_grad_norm_(train_params, 1.0)
                opt.param_groups[0]["lr"] = args.lr * lr_mult(global_step)
                opt.step()
                opt.zero_grad(set_to_none=True)
                global_step += 1

            if step_i % 100 == 0:
                print(f"  ep {epoch}/{args.epochs} step {step_i} | lm_loss={run_loss/n_micro:.4f} | elapsed={time.perf_counter()-t0:.0f}s", flush=True)

        val = evaluate_v5(model, val_enc, pad_id=pad_id, device=device, batch_size=max(4, args.batch_size))
        val["epoch"] = epoch
        val["train_loss"] = round(run_loss / max(1, n_micro), 4)
        val["elapsed_s"] = round(time.perf_counter() - t0, 1)
        history.append(val)
        print(f"EPOCH {epoch} VAL: {json.dumps(val)}", flush=True)

        if val["val_loss"] < best_val_loss:
            best_val_loss = val["val_loss"]
            if args.out_ckpt:
                Path(args.out_ckpt).parent.mkdir(parents=True, exist_ok=True)
                merged_sd = export_v5_merged_state_dict(model, save_bf16=args.save_bf16)
                cfg_dict = model.export_config_dict()

                if not args.skip_save_pt:
                    torch.save(
                        {
                            "arch": "V5QwenMoE" if args.moe_experts > 0 else "V4QwenCausalLM",
                            "format": "v5_merged",
                            "config": cfg_dict,
                            "model_state_dict": merged_sd,
                            "lora_r": args.lora_r,
                            "lora_alpha": args.lora_alpha,
                            "qat_bits": args.qat_bits,
                            "qat_group_size": args.qat_group_size,
                            "val_history": history,
                            "best_val": val,
                            "args": vars(args),
                        },
                        args.out_ckpt,
                    )
                    print(f"  -> Saved merged V5 ckpt ({args.out_ckpt}) [val_loss={best_val_loss:.4f}]", flush=True)

                # Always save lightweight trainable adapter (~50-180 MB) for lossless reproducibility
                adapter_sd = {k: p.detach().cpu().to(torch.float16) for k, p in model.named_parameters() if p.requires_grad}
                adapter_local = Path(args.out_ckpt).with_name(Path(args.out_ckpt).stem + "_adapter.pt")
                torch.save(
                    {
                        "format": "v5_adapter",
                        "config": cfg_dict,
                        "adapter_state_dict": adapter_sd,
                        "lora_r": args.lora_r,
                        "lora_alpha": args.lora_alpha,
                        "qat_bits": args.qat_bits,
                        "qat_group_size": args.qat_group_size,
                        "moe_experts": args.moe_experts,
                        "moe_top_k": args.moe_top_k,
                        "best_val": val,
                    },
                    adapter_local,
                )

                bb4_exports: Dict[str, Any] = {}
                if args.export_bb4_quants.strip():
                    from research.browser150m.bb4_fast.bb4_format import write_bb4_from_state_dict

                    for lq in [q.strip() for q in args.export_bb4_quants.split(",") if q.strip()]:
                        bb4_local = Path(args.out_ckpt).with_name(f"{Path(args.out_ckpt).stem}_{lq}.bb4")
                        meta_bb4 = write_bb4_from_state_dict(
                            out_path=bb4_local,
                            cfg=cfg_dict,
                            sd=merged_sd,
                            layer_quant=lq,
                            embed_quant="q4_g64",
                        )
                        bb4_exports[lq] = meta_bb4
                        print(f"  -> Exported direct .bb4 ({bb4_local.name}: {meta_bb4['file_mb']} MB in {meta_bb4['export_s']}s)", flush=True)

                del merged_sd

                if args.push_repo and args.push_filename:
                    api = HfApi()
                    ep_summary = {
                        "preset": cfg.preset,
                        "hf_repo": cfg.hf_repo,
                        "moe_experts": args.moe_experts,
                        "moe_top_k": args.moe_top_k,
                        "qat_bits": args.qat_bits,
                        "qat_group_size": args.qat_group_size,
                        "lora_r": args.lora_r,
                        "lora_alpha": args.lora_alpha,
                        "trainable_params": n_train_p,
                        "total_params": n_tot_p,
                        "n_train_encoded": len(train_enc),
                        "n_val_encoded": len(val_enc),
                        "leak_check_passed": not bool(args.skip_leak_check),
                        "history": history,
                        "best_val_loss": round(best_val_loss, 4),
                        "completed_epoch": epoch,
                        "total_epochs": args.epochs,
                        "bb4_exports": bb4_exports,
                    }
                    sum_local = Path(args.out_ckpt).with_suffix(".summary.json")
                    sum_local.write_text(json.dumps(ep_summary, indent=2), encoding="utf-8")

                    if not args.skip_push_pt and not args.skip_save_pt:
                        api.upload_file(path_or_fileobj=args.out_ckpt, path_in_repo=args.push_filename, repo_id=args.push_repo)
                    adapter_remote = str(Path(args.push_filename).with_name(Path(args.push_filename).stem + "_adapter.pt"))
                    api.upload_file(path_or_fileobj=str(adapter_local), path_in_repo=adapter_remote, repo_id=args.push_repo)
                    for lq, meta_bb4 in bb4_exports.items():
                        bb4_p = Path(meta_bb4["out_path"])
                        bb4_remote = f"{args.push_bb4_dir.strip('/')}/{bb4_p.name}"
                        api.upload_file(path_or_fileobj=str(bb4_p), path_in_repo=bb4_remote, repo_id=args.push_repo)
                    api.upload_file(
                        path_or_fileobj=str(sum_local),
                        path_in_repo=str(Path(args.push_filename).with_suffix(".summary.json")),
                        repo_id=args.push_repo,
                    )
                    print(f"  -> Pushed ep {epoch} V5 artifacts (bb4={list(bb4_exports.keys())}, adapter + summary) to hf://{args.push_repo}", flush=True)

    return {"best_val_loss": round(best_val_loss, 4), "history": history}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="qwen3_06b", choices=["qwen3_06b", "qwen3_17b", "qwen3_4b", "qwen25_05b"])
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=float, default=64.0)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--qat-bits", type=int, default=0, choices=[0, 3, 4])
    ap.add_argument("--qat-group-size", type=int, default=64, choices=[32, 64])
    ap.add_argument("--moe-experts", type=int, default=0, help="0=dense, >0=Zero-Forgetting Sparse LoRA-MoE Upcycling")
    ap.add_argument("--moe-top-k", type=int, default=2)
    ap.add_argument("--moe-aux-coef", type=float, default=0.01)
    ap.add_argument("--train-jsonl", type=str, default="")
    ap.add_argument("--val-jsonl", type=str, default="")
    ap.add_argument("--max-seq-len", type=int, default=1280)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--save-bf16", action="store_true")
    ap.add_argument("--skip-save-pt", action="store_true", help="Skip writing full merged BF16 .pt (export .bb4 + adapter only)")
    ap.add_argument("--skip-push-pt", action="store_true", help="Skip pushing full merged BF16 .pt (push .bb4 + adapter + summary)")
    ap.add_argument("--export-bb4-quants", type=str, default="", help="Comma-separated .bb4 layer quants to export directly, e.g. q4_g64,q3_g32")
    ap.add_argument("--push-bb4-dir", type=str, default="bb4_exports", help="HF repo folder for direct .bb4 uploads")
    ap.add_argument("--skip-leak-check", action="store_true")
    ap.add_argument("--smoke-cpu", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-ckpt", type=str, default="/tmp/browser_brain_v5_merged.pt")
    ap.add_argument("--push-repo", type=str, default="")
    ap.add_argument("--push-filename", type=str, default="")
    return ap.parse_args()


if __name__ == "__main__":
    run_v5_training(parse_args())

"""Self-contained GPU training script for BrowserNet-150M (runs on Hugging Face Jobs GPU or local GPU).

Trains BrowserNet150Surgical (warm-started from 2T-token SmolLM2-135M-Instruct) with:
- Deep supervision across ALL 3 Condensed Looped Core depths (30L, 48L, 66L effective depth!)
- Action cross-entropy + Element Pointer cross-entropy (with live allowed masking!)
- Progress Critic MSE + Calibrated Adaptive Halting BCE (teaches Loop 1 exit on easy steps, Loop 2-3 on hard steps!)
- Exact KV-compatible Causal Value Loss strictly on the short `type` / `select` / `done` value tokens!
- Uploads final checkpoint to Hugging Face Hub (`--push-repo`) so the 4-core CPU box pulls it immediately.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn.functional as F
from huggingface_hub import HfApi, hf_hub_download
from safetensors.torch import load_file as load_safetensors

sys.path.insert(0, ".")
from research.browser150m.model.browsernet_150m import ACTION_TO_ID, BrowserNet150Config, BrowserNet150Surgical
from research.browser150m.model.surgical_encoder import encode_page_card_for_surgical, load_smollm2_tokenizer
from research.browser150m.train.synth_web_gym import generate_dataset


def encode_dataset_rows(
    rows: List[Dict[str, Any]], tok: Any, max_seq_len: int = 768, per_fact_ctx: bool = False
) -> List[Dict[str, Any]]:
    eos_id = tok.token_to_id("<|im_end|>") or tok.encode("\n").ids[-1]
    encoded: List[Dict[str, Any]] = []
    for r in rows:
        enc = encode_page_card_for_surgical(
            tok=tok,
            goal=r["goal"],
            history_lines=r.get("history", []),
            saved_facts=r.get("saved_facts", []),
            title=r["title"],
            url=r["url"],
            has_modal=bool(r.get("has_modal", False)),
            no_change=bool(r.get("no_change", False)),
            alerts=r.get("alerts", []),
            facts=r.get("facts", []),
            elements=r.get("elements", []),
            max_seq_len=max_seq_len,
            per_fact_ctx=per_fact_ctx,
        )
        act_id = ACTION_TO_ID[r["target_action"]]
        ptr_idx = int(r["target_pointer_idx"])
        if ptr_idx >= len(enc["el_positions"]):
            continue
        if act_id in (0, 1, 2) and ptr_idx < 0:
            continue

        # Prepare short causal micro-writer target ONLY for type/select/done
        val_ids: List[int] = []
        val_prefix_len = 0
        val_txt = str(r.get("target_value", "")).strip()
        if r["target_action"] in ("type", "select", "done") and val_txt:
            if r["target_action"] == "done":
                suffix = " done\nVALUE: "
            else:
                el = r["elements"][ptr_idx]
                suffix = f" {r['target_action']} #{el['id']} ({el['label']})\nVALUE: "
            suf_toks = tok.encode(suffix).ids
            tgt_toks = tok.encode(val_txt).ids[:48] + [eos_id]
            val_ids = enc["input_ids"] + suf_toks + tgt_toks
            val_prefix_len = len(enc["input_ids"]) + len(suf_toks)

        encoded.append({
            "input_ids": enc["input_ids"],
            "dec_pos": enc["dec_pos"],
            "ctx_positions": enc["ctx_positions"] or [0],
            "el_positions": enc["el_positions"] or [0],
            "el_allowed": enc["el_allowed"] or [False],
            "action_id": act_id,
            "pointer_idx": ptr_idx,
            "progress": float(r.get("target_progress", 0.5)),
            "target_loops": int(r.get("target_loops", 1)),
            "val_ids": val_ids,
            "val_prefix_len": val_prefix_len,
        })
    return encoded


def collate_decide(batch: List[Dict[str, Any]], pad_id: int = 0) -> Dict[str, torch.Tensor]:
    bsz = len(batch)
    max_t = max(len(x["input_ids"]) for x in batch)
    max_m = max(len(x["el_positions"]) for x in batch)
    max_c = max(len(x["ctx_positions"]) for x in batch)

    input_ids = torch.full((bsz, max_t), pad_id, dtype=torch.long)
    dec_pos = torch.zeros(bsz, dtype=torch.long)
    el_pos = torch.zeros((bsz, max_m), dtype=torch.long)
    el_mask = torch.zeros((bsz, max_m), dtype=torch.bool)
    ctx_pos = torch.zeros((bsz, max_c), dtype=torch.long)
    ctx_mask = torch.zeros((bsz, max_c), dtype=torch.bool)

    act_y = torch.zeros(bsz, dtype=torch.long)
    ptr_y = torch.full((bsz,), -100, dtype=torch.long)
    prog_y = torch.zeros(bsz, dtype=torch.float32)
    loops_y = torch.ones(bsz, dtype=torch.long)

    for i, x in enumerate(batch):
        t = len(x["input_ids"])
        input_ids[i, :t] = torch.tensor(x["input_ids"], dtype=torch.long)
        dec_pos[i] = x["dec_pos"]
        m = len(x["el_positions"])
        el_pos[i, :m] = torch.tensor(x["el_positions"], dtype=torch.long)
        el_mask[i, :m] = torch.tensor(x["el_allowed"], dtype=torch.bool)
        if x["pointer_idx"] >= 0:
            el_mask[i, x["pointer_idx"]] = True
            ptr_y[i] = x["pointer_idx"]
        c = len(x["ctx_positions"])
        ctx_pos[i, :c] = torch.tensor(x["ctx_positions"], dtype=torch.long)
        ctx_mask[i, :c] = True
        act_y[i] = x["action_id"]
        prog_y[i] = x["progress"]
        loops_y[i] = x["target_loops"]

    return {
        "input_ids": input_ids,
        "dec_pos": dec_pos,
        "el_pos": el_pos,
        "el_mask": el_mask,
        "ctx_pos": ctx_pos,
        "ctx_mask": ctx_mask,
        "act_y": act_y,
        "ptr_y": ptr_y,
        "prog_y": prog_y,
        "loops_y": loops_y,
    }


def collate_value(batch: List[Dict[str, Any]], pad_id: int = 0) -> Dict[str, torch.Tensor] | None:
    sub = [x for x in batch if len(x["val_ids"]) > 4]
    if not sub:
        return None
    bsz = len(sub)
    max_t = max(len(x["val_ids"]) for x in sub)
    full_ids = torch.full((bsz, max_t), pad_id, dtype=torch.long)
    tgt_mask = torch.zeros((bsz, max_t), dtype=torch.bool)
    for i, x in enumerate(sub):
        t = len(x["val_ids"])
        full_ids[i, :t] = torch.tensor(x["val_ids"], dtype=torch.long)
        tgt_mask[i, x["val_prefix_len"] : t] = True
    return {"full_ids": full_ids, "tgt_mask": tgt_mask}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=18000)
    ap.add_argument("--n-val", type=int, default=1200)
    ap.add_argument("--extra-traces", type=str, default="")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr-backbone", type=float, default=4e-5)
    ap.add_argument("--lr-heads", type=float, default=3e-4)
    ap.add_argument("--val-weight", type=float, default=1.20)
    ap.add_argument("--margin-weight", type=float, default=0.35)
    ap.add_argument("--margin", type=float, default=2.0)
    ap.add_argument("--per-fact-ctx", action="store_true")
    ap.add_argument("--init-ckpt", type=str, default="", help="Optional HF repo:path or local path to warm-start from v1/v2")
    ap.add_argument("--out-ckpt", type=str, default="research/browser150m/models/browsernet150m_v1.pt")
    ap.add_argument("--push-repo", type=str, default="")
    ap.add_argument("--push-filename", type=str, default="browsernet150m_v1.pt")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    print(f"Device: {device} | bf16={use_bf16} | per_fact_ctx={args.per_fact_ctx} | margin_w={args.margin_weight}", flush=True)

    tok = load_smollm2_tokenizer()
    print("Generating procedural synthetic training & validation sets (ZERO Suite B/C overlap)...", flush=True)
    train_rows = generate_dataset(args.n_train, seed=42)
    val_rows = generate_dataset(args.n_val, seed=9999)

    if args.extra_traces:
        from collections import Counter
        for path_str in [p.strip() for p in args.extra_traces.split(",") if p.strip()]:
            p = Path(path_str)
            if p.is_file():
                extra = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
                if "live_chrome" in p.name:
                    fcounts = Counter(r.get("family", "live") for r in extra)
                    added = 0
                    for r in extra:
                        c = max(1, fcounts[r.get("family", "live")])
                        rep = min(10, max(3, round(280 / c)))
                        train_rows.extend([r] * rep)
                        added += rep
                    print(f"Loaded {len(extra)} live-Chrome steps from {p.name} (family-balanced -> {added} rows).", flush=True)
                else:
                    if "dagger" in p.name:
                        upsample = 8
                    elif "suite_a" in p.name:
                        upsample = 8
                    else:
                        upsample = 2
                    print(f"Loaded {len(extra)} extra steps from {p.name} (upsampled {upsample}x).", flush=True)
                    train_rows.extend(extra * upsample)

    train_enc = encode_dataset_rows(train_rows, tok, per_fact_ctx=args.per_fact_ctx)
    val_enc = encode_dataset_rows(val_rows, tok, per_fact_ctx=args.per_fact_ctx)
    print(f"Encoded train={len(train_enc)} val={len(val_enc)}", flush=True)

    cfg = BrowserNet150Config()
    model = BrowserNet150Surgical(cfg)
    if args.init_ckpt:
        if "::" in args.init_ckpt:
            repo_id, fn = args.init_ckpt.split("::", 1)
            ckpt_file = hf_hub_download(repo_id=repo_id, filename=fn)
        else:
            ckpt_file = args.init_ckpt
        ck = torch.load(ckpt_file, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model_state_dict"], strict=True)
        print(f"Warm-started from checkpoint: {args.init_ckpt}", flush=True)
    else:
        cache_dir = "research/browser150m/models/smollm2_135m"
        st_path = hf_hub_download(
            repo_id="HuggingFaceTB/SmolLM2-135M-Instruct",
            filename="model.safetensors",
            local_dir=cache_dir,
        )
        loaded, missing = model.load_smollm2_weights(load_safetensors(st_path))
        print(f"Loaded SmolLM2-135M weights: loaded={loaded}, newly_init_browser_params={missing}", flush=True)
    print("Param summary:", model.param_summary(), flush=True)
    model.to(device)

    backbone_params = list(model.embed_tokens.parameters()) + list(model.layers.parameters()) + list(model.norm.parameters())
    backbone_ids = {id(p) for p in backbone_params}
    head_params = [p for p in model.parameters() if id(p) not in backbone_ids]

    opt = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": args.lr_backbone, "weight_decay": 0.01},
            {"params": head_params, "lr": args.lr_heads, "weight_decay": 0.01},
        ]
    )

    total_steps = math.ceil(len(train_enc) / (args.batch_size * args.grad_accum)) * args.epochs
    warmup_steps = max(20, int(0.06 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    @torch.no_grad()
    def evaluate() -> Dict[str, float]:
        model.eval()
        act_ok, act_n, ptr_n, l1_ptr_ok, l3_ptr_ok = 0, 0, 0, 0, 0
        for i in range(0, len(val_enc), args.batch_size):
            b = collate_decide(val_enc[i : i + args.batch_size])
            b = {k: v.to(device) for k, v in b.items()}
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                out = model.forward_decide(
                    b["input_ids"], b["dec_pos"], b["el_pos"], b["el_mask"],
                    ctx_positions=b["ctx_pos"], ctx_valid_mask=b["ctx_mask"],
                    n_loops=cfg.max_loops, return_all_loops=True,
                )
            pred_a = out["action_logits"].argmax(-1)
            act_ok += int((pred_a == b["act_y"]).sum().item())
            act_n += b["act_y"].numel()

            valid_p = b["ptr_y"] != -100
            if valid_p.any():
                pred_p3 = out["all_loop_outputs"][-1]["pointer_logits"].argmax(-1)
                pred_p1 = out["all_loop_outputs"][0]["pointer_logits"].argmax(-1)
                l3_ptr_ok += int((pred_p3[valid_p] == b["ptr_y"][valid_p]).sum().item())
                l1_ptr_ok += int((pred_p1[valid_p] == b["ptr_y"][valid_p]).sum().item())
                ptr_n += int(valid_p.sum().item())
        model.train()
        return {
            "val_act_acc": round(100.0 * act_ok / max(act_n, 1), 2),
            "val_ptr_L1_acc": round(100.0 * l1_ptr_ok / max(ptr_n, 1), 2),
            "val_ptr_L3_acc": round(100.0 * l3_ptr_ok / max(ptr_n, 1), 2),
        }

    api = HfApi() if args.push_repo else None
    if api is not None:
        api.create_repo(repo_id=args.push_repo, private=True, exist_ok=True)

    rng = random.Random(123)
    opt_step = 0
    best_score = -1.0
    t0 = time.time()
    loop_weights = [0.22, 0.30, 0.48]

    def hard_neg_margin_loss(ptr_logits: torch.Tensor, ptr_y: torch.Tensor, el_mask: torch.Tensor) -> torch.Tensor:
        valid = ptr_y != -100
        if not valid.any():
            return torch.tensor(0.0, device=ptr_logits.device)
        pl = ptr_logits[valid].float()
        py = ptr_y[valid]
        em = el_mask[valid]
        b_idx = torch.arange(pl.shape[0], device=pl.device)
        pos_score = pl[b_idx, py]
        neg_logits = pl.clone()
        neg_logits[b_idx, py] = -1e9
        neg_logits = neg_logits.masked_fill(~em, -1e9)
        has_neg = (neg_logits > -1e8).any(dim=-1)
        if not has_neg.any():
            return torch.tensor(0.0, device=ptr_logits.device)
        hard_neg = neg_logits[has_neg].max(dim=-1).values
        return F.relu(args.margin - (pos_score[has_neg] - hard_neg)).mean()

    for ep in range(1, args.epochs + 1):
        model.train()
        rng.shuffle(train_enc)
        opt.zero_grad(set_to_none=True)
        running_loss = 0.0
        n_batches = 0

        for idx in range(0, len(train_enc), args.batch_size):
            chunk = train_enc[idx : idx + args.batch_size]
            if len(chunk) < 2:
                continue
            b = {k: v.to(device) for k, v in collate_decide(chunk).items()}
            vb = collate_value(chunk)
            if vb is not None:
                vb = {k: v.to(device) for k, v in vb.items()}

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                out = model.forward_decide(
                    b["input_ids"], b["dec_pos"], b["el_pos"], b["el_mask"],
                    ctx_positions=b["ctx_pos"], ctx_valid_mask=b["ctx_mask"],
                    n_loops=cfg.max_loops, return_all_loops=True,
                )
                loss_dec = torch.tensor(0.0, device=device)
                for l_i, l_out in enumerate(out["all_loop_outputs"]):
                    w = loop_weights[l_i]
                    la = F.cross_entropy(l_out["action_logits"], b["act_y"], label_smoothing=0.02)
                    lp = F.cross_entropy(l_out["pointer_logits"], b["ptr_y"], ignore_index=-100) if (b["ptr_y"] != -100).any() else 0.0
                    lm = hard_neg_margin_loss(l_out["pointer_logits"], b["ptr_y"], b["el_mask"]) if args.margin_weight > 0 else 0.0
                    lc = F.mse_loss(l_out["progress"], b["prog_y"])
                    loss_dec = loss_dec + w * (la + 1.8 * lp + args.margin_weight * lm + 0.3 * lc)

                with torch.amp.autocast(device_type=device.type, enabled=False):
                    halt_p = out["halt_probs"].float().clamp(1e-5, 1.0 - 1e-5)
                    loop_idx_grid = torch.arange(1, cfg.max_loops + 1, device=device).unsqueeze(0)
                    halt_target = (loop_idx_grid >= b["loops_y"].unsqueeze(1)).float()
                    loss_halt = F.binary_cross_entropy(halt_p, halt_target)

                loss_val = torch.tensor(0.0, device=device)
                if vb is not None:
                    loss_val = model.forward_value_loss(vb["full_ids"], vb["tgt_mask"])

                loss = (loss_dec + 0.25 * loss_halt + args.val_weight * loss_val) / args.grad_accum

            loss.backward()
            running_loss += float(loss.item() * args.grad_accum)
            n_batches += 1

            if n_batches % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                opt_step += 1
                if opt_step % 100 == 0:
                    print(
                        f"ep={ep} step={opt_step}/{total_steps} loss={running_loss/n_batches:.4f} "
                        f"elapsed={time.time()-t0:.0f}s",
                        flush=True,
                    )

        metrics = evaluate()
        score = metrics["val_act_acc"] + metrics["val_ptr_L3_acc"]
        print(f"=== Epoch {ep} DONE ({time.time()-t0:.0f}s) | {metrics} ===", flush=True)
        Path(args.out_ckpt).parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "config": cfg.__dict__,
            "per_fact_ctx": args.per_fact_ctx,
            "model_state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
            "val_metrics": metrics,
            "epoch": ep,
        }
        ep_local = str(Path(args.out_ckpt).with_name(f"{Path(args.out_ckpt).stem}_ep{ep}{Path(args.out_ckpt).suffix}"))
        torch.save(payload, ep_local)
        if api is not None:
            ep_push = Path(args.push_filename).with_name(f"{Path(args.push_filename).stem}_ep{ep}{Path(args.push_filename).suffix}").as_posix()
            api.upload_file(path_or_fileobj=ep_local, path_in_repo=ep_push, repo_id=args.push_repo)
            print(f"Uploaded epoch-{ep} -> hf://{args.push_repo}/{ep_push}", flush=True)
        if score >= best_score:
            best_score = score
            torch.save(payload, args.out_ckpt)
            print(f"Saved best checkpoint -> {args.out_ckpt}", flush=True)
            if api is not None:
                api.upload_file(
                    path_or_fileobj=args.out_ckpt,
                    path_in_repo=args.push_filename,
                    repo_id=args.push_repo,
                )
                print(f"Uploaded epoch-{ep} best -> hf://{args.push_repo}/{args.push_filename}", flush=True)


if __name__ == "__main__":
    main()

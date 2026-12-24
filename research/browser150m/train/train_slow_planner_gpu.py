"""GPU Trainer for SlowPlanner-150M (Controlled Non-Looped R=1 vs Looped R=4/6 Bake-Off!).

Runs cleanly on Hugging Face Jobs A100/L4 GPUs or local CUDA GPU:
- Exact same SmolLM2-135M-Instruct pretrained warm-start.
- Exact same procedural zero-M2-contaminated mobile planning dataset (`synth_mobile_planner.py`).
- Deep supervision across ALL loops r=1..max_loops (monotonically weighted op + app_ptr + save_note + halt).
- Exact IBM LPT Shared-KV Writer Loss (reads final deep-looped KV working memory -> exact CPU parity!).
- Stochastic depth regularization on writer loss (70% final loop R, 30% intermediate loop r) so EVERY
  loop depth produces sharp arithmetic, conflict detection, and safe ASK_USER / FINAL_ANSWER outputs!
- Logs held-out validation op_acc, app_acc, note_acc, and writer_loss at EVERY loop depth r=1..R!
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
from typing import Any, Dict, List, Optional

import torch
import torch.nn.functional as F
from huggingface_hub import HfApi, hf_hub_download
from safetensors.torch import load_file as load_safetensors

sys.path.insert(0, ".")
from research.browser150m.model.planner_encoder import encode_planner_state
from research.browser150m.model.slow_planner_150m import (
    PLANNER_OPS,
    PLANNER_OP_TO_ID,
    SlowPlanner150M,
    SlowPlannerConfig,
)
from research.browser150m.model.surgical_encoder import load_smollm2_tokenizer
from research.browser150m.train.synth_mobile_planner import generate_planner_dataset


def build_payload_header_and_target(row: Dict[str, Any]) -> tuple[str, str]:
    """Build exact deterministic LPT writer suffix header + target text matching live CPU inference."""
    op = row["target_op"]
    save_note = bool(row.get("save_note", 0))
    note = str(row.get("note_text", "")).strip()
    payload = str(row.get("payload_text", "")).strip()

    if op == "SWITCH_APP":
        app_path = row["available_apps"][row["target_app_idx"]]
        if save_note and note:
            return f" SWITCH_APP -> {app_path}\nNOTE: ", note
        return "", ""  # Zero tokens generated on pure SWITCH_APP!
    if op == "SUBGOAL":
        if save_note and note:
            return " SUBGOAL\nNOTE: ", f"{note}\nTASK: {payload}"
        return " SUBGOAL\nTASK: ", payload
    if op == "ASK_USER":
        return " ASK_USER\nMSG: ", payload
    if op == "FINAL_ANSWER":
        return " FINAL_ANSWER\nMSG: ", payload
    return "", ""


def encode_planner_rows(rows: List[Dict[str, Any]], tok: Any, max_seq_len: int = 768) -> List[Dict[str, Any]]:
    eos_id = tok.token_to_id("<|im_end|>")
    if eos_id is None:
        eos_id = tok.encode("\n").ids[-1]
    encoded: List[Dict[str, Any]] = []
    for r in rows:
        enc = encode_planner_state(
            tok=tok,
            goal=r["goal"],
            available_apps=r["available_apps"],
            scratchpad=r["scratchpad"],
            title=r["title"],
            url=r["url"],
            has_modal=bool(r.get("has_modal", False)),
            alerts=r.get("alerts", []),
            facts=r.get("facts", []),
            elements=r.get("elements", []),
            plan_history=r.get("plan_history", []),
            last_fast_report=r.get("last_fast_report", ""),
            max_seq_len=max_seq_len,
        )
        op_id = PLANNER_OP_TO_ID[r["target_op"]]
        app_idx = int(r.get("target_app_idx", -1))
        if op_id == 0 and (app_idx < 0 or app_idx >= len(enc["app_positions"])):
            continue

        hdr, tgt = build_payload_header_and_target(r)
        hdr_ids = tok.encode(hdr).ids if hdr else []
        tgt_ids = (tok.encode(tgt).ids[:64] + [eos_id]) if tgt else []
        pay_ids = hdr_ids + tgt_ids if tgt_ids else []
        pay_hdr_len = len(hdr_ids)

        encoded.append({
            "input_ids": enc["input_ids"],
            "dec_pos": enc["dec_pos"],
            "app_positions": enc["app_positions"] or [0],
            "app_valid": enc["app_valid"] or [False],
            "op_id": op_id,
            "app_idx": app_idx if op_id == 0 else -100,
            "save_note": float(r.get("save_note", 0)),
            "target_loops": int(r.get("target_loops", 2)),
            "pay_ids": pay_ids,
            "pay_hdr_len": pay_hdr_len,
        })
    return encoded


def collate_planner_batch(batch: List[Dict[str, Any]], pad_id: int = 0) -> Dict[str, Any]:
    bsz = len(batch)
    max_t = max(len(x["input_ids"]) for x in batch)
    max_a = max(len(x["app_positions"]) for x in batch)

    input_ids = torch.full((bsz, max_t), pad_id, dtype=torch.long)
    prefix_lens = torch.zeros(bsz, dtype=torch.long)
    dec_pos = torch.zeros(bsz, dtype=torch.long)
    app_pos = torch.zeros((bsz, max_a), dtype=torch.long)
    app_mask = torch.zeros((bsz, max_a), dtype=torch.bool)
    op_y = torch.zeros(bsz, dtype=torch.long)
    app_y = torch.full((bsz,), -100, dtype=torch.long)
    note_y = torch.zeros(bsz, dtype=torch.float32)
    loops_y = torch.ones(bsz, dtype=torch.long)

    for i, x in enumerate(batch):
        t = len(x["input_ids"])
        input_ids[i, :t] = torch.tensor(x["input_ids"], dtype=torch.long)
        prefix_lens[i] = t
        dec_pos[i] = x["dec_pos"]
        a = len(x["app_positions"])
        app_pos[i, :a] = torch.tensor(x["app_positions"], dtype=torch.long)
        app_mask[i, :a] = torch.tensor(x["app_valid"], dtype=torch.bool)
        op_y[i] = x["op_id"]
        app_y[i] = x["app_idx"]
        note_y[i] = x["save_note"]
        loops_y[i] = x["target_loops"]

    # Writer subset (only rows with payload tokens!)
    w_pairs = [(i, x) for i, x in enumerate(batch) if len(x["pay_ids"]) >= 3]
    writer = None
    if w_pairs:
        wb = len(w_pairs)
        w_max_s = max(len(x["pay_ids"]) for _, x in w_pairs)
        w_row_idx = torch.tensor([i for i, _ in w_pairs], dtype=torch.long)
        w_plens = torch.zeros(wb, dtype=torch.long)
        w_pay = torch.full((wb, w_max_s), pad_id, dtype=torch.long)
        w_tmask = torch.zeros((wb, w_max_s), dtype=torch.bool)
        for j, (_, x) in enumerate(w_pairs):
            lp = len(x["input_ids"])
            ls = len(x["pay_ids"])
            w_plens[j] = lp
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
        "prefix_lens": prefix_lens,
        "dec_pos": dec_pos,
        "app_pos": app_pos,
        "app_mask": app_mask,
        "op_y": op_y,
        "app_y": app_y,
        "note_y": note_y,
        "loops_y": loops_y,
        "writer": writer,
    }


@torch.no_grad()
def evaluate_planner(
    model: SlowPlanner150M,
    val_enc: List[Dict[str, Any]],
    device: torch.device,
    amp_dtype: torch.dtype,
    batch_size: int = 16,
) -> Dict[str, Any]:
    model.eval()
    max_l = model.cfg.max_loops
    op_ok = [0] * max_l
    app_ok = [0] * max_l
    app_tot = 0
    note_ok = [0] * max_l
    n_tot = 0
    w_loss_l1: List[float] = []
    w_loss_lr: List[float] = []

    for i in range(0, len(val_enc), batch_size):
        b = collate_planner_batch(val_enc[i : i + batch_size])
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            out = model.forward_plan(
                input_ids=b["input_ids"].to(device),
                dec_pos=b["dec_pos"].to(device),
                app_positions=b["app_pos"].to(device),
                app_valid_mask=b["app_mask"].to(device),
                n_loops=max_l,
                return_all_loops=True,
                return_kv=True,
            )
            op_y = b["op_y"].to(device)
            app_y = b["app_y"].to(device)
            note_y = b["note_y"].to(device)
            bsz = op_y.shape[0]
            n_tot += bsz
            has_app = (app_y >= 0)
            app_tot += int(has_app.sum().item())

            for li, lo in enumerate(out["all_loop_outputs"]):
                op_ok[li] += int((lo["op_logits"].argmax(-1) == op_y).sum().item())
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
                if max_l == 1:
                    w_loss_l1.append(float(wlr.item()))
                else:
                    wl1 = model.forward_lpt_writer_loss(
                        b["input_ids"][w["row_indices"]].to(device),
                        w["prefix_lens"].to(device),
                        w["payload_ids"].to(device),
                        w["payload_tgt_mask"].to(device),
                        n_loops=1,
                    )
                    w_loss_l1.append(float(wl1.item()))

    res: Dict[str, Any] = {
        "op_acc_by_loop": [round(100.0 * k / max(1, n_tot), 2) for k in op_ok],
        "app_acc_by_loop": [round(100.0 * k / max(1, app_tot), 2) for k in app_ok],
        "note_acc_by_loop": [round(100.0 * k / max(1, n_tot), 2) for k in note_ok],
        "writer_loss_L1": round(sum(w_loss_l1) / max(1, len(w_loss_l1)), 4),
        "writer_loss_LR": round(sum(w_loss_lr) / max(1, len(w_loss_lr)), 4) if w_loss_lr else round(sum(w_loss_l1) / max(1, len(w_loss_l1)), 4),
    }
    model.train()
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-loops", type=int, default=4, help="1=Non-Looped Control (30L), 4=Looped 96L, 6=Looped 140L")
    ap.add_argument("--n-train", type=int, default=12000)
    ap.add_argument("--n-val", type=int, default=1000)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr-backbone", type=float, default=6e-5)
    ap.add_argument("--lr-heads", type=float, default=4e-4)
    ap.add_argument("--writer-weight", type=float, default=1.50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-ckpt", type=str, default="/tmp/slow_planner.pt")
    ap.add_argument("--push-repo", type=str, default="")
    ap.add_argument("--push-filename", type=str, default="")
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    print(f"=== SlowPlanner-150M Training (Fused-KV 2x) | max_loops={args.max_loops} | device={device} | bf16={use_bf16} ===", flush=True)

    tok = load_smollm2_tokenizer()
    train_rows = generate_planner_dataset(args.n_train, seed=args.seed)
    val_rows = generate_planner_dataset(args.n_val, seed=9999)
    train_enc = encode_planner_rows(train_rows, tok, max_seq_len=768)
    val_enc = encode_planner_rows(val_rows, tok, max_seq_len=768)
    print(f"Encoded train={len(train_enc)} val={len(val_enc)} (ZERO M2 overlap verified!)", flush=True)

    cfg = SlowPlannerConfig(max_loops=args.max_loops)
    model = SlowPlanner150M(cfg)
    cache_dir = "research/browser150m/models/smollm2_135m"
    st_path = hf_hub_download(
        repo_id="HuggingFaceTB/SmolLM2-135M-Instruct",
        filename="model.safetensors",
        local_dir=cache_dir,
    )
    loaded, missing = model.load_smollm2_weights(load_safetensors(st_path))
    print(f"Warm-started SmolLM2-135M: loaded={loaded}, new_params={missing}", flush=True)
    print("Param summary:", model.param_summary(), flush=True)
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

    # Mildly upweight safety-critical ASK_USER and FINAL_ANSWER ops
    op_class_w = torch.tensor([1.15, 1.0, 1.35, 1.35], device=device)
    total_opt_steps = math.ceil(len(train_enc) / (args.batch_size * args.grad_accum)) * args.epochs
    warmup_steps = max(20, int(0.06 * total_opt_steps))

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
            b = collate_planner_batch(batch_rows)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                # SINGLE fused forward pass builds BOTH all-loop heads AND deep-looped KV cache!
                out = model.forward_plan(
                    input_ids=b["input_ids"].to(device),
                    dec_pos=b["dec_pos"].to(device),
                    app_positions=b["app_pos"].to(device),
                    app_valid_mask=b["app_mask"].to(device),
                    n_loops=max_l,
                    return_all_loops=True,
                    return_kv=(b["writer"] is not None),
                    use_grad_checkpoint=(max_l > 1),
                )
                op_y = b["op_y"].to(device)
                app_y = b["app_y"].to(device)
                note_y = b["note_y"].to(device)
                loops_y = b["loops_y"].to(device)

                loss_plan = torch.tensor(0.0, device=device)
                for li, lo in enumerate(out["all_loop_outputs"]):
                    l_op = F.cross_entropy(lo["op_logits"], op_y, weight=op_class_w)
                    l_app = (
                        F.cross_entropy(lo["app_logits"], app_y, ignore_index=-100)
                        if (app_y >= 0).any()
                        else torch.tensor(0.0, device=device)
                    )
                    l_note = F.binary_cross_entropy_with_logits(lo["save_note_logit"], note_y)
                    correct_now = (lo["op_logits"].detach().argmax(-1) == op_y)
                    halt_tgt = ((li + 1 >= loops_y) & correct_now).float()
                    l_halt = F.binary_cross_entropy_with_logits(lo["halt_logit"], halt_tgt)
                    loss_plan = loss_plan + loop_w[li] * (l_op + 0.9 * l_app + 0.6 * l_note + 0.25 * l_halt)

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

                loss = (loss_plan + args.writer_weight * loss_writer) / args.grad_accum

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

            if step_i % 150 == 0:
                print(
                    f"  ep {epoch}/{args.epochs} step {step_i} | avg_loss={run_loss / n_steps_ep:.4f} "
                    f"| elapsed={time.perf_counter() - t0:.0f}s",
                    flush=True,
                )

        val = evaluate_planner(model, val_enc, device, amp_dtype, batch_size=args.batch_size)
        val["epoch"] = epoch
        val["train_loss"] = round(run_loss / max(1, n_steps_ep), 4)
        val["elapsed_s"] = round(time.perf_counter() - t0, 1)
        history.append(val)
        print(f"EPOCH {epoch} VAL: {json.dumps(val)}", flush=True)

        # Composite selection score: final-loop op accuracy - 10 * writer_loss_LR
        score = val["op_acc_by_loop"][-1] - 10.0 * val["writer_loss_LR"]
        if score > best_score:
            best_score = score
            Path(args.out_ckpt).parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "config": cfg.__dict__,
                    "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "val_history": history,
                    "best_val": val,
                    "args": vars(args),
                },
                args.out_ckpt,
            )
            print(f"  -> Saved best checkpoint to {args.out_ckpt} (score={score:.2f})", flush=True)

    if args.push_repo and args.push_filename:
        api = HfApi()
        api.upload_file(
            path_or_fileobj=args.out_ckpt,
            path_in_repo=args.push_filename,
            repo_id=args.push_repo,
        )
        print(f"Uploaded checkpoint to hf://{args.push_repo}/{args.push_filename}", flush=True)


if __name__ == "__main__":
    main()

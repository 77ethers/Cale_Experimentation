"""Upload BrowserBrain-v3 package (+ optional local JSONL) to HF workspace & launch L4/A100 GPU training job.

Supports TWO clean dataset modes:
1. Remote HF corpus (`--remote-corpus-dir data/v3_corpus`): pulls pre-uploaded `train_v3.jsonl`
   (+ optional `grpo_v3.jsonl`) and `val_v3.jsonl` directly from `hf://77ethers/browsernet-150m-workspace`
   using scoped `allow_patterns=['research/*', 'data/v3_corpus/*']`.
2. Local JSONL upload (`--train-jsonl ... [--val-jsonl ...]`) uploaded to `data_v3/`.

Always bundles the full 14-file fail-closed M2 + M3 + M4 contamination guard closure!
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi

V3_CLOUD_CODE_FILES = [
    "research/browser150m/__init__.py",
    "research/browser150m/mobile_arena/__init__.py",
    "research/browser150m/mobile_arena/tasks.py",
    "research/browser150m/frontier_arena/__init__.py",
    "research/browser150m/frontier_arena/apps_m3.py",
    "research/browser150m/frontier_arena/live_web_adapter.py",
    "research/browser150m/frontier_arena/server.py",
    "research/browser150m/frontier_arena/suite_m3.py",
    "research/browser150m/frontier_arena/suite_m4_online.py",
    "research/browser150m/model_v3/__init__.py",
    "research/browser150m/model_v3/v3_encoder.py",
    "research/browser150m/model_v3/browser_brain_v3.py",
    "research/browser150m/model_v3/quant_w4_cpu.py",
    "research/browser150m/model_v3/train_v3_gpu.py",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="77ethers/browsernet-150m-workspace")
    ap.add_argument("--flavor", default="a100-large", help="HF Jobs GPU flavor, e.g. a100-large or l4x1")
    ap.add_argument("--preset", default="qwen25_05b", choices=["smollm2_135m", "smollm2_360m", "qwen25_05b", "qwen3_06b"])
    ap.add_argument("--init-ckpt", default="", help="Remote HF repo checkpoint path, e.g. checkpoints/browserbrain_v3_qwen25_05b_r4.pt")
    ap.add_argument("--max-loops", type=int, default=4)
    ap.add_argument("--mor-keep-ratio", type=float, default=0.30)
    ap.add_argument("--n-latent-thoughts", type=int, default=2)
    ap.add_argument("--remote-corpus-dir", default="", help="Remote HF repo dir, e.g. data/v3_corpus")
    ap.add_argument("--include-grpo", action="store_true", help="Also mix grpo_v3.jsonl (positive advantage gated)")
    ap.add_argument("--train-jsonl", default="", help="Local path(s) to v3 JSONL training file(s), comma-separated")
    ap.add_argument("--val-jsonl", default="", help="Optional local path to v3 JSONL val file")
    ap.add_argument("--max-seq-len", type=int, default=768)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr-backbone", type=float, default=3e-5)
    ap.add_argument("--lr-heads", type=float, default=3e-4)
    ap.add_argument("--writer-weight", type=float, default=1.40)
    ap.add_argument("--qat-w4", action="store_true")
    ap.add_argument("--qat-group-size", type=int, default=64, choices=[32, 64])
    ap.add_argument("--qat-skip-attn", action="store_true")
    ap.add_argument("--qat-symmetric", action="store_true")
    ap.add_argument("--no-grad-checkpoint", action="store_true")
    ap.add_argument("--ckpt-name", required=True)
    ap.add_argument("--timeout", default="90m")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if not args.remote_corpus_dir and not args.train_jsonl:
        raise ValueError("Provide either --remote-corpus-dir (e.g. data/v3_corpus) or --train-jsonl")

    code_files = list(V3_CLOUD_CODE_FILES)
    data_files = []

    if args.remote_corpus_dir:
        rdir = args.remote_corpus_dir.strip("/")
        train_parts = [f"{rdir}/train_v3.jsonl"]
        if args.include_grpo:
            train_parts.append(f"{rdir}/grpo_v3.jsonl")
        remote_train = ",".join(train_parts)
        remote_val = f"{rdir}/val_v3.jsonl"
        allow_patterns = ["research/*", f"{rdir}/*"]
    else:
        data_files = [p.strip() for p in args.train_jsonl.split(",") if p.strip()]
        if args.val_jsonl.strip():
            data_files.append(args.val_jsonl.strip())
        remote_train = ",".join(f"data_v3/{Path(p).name}" for p in args.train_jsonl.split(",") if p.strip())
        remote_val = f"data_v3/{Path(args.val_jsonl.strip()).name}" if args.val_jsonl.strip() else ""
        allow_patterns = ["research/*", "data_v3/*"]

    init_ckpt_flag = ""
    if args.init_ckpt.strip():
        ic = args.init_ckpt.strip().lstrip("/")
        allow_patterns.append(ic)
        init_ckpt_flag = f"--init-ckpt {ic} "

    for rel in code_files + data_files:
        assert Path(rel).is_file(), f"Missing file: {rel}"

    qat_flags = ""
    if args.qat_w4:
        qat_flags = f"--qat-w4 --qat-group-size {args.qat_group_size} "
        if args.qat_skip_attn:
            qat_flags += "--qat-skip-attn "
        if args.qat_symmetric:
            qat_flags += "--qat-symmetric "

    gc_flag = "" if args.no_grad_checkpoint else "--grad-checkpoint "

    shell_cmd = (
        "set -e; "
        "pip install -q huggingface_hub safetensors tokenizers; "
        f"python3 -c \"from huggingface_hub import snapshot_download; "
        f"snapshot_download('{args.repo}', local_dir='.', allow_patterns={allow_patterns!r})\"; "
        f"python3 -u research/browser150m/model_v3/train_v3_gpu.py "
        f"--preset {args.preset} "
        + init_ckpt_flag
        + f"--max-loops {args.max_loops} "
        f"--mor-keep-ratio {args.mor_keep_ratio} --n-latent-thoughts {args.n_latent_thoughts} "
        f"--max-seq-len {args.max_seq_len} "
        f"--train-jsonl {remote_train} "
        + (f"--val-jsonl {remote_val} " if remote_val else "")
        + f"--epochs {args.epochs} --batch-size {args.batch_size} --grad-accum {args.grad_accum} "
        f"--lr-backbone {args.lr_backbone} --lr-heads {args.lr_heads} "
        f"--writer-weight {args.writer_weight} "
        + qat_flags
        + gc_flag
        + f"--save-bf16 "
        f"--out-ckpt /tmp/{args.ckpt_name} "
        f"--push-repo {args.repo} --push-filename checkpoints/{args.ckpt_name}"
    )

    if args.dry_run:
        print("DRY RUN OK:")
        print(f"  code_files ({len(code_files)}):", code_files)
        print("  data_files:", data_files)
        print("  allow_patterns:", allow_patterns)
        print("  shell_cmd:", shell_cmd)
        return

    api = HfApi()
    api.create_repo(repo_id=args.repo, private=True, exist_ok=True)
    for rel in code_files:
        api.upload_file(path_or_fileobj=rel, path_in_repo=rel, repo_id=args.repo)
    for dp in data_files:
        api.upload_file(path_or_fileobj=dp, path_in_repo=f"data_v3/{Path(dp).name}", repo_id=args.repo)
    print(f"Uploaded {len(code_files)} code files + {len(data_files)} data files to hf://{args.repo}", flush=True)

    job = api.run_job(
        image="pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime",
        command=["bash", "-lc", shell_cmd],
        flavor=args.flavor,
        secrets={"HF_TOKEN": os.environ["HF_TOKEN"]},
        timeout=args.timeout,
        name=f"v3-{args.preset}-{args.ckpt_name.replace('.pt', '')}"[:60],
    )
    print("LAUNCHED HF GPU JOB:", flush=True)
    print("  id:", job.id, flush=True)
    print("  url:", getattr(job, "url", ""), flush=True)
    print("  status:", getattr(job, "status", ""), flush=True)


if __name__ == "__main__":
    main()

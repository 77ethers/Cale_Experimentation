"""Upload Wave-5 Frontier code & launch HF A100 Cloud GPU training jobs (Dense Q3/Q4 QAT OR Sparse MoE)."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi

V5_CLOUD_CODE_FILES = [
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
    "research/browser150m/model_v3/v4_think_agent.py",
    "research/browser150m/model_v3/train_v4_lora_gpu.py",
    "research/browser150m/model_v3/train_v5_frontier_gpu.py",
    "research/browser150m/bb4_fast/__init__.py",
    "research/browser150m/bb4_fast/bb4_format.py",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="77ethers/browsernet-150m-workspace")
    ap.add_argument("--flavor", default="a100-large")
    ap.add_argument("--preset", default="qwen3_06b", choices=["qwen3_06b", "qwen3_17b", "qwen3_4b", "qwen25_05b"])
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=float, default=64.0)
    ap.add_argument("--qat-bits", type=int, default=0, choices=[0, 3, 4])
    ap.add_argument("--qat-group-size", type=int, default=64, choices=[32, 64])
    ap.add_argument("--moe-experts", type=int, default=0)
    ap.add_argument("--moe-top-k", type=int, default=2)
    ap.add_argument("--remote-corpus-dirs", default="data/v4_corpus,data/v5_corpus", help="Comma-separated HF repo dirs")
    ap.add_argument("--max-seq-len", type=int, default=1280)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--export-bb4-quants", default="q4_g64,q3_g32")
    ap.add_argument("--skip-save-pt", action="store_true")
    ap.add_argument("--skip-push-pt", action="store_true")
    ap.add_argument("--ckpt-name", required=True)
    ap.add_argument("--timeout", default="90m")
    ap.add_argument("--skip-code-upload", action="store_true")
    args = ap.parse_args()

    rdirs = [d.strip().strip("/") for d in args.remote_corpus_dirs.split(",") if d.strip()]
    remote_trains = []
    remote_vals = []
    allow_patterns = ["research/*"]
    for rd in rdirs:
        if "v5" in rd:
            tr, va = f"{rd}/train_v5.jsonl", f"{rd}/val_v5.jsonl"
        else:
            tr, va = f"{rd}/train_v4.jsonl", f"{rd}/val_v4.jsonl"
        remote_trains.append(tr)
        remote_vals.append(va)
        allow_patterns.extend([tr, va])

    train_arg = ",".join(remote_trains)
    val_arg = ",".join(remote_vals)
    gc_flag = "--grad-checkpoint " if args.grad_checkpoint else ""
    moe_flags = f"--moe-experts {args.moe_experts} --moe-top-k {args.moe_top_k} " if args.moe_experts > 0 else ""
    qat_flags = f"--qat-bits {args.qat_bits} --qat-group-size {args.qat_group_size} " if args.qat_bits in (3, 4) else ""
    bb4_flags = f"--export-bb4-quants {args.export_bb4_quants} " if args.export_bb4_quants.strip() else ""
    pt_flags = ("--skip-save-pt " if args.skip_save_pt else "") + ("--skip-push-pt " if args.skip_push_pt else "")

    shell_cmd = (
        "set -e; "
        "pip install -q huggingface_hub safetensors tokenizers; "
        f"python3 -c \"from huggingface_hub import snapshot_download; "
        f"snapshot_download('{args.repo}', local_dir='.', allow_patterns={allow_patterns!r})\"; "
        f"python3 -u research/browser150m/model_v3/train_v5_frontier_gpu.py "
        f"--preset {args.preset} --lora-r {args.lora_r} --lora-alpha {args.lora_alpha} "
        f"--max-seq-len {args.max_seq_len} "
        f"--train-jsonl {train_arg} --val-jsonl {val_arg} "
        f"--epochs {args.epochs} --batch-size {args.batch_size} --grad-accum {args.grad_accum} "
        f"--lr {args.lr} "
        + moe_flags
        + qat_flags
        + gc_flag
        + bb4_flags
        + pt_flags
        + f"--save-bf16 "
        f"--out-ckpt /tmp/{args.ckpt_name} "
        f"--push-repo {args.repo} --push-filename checkpoints/{args.ckpt_name}"
    )

    api = HfApi()
    if not args.skip_code_upload:
        api.create_repo(repo_id=args.repo, private=True, exist_ok=True)
        for rel in V5_CLOUD_CODE_FILES:
            assert Path(rel).is_file(), f"Missing file: {rel}"
            api.upload_file(path_or_fileobj=rel, path_in_repo=rel, repo_id=args.repo)
        print(f"Uploaded {len(V5_CLOUD_CODE_FILES)} code files to hf://{args.repo}", flush=True)

    job = api.run_job(
        image="pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime",
        command=["bash", "-lc", shell_cmd],
        flavor=args.flavor,
        secrets={"HF_TOKEN": os.environ["HF_TOKEN"]},
        timeout=args.timeout,
        name=f"v5-{args.ckpt_name.replace('.pt', '')}"[:60],
    )
    print("LAUNCHED V5 FRONTIER HF GPU JOB:", flush=True)
    print("  id:", job.id, flush=True)
    print("  url:", getattr(job, "url", ""), flush=True)
    print("  status:", getattr(job, "status", ""), flush=True)


if __name__ == "__main__":
    main()

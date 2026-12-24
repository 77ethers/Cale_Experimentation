"""Upload SlowPlanner-150M training package to private HF workspace & launch controlled GPU jobs."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="77ethers/browsernet-150m-workspace")
    ap.add_argument("--flavor", default="a100-large")
    ap.add_argument("--max-loops", type=int, default=4)
    ap.add_argument("--n-train", type=int, default=18000)
    ap.add_argument("--n-val", type=int, default=1200)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--ckpt-name", required=True)
    ap.add_argument("--timeout", default="45m")
    args = ap.parse_args()

    api = HfApi()
    api.create_repo(repo_id=args.repo, private=True, exist_ok=True)

    files_to_upload = [
        "research/browser150m/__init__.py",
        "research/browser150m/harness/__init__.py",
        "research/browser150m/harness/page_card.py",
        "research/browser150m/harness/ledger.py",
        "research/browser150m/mobile_arena/__init__.py",
        "research/browser150m/mobile_arena/apps.py",
        "research/browser150m/mobile_arena/tasks.py",
        "research/browser150m/model/__init__.py",
        "research/browser150m/model/browsernet_150m.py",
        "research/browser150m/model/slow_planner_150m.py",
        "research/browser150m/model/surgical_encoder.py",
        "research/browser150m/model/planner_encoder.py",
        "research/browser150m/train/__init__.py",
        "research/browser150m/train/synth_mobile_planner.py",
        "research/browser150m/train/train_slow_planner_gpu.py",
    ]
    for rel in files_to_upload:
        assert Path(rel).is_file(), f"Missing {rel}"
        api.upload_file(path_or_fileobj=rel, path_in_repo=rel, repo_id=args.repo)
    print(f"Uploaded {len(files_to_upload)} files to hf://{args.repo}", flush=True)

    shell_cmd = (
        "set -e; "
        "pip install -q huggingface_hub safetensors tokenizers; "
        f"python3 -c \"from huggingface_hub import snapshot_download; snapshot_download('{args.repo}', local_dir='.')\"; "
        f"python3 -u research/browser150m/train/train_slow_planner_gpu.py "
        f"--max-loops {args.max_loops} --n-train {args.n_train} --n-val {args.n_val} "
        f"--epochs {args.epochs} --batch-size {args.batch_size} --grad-accum {args.grad_accum} "
        f"--out-ckpt /tmp/{args.ckpt_name} "
        f"--push-repo {args.repo} --push-filename checkpoints/{args.ckpt_name}"
    )

    job = api.run_job(
        image="pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime",
        command=["bash", "-lc", shell_cmd],
        flavor=args.flavor,
        secrets={"HF_TOKEN": os.environ["HF_TOKEN"]},
        timeout=args.timeout,
        name=f"slowplanner-{args.ckpt_name.replace('.pt', '')}",
    )
    print("LAUNCHED HF GPU JOB:", flush=True)
    print("  id:", job.id, flush=True)
    print("  url:", getattr(job, "url", ""), flush=True)
    print("  status:", getattr(job, "status", ""), flush=True)


if __name__ == "__main__":
    main()

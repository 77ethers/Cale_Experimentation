"""Launch lightweight (~2-3 min) Specialist Delta GPU runs for SVD-Orthogonal TIES Weight Surgery."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="77ethers/browsernet-150m-workspace")
    ap.add_argument("--flavor", default="l4x1")
    ap.add_argument("--init-ckpt", required=True, help="e.g. checkpoints/slow_planner_R4_looped.pt")
    ap.add_argument("--n-train", type=int, default=3200)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--lr", type=float, default=2.5e-5)
    ap.add_argument("--tag", default="R4")
    args = ap.parse_args()

    api = HfApi()
    files = [
        "research/browser150m/mobile_arena/tasks.py",
        "research/browser150m/model/planner_encoder.py",
        "research/browser150m/model/slow_planner_150m.py",
        "research/browser150m/train/synth_mobile_planner.py",
        "research/browser150m/train/train_slow_planner_gpu.py",
        "research/browser150m/train/train_specialist_deltas.py",
    ]
    for rel in files:
        assert Path(rel).is_file(), f"Missing {rel}"
        api.upload_file(path_or_fileobj=rel, path_in_repo=rel, repo_id=args.repo)

    for spec in ("arith_replan", "safety_tie"):
        out_name = f"slow_planner_{args.tag}_spec_{spec}.pt"
        shell_cmd = (
            "set -e; "
            "pip install -q huggingface_hub safetensors tokenizers; "
            f"python3 -c \"from huggingface_hub import snapshot_download; snapshot_download('{args.repo}', local_dir='.')\"; "
            f"python3 -u research/browser150m/train/train_specialist_deltas.py "
            f"--specialist {spec} --init-ckpt {args.repo}::{args.init_ckpt} "
            f"--n-train {args.n_train} --n-val 400 --epochs {args.epochs} "
            f"--batch-size {args.batch_size} --grad-accum 2 --lr {args.lr} "
            f"--out-ckpt /tmp/{out_name} --push-repo {args.repo} --push-filename checkpoints/{out_name}"
        )
        job = api.run_job(
            image="pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime",
            command=["bash", "-lc", shell_cmd],
            flavor=args.flavor,
            secrets={"HF_TOKEN": os.environ["HF_TOKEN"]},
            timeout="25m",
            name=f"spec-{args.tag}-{spec}",
        )
        print(f"LAUNCHED SPECIALIST [{spec}]: id={job.id} ckpt={out_name}", flush=True)


if __name__ == "__main__":
    main()

"""Inspect HF GPU training jobs, print latest epoch logs, and download completed checkpoints."""
from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import List, Tuple

from huggingface_hub import HfApi, hf_hub_download


def check_jobs(job_specs: List[Tuple[str, str, str]], repo: str, wait_all: bool = False, poll_s: int = 30) -> None:
    api = HfApi()
    out_dir = Path("research/browser150m/models/mobile_checkpoints")
    out_dir.mkdir(parents=True, exist_ok=True)
    done_set = set()

    while True:
        print(f"\n--- HF Jobs Snapshot ({time.strftime('%H:%M:%S')}) ---", flush=True)
        all_terminal = True
        for label, jid, ckpt_name in job_specs:
            info = api.inspect_job(job_id=jid)
            st = info.status.stage
            print(f"  {label:16s} | {jid} | {st:10s} | {info.status.message or ''}", flush=True)
            if st in ("COMPLETED", "ERROR"):
                try:
                    lines = [ln.rstrip() for ln in api.fetch_job_logs(job_id=jid)]
                    interesting = [
                        ln for ln in lines
                        if any(k in ln for k in ("EPOCH", "VAL:", "Uploaded", "Traceback", "Error", "Saved best", "Param summary"))
                    ]
                    for ln in (interesting[-6:] if interesting else lines[-4:]):
                        print(f"     > {ln[:180]}", flush=True)
                except Exception as exc:
                    print(f"     > (log err: {exc})", flush=True)
            if st == "COMPLETED" and ckpt_name and label not in done_set:
                local_path = out_dir / ckpt_name
                if not local_path.is_file():
                    print(f"  Downloading hf://{repo}/checkpoints/{ckpt_name} -> {local_path} ...", flush=True)
                    hf_hub_download(
                        repo_id=repo,
                        filename=f"checkpoints/{ckpt_name}",
                        local_dir=str(out_dir),
                    )
                done_set.add(label)
            if st not in ("COMPLETED", "ERROR", "CANCELED"):
                all_terminal = False
        if not wait_all or all_terminal:
            break
        time.sleep(poll_s)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="77ethers/browsernet-150m-workspace")
    ap.add_argument("--jobs", nargs="+", required=True, help="label:job_id:ckpt_name")
    ap.add_argument("--wait", action="store_true")
    ap.add_argument("--poll-s", type=int, default=30)
    args = ap.parse_args()
    specs = [tuple(x.split(":")) for x in args.jobs]
    check_jobs(specs, repo=args.repo, wait_all=args.wait, poll_s=args.poll_s)

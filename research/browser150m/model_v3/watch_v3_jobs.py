"""Monitor BrowserBrain-v3 HF Cloud GPU jobs, log epoch metrics, and download finished checkpoints + summaries."""
from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path
from typing import List, Tuple

from huggingface_hub import HfApi, hf_hub_download


def watch_v3_jobs(
    job_specs: List[Tuple[str, str, str]],
    repo: str,
    out_dir: str = "research/browser150m/models/v3_checkpoints",
    summary_out_dir: str = "research/browser150m/out",
    wait_all: bool = True,
    poll_s: int = 45,
    max_minutes: float = 8.5,
) -> int:
    api = HfApi()
    ckpt_dir = Path(out_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    sum_dir = Path(summary_out_dir)
    sum_dir.mkdir(parents=True, exist_ok=True)
    done_set = set()
    had_error = False
    t_start = time.perf_counter()

    while True:
        print(f"\n--- BrowserBrain-v3 HF GPU Snapshot ({time.strftime('%H:%M:%S UTC', time.gmtime())}) ---", flush=True)
        all_terminal = True
        for label, jid, ckpt_name in job_specs:
            info = api.inspect_job(job_id=jid)
            st = info.status.stage
            print(f"  {label:16s} | {jid} | {st:10s} | {info.status.message or ''}", flush=True)
            if st in ("RUNNING", "COMPLETED", "ERROR"):
                try:
                    lines = [ln.rstrip() for ln in api.fetch_job_logs(job_id=jid)]
                    interesting = [
                        ln for ln in lines
                        if any(
                            k in ln
                            for k in (
                                "Warm-started",
                                "Encoded train=",
                                "Enabled STE",
                                "LoRA Trainer",
                                "ep ",
                                "EPOCH",
                                "Saved best",
                                "Saved merged",
                                "Pushed ep",
                                "Uploaded",
                                "Traceback",
                                "Error",
                                "OutOfMemoryError",
                            )
                        )
                    ]
                    tail = interesting[-6:] if interesting else lines[-4:]
                    for ln in tail:
                        print(f"     > {ln[:200]}", flush=True)
                except Exception as exc:
                    print(f"     > (log err: {exc})", flush=True)

            if st == "ERROR":
                had_error = True

            if st == "COMPLETED" and ckpt_name and label not in done_set:
                target_pt = ckpt_dir / ckpt_name
                if not target_pt.is_file():
                    print(f"  Downloading hf://{repo}/checkpoints/{ckpt_name} -> {target_pt} ...", flush=True)
                    dl = hf_hub_download(
                        repo_id=repo,
                        filename=f"checkpoints/{ckpt_name}",
                        local_dir=str(ckpt_dir),
                    )
                    dl_p = Path(dl)
                    if dl_p.resolve() != target_pt.resolve():
                        shutil.copy2(dl_p, target_pt)
                sum_name = str(Path(ckpt_name).with_suffix(".summary.json"))
                try:
                    dl_s = hf_hub_download(
                        repo_id=repo,
                        filename=f"checkpoints/{sum_name}",
                        local_dir=str(ckpt_dir),
                    )
                    shutil.copy2(dl_s, ckpt_dir / sum_name)
                    shutil.copy2(dl_s, sum_dir / f"v3_train_{sum_name}")
                    print(f"  Downloaded summary -> {sum_dir / f'v3_train_{sum_name}'}", flush=True)
                except Exception as exc:
                    print(f"  (summary download note: {exc})", flush=True)
                done_set.add(label)

            if st not in ("COMPLETED", "ERROR", "CANCELED"):
                all_terminal = False

        if not wait_all or all_terminal:
            break
        if (time.perf_counter() - t_start) >= max_minutes * 60.0:
            print(f"Reached --max-minutes={max_minutes}; exiting cleanly for next check-in.", flush=True)
            return 2
        time.sleep(poll_s)

    return 1 if had_error else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="77ethers/browsernet-150m-workspace")
    ap.add_argument("--out-dir", default="research/browser150m/models/v3_checkpoints")
    ap.add_argument("--jobs", nargs="+", required=True, help="label:job_id:ckpt_name")
    ap.add_argument("--wait", action="store_true")
    ap.add_argument("--poll-s", type=int, default=45)
    ap.add_argument("--max-minutes", type=float, default=8.5)
    args = ap.parse_args()
    specs = [tuple(x.split(":")) for x in args.jobs]
    raise SystemExit(
        watch_v3_jobs(specs, repo=args.repo, out_dir=args.out_dir, wait_all=args.wait, poll_s=args.poll_s, max_minutes=args.max_minutes)
    )

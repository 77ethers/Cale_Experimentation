"""Package BrowserNet-150M training code + Suite-A-only teacher traces and launch an HF Jobs GPU run."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

from huggingface_hub import HfApi

sys.path.insert(0, ".")
from research.browser150m.arena.tasks import build_tasks


def extract_suite_a_teacher_steps(trace_json_path: str, out_jsonl: str) -> int:
    """Strictly extract PASSED Suite-A-only steps (NEVER touches Suite B or Suite C!)."""
    if not Path(trace_json_path).is_file():
        return 0
    traces = json.loads(Path(trace_json_path).read_text(encoding="utf-8"))
    # Re-parse card text? Better: collect clean structured steps directly by replaying or reading structured fields.
    # For now we only export if structured fields exist; otherwise return 0 safely.
    n = 0
    Path(out_jsonl).parent.mkdir(parents=True, exist_ok=True)
    with Path(out_jsonl).open("w", encoding="utf-8") as f:
        for tr in traces:
            if tr.get("suite") != "A" or not tr.get("passed"):
                continue
            steps = tr.get("trace", [])
            for idx, s in enumerate(steps):
                if "structured_card" not in s:
                    continue
                sc = s["structured_card"]
                act = s["action"]
                act_name = str(act.get("action", "")).lower().strip()
                if act_name not in ("click", "type", "select", "scroll", "done"):
                    continue
                ptr_idx = -1
                if act_name in ("click", "type", "select") and act.get("id") is not None:
                    eid = int(act["id"])
                    for j, el in enumerate(sc["elements"]):
                        if int(el["id"]) == eid:
                            ptr_idx = j
                            break
                    if ptr_idx < 0:
                        continue
                row = {
                    "family": f"suite_a_teacher_{tr['app']}",
                    "goal": tr["goal"],
                    "history": sc["history"],
                    "saved_facts": sc["saved_facts"],
                    "title": sc["title"],
                    "url": sc["url"],
                    "has_modal": sc["has_modal"],
                    "no_change": sc["no_change"],
                    "alerts": sc["alerts"],
                    "facts": sc["facts"],
                    "elements": sc["elements"],
                    "target_action": act_name,
                    "target_pointer_idx": ptr_idx,
                    "target_value": str(act.get("text", "") or ""),
                    "target_progress": round((idx + 1) / max(len(steps), 1), 2),
                    "target_loops": 2 if len(sc["elements"]) > 10 else 1,
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="77ethers/browsernet-150m-workspace")
    ap.add_argument("--flavor", default="l4x1")
    ap.add_argument("--n-train", type=int, default=24000)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--ckpt-name", default="browsernet150m_v1.pt")
    ap.add_argument("--extra-traces", default="")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr-backbone", type=float, default=4e-5)
    ap.add_argument("--lr-heads", type=float, default=3e-4)
    ap.add_argument("--val-weight", type=float, default=1.60)
    ap.add_argument("--margin-weight", type=float, default=0.35)
    ap.add_argument("--per-fact-ctx", action="store_true")
    ap.add_argument("--init-ckpt", default="")
    ap.add_argument("--timeout", default="45m")
    args = ap.parse_args()

    api = HfApi()
    api.create_repo(repo_id=args.repo, private=True, exist_ok=True)

    # Upload clean minimal code files into the private HF workspace repo
    files_to_upload = [
        "research/browser150m/__init__.py",
        "research/browser150m/harness/__init__.py",
        "research/browser150m/harness/page_card.py",
        "research/browser150m/harness/ledger.py",
        "research/browser150m/model/__init__.py",
        "research/browser150m/model/browsernet_150m.py",
        "research/browser150m/model/surgical_encoder.py",
        "research/browser150m/train/__init__.py",
        "research/browser150m/train/synth_web_gym.py",
        "research/browser150m/train/train_surgical_gpu.py",
    ]
    Path("research/browser150m/__init__.py").touch(exist_ok=True)
    valid_extras: List[str] = []
    if args.extra_traces:
        for p_str in [x.strip() for x in args.extra_traces.split(",") if x.strip()]:
            if Path(p_str).is_file():
                files_to_upload.append(p_str)
                valid_extras.append(p_str)

    for rel in files_to_upload:
        api.upload_file(path_or_fileobj=rel, path_in_repo=rel, repo_id=args.repo)
    print(f"Uploaded {len(files_to_upload)} files to hf://{args.repo}", flush=True)

    extra_flag = f"--extra-traces {','.join(valid_extras)}" if valid_extras else ""
    pfc_flag = "--per-fact-ctx" if args.per_fact_ctx else ""
    init_flag = f"--init-ckpt {args.init_ckpt}" if args.init_ckpt else ""
    shell_cmd = (
        "set -e; "
        "pip install -q huggingface_hub safetensors tokenizers; "
        f"python3 -c \"from huggingface_hub import snapshot_download; snapshot_download('{args.repo}', local_dir='.')\"; "
        f"python3 -u research/browser150m/train/train_surgical_gpu.py "
        f"--n-train {args.n_train} --n-val 1500 --epochs {args.epochs} "
        f"--batch-size {args.batch_size} --grad-accum {args.grad_accum} "
        f"--lr-backbone {args.lr_backbone} --lr-heads {args.lr_heads} "
        f"--val-weight {args.val_weight} --margin-weight {args.margin_weight} "
        f"{pfc_flag} {init_flag} {extra_flag} "
        f"--out-ckpt /tmp/{args.ckpt_name} "
        f"--push-repo {args.repo} --push-filename checkpoints/{args.ckpt_name}"
    )

    job = api.run_job(
        image="pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime",
        command=["bash", "-lc", shell_cmd],
        flavor=args.flavor,
        secrets={"HF_TOKEN": os.environ["HF_TOKEN"]},
        timeout=args.timeout,
        name=f"browsernet150m-{args.ckpt_name.replace('.pt', '')}",
    )
    print("LAUNCHED HF GPU JOB:", flush=True)
    print("  id:", job.id, flush=True)
    print("  url:", getattr(job, "url", ""), flush=True)
    print("  status:", getattr(job, "status", ""), flush=True)


if __name__ == "__main__":
    main()

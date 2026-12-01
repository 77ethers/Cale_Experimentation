"""Generate a second independent seed (4,096 probes: 3,072 x0 + 1,024 frozen s1) of zero-photo Phase-5 probes."""
import argparse
import os
import subprocess
import sys
import time

import torch
import torchvision

torch.set_grad_enabled(True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wiring_dir", default="/tmp/gpu_scratch/m1_closeout_in")
    ap.add_argument("--out_x0", default="/tmp/gpu_scratch/phase5_wiring/out_p5_seed2_x0")
    ap.add_argument("--out_s1", default="/tmp/gpu_scratch/phase5_wiring/out_p5_seed2_s1")
    ap.add_argument("--seed_x0", type=int, default=7701)
    ap.add_argument("--seed_s1", type=int, default=7801)
    args = ap.parse_args()

    t0 = time.time()
    os.makedirs(args.out_x0, exist_ok=True)
    os.makedirs(args.out_s1, exist_ok=True)

    # 1) Generate 3,072 x0 probes (shards 00..11) via exp5b if not already present
    if not os.path.exists(os.path.join(args.out_x0, "probes_shard_11.pt")):
        sys.path.insert(0, args.wiring_dir)
        import exp5b_internal_manifold_fraig as e5b  # noqa: E402
        A = torchvision.models.resnet18(weights="IMAGENET1K_V1").to(e5b.DEV).eval()
        for p in A.parameters():
            p.requires_grad_(False)
        res = e5b.run_phase5_pipeline(A, seed=args.seed_x0, smoke=False, export_probes=True, out_dir=args.out_x0, tag="main")
        print(f"Generated 3,072 x0 seed2 probes in {res['elapsed_sec']}s", flush=True)
    else:
        print("Reusing existing seed2 x0 shards 00..11", flush=True)

    # 2) Generate 1,024 frozen s1 probes (shards 12..15) via exp5b2 if not already present
    if not os.path.exists(os.path.join(args.out_s1, "probes_shard_15.pt")):
        cmd = [sys.executable, os.path.join(args.wiring_dir, "exp5b2_frozen_s1_band.py"),
               "--out_dir", args.out_s1, "--seed", str(args.seed_s1)]
        subprocess.run(cmd, check=True)
    else:
        print("Reusing existing seed2 s1 shards 12..15", flush=True)

    print(f"All 4,096 seed2 zero-photo probes ready in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()

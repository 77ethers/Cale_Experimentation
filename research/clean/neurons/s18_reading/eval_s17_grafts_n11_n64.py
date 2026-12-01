"""Extract exact same-layer `graft_W_plus_R` (layer4.0 ONLY) from finished s17 `FreeAllS4_from_NetS1` checkpoints."""
import argparse
import copy
import json
import os
import sys

import numpy as np
import torch
import torchvision

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s18_direct_cluster as dc  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default="/tmp/gpu_scratch/s17_in/s17_bundle.pt")
    ap.add_argument("--clean_dir", default="/tmp/gpu_scratch/n6/clean")
    ap.add_argument("--ckpt_dir", default="/tmp/gpu_scratch/s17_out/ckpts")
    ap.add_argument("--out_path", default="/tmp/gpu_scratch/m1_closeout/s17_grafts_n11_n64.json")
    ap.add_argument("--cuts", default="n11,n64")
    args = ap.parse_args()

    p_net = os.path.join(args.clean_dir, "curves/map_agents/resnet18")
    if os.path.isdir(p_net) and p_net not in sys.path:
        sys.path.insert(0, p_net)
    import net  # noqa: E402

    bundle = torch.load(args.bundle, map_location="cpu", weights_only=False)
    A = torchvision.models.resnet18(weights="IMAGENET1K_V1").to(dc.DEV).eval()
    for p in A.parameters():
        p.requires_grad_(False)

    ph = net.Photos("read")
    test_rows = bundle["test_rows"]
    test_x = torch.cat([ph.tensor(test_rows[i:i + 500]).float() for i in range(0, len(test_rows), 500)])
    test_lab = ph.lab[test_rows].astype(np.int64)
    raw_te_u8 = torch.from_numpy(ph.raw(test_rows).copy()).permute(0, 3, 1, 2)
    shift_x = dc.apply_color_shift(raw_te_u8)
    cifar_x = dc.cifar_u8_to_norm224(bundle["ood_cifar100_u8"])
    docs_x = dc.decode_doc_jpegs(bundle["ood_docs_jpegs"])

    snames = ("imagenet_1k", "cifar100_1k", "docs_285", "shifted_1k")
    suites = {}
    for sn, xx, lab in (
        ("imagenet_1k", test_x, test_lab),
        ("cifar100_1k", cifar_x, None),
        ("docs_285", docs_x, None),
        ("shifted_1k", shift_x, test_lab),
    ):
        s3_d = dc.forward_trunk_s3(A, xx).to(dc.DEV)
        with torch.no_grad():
            zA = torch.cat([A.fc(torch.flatten(A.avgpool(A.layer4(s3_d[i:i + 256])), 1)).float().cpu() for i in range(0, len(s3_d), 256)])
        suites[sn] = dict(s3_dev=s3_d, zA=zA, lab=lab)

    out = {}
    for cn in [c.strip() for c in args.cuts.split(",") if c.strip()]:
        D, K = bundle["cuts"][cn]["D"], bundle["cuts"][cn]["K"]
        D_t = torch.as_tensor(D, dtype=torch.long, device=dc.DEV)
        Z = dc.make_Z(A, D)
        z_kls = {sn: dc.eval_stage4(Z, suites[sn]["s3_dev"], suites[sn]["zA"])[1] for sn in snames}

        ck = torch.load(os.path.join(args.ckpt_dir, f"{cn}_FreeAllS4_from_NetS1.pt"), map_location="cpu", weights_only=False)
        sd_full = ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck

        # 1) Full FreeAllS4_from_NetS1
        m_full = copy.deepcopy(A).to(dc.DEV).eval()
        m_full.load_state_dict({k: v.to(dc.DEV) for k, v in sd_full.items()}, strict=False)
        dc.apply_deleted_mask_(m_full, D_t)

        # 2) Exact same-layer `graft_W_plus_R` (layer4.0 from FreeAllS4, layer4.1 + fc FROZEN from teacher A!)
        m_l40 = copy.deepcopy(A).to(dc.DEV).eval()
        sd_l40 = m_l40.state_dict()
        for k, v in sd_full.items():
            if k.startswith("layer4.0."):
                sd_l40[k] = v.to(dc.DEV)
        m_l40.load_state_dict(sd_l40)
        dc.apply_deleted_mask_(m_l40, D_t)

        out[cn] = {}
        for lbl, mm in (("FreeAllS4_NetS1", m_full), ("graft_W_plus_R", m_l40)):
            assert dc.verify_deleted_zero(mm, D) == 0.0
            row = {}
            for sn in snames:
                r, _ = dc.eval_stage4(mm, suites[sn]["s3_dev"], suites[sn]["zA"], kl_Z=z_kls[sn], labels=suites[sn]["lab"])
                row[sn] = r
            row["avg_foreign3"] = round(float(np.mean([row[sn]["rec"] for sn in ("cifar100_1k", "docs_285", "shifted_1k")])), 5)
            row["avg_all4"] = round(float(np.mean([row[sn]["rec"] for sn in snames])), 5)
            out[cn][lbl] = row
            print(f"  {cn:<5} {lbl:<18} | Img={row['imagenet_1k']['rec']*100:6.2f}% CIF={row['cifar100_1k']['rec']*100:6.2f}% Doc={row['docs_285']['rec']*100:6.2f}% Shf={row['shifted_1k']['rec']*100:6.2f}% | fgn3={row['avg_foreign3']*100:6.2f}% all4={row['avg_all4']*100:6.2f}%", flush=True)

    os.makedirs(os.path.dirname(args.out_path), exist_ok=True)
    json.dump(out, open(args.out_path, "w"), indent=1)
    print(f"Saved {args.out_path}", flush=True)


if __name__ == "__main__":
    main()

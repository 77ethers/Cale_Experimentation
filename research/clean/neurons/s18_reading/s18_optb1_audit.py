"""Session 18, Step 2b (Fast GPU Audit):
Completes two targeted audits for our headline winner `OptB1_DirectNL_PostReLU`:
  1. Kept-neuron job fidelity (interior 5x5 vs border ring on ImageNet & CIFAR-100)
     across ALL 5 cuts (n11, n64, n192, w50p_40, n384) on both:
       - `zero_photo_FRAIG` (N=512)
       - `diag_real_2000` (N=2000)
     comparing pure zero-anchor `wd=0.0` vs `wd=1e-3`!
  2. Exact probe-count scaling curve for `OptB1_DirectNL_PostReLU` (`wd=0.0` & `wd=1e-3`)
     across N = 256, 512, 1000, 2000, 4000 on `n64` (12.5%) & `n384` (75.0%),
     measuring BOTH 4-suite damage repaired AND interior/border job fidelity!

Imports solver/eval helpers directly from `s18_direct_cluster.py`.
Output: <out_dir>/exp45b_optb1_audit.json
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torchvision

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s18_direct_cluster as dc  # noqa: E402

torch.set_grad_enabled(True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default="/tmp/gpu_scratch/s17_in/s17_bundle.pt")
    ap.add_argument("--probes", default="/tmp/gpu_scratch/s18_in/best_wiring_probes.pt")
    ap.add_argument("--gram", default="/tmp/gpu_scratch/s18_in/G_fraig_fp16.pt")
    ap.add_argument("--clean_dir", default="/tmp/gpu_scratch/n6/clean")
    ap.add_argument("--out_dir", default="/tmp/gpu_scratch/s18_out")
    ap.add_argument("--cuts", default="n11,n64,n192,w50p_40,n384")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"=== Session 18 OptB1 Audit | DEV={dc.DEV} | smoke={args.smoke} ===", flush=True)

    p_net = os.path.join(args.clean_dir, "curves/map_agents/resnet18")
    if os.path.isdir(p_net) and p_net not in sys.path:
        sys.path.insert(0, p_net)
    import net  # noqa: E402

    bundle = torch.load(args.bundle, map_location="cpu", weights_only=False)
    probes_obj = torch.load(args.probes, map_location="cpu", weights_only=False)
    gram_obj = torch.load(args.gram, map_location="cpu", weights_only=False)
    G_fraig_full = gram_obj["G_master"] if isinstance(gram_obj, dict) else gram_obj
    if isinstance(G_fraig_full, torch.Tensor):
        G_fraig_full = G_fraig_full.double().numpy()
    else:
        G_fraig_full = np.asarray(G_fraig_full, dtype=np.float64)

    A = torchvision.models.resnet18(weights="IMAGENET1K_V1").to(dc.DEV).eval()
    for p in A.parameters():
        p.requires_grad_(False)

    ph = net.Photos("read")
    sp = dc.split_fn(ph.lab)
    test_rows = bundle["test_rows"]
    train_rows = sp["train"]

    n_ev = 32 if args.smoke else 1000
    n_real_max = 64 if args.smoke else 4000

    def _load_norm_rows(rows):
        return torch.cat([ph.tensor(rows[i:i + 500]).float() for i in range(0, len(rows), 500)])

    test_x = _load_norm_rows(test_rows[:n_ev])
    test_lab = ph.lab[test_rows[:n_ev]].astype(np.int64)
    raw_te_u8 = torch.from_numpy(ph.raw(test_rows[:n_ev]).copy()).permute(0, 3, 1, 2)
    shift_x = dc.apply_color_shift(raw_te_u8)
    cifar_x = dc.cifar_u8_to_norm224(bundle["ood_cifar100_u8"][:n_ev])
    docs_x = dc.decode_doc_jpegs(bundle["ood_docs_jpegs"][:min(n_ev, len(bundle["ood_docs_jpegs"]))])

    tr_sub_rows = train_rows[::max(1, len(train_rows) // n_real_max)][:n_real_max]
    tr_real_x = _load_norm_rows(tr_sub_rows)

    s3_real_all = dc.forward_trunk_s3(A, tr_real_x)
    G_real_full = dc.build_master_gram_gpu(A, s3_real_all[:min(2000, len(s3_real_all))])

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
            zs = [A.fc(torch.flatten(A.avgpool(A.layer4(s3_d[i:i + 256])), 1)).float().cpu()
                  for i in range(0, len(s3_d), 256)]
            zA = torch.cat(zs)
        r_id, kl_id = dc.eval_stage4(A, s3_d, zA, labels=lab)
        assert float(kl_id.max()) < 1e-4, f"Identity failed on {sn}: {kl_id.max()}"
        suites[sn] = dict(s3_dev=s3_d, zA=zA, lab=lab)

    cut_list = ["n64", "n384"] if args.smoke else [c.strip() for c in args.cuts.split(",") if c.strip()]
    probe_fraig_s3 = probes_obj["probe_s3"][:32] if args.smoke else probes_obj["probe_s3"]
    probe_fraig_sw = None if args.smoke else probes_obj.get("sample_weights")
    max_it = 3 if args.smoke else 45

    z_kls = {}
    for cn in cut_list:
        Z = dc.make_Z(A, bundle["cuts"][cn]["D"])
        z_kls[cn] = {sn: dc.eval_stage4(Z, suites[sn]["s3_dev"], suites[sn]["zA"])[1] for sn in snames}

    out = dict(dev=dc.DEV, smoke=args.smoke, banks={}, probe_scaling={})

    bank_specs = [
        ("zero_photo_FRAIG", probe_fraig_s3, probe_fraig_sw, G_fraig_full, "fraig"),
        ("diag_real_2000", s3_real_all[:min(2000, len(s3_real_all))], None, G_real_full, "real"),
    ]

    for bname, s3_p, sw_p, G_full, btype in bank_specs:
        print(f"\n=== BANK: {bname} (N={len(s3_p)}) ===", flush=True)
        out["banks"][bname] = {}
        for cn in cut_list:
            D, K = bundle["cuts"][cn]["D"], bundle["cuts"][cn]["K"]
            rK, rX = ((3e-3, 3e-2) if len(K) >= 440 else (1e-3, 1e-2)) if btype == "fraig" else (1e-2, 5e-2)
            m_W0 = dc.apply_write_only_gram(A, G_full, D, K, ridge_K=rK, ridge_X=rX)
            cut_res = {}
            for lbl, wd in (("OptB1_wd0", 0.0), ("OptB1_wd1e3", 1e-3)):
                mm, info = dc.solve_direct_nonlinear_lbfgs_gpu(
                    A, m_W0, s3_p, sw_p, D, K, objective="post_relu", max_iter=max_it, prox_wd=wd
                )
                sc = {
                    sn: dc.eval_stage4(mm, suites[sn]["s3_dev"], suites[sn]["zA"], kl_Z=z_kls[cn][sn])[0]["rec"]
                    for sn in snames
                }
                sc["avg_all4"] = round(float(np.mean(list(sc.values()))), 5)
                sc["rel_dW1"] = info["rel_dW1"]
                sc["sec"] = info["sec"]
                jt = {
                    dn: {
                        sm: dc.job_test_gpu(A, mm, suites[dn]["s3_dev"], D, K, spatial_mode=sm)
                        for sm in ("interior", "border")
                    }
                    for dn in ("imagenet_1k", "cifar100_1k")
                }
                cut_res[lbl] = dict(scores=sc, job_test=jt)
                ji = jt["imagenet_1k"]["interior"]
                jb = jt["imagenet_1k"]["border"]
                ci = jt["cifar100_1k"]["interior"]
                cb = jt["cifar100_1k"]["border"]
                print(
                    f"  {cn:<7} {lbl:<11} (dW1={sc['rel_dW1']*100:4.1f}%, {sc['sec']:4.1f}s) | "
                    f"Img={sc['imagenet_1k']*100:6.2f}% CIF={sc['cifar100_1k']*100:6.2f}% "
                    f"Doc={sc['docs_285']*100:6.2f}% Shf={sc['shifted_1k']*100:6.2f}% avg4={sc['avg_all4']*100:6.2f}% | "
                    f"Job Im i/b corr={ji['self_corr_median']:.4f}/{jb['self_corr_median']:.4f} "
                    f"dr={ji['rel_l2_drift']*100:.1f}%/{jb['rel_l2_drift']*100:.1f}% tk={ji['n_takeover_gt_01']}/{jb['n_takeover_gt_01']} | "
                    f"CF i/b tk={ci['n_takeover_gt_01']}/{cb['n_takeover_gt_01']}",
                    flush=True,
                )
            out["banks"][bname][cn] = cut_res

    if not args.smoke:
        print("\n=== OptB1 PROBE-COUNT SCALING (N = 256, 512, 1000, 2000, 4000) ===", flush=True)
        for cn in ("n64", "n384"):
            D, K = bundle["cuts"][cn]["D"], bundle["cuts"][cn]["K"]
            m_W0 = dc.apply_write_only_gram(A, G_real_full, D, K, ridge_K=1e-2, ridge_X=5e-2)
            out["probe_scaling"][cn] = {}
            for N_sub in (256, 512, 1000, 2000, 4000):
                s3_sub = s3_real_all[:N_sub]
                row = {}
                for lbl, wd in (("OptB1_wd0", 0.0), ("OptB1_wd1e3", 1e-3)):
                    mm, info = dc.solve_direct_nonlinear_lbfgs_gpu(
                        A, m_W0, s3_sub, None, D, K, objective="post_relu", max_iter=max_it, prox_wd=wd
                    )
                    sc = {
                        sn: dc.eval_stage4(mm, suites[sn]["s3_dev"], suites[sn]["zA"], kl_Z=z_kls[cn][sn])[0]["rec"]
                        for sn in snames
                    }
                    sc["avg_all4"] = round(float(np.mean(list(sc.values()))), 5)
                    sc["rel_dW1"] = info["rel_dW1"]
                    sc["sec"] = info["sec"]
                    jt = {
                        dn: {
                            sm: dc.job_test_gpu(A, mm, suites[dn]["s3_dev"], D, K, spatial_mode=sm)
                            for sm in ("interior", "border")
                        }
                        for dn in ("imagenet_1k", "cifar100_1k")
                    }
                    row[lbl] = dict(scores=sc, job_test=jt)
                    ji = jt["imagenet_1k"]["interior"]
                    jb = jt["imagenet_1k"]["border"]
                    print(
                        f"  {cn:<4} N={N_sub:<4} {lbl:<11} (dW1={sc['rel_dW1']*100:4.1f}%, {sc['sec']:4.1f}s) | "
                        f"Img={sc['imagenet_1k']*100:6.2f}% CIF={sc['cifar100_1k']*100:6.2f}% "
                        f"Doc={sc['docs_285']*100:6.2f}% Shf={sc['shifted_1k']*100:6.2f}% avg4={sc['avg_all4']*100:6.2f}% | "
                        f"Im i/b corr={ji['self_corr_median']:.4f}/{jb['self_corr_median']:.4f} "
                        f"dr={ji['rel_l2_drift']*100:.1f}%/{jb['rel_l2_drift']*100:.1f}% tk={ji['n_takeover_gt_01']}/{jb['n_takeover_gt_01']}",
                        flush=True,
                    )
                out["probe_scaling"][cn][str(N_sub)] = row

    out["elapsed_sec"] = round(time.time() - t0, 1)
    out_p = os.path.join(args.out_dir, "exp45b_optb1_audit.json")
    json.dump(out, open(out_p, "w"), indent=1)
    print(f"\nSaved {out_p} in {out['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()

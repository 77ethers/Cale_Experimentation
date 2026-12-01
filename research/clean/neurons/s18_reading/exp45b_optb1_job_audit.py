"""Session 18, Step 2b (Fast Mac CPU Audit):
Measures exact kept-neuron job fidelity (interior 5x5 vs border ring on ImageNet & CIFAR-100)
for our headline winner `OptB1_DirectNL_PostReLU` across ALL 5 cuts (n11, n64, n192, w50p_40, n384)
on `zero_photo_FRAIG` (N=512), plus checks pure zero-anchor `wd=0.0` vs `wd=1e-3`.

Output: research/clean/neurons/out/s18_reading/exp45b_optb1_job_audit.json
"""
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
    t0 = time.time()
    A = torchvision.models.resnet18(weights="IMAGENET1K_V1").eval()
    for p in A.parameters():
        p.requires_grad_(False)

    cache = torch.load("research/clean/neurons/out/s18_reading/suites_4_cache.pt", map_location="cpu", weights_only=False)
    for sn in ("imagenet_1k", "cifar100_1k", "docs_285", "shifted_1k"):
        cache[sn]["s3"] = cache[sn]["s3"].float()
        cache[sn]["zA"] = cache[sn]["zA"].float()
    bundle = torch.load("research/clean/neurons/out/s17/s17_bundle.pt", map_location="cpu", weights_only=False)
    probes = torch.load("research/clean/neurons/out/wiring/best_wiring_probes.pt", map_location="cpu", weights_only=False)
    G_fraig = torch.load("research/clean/neurons/out/s18_reading/G_fraig_fp16.pt", map_location="cpu", weights_only=False)["G_master"].double().numpy()

    s3_p = probes["probe_s3"]
    sw_p = probes.get("sample_weights")
    snames = ("imagenet_1k", "cifar100_1k", "docs_285", "shifted_1k")

    out = dict(cuts={}, wd0_check={})
    for cn in ("n11", "n64", "n192", "w50p_40", "n384"):
        D, K = bundle["cuts"][cn]["D"], bundle["cuts"][cn]["K"]
        rK, rX = (3e-3, 3e-2) if len(K) >= 440 else (1e-3, 1e-2)
        m_W0 = dc.apply_write_only_gram(A, G_fraig, D, K, ridge_K=rK, ridge_X=rX)
        Z = dc.make_Z(A, D)
        z_kls = {sn: dc.eval_stage4(Z, cache[sn]["s3"], cache[sn]["zA"])[1] for sn in snames}

        mm, info = dc.solve_direct_nonlinear_lbfgs_gpu(
            A, m_W0, s3_p, sw_p, D, K, objective="post_relu", max_iter=45, prox_wd=1e-3
        )
        sc = {sn: dc.eval_stage4(mm, cache[sn]["s3"], cache[sn]["zA"], kl_Z=z_kls[sn])[0]["rec"] for sn in snames}
        sc["avg_all4"] = round(float(np.mean(list(sc.values()))), 5)
        sc["rel_dW1"] = info["rel_dW1"]
        sc["sec"] = info["sec"]
        jt = {
            dn: {
                sm: dc.job_test_gpu(A, mm, cache[dn]["s3"], D, K, spatial_mode=sm)
                for sm in ("interior", "border")
            }
            for dn in ("imagenet_1k", "cifar100_1k")
        }
        out["cuts"][cn] = dict(scores=sc, job_test=jt)
        ji, jb = jt["imagenet_1k"]["interior"], jt["imagenet_1k"]["border"]
        ci, cb = jt["cifar100_1k"]["interior"], jt["cifar100_1k"]["border"]
        print(
            f"  {cn:<7} OptB1_wd1e3 (dW1={sc['rel_dW1']*100:4.1f}%, {sc['sec']:5.1f}s) | "
            f"Img={sc['imagenet_1k']*100:6.2f}% CIF={sc['cifar100_1k']*100:6.2f}% Doc={sc['docs_285']*100:6.2f}% Shf={sc['shifted_1k']*100:6.2f}% avg4={sc['avg_all4']*100:6.2f}% | "
            f"Im i/b corr={ji['self_corr_median']:.4f}/{jb['self_corr_median']:.4f} dr={ji['rel_l2_drift']*100:.1f}%/{jb['rel_l2_drift']*100:.1f}% tk={ji['n_takeover_gt_01']}/{jb['n_takeover_gt_01']} | "
            f"CF i/b corr={ci['self_corr_median']:.4f}/{cb['self_corr_median']:.4f} dr={ci['rel_l2_drift']*100:.1f}%/{cb['rel_l2_drift']*100:.1f}% tk={ci['n_takeover_gt_01']}/{cb['n_takeover_gt_01']}",
            flush=True,
        )

        if cn in ("n64", "n384"):
            mm0, info0 = dc.solve_direct_nonlinear_lbfgs_gpu(
                A, m_W0, s3_p, sw_p, D, K, objective="post_relu", max_iter=45, prox_wd=0.0
            )
            sc0 = {sn: dc.eval_stage4(mm0, cache[sn]["s3"], cache[sn]["zA"], kl_Z=z_kls[sn])[0]["rec"] for sn in snames}
            sc0["avg_all4"] = round(float(np.mean(list(sc0.values()))), 5)
            sc0["rel_dW1"] = info0["rel_dW1"]
            out["wd0_check"][cn] = sc0
            print(
                f"  {cn:<7} OptB1_wd0   (dW1={sc0['rel_dW1']*100:4.1f}%) | "
                f"Img={sc0['imagenet_1k']*100:6.2f}% CIF={sc0['cifar100_1k']*100:6.2f}% Doc={sc0['docs_285']*100:6.2f}% Shf={sc0['shifted_1k']*100:6.2f}% avg4={sc0['avg_all4']*100:6.2f}%",
                flush=True,
            )

    out["elapsed_sec"] = round(time.time() - t0, 1)
    out_p = "research/clean/neurons/out/s18_reading/exp45b_optb1_job_audit.json"
    json.dump(out, open(out_p, "w"), indent=1)
    print(f"\nSaved {out_p} in {out['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()

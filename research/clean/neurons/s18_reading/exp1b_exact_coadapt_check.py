"""Session 18, Phase 1b: Exact Co-Adapted Write Re-Solve Check (Fixing Missing -W_K @ da_K Term!).

When surviving incoming reads move (aK_orig -> aK_new), the exact Stage-4 block-0 output
matching equation is:
    W2_K_new @ unfold(aK_new) + dSKIP @ s3_ds + d_bn2_b  ≈  W2_all @ unfold(a_all_orig)
Equivalently:
    dW2_K @ unfold(aK_new) + dSKIP @ s3_ds + d_bn2_b  ≈  W2_D @ unfold(aD_orig) - W2_K @ unfold(aK_new - aK_orig)

In exp1, we omitted `- W2_K @ unfold(aK_new - aK_orig)`, which caused +71% over-firing on n384!
This fast ~40s check verifies the EXACT co-adapted write ceiling across n192, w50p_40, and n384!
"""
import copy
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

CLEAN = "/Users/shonusengupta/Cale_Experimentation/research/clean"
for p in ("neurons/s10", "neurons/s11", "neurons/s12", "neurons/s13", "neurons/s14",
          "neurons/s15", "neurons/s16", "neurons/s17", "neurons/s18_reading", "neuron/coarse", "distill"):
    full = os.path.join(CLEAN, p)
    if full not in sys.path:
        sys.path.insert(0, full)

import s4_common as S4  # noqa: E402
import cut_config as CC  # noqa: E402
from exp1_pure_weight_spatial_3x3 import FastExactStage4Evaluator  # noqa: E402
from exp3b_fast_barb_autopsy import load_graft  # noqa: E402
from train_s17_cluster import apply_deleted_mask_, make_Z, verify_deleted_zero  # noqa: E402

S17_OUT = os.path.join(CLEAN, "neurons/out/s17")
CKPT_DIR = os.path.join(S17_OUT, "cluster/ckpts")
OUT_DIR = os.path.join(CLEAN, "neurons/out/s18_reading")


@torch.no_grad()
def solve_exact_coadapted_writes(A, m_with_reads, s3_probe, a_all_orig_probe, D, K, ridge_K=1e-2, ridge_X=5e-2):
    """Exact closed-form co-adapted write solve for ANY updated (conv1, bn1) reads.

    Solves directly for (dW2_K, dSKIP, d_bn2_bias) minimizing:
      ||(W2_K + dW2_K) * aK_new + dSKIP * s3_ds + d_bn2_b/s2 - (W2_K * aK_orig + W2_D * aD_orig)||_2^2
    i.e., target_delta = W2_D * aD_orig - W2_K * (aK_new - aK_orig).
    """
    bM = m_with_reads.layer4[0]
    K_t = torch.as_tensor(K, dtype=torch.long)
    D_t = torch.as_tensor(D, dtype=torch.long)
    nK, nD = len(K), len(D)
    dim_feat = nK * 9 + 256 + 1

    W2_K_orig = A.layer4[0].conv2.weight[:, K_t].detach().float().reshape(512, nK * 9)  # (512, nK*9)
    W2_D_orig = A.layer4[0].conv2.weight[:, D_t].detach().float().reshape(512, nD * 9)  # (512, nD*9)

    G_FF = torch.zeros((dim_feat, dim_feat), dtype=torch.float64)
    RHS = torch.zeros((dim_feat, 512), dtype=torch.float64)
    n_cells = 0

    for i in range(0, len(s3_probe), 250):
        xb = s3_probe[i:i + 250].float()
        a_orig = a_all_orig_probe[i:i + 250].float()
        aK_new = F.relu(bM.bn1(bM.conv1(xb)))[:, K_t]
        aK_orig = a_orig[:, K_t]
        aD_orig = a_orig[:, D_t]

        uK_new = F.unfold(aK_new, kernel_size=3, padding=1).permute(0, 2, 1).reshape(-1, nK * 9)
        uK_diff = F.unfold(aK_new - aK_orig, kernel_size=3, padding=1).permute(0, 2, 1).reshape(-1, nK * 9)
        uD_orig = F.unfold(aD_orig, kernel_size=3, padding=1).permute(0, 2, 1).reshape(-1, nD * 9)
        xd = xb[:, :, ::2, ::2].permute(0, 2, 3, 1).reshape(-1, 256)
        ones = torch.ones((uK_new.shape[0], 1), dtype=uK_new.dtype)
        Phi = torch.cat([uK_new, xd, ones], dim=1)  # (M, dim_feat)

        # Exact residual output target: W2_D @ uD_orig - W2_K @ (uK_new - uK_orig)  -> (M, 512)
        Y_target = (uD_orig @ W2_D_orig.T) - (uK_diff @ W2_K_orig.T)

        n_cells += Phi.shape[0]
        G_FF += (Phi.T @ Phi).double()
        RHS += (Phi.T @ Y_target).double()

    G_FF = (G_FF / max(n_cells, 1)).numpy()
    RHS = (RHS / max(n_cells, 1)).numpy()
    G_FF = 0.5 * (G_FF + G_FF.T)

    L, G_reg = CC._factorize_gram(G_FF, nK, ridge_K=ridge_K, has_X=True, ridge_X=ridge_X, use_bias=True)
    sol = CC._solve_with_factor(L, G_reg, RHS)

    dW2_K = sol[:nK * 9].T.reshape(512, nK, 3, 3)
    s2, _ = S4.TB._bn_affine(A.layer4[0].bn2)
    s2_np = s2.detach().double().numpy()
    dSKIP = sol[nK * 9:nK * 9 + 256] * s2_np[None, :]
    d_bn2_bias = sol[-1] * s2_np

    bm = copy.deepcopy(m_with_reads).eval()
    for key in ("layer4.0.conv2.weight", "layer4.0.bn2.weight", "layer4.0.bn2.bias",
                "layer4.0.bn2.running_mean", "layer4.0.bn2.running_var",
                "layer4.0.downsample.0.weight", "layer4.0.downsample.1.weight",
                "layer4.0.downsample.1.bias", "layer4.0.downsample.1.running_mean",
                "layer4.0.downsample.1.running_var"):
        bm.state_dict()[key].copy_(A.state_dict()[key])
    apply_deleted_mask_(bm, D_t)
    bm.layer4[0].conv2.weight[:, K_t] += torch.as_tensor(dW2_K, dtype=bm.layer4[0].conv2.weight.dtype)
    bm.layer4[0].bn2.bias += torch.as_tensor(d_bn2_bias, dtype=bm.layer4[0].bn2.bias.dtype)
    bm = S4.add_skip_delta(bm, dSKIP)
    assert verify_deleted_zero(bm, D) == 0.0
    return bm


def main():
    t0 = time.time()
    torch.set_grad_enabled(False)
    A = S4.load_A().eval()
    bundle = torch.load(os.path.join(S17_OUT, "s17_bundle.pt"), map_location="cpu", weights_only=False)
    props = torch.load(os.path.join(CLEAN, "neurons/out/s15/cache_prop.pt"), map_location="cpu", weights_only=False)
    suites = torch.load(os.path.join(OUT_DIR, "suites_4_cache.pt"), map_location="cpu", weights_only=False)
    snames = ("imagenet_1k", "cifar100_1k", "docs_285", "shifted_1k")
    evs = {sn: FastExactStage4Evaluator(A, suites[sn], dev="cpu") for sn in snames}

    s3_real = props["real"]["s3"][:1000].float()
    a_real = props["real"]["a40"][:1000].float()
    out = {}

    for cn in ("n192", "w50p_40", "n384"):
        cpack = bundle["cuts"][cn]
        D, K = cpack["D"], cpack["K"]
        K_t, D_t = torch.as_tensor(K, dtype=torch.long), torch.as_tensor(D, dtype=torch.long)
        Z = make_Z(A, D)
        sd_tr = torch.load(os.path.join(CKPT_DIR, f"{cn}_FreeAllS4_from_NetS1.pt"), map_location="cpu", weights_only=False)
        m_tr = load_graft(A, sd_tr, D, ("layer4.", "fc."))
        z_kls = {sn: evs[sn].eval_model(Z, K=K)[1] for sn in snames}

        W1_A = A.layer4[0].conv1.weight.detach().double()
        W1_T = m_tr.layer4[0].conv1.weight.detach().double()
        dW1_K = (W1_T[K_t] - W1_A[K_t]).reshape(len(K), -1)
        Q_D, _ = torch.linalg.qr(W1_A[D_t].reshape(len(D), -1).T, mode="reduced")
        proj_in_D = ((dW1_K @ Q_D) @ Q_D.T).reshape(len(K), 256, 3, 3)
        proj_orth_D = (dW1_K - ((dW1_K @ Q_D) @ Q_D.T)).reshape(len(K), 256, 3, 3)
        dW1_ctr = torch.zeros_like(proj_in_D)
        dW1_ctr[:, :, 1, 1] = (W1_T[K_t] - W1_A[K_t])[:, :, 1, 1]
        dW1_ring = (W1_T[K_t] - W1_A[K_t]) - dW1_ctr

        def make_mr(mode):
            m = copy.deepcopy(A).eval()
            sd, sdt = m.state_dict(), m_tr.state_dict()
            if mode == "frozen_R":
                pass
            elif mode == "bn1_only":
                for k in sd:
                    if k.startswith("layer4.0.bn1."):
                        sd[k].copy_(sdt[k])
            elif mode == "conv1_only":
                sd["layer4.0.conv1.weight"].copy_(sdt["layer4.0.conv1.weight"])
            elif mode == "conv1_in_span_D":
                w = W1_A.clone(); w[K_t] += proj_in_D
                sd["layer4.0.conv1.weight"].copy_(w.float())
            elif mode == "conv1_orth_D":
                w = W1_A.clone(); w[K_t] += proj_orth_D
                sd["layer4.0.conv1.weight"].copy_(w.float())
            elif mode == "conv1_center":
                w = W1_A.clone(); w[K_t] += dW1_ctr
                sd["layer4.0.conv1.weight"].copy_(w.float())
            elif mode == "conv1_ring":
                w = W1_A.clone(); w[K_t] += dW1_ring
                sd["layer4.0.conv1.weight"].copy_(w.float())
            elif mode == "full_R":
                for k in sd:
                    if k.startswith(("layer4.0.conv1.", "layer4.0.bn1.")):
                        sd[k].copy_(sdt[k])
            m.load_state_dict(sd)
            apply_deleted_mask_(m, D_t)
            return m

        out[cn] = {}
        print(f"\n=== EXACT CO-ADAPTED RE-SOLVE: {cn} (deleted={len(D)}) ===", flush=True)
        for mode in ("frozen_R", "bn1_only", "conv1_only", "conv1_in_span_D", "conv1_orth_D",
                     "conv1_center", "conv1_ring", "full_R"):
            mr = make_mr(mode)
            bm = solve_exact_coadapted_writes(A, mr, s3_real, a_real, D, K, ridge_K=1e-2, ridge_X=5e-2)
            out[cn][mode] = {}
            for sn in snames:
                r, _ = evs[sn].eval_model(bm, kl_Z=z_kls[sn], K=K)
                out[cn][mode][sn] = dict(rec=round(r["rec_all"], 5), kl=round(r["kl"], 6))
            sc = out[cn][mode]
            print(f"  {mode:<17} | Img={sc['imagenet_1k']['rec']*100:6.2f}% | CIF={sc['cifar100_1k']['rec']*100:6.2f}% | Doc={sc['docs_285']['rec']*100:6.2f}% | Shf={sc['shifted_1k']['rec']*100:6.2f}%", flush=True)

    out_p = os.path.join(OUT_DIR, "exp1b_exact_coadapt_check.json")
    json.dump(dict(cuts=out, elapsed_sec=round(time.time() - t0, 1)), open(out_p, "w"), indent=1)
    print(f"\nSaved {out_p} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

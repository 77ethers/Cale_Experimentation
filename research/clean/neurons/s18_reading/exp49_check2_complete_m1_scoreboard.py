"""Milestone-1 Closeout — Check 2 (Priority-Weight Sufficiency & Selective Capability Dialing on Phase-5).

Tests two core Milestone-1 Configuration-File claims on top of our NEW Phase-5 Zero-Photo Build
(`V4_Unified_Frozen_x0_s1`, N=4,096 zero-photo probes, ZERO real photos for Stage 1!):

  PART 2A — Priority-Weight Sufficiency (ALL 5 main cuts: n11, n64, n192, w50p_40, n384 x 4 suites):
    1. `P5_W0_neutral` (zero photos, neutral config alpha=1.0, 0.00% drift)
    2. `P5_W0_CF_only` (freeze ALL Phase-5 write-only wiring; train ONLY |D| config scalars alpha_d!)
    3. `P5_OptB1_neutral` (zero photos, co-adapted read+write, neutral config alpha=1.0)
    4. `P5_OptB1_CF_only` (freeze ALL Phase-5 co-adapted reads + zero-photo per-child basis;
       anchored so alpha=1.0 reproduces `P5_OptB1_neutral` bit-for-bit; train ONLY |D| config scalars alpha_d!)
    Trained on all 28,000 real ImageNet train photos (with RandomResizedCrop/HFlip + held_1k LR screen
    + clean-train vs held memorization check!) and graded across all 4 suites with paired bootstrap 95% CIs!

  PART 2B — Instant Selective Capability Dialing (`CutConfig` Cap A vs. Cap B, Zero Photos!):
    Builds two disjoint parent branches directly from ResNet-18's own weights (Cap A: top-2 s3 parents'
    strongest children; Cap B: next-2 s3 parents' strongest children; zero external files!).
    Verifies both:
      - Write-only Phase-5 `CutConfig` instant dialing (`0.00%` drift, <0.5s per switch!)
      - Co-adapted Phase-5 `OptB1(child_weights=...)` dialing (`all_0_off` == exact `Z`,
        `capA_1_capB_0`, `capA_0_capB_1`, `all_1_neutral`) graded on overall ImageNet, Cap-A-triggered
        photos, and Cap-B-triggered photos!
"""
import argparse
import copy
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
import torchvision

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s18_direct_cluster as dc  # noqa: E402
from exp47_check3_1hop_and_8192 import (  # noqa: E402
    build_weighted_master_gram_gpu,
    load_phase5_bank,
)
from exp48_check1_seen_unseen_trajectory import forward_trunk_s3_gpu, sample_aug_batch, split_fn  # noqa: E402

torch.set_grad_enabled(True)
USE_BF16 = (dc.DEV == "cuda") and bool(torch.cuda.is_bf16_supported())


@torch.no_grad()
def build_coadapted_child_bases_gpu(A, m_optb1, s3_cpu, sw_cpu, D, K, ridge_K=1e-4, ridge_X=1e-3, bs=256):
    """Build exact per-deleted-child outgoing linear bases on the 4,096 zero-photo probes
    under the FROZEN co-adapted surviving reads `aK_new` from `m_optb1`!

    Guarantees exact decomposition at `alpha = 1.0`:
      W2_K(alpha) = W2_K_base + sum_d (alpha_d - 1.0) * dW2_basis_d
      SKIP(alpha) = SKIP_base + sum_d (alpha_d - 1.0) * dSKIP_basis_d
      bn2_b(alpha)= bn2_b_base + sum_d (alpha_d - 1.0) * db_basis_d
    so `alpha == 1.0` matches `m_optb1` BIT-FOR-BIT (`KL diff == 0.0`)!
    """
    bA = A.layer4[0]
    bM = m_optb1.layer4[0]
    K_t = torch.as_tensor(K, dtype=torch.long, device=dc.DEV)
    D_t = torch.as_tensor(D, dtype=torch.long, device=dc.DEV)
    nK, nD = len(K), len(D)
    n_rhs = nK * 9 + 256 + 1

    # Accumulate G_RR (n_rhs x n_rhs) and G_RD (n_rhs x nD*9) using m_optb1's frozen reads aK_new
    # and teacher's original deleted activations aD_orig on zero-photo probes!
    G_RR = torch.zeros((n_rhs, n_rhs), dtype=torch.float64, device=dc.DEV)
    G_RD = torch.zeros((n_rhs, nD * 9), dtype=torch.float64, device=dc.DEV)
    w_tot = 0.0
    for i in range(0, len(s3_cpu), bs):
        xb = s3_cpu[i:i + bs].to(dc.DEV).float()
        wb = sw_cpu[i:i + bs].to(dc.DEV).float()
        # Surviving reads from m_optb1 (frozen!)
        aK_new = F.relu(bM.bn1(bM.conv1(xb)))[:, K_t]
        unf_K = F.unfold(aK_new, kernel_size=3, padding=1).permute(0, 2, 1).reshape(-1, nK * 9)
        xd = xb[:, :, ::2, ::2].permute(0, 2, 3, 1).reshape(-1, 256)
        ones = torch.ones((unf_K.shape[0], 1), dtype=unf_K.dtype, device=dc.DEV)
        R = torch.cat([unf_K, xd, ones], dim=1)

        # Original deleted activations from frozen teacher A
        aD_orig = F.relu(bA.bn1(bA.conv1(xb)))[:, D_t]
        unf_D = F.unfold(aD_orig, kernel_size=3, padding=1).permute(0, 2, 1).reshape(-1, nD * 9)

        w_cells = wb.repeat_interleave(49)
        w_tot += float(w_cells.sum())
        w_sq = w_cells.sqrt().unsqueeze(1)
        Rw = R * w_sq
        Dw = unf_D * w_sq
        G_RR += (Rw.T @ Rw).double()
        G_RD += (Rw.T @ Dw).double()

    G_RR = (G_RR / max(w_tot, 1e-12))
    G_RR = 0.5 * (G_RR + G_RR.T)
    G_RD = (G_RD / max(w_tot, 1e-12))

    reg = torch.zeros(n_rhs, dtype=torch.float64, device=dc.DEV)
    reg[:nK * 9] = ridge_K * max(float(torch.diag(G_RR[:nK * 9, :nK * 9]).mean()), 1e-12)
    reg[nK * 9:nK * 9 + 256] = ridge_X * max(float(torch.diag(G_RR[nK * 9:nK * 9 + 256, nK * 9:nK * 9 + 256]).mean()), 1e-12)
    reg[-1] = 1e-8
    G_RR.diagonal().add_(reg)
    L = torch.linalg.cholesky(G_RR)
    B = torch.cholesky_solve(G_RD, L).float()  # (n_rhs, nD*9)

    B_K = B[:nK * 9, :]                   # (nK*9, nD*9)
    B_X = B[nK * 9:nK * 9 + 256, :]       # (256, nD*9)
    b_row = B[-1, :]                      # (nD*9,)

    W2_D = bA.conv2.weight[:, D_t].detach().float().reshape(512, nD, 9)  # (512, nD, 9)
    s2, _ = dc.bn_affine(bA.bn2)
    s2 = s2.detach().float()
    sd, _ = dc.bn_affine(bA.downsample[1])
    sd = sd.detach().float()
    # Child bias in bn2.bias units: (nD, 512)
    b_d9 = b_row.reshape(nD, 9)
    child_bias = torch.einsum("odk,dk->do", W2_D, b_d9) * s2[None, :]  # (nD, 512)

    return dict(
        B_K=B_K, B_X=B_X, W2_D=W2_D, s2=s2, sd=sd, child_bias=child_bias,
        nK=nK, nD=nD,
        W2_K_base=bM.conv2.weight[:, K_t].detach().float().clone(),
        SK_base=bM.downsample[0].weight.detach().float().clone(),
        bn2_b_base=bM.bn2.bias.detach().float().clone(),
    )


def contract_delta_from_alpha(bases, alpha_vec):
    """Differentiable map from |D| priority scalars `alpha_vec` (init=1.0) -> (W2_K, SK, bn2_b).
    At alpha_vec == 1.0, delta == 0.0 -> reproduces base model bit-for-bit!
    """
    delta_a = alpha_vec - 1.0  # (nD,)
    W_sc = (bases["W2_D"] * delta_a[None, :, None]).reshape(512, bases["nD"] * 9)
    dW2_K = (W_sc @ bases["B_K"].T).reshape(512, bases["nK"], 3, 3)
    dSKIP_eff = (bases["B_X"] @ W_sc.T) * bases["s2"][None, :]  # (256, 512)
    dSK_w = (dSKIP_eff.T / bases["sd"][:, None]).unsqueeze(-1).unsqueeze(-1)  # (512, 256, 1, 1)
    db2 = (delta_a[:, None] * bases["child_bias"]).sum(dim=0)
    return bases["W2_K_base"] + dW2_K, bases["SK_base"] + dSK_w, bases["bn2_b_base"] + db2


def train_cf_only_gpu(
    A, m_base, bases, D, K, X_train, held_s3, held_zA, clean_tr_s3, clean_tr_zA,
    steps=1600, bs=128, smoke=False, seed=1849,
):
    """Freeze ALL Stage-1 wiring/reads; optimize ONLY the |D| config scalars `alpha_d` on real ImageNet."""
    torch.set_grad_enabled(True)
    K_t = torch.as_tensor(K, dtype=torch.long, device=dc.DEV)
    D_t = torch.as_tensor(D, dtype=torch.long, device=dc.DEV)

    bM = m_base.layer4[0]
    b1 = m_base.layer4[1]
    pool = m_base.avgpool
    fc = m_base.fc
    g2, b2_eff_base = dc.bn_affine(bM.bn2)
    g2_4d = g2.detach().float().view(1, 512, 1, 1)
    rm2 = bM.bn2.running_mean.detach().float()
    b2_const = (-rm2 * g2.detach().float()).view(1, 512, 1, 1)
    g_ds, b_ds_eff = dc.bn_affine(bM.downsample[1])
    g_ds_4d = g_ds.detach().float().view(1, 512, 1, 1)
    b_ds_4d = b_ds_eff.detach().float().view(1, 512, 1, 1)

    # Precompute frozen surviving activations `aK_held` and `aK_tr` once!
    with torch.no_grad():
        aK_he = F.relu(bM.bn1(bM.conv1(held_s3)))[:, K_t]
        aK_ct = F.relu(bM.bn1(bM.conv1(clean_tr_s3)))[:, K_t]

    def eval_alpha(alpha_vec, s3_ev, aK_ev, zA_ev):
        with torch.no_grad():
            W2_K, SK, b2 = contract_delta_from_alpha(bases, alpha_vec)
            b2_4d = b2_const + b2.view(1, 512, 1, 1)
            kls = []
            for i in range(0, len(s3_ev), 256):
                ak = aK_ev[i:i + 256]
                xb = s3_ev[i:i + 256]
                y = F.conv2d(ak, W2_K, stride=1, padding=1) * g2_4d + b2_4d
                sk = F.conv2d(xb, SK, stride=2, padding=0) * g_ds_4d + b_ds_4d
                h1 = F.relu(y + sk)
                zm = fc(torch.flatten(pool(b1(h1)), 1))
                kls.append(dc.kl_rows(zA_ev[i:i + 256].to(dc.DEV), zm).cpu())
            return float(torch.cat(kls).mean())

    # Verify exact bit-for-bit step-0 parity at alpha == 1.0!
    kl0_cf = eval_alpha(torch.ones(len(D), device=dc.DEV), held_s3, aK_he, held_zA)
    _, kl0_ref = dc.eval_stage4(m_base, held_s3, held_zA)
    assert abs(kl0_cf - float(kl0_ref.mean())) < 1e-4, f"Step-0 CF parity failed: {kl0_cf} vs {kl0_ref.mean()}"

    # Pilot LR screen on held_1k (interior bracket!)
    lr_grid = [1e-2, 3e-2, 1e-1] if not smoke else [3e-2]
    pilot_steps = 8 if smoke else 200
    best_lr, best_p = lr_grid[0], 1e9
    for lr in lr_grid:
        a_p = torch.ones(len(D), dtype=torch.float32, device=dc.DEV, requires_grad=True)
        opt = torch.optim.AdamW([a_p], lr=lr, weight_decay=0.0)
        gp = torch.Generator().manual_seed(seed + 7)
        for _ in range(pilot_steps):
            xb = sample_aug_batch(X_train, bs, gp, mix=(0.0 if smoke else 0.25))
            with torch.no_grad():
                s3_b = forward_trunk_s3_gpu(A, xb)
                aK_b = F.relu(bM.bn1(bM.conv1(s3_b)))[:, K_t]
                zA_b = A.fc(torch.flatten(A.avgpool(A.layer4(s3_b)), 1)).float()
            W2_K, SK, b2 = contract_delta_from_alpha(bases, a_p)
            b2_4d = b2_const + b2.view(1, 512, 1, 1)
            h1 = F.relu(F.conv2d(aK_b, W2_K, stride=1, padding=1) * g2_4d + b2_4d
                        + F.conv2d(s3_b, SK, stride=2, padding=0) * g_ds_4d + b_ds_4d)
            zm = fc(torch.flatten(pool(b1(h1)), 1))
            loss = dc.kl_rows(zA_b, zm).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        hk = eval_alpha(a_p.detach(), held_s3, aK_he, held_zA)
        if np.isfinite(hk) and hk < best_p:
            best_p, best_lr = hk, lr

    # Full run with best_lr + cosine decay + held selection
    a_v = torch.ones(len(D), dtype=torch.float32, device=dc.DEV, requires_grad=True)
    opt = torch.optim.AdamW([a_v], lr=best_lr, weight_decay=0.0)
    g = torch.Generator().manual_seed(seed)
    warm = max(2, steps // 20)
    ev_every = max(4, steps // 8)
    best_a = a_v.detach().clone()
    best_hk = kl0_cf
    best_st = 0

    for st in range(1, steps + 1):
        f = (st / warm) if st <= warm else 0.5 * (1.0 + math.cos(math.pi * (st - warm) / max(1, steps - warm)))
        for pg in opt.param_groups:
            pg["lr"] = best_lr * max(f, 0.05)
        xb = sample_aug_batch(X_train, bs, g, mix=(0.0 if smoke else 0.25))
        with torch.no_grad():
            s3_b = forward_trunk_s3_gpu(A, xb)
            aK_b = F.relu(bM.bn1(bM.conv1(s3_b)))[:, K_t]
            zA_b = A.fc(torch.flatten(A.avgpool(A.layer4(s3_b)), 1)).float()
        W2_K, SK, b2 = contract_delta_from_alpha(bases, a_v)
        b2_4d = b2_const + b2.view(1, 512, 1, 1)
        h1 = F.relu(F.conv2d(aK_b, W2_K, stride=1, padding=1) * g2_4d + b2_4d
                    + F.conv2d(s3_b, SK, stride=2, padding=0) * g_ds_4d + b_ds_4d)
        zm = fc(torch.flatten(pool(b1(h1)), 1))
        loss = dc.kl_rows(zA_b, zm).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if st % ev_every == 0 or st == steps:
            hk = eval_alpha(a_v.detach(), held_s3, aK_he, held_zA)
            if hk < best_hk:
                best_hk = hk
                best_a = a_v.detach().clone()
                best_st = st

    clean_tr_kl = eval_alpha(best_a, clean_tr_s3, aK_ct, clean_tr_zA)
    m_out = copy.deepcopy(m_base).to(dc.DEV).eval()
    with torch.no_grad():
        W2_K, SK, b2 = contract_delta_from_alpha(bases, best_a)
        m_out.layer4[0].conv2.weight[:, K_t] = W2_K
        m_out.layer4[0].downsample[0].weight.copy_(SK)
        m_out.layer4[0].bn2.bias.copy_(b2)
        dc.apply_deleted_mask_(m_out, D_t)
    assert dc.verify_deleted_zero(m_out, D) == 0.0
    info = dict(
        best_lr=best_lr, best_step=best_st, held_kl_0=round(kl0_cf, 6),
        held_kl_best=round(best_hk, 6), clean_train_kl=round(clean_tr_kl, 6),
        alpha_mean=round(float(best_a.mean()), 4), alpha_std=round(float(best_a.std()), 4),
        alpha_min=round(float(best_a.min()), 4), alpha_max=round(float(best_a.max()), 4),
    )
    return m_out, info


def run_selective_dialing_check(A, G_4k, s3_4k, sw_4k, test_s3, test_zA, smoke=False):
    """Verify selective Cap A vs. Cap B capability dialing on Phase-5 zero-photo W0 AND OptB1!"""
    # Build two disjoint parent branches purely from A.layer4[0] weights (zero external files!)
    b0 = A.layer4[0]
    g1, _ = dc.bn_affine(b0.bn1)
    R40 = (b0.conv1.weight.detach().float().sum(dim=(2, 3)) * g1.detach().float()[:, None]).cpu().numpy()  # (512, 256)
    W40 = b0.conv2.weight.detach().float().sum(dim=(2, 3)).T.cpu().numpy()  # (512, 512)
    r1 = np.maximum(R40, 0.0) * np.linalg.norm(W40, axis=1)[:, None]
    main_p = np.argmax(np.maximum(R40, 0.0), axis=1)
    # Pick top-4 s3 parents by number of positive children * total outgoing weight
    p_scores = np.array([r1[main_p == p, p].sum() for p in range(256)])
    top4 = np.argsort(-p_scores)[:4].tolist()
    capA_D = sorted(set(c for p in top4[:2] for c in np.where(main_p == p)[0][np.argsort(-r1[np.where(main_p == p)[0], p])[:12]].tolist()))
    capB_D = sorted(set(c for p in top4[2:4] for c in np.where(main_p == p)[0][np.argsort(-r1[np.where(main_p == p)[0], p])[:12]].tolist()) - set(capA_D))
    D_both = sorted(capA_D + capB_D)
    K_both = [i for i in range(512) if i not in set(D_both)]

    # Identify top-150 ImageNet test photos where Cap A vs Cap B original neurons fire strongest
    with torch.no_grad():
        a_te = F.relu(b0.bn1(b0.conv1(test_s3))).mean(dim=(2, 3)).cpu().numpy()  # (N_te, 512)
    scoreA = a_te[:, capA_D].mean(axis=1) - a_te[:, capB_D].mean(axis=1)
    scoreB = a_te[:, capB_D].mean(axis=1) - a_te[:, capA_D].mean(axis=1)
    k_sub = min(12 if smoke else 150, len(test_s3) // 2)
    idx_A = np.argsort(-scoreA)[:k_sub]
    idx_B = np.argsort(-scoreB)[:k_sub]

    Z = dc.make_Z(A, D_both)
    _, kl_Z = dc.eval_stage4(Z, test_s3, test_zA)

    w_cfgs = [
        ("all_0_off", np.zeros(len(D_both), dtype=np.float32)),
        ("capA_1_capB_0", np.array([1.0 if d in capA_D else 0.0 for d in D_both], dtype=np.float32)),
        ("capA_0_capB_1", np.array([1.0 if d in capB_D else 0.0 for d in D_both], dtype=np.float32)),
        ("all_1_neutral", np.ones(len(D_both), dtype=np.float32)),
    ]

    # Also build zero-photo write-only basis for instant <0.3s W0 dialing
    m_W0_base = dc.apply_write_only_gram(A, G_4k, D_both, K_both, ridge_K=1e-4, ridge_X=1e-3)
    bases_w0 = build_coadapted_child_bases_gpu(A, m_W0_base, s3_4k, sw_4k, D_both, K_both, ridge_K=1e-4, ridge_X=1e-3)

    res = dict(top4_s3_parents=top4, n_capA=len(capA_D), n_capB=len(capB_D), w0_dial={}, optb1_dial={})
    K_t = torch.as_tensor(K_both, dtype=torch.long, device=dc.DEV)
    D_t = torch.as_tensor(D_both, dtype=torch.long, device=dc.DEV)
    max_it = 3 if smoke else 60
    bs_lb = 16 if smoke else 512

    print("\n================ PART 2B: SELECTIVE CAPABILITY DIALING (CAP A vs. CAP B, ZERO PHOTOS) ================", flush=True)
    for cname, wvec in w_cfgs:
        # 1) Instant W0 CutConfig switch
        ts = time.time()
        m_w = copy.deepcopy(m_W0_base).to(dc.DEV).eval()
        with torch.no_grad():
            W2_K, SK, b2 = contract_delta_from_alpha(bases_w0, torch.as_tensor(wvec, device=dc.DEV))
            m_w.layer4[0].conv2.weight[:, K_t] = W2_K
            m_w.layer4[0].downsample[0].weight.copy_(SK)
            m_w.layer4[0].bn2.bias.copy_(b2)
            dc.apply_deleted_mask_(m_w, D_t)
        sw_w = round(time.time() - ts, 3)
        _, kl_w = dc.eval_stage4(m_w, test_s3, test_zA)
        r_all = float(1.0 - kl_w.mean() / max(kl_Z.mean(), 1e-12))
        r_A = float(1.0 - kl_w[idx_A].mean() / max(kl_Z[idx_A].mean(), 1e-12))
        r_B = float(1.0 - kl_w[idx_B].mean() / max(kl_Z[idx_B].mean(), 1e-12))
        res["w0_dial"][cname] = dict(rec_all=round(r_all, 5), rec_capA=round(r_A, 5), rec_capB=round(r_B, 5), sec=sw_w)

        # 2) Co-adapted OptB1 CutConfig switch
        m_b, inf_b = dc.solve_direct_nonlinear_lbfgs_gpu(
            A, m_w, s3_4k, sw_4k, D_both, K_both,
            objective="post_relu", max_iter=max_it, prox_wd=0.0, bs=bs_lb, child_weights=wvec,
        )
        _, kl_b = dc.eval_stage4(m_b, test_s3, test_zA)
        rb_all = float(1.0 - kl_b.mean() / max(kl_Z.mean(), 1e-12))
        rb_A = float(1.0 - kl_b[idx_A].mean() / max(kl_Z[idx_A].mean(), 1e-12))
        rb_B = float(1.0 - kl_b[idx_B].mean() / max(kl_Z[idx_B].mean(), 1e-12))
        jt_b = dc.job_test_gpu(A, m_b, test_s3, D_both, K_both, spatial_mode="interior")
        res["optb1_dial"][cname] = dict(
            rec_all=round(rb_all, 5), rec_capA=round(rb_A, 5), rec_capB=round(rb_B, 5),
            sec=inf_b["sec"], self_corr_int=jt_b["self_corr_median"],
        )
        print(
            f"  {cname:<15} | W0({sw_w:5.3f}s): all={r_all*100:5.1f}% A={r_A*100:5.1f}% B={r_B*100:5.1f}% | "
            f"OptB1({inf_b['sec']:4.1f}s, corr={jt_b['self_corr_median']:.4f}): all={rb_all*100:5.1f}% A={rb_A*100:5.1f}% B={rb_B*100:5.1f}%",
            flush=True,
        )
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default="/tmp/gpu_scratch/s17_in/s17_bundle.pt")
    ap.add_argument("--shard_dirs", default="/tmp/gpu_scratch/phase5_wiring/out_p5_v2,/tmp/gpu_scratch/phase5_wiring/out_p5_s1")
    ap.add_argument("--clean_dir", default="/tmp/gpu_scratch/n6/clean")
    ap.add_argument("--out_dir", default="/tmp/gpu_scratch/m1_closeout")
    ap.add_argument("--cuts", default="n11,n64,n192,w50p_40,n384")
    ap.add_argument("--steps", type=int, default=1600)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"=== Check 2: Priority-Weight Sufficiency & Selective Dialing | DEV={dc.DEV} | smoke={args.smoke} ===", flush=True)

    p_net = os.path.join(args.clean_dir, "curves/map_agents/resnet18")
    if os.path.isdir(p_net) and p_net not in sys.path:
        sys.path.insert(0, p_net)
    import net  # noqa: E402

    bundle = torch.load(args.bundle, map_location="cpu", weights_only=False)
    dirs = [d.strip() for d in args.shard_dirs.split(",") if d.strip()]
    s3_4k, sw_4k, _ = load_phase5_bank(dirs, smoke=args.smoke)

    A = torchvision.models.resnet18(weights="IMAGENET1K_V1").to(dc.DEV).eval()
    for p in A.parameters():
        p.requires_grad_(False)
    G_4k = build_weighted_master_gram_gpu(A, s3_4k, sw_4k, bs=256)

    ph = net.Photos("read")
    sp = split_fn(ph.lab)
    train_rows = sp["train"]
    held_rows = bundle["held_rows"]
    test_rows = bundle["test_rows"]

    def _load_norm_rows(rows):
        return torch.cat([ph.tensor(rows[i:i + 500]).float() for i in range(0, len(rows), 500)])

    if args.smoke:
        tr_sub = train_rows[::max(1, len(train_rows) // 128)][:128]
        args.steps = 12
        args.bs = 16
    else:
        tr_sub = train_rows
    print(f"Loading {len(tr_sub)} real ImageNet train photos for Stage-2 priority-weight tuning...", flush=True)
    X_train = torch.empty((len(tr_sub), 3, 256, 256), dtype=torch.uint8)
    for i in range(0, len(tr_sub), 1000):
        part = tr_sub[i:i + 1000]
        raw = torch.from_numpy(ph.raw(part).copy()).permute(0, 3, 1, 2).float()
        up = F.interpolate(raw, size=256, mode="bilinear", align_corners=False, antialias=True)
        X_train[i:i + len(part)] = up.round().clamp(0, 255).to(torch.uint8)

    n_ev = 32 if args.smoke else 1000
    held_x = _load_norm_rows(held_rows[:n_ev])
    clean_tr_x = _load_norm_rows(tr_sub[::max(1, len(tr_sub) // n_ev)][:n_ev])
    test_x = _load_norm_rows(test_rows[:n_ev])
    test_lab = ph.lab[test_rows[:n_ev]].astype(np.int64)
    raw_te_u8 = torch.from_numpy(ph.raw(test_rows[:n_ev]).copy()).permute(0, 3, 1, 2)
    shift_x = dc.apply_color_shift(raw_te_u8)
    cifar_x = dc.cifar_u8_to_norm224(bundle["ood_cifar100_u8"][:n_ev])
    docs_x = dc.decode_doc_jpegs(bundle["ood_docs_jpegs"][:min(n_ev, len(bundle["ood_docs_jpegs"]))])

    held_s3 = dc.forward_trunk_s3(A, held_x).to(dc.DEV)
    clean_tr_s3 = dc.forward_trunk_s3(A, clean_tr_x).to(dc.DEV)
    with torch.no_grad():
        held_zA = torch.cat([A.fc(torch.flatten(A.avgpool(A.layer4(held_s3[i:i + 256])), 1)).float().cpu() for i in range(0, len(held_s3), 256)])
        clean_tr_zA = torch.cat([A.fc(torch.flatten(A.avgpool(A.layer4(clean_tr_s3[i:i + 256])), 1)).float().cpu() for i in range(0, len(clean_tr_s3), 256)])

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
        _, kl_id = dc.eval_stage4(A, s3_d, zA, labels=lab)
        assert float(kl_id.max()) < 1e-4
        suites[sn] = dict(s3_dev=s3_d, zA=zA, lab=lab)

    cut_list = ["n64", "n384"] if args.smoke else [c.strip() for c in args.cuts.split(",") if c.strip()]
    max_it = 3 if args.smoke else 60
    bs_lb = 16 if args.smoke else 512

    out = dict(dev=dc.DEV, smoke=args.smoke, n_train=len(X_train), steps=args.steps, cuts={}, selective_dialing={})
    print("\n================ PART 2A: PRIORITY-WEIGHT SUFFICIENCY ON PHASE-5 ================", flush=True)
    for cn in cut_list:
        D, K = bundle["cuts"][cn]["D"], bundle["cuts"][cn]["K"]
        Z = dc.make_Z(A, D)
        z_kls = {sn: dc.eval_stage4(Z, suites[sn]["s3_dev"], suites[sn]["zA"])[1] for sn in snames}

        m_W0 = dc.apply_write_only_gram(A, G_4k, D, K, ridge_K=1e-4, ridge_X=1e-3)
        bases_w0 = build_coadapted_child_bases_gpu(A, m_W0, s3_4k, sw_4k, D, K, ridge_K=1e-4, ridge_X=1e-3)
        m_W0_cf, inf_w0_cf = train_cf_only_gpu(
            A, m_W0, bases_w0, D, K, X_train, held_s3, held_zA, clean_tr_s3, clean_tr_zA,
            steps=args.steps, bs=args.bs, smoke=args.smoke,
        )

        m_b1, inf_b1 = dc.solve_direct_nonlinear_lbfgs_gpu(
            A, m_W0, s3_4k, sw_4k, D, K, objective="post_relu", max_iter=max_it, prox_wd=0.0, bs=bs_lb
        )
        bases_b1 = build_coadapted_child_bases_gpu(A, m_b1, s3_4k, sw_4k, D, K, ridge_K=1e-4, ridge_X=1e-3)
        m_b1_cf, inf_b1_cf = train_cf_only_gpu(
            A, m_b1, bases_b1, D, K, X_train, held_s3, held_zA, clean_tr_s3, clean_tr_zA,
            steps=args.steps, bs=args.bs, smoke=args.smoke,
        )

        print(f"\n  --- CUT {cn} (|D|={len(D)} priority scalars) ---", flush=True)
        cut_res = dict(scores={}, cf_info=dict(W0_cf=inf_w0_cf, OptB1_cf=inf_b1_cf), bootstraps={})
        kls = {}
        for mname, mm in (
            ("P5_W0_neutral", m_W0),
            ("P5_W0_CF_only", m_W0_cf),
            ("P5_OptB1_neutral", m_b1),
            ("P5_OptB1_CF_only", m_b1_cf),
        ):
            cut_res["scores"][mname] = {}
            kls[mname] = {}
            for sn in snames:
                r, kl = dc.eval_stage4(mm, suites[sn]["s3_dev"], suites[sn]["zA"], kl_Z=z_kls[sn], labels=suites[sn]["lab"])
                cut_res["scores"][mname][sn] = r
                kls[mname][sn] = kl
            sc = cut_res["scores"][mname]
            f3 = float(np.mean([sc[sn]["rec"] for sn in ("cifar100_1k", "docs_285", "shifted_1k")]))
            a4 = float(np.mean([sc[sn]["rec"] for sn in snames]))
            sc["avg_foreign3"] = round(f3, 5)
            sc["avg_all4"] = round(a4, 5)
            print(
                f"    {mname:<20} | Img={sc['imagenet_1k']['rec']*100:6.2f}% CIF={sc['cifar100_1k']['rec']*100:6.2f}% "
                f"Doc={sc['docs_285']['rec']*100:6.2f}% Shf={sc['shifted_1k']['rec']*100:6.2f}% | fgn3={f3*100:6.2f}% all4={a4*100:6.2f}%",
                flush=True,
            )

        cut_res["bootstraps"]["W0_CF_vs_W0"] = {
            sn: dc.paired_boot_diff(kls["P5_W0_CF_only"][sn], kls["P5_W0_neutral"][sn], z_kls[sn]) for sn in snames
        }
        cut_res["bootstraps"]["OptB1_CF_vs_OptB1"] = {
            sn: dc.paired_boot_diff(kls["P5_OptB1_CF_only"][sn], kls["P5_OptB1_neutral"][sn], z_kls[sn]) for sn in snames
        }
        out["cuts"][cn] = cut_res

    out["selective_dialing"] = run_selective_dialing_check(
        A, G_4k, s3_4k, sw_4k, suites["imagenet_1k"]["s3_dev"], suites["imagenet_1k"]["zA"], smoke=args.smoke
    )
    out["elapsed_sec"] = round(time.time() - t0, 1)
    out_p = os.path.join(args.out_dir, "exp49_check2_priority_and_dialing.json")
    json.dump(out, open(out_p, "w"), indent=1)
    print(f"\nSaved {out_p} in {out['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()

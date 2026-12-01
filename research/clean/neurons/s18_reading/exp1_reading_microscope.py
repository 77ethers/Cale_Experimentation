"""Session 18, Phase 1: The Dead-Space Reading Microscope.

Dissects the saved unconstrained Stage-4 checkpoints (`FreeAllS4_from_NetS1` on n192,
w50p_40, n384) across ALL 4 test suites (ImageNet 1k, CIFAR-100 1k, Mixed Docs 285,
Color-Shifted 1k) to test Shonu's Unified Dead-Space Reading Theory directly:

  1. 3-Way Dead-Space Activation Split (statistical + DIRECT CAUSAL forward pass):
       - M_open  = (aK_orig == 0) & (aK_tr > 0)  [strict dead-space openings]
       - M_stay  = (aK_orig > 0)  & (aK_tr > 0)  [already-open reshaping: up vs down]
       - M_close = (aK_orig > 0)  & (aK_tr == 0) [spillover closings]
     Tests whether dead-space openings concentrate on high write-only residual pixels
     and how much of the universal gain across all 4 suites comes from each piece!

  2. Parameter-Space Surgical Grafts (paired with trained writes AND with freshly
     re-solved closed-form co-adapted writes so there is zero mismatch penalty!):
       - bn1_only (bias-only threshold vs gain-only volume)
       - conv1_only
       - conv1_in_span_D (projection onto deleted siblings' incoming filters) vs conv1_orth_D
       - conv1_center_1x1 vs conv1_outer_ring

  3. Dead-Space Division & Single-Gradient Continuity Audit (interior 5x5 vs border ring):
       - Which surviving neurons move most, and do 37.5%, 50%, 75% collapse onto ONE
         smooth gradient vs local unclaimed dead space?
       - What determines WHICH deleted neuron d a surviving neuron k absorbs?
         Compares: (a) 1-hop conv1 cosine, (b) multi-hop universal co-firing & zero-photo
         circuit map, (c) pre-ReLU dead-space valve proximity E[z_k | a_d>0, a_k==0],
         (d) outgoing write compatibility cos(W2_k, W2_d), and (e) proximity x write match!

Output: research/clean/neurons/out/s18_reading/exp1_reading_microscope.json
"""
import copy
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

CLEAN = "/Users/shonusengupta/Cale_Experimentation/research/clean"
for p in ("neurons/s10", "neurons/s11", "neurons/s12", "neurons/s13", "neurons/s14",
          "neurons/s15", "neurons/s16", "neurons/s17", "neuron/coarse", "distill"):
    full = os.path.join(CLEAN, p)
    if full not in sys.path:
        sys.path.insert(0, full)

import s4_common as S4  # noqa: E402
import cut_config as CC  # noqa: E402
from exp1_pure_weight_spatial_3x3 import FastExactStage4Evaluator  # noqa: E402
from exp3b_fast_barb_autopsy import build_cached_4suites, load_graft  # noqa: E402
from train_s17_cluster import (  # noqa: E402
    apply_deleted_mask_,
    make_NetS1,
    make_Z,
    verify_deleted_zero,
)

S17_OUT = os.path.join(CLEAN, "neurons/out/s17")
CKPT_DIR = os.path.join(S17_OUT, "cluster/ckpts")
OUT_DIR = os.path.join(CLEAN, "neurons/out/s18_reading")
os.makedirs(OUT_DIR, exist_ok=True)


def spatial_flat_idx(mode="all"):
    mask = torch.ones((7, 7), dtype=torch.bool)
    if mode == "interior":
        mask[:] = False
        mask[1:6, 1:6] = True
    elif mode == "border":
        mask[1:6, 1:6] = False
    return torch.where(mask.reshape(-1))[0]


def pearson_1d(a, b):
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    a = a - a.mean()
    b = b - b.mean()
    den = math.sqrt(float((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / den) if den > 1e-12 else 0.0


@torch.no_grad()
def eval_custom_a40(ev, m_writes, a40_custom_list, sk_list, kl_Z, bs=250):
    """Run exact Stage-4 forward pass using custom block-0 post-ReLU activations a40_custom."""
    b0 = m_writes.layer4[0]
    b1 = m_writes.layer4[1]
    fc = m_writes.fc
    avgpool = m_writes.avgpool
    zs = []
    for a40, sk in zip(a40_custom_list, sk_list):
        h1 = F.relu(b0.bn2(b0.conv2(a40)) + sk)
        h2 = b1(h1)
        zs.append(fc(torch.flatten(avgpool(h2), 1)).float().cpu())
    z = torch.cat(zs)
    zA = ev.split_dict["zA"]
    kl = S4.kl_rows(zA, z).numpy().astype(np.float64)
    rec = float(1.0 - kl.mean() / max(kl_Z.mean(), 1e-12))
    return dict(rec=round(rec, 5), kl=round(float(kl.mean()), 6)), kl


@torch.no_grad()
def run_3way_causal_and_stats(A, m_tr, m_Wonly, suites, evs, z_kls, D, K, snames):
    """Test 1: Exact 3-way dead-space activation decomposition (statistical + direct causal)."""
    K_t = torch.as_tensor(K, dtype=torch.long)
    D_t = torch.as_tensor(D, dtype=torch.long)
    bA = A.layer4[0]
    bT = m_tr.layer4[0]
    bW = m_Wonly.layer4[0]

    # Build a writes-only model that holds m_tr's conv2/bn2/downsample (and keeps A's layer4.1/fc)
    # matching graft_W_plus_R when fed aK_tr, and graft_W_only when fed aK_orig!
    m_w_from_tr = copy.deepcopy(A).eval()
    sd_w = m_w_from_tr.state_dict()
    sd_t = m_tr.state_dict()
    for key in sd_w:
        if key.startswith(("layer4.0.conv2", "layer4.0.bn2", "layer4.0.downsample")):
            sd_w[key].copy_(sd_t[key])
    m_w_from_tr.load_state_dict(sd_w)
    apply_deleted_mask_(m_w_from_tr, D_t)

    # 1) Direct causal forward-pass ablations across all 4 suites
    causal_modes = (
        "orig_only",
        "open_only",
        "stay_only",
        "stay_up_only",
        "stay_down_only",
        "close_only",
        "open_plus_stay",
        "open_plus_close",
        "all_tr",
    )
    causal_scores = {cm: {} for cm in causal_modes}

    for sn in snames:
        s3 = evs[sn].s3_dev
        batches = {cm: [] for cm in causal_modes}
        sk_list = []
        for i in range(0, len(s3), 250):
            xb = s3[i:i + 250]
            sk_list.append(m_w_from_tr.layer4[0].downsample(xb))
            a_orig = F.relu(bA.bn1(bA.conv1(xb)))
            a_tr = F.relu(bT.bn1(bT.conv1(xb)))
            # Zero out D channels explicitly
            a_orig[:, D_t] = 0.0
            a_tr[:, D_t] = 0.0
            da = a_tr - a_orig

            m_open = (a_orig == 0) & (a_tr > 0)
            m_stay = (a_orig > 0) & (a_tr > 0)
            m_close = (a_orig > 0) & (a_tr == 0)
            m_stay_up = m_stay & (da > 0)
            m_stay_dn = m_stay & (da < 0)

            # Verify exact partition on nonzero da
            tot_sq = float(da.pow(2).sum())
            part_sq = float((da * m_open).pow(2).sum() + (da * m_stay).pow(2).sum() + (da * m_close).pow(2).sum())
            assert abs(tot_sq - part_sq) / max(tot_sq, 1e-12) < 1e-5, f"Partition err: {tot_sq} vs {part_sq}"

            batches["orig_only"].append(a_orig)
            batches["open_only"].append(a_orig + da * m_open)
            batches["stay_only"].append(a_orig + da * m_stay)
            batches["stay_up_only"].append(a_orig + da * m_stay_up)
            batches["stay_down_only"].append(a_orig + da * m_stay_dn)
            batches["close_only"].append(a_orig + da * m_close)
            batches["open_plus_stay"].append(a_orig + da * (m_open | m_stay))
            batches["open_plus_close"].append(a_orig + da * (m_open | m_close))
            batches["all_tr"].append(a_tr)

        for cm in causal_modes:
            sc, _ = eval_custom_a40(evs[sn], m_w_from_tr, batches[cm], sk_list, z_kls[sn], bs=250)
            causal_scores[cm][sn] = sc

    # 2) Statistical energy + dead-space residual alignment on ImageNet & CIFAR-100 (all / interior / border)
    stats = {}
    for dname in ("imagenet_1k", "cifar100_1k"):
        s3_d = suites[dname]["s3"][:500].float()
        stats[dname] = {}
        # Compute per-pixel write-only residual err_W(B, 7, 7) and deleted firing energy del_E(B, 7, 7)
        a_orig_l, a_tr_l, aD_l, errW_l, zK_l = [], [], [], [], []
        for i in range(0, len(s3_d), 100):
            xb = s3_d[i:i + 100]
            zA = bA.bn1(bA.conv1(xb))
            aA = F.relu(zA)
            aT = F.relu(bT.bn1(bT.conv1(xb)))
            # Teacher layer4.0 output vs NetS1 write-only output (pre-ReLU residual stream)
            yA = bA.bn2(bA.conv2(aA)) + bA.downsample(xb)
            aW = aA.clone()
            aW[:, D_t] = 0.0
            yW = bW.bn2(bW.conv2(aW)) + bW.downsample(xb)
            errW = (yA - yW).pow(2).sum(dim=1).sqrt()  # (B, 7, 7)
            a_orig_l.append(aA[:, K_t])
            a_tr_l.append(aT[:, K_t])
            aD_l.append(aA[:, D_t])
            errW_l.append(errW)
            zK_l.append(zA[:, K_t])
        aK_o = torch.cat(a_orig_l)  # (N, nK, 7, 7)
        aK_t = torch.cat(a_tr_l)
        aD_o = torch.cat(aD_l)
        errW_all = torch.cat(errW_l)  # (N, 7, 7)
        daK = aK_t - aK_o

        for sm in ("all", "interior", "border"):
            fidx = spatial_flat_idx(sm)
            ao = aK_o.flatten(2)[:, :, fidx]  # (N, nK, M)
            at = aK_t.flatten(2)[:, :, fidx]
            da = daK.flatten(2)[:, :, fidx]
            ad = aD_o.flatten(2)[:, :, fidx]
            ew = errW_all.flatten(1)[:, fidx]  # (N, M)

            m_open = (ao == 0) & (at > 0)
            m_stay = (ao > 0) & (at > 0)
            m_close = (ao > 0) & (at == 0)
            m_stay_up = m_stay & (da > 0)
            m_stay_dn = m_stay & (da < 0)

            tot = max(float(da.pow(2).sum()), 1e-12)
            e_open = float((da * m_open).pow(2).sum()) / tot
            e_stay = float((da * m_stay).pow(2).sum()) / tot
            e_stay_up = float((da * m_stay_up).pow(2).sum()) / tot
            e_stay_dn = float((da * m_stay_dn).pow(2).sum()) / tot
            e_close = float((da * m_close).pow(2).sum()) / tot

            # Per-pixel magnitude of each mode vs per-pixel write-only residual errW & deleted norm
            px_open = (da * m_open).pow(2).sum(dim=1).sqrt()  # (N, M)
            px_stay = (da * m_stay).pow(2).sum(dim=1).sqrt()
            px_close = (da * m_close).pow(2).sum(dim=1).sqrt()
            px_all = da.pow(2).sum(dim=1).sqrt()
            px_del = ad.pow(2).sum(dim=1).sqrt()

            # Check: on pixels where a neuron opens from 0 -> >0, is errW higher than when it stays 0?
            ew_exp = ew.unsqueeze(1).expand_as(ao)
            still_zero = (ao == 0) & (at == 0)
            mean_ew_open = float(ew_exp[m_open].mean()) if m_open.any() else 0.0
            mean_ew_still0 = float(ew_exp[still_zero].mean()) if still_zero.any() else 0.0
            mean_ew_stay = float(ew_exp[m_stay].mean()) if m_stay.any() else 0.0
            mean_ew_close = float(ew_exp[m_close].mean()) if m_close.any() else 0.0

            stats[dname][sm] = dict(
                energy_frac_open=round(e_open, 4),
                energy_frac_stay=round(e_stay, 4),
                energy_frac_stay_up=round(e_stay_up, 4),
                energy_frac_stay_down=round(e_stay_dn, 4),
                energy_frac_close=round(e_close, 4),
                cell_frac_open=round(float(m_open.float().mean()), 4),
                cell_frac_stay=round(float(m_stay.float().mean()), 4),
                cell_frac_close=round(float(m_close.float().mean()), 4),
                corr_px_open_vs_errW=round(pearson_1d(px_open.numpy(), ew.numpy()), 4),
                corr_px_stay_vs_errW=round(pearson_1d(px_stay.numpy(), ew.numpy()), 4),
                corr_px_close_vs_errW=round(pearson_1d(px_close.numpy(), ew.numpy()), 4),
                corr_px_all_vs_errW=round(pearson_1d(px_all.numpy(), ew.numpy()), 4),
                corr_px_open_vs_del=round(pearson_1d(px_open.numpy(), px_del.numpy()), 4),
                mean_errW_on_open=round(mean_ew_open, 4),
                mean_errW_on_still0=round(mean_ew_still0, 4),
                mean_errW_on_stay=round(mean_ew_stay, 4),
                mean_errW_on_close=round(mean_ew_close, 4),
                open_vs_still0_errW_ratio=round(mean_ew_open / max(mean_ew_still0, 1e-12), 4),
            )

    return dict(causal_scores=causal_scores, stats=stats)


@torch.no_grad()
def solve_coadapted_writes_from_s3(A, m_with_reads, s3_probe, aD_orig_probe, D, K, ridge_K=1e-2, ridge_X=5e-2):
    """Exact closed-form co-adapted write solve on any updated (conv1, bn1) reads!"""
    bM = m_with_reads.layer4[0]
    K_t = torch.as_tensor(K, dtype=torch.long)
    nK, nD = len(K), len(D)
    dim_feat = nK * 9 + 256 + 1
    G_FF = np.zeros((dim_feat, dim_feat), dtype=np.float64)
    G_FD = np.zeros((dim_feat, nD * 9), dtype=np.float64)
    n_cells = 0

    for i in range(0, len(s3_probe), 200):
        xb = s3_probe[i:i + 200].float()
        aK = F.relu(bM.bn1(bM.conv1(xb)))[:, K_t]  # (B, nK, 7, 7)
        aD = aD_orig_probe[i:i + 200].float()  # (B, nD, 7, 7)
        uK = F.unfold(aK, kernel_size=3, padding=1).permute(0, 2, 1).reshape(-1, nK * 9)
        uD = F.unfold(aD, kernel_size=3, padding=1).permute(0, 2, 1).reshape(-1, nD * 9)
        xd = xb[:, :, ::2, ::2].permute(0, 2, 3, 1).reshape(-1, 256)
        ones = torch.ones((uK.shape[0], 1), dtype=uK.dtype)
        Phi = torch.cat([uK, xd, ones], dim=1)
        n_cells += Phi.shape[0]
        G_FF += (Phi.T @ Phi).double().numpy()
        G_FD += (Phi.T @ uD).double().numpy()

    G_FF /= max(n_cells, 1)
    G_FD /= max(n_cells, 1)
    G_FF = 0.5 * (G_FF + G_FF.T)

    W2_D_flat = A.layer4[0].conv2.weight[:, D].detach().double().numpy().reshape(512, nD * 9)
    RHS = G_FD @ W2_D_flat.T

    L, G_reg = CC._factorize_gram(G_FF, nK, ridge_K=ridge_K, has_X=True, ridge_X=ridge_X, use_bias=True)
    sol = CC._solve_with_factor(L, G_reg, RHS)

    dW2_K = sol[:nK * 9].T.reshape(512, nK, 3, 3)
    s2, _ = S4.TB._bn_affine(A.layer4[0].bn2)
    s2_np = s2.detach().double().numpy()
    dSKIP = sol[nK * 9:nK * 9 + 256] * s2_np[None, :]
    d_bn2_bias = sol[-1] * s2_np

    bm = copy.deepcopy(m_with_reads).eval()
    # Reset writes to clean A then delete D before applying solved deltas
    for key in ("layer4.0.conv2.weight", "layer4.0.bn2.weight", "layer4.0.bn2.bias",
                "layer4.0.bn2.running_mean", "layer4.0.bn2.running_var",
                "layer4.0.downsample.0.weight", "layer4.0.downsample.1.weight",
                "layer4.0.downsample.1.bias", "layer4.0.downsample.1.running_mean",
                "layer4.0.downsample.1.running_var"):
        bm.state_dict()[key].copy_(A.state_dict()[key])
    apply_deleted_mask_(bm, torch.as_tensor(D, dtype=torch.long))
    bm.layer4[0].conv2.weight[:, K_t] += torch.as_tensor(dW2_K, dtype=bm.layer4[0].conv2.weight.dtype)
    bm.layer4[0].bn2.bias += torch.as_tensor(d_bn2_bias, dtype=bm.layer4[0].bn2.bias.dtype)
    bm = S4.add_skip_delta(bm, dSKIP)
    assert verify_deleted_zero(bm, D) == 0.0
    return bm


@torch.no_grad()
def run_parameter_grafts(A, m_tr, m_NetS1, props_real, evs, z_kls, D, K, snames):
    """Test 2: Parameter-space surgical decomposition of conv1 + bn1 changes."""
    K_t = torch.as_tensor(K, dtype=torch.long)
    D_t = torch.as_tensor(D, dtype=torch.long)

    W1_A = A.layer4[0].conv1.weight.detach().double()  # (512, 256, 3, 3)
    W1_T = m_tr.layer4[0].conv1.weight.detach().double()
    dW1_K = (W1_T[K_t] - W1_A[K_t]).reshape(len(K), -1)  # (nK, 2304)

    # Orthonormal basis for span(W1_A[D]) in R^2304
    W1_D = W1_A[D_t].reshape(len(D), -1)  # (nD, 2304)
    Q_D, _ = torch.linalg.qr(W1_D.T, mode="reduced")  # (2304, min(nD, 2304))
    proj_in_D = (dW1_K @ Q_D) @ Q_D.T
    proj_orth_D = dW1_K - proj_in_D

    # Compare against random subspace of same dim |D|
    rng = torch.Generator().manual_seed(1801)
    R_rand = torch.randn((2304, Q_D.shape[1]), generator=rng, dtype=torch.float64)
    Q_rand, _ = torch.linalg.qr(R_rand, mode="reduced")
    proj_rand = (dW1_K @ Q_rand) @ Q_rand.T

    tot_w_sq = max(float(dW1_K.pow(2).sum()), 1e-12)
    frac_in_D = float(proj_in_D.pow(2).sum()) / tot_w_sq
    frac_orth_D = float(proj_orth_D.pow(2).sum()) / tot_w_sq
    frac_rand_null = float(proj_rand.pow(2).sum()) / tot_w_sq

    # Spatial split: center tap (1,1) vs 8 outer taps
    dW1_K_4d = (W1_T[K_t] - W1_A[K_t])  # (nK, 256, 3, 3)
    dW1_ctr = torch.zeros_like(dW1_K_4d)
    dW1_ctr[:, :, 1, 1] = dW1_K_4d[:, :, 1, 1]
    dW1_ring = dW1_K_4d - dW1_ctr
    frac_ctr = float(dW1_ctr.pow(2).sum()) / tot_w_sq
    frac_ring = float(dW1_ring.pow(2).sum()) / tot_w_sq

    # BN1 affine parameter deltas (gain = weight / sqrt(var+eps), bias_eff = bias - gain*mean)
    gA, bA_eff = S4.TB._bn_affine(A.layer4[0].bn1)
    gT, bT_eff = S4.TB._bn_affine(m_tr.layer4[0].bn1)
    rel_dg = float((gT[K_t] - gA[K_t]).pow(2).sum().sqrt() / gA[K_t].pow(2).sum().sqrt())
    rel_db = float((bT_eff[K_t] - bA_eff[K_t]).pow(2).sum().sqrt() / bA_eff[K_t].pow(2).sum().sqrt())
    mean_db_shift = float((bT_eff[K_t] - bA_eff[K_t]).mean())
    frac_db_positive = float(((bT_eff[K_t] - bA_eff[K_t]) > 0).float().mean())
    rel_dw1 = float(dW1_K.pow(2).sum().sqrt() / W1_A[K_t].pow(2).sum().sqrt())

    param_geom = dict(
        rel_dW1_norm=round(rel_dw1, 4),
        rel_bn1_gain_delta=round(rel_dg, 4),
        rel_bn1_bias_delta=round(rel_db, 4),
        mean_bn1_bias_shift=round(mean_db_shift, 4),
        frac_bn1_bias_more_open=round(frac_db_positive, 4),
        conv1_energy_frac_in_span_D=round(frac_in_D, 4),
        conv1_energy_frac_orth_D=round(frac_orth_D, 4),
        conv1_energy_frac_random_same_dim=round(frac_rand_null, 4),
        span_D_enrichment_over_random=round(frac_in_D / max(frac_rand_null, 1e-12), 3),
        conv1_energy_frac_center_1x1=round(frac_ctr, 4),
        conv1_energy_frac_outer_ring=round(frac_ring, 4),
    )

    # Build read-variant models (starting from A's reads, applying each read piece)
    def make_read_model(mode):
        m = copy.deepcopy(A).eval()
        sd = m.state_dict()
        sd_t = m_tr.state_dict()
        if mode == "frozen_R":
            pass
        elif mode == "full_R":
            for k in sd:
                if k.startswith(("layer4.0.conv1.", "layer4.0.bn1.")):
                    sd[k].copy_(sd_t[k])
        elif mode == "bn1_only":
            for k in sd:
                if k.startswith("layer4.0.bn1."):
                    sd[k].copy_(sd_t[k])
        elif mode == "bn1_bias_only":
            sd["layer4.0.bn1.bias"].copy_(sd_t["layer4.0.bn1.bias"])
        elif mode == "bn1_gain_only":
            sd["layer4.0.bn1.weight"].copy_(sd_t["layer4.0.bn1.weight"])
        elif mode == "conv1_only":
            sd["layer4.0.conv1.weight"].copy_(sd_t["layer4.0.conv1.weight"])
        elif mode == "conv1_in_span_D":
            w = W1_A.clone()
            w[K_t] += proj_in_D.reshape(len(K), 256, 3, 3)
            sd["layer4.0.conv1.weight"].copy_(w.to(sd["layer4.0.conv1.weight"].dtype))
        elif mode == "conv1_orth_D":
            w = W1_A.clone()
            w[K_t] += proj_orth_D.reshape(len(K), 256, 3, 3)
            sd["layer4.0.conv1.weight"].copy_(w.to(sd["layer4.0.conv1.weight"].dtype))
        elif mode == "conv1_in_span_D_plus_bn1":
            w = W1_A.clone()
            w[K_t] += proj_in_D.reshape(len(K), 256, 3, 3)
            sd["layer4.0.conv1.weight"].copy_(w.to(sd["layer4.0.conv1.weight"].dtype))
            for k in sd:
                if k.startswith("layer4.0.bn1."):
                    sd[k].copy_(sd_t[k])
        elif mode == "conv1_orth_D_plus_bn1":
            w = W1_A.clone()
            w[K_t] += proj_orth_D.reshape(len(K), 256, 3, 3)
            sd["layer4.0.conv1.weight"].copy_(w.to(sd["layer4.0.conv1.weight"].dtype))
            for k in sd:
                if k.startswith("layer4.0.bn1."):
                    sd[k].copy_(sd_t[k])
        elif mode == "conv1_center_plus_bn1":
            w = W1_A.clone()
            w[K_t] += dW1_ctr
            sd["layer4.0.conv1.weight"].copy_(w.to(sd["layer4.0.conv1.weight"].dtype))
            for k in sd:
                if k.startswith("layer4.0.bn1."):
                    sd[k].copy_(sd_t[k])
        elif mode == "conv1_ring_plus_bn1":
            w = W1_A.clone()
            w[K_t] += dW1_ring
            sd["layer4.0.conv1.weight"].copy_(w.to(sd["layer4.0.conv1.weight"].dtype))
            for k in sd:
                if k.startswith("layer4.0.bn1."):
                    sd[k].copy_(sd_t[k])
        m.load_state_dict(sd)
        apply_deleted_mask_(m, D_t)
        return m

    modes = (
        "frozen_R",
        "bn1_only",
        "bn1_bias_only",
        "bn1_gain_only",
        "conv1_only",
        "conv1_in_span_D",
        "conv1_orth_D",
        "conv1_in_span_D_plus_bn1",
        "conv1_orth_D_plus_bn1",
        "conv1_center_plus_bn1",
        "conv1_ring_plus_bn1",
        "full_R",
    )

    # A) Paired with trained writes (layer4.0.conv2/bn2/downsample from m_tr)
    # B) Paired with FRESHLY RE-SOLVED closed-form co-adapted writes on real training s3! (Zero mismatch!)
    s3_real = props_real["s3"][:1000].float()
    aD_real = props_real["a40"][:1000, D_t].float()
    resolve_modes = {
        "frozen_R", "bn1_only", "bn1_bias_only", "conv1_only",
        "conv1_in_span_D_plus_bn1", "conv1_orth_D_plus_bn1",
        "conv1_center_plus_bn1", "conv1_ring_plus_bn1", "full_R",
    }

    with_trained_W = {}
    with_resolved_real_W = {}
    for mode in modes:
        mr = make_read_model(mode)
        # A: graft trained writes onto mr
        m_trW = load_graft(mr, m_tr.state_dict(), D, ("layer4.0.conv2", "layer4.0.bn2", "layer4.0.downsample"))
        with_trained_W[mode] = {}
        for sn in snames:
            r, _ = evs[sn].eval_model(m_trW, kl_Z=z_kls[sn], K=K)
            with_trained_W[mode][sn] = dict(rec=round(r["rec_all"], 5), kl=round(r["kl"], 6))

        # B: freshly solve closed-form co-adapted writes for mr!
        if mode in resolve_modes:
            m_resW = solve_coadapted_writes_from_s3(A, mr, s3_real, aD_real, D, K, ridge_K=1e-2, ridge_X=5e-2)
            with_resolved_real_W[mode] = {}
            for sn in snames:
                r, _ = evs[sn].eval_model(m_resW, kl_Z=z_kls[sn], K=K)
                with_resolved_real_W[mode][sn] = dict(rec=round(r["rec_all"], 5), kl=round(r["kl"], 6))

    return dict(
        param_geom=param_geom,
        with_trained_W=with_trained_W,
        with_resolved_real_W=with_resolved_real_W,
    )


@torch.no_grad()
def run_deadspace_assignment_audit(A, m_tr, m_NetS1, suites, G_real, G_cif, G_atpg, D, K):
    """Test 3: Who moves, toward whom, and what divides dead space (1-hop vs circuit vs write match)?"""
    K_t = torch.as_tensor(K, dtype=torch.long)
    D_t = torch.as_tensor(D, dtype=torch.long)
    bA, bT = A.layer4[0], m_tr.layer4[0]

    # 1-hop conv1 cosines & outgoing conv2 write cosines
    W1 = A.layer4[0].conv1.weight.detach().double().reshape(512, -1)
    W1_n = W1 / W1.norm(dim=1, keepdim=True).clamp_min(1e-12)
    W1_T = m_tr.layer4[0].conv1.weight.detach().double().reshape(512, -1)
    dW1_K = W1_T[K_t] - W1[K_t]  # (nK, 2304)
    dW1_K_n = dW1_K / dW1_K.norm(dim=1, keepdim=True).clamp_min(1e-12)
    dW1_rel = (dW1_K.norm(dim=1) / W1[K_t].norm(dim=1).clamp_min(1e-12)).numpy()

    cos_1hop_KD = (W1_n[K_t] @ W1_n[D_t].T).numpy()  # (nK, nD)
    cos_shift_to_D = (dW1_K_n @ W1_n[D_t].T).numpy()  # (nK, nD): does k's filter tilt toward d's filter?

    W2 = A.layer4[0].conv2.weight.detach().double().permute(1, 0, 2, 3).reshape(512, -1)  # (512_in, 512*9)
    W2_n = W2 / W2.norm(dim=1, keepdim=True).clamp_min(1e-12)
    cos_write_KD = (W2_n[K_t] @ W2_n[D_t].T).numpy()  # (nK, nD)

    # Center-tap correlation matrices from G_real, G_cif, G_atpg
    def center_corr(G):
        idx_c = np.arange(512) * 9 + 4  # center tap
        M = G[np.ix_(idx_c, idx_c)].astype(np.float64)
        mu = G[idx_c, -1].astype(np.float64)
        C = M - np.outer(mu, mu)
        sd = np.sqrt(np.maximum(np.diag(C), 1e-12))
        return C / np.outer(sd, sd)

    R_real = center_corr(G_real)[np.ix_(K, D)]
    R_cif = center_corr(G_cif)[np.ix_(K, D)]
    R_univ = 0.5 * (R_real + R_cif)
    R_atpg = center_corr(G_atpg)[np.ix_(K, D)] if G_atpg is not None else None

    # Per-kept-neuron write-only load from NetS1
    dW2_net = (m_NetS1.layer4[0].conv2.weight[:, K_t] - A.layer4[0].conv2.weight[:, K_t]).detach().double()
    write_load_K = dW2_net.pow(2).sum(dim=(0, 2, 3)).sqrt().numpy()

    # Empirical activation shift toward deleted d + pre-ReLU dead-space proximity on interior 5x5!
    out_ds = {}
    for dname in ("imagenet_1k", "cifar100_1k"):
        s3_d = suites[dname]["s3"][:400].float()
        fidx = spatial_flat_idx("interior")
        aK_o_l, aK_t_l, aD_o_l, zK_o_l = [], [], [], []
        for i in range(0, len(s3_d), 100):
            xb = s3_d[i:i + 100]
            zA = bA.bn1(bA.conv1(xb)).flatten(2)[:, :, fidx]
            aA = F.relu(zA)
            aT = F.relu(bT.bn1(bT.conv1(xb))).flatten(2)[:, :, fidx]
            aK_o_l.append(aA[:, K_t].permute(0, 2, 1).reshape(-1, len(K)))
            aK_t_l.append(aT[:, K_t].permute(0, 2, 1).reshape(-1, len(K)))
            aD_o_l.append(aA[:, D_t].permute(0, 2, 1).reshape(-1, len(D)))
            zK_o_l.append(zA[:, K_t].permute(0, 2, 1).reshape(-1, len(K)))

        P = torch.cat(aK_o_l).double()  # (M, nK)
        Q = torch.cat(aK_t_l).double()
        R = torch.cat(aD_o_l).double()
        Z = torch.cat(zK_o_l).double()
        dQ = Q - P
        dQ_open = dQ * ((P == 0) & (Q > 0)).double()

        # Correlation gain: corr(Q_k, R_d) - corr(P_k, R_d), and dead-space opening correlation corr(dQ_open_k, R_d)
        def corr_mat(X, Y):
            Xc = X - X.mean(0, keepdim=True)
            Yc = Y - Y.mean(0, keepdim=True)
            Xn = Xc / Xc.norm(dim=0, keepdim=True).clamp_min(1e-12)
            Yn = Yc / Yc.norm(dim=0, keepdim=True).clamp_min(1e-12)
            return (Xn.T @ Yn).numpy()

        cPR = corr_mat(P, R)
        cQR = corr_mat(Q, R)
        delta_c = cQR - cPR  # (nK, nD): actual activation takeover/widening of k toward d!
        c_open_R = corr_mat(dQ_open, R)  # (nK, nD): does k's NEW opening fire when d fires?!

        # Dead-space valve proximity: E[z_k * (P_k == 0) * R_d] / E[(P_k == 0) * R_d]
        # Normalized: closer to 0 (less negative) means k's valve sits RIGHT on the edge of d's dead space!
        closed_mask = (P == 0).double()
        # Standardize z_k per channel so thresholds are comparable
        z_sd = Z.std(dim=0, keepdim=True).clamp_min(1e-6)
        Z_norm = Z / z_sd
        num_prox = ((Z_norm * closed_mask).T @ R).numpy()
        den_prox = (closed_mask.T @ R).numpy() + 1e-6
        # Valve closeness inside d's dead space (higher = closer to opening, near 0 instead of deeply negative)
        valve_prox_KD = num_prox / den_prox

        # Also per-deleted-neuron write-only R^2 (unexplained residual = 1 - R^2)
        # Fast ridge regression of R onto P
        PP = (P.T @ P).numpy()
        PR = (P.T @ R).numpy()
        reg = 1e-2 * (np.trace(PP) / len(K))
        B_PR = np.linalg.solve(PP + reg * np.eye(len(K)), PR)
        R_hat = P.numpy() @ B_PR
        res_D = 1.0 - (np.sum((R.numpy() - R_hat) ** 2, axis=0) / np.maximum(np.sum(R.numpy() ** 2, axis=0), 1e-12))
        unexplained_D = np.clip(1.0 - res_D, 0.0, 1.0)  # fraction of d's energy NOT covered by P!

        # Predictors of WHICH (k, d) pairs experience filter tilt (cos_shift_to_D) & opening (c_open_R) & takeover (delta_c)
        prod_univ_write = R_univ * cos_write_KD
        prod_prox_write = np.maximum(valve_prox_KD + 2.0, 0.0) * cos_write_KD
        prod_1hop_write = cos_1hop_KD * cos_write_KD
        prod_univ_write_unexp = R_univ * cos_write_KD * unexplained_D[None, :]

        pair_preds = {}
        for tname, target in (("filter_tilt_cos", cos_shift_to_D), ("deadspace_open_corr", c_open_R), ("corr_gain_delta", delta_c)):
            pair_preds[tname] = dict(
                vs_1hop_conv1_cos=round(pearson_1d(target, cos_1hop_KD), 4),
                vs_write_cos=round(pearson_1d(target, cos_write_KD), 4),
                vs_univ_cofire=round(pearson_1d(target, R_univ), 4),
                vs_atpg_cofire=round(pearson_1d(target, R_atpg), 4) if R_atpg is not None else None,
                vs_valve_deadspace_prox=round(pearson_1d(target, valve_prox_KD), 4),
                vs_1hop_x_write=round(pearson_1d(target, prod_1hop_write), 4),
                vs_univ_x_write=round(pearson_1d(target, prod_univ_write), 4),
                vs_prox_x_write=round(pearson_1d(target, prod_prox_write), 4),
                vs_univ_x_write_x_unexplained=round(pearson_1d(target, prod_univ_write_unexp), 4),
            )

        # Twin vs Rival vs Orphan breakdown: for each k, compare shift toward top-5 twins vs top-5 rivals!
        top_twin_idx = np.argsort(-R_univ, axis=1)[:, :5]
        top_rival_idx = np.argsort(R_univ, axis=1)[:, :5]
        rows = np.arange(len(K))[:, None]
        twin_vs_rival = dict(
            mean_filter_tilt_toward_top5_twins=round(float(cos_shift_to_D[rows, top_twin_idx].mean()), 4),
            mean_filter_tilt_toward_top5_rivals=round(float(cos_shift_to_D[rows, top_rival_idx].mean()), 4),
            mean_open_corr_with_top5_twins=round(float(c_open_R[rows, top_twin_idx].mean()), 4),
            mean_open_corr_with_top5_rivals=round(float(c_open_R[rows, top_rival_idx].mean()), 4),
            mean_delta_corr_with_top5_twins=round(float(delta_c[rows, top_twin_idx].mean()), 4),
            mean_delta_corr_with_top5_rivals=round(float(delta_c[rows, top_rival_idx].mean()), 4),
        )

        # Per-kept-neuron movement predictors (continuity curve check!)
        act_drift_K = (dQ.pow(2).sum(dim=0).sqrt() / P.pow(2).sum(dim=0).sqrt().clamp_min(1e-12)).numpy()
        # Local dead-space exposure of neuron k = sum of unexplained_D weighted by positive co-firing with k
        local_ds_exposure = (np.maximum(R_univ, 0.0) @ unexplained_D)
        local_write_compat_ds = (np.maximum(R_univ * cos_write_KD, 0.0) @ unexplained_D)
        per_k_preds = dict(
            median_dW1_rel=round(float(np.median(dW1_rel)), 4),
            median_act_drift_int=round(float(np.median(act_drift_K)), 4),
            mean_unexplained_D=round(float(unexplained_D.mean()), 4),
            corr_dW1_vs_write_load=round(pearson_1d(dW1_rel, write_load_K), 4),
            corr_dW1_vs_local_ds=round(pearson_1d(dW1_rel, local_ds_exposure), 4),
            corr_dW1_vs_compat_ds=round(pearson_1d(dW1_rel, local_write_compat_ds), 4),
            corr_drift_vs_write_load=round(pearson_1d(act_drift_K, write_load_K), 4),
            corr_drift_vs_local_ds=round(pearson_1d(act_drift_K, local_ds_exposure), 4),
            corr_drift_vs_compat_ds=round(pearson_1d(act_drift_K, local_write_compat_ds), 4),
            mean_local_ds_exposure=round(float(local_ds_exposure.mean()), 4),
        )

        out_ds[dname] = dict(
            pair_predictors=pair_preds,
            twin_vs_rival=twin_vs_rival,
            per_kept_neuron=per_k_preds,
        )

    return out_ds


def main():
    t0 = time.time()
    torch.set_grad_enabled(False)

    print("=== Session 18, Phase 1: Dead-Space Reading Microscope ===", flush=True)
    A = S4.load_A().eval()
    bundle = torch.load(os.path.join(S17_OUT, "s17_bundle.pt"), map_location="cpu", weights_only=False)
    props = torch.load(os.path.join(CLEAN, "neurons/out/s15/cache_prop.pt"), map_location="cpu", weights_only=False)
    G_real = CC.build_master_gram(props["real"]["a40"], props["real"]["s3"])
    G_cif = torch.load(os.path.join(S17_OUT, "G_cifar.pt"), map_location="cpu", weights_only=False)["G_master"]

    p_atpg = os.path.join(CLEAN, "neurons/out/wiring/best_wiring_master_gram.pt")
    G_atpg = None
    if os.path.exists(p_atpg):
        atpg_obj = torch.load(p_atpg, map_location="cpu", weights_only=False)
        G_atpg = atpg_obj["G_master"] if isinstance(atpg_obj, dict) else atpg_obj
        if isinstance(G_atpg, torch.Tensor):
            G_atpg = G_atpg.double().numpy()
        print(f"Loaded read-only circuit map {p_atpg} ({G_atpg.shape})", flush=True)

    suites_cache_p = os.path.join(OUT_DIR, "suites_4_cache.pt")
    if os.path.exists(suites_cache_p):
        suites = torch.load(suites_cache_p, map_location="cpu", weights_only=False)
        evs = {}
        for sn, sd in suites.items():
            ev = FastExactStage4Evaluator(A, sd, dev="cpu")
            assert ev.identity_max_kl < 1e-4
            evs[sn] = ev
        print(f"Loaded cached 4 suites + verified identity < 1e-4 in {time.time() - t0:.1f}s", flush=True)
    else:
        suites, evs = build_cached_4suites(A, bundle)
        torch.save(suites, suites_cache_p)
        print(f"Built & saved 4-suite cache + verified identity < 1e-4 in {time.time() - t0:.1f}s", flush=True)
    snames = ("imagenet_1k", "cifar100_1k", "docs_285", "shifted_1k")

    results = dict(cuts={}, elapsed_sec=0.0)

    for cn in ("n192", "w50p_40", "n384"):
        tc = time.time()
        p_tr = os.path.join(CKPT_DIR, f"{cn}_FreeAllS4_from_NetS1.pt")
        cpack = bundle["cuts"][cn]
        D, K = cpack["D"], cpack["K"]
        Z = make_Z(A, D)
        m_NetS1 = make_NetS1(A, cpack)
        sd_tr = torch.load(p_tr, map_location="cpu", weights_only=False)
        m_tr = load_graft(A, sd_tr, D, ("layer4.", "fc."))

        z_kls = {}
        for sn in snames:
            _, kl_z = evs[sn].eval_model(Z, K=K)
            z_kls[sn] = kl_z

        print(f"\n--- CUT {cn} (deleted={len(D)}/512 = {len(D)/512*100:.1f}%) ---", flush=True)
        t1 = run_3way_causal_and_stats(A, m_tr, m_NetS1, suites, evs, z_kls, D, K, snames)
        print(f"  [Test 1 done in {time.time() - tc:.1f}s]", flush=True)
        t2 = run_parameter_grafts(A, m_tr, m_NetS1, props["real"], evs, z_kls, D, K, snames)
        print(f"  [Test 2 done in {time.time() - tc:.1f}s]", flush=True)
        t3 = run_deadspace_assignment_audit(A, m_tr, m_NetS1, suites, G_real, G_cif, G_atpg, D, K)
        print(f"  [Test 3 done in {time.time() - tc:.1f}s]", flush=True)

        results["cuts"][cn] = dict(
            n_deleted=len(D),
            frac_deleted=round(len(D) / 512.0, 4),
            test1_3way_deadspace=t1,
            test2_param_grafts=t2,
            test3_assignment_audit=t3,
            cut_sec=round(time.time() - tc, 1),
        )

        # Print crisp summary
        cs = t1["causal_scores"]
        print("  [Test 1: 3-Way Causal Split on Trained Writes]", flush=True)
        for m in ("orig_only", "open_only", "stay_only", "stay_up_only", "stay_down_only",
                  "close_only", "open_plus_stay", "open_plus_close", "all_tr"):
            sc = cs[m]
            print(f"    {m:<17} | Img={sc['imagenet_1k']['rec']*100:6.2f}% | CIF={sc['cifar100_1k']['rec']*100:6.2f}% | Doc={sc['docs_285']['rec']*100:6.2f}% | Shf={sc['shifted_1k']['rec']*100:6.2f}%", flush=True)
        st_in = t1["stats"]["imagenet_1k"]["interior"]
        st_cf = t1["stats"]["cifar100_1k"]["interior"]
        print(f"    Interior energy: Img(open={st_in['energy_frac_open']*100:.1f}%, stay={st_in['energy_frac_stay']*100:.1f}% [up={st_in['energy_frac_stay_up']*100:.1f}%, dn={st_in['energy_frac_stay_down']*100:.1f}%], close={st_in['energy_frac_close']*100:.1f}%) | errW ratio open/still0={st_in['open_vs_still0_errW_ratio']}x (CIF {st_cf['open_vs_still0_errW_ratio']}x)", flush=True)

        pg = t2["param_geom"]
        print(f"  [Test 2: Param Geometry] dW1={pg['rel_dW1_norm']*100:.1f}%, span(W_D)={pg['conv1_energy_frac_in_span_D']*100:.1f}% ({pg['span_D_enrichment_over_random']}x vs rand), ctr={pg['conv1_energy_frac_center_1x1']*100:.1f}%, bn1_more_open={pg['frac_bn1_bias_more_open']*100:.1f}%", flush=True)
        print("  [Test 2: Re-Solved Co-Adapted Writes (Zero Mismatch!)]", flush=True)
        rw = t2["with_resolved_real_W"]
        for m in ("frozen_R", "bn1_only", "bn1_bias_only", "bn1_gain_only", "conv1_only",
                  "conv1_in_span_D_plus_bn1", "conv1_orth_D_plus_bn1", "conv1_center_plus_bn1", "conv1_ring_plus_bn1", "full_R"):
            if m not in rw:
                continue
            sc = rw[m]
            print(f"    {m:<24} | Img={sc['imagenet_1k']['rec']*100:6.2f}% | CIF={sc['cifar100_1k']['rec']*100:6.2f}% | Doc={sc['docs_285']['rec']*100:6.2f}% | Shf={sc['shifted_1k']['rec']*100:6.2f}%", flush=True)

        pp = t3["imagenet_1k"]["pair_predictors"]
        trv = t3["imagenet_1k"]["twin_vs_rival"]
        pk = t3["imagenet_1k"]["per_kept_neuron"]
        print(f"  [Test 3: Assignment (ImgNet Interior)] filter_tilt vs 1hop={pp['filter_tilt_cos']['vs_1hop_conv1_cos']}, write={pp['filter_tilt_cos']['vs_write_cos']}, univ={pp['filter_tilt_cos']['vs_univ_cofire']}, univ*write={pp['filter_tilt_cos']['vs_univ_x_write']} | open_corr vs univ*write={pp['deadspace_open_corr']['vs_univ_x_write']}, prox*write={pp['deadspace_open_corr']['vs_prox_x_write']}", flush=True)
        print(f"    Twins vs Rivals: open_corr twins={trv['mean_open_corr_with_top5_twins']}, rivals={trv['mean_open_corr_with_top5_rivals']} | per-k dW1 vs write_load={pk['corr_dW1_vs_write_load']}, local_ds={pk['corr_dW1_vs_local_ds']}, compat_ds={pk['corr_dW1_vs_compat_ds']}", flush=True)

    results["elapsed_sec"] = round(time.time() - t0, 1)
    out_path = os.path.join(OUT_DIR, "exp1_reading_microscope.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=1)
    print(f"\nSaved {out_path} in {results['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()

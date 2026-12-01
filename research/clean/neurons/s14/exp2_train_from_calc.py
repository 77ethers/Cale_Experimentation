"""Experiment 2 (Session 14 — Milestone 1): Fast Apples-to-Apples Training From TwinRival vs. From Z
on Stage-4 layer4.0 single-layer cuts (n11, n192, w50p_40, n384).

Strict Milestone-1 scope: ONLY layer4.0 direct children deleted; zero multi-layer cuts.
Exact same editable tensors across all regimes: layer4.0.conv2[:, K] + layer4.0.bn2 + layer4.0.downsample[0].

Compares:
  1. tilt_only_from_TR: freeze TwinRival's structural directions, train ONLY |D| child scalars (+ bn2).
  2. tilt_only_from_C:  freeze real-data C's structural directions, train ONLY |D| child scalars (+ bn2).
  3. free_from_TR:      unconstrained conv2[:, K] + bn2 + downsample starting from TwinRival.
  4. free_from_Z:       identical unconstrained training starting from Z (unrepaired cut).
  5. free_from_C:       identical unconstrained training starting from real-data C (on n192, n384).

Logs trajectories at steps (0, 2, 5, 10, 20, 40, 80, 160) including:
  - train / held / test KL and recovery,
  - cosine similarity of conv2[:, K] delta to TwinRival, real-data C, and saved 4000-step oc_ladder W,
  - endpoint-to-endpoint cosine between free_from_TR and free_from_Z (basin-convergence check).

Outputs: research/clean/neurons/out/s14/exp2_train_from_calc.json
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
for p in ("neurons/s10", "neurons/s11", "neurons/s12", "neurons/s13", "neurons/s14"):
    sys.path.insert(0, os.path.join(CLEAN, p))

import s4_common as S4  # noqa: E402
from exp1_pure_weight_twin_rival import (  # noqa: E402
    build_matched_stage3_layer40_stats,
    build_twin_rival_model,
)
from exp1_dissect_trained_vs_calc import (  # noqa: E402
    compute_empirical_stage4_moments,
    flat_cos,
    load_oc_model,
    solve_sibling_fold,
)

OUT_DIR = os.path.join(CLEAN, "neurons/out/s14")
os.makedirs(OUT_DIR, exist_ok=True)
DEV = "cpu"


@torch.no_grad()
def precompute_l40_write_cache(A, s3_split, K, bs=250):
    """Precompute frozen block-0 inputs for exact fast training of layer4.0 conv2[:, K] + bn2 + downsample.

    Because layer4.0.conv1/bn1 are frozen and deleted channels D are zeroed:
      pre_bn2 = conv2_A_K_out + conv2d(a40_K, dW2_K, padding=1)
      r = bn2_eval(pre_bn2)
      sk = sk_A + einsum("bphw,po->bohw", s3d, dSKIP)
      h1 = relu(r + sk)
    """
    b0 = A.layer4[0].eval()
    W2_K = b0.conv2.weight[:, K].detach()
    aK_list, conv2_base_list, skA_list, s3d_list = [], [], [], []
    for i in range(0, len(s3_split), bs):
        xb = s3_split[i:i + bs].float()
        aK = F.relu(b0.bn1(b0.conv1(xb)))[:, K]
        c_base = F.conv2d(aK, W2_K, padding=1)
        sk_a = b0.downsample(xb)
        aK_list.append(aK.half())
        conv2_base_list.append(c_base.half())
        skA_list.append(sk_a.half())
        s3d_list.append(xb[:, :, ::2, ::2].half())
    return dict(
        aK=torch.cat(aK_list),
        c_base=torch.cat(conv2_base_list),
        skA=torch.cat(skA_list),
        s3d=torch.cat(s3d_list),
    )


def apply_bn2_eval(x, w, b, rm, rv, eps):
    inv_std = torch.rsqrt(rv + eps)
    return (x - rm[None, :, None, None]) * (w * inv_std)[None, :, None, None] + b[None, :, None, None]


def fast_stage4_forward(b1, pool, fc, pre, idx_slice, dW2_K, dSKIP, bn2_w, bn2_b, bn2_rm, bn2_rv, bn2_eps):
    aK = pre["aK"][idx_slice].float()
    c_base = pre["c_base"][idx_slice].float()
    skA = pre["skA"][idx_slice].float()
    s3d = pre["s3d"][idx_slice].float()
    pre_bn2 = c_base + F.conv2d(aK, dW2_K, padding=1)
    r = apply_bn2_eval(pre_bn2, bn2_w, bn2_b, bn2_rm, bn2_rv, bn2_eps)
    sk = skA + torch.einsum("bphw,po->bohw", s3d, dSKIP)
    h1 = F.relu(r + sk)
    h2 = b1(h1)
    return fc(torch.flatten(pool(h2), 1))


def train_stage4_writes(
    A, W, D, K, pre_tr, zA_tr, pre_he, zA_he, pre_te, zA_te, lab_te, kl_Z_te,
    mode, init_dW2_K, init_dSKIP, init_bn2_w, init_bn2_b,
    basis_BK=None, basis_BP=None,
    refs=None, steps=120, bs=32, lr=3e-4, lr_skip=1e-3, lr_bn=3e-4,
    log_steps=(0, 2, 5, 10, 20, 40, 80, 120), seed=0,
):
    """Fast exact training of layer4.0 writes with frozen conv1/bn1/layer4.1/fc.

    Modes:
      - 'free': optimize full dW2_K (512, |K|, 3, 3) + dSKIP (256, 512) + bn2_w + bn2_b
      - 'tilt_only': freeze structural basis (basis_BK, basis_BP), optimize ONLY |D| child scalars s_d
      - 'tilt_plus_bn2': |D| child scalars s_d + bn2_w + bn2_b
    """
    b0 = A.layer4[0]
    b1 = copy.deepcopy(A.layer4[1]).eval()
    pool = A.avgpool
    fc = copy.deepcopy(A.fc).eval()
    for p in list(b1.parameters()) + list(fc.parameters()):
        p.requires_grad_(False)

    bn2_rm = b0.bn2.running_mean.detach().float()
    bn2_rv = b0.bn2.running_var.detach().float()
    bn2_eps = float(b0.bn2.eps)
    W2_D = b0.conv2.weight[:, D].detach().float()       # (512, |D|, 3, 3)
    W40_D = torch.as_tensor(W["W40_sum"][D], dtype=torch.float32)  # (|D|, 512)

    if mode == "free":
        p_dW2 = torch.as_tensor(init_dW2_K, dtype=torch.float32).clone().requires_grad_(True)
        p_dSKIP = torch.as_tensor(init_dSKIP, dtype=torch.float32).clone().requires_grad_(True)
        p_bnw = torch.as_tensor(init_bn2_w, dtype=torch.float32).clone().requires_grad_(True)
        p_bnb = torch.as_tensor(init_bn2_b, dtype=torch.float32).clone().requires_grad_(True)
        params = [
            dict(params=[p_dW2], lr=lr),
            dict(params=[p_dSKIP], lr=lr_skip),
            dict(params=[p_bnw, p_bnb], lr=lr_bn),
        ]
    elif mode in ("tilt_only", "tilt_plus_bn2"):
        BK_t = torch.as_tensor(basis_BK, dtype=torch.float32)  # (|K|, |D|)
        BP_t = torch.as_tensor(basis_BP, dtype=torch.float32)  # (256, |D|)
        p_s = torch.ones(len(D), dtype=torch.float32, requires_grad=True)
        p_bnw = torch.as_tensor(init_bn2_w, dtype=torch.float32).clone().requires_grad_(mode == "tilt_plus_bn2")
        p_bnb = torch.as_tensor(init_bn2_b, dtype=torch.float32).clone().requires_grad_(mode == "tilt_plus_bn2")
        params = [dict(params=[p_s], lr=lr)]
        if mode == "tilt_plus_bn2":
            params.append(dict(params=[p_bnw, p_bnb], lr=lr_bn))
    else:
        raise ValueError(mode)

    opt = torch.optim.AdamW(params, weight_decay=0.0)
    g = torch.Generator().manual_seed(seed)

    def current_tensors():
        if mode == "free":
            return p_dW2, p_dSKIP, p_bnw, p_bnb
        # basis_BK: (|K|, |D|), p_s: (|D|,) -> beta_dk: (|D|, |K|)
        beta_dk = (BK_t * p_s[None, :]).T
        dW2 = torch.einsum("dk,odhw->okhw", beta_dk, W2_D)
        dsk = (BP_t * p_s[None, :]) @ W40_D
        return dW2, dsk, p_bnw, p_bnb

    tr_eval_idx = torch.arange(min(200, len(zA_tr)))
    he_eval_n = min(300, len(zA_he))
    te_eval_n = len(zA_te)

    @torch.no_grad()
    def eval_split(pre, zA, n_use, dW2, dsk, bnw, bnb):
        zs = []
        for i in range(0, n_use, 250):
            sl = slice(i, min(i + 250, n_use))
            zs.append(fast_stage4_forward(b1, pool, fc, pre, sl, dW2, dsk, bnw, bnb, bn2_rm, bn2_rv, bn2_eps))
        z = torch.cat(zs)
        kl = S4.kl_rows(zA[:n_use], z).numpy().astype(np.float64)
        return kl, z

    @torch.no_grad()
    def snapshot(step, eval_full_test=False):
        dW2, dsk, bnw, bnb = current_tensors()
        kl_tr, _ = eval_split(pre_tr, zA_tr, len(tr_eval_idx), dW2, dsk, bnw, bnb)
        kl_he, _ = eval_split(pre_he, zA_he, he_eval_n, dW2, dsk, bnw, bnb)
        dW2_np = dW2.detach().numpy()
        dsk_np = dsk.detach().numpy()
        row = dict(
            step=int(step),
            kl_train=round(float(kl_tr.mean()), 5),
            kl_held=round(float(kl_he.mean()), 5),
            dW2_norm=round(float(np.linalg.norm(dW2_np)), 4),
            dSKIP_norm=round(float(np.linalg.norm(dsk_np)), 4),
        )
        kl_te = None
        if eval_full_test:
            kl_te, z_te = eval_split(pre_te, zA_te, te_eval_n, dW2, dsk, bnw, bnb)
            row["kl_test"] = round(float(kl_te.mean()), 5)
            row["rec_test"] = round(float(1.0 - kl_te.mean() / max(kl_Z_te.mean(), 1e-12)), 5)
            row["top1_test"] = round(float((z_te.argmax(1).numpy() == lab_te).mean()), 4)
        if refs:
            for rname, rmat in refs.items():
                if rmat is not None:
                    row[f"cos_conv2_{rname}"] = round(flat_cos(dW2_np, rmat), 4)
        return row, kl_te, (dW2_np.copy(), dsk_np.copy(), bnw.detach().numpy().copy(), bnb.detach().numpy().copy())

    log_set = set(log_steps)
    full_test_steps = {0, steps}
    traj = []
    best_he_kl = 1e9
    best_pack = None
    best_step = 0

    if 0 in log_set:
        row0, _, pack0 = snapshot(0, eval_full_test=True)
        traj.append(row0)
        best_he_kl, best_pack, best_step = row0["kl_held"], pack0, 0

    base_lrs = [gr["lr"] for gr in opt.param_groups]
    warm = max(2, steps // 10)
    for step in range(1, steps + 1):
        if step <= warm:
            f_lr = step / warm
        else:
            f_lr = 0.5 * (1.0 + math.cos(math.pi * (step - warm) / max(steps - warm, 1)))
        for gr, blr in zip(opt.param_groups, base_lrs):
            gr["lr"] = blr * max(f_lr, 0.05)

        idx = torch.randint(0, len(zA_tr), (bs,), generator=g)
        dW2, dsk, bnw, bnb = current_tensors()
        zm = fast_stage4_forward(b1, pool, fc, pre_tr, idx, dW2, dsk, bnw, bnb, bn2_rm, bn2_rv, bn2_eps)
        loss = S4.kl_rows(zA_tr[idx].float(), zm).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

        if step in log_set:
            row, _, pack = snapshot(step, eval_full_test=(step in full_test_steps))
            traj.append(row)
            if row["kl_held"] < best_he_kl:
                best_he_kl, best_pack, best_step = row["kl_held"], pack, step

    # Evaluate exact test KL on best-held checkpoint
    with torch.no_grad():
        bw2, bsk, bnw, bnb = best_pack
        best_kl_te, z_best = eval_split(
            pre_te, zA_te, te_eval_n,
            torch.as_tensor(bw2), torch.as_tensor(bsk),
            torch.as_tensor(bnw), torch.as_tensor(bnb),
        )
    return dict(
        traj=traj,
        best_step=best_step,
        best_held_kl=best_he_kl,
        best_test_rec=round(float(1.0 - best_kl_te.mean() / max(kl_Z_te.mean(), 1e-12)), 5),
        best_test_kl=round(float(best_kl_te.mean()), 5),
        best_top1=round(float((z_best.argmax(1).numpy() == lab_te).mean()), 4),
        final_row=traj[-1],
    ), best_kl_te, best_pack


def main():
    t0 = time.time()
    torch.set_grad_enabled(True)
    A = S4.load_A()
    W = S4.extract_stage4_weights(A)
    cache = S4.load_or_build_cache()
    cuts = S4.get_cuts()

    with torch.no_grad():
        st_wt = build_matched_stage3_layer40_stats(A, W)
        emp_real = compute_empirical_stage4_moments(A, cache["train"]["s3"])

    # ---- Sanity check: fast_stage4_forward equivalence vs full S4.forward_stage4 ----
    with torch.no_grad():
        D_chk, K_chk = cuts["n192"]["D"], cuts["n192"]["K"]
        m_chk, info_chk = build_twin_rival_model(A, W, st_wt, D_chk, K_chk, k_par=4, ridge_K=0.15, mode="twin_rival_full", use_mean_bias=True)
        pre_chk = precompute_l40_write_cache(A, cache["test"]["s3"][:100], K_chk)
        dW2_chk = m_chk.layer4[0].conv2.weight[:, K_chk].detach() - A.layer4[0].conv2.weight[:, K_chk].detach()
        dsk_chk = torch.as_tensor(S4.extract_stage4_weights(m_chk)["SKIP"] - W["SKIP"], dtype=torch.float32)
        b0_chk = m_chk.layer4[0]
        z_fast = fast_stage4_forward(
            A.layer4[1], A.avgpool, A.fc, pre_chk, slice(0, 100),
            dW2_chk, dsk_chk, b0_chk.bn2.weight.detach(), b0_chk.bn2.bias.detach(),
            b0_chk.bn2.running_mean.detach(), b0_chk.bn2.running_var.detach(), float(b0_chk.bn2.eps),
        )
        z_full = S4.forward_stage4(m_chk, cache["test"]["s3"][:100])
        kl_diff = float((S4.kl_rows(cache["test"]["zA"][:100], z_fast) - S4.kl_rows(cache["test"]["zA"][:100], z_full)).abs().max())
        assert kl_diff < 1e-3, f"Fast forward equivalence failed: max KL diff = {kl_diff}"
        print(f"Fast-forward equivalence check PASSED: max KL diff = {kl_diff:.2e}", flush=True)

    out = dict(checks=dict(fast_forward_max_kl_diff=round(kl_diff, 8)), cuts={})
    bn2_w_A = A.layer4[0].bn2.weight.detach().numpy()
    bn2_b_A = A.layer4[0].bn2.bias.detach().numpy()
    W2_A = A.layer4[0].conv2.weight.detach().numpy()

    for cname in ("n11", "n192", "w50p_40", "n384"):
        c = cuts[cname]
        D, K = c["D"], c["K"]
        print(f"\n==================== Exp 2 Training: {cname} (|D|={len(D)}, |K|={len(K)}) ====================", flush=True)
        with torch.no_grad():
            Z = S4.delete_layer40(A, D)
            res_Z, kl_Z_te = S4.eval_stage4(Z, cache["test"])
            pre_tr = precompute_l40_write_cache(A, cache["train"]["s3"], K)
            pre_he = precompute_l40_write_cache(A, cache["held"]["s3"], K)
            pre_te = precompute_l40_write_cache(A, cache["test"]["s3"], K)

            # Build TwinRival & real-data C initializations
            m_tr, info_tr = build_twin_rival_model(A, W, st_wt, D, K, k_par=4, ridge_K=0.15, mode="twin_rival_full", use_mean_bias=True)
            dW2_TR = m_tr.layer4[0].conv2.weight[:, K].detach().numpy() - W2_A[:, K]
            dSKIP_TR = (S4.extract_stage4_weights(m_tr)["SKIP"] - W["SKIP"]).astype(np.float32)
            bn2_b_TR = m_tr.layer4[0].bn2.bias.detach().numpy()

            # Real-data C (ridge=1e-3 on M2_real, matching oc_ladder)
            beta_C_dk = solve_sibling_fold(emp_real["M2_A"], D, K, ridge=1e-3)  # (|D|, |K|)
            dW2_C = np.einsum("dk,odhw->okhw", beta_C_dk, W2_A[:, D]).astype(np.float32)
            zeros_dW2 = np.zeros_like(dW2_TR)
            zeros_dSKIP = np.zeros_like(dSKIP_TR)

            # Reference oc_ladder W.pt if present
            dW2_ocW = None
            if cname.startswith("n"):
                m_ocW = load_oc_model(A, int(cname[1:]), "W")
                if m_ocW is not None:
                    dW2_ocW = m_ocW.layer4[0].conv2.weight[:, K].detach().numpy() - W2_A[:, K]

        refs = dict(TR=dW2_TR, C=dW2_C, ocW=dW2_ocW)
        runs = {}
        packs = {}
        kls_te = {}

        # Exact oc_ladder learning rates per cut (prevents dSKIP/conv2 noise blowup on small cuts like n11)
        if cname == "n11":
            lr_free, lr_sk, lr_bn_free = 5e-5, 1e-5, 5e-5
        else:
            lr_free, lr_sk, lr_bn_free = 3e-4, 3e-5, 3e-4

        # 1) tilt_only_from_TR (pure |D| child scalars only)
        runs["tilt_only_from_TR"], kls_te["tilt_only_from_TR"], packs["tilt_only_from_TR"] = train_stage4_writes(
            A, W, D, K, pre_tr, cache["train"]["zA"], pre_he, cache["held"]["zA"],
            pre_te, cache["test"]["zA"], cache["test"]["labels"], kl_Z_te,
            mode="tilt_only", init_dW2_K=dW2_TR, init_dSKIP=dSKIP_TR,
            init_bn2_w=bn2_w_A, init_bn2_b=bn2_b_TR,
            basis_BK=info_tr["B_K"], basis_BP=info_tr["beta_P_eff"],
            refs=refs, steps=80, bs=32, lr=3e-2, lr_bn=lr_bn_free, log_steps=(0, 20, 40, 80), seed=14,
        )

        # 2) tilt_plus_bn2_from_TR (|D| child scalars + bn2)
        runs["tilt_plus_bn2_from_TR"], kls_te["tilt_plus_bn2_from_TR"], packs["tilt_plus_bn2_from_TR"] = train_stage4_writes(
            A, W, D, K, pre_tr, cache["train"]["zA"], pre_he, cache["held"]["zA"],
            pre_te, cache["test"]["zA"], cache["test"]["labels"], kl_Z_te,
            mode="tilt_plus_bn2", init_dW2_K=dW2_TR, init_dSKIP=dSKIP_TR,
            init_bn2_w=bn2_w_A, init_bn2_b=bn2_b_TR,
            basis_BK=info_tr["B_K"], basis_BP=info_tr["beta_P_eff"],
            refs=refs, steps=80, bs=32, lr=3e-2, lr_bn=lr_bn_free, log_steps=(0, 20, 40, 80), seed=14,
        )

        # 3) tilt_plus_bn2_from_C (|D| child scalars + bn2 starting from real-data C)
        runs["tilt_plus_bn2_from_C"], kls_te["tilt_plus_bn2_from_C"], packs["tilt_plus_bn2_from_C"] = train_stage4_writes(
            A, W, D, K, pre_tr, cache["train"]["zA"], pre_he, cache["held"]["zA"],
            pre_te, cache["test"]["zA"], cache["test"]["labels"], kl_Z_te,
            mode="tilt_plus_bn2", init_dW2_K=dW2_C, init_dSKIP=zeros_dSKIP,
            init_bn2_w=bn2_w_A, init_bn2_b=bn2_b_A,
            basis_BK=beta_C_dk.T, basis_BP=np.zeros((256, len(D)), dtype=np.float32),
            refs=refs, steps=80, bs=32, lr=3e-2, lr_bn=lr_bn_free, log_steps=(0, 20, 40, 80), seed=14,
        )

        # 4) free_from_TR (full conv2[:, K] + bn2 + downsample starting from TwinRival)
        runs["free_from_TR"], kls_te["free_from_TR"], packs["free_from_TR"] = train_stage4_writes(
            A, W, D, K, pre_tr, cache["train"]["zA"], pre_he, cache["held"]["zA"],
            pre_te, cache["test"]["zA"], cache["test"]["labels"], kl_Z_te,
            mode="free", init_dW2_K=dW2_TR, init_dSKIP=dSKIP_TR,
            init_bn2_w=bn2_w_A, init_bn2_b=bn2_b_TR,
            refs=refs, steps=200, bs=32, lr=lr_free, lr_skip=lr_sk, lr_bn=lr_bn_free,
            log_steps=(0, 5, 10, 20, 40, 80, 140, 200), seed=14,
        )

        # 5) free_from_Z (identical unconstrained training starting from Z)
        runs["free_from_Z"], kls_te["free_from_Z"], packs["free_from_Z"] = train_stage4_writes(
            A, W, D, K, pre_tr, cache["train"]["zA"], pre_he, cache["held"]["zA"],
            pre_te, cache["test"]["zA"], cache["test"]["labels"], kl_Z_te,
            mode="free", init_dW2_K=zeros_dW2, init_dSKIP=zeros_dSKIP,
            init_bn2_w=bn2_w_A, init_bn2_b=bn2_b_A,
            refs=refs, steps=200, bs=32, lr=lr_free, lr_skip=lr_sk, lr_bn=lr_bn_free,
            log_steps=(0, 5, 10, 20, 40, 80, 140, 200), seed=14,
        )

        # 6) free_from_C (identical unconstrained training starting from C, on n192 & n384)
        if cname in ("n192", "n384"):
            runs["free_from_C"], kls_te["free_from_C"], packs["free_from_C"] = train_stage4_writes(
                A, W, D, K, pre_tr, cache["train"]["zA"], pre_he, cache["held"]["zA"],
                pre_te, cache["test"]["zA"], cache["test"]["labels"], kl_Z_te,
                mode="free", init_dW2_K=dW2_C, init_dSKIP=zeros_dSKIP,
                init_bn2_w=bn2_w_A, init_bn2_b=bn2_b_A,
                refs=refs, steps=200, bs=32, lr=lr_free, lr_skip=lr_sk, lr_bn=lr_bn_free,
                log_steps=(0, 5, 10, 20, 40, 80, 140, 200), seed=14,
            )

        # Basin convergence & share-of-gap calculations
        rec_TR0 = runs["free_from_TR"]["traj"][0]["rec_test"]
        rec_C0 = runs["tilt_plus_bn2_from_C"]["traj"][0]["rec_test"]
        rec_tilt_TR = runs["tilt_only_from_TR"]["best_test_rec"]
        rec_tiltbn_TR = runs["tilt_plus_bn2_from_TR"]["best_test_rec"]
        rec_tiltbn_C = runs["tilt_plus_bn2_from_C"]["best_test_rec"]
        rec_free_TR = runs["free_from_TR"]["best_test_rec"]
        rec_free_Z = runs["free_from_Z"]["best_test_rec"]

        gap_TR_to_free = rec_free_TR - rec_TR0
        share_tilt_only = (rec_tilt_TR - rec_TR0) / max(gap_TR_to_free, 1e-8)
        share_tilt_bn2 = (rec_tiltbn_TR - rec_TR0) / max(gap_TR_to_free, 1e-8)

        dW_fTR, dsk_fTR, _, _ = packs["free_from_TR"]
        dW_fZ, dsk_fZ, _, _ = packs["free_from_Z"]
        basin = dict(
            cos_conv2_freeTR_vs_freeZ=round(flat_cos(dW_fTR, dW_fZ), 4),
            cos_dSKIP_freeTR_vs_freeZ=round(flat_cos(dsk_fTR, dsk_fZ), 4),
            cos_conv2_freeTR_vs_TR=round(flat_cos(dW_fTR, dW2_TR), 4),
            cos_conv2_freeZ_vs_TR=round(flat_cos(dW_fZ, dW2_TR), 4),
            cos_conv2_freeTR_vs_C=round(flat_cos(dW_fTR, dW2_C), 4),
            cos_conv2_freeZ_vs_C=round(flat_cos(dW_fZ, dW2_C), 4),
            cos_conv2_freeTR_vs_ocW=round(flat_cos(dW_fTR, dW2_ocW), 4) if dW2_ocW is not None else None,
            cos_conv2_freeZ_vs_ocW=round(flat_cos(dW_fZ, dW2_ocW), 4) if dW2_ocW is not None else None,
            cos_conv2_deltaTR_vs_freeZ=round(flat_cos(dW_fTR - dW2_TR, dW_fZ - dW2_TR), 4),
        )
        if "free_from_C" in packs:
            dW_fC, _, _, _ = packs["free_from_C"]
            basin["cos_conv2_freeTR_vs_freeC"] = round(flat_cos(dW_fTR, dW_fC), 4)
            basin["cos_conv2_freeZ_vs_freeC"] = round(flat_cos(dW_fZ, dW_fC), 4)

        summary = dict(
            Z_test_kl=round(float(res_Z["kl"]), 5),
            rec_TR_step0=rec_TR0,
            rec_C_step0=rec_C0,
            rec_tilt_only_from_TR=rec_tilt_TR,
            rec_tilt_bn2_from_TR=rec_tiltbn_TR,
            rec_tilt_bn2_from_C=rec_tiltbn_C,
            rec_free_from_TR=rec_free_TR,
            rec_free_from_Z=rec_free_Z,
            share_of_TR_to_free_from_tilt_only=round(float(share_tilt_only), 4),
            share_of_TR_to_free_from_tilt_bn2=round(float(share_tilt_bn2), 4),
            boot_freeTR_vs_freeZ=S4.paired_boot_diff(kls_te["free_from_TR"], kls_te["free_from_Z"], kl_Z_te),
            boot_freeTR_vs_tiltbnTR=S4.paired_boot_diff(kls_te["free_from_TR"], kls_te["tilt_plus_bn2_from_TR"], kl_Z_te),
        )

        out["cuts"][cname] = dict(summary=summary, basin=basin, runs=runs)
        print(f"  TR(t=0)={rec_TR0*100:+5.1f}% | tilt_only={rec_tilt_TR*100:+5.1f}% | tilt+bn2={rec_tiltbn_TR*100:+5.1f}% "
              f"| free_from_TR={rec_free_TR*100:+5.1f}% | free_from_Z={rec_free_Z*100:+5.1f}%", flush=True)
        print(f"  C(t=0) ={rec_C0*100:+5.1f}% | tilt+bn2_from_C={rec_tiltbn_C*100:+5.1f}% | share of (TR->free) from tilt={share_tilt_only*100:.1f}% (+bn2={share_tilt_bn2*100:.1f}%)", flush=True)
        print(f"  Basin cosines (conv2): freeTR vs freeZ={basin['cos_conv2_freeTR_vs_freeZ']:+.3f}, "
              f"freeZ vs TR={basin['cos_conv2_freeZ_vs_TR']:+.3f}, freeZ vs C={basin['cos_conv2_freeZ_vs_C']:+.3f}, "
              f"freeTR vs ocW={basin['cos_conv2_freeTR_vs_ocW']}, freeZ vs ocW={basin['cos_conv2_freeZ_vs_ocW']}", flush=True)
        print("  [free_from_Z early trajectory]", flush=True)
        for pt in runs["free_from_Z"]["traj"]:
            print(f"    step {pt['step']:>3}: held_kl={pt['kl_held']:.5f} | cos_TR={pt.get('cos_conv2_TR',0):+.3f} "
                  f"| cos_C={pt.get('cos_conv2_C',0):+.3f} | cos_ocW={pt.get('cos_conv2_ocW',0):+.3f}", flush=True)

    out["elapsed_sec"] = round(time.time() - t0, 1)
    out_path = os.path.join(OUT_DIR, "exp2_train_from_calc.json")
    json.dump(out, open(out_path, "w"), indent=1)
    print(f"\nSaved {out_path} in {out['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()

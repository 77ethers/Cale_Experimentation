"""Experiment 2 (Session 15 — Milestone 1): Dissecting the C_spatial_3x3 -> oc_W Gap & Part-2 Tilting.

Strict Milestone-1 scope: ResNet-18 Stage-4 layer4.0 single-layer cuts ONLY
(n11, n64, n192, w50p_40, n384; identical 1,000 test photos; 0.00% kept-neuron drift).

Answers the 4 remaining unknowns between C_spatial_3x3 (77-80%) and 4,000-step oc_W (75-87%):
  1. Complete w50p_40 reference: trains a matched write-only W checkpoint (conv2[:, K] + bn2 ONLY)
     so all 5 Milestone-1 cuts have a complete apples-to-apples leaderboard.
  2. Fixed per-channel post-ReLU gated 3x3 LS (via exact preconditioned CG, fixing s14's cw bug)
     + exact local post-ReLU L2 matching (isolating block-0 ReLU gate-flipping from downstream KL).
  3. Functional output cosine vs. raw weight cosine between oc_W and C_spatial_3x3 (nullspace check).
  4. Part-2 scalar tilting (|D| child multipliers + bn2) on TOP of BOTH C_spatial_3x3 and our best
     zero-image pure-weight 3x3 build from Exp 1.

Outputs: research/clean/neurons/out/s15/exp2_dissect_3x3_to_W_gap.json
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
for p in ("neurons/s10", "neurons/s11", "neurons/s12", "neurons/s13", "neurons/s14", "neurons/s15"):
    full = os.path.join(CLEAN, p)
    if full not in sys.path:
        sys.path.insert(0, full)

import s4_common as S4  # noqa: E402
import s12_common as S12  # noqa: E402
import s15_spatial_prop as SP  # noqa: E402
from exp1_pure_weight_spatial_3x3 import FastExactStage4Evaluator  # noqa: E402
from exp1_dissect_trained_vs_calc import flat_cos, load_oc_model, verify_deleted_zero  # noqa: E402
from exp2_train_from_calc import apply_bn2_eval, precompute_l40_write_cache  # noqa: E402

OUT_DIR = os.path.join(CLEAN, "neurons/out/s15")
os.makedirs(OUT_DIR, exist_ok=True)
DEV = "mps" if torch.backends.mps.is_available() else "cpu"


# ===========================================================================
# 1. Exact Per-Channel Post-ReLU Gated 3x3 LS via Preconditioned CG (MPS/CPU)
# ===========================================================================
@torch.no_grad()
def solve_per_channel_post_relu_3x3_cg(A, s3_tr, D, K, ridge=1e-2, max_iter=35, tol=1e-4, bs=250, dev=DEV):
    """Solve exact per-channel teacher-gated 3x3 LS for all 512 output channels simultaneously:
       min_{dW_o, db_o} (1/N) sum_{b,y,x} g_{b,o,y,x} (conv2(a_K, dW_o) + db_o - y_{D,o})^2 + reg ||dW_o||^2

    Uses batched Preconditioned CG with unweighted Gram G_unw as preconditioner!
    """
    b0 = copy.deepcopy(A.layer4[0]).to(dev).eval()
    W2_D = b0.conv2.weight[:, D].detach()
    nK = len(K)

    # Precompute aK, y_D, and binary teacher post-ReLU gate on CPU (half) for fast chunked matvec on dev
    aK_chunks, yD_chunks, gate_chunks = [], [], []
    p_open_sum = torch.zeros(512, dtype=torch.float64)
    n_cells = 0
    for i in range(0, len(s3_tr), bs):
        xb = s3_tr[i:i + bs].to(dev).float()
        a = F.relu(b0.bn1(b0.conv1(xb)))
        pre_out = b0.bn2(b0.conv2(a)) + b0.downsample(xb)
        gate = (pre_out > 0).float()
        y_D = F.conv2d(a[:, D], W2_D, padding=1)
        aK_chunks.append(a[:, K].half().cpu())
        yD_chunks.append(y_D.half().cpu())
        gate_chunks.append(gate.bool().cpu())
        p_open_sum += gate.sum(dim=(0, 2, 3)).double().cpu()
        n_cells += xb.shape[0] * 49

    p_open = (p_open_sum / n_cells).clamp_min(0.02).numpy()  # (512,)

    # Build unweighted Gram G_unw (dim x dim) ONCE for exact preconditioning + exact RHS_gated
    dim = nK * 9 + 1
    G_unw = np.zeros((dim, dim), dtype=np.float64)
    RHS_g = np.zeros((dim, 512), dtype=np.float64)
    for aK_c, yD_c, g_c in zip(aK_chunks, yD_chunks, gate_chunks):
        aK_d = aK_c.to(dev).float()
        unf = F.unfold(aK_d, kernel_size=3, padding=1).permute(0, 2, 1).reshape(-1, nK * 9)
        Phi = torch.cat([unf, torch.ones((unf.shape[0], 1), device=dev)], dim=1)
        Yg = (yD_c.to(dev).float() * g_c.to(dev).float()).permute(0, 2, 3, 1).reshape(-1, 512)
        G_unw += (Phi.T @ Phi).double().cpu().numpy()
        RHS_g += (Phi.T @ Yg).double().cpu().numpy()
    G_unw /= n_cells
    RHS_g /= n_cells

    tr_k = max(float(np.trace(G_unw[:-1, :-1])) / max(nK * 9, 1), 1e-12)
    reg_vec = np.zeros(dim, dtype=np.float64)
    reg_vec[:-1] = ridge * tr_k
    reg_vec[-1] = 1e-6 * tr_k

    # Preconditioner M^{-1} = (G_unw + reg_vec)^{-1} scaled by 1/p_open[o] (fast float32 Cholesky!)
    G_reg_t = torch.from_numpy((0.5 * (G_unw + G_unw.T) + np.diag(reg_vec)).astype(np.float32))
    L_prec_t = torch.linalg.cholesky(G_reg_t)

    def apply_precond(R_mat):
        Z = torch.cholesky_solve(torch.from_numpy(R_mat.astype(np.float32)), L_prec_t).double().numpy()
        return Z / p_open[None, :]

    def apply_A(X_mat):
        # X_mat: (dim, 512) -> dW: (512, nK, 3, 3), db: (512,)
        dW_t = torch.as_tensor(X_mat[:-1].T.reshape(512, nK, 3, 3), dtype=torch.float32, device=dev)
        db_t = torch.as_tensor(X_mat[-1], dtype=torch.float32, device=dev)
        out = np.zeros_like(X_mat)
        for aK_c, g_c in zip(aK_chunks, gate_chunks):
            aK_d = aK_c.to(dev).float()
            g_d = g_c.to(dev).float()
            pred = F.conv2d(aK_d, dW_t, padding=1) + db_t[None, :, None, None]
            pred_g = pred * g_d
            unf = F.unfold(aK_d, kernel_size=3, padding=1).permute(0, 2, 1).reshape(-1, nK * 9)
            Phi = torch.cat([unf, torch.ones((unf.shape[0], 1), device=dev)], dim=1)
            Pg = pred_g.permute(0, 2, 3, 1).reshape(-1, 512)
            out += (Phi.T @ Pg).double().cpu().numpy()
        out /= n_cells
        # Per-channel regularization scaled by p_open[o] so every channel has matched relative ridge
        out += reg_vec[:, None] * p_open[None, :] * X_mat
        return out

    # Initialize with unweighted solution (already close!)
    X = apply_precond(RHS_g)
    R = RHS_g - apply_A(X)
    rhs_norm = max(float(np.linalg.norm(RHS_g)), 1e-12)
    Z_p = apply_precond(R)
    P = Z_p.copy()
    rz_old = np.sum(R * Z_p, axis=0)  # per-channel (512,)

    rel_res = float(np.linalg.norm(R)) / rhs_norm
    for it in range(max_iter):
        if rel_res < tol:
            break
        AP = apply_A(P)
        pAp = np.maximum(np.sum(P * AP, axis=0), 1e-20)
        alpha = rz_old / pAp
        X += P * alpha[None, :]
        R -= AP * alpha[None, :]
        rel_res = float(np.linalg.norm(R)) / rhs_norm
        Z_p = apply_precond(R)
        rz_new = np.sum(R * Z_p, axis=0)
        beta = rz_new / np.maximum(rz_old, 1e-20)
        P = Z_p + P * beta[None, :]
        rz_old = rz_new

    dW2_K = X[:-1].T.reshape(512, nK, 3, 3)
    s2, _ = S4.TB._bn_affine(A.layer4[0].bn2)
    d_bn2_bias = X[-1] * s2.detach().double().numpy()
    return dW2_K, d_bn2_bias, rel_res, it + 1


# ===========================================================================
# 2. Exact Local Block-0 Post-ReLU Nonlinear Matching (Zero Downstream Gradient)
# ===========================================================================
def solve_local_post_relu_nonlinear(A, s3_tr, D, K, init_dW2, init_db, steps=200, bs=64, lr=2e-3, dev=DEV):
    """Minimize || ReLU(bn2(conv2_K + dW) + sk_A) - ReLU(pre_out_teacher) ||^2 strictly at layer4.0!
    Isolates exact block-0 ReLU gate-flipping from downstream layer4.1 + fc KL loss.
    """
    b0 = copy.deepcopy(A.layer4[0]).to(dev).eval()
    bn2_w = b0.bn2.weight.detach().float()
    bn2_b0 = b0.bn2.bias.detach().float()
    bn2_rm = b0.bn2.running_mean.detach().float()
    bn2_rv = b0.bn2.running_var.detach().float()
    bn2_eps = float(b0.bn2.eps)
    W2_K = b0.conv2.weight[:, K].detach()

    # Precompute frozen tensors
    with torch.no_grad():
        aK_list, cbase_list, skA_list, h1_ref_list = [], [], [], []
        for i in range(0, len(s3_tr), 250):
            xb = s3_tr[i:i + 250].to(dev).float()
            a = F.relu(b0.bn1(b0.conv1(xb)))
            sk = b0.downsample(xb)
            h1_ref = F.relu(b0.bn2(b0.conv2(a)) + sk)
            aK = a[:, K]
            cbase = F.conv2d(aK, W2_K, padding=1)
            aK_list.append(aK.half().cpu())
            cbase_list.append(cbase.half().cpu())
            skA_list.append(sk.half().cpu())
            h1_ref_list.append(h1_ref.half().cpu())
        aK_all = torch.cat(aK_list)
        cbase_all = torch.cat(cbase_list)
        skA_all = torch.cat(skA_list)
        h1_all = torch.cat(h1_ref_list)

    p_dW = torch.as_tensor(init_dW2, dtype=torch.float32, device=dev).clone().requires_grad_(True)
    p_db = torch.as_tensor(init_db, dtype=torch.float32, device=dev).clone().requires_grad_(True)
    opt = torch.optim.AdamW([p_dW, p_db], lr=lr, weight_decay=0.0)
    g = torch.Generator().manual_seed(1520)

    warm = max(5, steps // 10)
    for step in range(1, steps + 1):
        f_lr = (step / warm) if step <= warm else 0.5 * (1.0 + math.cos(math.pi * (step - warm) / max(steps - warm, 1)))
        for gr in opt.param_groups:
            gr["lr"] = lr * max(f_lr, 0.05)
        idx = torch.randint(0, len(aK_all), (bs,), generator=g)
        aK_b = aK_all[idx].to(dev).float()
        cb_b = cbase_all[idx].to(dev).float()
        sk_b = skA_all[idx].to(dev).float()
        h_ref = h1_all[idx].to(dev).float()
        pre_bn2 = cb_b + F.conv2d(aK_b, p_dW, padding=1)
        r = apply_bn2_eval(pre_bn2, bn2_w, bn2_b0 + p_db, bn2_rm, bn2_rv, bn2_eps)
        h1 = F.relu(r + sk_b)
        loss = (h1 - h_ref).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

    return p_dW.detach().cpu().double().numpy(), p_db.detach().cpu().double().numpy()


# ===========================================================================
# 3. Fast Write-Only Training (w50p_40 Reference W) & Part-2 Scalar Tilting on 3x3
# ===========================================================================
def train_write_only_W_fast(A, D, K, pre_tr, zA_tr, pre_he, zA_he, steps=2500, bs=32, lr=3e-4, dev=DEV):
    """Train exact oc_W scope (layer4.0.conv2[:, K] + layer4.0.bn2 ONLY, zero downsample edits) on MPS/CPU."""
    b0 = A.layer4[0]
    b1 = copy.deepcopy(A.layer4[1]).to(dev).eval()
    pool = A.avgpool.to(dev)
    fc = copy.deepcopy(A.fc).to(dev).eval()
    for p in list(b1.parameters()) + list(fc.parameters()):
        p.requires_grad_(False)

    bn2_rm = b0.bn2.running_mean.detach().to(dev).float()
    bn2_rv = b0.bn2.running_var.detach().to(dev).float()
    bn2_eps = float(b0.bn2.eps)

    p_dW = torch.zeros((512, len(K), 3, 3), dtype=torch.float32, device=dev, requires_grad=True)
    p_bnw = b0.bn2.weight.detach().to(dev).float().clone().requires_grad_(True)
    p_bnb = b0.bn2.bias.detach().to(dev).float().clone().requires_grad_(True)
    opt = torch.optim.AdamW([p_dW, p_bnw, p_bnb], lr=lr, weight_decay=0.0)
    g = torch.Generator().manual_seed(1521)

    best_he, best_state = 1e9, None
    warm = max(20, steps // 20)

    def fwd_batch(pre, idx):
        aK = pre["aK"][idx].to(dev).float()
        cb = pre["c_base"][idx].to(dev).float()
        sk = pre["skA"][idx].to(dev).float()
        pre_bn2 = cb + F.conv2d(aK, p_dW, padding=1)
        r = apply_bn2_eval(pre_bn2, p_bnw, p_bnb, bn2_rm, bn2_rv, bn2_eps)
        h1 = F.relu(r + sk)
        return fc(torch.flatten(pool(b1(h1)), 1))

    for step in range(1, steps + 1):
        f_lr = (step / warm) if step <= warm else 0.5 * (1.0 + math.cos(math.pi * (step - warm) / max(steps - warm, 1)))
        for gr in opt.param_groups:
            gr["lr"] = lr * max(f_lr, 0.02)
        idx = torch.randint(0, len(zA_tr), (bs,), generator=g)
        z = fwd_batch(pre_tr, idx)
        loss = S4.kl_rows(zA_tr[idx].to(dev).float(), z).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

        if step % 250 == 0 or step == steps:
            with torch.no_grad():
                n_he = len(zA_he)
                zs = [fwd_batch(pre_he, slice(i, min(i + 250, n_he))) for i in range(0, n_he, 250)]
                kl_h = float(S4.kl_rows(zA_he.to(dev).float(), torch.cat(zs)).mean())
                if kl_h < best_he:
                    best_he = kl_h
                    best_state = (p_dW.detach().cpu().clone(), p_bnw.detach().cpu().clone(), p_bnb.detach().cpu().clone())

    Z = S4.delete_layer40(A, D)
    with torch.no_grad():
        Z.layer4[0].conv2.weight[:, K] += best_state[0]
        Z.layer4[0].bn2.weight.copy_(best_state[1])
        Z.layer4[0].bn2.bias.copy_(best_state[2])
    return Z, best_he


def train_part2_tilt_on_3x3(A, D, K, per_child_pack, pre_tr, zA_tr, pre_he, zA_he,
                            train_bn2=False, steps=100, bs=32, lr=3e-2, lr_bn=3e-4, dev=DEV):
    """Freeze exact 3x3 per-child structural directions and optimize ONLY |D| child scalars s_d (+ optional bn2)."""
    b0 = A.layer4[0]
    b1 = copy.deepcopy(A.layer4[1]).to(dev).eval()
    pool = A.avgpool.to(dev)
    fc = copy.deepcopy(A.fc).to(dev).eval()
    for p in list(b1.parameters()) + list(fc.parameters()):
        p.requires_grad_(False)

    bn2_rm = b0.bn2.running_mean.detach().to(dev).float()
    bn2_rv = b0.bn2.running_var.detach().to(dev).float()
    bn2_eps = float(b0.bn2.eps)
    bn2_b0 = b0.bn2.bias.detach().to(dev).float()

    # Tensors for fast differentiable contraction:
    # B_K: (nK, 9, nD, 9), W2_D_flat: (512, nD, 9), child_bias: (nD, 512)
    B_K = torch.as_tensor(per_child_pack["B_K"], dtype=torch.float32, device=dev)
    W2_D = torch.as_tensor(per_child_pack["W2_D_flat"], dtype=torch.float32, device=dev)
    c_bias = torch.as_tensor(per_child_pack["child_bias"], dtype=torch.float32, device=dev)
    nK = len(K)

    p_s = torch.ones(len(D), dtype=torch.float32, device=dev, requires_grad=True)
    p_bnw = b0.bn2.weight.detach().to(dev).float().clone().requires_grad_(train_bn2)
    p_bnb_delta = torch.zeros(512, dtype=torch.float32, device=dev, requires_grad=train_bn2)

    params = [dict(params=[p_s], lr=lr)]
    if train_bn2:
        params.append(dict(params=[p_bnw, p_bnb_delta], lr=lr_bn))
    opt = torch.optim.AdamW(params, weight_decay=0.0)
    g = torch.Generator().manual_seed(1522)

    def current_dW_db():
        # Scale per-child W2_D by p_s[d] -> (512, nD, 9), then contract with B_K (nK, 9, nD, 9) -> (512, nK, 3, 3)
        W_scaled = W2_D * p_s[None, :, None]
        dW = torch.einsum("kpdq,odq->okp", B_K, W_scaled).reshape(512, nK, 3, 3)
        db = (p_s[:, None] * c_bias).sum(dim=0) + p_bnb_delta
        return dW, db

    def fwd_batch(pre, idx, dW, db):
        aK = pre["aK"][idx].to(dev).float()
        cb = pre["c_base"][idx].to(dev).float()
        sk = pre["skA"][idx].to(dev).float()
        pre_bn2 = cb + F.conv2d(aK, dW, padding=1)
        r = apply_bn2_eval(pre_bn2, p_bnw, bn2_b0 + db, bn2_rm, bn2_rv, bn2_eps)
        h1 = F.relu(r + sk)
        return fc(torch.flatten(pool(b1(h1)), 1))

    with torch.no_grad():
        dW0, db0 = current_dW_db()
        zs0 = [fwd_batch(pre_he, slice(i, min(i + 250, 400)), dW0, db0) for i in range(0, 400, 250)]
        best_he = float(S4.kl_rows(zA_he[:400].to(dev).float(), torch.cat(zs0)).mean())
        best_pack = (dW0.cpu().clone(), p_bnw.detach().cpu().clone(), (bn2_b0 + db0).cpu().clone(), p_s.detach().cpu().numpy().copy())

    warm = max(5, steps // 10)
    base_lrs = [gr["lr"] for gr in opt.param_groups]
    for step in range(1, steps + 1):
        f_lr = (step / warm) if step <= warm else 0.5 * (1.0 + math.cos(math.pi * (step - warm) / max(steps - warm, 1)))
        for gr, blr in zip(opt.param_groups, base_lrs):
            gr["lr"] = blr * max(f_lr, 0.05)
        idx = torch.randint(0, len(zA_tr), (bs,), generator=g)
        dW, db = current_dW_db()
        z = fwd_batch(pre_tr, idx, dW, db)
        loss = S4.kl_rows(zA_tr[idx].to(dev).float(), z).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

        if step % 20 == 0 or step == steps:
            with torch.no_grad():
                dW_e, db_e = current_dW_db()
                zs = [fwd_batch(pre_he, slice(i, min(i + 250, 400)), dW_e, db_e) for i in range(0, 400, 250)]
                kl_h = float(S4.kl_rows(zA_he[:400].to(dev).float(), torch.cat(zs)).mean())
                if kl_h < best_he:
                    best_he = kl_h
                    best_pack = (dW_e.cpu().clone(), p_bnw.detach().cpu().clone(), (bn2_b0 + db_e).cpu().clone(), p_s.detach().cpu().numpy().copy())

    Z = S4.delete_layer40(A, D)
    with torch.no_grad():
        Z.layer4[0].conv2.weight[:, K] += best_pack[0]
        Z.layer4[0].bn2.weight.copy_(best_pack[1])
        Z.layer4[0].bn2.bias.copy_(best_pack[2])
    s_final = best_pack[3]
    return Z, dict(
        best_held_kl=round(best_he, 6),
        s_median=round(float(np.median(s_final)), 3),
        s_p10=round(float(np.percentile(s_final, 10)), 3),
        s_p90=round(float(np.percentile(s_final, 90)), 3),
    )


# ===========================================================================
# 4. Functional Output Cosine vs. Weight Cosine Autopsy
# ===========================================================================
@torch.no_grad()
def functional_vs_weight_cosines(A, m_a, m_b, s3_test, K, dev=DEV):
    """Compare two Stage-4 models in raw conv2[:, K] weight space AND functional pre/post-ReLU space."""
    W2_A = A.layer4[0].conv2.weight[:, K].detach().double().numpy()
    dW_a = m_a.layer4[0].conv2.weight[:, K].detach().double().numpy() - W2_A
    dW_b = m_b.layer4[0].conv2.weight[:, K].detach().double().numpy() - W2_A
    w_cos = flat_cos(dW_a, dW_b)

    b0_A = A.layer4[0].to(dev).eval()
    b0_a = m_a.layer4[0].to(dev).eval()
    b0_b = m_b.layer4[0].to(dev).eval()
    dW_a_t = torch.as_tensor(dW_a, dtype=torch.float32, device=dev)
    dW_b_t = torch.as_tensor(dW_b, dtype=torch.float32, device=dev)

    dot_pre = na_pre = nb_pre = 0.0
    dot_post = na_post = nb_post = 0.0
    dot_a_true = dot_b_true = n_true = 0.0

    for i in range(0, min(400, len(s3_test)), 100):
        xb = s3_test[i:i + 100].to(dev).float()
        a = F.relu(b0_A.bn1(b0_A.conv1(xb)))
        aK = a[:, K]
        ya = F.conv2d(aK, dW_a_t, padding=1)
        yb = F.conv2d(aK, dW_b_t, padding=1)
        dot_pre += float((ya * yb).sum())
        na_pre += float((ya * ya).sum())
        nb_pre += float((yb * yb).sum())

        sk = b0_A.downsample(xb)
        h_A = F.relu(b0_A.bn2(b0_A.conv2(a)) + sk)
        # Z baseline post-ReLU
        c_base = F.conv2d(aK, b0_A.conv2.weight[:, K], padding=1)
        h_Z = F.relu(b0_A.bn2(c_base) + sk)
        h_a = F.relu(b0_a.bn2(b0_a.conv2(a)) + b0_a.downsample(xb))
        h_b = F.relu(b0_b.bn2(b0_b.conv2(a)) + b0_b.downsample(xb))

        dh_t = h_A - h_Z
        dh_a = h_a - h_Z
        dh_b = h_b - h_Z
        dot_post += float((dh_a * dh_b).sum())
        na_post += float((dh_a * dh_a).sum())
        nb_post += float((dh_b * dh_b).sum())
        dot_a_true += float((dh_a * dh_t).sum())
        dot_b_true += float((dh_b * dh_t).sum())
        n_true += float((dh_t * dh_t).sum())

    # Move temporary eval refs back to cpu
    A.layer4[0].cpu()
    m_a.layer4[0].cpu()
    m_b.layer4[0].cpu()

    return dict(
        weight_cos=round(w_cos, 4),
        func_pre_relu_cos=round(dot_pre / max(math.sqrt(na_pre * nb_pre), 1e-12), 4),
        func_post_relu_cos=round(dot_post / max(math.sqrt(na_post * nb_post), 1e-12), 4),
        post_relu_cos_a_vs_true=round(dot_a_true / max(math.sqrt(na_post * n_true), 1e-12), 4),
        post_relu_cos_b_vs_true=round(dot_b_true / max(math.sqrt(nb_post * n_true), 1e-12), 4),
    )


def main():
    t0 = time.time()
    torch.set_grad_enabled(True)
    A = S4.load_A()
    cache = S4.load_or_build_cache()
    cuts = S4.get_cuts()

    # Load Exp 1 propagator cache (to reuse real a40 and best pure-weight a40!)
    prop_cache_path = os.path.join(OUT_DIR, "cache_prop.pt")
    assert os.path.exists(prop_cache_path), "Run exp1_pure_weight_spatial_3x3.py first!"
    props = torch.load(prop_cache_path, map_location="cpu", weights_only=False)
    exp1_json = json.load(open(os.path.join(OUT_DIR, "exp1_pure_weight_spatial_3x3.json")))

    # Automatically pick the top pure-weight a40 propagator from Exp 1 across n11..n384
    cand_wt = ("bn_noise_multiscale", "bn_noise_white", "s3_rectified_mc")
    avg_scores = {}
    for p in cand_wt:
        avg_scores[p] = float(np.mean([
            max(exp1_json["cuts"][cn]["fold_3x3"][f"{p}_bias"]["rec_all"],
                exp1_json["cuts"][cn]["fold_3x3"][f"{p}_nobias"]["rec_all"])
            for cn in ("n11", "n64", "n192", "w50p_40", "n384")
        ]))
    best_wt_name = max(avg_scores, key=avg_scores.get)
    print(f"Best pure-weight 3x3 propagator from Exp 1: {best_wt_name} (avg={avg_scores[best_wt_name]*100:.2f}%)", flush=True)

    held_sub = {k: (v[:150] if hasattr(v, "__len__") and len(v) == len(cache["held"]["s3"]) else v)
                for k, v in cache["held"].items()}
    ev_held = FastExactStage4Evaluator(A, held_sub, dev=DEV)
    ev_test = FastExactStage4Evaluator(A, cache["test"], dev=DEV)
    assert ev_test.identity_max_kl < 1e-4

    out = dict(
        best_wt_prop_from_exp1=best_wt_name,
        exp1_avg_scores=avg_scores,
        cuts={},
    )

    for cname in ("n11", "n64", "n192", "w50p_40", "n384"):
        D, K = cuts[cname]["D"], cuts[cname]["K"]
        Z = S4.delete_layer40(A, D)
        res_Z, kl_Z = ev_test.eval_model(Z, K=K)
        _, kl_Z_h = ev_held.eval_model(Z)
        print(f"\n==================== Exp 2 Dissect: {cname} (|D|={len(D)}, Z test KL={res_Z['kl']:.5f}) ====================", flush=True)

        # 1) Load or train write-only W reference (conv2[:, K] + bn2 ONLY)
        if cname.startswith("n"):
            m_W = load_oc_model(A, int(cname[1:]), "W")
            w_source = "saved_oc_W_4000steps"
        else:
            w_path = os.path.join(OUT_DIR, "w50p40_W.pt")
            pre_tr = precompute_l40_write_cache(A, cache["train"]["s3"], K)
            pre_he = precompute_l40_write_cache(A, cache["held"]["s3"][:200], K)
            if os.path.exists(w_path):
                ck = torch.load(w_path, map_location="cpu", weights_only=False)
                m_W = copy.deepcopy(A)
                m_W.load_state_dict(ck)
                w_source = "cached_w50p40_W_1500steps"
            else:
                tw = time.time()
                m_W, _ = train_write_only_W_fast(A, D, K, pre_tr, cache["train"]["zA"], pre_he, cache["held"]["zA"][:200], steps=1500, lr=4e-4, dev=DEV)
                torch.save(m_W.state_dict(), w_path)
                w_source = f"trained_w50p40_W_1500steps ({time.time()-tw:.1f}s)"
        assert verify_deleted_zero(m_W, D) == 0.0
        res_W, kl_W = ev_test.eval_model(m_W, kl_Z=kl_Z, K=K)

        # 2) Real-data flat-L2 C_spatial_3x3 (fast single-pass sweep)
        G_real, RHS_real = SP.compute_spatial_3x3_gram_from_a40(A, props["real"]["a40"], D, K)
        sw_real = SP.solve_spatial_3x3_sweep_fast(A, Z, K, G_real, RHS_real, (1e-3, 1e-2, 5e-2), use_bias=True)
        best_h, best_rg_real, m_3x3_real, info_real = -1e9, 1e-2, None, None
        for rg, (bm, info) in sw_real.items():
            rh, _ = ev_held.eval_model(bm, kl_Z=kl_Z_h)
            if rh["rec_all"] > best_h:
                best_h, best_rg_real, m_3x3_real, info_real = rh["rec_all"], rg, bm, info
        res_3x3_real, kl_3x3_real = ev_test.eval_model(m_3x3_real, kl_Z=kl_Z, K=K)

        # 3) Fixed per-channel post-ReLU teacher-gated 3x3 LS (exact PCG on 1,000 class-balanced train photos!)
        tcg = time.time()
        dW_cg, db_cg, rel_res, n_it = solve_per_channel_post_relu_3x3_cg(
            A, cache["train"]["s3"][:1000], D, K, ridge=max(best_rg_real, 1e-2), max_iter=20, tol=1e-3, dev=DEV
        )
        m_cg = copy.deepcopy(Z)
        with torch.no_grad():
            m_cg.layer4[0].conv2.weight[:, K] += torch.as_tensor(dW_cg, dtype=m_cg.layer4[0].conv2.weight.dtype)
            m_cg.layer4[0].bn2.bias += torch.as_tensor(db_cg, dtype=m_cg.layer4[0].bn2.bias.dtype)
        res_cg, kl_cg = ev_test.eval_model(m_cg, kl_Z=kl_Z, K=K)
        res_cg["cg_rel_res"] = round(rel_res, 6)
        res_cg["cg_iters"] = n_it
        res_cg["sec"] = round(time.time() - tcg, 1)

        # 4) Exact local post-ReLU nonlinear L2 matching (isolates block-0 ReLU gate flipping, ZERO downstream KL!)
        tnl = time.time()
        dW_nl, db_nl = solve_local_post_relu_nonlinear(
            A, cache["train"]["s3"], D, K, info_real["dW2_K"], info_real["d_bn2_bias"], steps=120, bs=64, lr=1e-3, dev=DEV
        )
        m_nl = copy.deepcopy(Z)
        with torch.no_grad():
            m_nl.layer4[0].conv2.weight[:, K] += torch.as_tensor(dW_nl, dtype=m_nl.layer4[0].conv2.weight.dtype)
            m_nl.layer4[0].bn2.bias += torch.as_tensor(db_nl, dtype=m_nl.layer4[0].bn2.bias.dtype)
        res_nl, kl_nl = ev_test.eval_model(m_nl, kl_Z=kl_Z, K=K)
        res_nl["sec"] = round(time.time() - tnl, 1)

        # 5) Functional output cosine vs raw weight cosine (oc_W vs C_spatial_3x3 and vs local_relu_L2)
        cos_W_vs_3x3 = functional_vs_weight_cosines(A, m_W, m_3x3_real, cache["test"]["s3"], K, dev=DEV)
        cos_W_vs_nl = functional_vs_weight_cosines(A, m_W, m_nl, cache["test"]["s3"], K, dev=DEV)

        # 6) Part-2 scalar tilting (|D| child multipliers + optional bn2) on TOP of C_spatial_3x3 AND best pure-weight 3x3
        pre_tr = precompute_l40_write_cache(A, cache["train"]["s3"], K)
        pre_he = precompute_l40_write_cache(A, cache["held"]["s3"][:400], K)

        # (a) Real-data 3x3 per-child bases (verify step-0 reproduces C_spatial_3x3!)
        pc_real = SP.solve_spatial_3x3_per_child_bases(A, props["real"]["a40"], D, K, ridge=best_rg_real)
        m_tilt_real, info_tr = train_part2_tilt_on_3x3(
            A, D, K, pc_real, pre_tr, cache["train"]["zA"], pre_he, cache["held"]["zA"][:400], train_bn2=False, dev=DEV
        )
        res_tilt_real, kl_tilt_real = ev_test.eval_model(m_tilt_real, kl_Z=kl_Z, K=K)
        res_tilt_real.update(info_tr)

        m_tiltbn_real, info_trb = train_part2_tilt_on_3x3(
            A, D, K, pc_real, pre_tr, cache["train"]["zA"], pre_he, cache["held"]["zA"][:400], train_bn2=True, dev=DEV
        )
        res_tiltbn_real, kl_tiltbn_real = ev_test.eval_model(m_tiltbn_real, kl_Z=kl_Z, K=K)
        res_tiltbn_real.update(info_trb)

        # (b) Best pure-weight 3x3 per-child bases
        best_rg_wt = exp1_json["cuts"][cname]["fold_3x3"][f"{best_wt_name}_bias"]["ridge"]
        pc_wt = SP.solve_spatial_3x3_per_child_bases(A, props[best_wt_name]["a40"], D, K, ridge=best_rg_wt)
        # Evaluate step-0 pure-weight 3x3 exact check
        m_wt0 = copy.deepcopy(Z)
        with torch.no_grad():
            dW_wt0 = np.einsum("kpdq,odq->okp", pc_wt["B_K"], pc_wt["W2_D_flat"]).reshape(512, len(K), 3, 3)
            m_wt0.layer4[0].conv2.weight[:, K] += torch.as_tensor(dW_wt0, dtype=m_wt0.layer4[0].conv2.weight.dtype)
            m_wt0.layer4[0].bn2.bias += torch.as_tensor(pc_wt["child_bias"].sum(0), dtype=m_wt0.layer4[0].bn2.bias.dtype)
        res_wt0, kl_wt0 = ev_test.eval_model(m_wt0, kl_Z=kl_Z, K=K)

        m_tilt_wt, info_tw = train_part2_tilt_on_3x3(
            A, D, K, pc_wt, pre_tr, cache["train"]["zA"], pre_he, cache["held"]["zA"][:400], train_bn2=False, dev=DEV
        )
        res_tilt_wt, kl_tilt_wt = ev_test.eval_model(m_tilt_wt, kl_Z=kl_Z, K=K)
        res_tilt_wt.update(info_tw)

        m_tiltbn_wt, info_twb = train_part2_tilt_on_3x3(
            A, D, K, pc_wt, pre_tr, cache["train"]["zA"], pre_he, cache["held"]["zA"][:400], train_bn2=True, dev=DEV
        )
        res_tiltbn_wt, kl_tiltbn_wt = ev_test.eval_model(m_tiltbn_wt, kl_Z=kl_Z, K=K)
        res_tiltbn_wt.update(info_twb)

        # Bootstrap CIs on key dissect questions
        boots = dict(
            cg_vs_flat3x3=S4.paired_boot_diff(kl_cg, kl_3x3_real, kl_Z),
            local_nl_vs_flat3x3=S4.paired_boot_diff(kl_nl, kl_3x3_real, kl_Z),
            W_vs_local_nl=S4.paired_boot_diff(kl_W, kl_nl, kl_Z),
            tilt_real_vs_flat3x3=S4.paired_boot_diff(kl_tilt_real, kl_3x3_real, kl_Z),
            tiltbn_real_vs_flat3x3=S4.paired_boot_diff(kl_tiltbn_real, kl_3x3_real, kl_Z),
            tilt_wt_vs_wt0=S4.paired_boot_diff(kl_tilt_wt, kl_wt0, kl_Z),
            W_vs_tiltbn_real=S4.paired_boot_diff(kl_W, kl_tiltbn_real, kl_Z),
        )

        out["cuts"][cname] = dict(
            n_deleted=len(D), w_source=w_source,
            Z=res_Z,
            best_wt_3x3=res_wt0,
            best_wt_3x3_tilt_only=res_tilt_wt,
            best_wt_3x3_tilt_bn2=res_tiltbn_wt,
            C_spatial_3x3=res_3x3_real,
            C_spatial_3x3_postReLU_perch=res_cg,
            C_spatial_3x3_local_relu_L2=res_nl,
            C_spatial_3x3_tilt_only=res_tilt_real,
            C_spatial_3x3_tilt_bn2=res_tiltbn_real,
            W_ref=res_W,
            cos_W_vs_3x3=cos_W_vs_3x3,
            cos_W_vs_local_nl=cos_W_vs_nl,
            bootstrap=boots,
        )

        print(f"  best_wt_3x3={res_wt0['rec_all']*100:+6.2f}% -> +tilt={res_tilt_wt['rec_all']*100:+6.2f}% (+bn2={res_tiltbn_wt['rec_all']*100:+6.2f}%)", flush=True)
        print(f"  C_sp3x3    ={res_3x3_real['rec_all']*100:+6.2f}% | per-ch postReLU CG={res_cg['rec_all']*100:+6.2f}% (res={res_cg['cg_rel_res']:.1e}) "
              f"| local ReLU L2={res_nl['rec_all']*100:+6.2f}%", flush=True)
        print(f"  C_sp3x3+tilt={res_tilt_real['rec_all']*100:+6.2f}% (+bn2={res_tiltbn_real['rec_all']*100:+6.2f}%) | W_ref={res_W['rec_all']*100:+6.2f}% ({w_source})", flush=True)
        print(f"  Cos(W vs 3x3): weight={cos_W_vs_3x3['weight_cos']:+.3f} | func_pre={cos_W_vs_3x3['func_pre_relu_cos']:+.3f} "
              f"| func_post={cos_W_vs_3x3['func_post_relu_cos']:+.3f} (vs true: W={cos_W_vs_3x3['post_relu_cos_a_vs_true']:+.3f}, 3x3={cos_W_vs_3x3['post_relu_cos_b_vs_true']:+.3f})", flush=True)

    out["elapsed_sec"] = round(time.time() - t0, 1)
    out_path = os.path.join(OUT_DIR, "exp2_dissect_3x3_to_W_gap.json")
    json.dump(out, open(out_path, "w"), indent=1)
    print(f"\nSaved {out_path} in {out['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()

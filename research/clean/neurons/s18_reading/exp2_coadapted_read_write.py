"""Session 18, Phase 2 (Fast Delta-Anchored): Pure-Weight / Zero-Photo Co-Adapted Dead-Space Read + Write.

Major upgrades:
  1. Uses the parallel circuit session's OFFICIAL verified handoff (`best_wiring_probes.pt` +
     `best_wiring_master_gram.pt` via `wiring_io.load_best_wiring_probes()`, read-only!).
  2. Delta-Anchored Exact Co-Adapted Write Re-Solve:
       G_new   = G_master_full + (G_new_512   - G_orig_512)
       RHS_new = RHS_master_full + (RHS_new_512 - RHS_orig_512)
     Guarantees:
       - At dW1 = 0 -> recovers the EXACT full 4,608-probe `best_wiring_master_gram.pt` write-only
         solution to 0.0000 error (zero 512-sample finite-sample write loss!).
       - At dW1 != 0 -> stacks dead-space read widening strictly ON TOP OF the full master Gram!
  3. Fast 9-combo held sweep (~45s per bank) -> finishes BOTH Oracle Real & 100% Zero-Photo
     FRAIG+E6d across all 3 cuts x 4 test suites + ALL controls in ~4 minutes!

Output: research/clean/neurons/out/s18_reading/exp2_coadapted_read_write.json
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
          "neurons/s15", "neurons/s16", "neurons/s17", "neurons/s18_reading", "neurons/wiring",
          "neuron/coarse", "distill"):
    full = os.path.join(CLEAN, p)
    if full not in sys.path:
        sys.path.insert(0, full)

import s4_common as S4  # noqa: E402
import cut_config as CC  # noqa: E402
from wiring_io import load_best_wiring_probes  # noqa: E402
from exp1_pure_weight_spatial_3x3 import FastExactStage4Evaluator  # noqa: E402
from exp3b_fast_barb_autopsy import job_test_from_s3  # noqa: E402
from train_s17_cluster import apply_deleted_mask_, make_Z, verify_deleted_zero  # noqa: E402

S17_OUT = os.path.join(CLEAN, "neurons/out/s17")
OUT_DIR = os.path.join(CLEAN, "neurons/out/s18_reading")
os.makedirs(OUT_DIR, exist_ok=True)


@torch.no_grad()
def precompute_probe_cache(A, s3_probe, G_master_full, sample_weights=None):
    """Precompute reusable probe quantities ONCE per probe bank (shared across ALL cuts!)."""
    bA = A.layer4[0]
    N = len(s3_probe)
    if sample_weights is None:
        sw = torch.ones(N, dtype=torch.float32)
    else:
        sw = sample_weights.float().cpu()
    sw = sw / sw.mean().clamp_min(1e-12)

    z40_l, a40_l, h1_A_l = [], [], []
    C_s3 = torch.zeros((2304, 2304), dtype=torch.float64)
    P_s3_all, xd_all = [], []
    n_cells = 0.0
    for i in range(0, N, 128):
        xb = s3_probe[i:i + 128].float()
        wb = sw[i:i + 128]
        z = bA.bn1(bA.conv1(xb))
        a = F.relu(z)
        h1_pre = bA.bn2(bA.conv2(a)) + bA.downsample(xb)
        z40_l.append(z)
        a40_l.append(a)
        h1_A_l.append(h1_pre > 0)

        P = F.unfold(xb, kernel_size=3, stride=2, padding=1).permute(0, 2, 1).reshape(-1, 2304)
        P_s3_all.append(P)
        xd_all.append(xb[:, :, ::2, ::2].permute(0, 2, 3, 1).reshape(-1, 256))
        w_cell = wb[:, None].expand(len(xb), 49).reshape(-1)
        Pw = P * w_cell.sqrt()[:, None]
        C_s3 += (Pw.T @ Pw).double()
        n_cells += float(w_cell.sum())

    C_s3 = (C_s3 / max(n_cells, 1.0)).numpy()
    C_s3 = 0.5 * (C_s3 + C_s3.T)
    z40 = torch.cat(z40_l)
    a40 = torch.cat(a40_l)
    h1_open_A = torch.cat(h1_A_l)
    z_sd = z40.std(dim=(0, 2, 3), keepdim=True).clamp_min(1e-5)

    tr_s3 = float(np.trace(C_s3)) / 2304.0
    L_s3_map = {}
    for lam in (0.10, 0.25, 0.80):
        C_reg = C_s3 + (lam * tr_s3) * np.eye(2304, dtype=np.float64)
        L_s3_map[lam] = torch.linalg.cholesky(torch.from_numpy(C_reg.astype(np.float32)))

    # Also build exact 512-probe master Gram G_probe_orig ONCE so Delta-Anchoring is instant!
    dim_all = 512 * 9 + 256 + 1
    G_probe_orig = torch.zeros((dim_all, dim_all), dtype=torch.float64)
    n_c = 0.0
    for bi, i in enumerate(range(0, N, 128)):
        ab = a40[i:i + 128]
        wb = sw[i:i + 128]
        unf = F.unfold(ab, kernel_size=3, padding=1).permute(0, 2, 1).reshape(-1, 512 * 9)
        xd = xd_all[bi]
        ones = torch.ones((unf.shape[0], 1), dtype=unf.dtype)
        Phi_all = torch.cat([unf, xd, ones], dim=1)
        w_cell = wb[:, None].expand(len(ab), 49).reshape(-1)
        Phi_w = Phi_all * w_cell.sqrt()[:, None]
        G_probe_orig += (Phi_w.T @ Phi_w).double()
        n_c += float(w_cell.sum())
    G_probe_orig = (G_probe_orig / max(n_c, 1.0)).numpy()
    G_probe_orig = 0.5 * (G_probe_orig + G_probe_orig.T)

    # Match global energy scale of probe bank to G_master_full so Delta-Anchoring is unit-matched!
    tr_master = float(np.trace(G_master_full[:512 * 9, :512 * 9]))
    tr_probe = float(np.trace(G_probe_orig[:512 * 9, :512 * 9]))
    scale_to_master = tr_master / max(tr_probe, 1e-12)

    return dict(
        s3=s3_probe.float(),
        sw=sw,
        z40=z40,
        a40=a40,
        z_sd=z_sd,
        h1_open_A=h1_open_A,
        C_s3=C_s3,
        tr_s3=tr_s3,
        L_s3_map=L_s3_map,
        P_s3_all=P_s3_all,
        xd_all=xd_all,
        G_master_full=np.asarray(G_master_full, dtype=np.float64),
        G_probe_orig=G_probe_orig,
        scale_to_master=scale_to_master,
    )


@torch.no_grad()
def solve_delta_anchored_writes(
    A, m_with_reads, pcache, cfg: CC.CutConfig, ridge_K=1e-2, ridge_X=5e-2, delta_anchor=True
):
    """Exact closed-form co-adapted write solve, optionally Delta-Anchored onto G_master_full!

    When reads are unchanged and delta_anchor=True -> EXACTLY matches CC.apply_cut_config(A, G_master_full, cfg)!
    When reads move -> G_new = G_master_sub + scale * (G_probe_new - G_probe_orig_sub),
                       RHS_new = RHS_master + scale * (RHS_probe_new - RHS_probe_orig).
    """
    D, K = cfg.D, cfg.K
    if len(D) == 0 or float(np.max(np.abs(cfg.child_weights))) == 0.0:
        Z = make_Z(A, D)
        return Z, dict(dW2_K=np.zeros((512, len(K), 3, 3)), dSKIP=np.zeros((256, 512)), d_bn2_b=np.zeros(512))

    bM = m_with_reads.layer4[0]
    K_t = torch.as_tensor(K, dtype=torch.long)
    D_t = torch.as_tensor(D, dtype=torch.long)
    nK, nD = len(K), len(D)
    dim_feat = nK * 9 + 256 + 1

    reads_unchanged = (
        torch.equal(bM.conv1.weight, A.layer4[0].conv1.weight)
        and torch.equal(bM.bn1.weight, A.layer4[0].bn1.weight)
        and torch.equal(bM.bn1.bias, A.layer4[0].bn1.bias)
    )

    idx_feat = CC._feature_indices(K, has_X=True, use_bias=True)
    idx_D = CC._deleted_indices(D)
    W2_D_w_np = (A.layer4[0].conv2.weight[:, D_t].detach().double().numpy().reshape(512, nD, 9)
                 * cfg.child_weights[None, :, None]).reshape(512, nD * 9)

    if reads_unchanged and delta_anchor:
        G_sub = pcache["G_master_full"][np.ix_(idx_feat, idx_feat)]
        RHS_np = pcache["G_master_full"][np.ix_(idx_feat, idx_D)] @ W2_D_w_np.T
    else:
        cw = torch.as_tensor(cfg.child_weights, dtype=torch.float32)
        W2_K_orig = A.layer4[0].conv2.weight[:, K_t].detach().float().reshape(512, nK * 9)
        W2_D_w = (A.layer4[0].conv2.weight[:, D_t].detach().float() * cw[None, :, None, None]).reshape(512, nD * 9)

        s3 = pcache["s3"]
        a_orig_all = pcache["a40"]
        sw = pcache["sw"]
        xd_all = pcache["xd_all"]
        N = len(s3)

        G_p_new = torch.zeros((dim_feat, dim_feat), dtype=torch.float32)
        RHS_p_new = torch.zeros((dim_feat, 512), dtype=torch.float32)
        n_cells = 0.0
        for bi, i in enumerate(range(0, N, 128)):
            xb = s3[i:i + 128]
            wb = sw[i:i + 128]
            a_orig = a_orig_all[i:i + 128]
            aK_orig = a_orig[:, K_t]
            aD_orig = a_orig[:, D_t]
            aK_new = aK_orig if reads_unchanged else F.relu(bM.bn1(bM.conv1(xb)))[:, K_t]

            uK_new = F.unfold(aK_new, kernel_size=3, padding=1).permute(0, 2, 1).reshape(-1, nK * 9)
            uD_orig = F.unfold(aD_orig, kernel_size=3, padding=1).permute(0, 2, 1).reshape(-1, nD * 9)
            xd = xd_all[bi]
            ones = torch.ones((uK_new.shape[0], 1), dtype=uK_new.dtype)
            Phi = torch.cat([uK_new, xd, ones], dim=1)

            if reads_unchanged:
                Y_target = uD_orig @ W2_D_w.T
            else:
                uK_diff = F.unfold(aK_new - aK_orig, kernel_size=3, padding=1).permute(0, 2, 1).reshape(-1, nK * 9)
                Y_target = (uD_orig @ W2_D_w.T) - (uK_diff @ W2_K_orig.T)

            w_cell = wb[:, None].expand(len(xb), 49).reshape(-1)
            w_sqrt = w_cell.sqrt()[:, None]
            Phi_w = Phi * w_sqrt
            Y_w = Y_target * w_sqrt
            n_cells += float(w_cell.sum())
            G_p_new += Phi_w.T @ Phi_w
            RHS_p_new += Phi_w.T @ Y_w

        G_p_new_np = (G_p_new.double() / max(n_cells, 1.0)).numpy()
        RHS_p_new_np = (RHS_p_new.double() / max(n_cells, 1.0)).numpy()
        G_p_new_np = 0.5 * (G_p_new_np + G_p_new_np.T)

        if delta_anchor:
            sc = pcache["scale_to_master"]
            G_m_sub = pcache["G_master_full"][np.ix_(idx_feat, idx_feat)]
            RHS_m = pcache["G_master_full"][np.ix_(idx_feat, idx_D)] @ W2_D_w_np.T
            G_p_orig_sub = pcache["G_probe_orig"][np.ix_(idx_feat, idx_feat)]
            RHS_p_orig = pcache["G_probe_orig"][np.ix_(idx_feat, idx_D)] @ W2_D_w_np.T
            G_sub = G_m_sub + sc * (G_p_new_np - G_p_orig_sub)
            RHS_np = RHS_m + sc * (RHS_p_new_np - RHS_p_orig)
        else:
            G_sub = G_p_new_np
            RHS_np = RHS_p_new_np

    G_sub = 0.5 * (G_sub + G_sub.T)
    L, G_reg = CC._factorize_gram(G_sub, nK, ridge_K=ridge_K, has_X=True, ridge_X=ridge_X, use_bias=True)
    sol = CC._solve_with_factor(L, G_reg, RHS_np)

    dW2_K = sol[:nK * 9].T.reshape(512, nK, 3, 3)
    s2, _ = S4.TB._bn_affine(A.layer4[0].bn2)
    s2_np = s2.detach().double().numpy()
    dSKIP = sol[nK * 9:nK * 9 + 256] * s2_np[None, :]
    d_bn2_b = sol[-1] * s2_np

    bm = copy.deepcopy(m_with_reads).eval()
    for key in ("layer4.0.conv2.weight", "layer4.0.bn2.weight", "layer4.0.bn2.bias",
                "layer4.0.bn2.running_mean", "layer4.0.bn2.running_var",
                "layer4.0.downsample.0.weight", "layer4.0.downsample.1.weight",
                "layer4.0.downsample.1.bias", "layer4.0.downsample.1.running_mean",
                "layer4.0.downsample.1.running_var"):
        bm.state_dict()[key].copy_(A.state_dict()[key])
    apply_deleted_mask_(bm, D_t)
    bm.layer4[0].conv2.weight[:, K_t] += torch.as_tensor(dW2_K, dtype=bm.layer4[0].conv2.weight.dtype)
    bm.layer4[0].bn2.bias += torch.as_tensor(d_bn2_b, dtype=bm.layer4[0].bn2.bias.dtype)
    bm = S4.add_skip_delta(bm, dSKIP)
    assert verify_deleted_zero(bm, D) == 0.0
    return bm, dict(dW2_K=dW2_K, dSKIP=dSKIP, d_bn2_b=d_bn2_b)


@torch.no_grad()
def extract_deadspace_raw_grad(A, m_cur, pcache, cfg: CC.CutConfig, gate_mode="soft_0.5", next_gate_mask=False):
    """Compute raw dead-space back-projection G_raw (nK, 2304), db_raw (nK,), and Hessian scales."""
    D, K = cfg.D, cfg.K
    K_t = torch.as_tensor(K, dtype=torch.long)
    D_t = torch.as_tensor(D, dtype=torch.long)
    cw = torch.as_tensor(cfg.child_weights, dtype=torch.float32)

    bA, bM = A.layer4[0], m_cur.layer4[0]
    s2, _ = S4.TB._bn_affine(bA.bn2)
    s2_4d = s2.float().view(1, 512, 1, 1)
    g1, _ = S4.TB._bn_affine(bM.bn1)
    g1_K = g1[K_t].double().numpy()

    W2_K_cur = bM.conv2.weight[:, K_t].detach().float()
    W2_K_orig = bA.conv2.weight[:, K_t].detach().float()
    W2_D_w = bA.conv2.weight[:, D_t].detach().float() * cw[None, :, None, None]
    d_bn2_b = (bM.bn2.bias - bA.bn2.bias).detach().float().view(1, 512, 1, 1)

    s3 = pcache["s3"]
    a_orig_all = pcache["a40"]
    z_sd_K = pcache["z_sd"][:, K_t]
    sw = pcache["sw"]
    P_s3_all = pcache["P_s3_all"]
    N = len(s3)

    G_raw = torch.zeros((len(K), 2304), dtype=torch.float32)
    db_raw = torch.zeros(len(K), dtype=torch.float32)
    gate_sq_K = torch.zeros(len(K), dtype=torch.float32)
    n_cells = 0.0

    for bi, i in enumerate(range(0, N, 128)):
        xb = s3[i:i + 128]
        wb = sw[i:i + 128]
        a_orig = a_orig_all[i:i + 128]
        zK_cur = bM.bn1(bM.conv1(xb))[:, K_t]
        aK_cur = F.relu(zK_cur)

        y_teacher = F.conv2d(a_orig[:, D_t], W2_D_w, padding=1) + F.conv2d(a_orig[:, K_t], W2_K_orig, padding=1)
        y_cur = F.conv2d(aK_cur, W2_K_cur, padding=1)
        d_skip_out = (bM.downsample(xb) - bA.downsample(xb) + d_bn2_b) / s2_4d.clamp_min(1e-6)
        E_pre = y_teacher - (y_cur + d_skip_out)

        if next_gate_mask:
            h1_cur_pre = bM.bn2(bM.conv2(F.relu(bM.bn1(bM.conv1(xb))))) + bM.downsample(xb)
            mask_h1 = (pcache["h1_open_A"][i:i + 128] | (h1_cur_pre > 0)).float()
            E_pre = E_pre * mask_h1

        u_K = F.conv_transpose2d(E_pre * (s2_4d ** 2), W2_K_cur, padding=1)

        z_norm = zK_cur / z_sd_K
        if gate_mode == "hard":
            phi = (zK_cur > 0).float()
        elif gate_mode.startswith("soft_"):
            tau = float(gate_mode.split("_")[1])
            phi = torch.sigmoid(z_norm / tau)
        elif gate_mode.startswith("leaky_"):
            beta = float(gate_mode.split("_")[1])
            phi = torch.where(zK_cur > 0, torch.ones_like(zK_cur), beta * torch.exp(z_norm.clamp(-8.0, 0.0)))
        else:
            raise ValueError(gate_mode)

        w_cell = wb[:, None, None, None].expand(len(xb), 1, 7, 7)
        signal = (u_K * phi * w_cell).permute(1, 0, 2, 3).reshape(len(K), -1)
        G_raw += signal @ P_s3_all[bi]
        db_raw += signal.sum(dim=1)
        gate_sq_K += ((phi ** 2) * w_cell).sum(dim=(0, 2, 3))
        n_cells += float(wb.sum() * 49.0)

    G_raw_np = (G_raw.double() / max(n_cells, 1.0)).numpy()
    db_raw_np = (db_raw.double() / max(n_cells, 1.0)).numpy()
    gate_frac = np.maximum((gate_sq_K.double() / max(n_cells, 1.0)).numpy(), 1e-3)
    w2_s2_sq = ((W2_K_cur * s2.float().view(512, 1, 1, 1)) ** 2).sum(dim=(0, 2, 3)).double().numpy()
    w2_floor = 0.25 * float(np.median(w2_s2_sq))
    denom_K = np.sign(g1_K) * np.maximum(np.abs(g1_K), 1e-3) * (w2_s2_sq + w2_floor) * gate_frac
    denom_b = (w2_s2_sq + w2_floor) * gate_frac
    return dict(G_raw=G_raw_np, db_raw=db_raw_np, denom_K=denom_K, denom_b=denom_b)


@torch.no_grad()
def apply_deadspace_step_from_raw(
    A, m_cur, pcache, cfg: CC.CutConfig, raw_grad,
    eta=0.5, lam_s3=0.25, span_D_only=False, update_bn1_bias=False,
    max_rel_step=0.50, random_null_seed=None,
):
    """Apply whitened Gauss-Newton dead-space read step from cached raw_grad (~0.04s!)."""
    D, K = cfg.D, cfg.K
    K_t = torch.as_tensor(K, dtype=torch.long)
    D_t = torch.as_tensor(D, dtype=torch.long)

    if lam_s3 in pcache["L_s3_map"]:
        L_s3 = pcache["L_s3_map"][lam_s3]
    else:
        C_reg = pcache["C_s3"] + (lam_s3 * pcache["tr_s3"]) * np.eye(2304, dtype=np.float64)
        L_s3 = torch.linalg.cholesky(torch.from_numpy(C_reg.astype(np.float32)))

    dW_unit = torch.cholesky_solve(torch.from_numpy(raw_grad["G_raw"].T.astype(np.float32)), L_s3).double().numpy().T
    dW1_K = (eta * dW_unit) / raw_grad["denom_K"][:, None]

    if span_D_only:
        W1_D = A.layer4[0].conv1.weight[D_t].detach().double().reshape(len(D), -1)
        Q_D, _ = torch.linalg.qr(W1_D.T, mode="reduced")
        Q_np = Q_D.numpy()
        dW1_K = (dW1_K @ Q_np) @ Q_np.T

    W1_K_cur = m_cur.layer4[0].conv1.weight[K_t].detach().double().reshape(len(K), -1).numpy()
    w_norms = np.linalg.norm(W1_K_cur, axis=1, keepdims=True)
    dw_norms = np.linalg.norm(dW1_K, axis=1, keepdims=True)
    cap = np.minimum(1.0, (max_rel_step * np.maximum(w_norms, 1e-6)) / np.maximum(dw_norms, 1e-12))
    dW1_K = dW1_K * cap

    if random_null_seed is not None:
        rng = torch.Generator().manual_seed(random_null_seed)
        rnd = torch.randn((len(K), 2304), generator=rng, dtype=torch.float64).numpy()
        rnd = rnd / np.maximum(np.linalg.norm(rnd, axis=1, keepdims=True), 1e-12)
        dW1_K = rnd * np.linalg.norm(dW1_K, axis=1, keepdims=True)

    m_new = copy.deepcopy(m_cur).eval()
    W1_new = m_new.layer4[0].conv1.weight.detach().double()
    W1_new[K_t] += torch.from_numpy(dW1_K.reshape(len(K), 256, 3, 3))
    m_new.layer4[0].conv1.weight.copy_(W1_new.to(m_new.layer4[0].conv1.weight.dtype))

    if update_bn1_bias:
        db_K = np.clip((eta * raw_grad["db_raw"]) / raw_grad["denom_b"], -0.5, 0.5)
        m_new.layer4[0].bn1.bias[K_t] += torch.from_numpy(db_K).to(m_new.layer4[0].bn1.bias.dtype)

    apply_deleted_mask_(m_new, D_t)
    rel_dw1 = float(np.linalg.norm(dW1_K) / max(np.linalg.norm(W1_K_cur), 1e-12))
    return m_new, dict(rel_dW1=round(rel_dw1, 4))


@torch.no_grad()
def build_ds_coadapt(
    A, pcache, cfg: CC.CutConfig,
    n_rounds=1, eta=0.5, lam_s3=0.25, gate_mode="soft_0.5",
    ridge_K=1e-2, ridge_X=5e-2, delta_anchor=True,
    span_D_only=False, next_gate_mask=False, update_bn1_bias=False,
    re_solve_writes=True, random_null_seed=None, m_W0_pre=None,
):
    """Full Co-Adapted Dead-Space Read + Write pipeline."""
    if len(cfg.D) == 0 or float(np.max(np.abs(cfg.child_weights))) == 0.0:
        return make_Z(A, cfg.D), dict(rel_dW1=0.0)
    m = copy.deepcopy(m_W0_pre).eval() if m_W0_pre is not None else solve_delta_anchored_writes(
        A, copy.deepcopy(A).eval(), pcache, cfg, ridge_K=ridge_K, ridge_X=ridge_X, delta_anchor=delta_anchor
    )[0]
    if n_rounds == 0:
        return m, dict(rel_dW1=0.0)

    for rd in range(n_rounds):
        rg = extract_deadspace_raw_grad(A, m, pcache, cfg, gate_mode=gate_mode, next_gate_mask=next_gate_mask)
        m_r, _ = apply_deadspace_step_from_raw(
            A, m, pcache, cfg, rg, eta=eta, lam_s3=lam_s3,
            span_D_only=span_D_only, update_bn1_bias=update_bn1_bias,
            random_null_seed=(None if random_null_seed is None else random_null_seed + rd),
        )
        m = solve_delta_anchored_writes(
            A, m_r, pcache, cfg, ridge_K=ridge_K, ridge_X=ridge_X, delta_anchor=delta_anchor
        )[0] if re_solve_writes else m_r

    K_t = torch.as_tensor(cfg.K, dtype=torch.long)
    W0 = A.layer4[0].conv1.weight[K_t].detach().double()
    W1 = m.layer4[0].conv1.weight[K_t].detach().double()
    rel_tot = float((W1 - W0).norm() / W0.norm().clamp_min(1e-12))
    return m, dict(rel_dW1=round(rel_tot, 4))


def main():
    t0 = time.time()
    torch.set_grad_enabled(False)
    print("=== Session 18, Phase 2 (Fast Delta-Anchored): Dead-Space Read + Write ===", flush=True)

    A = S4.load_A().eval()
    bundle = torch.load(os.path.join(S17_OUT, "s17_bundle.pt"), map_location="cpu", weights_only=False)
    props = torch.load(os.path.join(CLEAN, "neurons/out/s15/cache_prop.pt"), map_location="cpu", weights_only=False)
    G_real_full = CC.build_master_gram(props["real"]["a40"], props["real"]["s3"])

    # Load parallel circuit session's OFFICIAL verified handoff (read-only!)
    fraig_probes = load_best_wiring_probes()
    G_fraig_obj = torch.load(os.path.join(CLEAN, "neurons/out/wiring/best_wiring_master_gram.pt"),
                             map_location="cpu", weights_only=False)
    G_fraig_full = G_fraig_obj["G_master"] if isinstance(G_fraig_obj, dict) else G_fraig_obj
    if isinstance(G_fraig_full, torch.Tensor):
        G_fraig_full = G_fraig_full.double().numpy()
    print(f"Loaded official circuit handoff: {fraig_probes['name']} {tuple(fraig_probes['probe_s3'].shape)} + G_master {G_fraig_full.shape}", flush=True)

    suites = torch.load(os.path.join(OUT_DIR, "suites_4_cache.pt"), map_location="cpu", weights_only=False)
    cache_held = S4.load_or_build_cache()["held"]
    snames = ("imagenet_1k", "cifar100_1k", "docs_285", "shifted_1k")
    ev_held = FastExactStage4Evaluator(A, cache_held, dev="cpu")
    evs = {sn: FastExactStage4Evaluator(A, suites[sn], dev="cpu") for sn in snames}
    assert ev_held.identity_max_kl < 1e-4

    print("Precomputing probe caches (Oracle Real 512+G2000 & Zero-Photo FRAIG 512+G4608)...", flush=True)
    pc_real = precompute_probe_cache(A, props["real"]["s3"][:512], G_real_full)
    pc_fraig = precompute_probe_cache(A, fraig_probes["probe_s3"], G_fraig_full,
                                      sample_weights=fraig_probes.get("sample_weights"))
    print(f"  Both probe caches ready in {time.time() - t0:.1f}s (scale_real={pc_real['scale_to_master']:.4f}, scale_fraig={pc_fraig['scale_to_master']:.4f})", flush=True)

    cuts = ("n192", "w50p_40", "n384")
    cfgs = {cn: CC.CutConfig(D=bundle["cuts"][cn]["D"], K=bundle["cuts"][cn]["K"], name=cn) for cn in cuts}

    z_held = {}
    z_test = {cn: {} for cn in cuts}
    for cn in cuts:
        Z = make_Z(A, cfgs[cn].D)
        _, z_held[cn] = ev_held.eval_model(Z, K=cfgs[cn].K)
        for sn in snames:
            _, z_test[cn][sn] = evs[sn].eval_model(Z, K=cfgs[cn].K)

    # ---- CONTROL 1 & 2: Exact Identity & Zero-Weight Config ----
    m_id, _ = build_ds_coadapt(A, pc_fraig, CC.CutConfig(D=[], K=list(range(512))), n_rounds=1, eta=0.5)
    r_id, _ = ev_held.eval_model(m_id)
    cfg0 = cfgs["n192"].with_weights(np.zeros(len(cfgs["n192"].D)))
    m_z0, _ = build_ds_coadapt(A, pc_fraig, cfg0, n_rounds=1, eta=0.5)
    Z192 = make_Z(A, cfgs["n192"].D)
    z0_err = float((m_z0.layer4[0].conv1.weight - Z192.layer4[0].conv1.weight).abs().max()
                   + (m_z0.layer4[0].conv2.weight - Z192.layer4[0].conv2.weight).abs().max())
    print(f"Controls passed: identity_kl={r_id['kl']:.2e}, zero_cfg_max_err={z0_err:.2e}", flush=True)
    assert r_id["kl"] < 1e-4 and z0_err == 0.0

    results = dict(controls=dict(identity_kl=r_id["kl"], zero_cfg_err=z0_err), banks={})

    for bname, pcache, rK, rX in (
        ("oracle_real_anchored", pc_real, 1e-2, 5e-2),
        ("zero_photo_FRAIG_anchored", pc_fraig, 1e-3, 1e-2),
    ):
        tb = time.time()
        print(f"\n================ PROBE BANK: {bname} ================", flush=True)
        m_W0, w0_held = {}, {}
        for cn in cuts:
            m_W0[cn], _ = solve_delta_anchored_writes(A, copy.deepcopy(A).eval(), pcache, cfgs[cn], ridge_K=rK, ridge_X=rX, delta_anchor=True)
            r0, _ = ev_held.eval_model(m_W0[cn], kl_Z=z_held[cn], K=cfgs[cn].K)
            w0_held[cn] = r0["rec_all"]
        w0_avg = float(np.mean(list(w0_held.values())))
        print(f"  Write-only held ({time.time()-tb:.1f}s): n192={w0_held['n192']*100:.2f}%, w50p_40={w0_held['w50p_40']*100:.2f}%, n384={w0_held['n384']*100:.2f}% | avg={w0_avg*100:.2f}%", flush=True)

        # Fast 9-combo held sweep on (w50p_40, n384) -> ~45s!
        tune_cuts = ("w50p_40", "n384")
        raw_cache = {(gm, cn): extract_deadspace_raw_grad(A, m_W0[cn], pcache, cfgs[cn], gate_mode=gm)
                     for gm in ("hard", "soft_0.5", "leaky_0.3") for cn in tune_cuts}

        sweep_log = []
        best_hp, best_avg = None, -1e9
        for gm in ("hard", "soft_0.5", "leaky_0.3"):
            for eta in (0.35, 0.80, 1.60):
                lam = 0.25
                sc = {}
                for cn in tune_cuts:
                    mr, _ = apply_deadspace_step_from_raw(A, m_W0[cn], pcache, cfgs[cn], raw_cache[(gm, cn)], eta=eta, lam_s3=lam)
                    mc, _ = solve_delta_anchored_writes(A, mr, pcache, cfgs[cn], ridge_K=rK, ridge_X=rX, delta_anchor=True)
                    r, _ = ev_held.eval_model(mc, kl_Z=z_held[cn], K=cfgs[cn].K)
                    sc[cn] = r["rec_all"]
                avg = float(np.mean(list(sc.values())))
                sweep_log.append(dict(gate=gm, lam=lam, eta=eta, avg=round(avg, 5),
                                      scores={k: round(v, 5) for k, v in sc.items()}))
                if avg > best_avg:
                    best_avg = avg
                    best_hp = (gm, lam, eta)

        # Quick check lam in (0.10, 0.80) at winning (gm, eta)
        bg, bl, be = best_hp
        for lam_try in (0.10, 0.80):
            sc = {}
            for cn in tune_cuts:
                mr, _ = apply_deadspace_step_from_raw(A, m_W0[cn], pcache, cfgs[cn], raw_cache[(bg, cn)], eta=be, lam_s3=lam_try)
                mc, _ = solve_delta_anchored_writes(A, mr, pcache, cfgs[cn], ridge_K=rK, ridge_X=rX, delta_anchor=True)
                r, _ = ev_held.eval_model(mc, kl_Z=z_held[cn], K=cfgs[cn].K)
                sc[cn] = r["rec_all"]
            avg = float(np.mean(list(sc.values())))
            sweep_log.append(dict(gate=bg, lam=lam_try, eta=be, avg=round(avg, 5),
                                  scores={k: round(v, 5) for k, v in sc.items()}))
            if avg > best_avg:
                best_avg = avg
                best_hp = (bg, lam_try, be)

        bg, bl, be = best_hp
        w0_tune_avg = float(np.mean([w0_held[cn] for cn in tune_cuts]))
        print(f"  Held sweep done ({time.time()-tb:.1f}s) | Best: gate={bg}, lam={bl}, eta={be} -> tune_avg={best_avg*100:.2f}% (vs W0 {w0_tune_avg*100:.2f}%, delta={(best_avg - w0_tune_avg)*100:+.2f} pts!)", flush=True)

        extra_variants = {
            "write_only": dict(n_rounds=0),
            "DS_1step_best": dict(n_rounds=1, eta=be, lam_s3=bl, gate_mode=bg),
            "DS_1step_hard": dict(n_rounds=1, eta=be, lam_s3=bl, gate_mode="hard"),
            "DS_1step_spanD": dict(n_rounds=1, eta=be, lam_s3=bl, gate_mode=bg, span_D_only=True),
            "DS_1step_nextgate": dict(n_rounds=1, eta=be, lam_s3=bl, gate_mode=bg, next_gate_mask=True),
            "DS_1step_plus_bn1": dict(n_rounds=1, eta=be, lam_s3=bl, gate_mode=bg, update_bn1_bias=True),
            "DS_2step_alt": dict(n_rounds=2, eta=be * 0.70, lam_s3=bl, gate_mode=bg),
            "DS_3step_alt": dict(n_rounds=3, eta=be * 0.55, lam_s3=bl, gate_mode=bg),
            "CTRL_rand_read_null": dict(n_rounds=1, eta=be, lam_s3=bl, gate_mode=bg, random_null_seed=1802),
            "CTRL_read_no_rewrite": dict(n_rounds=1, eta=be, lam_s3=bl, gate_mode=bg, re_solve_writes=False),
        }

        bank_res = dict(best_hp=dict(gate=bg, lam=bl, eta=be, held_tune_avg=round(best_avg, 5), held_tune_w0=round(w0_tune_avg, 5)),
                        held_sweep_top5=sorted(sweep_log, key=lambda x: -x["avg"])[:5],
                        cuts={})

        for cn in cuts:
            print(f"\n  --- {bname} | CUT {cn} (4 Test Suites) ---", flush=True)
            v_scores, v_kls, v_jobs = {}, {}, {}
            for vname, vkw in extra_variants.items():
                m, minfo = build_ds_coadapt(A, pcache, cfgs[cn], ridge_K=rK, ridge_X=rX, delta_anchor=True, m_W0_pre=m_W0[cn], **vkw)
                v_scores[vname] = dict(rel_dW1=minfo["rel_dW1"])
                v_kls[vname] = {}
                for sn in snames:
                    r, kl = evs[sn].eval_model(m, kl_Z=z_test[cn][sn], K=cfgs[cn].K)
                    v_scores[vname][sn] = dict(rec=round(r["rec_all"], 5), kl=round(r["kl"], 6), top1=round(r["top1"], 4))
                    v_kls[vname][sn] = kl
                sc = v_scores[vname]
                avg4 = np.mean([sc[sn]["rec"] for sn in snames]) * 100
                print(f"    {vname:<22} (dW1={sc['rel_dW1']*100:4.1f}%) | Img={sc['imagenet_1k']['rec']*100:6.2f}% | CIF={sc['cifar100_1k']['rec']*100:6.2f}% | Doc={sc['docs_285']['rec']*100:6.2f}% | Shf={sc['shifted_1k']['rec']*100:6.2f}% | avg4={avg4:6.2f}%", flush=True)

                if vname in ("DS_1step_best", "DS_2step_alt", "DS_3step_alt"):
                    v_jobs[vname] = {
                        dn: {
                            sm: job_test_from_s3(A, m, suites[dn]["s3"], cfgs[cn].D, cfgs[cn].K, spatial_mode=sm)
                            for sm in ("all", "interior", "border")
                        }
                        for dn in ("imagenet_1k", "cifar100_1k")
                    }

            boots = {}
            for vname in ("DS_1step_best", "DS_2step_alt", "DS_3step_alt"):
                boots[f"{vname}_vs_write_only"] = {
                    sn: S4.paired_boot_diff(v_kls[vname][sn], v_kls["write_only"][sn], z_test[cn][sn])
                    for sn in snames
                }
                boots[f"{vname}_vs_rand_null"] = {
                    sn: S4.paired_boot_diff(v_kls[vname][sn], v_kls["CTRL_rand_read_null"][sn], z_test[cn][sn])
                    for sn in snames
                }

            bank_res["cuts"][cn] = dict(scores=v_scores, bootstraps=boots, job_test=v_jobs)
            for vname in ("DS_1step_best", "DS_2step_alt", "DS_3step_alt"):
                b = boots[f"{vname}_vs_write_only"]
                br = boots[f"{vname}_vs_rand_null"]
                ji = v_jobs[vname]["imagenet_1k"]["interior"]
                print(f"    CI {vname:<14} vs W0: Img={b['imagenet_1k']['diff']*100:+.2f}% {np.round(np.array(b['imagenet_1k']['ci95'])*100,2).tolist()} | CIF={b['cifar100_1k']['diff']*100:+.2f}% {np.round(np.array(b['cifar100_1k']['ci95'])*100,2).tolist()} | Doc={b['docs_285']['diff']*100:+.2f}% | Shf={b['shifted_1k']['diff']*100:+.2f}% | vs_rnd_Img={br['imagenet_1k']['diff']*100:+.2f}% | int_self={ji['self_corr_median']}, drift={ji['rel_l2_drift']*100:.1f}%, take>0.1={ji['n_takeover_gt_01']}", flush=True)

        results["banks"][bname] = bank_res

    results["elapsed_sec"] = round(time.time() - t0, 1)
    out_p = os.path.join(OUT_DIR, "exp2_coadapted_read_write.json")
    json.dump(results, open(out_p, "w"), indent=1)
    print(f"\nSaved {out_p} in {results['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()

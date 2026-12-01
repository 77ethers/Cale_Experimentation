"""Experiment 1 (Session 14 — Milestone 1): Autopsy of Stage-4 Parent->Children Gap
(Pure-Weight TwinRival vs. Real-Data LS C vs. Trained W/L/R4 on oc_ladder n11, n64, n192, n384).

Strict Milestone-1 scope: ONLY ResNet-18 Stage-4 layer4.0 single-layer cuts (zero multi-layer cuts).
Reuses cached Stage-3 features (`s10/cache_s3.pt`) and already-saved oc_ladder checkpoints.

Answers three concrete questions:
  1. Apples-to-apples leaderboard on identical 1,000 test photos (exact state_dict patching incl. fc.bias).
  2. Half A (Pure-Weight Tool_B / TwinRival -> Real-Data LS C):
     - Matrix fidelity of pure-weight Cov_A / M2_A vs. generic-input M2_gen vs. real-photo M2_real.
     - One-ingredient-at-a-time bridge (Cov vs M2, ridge sweep, wt -> gen -> real, +downsample +bias oracle).
  3. Half B (Saved C.pt -> Saved W.pt, zero retraining):
     - bn2.weight & bn2.bias grafting between C and W.
     - Subspace & 3x3 spatial projection of W's conv2[:, K] delta (scalar fold vs per-tap D vs full 3x3).
     - Exact 3x3 spatial-conv least-squares (C_spatial_3x3) & post-ReLU-gated LS (C_post_relu).
     - Weight-space cosines among TwinRival, C, W, WC, R4.

Outputs: research/clean/neurons/out/s14/exp1_dissect.json
"""
import copy
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

CLEAN = "/Users/shonusengupta/Cale_Experimentation/research/clean"
for p in ("neurons/s10", "neurons/s11", "neurons/s12", "neurons/s13"):
    sys.path.insert(0, os.path.join(CLEAN, p))

import s4_common as S4  # noqa: E402
import s12_common as S12  # noqa: E402
from exp1_pure_weight_multiparent import fold_K_writes  # noqa: E402
from exp1_pure_weight_twin_rival import (  # noqa: E402
    build_matched_stage3_layer40_stats,
    build_twin_rival_model,
    solve_l1_parents_matched,
)

torch.set_grad_enabled(False)
OUT_DIR = os.path.join(CLEAN, "neurons/out/s14")
os.makedirs(OUT_DIR, exist_ok=True)
rng = np.random.default_rng(1401)


class ExactStage4Evaluator:
    """Exact Stage-4 evaluator patching ALL layer4 + fc state_dict tensors (params + buffers + fc.bias)."""

    def __init__(self, A, split_dict, bs=250):
        self.split_dict = split_dict
        self.bs = bs
        self.s3 = split_dict["s3"].float()
        self.m = copy.deepcopy(A).cpu().eval()
        self.keys = [k for k in self.m.state_dict().keys() if k.startswith("layer4.") or k.startswith("fc.")]
        self.orig = {k: self.m.state_dict()[k].detach().clone() for k in self.keys}
        # Reference kept activations on first 200 photos for drift check
        s3_sub = self.s3[:200]
        self.s3_sub = s3_sub
        self.a40_ref = F.relu(self.m.layer4[0].bn1(self.m.layer4[0].conv1(s3_sub)))
        _, kl_id = self._run(kl_Z=None)
        self.identity_max_kl = float(kl_id.max())

    @torch.no_grad()
    def _run(self, kl_Z=None, K=None):
        zs = []
        for i in range(0, len(self.s3), self.bs):
            h = self.m.layer4(self.s3[i:i + self.bs])
            zs.append(self.m.fc(torch.flatten(self.m.avgpool(h), 1)).float())
        z = torch.cat(zs)
        zA = self.split_dict["zA"]
        kl = S4.kl_rows(zA, z).numpy().astype(np.float64)
        lab = self.split_dict["labels"]
        pred = z.argmax(1).numpy()
        predA = zA.argmax(1).numpy()
        res = dict(
            kl=round(float(kl.mean()), 6),
            top1=round(float((pred == lab).mean()), 4),
            agree=round(float((pred == predA).mean()), 4),
        )
        if kl_Z is not None:
            res["rec_all"] = round(float(1.0 - kl.mean() / max(kl_Z.mean(), 1e-12)), 5)
        if K is not None:
            a40_m = F.relu(self.m.layer4[0].bn1(self.m.layer4[0].conv1(self.s3_sub)))[:, K]
            ref_k = self.a40_ref[:, K]
            rms = max(float(ref_k.pow(2).mean().sqrt()), 1e-12)
            res["kept_l40_drift"] = round(float((a40_m - ref_k).pow(2).mean().sqrt() / rms), 5)
        return res, kl

    @torch.no_grad()
    def eval_model(self, bm, kl_Z=None, K=None):
        cur = self.m.state_dict()
        src = bm.state_dict()
        modified = []
        try:
            for k in self.keys:
                if not torch.equal(cur[k], src[k]):
                    cur[k].copy_(src[k])
                    modified.append(k)
            return self._run(kl_Z=kl_Z, K=K)
        finally:
            for k in modified:
                cur[k].copy_(self.orig[k])


def load_oc_model(A, n, tag):
    path = os.path.join(CLEAN, f"onecoarse/results/oc_ladder/n{n}/{tag}.pt")
    if not os.path.exists(path):
        return None
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = copy.deepcopy(A).cpu().eval()
    m.load_state_dict(ck["state"] if "state" in ck else ck)
    return m


def verify_deleted_zero(m, D):
    idx = torch.as_tensor(D, dtype=torch.long)
    b0 = m.layer4[0]
    mx = max(
        float(b0.conv1.weight[idx].abs().max()),
        float(b0.bn1.weight[idx].abs().max()),
        float(b0.bn1.bias[idx].abs().max()),
        float(b0.conv2.weight[:, idx].abs().max()),
    )
    return mx


@torch.no_grad()
def compute_empirical_stage4_moments(A, s3_split, bs=250):
    """Exact empirical moments of Stage-3 stride-2 (X) and layer4.0 inner (A40) on a split."""
    b0 = A.layer4[0].eval()
    N_cells = 0
    sum_A = np.zeros(512, dtype=np.float64)
    sum_X = np.zeros(256, dtype=np.float64)
    AA = np.zeros((512, 512), dtype=np.float64)
    XX = np.zeros((256, 256), dtype=np.float64)
    AX = np.zeros((512, 256), dtype=np.float64)
    for i in range(0, len(s3_split), bs):
        xb = s3_split[i:i + bs].float()
        a = F.relu(b0.bn1(b0.conv1(xb))).permute(0, 2, 3, 1).reshape(-1, 512).double().numpy()
        xd = xb[:, :, ::2, ::2].permute(0, 2, 3, 1).reshape(-1, 256).double().numpy()
        N_cells += a.shape[0]
        sum_A += a.sum(0)
        sum_X += xd.sum(0)
        AA += a.T @ a
        XX += xd.T @ xd
        AX += a.T @ xd
    m1_A = sum_A / N_cells
    m1_X = sum_X / N_cells
    M2_A = AA / N_cells
    M2_X = XX / N_cells
    M2_AX = AX / N_cells
    Cov_A = M2_A - np.outer(m1_A, m1_A)
    Cov_X = M2_X - np.outer(m1_X, m1_X)
    Cov_AX = M2_AX - np.outer(m1_A, m1_X)
    return dict(
        m1_A=m1_A, m1_X=m1_X, M2_A=M2_A, M2_X=M2_X, M2_AX=M2_AX,
        Cov_A=Cov_A, Cov_X=Cov_X, Cov_AX=Cov_AX, N_cells=N_cells,
    )


def matrix_fidelity(M_est, M_ref):
    """Compare two symmetric 512x512 moment matrices: off-diagonal corr, diagonal corr/ratio, spectrum."""
    n = M_est.shape[0]
    iu = np.triu_indices(n, k=1)
    oe, or_ = M_est[iu], M_ref[iu]
    de, dr = np.diag(M_est), np.diag(M_ref)
    off_pear = float(np.corrcoef(oe, or_)[0, 1])
    off_spear = float(spearmanr(oe, or_)[0])
    diag_pear = float(np.corrcoef(de, dr)[0, 1])
    diag_spear = float(spearmanr(de, dr)[0])
    # Cosine similarity of full matrices
    cos_full = float(np.sum(M_est * M_ref) / max(np.linalg.norm(M_est) * np.linalg.norm(M_ref), 1e-12))
    cos_off = float(np.sum(oe * or_) / max(np.linalg.norm(oe) * np.linalg.norm(or_), 1e-12))
    # Effective rank (participation ratio = (tr M)^2 / ||M||_F^2)
    eff_est = float(np.trace(M_est) ** 2 / max(np.sum(M_est ** 2), 1e-12))
    eff_ref = float(np.trace(M_ref) ** 2 / max(np.sum(M_ref ** 2), 1e-12))
    ev_est = np.linalg.eigvalsh(0.5 * (M_est + M_est.T))[::-1]
    ev_ref = np.linalg.eigvalsh(0.5 * (M_ref + M_ref.T))[::-1]
    return dict(
        cos_full=round(cos_full, 4),
        cos_offdiag=round(cos_off, 4),
        offdiag_pearson=round(off_pear, 4),
        offdiag_spearman=round(off_spear, 4),
        diag_pearson=round(diag_pear, 4),
        diag_spearman=round(diag_spear, 4),
        diag_scale_median=round(float(np.median(de / np.maximum(dr, 1e-12))), 4),
        eff_rank_est=round(eff_est, 2),
        eff_rank_ref=round(eff_ref, 2),
        top1_eig_share_est=round(float(ev_est[0] / max(ev_est.sum(), 1e-12)), 4),
        top1_eig_share_ref=round(float(ev_ref[0] / max(ev_ref.sum(), 1e-12)), 4),
    )


def solve_sibling_fold(M, D, K, ridge):
    """Solve B_K (|K|, |D|) = (M_KK + ridge*tr/K I)^{-1} M_KD and return beta_dk (|D|, |K|)."""
    KK = M[np.ix_(K, K)]
    KD = M[np.ix_(K, D)]
    tr_K = max(float(np.trace(KK)) / max(len(K), 1), 1e-12)
    B_K = S12.solve_spd(KK + ridge * tr_K * np.eye(len(K)), KD)
    return B_K.T


def build_sibling_model(A, D, K, M, ridge, m1_A=None, W40_sum=None):
    beta_dk = solve_sibling_fold(M, D, K, ridge)
    Z = S4.delete_layer40(A, D)
    bm = fold_K_writes(A, Z, D, K, beta_dk)
    if m1_A is not None and W40_sum is not None:
        d_mu = m1_A[D] - beta_dk @ m1_A[K]
        d_bias = d_mu @ W40_sum[D]
        with torch.no_grad():
            bm.layer4[0].bn2.bias += torch.as_tensor(d_bias, dtype=bm.layer4[0].bn2.bias.dtype)
    return bm, beta_dk


def build_oracle_joint_model(A, W, emp, D, K, ridge_K=1e-3, ridge_X=1e-2):
    """Oracle exact linear-fold ceiling on [a_K, X_s3, 1] -> conv2[:, K] + downsample + bn2.bias."""
    nK = len(K)
    nX = 256
    C_KK = emp["Cov_A"][np.ix_(K, K)]
    C_XX = emp["Cov_X"]
    C_KX = emp["Cov_AX"][K]
    C_KD = emp["Cov_A"][np.ix_(K, D)]
    C_XD = emp["Cov_AX"][D].T
    trK = max(float(np.trace(C_KK)) / max(nK, 1), 1e-12)
    trX = max(float(np.trace(C_XX)) / nX, 1e-12)

    H = np.block([
        [C_KK + ridge_K * trK * np.eye(nK), C_KX],
        [C_KX.T, C_XX + ridge_X * trX * np.eye(nX)],
    ])
    RHS = np.vstack([C_KD, C_XD])
    sol = S12.solve_spd(H, RHS)
    B_K = sol[:nK]    # (|K|, |D|)
    B_X = sol[nK:]    # (256, |D|)

    W40 = W["W40_sum"].astype(np.float64)
    dSKIP = B_X @ W40[D]
    bm = S4.add_skip_delta(S4.delete_layer40(A, D), dSKIP)
    bm = fold_K_writes(A, bm, D, K, B_K.T)
    d_mu = emp["m1_A"][D] - (B_X.T @ emp["m1_X"]) - (B_K.T @ emp["m1_A"][K])
    d_bias = d_mu @ W40[D]
    with torch.no_grad():
        bm.layer4[0].bn2.bias += torch.as_tensor(d_bias, dtype=bm.layer4[0].bn2.bias.dtype)
    return bm, B_K, B_X


@torch.no_grad()
def compute_spatial_3x3_gram(A, s3_tr, D, K, mask_post_relu=False, bs=250):
    """Build exact 3x3 spatial-conv normal equations (G, RHS) ONCE per cut (float32 BLAS -> float64 accum)."""
    b0 = A.layer4[0].eval()
    W2_D = b0.conv2.weight[:, D].detach()  # (512, |D|, 3, 3)
    nK = len(K)
    dim = nK * 9 + 1
    G = np.zeros((dim, dim), dtype=np.float64)
    RHS = np.zeros((dim, 512), dtype=np.float64)
    for i in range(0, len(s3_tr), bs):
        xb = s3_tr[i:i + bs].float()
        a = F.relu(b0.bn1(b0.conv1(xb)))  # (B, 512, 7, 7)
        y_D = F.conv2d(a[:, D], W2_D, padding=1)  # (B, 512, 7, 7)
        unf = F.unfold(a[:, K], kernel_size=3, padding=1)  # (B, nK*9, 49)
        Phi = unf.permute(0, 2, 1).reshape(-1, nK * 9)
        Phi = torch.cat([Phi, torch.ones(Phi.shape[0], 1, dtype=Phi.dtype)], dim=1)
        if mask_post_relu:
            pre_out = b0.bn2(b0.conv2(a)) + b0.downsample(xb)
            gate = (pre_out > 0).float()
            cw = gate.mean(dim=1, keepdim=True).permute(0, 2, 3, 1).reshape(-1, 1)
            Y = (y_D * gate).permute(0, 2, 3, 1).reshape(-1, 512)
            G += ((Phi * cw).T @ Phi).double().numpy()
            RHS += (Phi.T @ Y).double().numpy()
        else:
            Y = y_D.permute(0, 2, 3, 1).reshape(-1, 512)
            G += (Phi.T @ Phi).double().numpy()
            RHS += (Phi.T @ Y).double().numpy()
    return G, RHS


def solve_spatial_3x3_from_gram(A, G_np, RHS_np, nK, ridge=1e-2):
    dim = G_np.shape[0]
    tr_g = max(float(np.trace(G_np[:-1, :-1])) / max(nK * 9, 1), 1e-12)
    reg = np.zeros(dim, dtype=np.float64)
    reg[:-1] = ridge * tr_g
    reg[-1] = 1e-6 * tr_g
    sol = S12.solve_spd(G_np + np.diag(reg), RHS_np)
    dW2_K = sol[:-1].T.reshape(512, nK, 3, 3)
    s2, _ = S4.TB._bn_affine(A.layer4[0].bn2)
    d_bn2_bias = sol[-1] * s2.detach().double().numpy()
    return dW2_K, d_bn2_bias


def project_W_subspaces(A, Z, W_mod, D, K):
    """Decompose W_mod's conv2[:, K] weight delta into nested structural subspaces."""
    W2_A = A.layer4[0].conv2.weight.detach().double().numpy()  # (512, 512, 3, 3)
    W2_W = W_mod.layer4[0].conv2.weight.detach().double().numpy()
    dW_K = W2_W[:, K] - W2_A[:, K]  # (512, |K|, 3, 3)
    W2_D = W2_A[:, D]               # (512, |D|, 3, 3)
    nK, nD = len(K), len(D)

    tot_e = float(np.sum(dW_K ** 2))

    # 1) Exact scalar-fold subspace: dW[:, k, :, :] in span{ W2_D[:, d, :, :] : d in D }
    # Basis matrix U_sc: (512*9, nD)
    B_sc = W2_D.transpose(0, 2, 3, 1).reshape(512 * 9, nD)
    U_sc, S_sc, _ = np.linalg.svd(B_sc, full_matrices=False)
    U_sc = U_sc[:, S_sc > 1e-7 * S_sc[0]]
    M_K = dW_K.transpose(0, 2, 3, 1).reshape(512 * 9, nK)
    P_sc = U_sc @ (U_sc.T @ M_K)
    dW_scalar = P_sc.reshape(512, 3, 3, nK).transpose(0, 3, 1, 2)
    e_scalar = float(np.sum(dW_scalar ** 2))

    # 2) Per-tap D subspace: for each tap (dy, dx), dW[:, k, dy, dx] in span{ W2_D[:, d, dy, dx] : d in D }
    dW_pertap = np.zeros_like(dW_K)
    for dy in range(3):
        for dx in range(3):
            Bt = W2_D[:, :, dy, dx]  # (512, nD)
            Ut, St, _ = np.linalg.svd(Bt, full_matrices=False)
            Ut = Ut[:, St > 1e-7 * St[0]]
            dW_pertap[:, :, dy, dx] = Ut @ (Ut.T @ dW_K[:, :, dy, dx])
    e_pertap = float(np.sum(dW_pertap ** 2))

    # 3) Any-tap D output span: for each tap (dy, dx), dW[:, k, dy, dx] in span{ W2_D[:, d, ty, tx] : all d, ty, tx }
    B_any = W2_D.reshape(512, nD * 9)
    Ua, Sa, _ = np.linalg.svd(B_any, full_matrices=False)
    Ua = Ua[:, Sa > 1e-7 * Sa[0]]
    dW_anytap = np.zeros_like(dW_K)
    for dy in range(3):
        for dx in range(3):
            dW_anytap[:, :, dy, dx] = Ua @ (Ua.T @ dW_K[:, :, dy, dx])
    e_anytap = float(np.sum(dW_anytap ** 2))

    # Also compute energy share of W's delta strictly along scalar-fold basis vs random basis of same rank
    return dict(
        dW_scalar=dW_scalar,
        dW_pertap=dW_pertap,
        dW_anytap=dW_anytap,
        energy=dict(
            tot_fro2=round(tot_e, 4),
            scalar_fold_share=round(e_scalar / max(tot_e, 1e-12), 4),
            pertap_D_share=round(e_pertap / max(tot_e, 1e-12), 4),
            anytap_D_share=round(e_anytap / max(tot_e, 1e-12), 4),
            outside_D_share=round(max(0.0, 1.0 - e_anytap / max(tot_e, 1e-12)), 4),
            rank_scalar=int(U_sc.shape[1]),
            rank_anytap_of_512=int(Ua.shape[1]),
        ),
    )


def make_patched_conv2(Z, K, dW2_K, bn2_src=None, bn2_bias_only=None, add_bn2_bias=None):
    bm = copy.deepcopy(Z)
    with torch.no_grad():
        bm.layer4[0].conv2.weight[:, K] += torch.as_tensor(dW2_K, dtype=bm.layer4[0].conv2.weight.dtype)
        if bn2_src is not None:
            bm.layer4[0].bn2.weight.copy_(bn2_src.layer4[0].bn2.weight)
            bm.layer4[0].bn2.bias.copy_(bn2_src.layer4[0].bn2.bias)
        if bn2_bias_only is not None:
            bm.layer4[0].bn2.bias.copy_(bn2_bias_only.layer4[0].bn2.bias)
        if add_bn2_bias is not None:
            bm.layer4[0].bn2.bias += torch.as_tensor(add_bn2_bias, dtype=bm.layer4[0].bn2.bias.dtype)
    return bm


def flat_cos(a, b):
    a, b = np.asarray(a, dtype=np.float64).ravel(), np.asarray(b, dtype=np.float64).ravel()
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def main():
    t0 = time.time()
    A = S4.load_A()
    W = S4.extract_stage4_weights(A)
    cache = S4.load_or_build_cache()
    cuts = S4.get_cuts()

    ev_held = ExactStage4Evaluator(A, {k: (v[:400] if hasattr(v, "__len__") and len(v) == len(cache["held"]["s3"]) else v) for k, v in cache["held"].items()})
    ev_test = ExactStage4Evaluator(A, cache["test"])
    assert ev_test.identity_max_kl < 1e-4, f"Identity failed: {ev_test.identity_max_kl}"
    print(f"Identity max KL: {ev_test.identity_max_kl:.2e}", flush=True)

    # Pure-weight stats + empirical generic & real-train stats
    st_wt = build_matched_stage3_layer40_stats(A, W)
    emp_gen = compute_empirical_stage4_moments(A, cache["gen"]["s3"])
    emp_real = compute_empirical_stage4_moments(A, cache["train"]["s3"])
    print(f"Computed moments (gen N={emp_gen['N_cells']}, real N={emp_real['N_cells']}) in {time.time()-t0:.1f}s", flush=True)

    # Matrix fidelity audit
    fidelity = dict(
        Cov_wt_vs_Cov_real=matrix_fidelity(st_wt["Cov_A"], emp_real["Cov_A"]),
        M2_wt_vs_M2_real=matrix_fidelity(st_wt["M2_A"], emp_real["M2_A"]),
        Cov_gen_vs_Cov_real=matrix_fidelity(emp_gen["Cov_A"], emp_real["Cov_A"]),
        M2_gen_vs_M2_real=matrix_fidelity(emp_gen["M2_A"], emp_real["M2_A"]),
        Cov_wt_vs_Cov_gen=matrix_fidelity(st_wt["Cov_A"], emp_gen["Cov_A"]),
        m1_wt_vs_real_corr=round(float(np.corrcoef(st_wt["m1_A"], emp_real["m1_A"])[0, 1]), 4),
        m1_gen_vs_real_corr=round(float(np.corrcoef(emp_gen["m1_A"], emp_real["m1_A"])[0, 1]), 4),
        m1_wt_vs_real_ratio=round(float(np.median(st_wt["m1_A"] / np.maximum(emp_real["m1_A"], 1e-12))), 4),
        Cov_AX_wt_vs_real_cos=round(flat_cos(st_wt["Cov_AX"], emp_real["Cov_AX"]), 4),
        Cov_AX_gen_vs_real_cos=round(flat_cos(emp_gen["Cov_AX"], emp_real["Cov_AX"]), 4),
    )
    print("\n=== Matrix Fidelity Audit (512x512 layer4.0 activations) ===", flush=True)
    for k in ("Cov_wt_vs_Cov_real", "M2_wt_vs_M2_real", "Cov_gen_vs_Cov_real", "M2_gen_vs_M2_real"):
        f = fidelity[k]
        print(f"  {k:<22} cos={f['cos_full']:.3f} off_r={f['offdiag_pearson']:.3f} diag_r={f['diag_pearson']:.3f} "
              f"eff_rank={f['eff_rank_est']:.1f} vs {f['eff_rank_ref']:.1f} (top1={f['top1_eig_share_est']:.3f} vs {f['top1_eig_share_ref']:.3f})", flush=True)
    print(f"  m1 corr: wt={fidelity['m1_wt_vs_real_corr']:.3f} (ratio={fidelity['m1_wt_vs_real_ratio']:.2f}), "
          f"gen={fidelity['m1_gen_vs_real_corr']:.3f} | Cov_AX cos: wt={fidelity['Cov_AX_wt_vs_real_cos']:.3f}, gen={fidelity['Cov_AX_gen_vs_real_cos']:.3f}", flush=True)

    out = dict(
        checks=dict(identity_max_kl=ev_test.identity_max_kl),
        matrix_fidelity=fidelity,
        cuts={},
    )

    ridge_grid = (1e-4, 1e-3, 1e-2, 0.05, 0.15, 0.25)

    for n in (11, 64, 192, 384):
        cname = f"n{n}"
        D, K = cuts[cname]["D"], cuts[cname]["K"]
        Z = S4.delete_layer40(A, D)
        res_Z, kl_Z = ev_test.eval_model(Z, K=K)
        _, kl_Z_h = ev_held.eval_model(Z)
        print(f"\n==================== {cname} (|D|={len(D)}, Z test KL={res_Z['kl']:.5f}) ====================", flush=True)

        # ---- 1. Apples-to-Apples Leaderboard (saved oc_ladder + pure-weight builds) ----
        leaderboard = {"Z": res_Z}
        kls = {"Z": kl_Z}
        models_for_cos = {}

        # Pure-weight TwinRival (s13 best config: twin_rival_full, k=4, ridge=0.15, use_mean_bias=True)
        m_tr, _ = build_twin_rival_model(A, W, st_wt, D, K, k_par=4, ridge_K=0.15, mode="twin_rival_full", use_mean_bias=True)
        leaderboard["TwinRival_wt"], kls["TwinRival_wt"] = ev_test.eval_model(m_tr, kl_Z=kl_Z, K=K)
        models_for_cos["TwinRival_wt"] = m_tr

        # Matched-norm random null on conv2[:, K]
        dW_tr = m_tr.layer4[0].conv2.weight[:, K].detach() - A.layer4[0].conv2.weight[:, K].detach()
        dW_rnd = torch.randn_like(dW_tr)
        dW_rnd *= dW_tr.norm() / dW_rnd.norm().clamp_min(1e-12)
        m_rnd = make_patched_conv2(Z, K, dW_rnd.numpy())
        leaderboard["rand_null"], kls["rand_null"] = ev_test.eval_model(m_rnd, kl_Z=kl_Z, K=K)

        # Load saved oc_ladder models
        oc_zero_checks = {}
        for tag in ("C", "C_held", "W", "WC", "L", "R4", "R4C"):
            m_oc = load_oc_model(A, n, tag)
            if m_oc is None:
                continue
            oc_zero_checks[tag] = round(verify_deleted_zero(m_oc, D), 8)
            leaderboard[f"oc_{tag}"], kls[f"oc_{tag}"] = ev_test.eval_model(m_oc, kl_Z=kl_Z, K=K)
            if tag in ("C", "W", "WC", "R4"):
                models_for_cos[f"oc_{tag}"] = m_oc

        # ---- 2. Half A Bridge (Pure-Weight Tool_B -> Real-Data LS C -> Oracle TwinRival) ----
        halfA = {}
        # Pick best ridge on held for each moment matrix
        best_r = {}
        for mname, Mmat in (
            ("wt_Cov", st_wt["Cov_A"]),
            ("wt_M2", st_wt["M2_A"]),
            ("gen_M2", emp_gen["M2_A"]),
            ("real_Cov", emp_real["Cov_A"]),
            ("real_M2", emp_real["M2_A"]),
        ):
            best_score, best_rg = -1e9, 0.15
            sweep = {}
            for rg in ridge_grid:
                bm, _ = build_sibling_model(A, D, K, Mmat, rg)
                rh, _ = ev_held.eval_model(bm, kl_Z=kl_Z_h)
                sweep[str(rg)] = rh["rec_all"]
                if rh["rec_all"] > best_score:
                    best_score, best_rg = rh["rec_all"], rg
            best_r[mname] = dict(best_ridge=best_rg, held_sweep=sweep)

        # Evaluate each step of Half A on test split
        m_wt_cov15, _ = build_sibling_model(A, D, K, st_wt["Cov_A"], 0.15)
        halfA["1_wt_Cov_r0.15"], _ = ev_test.eval_model(m_wt_cov15, kl_Z=kl_Z, K=K)
        models_for_cos["ToolB_wt"] = m_wt_cov15

        m_wt_m2_15, _ = build_sibling_model(A, D, K, st_wt["M2_A"], 0.15)
        halfA["2_wt_M2_r0.15"], _ = ev_test.eval_model(m_wt_m2_15, kl_Z=kl_Z, K=K)

        m_wt_m2_b, _ = build_sibling_model(A, D, K, st_wt["M2_A"], best_r["wt_M2"]["best_ridge"])
        halfA["3_wt_M2_bestR"], _ = ev_test.eval_model(m_wt_m2_b, kl_Z=kl_Z, K=K)
        halfA["3_wt_M2_bestR"]["ridge"] = best_r["wt_M2"]["best_ridge"]

        halfA["4_TwinRival_wt"] = leaderboard["TwinRival_wt"]

        m_gen_m2, _ = build_sibling_model(A, D, K, emp_gen["M2_A"], best_r["gen_M2"]["best_ridge"])
        halfA["5_gen_M2_bestR"], _ = ev_test.eval_model(m_gen_m2, kl_Z=kl_Z, K=K)
        halfA["5_gen_M2_bestR"]["ridge"] = best_r["gen_M2"]["best_ridge"]

        m_real_cov, _ = build_sibling_model(A, D, K, emp_real["Cov_A"], best_r["real_Cov"]["best_ridge"])
        halfA["6_real_Cov_bestR_nobias"], _ = ev_test.eval_model(m_real_cov, kl_Z=kl_Z, K=K)

        m_real_cov_b, _ = build_sibling_model(A, D, K, emp_real["Cov_A"], best_r["real_Cov"]["best_ridge"],
                                              m1_A=emp_real["m1_A"], W40_sum=W["W40_sum"])
        halfA["7_real_Cov_plus_bias"], _ = ev_test.eval_model(m_real_cov_b, kl_Z=kl_Z, K=K)

        m_real_m2, _ = build_sibling_model(A, D, K, emp_real["M2_A"], best_r["real_M2"]["best_ridge"])
        halfA["8_real_M2_bestR_reproC"], _ = ev_test.eval_model(m_real_m2, kl_Z=kl_Z, K=K)
        halfA["8_real_M2_bestR_reproC"]["ridge"] = best_r["real_M2"]["best_ridge"]

        m_oracle, _, _ = build_oracle_joint_model(A, W, emp_real, D, K, ridge_K=best_r["real_Cov"]["best_ridge"], ridge_X=1e-2)
        halfA["9_oracle_TwinRival_real"], kls["oracle_TwinRival_real"] = ev_test.eval_model(m_oracle, kl_Z=kl_Z, K=K)

        # ---- 3. Half B Autopsy (Saved C.pt -> Saved W.pt) ----
        m_C = models_for_cos["oc_C"]
        m_W = models_for_cos["oc_W"]
        halfB = {}

        # (a) bn2 grafting
        m_C_Wbias = copy.deepcopy(m_C)
        m_C_Wbias.layer4[0].bn2.bias.copy_(m_W.layer4[0].bn2.bias)
        halfB["C_plus_W_bn2_bias"], _ = ev_test.eval_model(m_C_Wbias, kl_Z=kl_Z, K=K)

        m_C_Wbn2 = copy.deepcopy(m_C)
        m_C_Wbn2.layer4[0].bn2.weight.copy_(m_W.layer4[0].bn2.weight)
        m_C_Wbn2.layer4[0].bn2.bias.copy_(m_W.layer4[0].bn2.bias)
        halfB["C_plus_W_bn2_both"], _ = ev_test.eval_model(m_C_Wbn2, kl_Z=kl_Z, K=K)

        m_W_Abn2 = copy.deepcopy(m_W)
        m_W_Abn2.layer4[0].bn2.weight.copy_(A.layer4[0].bn2.weight)
        m_W_Abn2.layer4[0].bn2.bias.copy_(A.layer4[0].bn2.bias)
        halfB["W_with_A_bn2"], _ = ev_test.eval_model(m_W_Abn2, kl_Z=kl_Z, K=K)

        # (b) Subspace & 3x3 spatial projection of W's conv2[:, K] delta
        proj = project_W_subspaces(A, Z, m_W, D, K)
        halfB["W_conv2_subspace_energy"] = proj["energy"]
        for ptag, dWk in (("W_proj_scalar_fold", proj["dW_scalar"]),
                          ("W_proj_pertap_D", proj["dW_pertap"]),
                          ("W_proj_anytap_D", proj["dW_anytap"])):
            mp_Abn = make_patched_conv2(Z, K, dWk)
            mp_Wbn = make_patched_conv2(Z, K, dWk, bn2_src=m_W)
            halfB[f"{ptag}_Abn2"], _ = ev_test.eval_model(mp_Abn, kl_Z=kl_Z, K=K)
            halfB[f"{ptag}_Wbn2"], _ = ev_test.eval_model(mp_Wbn, kl_Z=kl_Z, K=K)

        # (c) Exact 3x3 spatial-conv least-squares (C_spatial_3x3) & post-ReLU-gated LS
        G_sp, RHS_sp = compute_spatial_3x3_gram(A, cache["train"]["s3"], D, K, mask_post_relu=False)
        best_sp_kl, best_sp_r, best_sp_m = 1e9, 1e-2, None
        for rg_sp in (1e-3, 1e-2, 5e-2):
            dW_sp, db_sp = solve_spatial_3x3_from_gram(A, G_sp, RHS_sp, len(K), ridge=rg_sp)
            msp = make_patched_conv2(Z, K, dW_sp, add_bn2_bias=db_sp)
            rh, _ = ev_held.eval_model(msp, kl_Z=kl_Z_h)
            if rh["kl"] < best_sp_kl:
                best_sp_kl, best_sp_r, best_sp_m = rh["kl"], rg_sp, msp
        halfB["C_spatial_3x3_plus_bias"], kls["C_spatial_3x3"] = ev_test.eval_model(best_sp_m, kl_Z=kl_Z, K=K)
        halfB["C_spatial_3x3_plus_bias"]["ridge"] = best_sp_r

        G_pr, RHS_pr = compute_spatial_3x3_gram(A, cache["train"]["s3"], D, K, mask_post_relu=True)
        dW_pr, db_pr = solve_spatial_3x3_from_gram(A, G_pr, RHS_pr, len(K), ridge=best_sp_r)
        m_pr = make_patched_conv2(Z, K, dW_pr, add_bn2_bias=db_pr)
        halfB["C_spatial_3x3_postReLU"], kls["C_spatial_3x3_postReLU"] = ev_test.eval_model(m_pr, kl_Z=kl_Z, K=K)

        # (d) Weight-space cosines among conv2[:, K] deltas (and downsample)
        W2_A = A.layer4[0].conv2.weight[:, K].detach().double().numpy()
        dW_map = {k: m.layer4[0].conv2.weight[:, K].detach().double().numpy() - W2_A for k, m in models_for_cos.items()}
        dW_map["C_spatial_3x3"] = best_sp_m.layer4[0].conv2.weight[:, K].detach().double().numpy() - W2_A
        cos_conv2 = {}
        cos_keys = list(dW_map.keys())
        for i_k, ka in enumerate(cos_keys):
            for kb in cos_keys[i_k + 1:]:
                cos_conv2[f"{ka}__vs__{kb}"] = round(flat_cos(dW_map[ka], dW_map[kb]), 4)

        dsk_tr = S4.extract_stage4_weights(m_tr)["SKIP"] - W["SKIP"]
        dsk_r4 = S4.extract_stage4_weights(models_for_cos["oc_R4"])["SKIP"] - W["SKIP"]
        dsk_ora = S4.extract_stage4_weights(m_oracle)["SKIP"] - W["SKIP"]
        cos_skip = dict(
            TwinRival_vs_R4=round(flat_cos(dsk_tr, dsk_r4), 4),
            TwinRival_vs_oracle=round(flat_cos(dsk_tr, dsk_ora), 4),
            oracle_vs_R4=round(flat_cos(dsk_ora, dsk_r4), 4),
            norm_TwinRival=round(float(np.linalg.norm(dsk_tr)), 4),
            norm_oracle=round(float(np.linalg.norm(dsk_ora)), 4),
            norm_R4=round(float(np.linalg.norm(dsk_r4)), 4),
        )

        # Bootstrap CIs on headline gaps
        boots = dict(
            ocC_vs_TwinRival=S4.paired_boot_diff(kls["oc_C"], kls["TwinRival_wt"], kl_Z),
            ocW_vs_ocC=S4.paired_boot_diff(kls["oc_W"], kls["oc_C"], kl_Z),
            ocW_vs_TwinRival=S4.paired_boot_diff(kls["oc_W"], kls["TwinRival_wt"], kl_Z),
            ocR4_vs_ocW=S4.paired_boot_diff(kls["oc_R4"], kls["oc_W"], kl_Z),
            spatial3x3_vs_ocC=S4.paired_boot_diff(kls["C_spatial_3x3"], kls["oc_C"], kl_Z),
            ocW_vs_spatial3x3=S4.paired_boot_diff(kls["oc_W"], kls["C_spatial_3x3"], kl_Z),
            oracleTR_vs_ocC=S4.paired_boot_diff(kls["oracle_TwinRival_real"], kls["oc_C"], kl_Z),
        )

        out["cuts"][cname] = dict(
            n_deleted=len(D),
            oc_deleted_zero_check=oc_zero_checks,
            leaderboard=leaderboard,
            halfA_bridge=halfA,
            halfA_ridge_sweeps=best_r,
            halfB_autopsy=halfB,
            cos_conv2=cos_conv2,
            cos_skip=cos_skip,
            bootstrap=boots,
        )

        # Print clean summary table
        print("  [Leaderboard (test n=1000)]", flush=True)
        for k in ("Z", "TwinRival_wt", "oc_C", "oc_W", "oc_WC", "oc_L", "oc_R4", "oc_R4C", "rand_null"):
            if k in leaderboard:
                v = leaderboard[k]
                print(f"    {k:<16} KL={v['kl']:.5f}  rec={v.get('rec_all',0)*100:+6.2f}%  top1={v['top1']*100:5.1f}%  drift={v.get('kept_l40_drift',0)*100:5.2f}%", flush=True)
        print("  [Half A Bridge (wt -> gen -> real -> oracle)]", flush=True)
        for k, v in halfA.items():
            print(f"    {k:<28} KL={v['kl']:.5f}  rec={v['rec_all']*100:+6.2f}%", flush=True)
        print("  [Half B Autopsy (C -> W)]", flush=True)
        pe = halfB["W_conv2_subspace_energy"]
        print(f"    W conv2 delta energy: scalar_fold={pe['scalar_fold_share']*100:.1f}%, pertap_D={pe['pertap_D_share']*100:.1f}%, "
              f"anytap_D={pe['anytap_D_share']*100:.1f}%, outside_D={pe['outside_D_share']*100:.1f}%", flush=True)
        for k in ("C_plus_W_bn2_bias", "C_plus_W_bn2_both", "W_with_A_bn2",
                  "W_proj_scalar_fold_Abn2", "W_proj_scalar_fold_Wbn2",
                  "W_proj_pertap_D_Wbn2", "W_proj_anytap_D_Wbn2",
                  "C_spatial_3x3_plus_bias", "C_spatial_3x3_postReLU"):
            v = halfB[k]
            print(f"    {k:<28} KL={v['kl']:.5f}  rec={v['rec_all']*100:+6.2f}%", flush=True)
        print(f"  [Cosines] TwinRival vs C={cos_conv2.get('TwinRival_wt__vs__oc_C',0):+.3f}, "
              f"TwinRival vs W={cos_conv2.get('TwinRival_wt__vs__oc_W',0):+.3f}, "
              f"C vs W={cos_conv2.get('oc_C__vs__oc_W',0):+.3f}, "
              f"C_sp3x3 vs W={cos_conv2.get('oc_W__vs__C_spatial_3x3',0):+.3f}", flush=True)

    out["elapsed_sec"] = round(time.time() - t0, 1)
    out_path = os.path.join(OUT_DIR, "exp1_dissect.json")
    json.dump(out, open(out_path, "w"), indent=1)
    print(f"\nSaved {out_path} in {out['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()

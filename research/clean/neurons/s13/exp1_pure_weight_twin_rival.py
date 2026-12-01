"""Experiment 1 (Session 13): Pure-Weight Twin + Rival Solve (Tool B + Tool C) & Control-Flow Gating Check.

Closes Blocker #1 on ResNet-18 layer4.0 by putting Stage-3 parents (P) and layer4.0 siblings (K, D)
into ONE matched pure-weight coordinate system (biased-Gaussian Hermite covariance + BN exact scales
+ Stein/Bussgang cross-covariance Cov_AX + deleted-neuron mean restoration), then solving kept
siblings K on the exact analytical leftover after the positive L1-credit-split parent broadcast.

Also tests Blocker #4 from first principles (essay control-flow gating):
  - Does D have "extra triggers" relative to 1 parent because D is gated by k=4..8 upstream parents?
  - Does widening layer4.0 kept-neuron reads add anything when Stage-3 is intact, vs. when Stage-3 is also cut?
  - Does zero-drift grandchild/head read comp (fc + layer4.1) stack cleanly on top of Twin + Rival?

Outputs: research/clean/neurons/out/s13/exp1_pure_weight_twin_rival.json
"""
import copy
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../s10"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../s11"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../s12"))

import s13_common as S13  # noqa: E402
import s12_common as S12  # noqa: E402
import s4_common as S4  # noqa: E402
from exp1_pure_weight_multiparent import fold_K_writes, solve_credit_split_parents  # noqa: E402
from exp3_unified_gradient_equation import solve_sibling_and_r2  # noqa: E402

torch.set_grad_enabled(False)
rng = np.random.default_rng(1301)


# ===========================================================================
# Matched Pure-Weight Stage-3 -> Layer4.0 Coordinate System (ZERO images)
# ===========================================================================
def build_matched_stage3_layer40_stats(A, W):
    """Compute pure-weight Stage-3 (X) and layer4.0 (A40) moments & cross-covariance in ONE unit system."""
    l30, l31 = A.layer3[0], A.layer3[1]

    def fold_conv(conv, bn):
        sc, _ = S4.TB._bn_affine(bn)
        return (conv.weight * sc[:, None, None, None]).detach().double().numpy().sum((2, 3))

    # Stage 3 block 0 output (X_30)
    R30_2 = fold_conv(l30.conv2, l30.bn2)
    g30_1 = l30.bn1.weight.detach().double().numpy()
    b30_1 = l30.bn1.bias.detach().double().numpy()
    _, _, _, var_30_1 = S12.biased_relu_moments(b30_1, g30_1 ** 2)
    g30_2 = l30.bn2.weight.detach().double().numpy()
    b30_2 = l30.bn2.bias.detach().double().numpy()
    gd30 = l30.downsample[1].weight.detach().double().numpy()
    bd30 = l30.downsample[1].bias.detach().double().numpy()
    G_30_2 = (R30_2 * var_30_1[None, :]) @ R30_2.T
    sd_30_2 = np.sqrt(np.maximum(np.diag(G_30_2), 1e-12))
    G_30_2 = (G_30_2 / np.outer(sd_30_2, sd_30_2)) * np.outer(np.abs(g30_2), np.abs(g30_2))
    cov30 = S13.biased_relu_cov_hermite(G_30_2 + np.diag(gd30 ** 2), b30_2 + bd30, n_terms=16)
    Cov_30, m1_30 = cov30["Cov"], cov30["m1"]

    # Stage 3 block 1 output (X = layer3 output)
    R31_1 = fold_conv(l31.conv1, l31.bn1)
    R31_2 = fold_conv(l31.conv2, l31.bn2)
    g31_1 = l31.bn1.weight.detach().double().numpy()
    b31_1 = l31.bn1.bias.detach().double().numpy()
    G_31_1 = R31_1 @ Cov_30 @ R31_1.T
    sd_31_1 = np.sqrt(np.maximum(np.diag(G_31_1), 1e-12))
    G_31_1 = (G_31_1 / np.outer(sd_31_1, sd_31_1)) * np.outer(np.abs(g31_1), np.abs(g31_1))
    cov31_1 = S13.biased_relu_cov_hermite(G_31_1, b31_1, n_terms=16)

    g31_2 = l31.bn2.weight.detach().double().numpy()
    b31_2 = l31.bn2.bias.detach().double().numpy()
    G_31_2 = R31_2 @ cov31_1["Cov"] @ R31_2.T
    sd_31_2 = np.sqrt(np.maximum(np.diag(G_31_2), 1e-12))
    G_31_2 = (G_31_2 / np.outer(sd_31_2, sd_31_2)) * np.outer(np.abs(g31_2), np.abs(g31_2))
    alpha_31_1 = np.abs(g31_1) / sd_31_1
    Cov_31_skip = R31_2 @ (np.diag(cov31_1["p_fire"] * alpha_31_1) @ (R31_1 @ Cov_30))
    G_31 = Cov_30 + G_31_2 + Cov_31_skip + Cov_31_skip.T
    cov31 = S13.biased_relu_cov_hermite(G_31, m1_30 + b31_2, n_terms=16)
    Cov_X = cov31["Cov"]
    m1_X = cov31["m1"]
    var_X = cov31["var_a"]
    sd_X = np.sqrt(np.maximum(var_X, 1e-12))

    # Layer 4.0 pre-ReLU (z = R40_ker * X + t1_40) with exact bn1 scale (g1, eff_b)
    R40_ker = W["R40_ker"].astype(np.float64)   # (512, 256, 3, 3)
    R40_sum = W["R40_sum"].astype(np.float64)   # (512, 256)
    g1 = A.layer4[0].bn1.weight.detach().double().cpu().numpy()
    eff_b = A.layer4[0].bn1.bias.detach().double().cpu().numpy()

    # Spatial 3x3 correlation blend: 9 independent taps + spatial sum correlation
    Rk_flat = R40_ker.reshape(512, 256 * 9)
    # Build block-diag Cov_X across 9 spatial taps (and blend with correlated sum via spatial rho=0.5)
    G_indep = sum(
        R40_ker[:, :, dy, dx] @ Cov_X @ R40_ker[:, :, dy, dx].T
        for dy in range(3) for dx in range(3)
    )
    G_sum = R40_sum @ Cov_X @ R40_sum.T
    # Note G_sum has all 9x9 cross-taps; 0.5*G_indep + 0.5*G_sum corresponds to rho_spatial = 0.5
    G_raw = 0.5 * G_indep + 0.5 * G_sum
    sd_raw = np.sqrt(np.maximum(np.diag(G_raw), 1e-12))
    alpha_40 = np.abs(g1) / sd_raw
    G_40 = (G_raw / np.outer(sd_raw, sd_raw)) * np.outer(np.abs(g1), np.abs(g1))

    cov40 = S13.biased_relu_cov_hermite(G_40, eff_b, n_terms=16)
    Cov_A = cov40["Cov"]
    p_fire_A = cov40["p_fire"]
    m1_A = cov40["m1"]
    var_A = cov40["var_a"]

    # Stein/Bussgang cross-covariance Cov(a_40, X) in IDENTICAL coordinates
    Cov_AX = (p_fire_A * alpha_40)[:, None] * (R40_sum @ Cov_X)

    # Also build diagonal-X variant for ablation
    G_raw_diag = 0.5 * (Rk_flat * np.tile(var_X, 9)[None, :]) @ Rk_flat.T + 0.5 * (R40_sum * var_X[None, :]) @ R40_sum.T
    sd_rd = np.sqrt(np.maximum(np.diag(G_raw_diag), 1e-12))
    alpha_d = np.abs(g1) / sd_rd
    G_40_diag = (G_raw_diag / np.outer(sd_rd, sd_rd)) * np.outer(np.abs(g1), np.abs(g1))
    cov40_d = S13.biased_relu_cov_hermite(G_40_diag, eff_b, n_terms=16)
    Cov_AX_diag = (cov40_d["p_fire"] * alpha_d)[:, None] * (R40_sum * var_X[None, :])

    return dict(
        Cov_X=Cov_X, m1_X=m1_X, var_X=var_X, sd_X=sd_X,
        Cov_A=Cov_A, M2_A=cov40["M2"], p_fire_A=p_fire_A, m1_A=m1_A, var_A=var_A,
        Cov_AX=Cov_AX, alpha_40=alpha_40,
        Cov_A_diagX=cov40_d["Cov"], Cov_AX_diagX=Cov_AX_diag, m1_A_diagX=cov40_d["m1"],
        p_fire_diagX=cov40_d["p_fire"],
    )


def solve_l1_parents_matched(R_sum, sd_X, p_fire_D, D, k=8, use_pfire_budget=True):
    """Positive L1 credit-split parent weights beta_P (256, |D|) in exact matched coordinates."""
    beta_P = np.zeros((R_sum.shape[1], len(D)), dtype=np.float64)
    for j, d in enumerate(D):
        r_d = R_sum[d]
        pos = np.maximum(r_d, 0.0)
        rank_sc = pos * sd_X
        if k is None or k >= len(rank_sc):
            S = np.where(rank_sc > 0)[0]
        else:
            S = np.argsort(-rank_sc)[:k]
            S = S[rank_sc[S] > 0]
        if len(S) == 0:
            continue
        w_s = pos[S]
        denom = float(w_s.sum())
        if denom < 1e-12:
            continue
        g_d = float(p_fire_D[j]) if use_pfire_budget else 0.5
        budget = g_d * float(pos[S].max())
        beta_P[S, j] = budget * (w_s / denom)
    return beta_P


def build_twin_rival_model(A, W, st, D, K, k_par=8, ridge_K=0.25, mode="twin_rival_full",
                           use_mean_bias=True, use_diagX=False):
    """Build pure-weight Twin + Rival model (zero images)."""
    R40 = W["R40_sum"].astype(np.float64)
    W40 = W["W40_sum"].astype(np.float64)
    Cov_A = st["Cov_A_diagX"] if use_diagX else st["Cov_A"]
    Cov_AX = st["Cov_AX_diagX"] if use_diagX else st["Cov_AX"]
    m1_A = st["m1_A_diagX"] if use_diagX else st["m1_A"]
    p_fire_A = st["p_fire_diagX"] if use_diagX else st["p_fire_A"]

    beta_P = solve_l1_parents_matched(R40, st["sd_X"], p_fire_A[D], D, k=k_par, use_pfire_budget=True)

    # First get K-alone r2 (and twin-only positive r2) to compare full-parent vs twin-split broadcast
    KK = Cov_A[np.ix_(K, K)]
    KD = Cov_A[np.ix_(K, D)]
    tr_K = max(float(np.trace(KK)) / max(len(K), 1), 1e-12)
    B_K_alone = S12.solve_spd(KK + ridge_K * tr_K * np.eye(len(K)), KD)
    diag_D = np.maximum(np.diag(Cov_A)[D], 1e-12)
    r2_alone = np.clip(np.sum(KD * B_K_alone, axis=0) / diag_D, 0.0, 1.0)
    # Positive-only twin coverage: rivals contribute negative weights, which NEED the parent broadcast!
    B_K_pos = np.maximum(B_K_alone, 0.0)
    r2_pos = np.clip(np.sum(KD * B_K_pos, axis=0) / diag_D, 0.0, 1.0)

    if mode == "twin_rival_full":
        beta_P_eff = beta_P
    elif mode == "twin_rival_pos_split":
        beta_P_eff = beta_P * (1.0 - r2_pos)[None, :]
    elif mode == "twin_rival_r2_split":
        beta_P_eff = beta_P * (1.0 - r2_alone)[None, :]
    else:
        raise ValueError(mode)

    # Exact analytical leftover in K's coordinate space after parent broadcast:
    # Cov(a_K, a_D - beta_P_eff^T X) = Cov_A[K, D] - Cov_AX[K] @ beta_P_eff
    RHS_K = KD - (Cov_AX[K] @ beta_P_eff)
    B_K = S12.solve_spd(KK + ridge_K * tr_K * np.eye(len(K)), RHS_K)

    dSKIP = beta_P_eff @ W40[D]
    bm = S4.add_skip_delta(S4.delete_layer40(A, D), dSKIP)
    bm = fold_K_writes(A, bm, D, K, B_K.T)

    # Restore deleted-neuron average output into layer4[0].bn2.bias (0.00% kept-neuron drift!)
    if use_mean_bias and len(D) > 0:
        d_mu_D = m1_A[D] - (beta_P_eff.T @ st["m1_X"]) - (B_K.T @ m1_A[K])
        d_bias = d_mu_D @ W40[D]
        with torch.no_grad():
            bm.layer4[0].bn2.bias += torch.as_tensor(d_bias, dtype=bm.layer4[0].bn2.bias.dtype)

    return bm, dict(
        beta_P_eff=beta_P_eff, B_K=B_K,
        neg_K_frac=float((B_K < 0).mean()) if B_K.size else 0.0,
        r2_alone_mean=float(r2_alone.mean()) if r2_alone.size else 0.0,
        r2_pos_mean=float(r2_pos.mean()) if r2_pos.size else 0.0,
    )


def apply_fc_and_l41_read_comp(A, bm, W, st, D, K, beta_P_eff, B_K, ridge_fc=1.0, ridge_l41=4.0):
    """Downstream zero-drift grandchild (layer4.1) + output head (fc) read comp on top of Twin+Rival."""
    W40 = W["W40_sum"].astype(np.float64)
    SKIP = W["SKIP"].astype(np.float64)
    R41 = W["R41_sum"].astype(np.float64)
    W41 = W["W41_sum"].astype(np.float64)
    W_fc = A.fc.weight.detach().double().cpu().numpy()

    Cov_A = st["Cov_A"]
    Cov_X = st["Cov_X"]
    Cov_AX = st["Cov_AX"]

    # True residual error of D replacement: err_D = a_D - (beta_P^T X + B_K^T a_K)
    # Cross-cov between surviving (K + X_skip) stream and err_D:
    # Let y_surv = W40[K]^T a_K + SKIP_new^T X. Missing signal is err_D^T W40[D].
    # Cov(a_K, err_D) = Cov_A[K, D] - Cov_A[K, K] @ B_K - Cov_AX[K] @ beta_P_eff
    Cov_K_err = Cov_A[np.ix_(K, D)] - Cov_A[np.ix_(K, K)] @ B_K - Cov_AX[K] @ beta_P_eff
    Cov_X_err = Cov_AX[D].T - Cov_X @ beta_P_eff - Cov_AX[K].T @ B_K

    dSKIP = beta_P_eff @ W40[D]
    SKIP_new = SKIP + dSKIP
    W40_K_new = W40[K] + B_K @ W40[D]

    # Cov(y_surv, err_W) in 512-dim stream entering layer4.1 and fc (factor 0.5 from block0 ReLU)
    C_diff = 0.5 * (
        W40[D].T @ (Cov_K_err.T @ W40_K_new + Cov_X_err.T @ SKIP_new)
    )
    C_nn_40 = 0.5 * (
        W40_K_new.T @ Cov_A[np.ix_(K, K)] @ W40_K_new
        + SKIP_new.T @ Cov_X @ SKIP_new
        + W40_K_new.T @ Cov_AX[K] @ SKIP_new
        + SKIP_new.T @ Cov_AX[K].T @ W40_K_new
    )
    G_41 = R41 @ C_nn_40 @ R41.T
    sd_41 = np.sqrt(np.maximum(np.diag(G_41), 1e-12))
    g_41 = A.layer4[1].bn1.weight.detach().double().cpu().numpy()
    b_41 = A.layer4[1].bn1.bias.detach().double().cpu().numpy()
    G_41 = (G_41 / np.outer(sd_41, sd_41)) * np.outer(np.abs(g_41), np.abs(g_41))
    Cov_41 = S13.biased_relu_cov_hermite(G_41, b_41, n_terms=12)["Cov"]
    C_nn_fc = C_nn_40 + W41.T @ Cov_41 @ W41

    # Linear fc head (0% layer4.0 & 0% layer4.1 drift!)
    tr_fc = max(float(np.trace(C_nn_fc)) / 512.0, 1e-12)
    dM_fc = S12.solve_spd(C_nn_fc + ridge_fc * tr_fc * np.eye(512), C_diff.T).T
    dW_fc = W_fc @ dM_fc
    dW_fc -= dW_fc.mean(axis=1, keepdims=True)
    bm_fc = copy.deepcopy(bm)
    with torch.no_grad():
        bm_fc.fc.weight += torch.as_tensor(dW_fc, dtype=bm_fc.fc.weight.dtype)

    # Also add zero-mean layer4.1 conv1 read compensation
    tr_41 = max(float(np.trace(C_nn_40)) / 512.0, 1e-12)
    dM_41 = S12.solve_spd(C_nn_40 + ridge_l41 * tr_41 * np.eye(512), C_diff.T).T
    dR41 = R41 @ dM_41
    dR41 -= dR41.mean(axis=1, keepdims=True)
    s1_41, _ = S4.TB._bn_affine(A.layer4[1].bn1)
    s1_41_np = s1_41.detach().double().cpu().numpy()
    bm_both = copy.deepcopy(bm_fc)
    with torch.no_grad():
        add = torch.as_tensor(dR41 / s1_41_np[:, None], dtype=bm_both.layer4[1].conv1.weight.dtype)
        bm_both.layer4[1].conv1.weight += add[:, :, None, None] / 9.0
    return bm_fc, bm_both


# ===========================================================================
# Control-Flow Gating Check (Blocker 4 First-Principles Diagnostic)
# ===========================================================================
def run_control_flow_gating_check(A, W, st, cuts, r_eval_held, r_eval_test, cache):
    """Test essay gating: do "extra triggers" come from missing upstream parents, or parent read mutation?"""
    print("\n=== Control-Flow Gating Diagnostic (Blocker 4) ===", flush=True)
    R40 = W["R40_sum"].astype(np.float64)
    Cov_A = st["Cov_A"]
    Cov_X = st["Cov_X"]
    Cov_AX = st["Cov_AX"]

    gating_r2 = {}
    for cname in ("n192", "w50p_40"):
        D, K = cuts[cname]["D"], cuts[cname]["K"]
        diag_D = np.maximum(np.diag(Cov_A)[D], 1e-12)
        row = {}
        # 1) Pure-weight explained variance R^2 of D as parent voter pool expands k=1 -> 4 -> 8 -> 16 -> all
        for k_p in (1, 4, 8, 16, 256):
            # Solve optimal positive-support ridge regression on top-k positive parents in Cov_X
            r2_list = []
            for d in D:
                sc = np.maximum(R40[d], 0.0) * st["sd_X"]
                S = np.argsort(-sc)[:k_p]
                S = S[sc[S] > 0]
                if len(S) == 0:
                    r2_list.append(0.0)
                    continue
                XX = Cov_X[np.ix_(S, S)]
                tr_s = max(float(np.trace(XX)) / len(S), 1e-12)
                Xd = Cov_AX[d, S]
                b_s = S12.solve_spd(XX + 0.05 * tr_s * np.eye(len(S)), Xd)
                r2_list.append(float(np.clip((Xd @ b_s) / diag_D[D.index(d)], 0.0, 1.0)))
            row[f"parents_k{k_p}_r2"] = round(float(np.mean(r2_list)), 4)

        # 2) Joint [top-8 parents + K] pure-weight R^2
        B_K_only, r2_K = solve_sibling_and_r2(Cov_A, D, K, ridge=0.15)
        row["K_only_r2"] = round(float(r2_K.mean()), 4)
        beta_P8 = solve_l1_parents_matched(R40, st["sd_X"], st["p_fire_A"][D], D, k=8)
        KK = Cov_A[np.ix_(K, K)]
        tr_K = max(float(np.trace(KK)) / len(K), 1e-12)
        RHS = Cov_A[np.ix_(K, D)] - Cov_AX[K] @ beta_P8
        B_K_tr = S12.solve_spd(KK + 0.15 * tr_K * np.eye(len(K)), RHS)
        # Explained var of D by (beta_P8^T X + B_K_tr^T a_K)
        var_pred = (
            np.sum(beta_P8 * (Cov_X @ beta_P8), axis=0)
            + np.sum(B_K_tr * (KK @ B_K_tr), axis=0)
            + 2.0 * np.sum(B_K_tr * (Cov_AX[K] @ beta_P8), axis=0)
        )
        cov_pred = np.sum(beta_P8 * Cov_AX[D].T, axis=0) + np.sum(B_K_tr * Cov_A[np.ix_(K, D)], axis=0)
        # R^2 = 1 - Var(D - pred)/Var(D)
        r2_joint = np.clip((2.0 * cov_pred - var_pred) / diag_D, 0.0, 1.0)
        row["TwinRival_P8_plus_K_r2"] = round(float(r2_joint.mean()), 4)
        gating_r2[cname] = row
        print(f"  [{cname}] Pure-weight R^2 ladder: {row}", flush=True)

    # 3) Does widening kept layer4.0 reads help on top of Twin+Rival (with Stage-3 intact), and at what drift?
    D, K = cuts["w50p_40"]["D"], cuts["w50p_40"]["K"]
    Z = S4.delete_layer40(A, D)
    _, kl_Z_test = r_eval_test.eval_model(Z)
    bm_tr, _ = build_twin_rival_model(A, W, st, D, K, k_par=8, ridge_K=0.25, mode="twin_rival_full")
    r_base, kl_base = r_eval_test.eval_model(bm_tr, kl_Z=kl_Z_test)

    # Attempt pure-weight write-shaped read widening on K toward deleted siblings D (tree-local)
    # Using K's conv1 rows: dR_K = alpha_w * sum_{d in D} pos_sim(W_K, W_D) * R_D
    W40 = W["W40_sum"].astype(np.float64)
    W_n = W40 / np.maximum(np.linalg.norm(W40, axis=1, keepdims=True), 1e-12)
    sim_KD = np.maximum(W_n[K] @ W_n[D].T, 0.0)
    # Weight by how well K shares parents with D (same-branch siblings)
    R_pos_n = np.maximum(R40, 0.0)
    R_pos_n /= np.maximum(np.linalg.norm(R_pos_n, axis=1, keepdims=True), 1e-12)
    par_sim = R_pos_n[K] @ R_pos_n[D].T
    w_sib = sim_KD * par_sim
    w_sib /= np.maximum(w_sib.sum(axis=1, keepdims=True), 1e-12)
    dR_read_widen = w_sib @ R40[D]

    s1_40 = W["s1_40"].double().numpy()
    s3_t = cache["test"]["s3"][:200].float()
    a40_ref = F.relu(A.layer4[0].bn1(A.layer4[0].conv1(s3_t)))
    a40_K_ref = a40_ref[:, K]
    a40_K_rms = float(a40_K_ref.pow(2).mean().sqrt())

    read_widen_sweep = {}
    for eta in (0.05, 0.15, 0.30):
        bm_rw = copy.deepcopy(bm_tr)
        with torch.no_grad():
            add_r = torch.as_tensor((eta * dR_read_widen) / s1_40[K, None], dtype=bm_rw.layer4[0].conv1.weight.dtype)
            bm_rw.layer4[0].conv1.weight[K] += add_r[:, :, None, None] / 9.0
        r_rw, kl_rw = r_eval_test.eval_model(bm_rw, kl_Z=kl_Z_test)
        a40_rw = F.relu(bm_rw.layer4[0].bn1(bm_rw.layer4[0].conv1(s3_t)))[:, K]
        drift_K = float((a40_rw - a40_K_ref).pow(2).mean().sqrt()) / a40_K_rms
        read_widen_sweep[f"eta_{eta}"] = dict(
            kl=round(r_rw["kl"], 5), rec_all=round(r_rw["rec_all"], 5),
            kept_drift=round(drift_K, 4),
            vs_twin_rival=S4.paired_boot_diff(kl_rw, kl_base, kl_Z_test),
        )
        print(f"  [Read-widen eta={eta}] KL={r_rw['kl']:.4f} rec={r_rw['rec_all']*100:+5.1f}% (base={r_base['rec_all']*100:+5.1f}%) drift_K={drift_K*100:.1f}%", flush=True)

    return dict(r2_ladder=gating_r2, read_widen_on_w50p40=read_widen_sweep)


# ===========================================================================
# Main Experiment
# ===========================================================================
def main():
    t0 = time.time()
    A = S4.load_A()
    W = S4.extract_stage4_weights(A)
    cache = S4.load_or_build_cache()
    cuts = S4.get_cuts()

    # Build branch ladder cuts (same construction as S12)
    tp = json.load(open(os.path.join(S12.CLEAN, "neurons/out/s9/true_parents.json")))
    par_s3 = [r["s3_ch"] for r in tp["s3_top15"][:8]]
    R40 = W["R40_sum"].astype(np.float64)
    W40 = W["W40_sum"].astype(np.float64)
    r1_40 = np.maximum(R40, 0.0) * np.linalg.norm(W40, axis=1)[:, None]
    main_p40 = np.argmax(np.maximum(R40, 0.0), axis=1)
    by_p = {
        p: (np.where(main_p40 == p)[0][np.argsort(-r1_40[np.where(main_p40 == p)[0], p])[:12]]
            if len(np.where(main_p40 == p)[0]) >= 12 else np.argsort(-r1_40[:, p])[:12]).tolist()
        for p in par_s3
    }
    seen, pool_40 = set(), []
    for slot in range(12):
        for p in par_s3:
            c = by_p[p][slot]
            if c not in seen:
                seen.add(c)
                pool_40.append(c)

    # Pure-weight stats (ZERO images)
    st = build_matched_stage3_layer40_stats(A, W)

    # Use first 300 class-balanced held samples for fast held-split hyperparameter selection
    held_fast = {
        k: (v[:300] if hasattr(v, "__len__") and len(v) == len(cache["held"]["s3"]) else v)
        for k, v in cache["held"].items()
    }
    r_eval_held = S12.FastResNetStage4Evaluator(A, held_fast)
    r_eval_test = S12.FastResNetStage4Evaluator(A, cache["test"])
    assert r_eval_test.identity_max_kl < 1e-5, f"Identity failed: {r_eval_test.identity_max_kl}"

    # 1) Select Twin+Rival mode & hyperparameters strictly on HELD split (w50p_40 + n192)
    print("=== Held-Split Selection of Twin+Rival Mode & Ridge (n=300 held) ===", flush=True)
    held_table = {}
    best_cfg = None
    best_held_score = -1e9
    # Pre-evaluate Z on held once per cut
    z_held = {}
    for cn in ("n192", "w50p_40"):
        Z_h = S4.delete_layer40(A, cuts[cn]["D"])
        _, z_held[cn] = r_eval_held.eval_model(Z_h)
    for mode in ("twin_rival_full", "twin_rival_pos_split", "twin_rival_r2_split"):
        for k_par in (4, 8):
            for ridge_K in (0.15, 0.25):
                for use_diagX in (False, True):
                    recs = []
                    for cn in ("n192", "w50p_40"):
                        D, K = cuts[cn]["D"], cuts[cn]["K"]
                        bm, _ = build_twin_rival_model(A, W, st, D, K, k_par=k_par, ridge_K=ridge_K,
                                                       mode=mode, use_mean_bias=True, use_diagX=use_diagX)
                        rh, _ = r_eval_held.eval_model(bm, kl_Z=z_held[cn])
                        recs.append(rh["rec_all"])
                    avg_rec = float(np.mean(recs))
                    key = f"{mode}_k{k_par}_r{ridge_K}_diagX{int(use_diagX)}"
                    held_table[key] = dict(n192=round(recs[0], 5), w50p40=round(recs[1], 5), avg=round(avg_rec, 5))
                    if avg_rec > best_held_score:
                        best_held_score = avg_rec
                        best_cfg = dict(mode=mode, k_par=k_par, ridge_K=ridge_K, use_diagX=use_diagX, key=key)
    print(f"  Best on HELD: {best_cfg['key']} (n192={held_table[best_cfg['key']]['n192']*100:+.1f}%, w50p40={held_table[best_cfg['key']]['w50p40']*100:+.1f}%, avg={best_held_score*100:+.2f}%)", flush=True)

    # 2) Evaluate locked best + baselines across full cut ladder on TEST split (n=1000)
    cut_list = [(cn, cuts[cn]["D"], cuts[cn]["K"]) for cn in ("n11", "n64", "n192", "w50p_40", "n384")]
    for frac in (0.25, 0.50, 0.75, 1.00):
        D_f = sorted(pool_40[:int(round(frac * len(pool_40)))])
        K_f = [i for i in range(512) if i not in set(D_f)]
        cut_list.append((f"br_{int(frac * 100)}pct", D_f, K_f))

    # Load S12 Unified_Convex and S10 generic ceilings for exact comparison
    s12_j = json.load(open(os.path.join(S12.CLEAN, "neurons/out/s12/exp3_unified_gradient_equation.json")))
    s10_j = json.load(open(os.path.join(S12.CLEAN, "neurons/out/s10/exp1_calc.json")))

    test_results = {}
    print("\n=== Test Split (n=1000): Pure-Weight Twin+Rival vs Unified_Convex & Generic Ceilings ===", flush=True)
    for cname, D, K in cut_list:
        Z = S4.delete_layer40(A, D)
        res_Z, kl_Z = r_eval_test.eval_model(Z)

        # Baselines: Tool A (L1 k=8), Tool B (biased sibling Cov_A), Unified_Convex (matched Cov_A)
        dSK_A, _ = solve_credit_split_parents(R40, W40, D, k=8, split="l1", signed=False)
        m_A = S4.add_skip_delta(copy.deepcopy(Z), dSK_A)

        Cov_A_use = st["Cov_A_diagX"] if best_cfg["use_diagX"] else st["Cov_A"]
        B_K_only, r2 = solve_sibling_and_r2(Cov_A_use, D, K, ridge=best_cfg["ridge_K"])
        m_B = fold_K_writes(A, Z, D, K, B_K_only.T)

        dSK_U = (solve_credit_split_parents(R40, W40, D, k=8, split="l1", signed=False)[1] * (1.0 - r2)[None, :]) @ W40[D]
        m_U = fold_K_writes(A, S4.add_skip_delta(copy.deepcopy(Z), dSK_U), D, K, (B_K_only * r2[None, :]).T)

        # Twin + Rival (no mean bias ablation, with mean bias, + downstream fc/l41 read comp)
        m_TR_nobias, tr_info = build_twin_rival_model(
            A, W, st, D, K, k_par=best_cfg["k_par"], ridge_K=best_cfg["ridge_K"],
            mode=best_cfg["mode"], use_mean_bias=False, use_diagX=best_cfg["use_diagX"],
        )
        m_TR, _ = build_twin_rival_model(
            A, W, st, D, K, k_par=best_cfg["k_par"], ridge_K=best_cfg["ridge_K"],
            mode=best_cfg["mode"], use_mean_bias=True, use_diagX=best_cfg["use_diagX"],
        )
        m_TR_fc, m_TR_fcl41 = apply_fc_and_l41_read_comp(
            A, m_TR, W, st, D, K, tr_info["beta_P_eff"], tr_info["B_K"]
        )

        # Same-form random null (permuted D writes for same beta_P_eff and B_K)
        perm_D = rng.choice(512, len(D), replace=False)
        m_rand = fold_K_writes(
            A, S4.add_skip_delta(copy.deepcopy(Z), tr_info["beta_P_eff"] @ W40[perm_D]),
            perm_D, K, tr_info["B_K"].T,
        )

        builds, kls = {"Z": {kk: round(vv, 5) for kk, vv in res_Z.items()}}, {"Z": kl_Z}
        for tag, bm in [
            ("Tool_A_par_L1k8", m_A),
            ("Tool_B_sib_biased", m_B),
            ("Unified_Convex", m_U),
            ("TwinRival_nobias", m_TR_nobias),
            ("TwinRival", m_TR),
            ("TwinRival_plus_fcRC", m_TR_fc),
            ("TwinRival_plus_fc_l41RC", m_TR_fcl41),
            ("rand_null", m_rand),
        ]:
            r, kl = r_eval_test.eval_model(bm, kl_Z=kl_Z)
            builds[tag] = {kk: round(vv, 5) for kk, vv in r.items()}
            kls[tag] = kl

        # Kept-neuron layer4.0 activation drift check (must be 0.00% on bypass!)
        s3_chk = cache["test"]["s3"][:100].float()
        a40_ref = F.relu(A.layer4[0].bn1(A.layer4[0].conv1(s3_chk)))[:, K]
        a40_tr = F.relu(m_TR.layer4[0].bn1(m_TR.layer4[0].conv1(s3_chk)))[:, K]
        kept_drift = float((a40_tr - a40_ref).pow(2).mean().sqrt()) / max(float(a40_ref.pow(2).mean().sqrt()), 1e-12)

        boots = {
            "tr_vs_rand": S4.paired_boot_diff(kls["TwinRival"], kls["rand_null"], kl_Z),
            "tr_vs_unif": S4.paired_boot_diff(kls["TwinRival"], kls["Unified_Convex"], kl_Z),
            "tr_vs_toolA": S4.paired_boot_diff(kls["TwinRival"], kls["Tool_A_par_L1k8"], kl_Z),
            "tr_vs_toolB": S4.paired_boot_diff(kls["TwinRival"], kls["Tool_B_sib_biased"], kl_Z),
            "tr_fc_vs_tr": S4.paired_boot_diff(kls["TwinRival_plus_fcRC"], kls["TwinRival"], kl_Z),
        }
        ref = {}
        if cname in s12_j["partA_unified_gradient"]["resnet_layer40"]:
            ref["s12_unified_rec"] = s12_j["partA_unified_gradient"]["resnet_layer40"][cname]["builds"]["Unified_Convex"]["rec_all"]
        if cname in s10_j["cuts_layer40"]:
            ref["s10_gen_toolC_rec"] = s10_j["cuts_layer40"][cname]["builds"]["calc_gen_tree_subK"]["rec_all"]

        test_results[cname] = dict(
            n_deleted=len(D),
            neg_K_frac=round(tr_info["neg_K_frac"], 4),
            kept_l40_drift=round(kept_drift, 6),
            builds=builds,
            bootstrap=boots,
            references=ref,
        )
        ceil_s = f" | s10_genC={ref['s10_gen_toolC_rec']*100:+5.1f}%" if "s10_gen_toolC_rec" in ref else ""
        print(
            f"  {cname:<10} (|D|={len(D):3d}, negK={tr_info['neg_K_frac']:.2f}, drift={kept_drift*100:.2f}%): "
            f"A={builds['Tool_A_par_L1k8']['rec_all']*100:+5.1f}% "
            f"| B={builds['Tool_B_sib_biased']['rec_all']*100:+5.1f}% "
            f"| Unif={builds['Unified_Convex']['rec_all']*100:+5.1f}% "
            f"| TwinRival={builds['TwinRival']['rec_all']*100:+5.1f}% "
            f"| +fcRC={builds['TwinRival_plus_fcRC']['rec_all']*100:+5.1f}% "
            f"| +fcl41={builds['TwinRival_plus_fc_l41RC']['rec_all']*100:+5.1f}%{ceil_s}",
            flush=True,
        )

    gating_diag = run_control_flow_gating_check(A, W, st, cuts, r_eval_held, r_eval_test, cache)

    out = dict(
        checks=dict(resnet_identity_max_kl=round(r_eval_test.identity_max_kl, 8)),
        best_held_config=best_cfg,
        held_selection=held_table,
        test_cuts=test_results,
        control_flow_gating=gating_diag,
        elapsed_sec=round(time.time() - t0, 2),
    )
    out_path = os.path.join(S13.OUT_DIR, "exp1_pure_weight_twin_rival.json")
    json.dump(out, open(out_path, "w"), indent=1)
    print(f"\nSaved {out_path} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

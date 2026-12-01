"""Experiment 3 (Session 12): The Unified Gradient Equation Across Regimes & Multi-Layer Pruning.

Uses the verified Dimensionless Convex Credit-Split Unified Equation (Stage 1 Pure-Weight Calculation):
  - Same-layer sibling solve: B_K = inv(K_KK + lam_K * I) @ K_KD
  - Pure-weight sibling coverage per deleted neuron: r_d^2 = clip((K_dK @ B_K[:, d]) / K_dd, 0, 1)
  - Convex split (r_d^2 + (1 - r_d^2) = 1.0):
      Siblings K carry covered share:      r_d^2 * B_K @ W_D
      Positive L1-k8 parents carry rest:  (1 - r_d^2) * B_P @ W_D
    (Also compares Residual variant: 1.0 * B_K @ W_D + (1 - r_d^2) * B_P @ W_D on CLIP.)

Part A — Unified Equation Across the Full Cut Gradient (ResNet-18 layer4.0 & CLIP ViT Block 9):
  - ResNet-18 (n11, n64, n192, w50p_40, n384 + 25%..100% branch ladder, test n=1000)
  - CLIP ViT Block 9 (10%..90% mag cuts + 25%..100% branch ladder, test n=300)

Part B — Full Unified Stack Ablation (CLIP Block 9 mag_50pct & branch_75pct, plus ResNet w50p_40):
  Z -> +Unified Write -> +gamma_live_ratio (vs gamma=1) -> +Tree-Local Sibling Read Comp -> +Grandchild/GGC Read Comp

Part C — Multi-Layer Recursive Build on CLIP ViT (Blocks 7..11 and All 12 Blocks 0..11 at 50% MLP Cut):
  Tests backward bubbling (parents -> grandparents -> great-grandparents) + forward read comp + stream RMS check.

Outputs: research/clean/neurons/out/s12/exp3_unified_gradient_equation.json
"""
import copy
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../s11"))
import s12_common as S12  # noqa: E402
import exp1_read_compensation as E1  # noqa: E402
import exp2_parent_gradient_and_grandchildren as E2  # noqa: E402
import board  # noqa: E402
import vitgen  # noqa: E402
import s4_common as S4  # noqa: E402
from exp1_pure_weight_multiparent import (  # noqa: E402
    build_pure_weight_K40,
    fold_K_writes,
    solve_credit_split_parents,
)

torch.set_grad_enabled(False)
rng = np.random.default_rng(1203)


# ===========================================================================
# Helpers: Unified r_d^2 Credit-Split Solver
# ===========================================================================
def solve_sibling_and_r2(K_mat, D, K, ridge=0.15):
    """Return B_K (|K|, |D|) and dimensionless sibling coverage r2 (|D|,) in [0, 1]."""
    if len(D) == 0:
        return np.zeros((len(K), 0), dtype=np.float64), np.zeros(0, dtype=np.float64)
    if len(K) == 0:
        return np.zeros((0, len(D)), dtype=np.float64), np.zeros(len(D), dtype=np.float64)
    KK = K_mat[np.ix_(K, K)]
    KD = K_mat[np.ix_(K, D)]
    tr = max(float(np.trace(KK)) / len(K), 1e-12)
    B_K = S12.solve_spd(KK + ridge * tr * np.eye(len(K)), KD)
    diag_D = np.maximum(np.diag(K_mat)[D], 1e-12)
    r2 = np.clip(np.sum(KD * B_K, axis=0) / diag_D, 0.0, 1.0)
    return B_K, r2


def solve_clip_L1_parents(R_D, W_P, sigma_P, p_fire_D, s_rms, k=8):
    """Return beta_P (|D|, |P|) for positive L1-k8 credit-split across parents W_P."""
    L_DP = R_D @ W_P.T
    scores = np.maximum(L_DP, 0.0) * sigma_P[None, :]
    beta_P = np.zeros((len(R_D), W_P.shape[0]), dtype=np.float64)
    for j in range(len(R_D)):
        sc = scores[j]
        S = np.argsort(-sc)[:k] if (k is not None and k < len(sc)) else np.arange(len(sc))
        S = S[sc[S] > 0]
        if len(S) == 0:
            continue
        w_s = sc[S]
        denom = float(w_s.sum())
        if denom < 1e-12:
            continue
        u = w_s / denom
        budget_z = (float(p_fire_D[j]) / s_rms) * float(w_s.max())
        beta_P[j, S] = u * budget_z / np.maximum(sigma_P[S], 1e-12)
    return beta_P


# ===========================================================================
# PART A: Unified Equation Across Full Cut Gradients
# ===========================================================================
def run_partA_resnet(A, W, r_eval):
    R40 = W["R40_sum"].astype(np.float64)
    W40 = W["W40_sum"].astype(np.float64)
    K40_unit, _ = build_pure_weight_K40(A, W)
    cuts = S4.get_cuts()

    # Branch ladder from top 8 s3 parents (same construction as Exp 2 Part B2a)
    tp = json.load(open(os.path.join(S12.CLEAN, "neurons/out/s9/true_parents.json")))
    par_s3 = [r["s3_ch"] for r in tp["s3_top15"][:8]]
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

    cut_list = [(cn, cuts[cn]["D"], cuts[cn]["K"]) for cn in ("n11", "n64", "n192", "w50p_40", "n384")]
    for frac in (0.25, 0.50, 0.75, 1.00):
        D_f = sorted(pool_40[:int(round(frac * len(pool_40)))])
        K_f = [i for i in range(512) if i not in set(D_f)]
        cut_list.append((f"br_{int(frac*100)}pct", D_f, K_f))

    out_r = {}
    print("\n=== Part A1: ResNet-18 layer4.0 Unified Convex Credit-Split Gradient ===", flush=True)
    for cname, D, K in cut_list:
        Z = S4.delete_layer40(A, D)
        res_Z, kl_Z = r_eval.eval_model(Z)

        dSK_A, beta_A = solve_credit_split_parents(R40, W40, D, k=8, split="l1", signed=False)
        B_K, r2 = solve_sibling_and_r2(K40_unit, D, K, ridge=0.25)

        # Unified Convex split: r2 * Sib + (1 - r2) * Par
        dSK_U = (beta_A * (1.0 - r2)[None, :]) @ W40[D]
        B_K_U = B_K * r2[None, :]

        # Random null (permuted D writes for same B_K_U + dSK_U)
        perm_D = rng.choice(512, len(D), replace=False)
        m_rand = fold_K_writes(
            A, S4.add_skip_delta(copy.deepcopy(Z), (beta_A * (1.0 - r2)[None, :]) @ W40[perm_D]),
            perm_D, K, B_K_U.T,
        )

        m_A = S4.add_skip_delta(copy.deepcopy(Z), dSK_A)
        m_B = fold_K_writes(A, Z, D, K, B_K.T)
        m_U = fold_K_writes(A, S4.add_skip_delta(copy.deepcopy(Z), dSK_U), D, K, B_K_U.T)

        builds, kls = {"Z": {kk: round(vv, 5) for kk, vv in res_Z.items()}}, {"Z": kl_Z}
        for tag, bm in [("Tool_A_par_L1k8", m_A), ("Tool_B_sib_Konly", m_B), ("Unified_Convex", m_U), ("rand_null", m_rand)]:
            r, kl = r_eval.eval_model(bm, kl_Z=kl_Z)
            builds[tag] = {kk: round(vv, 5) for kk, vv in r.items()}
            kls[tag] = kl

        boots = {
            "unif_vs_rand": S4.paired_boot_diff(kls["Unified_Convex"], kls["rand_null"], kl_Z),
            "unif_vs_toolA": S4.paired_boot_diff(kls["Unified_Convex"], kls["Tool_A_par_L1k8"], kl_Z),
            "unif_vs_toolB": S4.paired_boot_diff(kls["Unified_Convex"], kls["Tool_B_sib_Konly"], kl_Z),
        }
        out_r[cname] = dict(
            n_deleted=len(D),
            mean_r2=round(float(r2.mean()), 4),
            parent_share=round(float(1.0 - r2.mean()), 4),
            neg_K_frac=round(float((B_K_U < 0).mean()), 4),
            builds=builds,
            bootstrap=boots,
        )
        print(
            f"  {cname:<10} (|D|={len(D):3d}, r2={r2.mean():.2f}, p_share={1-r2.mean():.2f}, negK={(B_K_U<0).mean():.2f}): "
            f"Z={builds['Z']['kl']:.4f} | A={builds['Tool_A_par_L1k8']['rec_all']*100:+5.1f}% "
            f"| B={builds['Tool_B_sib_Konly']['rec_all']*100:+5.1f}% "
            f"| Unif={builds['Unified_Convex']['rec_all']*100:+5.1f}% "
            f"(rand={builds['rand_null']['rec_all']*100:+5.1f}%)",
            flush=True,
        )
    return out_r


def run_partA_clip(T, stream_info, clip_eval_8):
    parent_blk, child_blk = 8, 9
    rw8 = S12.clip_block_rw(T["blocks"][parent_blk])
    rw9 = S12.clip_block_rw(T["blocks"][child_blk])
    S9 = stream_info[child_blk]["Sigma_mlp_act"]
    sigma_8 = np.sqrt(stream_info[parent_blk]["var_a"])
    pf_9 = stream_info[child_blk]["p_fire"]
    s_rms_9 = stream_info[child_blk]["s_rms"]

    cut_list = []
    for frac in (0.10, 0.25, 0.50, 0.75, 0.90):
        Dm, Km = S12.make_mag_cut_clip(T["blocks"][child_blk], del_frac=frac)
        cut_list.append((f"mag_{int(frac*100)}pct", Dm, Km, [], []))
    br = S12.make_branch_ladder_cuts_clip(T, child_blk, parent_blk, n_parents=24, children_per_parent=12)
    for frac in (0.25, 0.50, 0.75, 1.00):
        c = br["ladder"][frac]
        cut_list.append((f"br_{int(frac*100)}pct", c["D"], c["K"], c["K_sib"], c["K_unrel"]))

    out_c = {}
    print("\n=== Part A2: CLIP ViT Block 9 Unified Gradient Across Cuts ===", flush=True)
    for cname, D, K, K_sib, K_unrel in cut_list:
        Z = S12.zero_clip_mlp(T, child_blk, D)
        res_Z, kl_Z = clip_eval_8.eval_model(Z, K=K, K_sib=K_sib, K_unrel=K_unrel)

        B_K, r2 = solve_sibling_and_r2(S9, D, K, ridge=0.15)
        beta_P = solve_clip_L1_parents(rw9["R_eff"][D], rw8["W"], sigma_8, pf_9[D], s_rms_9, k=8)
        W_D = rw9["W"][D]

        def make_clip(dW_P, dW_K_mat):
            Wm = copy.deepcopy(Z)
            if float(np.abs(dW_P).max()) > 0:
                Wm["blocks"][parent_blk]["pr_w"] += torch.as_tensor(dW_P.T, dtype=torch.float32)
            if float(np.abs(dW_K_mat).max()) > 0:
                Wm["blocks"][child_blk]["pr_w"][:, torch.as_tensor(K, dtype=torch.long)] += torch.as_tensor(
                    dW_K_mat.T, dtype=torch.float32
                )
            return Wm

        dW_P_A = beta_P.T @ W_D
        dW_K_B = B_K @ W_D
        dW_P_U = (beta_P * (1.0 - r2)[:, None]).T @ W_D
        dW_K_conv = (B_K * r2[None, :]) @ W_D

        perm_D = rng.choice(rw9["W"].shape[0], len(D), replace=False)
        W_D_rand = rw9["W"][perm_D]
        m_rand = make_clip((beta_P * (1.0 - r2)[:, None]).T @ W_D_rand, (B_K * r2[None, :]) @ W_D_rand)

        cands = [
            ("Z", Z),
            ("Tool_A_par_L1k8", make_clip(dW_P_A, np.zeros((len(K), 768)))),
            ("Tool_B_sib_Konly", make_clip(np.zeros((3072, 768)), dW_K_B)),
            ("Unified_Convex", make_clip(dW_P_U, dW_K_conv)),
            ("Unified_Residual", make_clip(dW_P_U, dW_K_B)),
            ("rand_null", m_rand),
        ]
        builds, kls = {}, {}
        for tag, bm in cands:
            r, kl = clip_eval_8.eval_model(bm, K=K, K_sib=K_sib, K_unrel=K_unrel)
            r["rec_all"] = 1.0 - r["kl"] / max(res_Z["kl"], 1e-12)
            builds[tag] = {kk: round(vv, 5) for kk, vv in r.items()}
            kls[tag] = kl

        boots = {
            "conv_vs_rand": S4.paired_boot_diff(kls["Unified_Convex"], kls["rand_null"], kl_Z),
            "resid_vs_rand": S4.paired_boot_diff(kls["Unified_Residual"], kls["rand_null"], kl_Z),
            "resid_vs_toolB": S4.paired_boot_diff(kls["Unified_Residual"], kls["Tool_B_sib_Konly"], kl_Z),
        }
        out_c[cname] = dict(
            n_deleted=len(D), n_kept=len(K),
            mean_r2=round(float(r2.mean()), 4),
            parent_share=round(float(1.0 - r2.mean()), 4),
            neg_K_frac=round(float((B_K < 0).mean()), 4),
            builds=builds,
            bootstrap=boots,
        )
        print(
            f"  {cname:<10} (|D|={len(D):4d}, r2={r2.mean():.2f}, negK={(B_K<0).mean():.2f}): "
            f"Z={builds['Z']['kl']:.4f} | A={builds['Tool_A_par_L1k8']['rec_all']*100:+5.2f}% "
            f"| B={builds['Tool_B_sib_Konly']['rec_all']*100:+5.2f}% "
            f"| Conv={builds['Unified_Convex']['rec_all']*100:+5.2f}% "
            f"| Resid={builds['Unified_Residual']['rec_all']*100:+5.2f}% "
            f"| rand={builds['rand_null']['rec_all']*100:+5.2f}%",
            flush=True,
        )
    return out_c


# ===========================================================================
# PART B: Full Unified Stack Ablation
# ===========================================================================
def run_partB_ablations(T, stream_info, clip_eval_8, A, W, r_eval):
    out_b = {}
    print("\n=== Part B: Full Unified Stack Ablation ===", flush=True)

    # B1: CLIP Block 9 (mag_50pct and branch_75pct)
    parent_blk, child_blk = 8, 9
    rw8 = S12.clip_block_rw(T["blocks"][parent_blk])
    rw9 = S12.clip_block_rw(T["blocks"][child_blk])
    rw10 = S12.clip_block_rw(T["blocks"][child_blk + 1])
    rw11 = S12.clip_block_rw(T["blocks"][child_blk + 2])
    S9 = stream_info[child_blk]["Sigma_mlp_act"]
    var_P, var_9 = stream_info[parent_blk]["var_a"], stream_info[child_blk]["var_a"]
    sigma_8 = np.sqrt(var_P)
    pf_9 = stream_info[child_blk]["p_fire"]
    s_rms_9 = stream_info[child_blk]["s_rms"]

    D50, K50 = S12.make_mag_cut_clip(T["blocks"][child_blk], 0.5)
    br = S12.make_branch_ladder_cuts_clip(T, child_blk, parent_blk, n_parents=24, children_per_parent=12)
    c75 = br["ladder"][0.75]

    for cname, D, K, K_sib, K_unrel, t_pars in [
        ("clip_mag50", D50, K50, [], [], list(range(3072))),
        ("clip_br75", c75["D"], c75["K"], c75["K_sib"], c75["K_unrel"], br["target_parents"]),
    ]:
        Z = S12.zero_clip_mlp(T, child_blk, D)
        res_Z, kl_Z = clip_eval_8.eval_model(Z, K=K, K_sib=K_sib, K_unrel=K_unrel)

        B_K, r2 = solve_sibling_and_r2(S9, D, K, ridge=0.15)
        beta_P = solve_clip_L1_parents(rw9["R_eff"][D], rw8["W"], sigma_8, pf_9[D], s_rms_9, k=8)
        W_D, W_K = rw9["W"][D], rw9["W"][K]
        dW_P_U = (beta_P * (1.0 - r2)[:, None]).T @ W_D
        dW_K_conv = (B_K * r2[None, :]) @ W_D

        if cname == "clip_mag50":
            mod_m = np.linalg.norm(dW_P_U, axis=1) > 1e-12
            sc_k = np.abs(rw9["R_eff"][K] @ rw8["W"][mod_m].T).max(axis=1) if np.any(mod_m) else np.zeros(len(K))
            K_sib_eval = [K[i] for i in range(len(K)) if sc_k[i] >= np.percentile(sc_k, 75)]
            K_unrel_eval = [K[i] for i in range(len(K)) if sc_k[i] <= np.percentile(sc_k, 25)]
        else:
            K_sib_eval, K_unrel_eval = K_sib, K_unrel

        g_live, _, _ = E2.compute_clip_gamma_vectors(T, stream_info, parent_blk, child_blk, D, K, t_pars)

        def build_step(gamma_vec, do_k_rc=False, do_gc_rc=False, dW_P_use=dW_P_U, dW_K_use=dW_K_conv):
            Wm = copy.deepcopy(Z)
            W_P_new = (gamma_vec[:, None] * rw8["W"]) + dW_P_use
            Wm["blocks"][parent_blk]["pr_w"] = torch.as_tensor(W_P_new.T, dtype=torch.float32)
            Wm["blocks"][child_blk]["pr_w"][:, torch.as_tensor(K, dtype=torch.long)] += torch.as_tensor(
                dW_K_use.T, dtype=torch.float32
            )
            if do_k_rc:
                R_K = rw9["R_eff"][K]
                sib_set = set(K_sib_eval)
                sib_mask = np.array([k_i in sib_set for k_i in K], dtype=bool)
                dR_K = S12.tree_local_read_compensate(
                    R_K, sib_mask, rw8["W"], W_P_new, R_K @ rw8["W"].T, var_P, s_rms_9, top_m=16
                )
                S12.apply_clip_read_deltas(Wm["blocks"][child_blk], K, dR_K)
            if do_gc_rc:
                # Grandchild/GG read comp for uncovered (1 - r2) residual of D + parent delta
                var_K, var_D = var_9[K], var_9[D]
                dW_K_rem = (B_K * (1.0 - r2)[None, :]) @ W_D
                C_diff_D = dW_K_rem.T @ (var_K[:, None] * (W_K + dW_K_use))
                dW_P_eff = W_P_new - rw8["W"]
                V_Wo, V_Wn = rw8["W"] * var_P[:, None], W_P_new * var_P[:, None]
                C_diff = C_diff_D - (dW_P_eff.T @ V_Wn)
                C_nn_par = V_Wo.T @ dW_P_eff + dW_P_eff.T @ V_Wn
                S10 = stream_info[child_blk + 1]["Sigma_pre_mlp"] - (W_D.T * var_D[None, :]) @ W_D + C_nn_par
                S11 = stream_info[child_blk + 2]["Sigma_pre_mlp"] - (W_D.T * var_D[None, :]) @ W_D + C_nn_par
                dR10 = S12.mmse_stream_read_comp(rw10["R_eff"], C_diff, S10, ridge=0.05)
                dR11 = S12.mmse_stream_read_comp(rw11["R_eff"], C_diff, S11, ridge=0.05)
                S12.apply_clip_read_deltas(Wm["blocks"][child_blk + 1], np.arange(3072), dR10)
                S12.apply_clip_read_deltas(Wm["blocks"][child_blk + 2], np.arange(3072), dR11)
            return Wm

        perm_D = rng.choice(rw9["W"].shape[0], len(D), replace=False)
        W_D_r = rw9["W"][perm_D]
        ones_g = np.ones(3072, dtype=np.float64)

        steps = [
            ("1_Z", Z),
            ("2_Unified_Write_g1", build_step(ones_g, False, False)),
            ("3_plus_gamma_live", build_step(g_live, False, False)),
            ("4_g1_plus_TreeLocal_K_RC", build_step(ones_g, True, False)),
            ("5_g1_plus_K_and_GC_GGC_RC", build_step(ones_g, True, True)),
            ("6_rand_null", build_step(ones_g, False, False, (beta_P * (1 - r2)[:, None]).T @ W_D_r, (B_K * r2[None, :]) @ W_D_r)),
        ]
        rows, kls = {}, {}
        for tag, bm in steps:
            r, kl = clip_eval_8.eval_model(bm, K=K, K_sib=K_sib_eval, K_unrel=K_unrel_eval)
            r["rec_all"] = 1.0 - r["kl"] / max(res_Z["kl"], 1e-12)
            rows[tag] = {kk: round(vv, 5) for kk, vv in r.items()}
            kls[tag] = kl

        boots = {
            "step2_vs_rand": S4.paired_boot_diff(kls["2_Unified_Write_g1"], kls["6_rand_null"], kl_Z),
            "step5_vs_step2": S4.paired_boot_diff(kls["5_g1_plus_K_and_GC_GGC_RC"], kls["2_Unified_Write_g1"], kl_Z),
            "step5_vs_rand": S4.paired_boot_diff(kls["5_g1_plus_K_and_GC_GGC_RC"], kls["6_rand_null"], kl_Z),
        }
        out_b[cname] = dict(builds=rows, bootstrap=boots)
        print(f"  [{cname}]", flush=True)
        for tag, r in rows.items():
            print(
                f"    {tag:<28} KL={r['kl']:.4f} rec={r['rec_all']*100:+6.2f}% "
                f"| sib={r['kept_sib_post_drift']*100:5.2f}% unrel={r['kept_unrel_post_drift']*100:5.2f}% "
                f"gc={r['gc_drift']*100:5.2f}% ggc={r['ggc_drift']*100:5.2f}%",
                flush=True,
            )

    # B2: ResNet w50p_40 ablation
    R40 = W["R40_sum"].astype(np.float64)
    W40 = W["W40_sum"].astype(np.float64)
    SKIP = W["SKIP"].astype(np.float64)
    R41 = W["R41_sum"].astype(np.float64)
    W_fc = A.fc.weight.detach().double().cpu().numpy()
    K_s3 = S12.arc_cosine_second_moment(np.eye(256), "relu")
    G40 = R40 @ K_s3 @ R40.T
    K40_sum = S12.arc_cosine_second_moment(G40, "relu")
    m1_40 = np.sqrt(np.maximum(np.diag(G40), 1e-12) / (2.0 * np.pi))
    Cov40 = 0.5 * ((K40_sum - np.outer(m1_40, m1_40)) + (K40_sum - np.outer(m1_40, m1_40)).T)
    m1_s3 = np.sqrt(1.0 / (2.0 * np.pi)) * np.ones(256)
    Cov_s3 = K_s3 - np.outer(m1_s3, m1_s3)
    K40_unit, _ = build_pure_weight_K40(A, W)
    s1_41, _ = S4.TB._bn_affine(A.layer4[1].bn1)
    s1_41_np = s1_41.detach().double().cpu().numpy()

    c40 = S4.get_cuts()["w50p_40"]
    D, K = c40["D"], c40["K"]
    Z = S4.delete_layer40(A, D)
    res_Z, kl_Z = r_eval.eval_model(Z)

    _, beta_A = solve_credit_split_parents(R40, W40, D, k=8, split="l1", signed=False)
    B_K, r2 = solve_sibling_and_r2(K40_unit, D, K, ridge=0.25)
    dSK_U = (beta_A * (1.0 - r2)[None, :]) @ W40[D]
    B_K_U = B_K * r2[None, :]

    g_live_r = np.ones(256, dtype=np.float64)
    for p in range(256):
        eD = float(np.sum(R40[D, p] ** 2))
        eK = float(np.sum(R40[K, p] ** 2))
        eDown = float(np.sum((R41 @ SKIP[p]) ** 2) + np.sum((W_fc @ SKIP[p]) ** 2))
        g_live_r[p] = (eK + eDown) / max(eK + eD + eDown, 1e-12)

    def make_res(gv, do_l41_rc=False, perm=False):
        if perm:
            pD = rng.choice(512, len(D), replace=False)
            dsk = (beta_A * (1.0 - r2)[None, :]) @ W40[pD]
            m = fold_K_writes(A, S4.add_skip_delta(copy.deepcopy(Z), dsk), pD, K, B_K_U.T)
            return m
        delta_sk = ((gv[:, None] * SKIP) + dSK_U) - SKIP
        m = fold_K_writes(A, S4.add_skip_delta(copy.deepcopy(Z), delta_sk), D, K, B_K_U.T)
        if do_l41_rc:
            KK = Cov40[np.ix_(K, K)]
            tr_KK = float(np.trace(KK)) / len(K)
            B_K_res = np.linalg.solve(KK + 0.25 * tr_KK * np.eye(len(K)), Cov40[np.ix_(K, D)])
            dW_rem = (B_K_res * (1.0 - r2)[None, :]) @ W40[D]
            C_diff = 0.5 * (dW_rem.T @ KK @ W40[K]) - 0.5 * (delta_sk.T @ Cov_s3 @ (SKIP + delta_sk))
            C_nn = 0.5 * (W40[K].T @ KK @ W40[K] + (SKIP + delta_sk).T @ Cov_s3 @ (SKIP + delta_sk))
            tr = max(float(np.trace(C_nn)) / 512.0, 1e-12)
            dM = np.linalg.solve((C_nn + 5.0 * tr * np.eye(512)).T, C_diff.T).T
            dR41 = R41 @ dM
            dR41 -= dR41.mean(axis=1, keepdims=True)
            with torch.no_grad():
                add = torch.as_tensor(dR41 / s1_41_np[:, None], dtype=m.layer4[1].conv1.weight.dtype)
                m.layer4[1].conv1.weight += add[:, :, None, None] / 9.0
        return m

    r_rows, r_kls = {}, {}
    for tag, bm in [
        ("1_Z", Z),
        ("2_Unified_Convex_g1", make_res(np.ones(256), False)),
        ("3_plus_gamma_live", make_res(g_live_r, False)),
        ("4_g1_plus_l41_RC", make_res(np.ones(256), True)),
        ("5_rand_null", make_res(np.ones(256), False, perm=True)),
    ]:
        r, kl = r_eval.eval_model(bm, kl_Z=kl_Z)
        r_rows[tag] = {kk: round(vv, 5) for kk, vv in r.items()}
        r_kls[tag] = kl

    out_b["resnet_w50p40"] = dict(
        builds=r_rows,
        bootstrap={
            "step2_vs_rand": S4.paired_boot_diff(r_kls["2_Unified_Convex_g1"], r_kls["5_rand_null"], kl_Z),
            "step4_vs_step2": S4.paired_boot_diff(r_kls["4_g1_plus_l41_RC"], r_kls["2_Unified_Convex_g1"], kl_Z),
        },
    )
    print("  [resnet_w50p40]", flush=True)
    for tag, r in r_rows.items():
        print(f"    {tag:<28} KL={r['kl']:.4f} rec={r.get('rec_all',0)*100:+6.2f}% top1={r['top1']:.3f}", flush=True)
    return out_b


# ===========================================================================
# PART C: Multi-Layer Recursive Build on CLIP ViT (Blocks 7..11 & 0..11)
# ===========================================================================
@torch.no_grad()
def measure_block_stream_rms(W_mod, X_img, n=50):
    Wd = vitgen.to(W_mod, S12.DEV)
    x = vitgen.embed(Wd, X_img[:n].to(S12.DEV).float())
    rms_list = []
    for B in Wd["blocks"]:
        x = x + (vitgen.attn(vitgen.norm(x, B["ln1"]), B) if B["q_w"].shape[0] else 0.0)
        xc = x - x.mean(dim=-1, keepdim=True)
        rms_list.append(round(float(xc.pow(2).mean().sqrt()), 4))
        if B["fc_w"].shape[0]:
            x = x + F.linear(F.gelu(F.linear(vitgen.norm(x, B["ln2"]), B["fc_w"], B["fc_b"])), B["pr_w"], B["pr_b"])
    return rms_list


def build_multiblock_clip(T, stream_info, pruned_blocks, mode="sib_only", del_frac=0.5):
    """Build multi-block 50% MLP-pruned CLIP ViT models (pure weights, zero images).

    Modes:
      - Z_multi: delete D[b] in each b in pruned_blocks
      - sib_only: independent per-block kept-sibling fold
      - rec_convex: backward pass b=last..first, r2 to K_b, (1-r2) bubbled to b-1
      - rec_residual: backward pass b=last..first, 1.0*B_K to K_b, (1-r2) bubbled to b-1
      - rec_plus_rc: rec_residual + forward-pass SNR-weighted MMSE read comp on surviving blocks
      - rand_null: matched-norm random-child fold across pruned_blocks
    """
    Wm = copy.deepcopy(T)
    cuts = {}
    for b in pruned_blocks:
        Db, Kb = S12.make_mag_cut_clip(T["blocks"][b], del_frac=del_frac)
        cuts[b] = (Db, Kb)
        idx = torch.as_tensor(Db, dtype=torch.long)
        Wm["blocks"][b]["fc_w"][idx] = 0.0
        Wm["blocks"][b]["fc_b"][idx] = 0.0
        Wm["blocks"][b]["pr_w"][:, idx] = 0.0

    if mode == "Z_multi":
        return Wm

    # Track current effective write matrix W_cur[b] (3072 x 768) for backward bubbling
    W_cur = [S12.clip_block_rw(T["blocks"][b])["W"].copy() for b in range(len(T["blocks"]))]
    dW_bubbled = [np.zeros_like(W_cur[b]) for b in range(len(T["blocks"]))]

    for b in sorted(pruned_blocks, reverse=True):
        Db, Kb = cuts[b]
        Sb = stream_info[b]["Sigma_mlp_act"]
        B_K, r2 = solve_sibling_and_r2(Sb, Db, Kb, ridge=0.15)
        W_Db = W_cur[b][Db]  # includes any writes bubbled up from pruned descendants b+1...!

        if mode == "rand_null":
            perm_D = rng.choice(W_cur[b].shape[0], len(Db), replace=False)
            dW_K = B_K @ W_cur[b][perm_D]
            Wm["blocks"][b]["pr_w"][:, torch.as_tensor(Kb, dtype=torch.long)] += torch.as_tensor(
                dW_K.T, dtype=torch.float32
            )
            continue

        if mode == "sib_only":
            dW_K = B_K @ W_Db
            Wm["blocks"][b]["pr_w"][:, torch.as_tensor(Kb, dtype=torch.long)] += torch.as_tensor(
                dW_K.T, dtype=torch.float32
            )
            continue

        # Recursive modes: split r2 -> K_b, (1 - r2) -> parent block b-1 (if b > 0)
        k_mult = r2[None, :] if mode in ("rec_convex", "rec_plus_rc") else np.ones((1, len(Db)))
        if b > 0:
            rw_c = S12.clip_block_rw(T["blocks"][b])
            sigma_p = np.sqrt(stream_info[b - 1]["var_a"])
            beta_P = solve_clip_L1_parents(
                rw_c["R_eff"][Db], W_cur[b - 1], sigma_p, stream_info[b]["p_fire"][Db], stream_info[b]["s_rms"], k=8
            )
            dW_P = (beta_P * (1.0 - r2)[:, None]).T @ W_Db
            W_cur[b - 1] = W_cur[b - 1] + dW_P
            dW_bubbled[b - 1] = dW_bubbled[b - 1] + dW_P
            Wm["blocks"][b - 1]["pr_w"] += torch.as_tensor(dW_P.T, dtype=torch.float32)
        else:
            k_mult = np.ones((1, len(Db)))

        dW_K = (B_K * k_mult) @ W_Db
        W_cur[b][Kb] = W_cur[b][Kb] + dW_K
        Wm["blocks"][b]["pr_w"][:, torch.as_tensor(Kb, dtype=torch.long)] += torch.as_tensor(
            dW_K.T, dtype=torch.float32
        )

    if mode == "rec_plus_rc":
        # Forward pass unbiased MMSE read compensation on blocks receiving modified/pruned stream
        min_b = min(pruned_blocks)
        for b in range(max(1, min_b), len(T["blocks"])):
            # Sum C_diff from pruned/bubbled block b-1
            rw_b = S12.clip_block_rw(T["blocks"][b])
            W_orig_prev = S12.clip_block_rw(T["blocks"][b - 1])["W"]
            var_prev = stream_info[b - 1]["var_a"]
            C_diff = np.zeros((768, 768), dtype=np.float64)
            C_nn = stream_info[b]["Sigma_pre_mlp"].copy()

            if (b - 1) in cuts:
                Dp, Kp = cuts[b - 1]
                Sp = stream_info[b - 1]["Sigma_mlp_act"]
                Bp_K, rp2 = solve_sibling_and_r2(Sp, Dp, Kp, ridge=0.15)
                W_Dp = W_orig_prev[Dp]
                # Uncovered residual of D_{b-1} under rec_convex
                dW_Kp_rem = (Bp_K * (1.0 - rp2)[None, :]) @ W_Dp
                C_diff += dW_Kp_rem.T @ (var_prev[Kp, None] * W_orig_prev[Kp])
                C_nn = C_nn - (W_Dp.T * var_prev[None, Dp]) @ W_Dp
            if float(np.abs(dW_bubbled[b - 1]).max()) > 0.0:
                dWp = dW_bubbled[b - 1]
                W_np = W_orig_prev + dWp
                V_Wo = W_orig_prev * var_prev[:, None]
                V_Wn = W_np * var_prev[:, None]
                C_diff -= dWp.T @ V_Wn
                C_nn = C_nn + V_Wo.T @ dWp + dWp.T @ V_Wn

            if float(np.abs(C_diff).max()) > 0.0:
                idx_live = cuts[b][1] if b in cuts else np.arange(3072)
                dR = S12.mmse_stream_read_comp(rw_b["R_eff"][idx_live], C_diff, C_nn, ridge=0.10)
                S12.apply_clip_read_deltas(Wm["blocks"][b], idx_live, dR)

    return Wm


def run_partC_multilayer_clip(T, stream_info, clip_eval_0, held_data):
    rms_teacher = measure_block_stream_rms(T, held_data["X_img"], n=50)

    out_c = {}
    print("\n=== Part C: Multi-Layer Recursive Build on CLIP ViT (50% MLP cut) ===", flush=True)
    for rname, blk_list in [("blocks_7_to_11", list(range(7, 12))), ("all_12_blocks", list(range(0, 12)))]:
        Z_m = build_multiblock_clip(T, stream_info, blk_list, mode="Z_multi")
        res_Z, kl_Z = clip_eval_0.eval_model(Z_m)

        builds, kls, rms_track = {}, {}, {}
        for tag, mode in [
            ("Z_multi", "Z_multi"),
            ("sib_fold_independent", "sib_only"),
            ("recursive_backward_convex", "rec_convex"),
            ("recursive_backward_residual", "rec_residual"),
            ("recursive_plus_readcomp", "rec_plus_rc"),
            ("random_null", "rand_null"),
        ]:
            bm = Z_m if mode == "Z_multi" else build_multiblock_clip(T, stream_info, blk_list, mode=mode)
            r, kl = clip_eval_0.eval_model(bm)
            r["rec_all"] = 1.0 - r["kl"] / max(res_Z["kl"], 1e-12)
            builds[tag] = dict(
                kl=round(r["kl"], 5), rec_all=round(r["rec_all"], 4),
                top1=round(r["top1"], 4), agree=round(r["agree"], 4),
            )
            kls[tag] = kl
            if tag in ("Z_multi", "sib_fold_independent", "recursive_backward_convex", "recursive_backward_residual"):
                rms_track[tag] = measure_block_stream_rms(bm, held_data["X_img"], n=50)

        boots = {
            "rec_conv_vs_rand": S4.paired_boot_diff(kls["recursive_backward_convex"], kls["random_null"], kl_Z),
            "rec_resid_vs_rand": S4.paired_boot_diff(kls["recursive_backward_residual"], kls["random_null"], kl_Z),
            "rec_resid_vs_sib": S4.paired_boot_diff(kls["recursive_backward_residual"], kls["sib_fold_independent"], kl_Z),
            "rec_rc_vs_rec_conv": S4.paired_boot_diff(kls["recursive_plus_readcomp"], kls["recursive_backward_convex"], kl_Z),
            "rec_rc_vs_rec_resid": S4.paired_boot_diff(kls["recursive_plus_readcomp"], kls["recursive_backward_residual"], kl_Z),
        }
        out_c[rname] = dict(
            pruned_blocks=blk_list,
            rms_teacher_held50=rms_teacher,
            rms_by_build_held50=rms_track,
            builds=builds,
            bootstrap=boots,
        )
        print(f"  [{rname}]", flush=True)
        for tag, r in builds.items():
            print(f"    {tag:<28} KL={r['kl']:.4f} rec={r['rec_all']*100:+6.2f}% top1={r['top1']:.3f} agree={r['agree']:.3f}", flush=True)
        print(f"    Teacher blk RMS:  {rms_teacher}", flush=True)
        print(f"    RecResid blk RMS: {rms_track['recursive_backward_residual']}", flush=True)
        print(f"    CI rec_resid vs sib: {boots['rec_resid_vs_sib']} | rec_rc vs rec_resid: {boots['rec_rc_vs_rec_resid']}", flush=True)

    return out_c


def main():
    import time
    t0 = time.time()
    T = board.clip_teacher()
    stream_info = S12.clip_pure_weight_stream_cov(T)
    test_clip = S12.load_clip_data("test", n_photos=300)
    held_clip = S12.load_clip_data("held", n_photos=50)

    A = S4.load_A()
    W = S4.extract_stage4_weights(A)
    cache = S4.load_or_build_cache()

    # Fast GPU-resident evaluators + identity checks
    r_eval = S12.FastResNetStage4Evaluator(A, cache["test"])
    assert r_eval.identity_max_kl < 1e-4, f"ResNet identity failed: {r_eval.identity_max_kl}"

    s0_test = S12.precompute_clip_stream(T, test_clip["X_img"], start_block=0)
    clip_eval_0 = S12.FastClipEvaluator(T, s0_test, start_block=0, ref_data=test_clip, block_idx=None)
    assert clip_eval_0.identity_max_kl < 2e-3, f"CLIP start=0 identity failed: {clip_eval_0.identity_max_kl}"

    s8_test = S12.precompute_clip_stream(T, test_clip["X_img"], start_block=8)
    clip_eval_8 = S12.FastClipEvaluator(T, s8_test, start_block=8, ref_data=test_clip, block_idx=9)
    assert clip_eval_8.identity_max_kl < 2e-3, f"CLIP start=8 identity failed: {clip_eval_8.identity_max_kl}"
    print(f"Setup + identity checks in {time.time() - t0:.2f}s (CLIP dtype={clip_eval_8.dtype})", flush=True)

    partA = dict(
        resnet_layer40=run_partA_resnet(A, W, r_eval),
        clip_block9=run_partA_clip(T, stream_info, clip_eval_8),
    )
    partB = run_partB_ablations(T, stream_info, clip_eval_8, A, W, r_eval)
    partC = run_partC_multilayer_clip(T, stream_info, clip_eval_0, held_clip)

    out = dict(
        checks=dict(
            clip_start0_identity_max_kl=round(clip_eval_0.identity_max_kl, 7),
            clip_start8_identity_max_kl=round(clip_eval_8.identity_max_kl, 7),
            clip_eval_dtype=str(clip_eval_8.dtype),
            resnet_identity_max_kl=round(r_eval.identity_max_kl, 7),
        ),
        partA_unified_gradient=partA,
        partB_unified_ablation=partB,
        partC_multilayer_clip=partC,
    )
    out_path = os.path.join(S12.OUT_DIR, "exp3_unified_gradient_equation.json")
    json.dump(out, open(out_path, "w"), indent=1)
    print(f"\nSaved {out_path} in {time.time() - t0:.1f}s total", flush=True)


if __name__ == "__main__":
    main()

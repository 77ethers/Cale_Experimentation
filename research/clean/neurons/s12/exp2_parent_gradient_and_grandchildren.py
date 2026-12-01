"""Experiment 2 (Session 12): Parent-Write Retention Gradient (gamma_p) & Grandchild/Great-Grandchild Read Comp.

Part A — Pure-Weight Listener Audit ("Who actually uses parent p's normal write?"):
  - CLIP ViT-B/16 (parents in Block 8 and Block 6)
  - ResNet-18 (layer3 -> layer4.0 -> layer4.1 -> fc, and layer4.0 -> layer4.1 -> fc)

Part B — Kept-Sibling Fraction Ladder (del_frac = 0.25, 0.50, 0.75, 1.00) & gamma_p Gradient:
  - CLIP ViT Block 8 -> 9 -> 10 -> 11 (test n=300)
  - ResNet-18 layer3 -> layer4.0 -> layer4.1 AND layer4.0 -> layer4.1 -> fc (test n=1000)
  Sweeps gamma in {0.0, 0.25, 0.50, 0.75, 1.0} and evaluates pure-weight formulas:
  `gamma_live_ratio`, `gamma_child_only`, and `subspace_drop_dead`.

Part C — Grandchild (L+1) & Great-Grandchild (L+2+) Read Compensation:
  - CLIP ViT Block 9 (mag_50pct, branch_50pct, branch_100pct, test n=300)
  - ResNet-18 layer4.0 -> layer4.1 -> fc (w50p_40 and branch_100pct, test n=1000)
  Tests `gc_pure_read_coarsening` (0.00% Layer-L drift!), `gc_readcomp_on_parent`,
  `gc_readcomp_with_gamma`, and matched-norm random null `gc_readcomp_rand`.

Outputs: research/clean/neurons/out/s12/exp2_parent_gradient_and_grandchildren.json
"""
import argparse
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
import board  # noqa: E402
import s4_common as S4  # noqa: E402
from exp1_pure_weight_multiparent import solve_credit_split_parents  # noqa: E402

torch.set_grad_enabled(False)
rng = np.random.default_rng(1202)


# ===========================================================================
# PART A: Pure-Weight Listener Audit
# ===========================================================================
def audit_clip_listeners(T, stream_info, parent_block, del_frac=0.5):
    child_block = parent_block + 1
    D, K = S12.make_mag_cut_clip(T["blocks"][child_block], del_frac=del_frac)
    rw_p = S12.clip_block_rw(T["blocks"][parent_block])
    W_P = rw_p["W"]  # (3072, 768)

    # Energy read from parent p by each downstream group (normalized by ln s_rms)
    rw_c = S12.clip_block_rw(T["blocks"][child_block])
    s_c = stream_info[child_block]["s_rms"]
    pf_c = stream_info[child_block]["p_fire"]
    R_D = rw_c["R_eff"][D] / s_c
    R_K = rw_c["R_eff"][K] / s_c
    E_D_raw = np.sum((W_P @ R_D.T) ** 2, axis=1)
    E_K_raw = np.sum((W_P @ R_K.T) ** 2, axis=1)
    E_D_pf = ((W_P @ R_D.T) ** 2) @ pf_c[D]
    E_K_pf = ((W_P @ R_K.T) ** 2) @ pf_c[K]

    # Child block attention q/k/v
    Bc = T["blocks"][child_block]
    g1 = Bc["ln1"]["g"].detach().double().cpu().numpy()
    s1 = max(float(np.sqrt(np.trace(S12._center_cov(stream_info[child_block]["Sigma_in"])) / 768.0)), 1e-6)
    E_attn = np.zeros(W_P.shape[0], dtype=np.float64)
    for k_att in ("q_w", "k_w", "v_w"):
        Ra = Bc[k_att].detach().double().cpu().numpy() * g1[None, :]
        Ra = (Ra - Ra.mean(axis=1, keepdims=True)) / s1
        E_attn += np.sum((W_P @ Ra.T) ** 2, axis=1)

    # Grandchildren (child_block + 1) and Great-grandchildren (child_block + 2 .. 11)
    def block_energy(b_idx, weighted=False):
        if b_idx >= len(T["blocks"]):
            return np.zeros(W_P.shape[0], dtype=np.float64)
        rw_b = S12.clip_block_rw(T["blocks"][b_idx])
        sb = stream_info[b_idx]["s_rms"]
        Rb = rw_b["R_eff"] / sb
        e_mlp = ((W_P @ Rb.T) ** 2) @ (stream_info[b_idx]["p_fire"] if weighted else np.ones(Rb.shape[0]))
        Bb = T["blocks"][b_idx]
        gb1 = Bb["ln1"]["g"].detach().double().cpu().numpy()
        sb1 = max(float(np.sqrt(np.trace(S12._center_cov(stream_info[b_idx]["Sigma_in"])) / 768.0)), 1e-6)
        e_a = np.zeros(W_P.shape[0], dtype=np.float64)
        for k_att in ("q_w", "k_w", "v_w"):
            Ra = Bb[k_att].detach().double().cpu().numpy() * gb1[None, :]
            Ra = (Ra - Ra.mean(axis=1, keepdims=True)) / sb1
            e_a += np.sum((W_P @ Ra.T) ** 2, axis=1)
        return e_mlp + (0.2 * e_a if weighted else e_a)

    E_gc_raw = block_energy(child_block + 1, weighted=False)
    E_gc_pf = block_energy(child_block + 1, weighted=True)
    E_ggc_raw = sum(block_energy(b_i, weighted=False) for b_i in range(child_block + 2, len(T["blocks"])))
    E_ggc_pf = sum(block_energy(b_i, weighted=True) for b_i in range(child_block + 2, len(T["blocks"])))

    # Output head (ln_post @ proj)
    lnp_g = T["ln_post"]["g"].detach().double().cpu().numpy()
    proj = T["proj"].detach().double().cpu().numpy()
    R_proj = (proj * lnp_g[:, None]).T
    R_proj = (R_proj - R_proj.mean(axis=1, keepdims=True)) / max(stream_info[-1]["s_rms"], 1e-6)
    E_head = np.sum((W_P @ R_proj.T) ** 2, axis=1)

    def summarize(ED, EK, Eatt, Egc, Eggc, Ehd):
        tot = np.maximum(ED + EK + Eatt + Egc + Eggc + Ehd, 1e-12)
        return dict(
            child_D=round(float(np.mean(ED / tot)), 4),
            child_K=round(float(np.mean(EK / tot)), 4),
            child_attn=round(float(np.mean(Eatt / tot)), 4),
            grandchild_L1=round(float(np.mean(Egc / tot)), 4),
            great_grandchild_L2p=round(float(np.mean(Eggc / tot)), 4),
            output_head=round(float(np.mean(Ehd / tot)), 4),
        )

    return dict(
        raw_energy_shares=summarize(E_D_raw, E_K_raw, E_attn, E_gc_raw, E_ggc_raw, E_head),
        pfire_weighted_shares=summarize(E_D_pf, E_K_pf, 0.2 * E_attn, E_gc_pf, E_ggc_pf, 0.5 * E_head),
    )


def audit_resnet_listeners(A, W):
    cuts = S4.get_cuts()
    R40 = W["R40_sum"].astype(np.float64)
    W40 = W["W40_sum"].astype(np.float64)
    SKIP = W["SKIP"].astype(np.float64)
    R41 = W["R41_sum"].astype(np.float64)
    W41 = W["W41_sum"].astype(np.float64)
    W_fc = A.fc.weight.detach().double().cpu().numpy()

    # 1. layer3 (s3) under w50p_40: children layer4.0 via R40, grandchildren layer4.1 + fc via SKIP
    c40 = cuts["w50p_40"]
    D40, K40 = c40["D"], c40["K"]
    E_s3_D = np.sum(R40[D40, :] ** 2, axis=0)
    E_s3_K = np.sum(R40[K40, :] ** 2, axis=0)
    E_s3_gc = np.sum((SKIP @ R41.T) ** 2, axis=1)
    E_s3_fc = np.sum((SKIP @ W_fc.T) ** 2, axis=1)
    tot_s3 = np.maximum(E_s3_D + E_s3_K + E_s3_gc + E_s3_fc, 1e-12)

    # 2. layer4.0 under w50p_41: children layer4.1 via R41 @ W40, output fc via W_fc @ W40
    c41 = cuts["w50p_41"]
    D41, K41 = c41["D"], c41["K"]
    E_40_D = np.sum((W40 @ R41[D41].T) ** 2, axis=1)
    E_40_K = np.sum((W40 @ R41[K41].T) ** 2, axis=1)
    E_40_fc = np.sum((W40 @ W_fc.T) ** 2, axis=1)
    tot_40 = np.maximum(E_40_D + E_40_K + E_40_fc, 1e-12)

    return dict(
        layer3_under_w50p40=dict(
            child_D40=round(float(np.mean(E_s3_D / tot_s3)), 4),
            child_K40=round(float(np.mean(E_s3_K / tot_s3)), 4),
            grandchild_L41_via_skip=round(float(np.mean(E_s3_gc / tot_s3)), 4),
            output_fc_via_skip=round(float(np.mean(E_s3_fc / tot_s3)), 4),
        ),
        layer40_under_w50p41=dict(
            child_D41=round(float(np.mean(E_40_D / tot_40)), 4),
            child_K41=round(float(np.mean(E_40_K / tot_40)), 4),
            output_fc_direct=round(float(np.mean(E_40_fc / tot_40)), 4),
        ),
    )


# ===========================================================================
# PART B: Kept-Sibling Ladder & Parent-Write Retention Gradient (gamma_p)
# ===========================================================================
def compute_clip_gamma_vectors(T, stream_info, parent_block, child_block, D, K, target_parents):
    """Compute per-parent pure-weight gamma_live_ratio, gamma_child_only, and surgical subspace_drop_dead."""
    rw_p = S12.clip_block_rw(T["blocks"][parent_block])
    rw_c = S12.clip_block_rw(T["blocks"][child_block])
    s_c = stream_info[child_block]["s_rms"]
    R_D = rw_c["R_eff"][D] / s_c
    R_K = rw_c["R_eff"][K] / s_c

    # Collect downstream reads (child attn + blocks child_block+1..11 + proj)
    down_R_list = []
    Bc = T["blocks"][child_block]
    g1 = Bc["ln1"]["g"].detach().double().cpu().numpy()
    s1 = max(float(np.sqrt(np.trace(S12._center_cov(stream_info[child_block]["Sigma_in"])) / 768.0)), 1e-6)
    for k_att in ("q_w", "k_w", "v_w"):
        Ra = Bc[k_att].detach().double().cpu().numpy() * g1[None, :]
        down_R_list.append((Ra - Ra.mean(axis=1, keepdims=True)) / s1)
    for b_i in range(child_block + 1, len(T["blocks"])):
        rw_b = S12.clip_block_rw(T["blocks"][b_i])
        down_R_list.append(rw_b["R_eff"] / stream_info[b_i]["s_rms"])
    lnp_g = T["ln_post"]["g"].detach().double().cpu().numpy()
    R_proj = (T["proj"].detach().double().cpu().numpy() * lnp_g[:, None]).T
    R_proj = (R_proj - R_proj.mean(axis=1, keepdims=True)) / max(stream_info[-1]["s_rms"], 1e-6)
    down_R_list.append(R_proj)
    R_down = np.vstack(down_R_list)

    W_P = rw_p["W"]
    gamma_live = np.ones(W_P.shape[0], dtype=np.float64)
    gamma_child = np.ones(W_P.shape[0], dtype=np.float64)
    W_P_subspace = W_P.copy()

    for p in target_parents:
        w = W_P[p]
        eD_vec = (R_D @ w) ** 2
        eK_vec = (R_K @ w) ** 2
        eDown_vec = (R_down @ w) ** 2
        eD = float(eD_vec.sum())
        eK = float(eK_vec.sum())
        eDown = float(eDown_vec.sum())
        gamma_child[p] = eK / max(eK + eD, 1e-12)
        gamma_live[p] = (eK + eDown) / max(eK + eD + eDown, 1e-12)

        # Surgical subspace drop: project out span(top dead R_D) orthogonal to top live [R_K; R_down]
        top_K = R_K[np.argsort(-eK_vec)[:min(24, len(R_K))]]
        top_dn = R_down[np.argsort(-eDown_vec)[:24]]
        live_mat = np.vstack([top_K, top_dn]) if len(top_K) else top_dn
        _, sl, vtl = np.linalg.svd(live_mat, full_matrices=False)
        V_live = vtl[sl > 1e-6 * sl[0]].T

        top_D = R_D[np.argsort(-eD_vec)[:min(16, len(R_D))]]
        if len(top_D):
            D_perp = top_D - (top_D @ V_live) @ V_live.T
            _, sd, vtd = np.linalg.svd(D_perp, full_matrices=False)
            keep_d = sd > 1e-4 * max(sd[0], 1e-12)
            if np.any(keep_d):
                V_dead = vtd[keep_d].T
                W_P_subspace[p] = w - (w @ V_dead) @ V_dead.T

    return gamma_live, gamma_child, W_P_subspace


def run_partB_clip(T, stream_info, test_data):
    parent_blk, child_blk = 8, 9
    s_pre = S12.precompute_clip_stream(T, test_data["X_img"], start_block=parent_blk)
    br = S12.make_branch_ladder_cuts_clip(T, child_blk, parent_blk, n_parents=24, children_per_parent=12)
    target_parents = br["target_parents"]
    W_P_orig = S12.clip_block_rw(T["blocks"][parent_blk])["W"]

    out_ladder = {}
    print("\n=== Part B1: CLIP ViT Branch Ladder (Block 8 -> 9 -> 10 -> 11) & gamma_p ===", flush=True)
    for frac, cut in br["ladder"].items():
        D, K, K_sib, K_unrel = cut["D"], cut["K"], cut["K_sib"], cut["K_unrel"]
        _, _, ref_acts = S12.eval_clip_multilevel(
            T, s_pre, parent_blk, test_data, child_blk, K, K_sib=K_sib, K_unrel=K_unrel
        )
        Z = S12.zero_clip_mlp(T, child_blk, D)
        res_Z, _, _ = S12.eval_clip_multilevel(
            Z, s_pre, parent_blk, test_data, child_blk, K, K_sib=K_sib, K_unrel=K_unrel, ref_acts=ref_acts
        )
        dW_blk, dW_P, _, _, beta_P = E1.compute_multiparent_deltas(
            T, stream_info, child_blk, D, [parent_blk], k=8, use_pfire=True
        )
        rw_c = S12.clip_block_rw(T["blocks"][child_blk])
        perm_D = rng.choice(rw_c["W"].shape[0], len(D), replace=False)
        dW_P_rand = beta_P.T @ rw_c["W"][perm_D]

        g_live, g_child, W_P_sub = compute_clip_gamma_vectors(T, stream_info, parent_blk, child_blk, D, K, target_parents)

        def make_scaled(gamma_vec, add_dW, base_W=W_P_orig):
            Wm = copy.deepcopy(Z)
            W_new = (gamma_vec[:, None] * base_W) + add_dW
            Wm["blocks"][parent_blk]["pr_w"] = torch.as_tensor(W_new.T, dtype=torch.float32)
            return Wm

        cands = [("Z", Z)]
        for g_val in (0.0, 0.25, 0.5, 0.75, 1.0):
            gv = np.ones(W_P_orig.shape[0], dtype=np.float64)
            gv[target_parents] = g_val
            cands.append((f"gamma_{g_val:.2f}", make_scaled(gv, dW_P)))
        cands.extend([
            ("gamma_live_ratio", make_scaled(g_live, dW_P)),
            ("gamma_child_only", make_scaled(g_child, dW_P)),
            ("subspace_drop_dead", make_scaled(np.ones(W_P_orig.shape[0]), dW_P, base_W=W_P_sub)),
            ("par_rand_g1.0", make_scaled(np.ones(W_P_orig.shape[0]), dW_P_rand)),
        ])
        if frac == 1.0:
            gv0 = np.ones(W_P_orig.shape[0], dtype=np.float64)
            gv0[target_parents] = 0.0
            cands.append(("Z_gamma0_no_dW", make_scaled(gv0, np.zeros_like(dW_P))))

        rows = {}
        for tag, bm in cands:
            r, _, _ = S12.eval_clip_multilevel(
                bm, s_pre, parent_blk, test_data, child_blk, K, K_sib=K_sib, K_unrel=K_unrel, ref_acts=ref_acts
            )
            r["rec_all"] = 1.0 - r["kl"] / max(res_Z["kl"], 1e-12)
            rows[tag] = {kk: round(vv, 5) for kk, vv in r.items()}

        out_ladder[f"del_{int(frac*100)}pct"] = dict(
            n_deleted=len(D), n_k_sib=len(K_sib),
            mean_gamma_live=round(float(g_live[target_parents].mean()), 4),
            mean_gamma_child=round(float(g_child[target_parents].mean()), 4),
            builds=rows,
        )
        print(
            f"  del={int(frac*100):3d}% (|D|={len(D):3d}, |K_sib|={len(K_sib):3d}, "
            f"g_live={g_live[target_parents].mean():.3f}, g_child={g_child[target_parents].mean():.3f}): "
            f"Z={rows['Z']['kl']:.4f} | g0={rows['gamma_0.00']['rec_all']*100:+5.2f}% "
            f"g.5={rows['gamma_0.50']['rec_all']*100:+5.2f}% g1={rows['gamma_1.00']['rec_all']*100:+5.2f}% "
            f"glive={rows['gamma_live_ratio']['rec_all']*100:+5.2f}% gch={rows['gamma_child_only']['rec_all']*100:+5.2f}% "
            f"sub={rows['subspace_drop_dead']['rec_all']*100:+5.2f}%",
            flush=True,
        )
    return out_ladder


def run_partB_resnet(A, W, cache):
    R40 = W["R40_sum"].astype(np.float64)
    W40 = W["W40_sum"].astype(np.float64)
    SKIP = W["SKIP"].astype(np.float64)
    R41 = W["R41_sum"].astype(np.float64)
    W41 = W["W41_sum"].astype(np.float64)
    W_fc = A.fc.weight.detach().double().cpu().numpy()

    # B2a: ResNet layer3 -> layer4.0 -> layer4.1 (top 8 s3 parents from s9/true_parents.json)
    tp = json.load(open(os.path.join(S12.CLEAN, "neurons/out/s9/true_parents.json")))
    par_s3 = [r["s3_ch"] for r in tp["s3_top15"][:8]]
    r1_40 = np.maximum(R40, 0.0) * np.linalg.norm(W40, axis=1)[:, None]
    main_p40 = np.argmax(np.maximum(R40, 0.0), axis=1)
    by_p = {}
    for p in par_s3:
        own = np.where(main_p40 == p)[0]
        ranked = own[np.argsort(-r1_40[own, p])[:12]] if len(own) >= 12 else np.argsort(-r1_40[:, p])[:12]
        by_p[p] = ranked.tolist()
    seen, pool_40 = set(), []
    for slot in range(12):
        for p in par_s3:
            c = by_p[p][slot]
            if c not in seen:
                seen.add(c)
                pool_40.append(c)

    res_s3 = {}
    print("\n=== Part B2a: ResNet-18 Branch Ladder (layer3 -> layer4.0 -> layer4.1) ===", flush=True)
    for frac in (0.25, 0.50, 0.75, 1.00):
        D = sorted(pool_40[:int(round(frac * len(pool_40)))])
        K = [i for i in range(512) if i not in set(D)]
        Z = S4.delete_layer40(A, D)
        res_Z, kl_Z = S4.eval_stage4(Z, cache["test"])
        dSKIP, _ = solve_credit_split_parents(R40, W40, D, k=8, split="l1", signed=False)

        g_live = np.ones(256, dtype=np.float64)
        g_child = np.ones(256, dtype=np.float64)
        for p in par_s3:
            eD = float(np.sum(R40[D, p] ** 2))
            eK = float(np.sum(R40[K, p] ** 2))
            eDown = float(np.sum((R41 @ SKIP[p]) ** 2) + np.sum((W_fc @ SKIP[p]) ** 2))
            g_child[p] = eK / max(eK + eD, 1e-12)
            g_live[p] = (eK + eDown) / max(eK + eD + eDown, 1e-12)

        def make_sk(gv, add_sk):
            m = copy.deepcopy(Z)
            sd, _ = S4.TB._bn_affine(m.layer4[0].downsample[1])
            new_sk = (gv[:, None] * SKIP) + add_sk
            delta_sk = new_sk - SKIP
            with torch.no_grad():
                m.layer4[0].downsample[0].weight[:, :, 0, 0] += torch.as_tensor(
                    delta_sk.T, dtype=m.layer4[0].downsample[0].weight.dtype
                ) / sd[:, None]
            return m

        rows = {"Z": {kk: round(vv, 5) for kk, vv in res_Z.items()}}
        for tag, gv in [("g_0.00", 0.0), ("g_0.25", 0.25), ("g_0.50", 0.50), ("g_0.75", 0.75), ("g_1.00", 1.0)]:
            g_arr = np.ones(256, dtype=np.float64)
            g_arr[par_s3] = gv
            r, _ = S4.eval_stage4(make_sk(g_arr, dSKIP), cache["test"], kl_Z=kl_Z)
            rows[tag] = {kk: round(vv, 5) for kk, vv in r.items()}
        for tag, g_arr in [("gamma_live_ratio", g_live), ("gamma_child_only", g_child)]:
            r, _ = S4.eval_stage4(make_sk(g_arr, dSKIP), cache["test"], kl_Z=kl_Z)
            rows[tag] = {kk: round(vv, 5) for kk, vv in r.items()}

        res_s3[f"del_{int(frac*100)}pct"] = dict(
            n_deleted=len(D),
            mean_gamma_live=round(float(g_live[par_s3].mean()), 4),
            mean_gamma_child=round(float(g_child[par_s3].mean()), 4),
            builds=rows,
        )
        print(
            f"  del={int(frac*100):3d}% (|D|={len(D):2d}, g_live={g_live[par_s3].mean():.3f}, "
            f"g_child={g_child[par_s3].mean():.3f}): Z={rows['Z']['kl']:.4f} | "
            f"g0={rows['g_0.00']['rec_all']*100:+5.1f}% g.5={rows['g_0.50']['rec_all']*100:+5.1f}% "
            f"g1={rows['g_1.00']['rec_all']*100:+5.1f}% glive={rows['gamma_live_ratio']['rec_all']*100:+5.1f}% "
            f"gch={rows['gamma_child_only']['rec_all']*100:+5.1f}%",
            flush=True,
        )

    # B2b: ResNet layer4.0 -> layer4.1 -> fc (top 16 layer4.0 parents, top 12 children each)
    L40_41 = np.maximum(R41 @ W40.T, 0.0) * np.linalg.norm(W41, axis=1)[:, None]
    p40_sc = np.sort(L40_41, axis=0)[-12:].sum(axis=0)
    par_40 = sorted(np.argsort(-p40_sc)[:16].tolist())
    main_p41 = np.argmax(np.maximum(R41 @ W40.T, 0.0), axis=1)
    by_p41 = {}
    for p in par_40:
        own = np.where(main_p41 == p)[0]
        ranked = own[np.argsort(-L40_41[own, p])[:12]] if len(own) >= 12 else np.argsort(-L40_41[:, p])[:12]
        by_p41[p] = ranked.tolist()
    seen41, pool_41 = set(), []
    for slot in range(12):
        for p in par_40:
            c = by_p41[p][slot]
            if c not in seen41:
                seen41.add(c)
                pool_41.append(c)

    W40_pos = np.maximum(W40, 0.0)
    w40_pos_n2 = np.maximum(np.sum(W40_pos ** 2, axis=1), 1e-8)
    pos_link_41 = np.maximum(R41 @ W40_pos.T, 0.0)  # (512 child_41, 512 par_40)

    res_40 = {}
    print("\n=== Part B2b: ResNet-18 Branch Ladder (layer4.0 -> layer4.1 -> fc) ===", flush=True)
    for frac in (0.25, 0.50, 0.75, 1.00):
        D = sorted(pool_41[:int(round(frac * len(pool_41)))])
        K = [i for i in range(512) if i not in set(D)]
        Z = S4.delete_layer41(A, D)
        res_Z, kl_Z = S4.eval_stage4(Z, cache["test"])
        # Scale-matched L1 credit-split (k=8) normalized by ||W40_pos[p]||^2 (matches s11/exp2)
        dW40 = np.zeros((512, 512), dtype=np.float64)
        for d_i in D:
            sc = pos_link_41[d_i]
            S = np.argsort(-sc)[:8]
            S = S[sc[S] > 0]
            if len(S) == 0:
                continue
            u = sc[S] / float(sc[S].sum())
            budget = 0.25 * float((sc[S] / w40_pos_n2[S]).max())
            dW40[S] += (u * budget)[:, None] * W41[d_i][None, :]
        g_live = np.ones(512, dtype=np.float64)
        g_child = np.ones(512, dtype=np.float64)
        for p in par_40:
            eD = float(np.sum((R41[D] @ W40[p]) ** 2))
            eK = float(np.sum((R41[K] @ W40[p]) ** 2))
            eDown = float(np.sum((W_fc @ W40[p]) ** 2))
            g_child[p] = eK / max(eK + eD, 1e-12)
            g_live[p] = (eK + eDown) / max(eK + eD + eDown, 1e-12)

        def make_40(gv, add_w40):
            m = copy.deepcopy(Z)
            s2, _ = S4.TB._bn_affine(m.layer4[0].bn2)
            with torch.no_grad():
                for p in par_40:
                    m.layer4[0].conv2.weight[:, p] *= float(gv[p])
                add_t = torch.as_tensor(add_w40.T, dtype=m.layer4[0].conv2.weight.dtype) / s2[:, None]
                m.layer4[0].conv2.weight[:, :, 1, 1] += add_t
            return m

        rows = {"Z": {kk: round(vv, 5) for kk, vv in res_Z.items()}}
        for tag, gv in [("g_0.00", 0.0), ("g_0.50", 0.50), ("g_1.00", 1.0)]:
            g_arr = np.ones(512, dtype=np.float64)
            g_arr[par_40] = gv
            r, _ = S4.eval_stage4(make_40(g_arr, dW40), cache["test"], kl_Z=kl_Z)
            rows[tag] = {kk: round(vv, 5) for kk, vv in r.items()}
        for tag, g_arr in [("gamma_live_ratio", g_live), ("gamma_child_only", g_child)]:
            r, _ = S4.eval_stage4(make_40(g_arr, dW40), cache["test"], kl_Z=kl_Z)
            rows[tag] = {kk: round(vv, 5) for kk, vv in r.items()}

        res_40[f"del_{int(frac*100)}pct"] = dict(
            n_deleted=len(D),
            mean_gamma_live=round(float(g_live[par_40].mean()), 4),
            mean_gamma_child=round(float(g_child[par_40].mean()), 4),
            builds=rows,
        )
        print(
            f"  del={int(frac*100):3d}% (|D|={len(D):3d}, g_live={g_live[par_40].mean():.3f}, "
            f"g_child={g_child[par_40].mean():.3f}): Z={rows['Z']['kl']:.4f} | "
            f"g0={rows['g_0.00']['rec_all']*100:+5.1f}% g.5={rows['g_0.50']['rec_all']*100:+5.1f}% "
            f"g1={rows['g_1.00']['rec_all']*100:+5.1f}% glive={rows['gamma_live_ratio']['rec_all']*100:+5.1f}% "
            f"gch={rows['gamma_child_only']['rec_all']*100:+5.1f}%",
            flush=True,
        )

    return dict(layer3_to_40=res_s3, layer40_to_41=res_40)


# ===========================================================================
# PART C: Grandchild (L+1) & Great-Grandchild (L+2+) Read Compensation
# ===========================================================================
def run_partC_clip(T, stream_info, test_data):
    parent_blk, child_blk = 8, 9
    s_pre = S12.precompute_clip_stream(T, test_data["X_img"], start_block=parent_blk)
    br = S12.make_branch_ladder_cuts_clip(T, child_blk, parent_blk, n_parents=24, children_per_parent=12)
    target_parents = br["target_parents"]

    D_mag, K_mag = S12.make_mag_cut_clip(T["blocks"][child_blk], 0.5)
    cuts_spec = [
        ("mag_50pct", D_mag, K_mag, [], []),
        ("branch_50pct", br["ladder"][0.50]["D"], br["ladder"][0.50]["K"], br["ladder"][0.50]["K_sib"], br["ladder"][0.50]["K_unrel"]),
        ("branch_100pct", br["ladder"][1.00]["D"], br["ladder"][1.00]["K"], br["ladder"][1.00]["K_sib"], br["ladder"][1.00]["K_unrel"]),
    ]

    rw8 = S12.clip_block_rw(T["blocks"][parent_blk])
    rw9 = S12.clip_block_rw(T["blocks"][child_blk])
    rw10 = S12.clip_block_rw(T["blocks"][child_blk + 1])
    rw11 = S12.clip_block_rw(T["blocks"][child_blk + 2])
    var_P = stream_info[parent_blk]["var_a"]
    var_9 = stream_info[child_blk]["var_a"]
    Sigma_9 = stream_info[child_blk]["Sigma_mlp_act"]

    out_c = {}
    print("\n=== Part C1: CLIP ViT Grandchild (blk 10) & Great-Grandchild (blk 11) Read Comp ===", flush=True)
    for cname, D, K, K_sib, K_unrel in cuts_spec:
        _, _, ref_acts = S12.eval_clip_multilevel(
            T, s_pre, parent_blk, test_data, child_blk, K, K_sib=K_sib, K_unrel=K_unrel
        )
        Z = S12.zero_clip_mlp(T, child_blk, D)
        res_Z, kl_Z, _ = S12.eval_clip_multilevel(
            Z, s_pre, parent_blk, test_data, child_blk, K, K_sib=K_sib, K_unrel=K_unrel, ref_acts=ref_acts
        )

        # Pure-weight prediction of missing D from K (for C_diff in pure-read coarsening)
        KK = Sigma_9[np.ix_(K, K)]
        tr_KK = float(np.trace(KK)) / max(len(K), 1)
        B_K = np.linalg.solve(KK + 0.15 * tr_KK * np.eye(len(K)), Sigma_9[np.ix_(K, D)])
        W_K, W_D = rw9["W"][K], rw9["W"][D]
        var_K, var_D = var_9[K], var_9[D]
        dW_K_pred = B_K @ W_D
        C_diff_missing_D = dW_K_pred.T @ (var_K[:, None] * W_K)

        # Parent deltas + gamma_live
        dW_blk, dW_P, W_P_orig, _, _ = E1.compute_multiparent_deltas(
            T, stream_info, child_blk, D, [parent_blk], k=8, use_pfire=True
        )
        g_live, _, _ = compute_clip_gamma_vectors(
            T, stream_info, parent_blk, child_blk, D, K, target_parents if "branch" in cname else list(range(3072))
        )

        # Also add parent contribution to predicting missing D when K_sib vanishes
        Sigma_10_new = stream_info[child_blk + 1]["Sigma_pre_mlp"] - (W_D.T * var_D[None, :]) @ W_D
        Sigma_11_new = stream_info[child_blk + 2]["Sigma_pre_mlp"] - (W_D.T * var_D[None, :]) @ W_D

        def apply_gc_ggc_rc(Wm, W_P_new, add_missing_D_to_Cdiff=True, ridge=0.05):
            # Parent write diff contribution at blk 10 and blk 11
            dW_P_eff = W_P_new - W_P_orig
            V_Wo = W_P_orig * var_P[:, None]
            V_Wn = W_P_new * var_P[:, None]
            C_diff_par = -(dW_P_eff.T @ V_Wn)
            C_nn_par_delta = V_Wo.T @ dW_P_eff + dW_P_eff.T @ V_Wn
            C_diff = (C_diff_missing_D if add_missing_D_to_Cdiff else 0.0) + C_diff_par

            dR10 = S12.mmse_stream_read_comp(rw10["R_eff"], C_diff, Sigma_10_new + C_nn_par_delta, ridge=ridge)
            dR11 = S12.mmse_stream_read_comp(rw11["R_eff"], C_diff, Sigma_11_new + C_nn_par_delta, ridge=ridge)
            S12.apply_clip_read_deltas(Wm["blocks"][child_blk + 1], np.arange(3072), dR10)
            S12.apply_clip_read_deltas(Wm["blocks"][child_blk + 2], np.arange(3072), dR11)
            return dR10, dR11

        # 1. gc_pure_read_coarsening (0.00% Layer-L drift!)
        Wm_pure_rc = copy.deepcopy(Z)
        dR10_p, dR11_p = apply_gc_ggc_rc(Wm_pure_rc, W_P_orig, add_missing_D_to_Cdiff=True)

        # 2. par_only
        Wm_par = E1.apply_parent_deltas(Z, dW_blk)

        # 3. gc_readcomp_on_parent (gamma=1 + dW_P + G/GG read comp)
        Wm_par_rc = E1.apply_parent_deltas(Z, dW_blk)
        apply_gc_ggc_rc(Wm_par_rc, W_P_orig + dW_P, add_missing_D_to_Cdiff=True)

        # 4. gc_readcomp_with_gamma (gamma_live + dW_P + K_sib tree-local read comp + G/GG read comp)
        W_P_g = (g_live[:, None] * W_P_orig) + dW_P
        Wm_full = copy.deepcopy(Z)
        Wm_full["blocks"][parent_blk]["pr_w"] = torch.as_tensor(W_P_g.T, dtype=torch.float32)
        R_K = rw9["R_eff"][K]
        L_KP = R_K @ W_P_orig.T
        K_sib_set = set(K_sib)
        sib_mask = np.array([k_idx in K_sib_set for k_idx in K], dtype=bool)
        dR_K = S12.tree_local_read_compensate(
            R_K, sib_mask, W_P_orig, W_P_g, L_KP, var_P, stream_info[child_blk]["s_rms"], top_m=16
        )
        S12.apply_clip_read_deltas(Wm_full["blocks"][child_blk], K, dR_K)
        apply_gc_ggc_rc(Wm_full, W_P_g, add_missing_D_to_Cdiff=True)

        # 5. Matched random-norm read-delta null on G and GG
        def rand_like(dR):
            rn = np.linalg.norm(dR, axis=1, keepdims=True)
            rd = rng.normal(size=dR.shape)
            rd -= rd.mean(axis=1, keepdims=True)
            rd /= np.maximum(np.linalg.norm(rd, axis=1, keepdims=True), 1e-12)
            return rd * rn

        Wm_rand = copy.deepcopy(Z)
        S12.apply_clip_read_deltas(Wm_rand["blocks"][child_blk + 1], np.arange(3072), rand_like(dR10_p))
        S12.apply_clip_read_deltas(Wm_rand["blocks"][child_blk + 2], np.arange(3072), rand_like(dR11_p))

        rows, kls = {}, {}
        for tag, bm in [
            ("Z", Z),
            ("gc_pure_read_coarsening", Wm_pure_rc),
            ("gc_readcomp_rand", Wm_rand),
            ("par_only", Wm_par),
            ("gc_readcomp_on_parent", Wm_par_rc),
            ("gc_readcomp_with_gamma", Wm_full),
        ]:
            r, kl, _ = S12.eval_clip_multilevel(
                bm, s_pre, parent_blk, test_data, child_blk, K, K_sib=K_sib, K_unrel=K_unrel, ref_acts=ref_acts
            )
            r["rec_all"] = 1.0 - r["kl"] / max(res_Z["kl"], 1e-12)
            rows[tag] = {kk: round(vv, 5) for kk, vv in r.items()}
            kls[tag] = kl

        boots = {
            "pure_rc_vs_rand": S4.paired_boot_diff(kls["gc_pure_read_coarsening"], kls["gc_readcomp_rand"], kl_Z),
            "full_vs_par_only": S4.paired_boot_diff(kls["gc_readcomp_with_gamma"], kls["par_only"], kl_Z),
        }
        out_c[cname] = dict(builds=rows, bootstrap=boots)

        print(f"  [{cname}] (|D|={len(D)})", flush=True)
        for tag, r in rows.items():
            print(
                f"    {tag:<24} KL={r['kl']:.4f} rec={r['rec_all']*100:+6.2f}% "
                f"| L_sib={r['kept_sib_post_drift']*100:5.2f}% L_unr={r['kept_unrel_post_drift']*100:5.2f}% "
                f"gc={r['gc_drift']*100:5.2f}% ggc={r['ggc_drift']*100:5.2f}%",
                flush=True,
            )
        print(f"    CI pure_rc vs rand: {boots['pure_rc_vs_rand']}", flush=True)
    return out_c


def run_partC_resnet(A, W, cache):
    R40 = W["R40_sum"].astype(np.float64)
    W40 = W["W40_sum"].astype(np.float64)
    SKIP = W["SKIP"].astype(np.float64)
    R41 = W["R41_sum"].astype(np.float64)
    W41 = W["W41_sum"].astype(np.float64)
    W_fc = A.fc.weight.detach().double().cpu().numpy()

    K_s3 = S12.arc_cosine_second_moment(np.eye(256), "relu")
    G40 = R40 @ K_s3 @ R40.T
    K40 = S12.arc_cosine_second_moment(G40, "relu")
    m1_40 = np.sqrt(np.maximum(np.diag(G40), 1e-12) / (2.0 * np.pi))
    Cov40 = 0.5 * ((K40 - np.outer(m1_40, m1_40)) + (K40 - np.outer(m1_40, m1_40)).T)
    m1_s3 = np.sqrt(1.0 / (2.0 * np.pi)) * np.ones(256)
    Cov_s3 = K_s3 - np.outer(m1_s3, m1_s3)

    # Pure-weight covariance entering fc (layer4.0 surviving + SKIP + layer4.1 writes)
    Sigma_40_pre_all = W40.T @ Cov40 @ W40 + SKIP.T @ Cov_s3 @ SKIP
    K41 = S12.arc_cosine_second_moment(R41 @ (0.5 * Sigma_40_pre_all) @ R41.T, "relu")
    m1_41 = np.sqrt(np.maximum(np.diag(R41 @ (0.5 * Sigma_40_pre_all) @ R41.T), 1e-12) / (2.0 * np.pi))
    Cov41 = 0.5 * ((K41 - np.outer(m1_41, m1_41)) + (K41 - np.outer(m1_41, m1_41)).T)
    Cov_41_write = W41.T @ Cov41 @ W41

    cuts = S4.get_cuts()
    # Also build branch_100pct on top 8 s3 parents (same as Part B2a)
    tp = json.load(open(os.path.join(S12.CLEAN, "neurons/out/s9/true_parents.json")))
    par_s3 = [r["s3_ch"] for r in tp["s3_top15"][:8]]
    r1_40 = np.maximum(R40, 0.0) * np.linalg.norm(W40, axis=1)[:, None]
    main_p40 = np.argmax(np.maximum(R40, 0.0), axis=1)
    by_p = {
        p: (np.where(main_p40 == p)[0][np.argsort(-r1_40[np.where(main_p40 == p)[0], p])[:12]]
            if len(np.where(main_p40 == p)[0]) >= 12 else np.argsort(-r1_40[:, p])[:12]).tolist()
        for p in par_s3
    }
    D_br100 = sorted({c for p in par_s3 for c in by_p[p]})
    K_br100 = [i for i in range(512) if i not in set(D_br100)]

    s1_41, _ = S4.TB._bn_affine(A.layer4[1].bn1)
    s1_41_np = s1_41.detach().double().cpu().numpy()

    out_r = {}
    print("\n=== Part C2: ResNet-18 Linear Head (fc) & Grandchild (layer4.1) Read Comp ===", flush=True)
    for cname, D, K in [("w50p_40", cuts["w50p_40"]["D"], cuts["w50p_40"]["K"]), ("branch_100pct", D_br100, K_br100)]:
        Z = S4.delete_layer40(A, D)
        res_Z, kl_Z = S4.eval_stage4(Z, cache["test"])

        KK = Cov40[np.ix_(K, K)]
        tr_KK = float(np.trace(KK)) / max(len(K), 1)
        B_K = np.linalg.solve(KK + 0.25 * tr_KK * np.eye(len(K)), Cov40[np.ix_(K, D)])
        dW_K_pred = B_K @ W40[D]
        C_diff_D = 0.5 * (dW_K_pred.T @ KK @ W40[K])
        C_nn_41 = 0.5 * (W40[K].T @ KK @ W40[K] + SKIP.T @ Cov_s3 @ SKIP)
        # Linear fc head sits after s4b0+layer4.1 residual stream (with no post-ReLU and no 3x3 taps)
        C_nn_fc = C_nn_41 + Cov_41_write
        C_diff_fc = 0.5 * (dW_K_pred.T @ KK @ W40[K])  # skip connection carries 0.5*s4b0 straight to avgpool->fc

        dSKIP, _ = solve_credit_split_parents(R40, W40, D, k=8, split="l1", signed=False)

        def apply_fc_rc(bm, C_diff, C_nn, ridge=1.0):
            tr = max(float(np.trace(C_nn)) / 512.0, 1e-12)
            dM = np.linalg.solve((C_nn + ridge * tr * np.eye(512)).T, C_diff.T).T
            dW_fc = W_fc @ dM
            dW_fc -= dW_fc.mean(axis=1, keepdims=True)
            with torch.no_grad():
                bm.fc.weight += torch.as_tensor(dW_fc, dtype=bm.fc.weight.dtype)
            return dW_fc

        def apply_r41_rc_diag(bm, C_diff, C_nn, ridge=2.0):
            tr = max(float(np.trace(C_nn)) / 512.0, 1e-12)
            dM = np.linalg.solve((C_nn + ridge * tr * np.eye(512)).T, C_diff.T).T
            dR41 = R41 @ dM
            dR41 -= dR41.mean(axis=1, keepdims=True)
            with torch.no_grad():
                add = torch.as_tensor(dR41 / s1_41_np[:, None], dtype=bm.layer4[1].conv1.weight.dtype)
                bm.layer4[1].conv1.weight += add[:, :, None, None] / 9.0
            return dR41

        # 1. fc_pure_read_coarsening (linear head only, 0% layer4.0 & 0% layer4.1 drift!)
        m_fc_rc = copy.deepcopy(Z)
        dW_fc_p = apply_fc_rc(m_fc_rc, C_diff_fc, C_nn_fc, ridge=1.0)

        # 2. par_only (skip edit on layer4.0)
        m_par = S4.add_skip_delta(copy.deepcopy(Z), dSKIP)

        # 3. par_plus_fc_rc
        m_par_fc = S4.add_skip_delta(copy.deepcopy(Z), dSKIP)
        SKIP_new = SKIP + dSKIP
        C_diff_fc_par = C_diff_fc - 0.5 * (dSKIP.T @ Cov_s3 @ SKIP_new)
        C_nn_fc_par = C_nn_fc + 0.5 * (SKIP.T @ Cov_s3 @ dSKIP + dSKIP.T @ Cov_s3 @ SKIP_new)
        apply_fc_rc(m_par_fc, C_diff_fc_par, C_nn_fc_par, ridge=1.0)

        # 4. Random null matching dW_fc_p
        rn = np.linalg.norm(dW_fc_p, axis=1, keepdims=True)
        rd = rng.normal(size=dW_fc_p.shape)
        rd -= rd.mean(axis=1, keepdims=True)
        rd /= np.maximum(np.linalg.norm(rd, axis=1, keepdims=True), 1e-12)
        m_fc_rand = copy.deepcopy(Z)
        with torch.no_grad():
            m_fc_rand.fc.weight += torch.as_tensor(rd * rn, dtype=m_fc_rand.fc.weight.dtype)

        # 5. Diagnostic high-ridge zero-mean layer4.1 conv1 read comp (shows ReLU+uncentered trap)
        m_r41_diag = copy.deepcopy(Z)
        apply_r41_rc_diag(m_r41_diag, C_diff_D, C_nn_41, ridge=5.0)

        xt = cache["test"]["s3"][:200].float()
        a41_ref = F.relu(A.layer4[1].bn1(A.layer4[1].conv1(A.layer4[0](xt))))
        a41_rms = float(a41_ref.pow(2).mean().sqrt())

        rows, kls = {}, {}
        for tag, bm in [
            ("Z", Z),
            ("fc_pure_read_coarsening", m_fc_rc),
            ("fc_readcomp_rand", m_fc_rand),
            ("par_only", m_par),
            ("par_plus_fc_rc", m_par_fc),
            ("l41_conv1_rc_diag", m_r41_diag),
        ]:
            r, kl = S4.eval_stage4(bm, cache["test"], kl_Z=kl_Z)
            a41_m = F.relu(bm.layer4[1].bn1(bm.layer4[1].conv1(bm.layer4[0](xt))))
            r["gc_l41_drift"] = float((a41_m - a41_ref).pow(2).mean().sqrt()) / a41_rms
            rows[tag] = {kk: round(vv, 5) for kk, vv in r.items()}
            kls[tag] = kl

        boots = {
            "fc_rc_vs_rand": S4.paired_boot_diff(kls["fc_pure_read_coarsening"], kls["fc_readcomp_rand"], kl_Z),
            "par_fc_rc_vs_par_only": S4.paired_boot_diff(kls["par_plus_fc_rc"], kls["par_only"], kl_Z),
        }
        out_r[cname] = dict(n_deleted=len(D), builds=rows, bootstrap=boots)
        print(f"  [{cname}] (|D|={len(D)})", flush=True)
        for tag, r in rows.items():
            print(
                f"    {tag:<24} KL={r['kl']:.4f} rec={r.get('rec_all', 0)*100:+6.2f}% "
                f"top1={r['top1']:.3f} | gc_l41_drift={r['gc_l41_drift']*100:5.2f}%",
                flush=True,
            )
    return out_r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resnet-only", action="store_true")
    args = ap.parse_args()

    out_path = os.path.join(S12.OUT_DIR, "exp2_parent_gradient_and_grandchildren.json")
    A = S4.load_A()
    W = S4.extract_stage4_weights(A)
    cache = S4.load_or_build_cache()

    m_id = S4.delete_layer40(A, [])
    _, kl_r_id = S4.eval_stage4(m_id, cache["test"])
    assert float(kl_r_id.max()) < 1e-4, f"ResNet identity failed: {kl_r_id.max()}"

    if args.resnet_only:
        out = json.load(open(out_path))
        partB_res = run_partB_resnet(A, W, cache)
        partC_res = run_partC_resnet(A, W, cache)
        out["partB_parent_gamma_ladder"]["resnet_ladders"] = partB_res
        out["partC_grandchild_read_comp"]["resnet_stage4"] = partC_res
        json.dump(out, open(out_path, "w"), indent=1)
        print(f"\nPatched {out_path} (--resnet-only)", flush=True)
        return

    T = board.clip_teacher()
    stream_info = S12.clip_pure_weight_stream_cov(T)
    test_clip = S12.load_clip_data("test", n_photos=300)

    s0_test = S12.precompute_clip_stream(T, test_clip["X_img"], start_block=0)
    _, K_all = S12.make_mag_cut_clip(T["blocks"][9], del_frac=0.0)
    _, kl_c_id, _ = S12.eval_clip_multilevel(T, s0_test, 0, test_clip, 9, K_all)
    assert float(kl_c_id.max()) < 1e-3, f"CLIP identity failed: {kl_c_id.max()}"

    # Part A
    partA = dict(
        clip_block8_parents=audit_clip_listeners(T, stream_info, parent_block=8),
        clip_block6_parents=audit_clip_listeners(T, stream_info, parent_block=6),
        resnet=audit_resnet_listeners(A, W),
    )
    print("\n=== Part A: Pure-Weight Listener Audit ===", flush=True)
    print("  CLIP blk8 (pfire-weighted):", partA["clip_block8_parents"]["pfire_weighted_shares"], flush=True)
    print("  CLIP blk6 (pfire-weighted):", partA["clip_block6_parents"]["pfire_weighted_shares"], flush=True)
    print("  ResNet:", partA["resnet"], flush=True)

    # Part B
    partB = dict(
        clip_block8_ladder=run_partB_clip(T, stream_info, test_clip),
        resnet_ladders=run_partB_resnet(A, W, cache),
    )

    # Part C
    partC = dict(
        clip_block9=run_partC_clip(T, stream_info, test_clip),
        resnet_stage4=run_partC_resnet(A, W, cache),
    )

    out = dict(
        checks=dict(
            clip_identity_max_kl=round(float(kl_c_id.max()), 7),
            resnet_identity_max_kl=round(float(kl_r_id.max()), 7),
        ),
        partA_listener_audit=partA,
        partB_parent_gamma_ladder=partB,
        partC_grandchild_read_comp=partC,
    )
    json.dump(out, open(out_path, "w"), indent=1)
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()

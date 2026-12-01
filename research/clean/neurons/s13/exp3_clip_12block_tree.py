"""Experiment 3 (Session 13): Multi-Layer Neuron-Tree Diagnosis & Fixing the 12-Block CLIP Collapse.

Closes Blocker #3 from first principles:
  1. Part A — First-Principles Collapse Diagnostic (n=100 held):
     - Single-block 50% mag cuts (b=0..11) and cumulative backward cuts (11 -> 0..11) on Z and unbiased_sib.
     - Tracks KL, top-1, teacher agreement, per-block stream RMS, and stream mean L2 shift vs teacher.
  2. Part B — Pure-Weight Global Neuron-Tree 50% Cut (`tree_50pct`) vs Blind Uniform `mag_50pct`:
     - Ranks all 36,864 MLP neurons (12 x 3072) globally by pure-weight `reach * downstream_read`
       across all downstream MLPs, Attention Q/K/V, and output projection, then cuts the weakest 50%.
  3. Part C — Multi-Layer Global-Graph Calculation (n=300 test) on:
     - `blocks_7_to_11` (mag_50pct)
     - `all_12_blocks_mag50` (uniform 50%/block)
     - `all_12_blocks_tree50` (global 50% tree cut)
     Cleanly ablates unbiased siblings, exact propagated GELU mean restoration, surviving-parent global
     bubbling, pure-weight write-RMS preservation, downstream read comp, and same-form random null.

Outputs: research/clean/neurons/out/s13/exp3_clip_12block_tree.json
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s13_common as S13  # noqa: E402
import vitgen  # noqa: E402

torch.set_grad_enabled(False)
rng = np.random.default_rng(1303)


# ===========================================================================
# Stream RMS & Mean-Vector Tracker
# ===========================================================================
@torch.no_grad()
def measure_stream_stats(W_mod, X_img, n=50):
    """Measure per-block pre-MLP stream RMS and mean vectors (12, 768) on `n` photos."""
    Wd = S13._to_dtype(W_mod, S13.DEV, torch.float32)
    x = vitgen.embed(Wd, X_img[:n].to(S13.DEV).float())
    rms_list, mu_list = [], []
    for B in Wd["blocks"]:
        if B["q_w"].shape[0]:
            x = x + vitgen.attn(vitgen.norm(x, B["ln1"]), B)
        xc = x - x.mean(dim=-1, keepdim=True)
        rms_list.append(float(xc.pow(2).mean().sqrt()))
        mu_list.append(x.mean(dim=(0, 1)).cpu().numpy().astype(np.float64))
        if B["fc_w"].shape[0]:
            x = x + F.linear(F.gelu(F.linear(vitgen.norm(x, B["ln2"]), B["fc_w"], B["fc_b"])), B["pr_w"], B["pr_b"])
    # Final post-block-11 stream
    xc_f = x - x.mean(dim=-1, keepdim=True)
    final_rms = float(xc_f.pow(2).mean().sqrt())
    final_mu = x.mean(dim=(0, 1)).cpu().numpy().astype(np.float64)
    return rms_list, mu_list, final_rms, final_mu


# ===========================================================================
# Pure-Weight Global Neuron-Tree Importance Ranking (Part B)
# ===========================================================================
def compute_global_tree_cuts(T, stream_mc, del_frac=0.50, min_keep_per_blk=64):
    """Rank all 36,864 MLP neurons globally by pure-weight `reach * downstream_read`."""
    n_blk = len(T["blocks"])
    rw_all = [S13.clip_block_rw(T["blocks"][b]) for b in range(n_blk)]

    # Precompute centered downstream read matrices for MLPs, Attn Q/K/V, and output proj
    R_attn_list = []
    for b in range(n_blk):
        B = T["blocks"][b]
        g1 = B["ln1"]["g"].detach().double().cpu().numpy()
        rms1 = max(stream_mc[b]["rms1"], 1e-6)
        mats = []
        for k_att in ("q_w", "k_w", "v_w"):
            Ra = B[k_att].detach().double().cpu().numpy() * g1[None, :]
            Ra = (Ra - Ra.mean(axis=1, keepdims=True)) / rms1
            mats.append(Ra)
        R_attn_list.append(np.vstack(mats))

    g_post = T["ln_post"]["g"].detach().double().cpu().numpy()
    proj = T["proj"].detach().double().cpu().numpy()  # (768, 512)
    R_proj = proj.T * g_post[None, :]
    s_final = max(stream_mc[-1]["s_rms"], 1e-6)
    R_proj = (R_proj - R_proj.mean(axis=1, keepdims=True)) / s_final

    # Compute exact global importance score per neuron (b, i)
    imp_list = []
    for b in range(n_blk):
        W_b = rw_all[b]["W"]  # (3072, 768)
        sd_a = np.sqrt(np.maximum(stream_mc[b]["var_a_gelu"], 1e-12))
        reach = sd_a * np.linalg.norm(W_b, axis=1)

        E_down = np.sum((W_b @ R_proj.T) ** 2, axis=1)
        for ell in range(b + 1, n_blk):
            R_mlp_l = rw_all[ell]["R_eff"] / max(stream_mc[ell]["s_rms"], 1e-6)
            E_down += np.sum((W_b @ R_mlp_l.T) ** 2, axis=1)
            E_down += np.sum((W_b @ R_attn_list[ell].T) ** 2, axis=1)
        imp_b = reach * np.sqrt(np.maximum(E_down, 1e-12))
        for i in range(len(imp_b)):
            imp_list.append((float(imp_b[i]), b, i))

    imp_list.sort(key=lambda x: x[0])
    total_neurons = len(imp_list)
    target_del = int(round(del_frac * total_neurons))

    kept_counts = [rw_all[b]["W"].shape[0] for b in range(n_blk)]
    del_sets = [set() for _ in range(n_blk)]
    for _, b, i in imp_list:
        if sum(len(s) for s in del_sets) >= target_del:
            break
        if kept_counts[b] - 1 >= min_keep_per_blk:
            del_sets[b].add(i)
            kept_counts[b] -= 1

    cuts_tree = {}
    per_blk_del_frac = {}
    for b in range(n_blk):
        m = rw_all[b]["W"].shape[0]
        D_b = sorted(del_sets[b])
        K_b = [i for i in range(m) if i not in del_sets[b]]
        cuts_tree[b] = (D_b, K_b)
        per_blk_del_frac[str(b)] = round(len(D_b) / m, 4)

    return cuts_tree, per_blk_del_frac


# ===========================================================================
# Multi-Layer Builder (Global Graph + Mean + RMS Preserve + Read Comp)
# ===========================================================================
def solve_surviving_upstream_L1(T, stream_mc, target_blk, D_b, surv_blocks, cuts, W_cur, k=8):
    """Positive L1 credit-split ONLY onto surviving neurons K_ell in upstream blocks."""
    rw_t = S13.clip_block_rw(T["blocks"][target_blk])
    R_D = rw_t["R_eff"][D_b]
    s_rms = stream_mc[target_blk]["s_rms"]
    stein_D = stream_mc[target_blk]["stein_gelu"][D_b]

    writers = []
    for ell in surv_blocks:
        K_ell = cuts[ell][1] if ell in cuts else list(range(W_cur[ell].shape[0]))
        if len(K_ell) == 0:
            continue
        writers.append(dict(
            blk=ell, K_idx=np.asarray(K_ell, dtype=np.int64),
            W=W_cur[ell][K_ell],
            var=stream_mc[ell]["var_a_gelu"][K_ell],
            m1=stream_mc[ell]["m1_gelu"][K_ell],
        ))

    if len(writers) == 0 or len(D_b) == 0:
        return writers, np.zeros((len(D_b), 0), dtype=np.float64), np.zeros(0, dtype=np.float64)

    W_P = np.vstack([w["W"] for w in writers])
    var_P = np.concatenate([w["var"] for w in writers])
    m1_P = np.concatenate([w["m1"] for w in writers])
    sigma_P = np.sqrt(np.maximum(var_P, 1e-12))

    L_DP = R_D @ W_P.T
    scores = np.maximum(L_DP, 0.0) * sigma_P[None, :]
    beta_P = np.zeros((len(D_b), W_P.shape[0]), dtype=np.float64)

    for j in range(len(D_b)):
        sc = scores[j]
        S = np.argsort(-sc)[:k] if k < len(sc) else np.arange(len(sc))
        S = S[sc[S] > 0]
        if len(S) == 0:
            continue
        w_s = sc[S]
        denom = float(w_s.sum())
        if denom < 1e-12:
            continue
        u = w_s / denom
        budget_z = (float(stein_D[j]) / s_rms) * float(w_s.max())
        beta_P[j, S] = u * budget_z / sigma_P[S]

    return writers, beta_P, m1_P


def build_multilayer_clip(T, stream_mc, cuts, mode="sib_unbiased", lookback=3, rms_cap=1.35):
    """Build multi-layer CLIP model given per-block cuts dict {blk: (D_b, K_b)}."""
    Wm = copy.deepcopy(T)
    n_blk = len(T["blocks"])
    pruned_blocks = sorted(cuts.keys())
    for b in pruned_blocks:
        Db, _ = cuts[b]
        if len(Db) == 0:
            continue
        idx = torch.as_tensor(Db, dtype=torch.long)
        Wm["blocks"][b]["fc_w"][idx] = 0.0
        Wm["blocks"][b]["fc_b"][idx] = 0.0
        Wm["blocks"][b]["pr_w"][:, idx] = 0.0

    if mode == "Z_multi":
        return Wm

    W_orig = [S13.clip_block_rw(T["blocks"][b])["W"].copy() for b in range(n_blk)]
    W_cur = [w.copy() for w in W_orig]
    dW_bubbled_total = [np.zeros_like(W_orig[b]) for b in range(n_blk)]

    use_parents = mode in (
        "global_tree_recent_bubbling",
        "global_tree_plus_gelu_mean",
        "global_tree_plus_rms_preserve",
        "global_tree_plus_mean_and_rms",
        "global_tree_plus_rc",
    )
    use_mean = mode in ("sib_plus_gelu_mean", "global_tree_plus_gelu_mean", "global_tree_plus_mean_and_rms", "global_tree_plus_rc")
    use_rms = mode in ("global_tree_plus_rms_preserve", "global_tree_plus_mean_and_rms", "global_tree_plus_rc")
    use_rc = mode == "global_tree_plus_rc"

    B_K_saved = {}
    for b in sorted(pruned_blocks, reverse=True):
        Db, Kb = cuts[b]
        if len(Db) == 0 or len(Kb) == 0:
            continue
        Cov_unb = stream_mc[b]["Sigma_mlp_act_unbiased"]
        B_K, r2 = S13.solve_sibling_and_r2(Cov_unb, Db, Kb, ridge=0.15)
        B_K_saved[b] = B_K
        W_Db = W_cur[b][Db]

        if mode == "random_null":
            perm_D = rng.choice(W_cur[b].shape[0], len(Db), replace=False)
            dW_K = B_K @ W_cur[b][perm_D]
            Wm["blocks"][b]["pr_w"][:, torch.as_tensor(Kb, dtype=torch.long)] += torch.as_tensor(dW_K.T, dtype=torch.float32)
            continue

        dW_K = B_K @ W_Db
        beta_P = np.zeros((len(Db), 0))
        m1_P = np.zeros(0)

        if use_parents and b > 0:
            surv_blks = list(range(max(0, b - lookback), b))
            writers, beta_P, m1_P = solve_surviving_upstream_L1(T, stream_mc, b, Db, surv_blks, cuts, W_cur, k=8)
            if beta_P.shape[1] > 0:
                beta_eff = beta_P * (1.0 - r2)[:, None]
                dW_P = beta_eff.T @ W_Db
                off = 0
                for w in writers:
                    nw = len(w["K_idx"])
                    sub = dW_P[off:off + nw]
                    off += nw
                    if float(np.abs(sub).max()) == 0.0:
                        continue
                    ell = w["blk"]
                    W_cur[ell][w["K_idx"]] += sub
                    dW_bubbled_total[ell][w["K_idx"]] += sub
                    Wm["blocks"][ell]["pr_w"][:, torch.as_tensor(w["K_idx"], dtype=torch.long)] += torch.as_tensor(
                        sub.T, dtype=torch.float32
                    )
            else:
                beta_eff = beta_P
        else:
            beta_eff = beta_P

        W_cur[b][Kb] += dW_K
        Wm["blocks"][b]["pr_w"][:, torch.as_tensor(Kb, dtype=torch.long)] += torch.as_tensor(dW_K.T, dtype=torch.float32)

        # Pure-weight write-RMS preservation for block b (matches unbiased Cov_unb write trace)
        if use_rms:
            tr_orig = max(float(np.sum((Cov_unb @ W_orig[b]) * W_orig[b])), 1e-12)
            W_K_new = W_cur[b][Kb]
            tr_reb = max(float(np.sum((Cov_unb[np.ix_(Kb, Kb)] @ W_K_new) * W_K_new)), 1e-12)
            gain = min(max(math.sqrt(tr_orig / tr_reb), 1.0), rms_cap)
            if gain > 1.0:
                Wm["blocks"][b]["pr_w"][:, torch.as_tensor(Kb, dtype=torch.long)] *= gain
                W_cur[b][Kb] *= gain

        if use_mean:
            m1_g = stream_mc[b]["m1_gelu"]
            d_mu_D = m1_g[Db] - (B_K.T @ m1_g[Kb])
            if beta_eff.shape[1] > 0:
                d_mu_D = d_mu_D - (beta_eff @ m1_P)
            d_bias = d_mu_D @ W_Db
            Wm["blocks"][b]["pr_b"] += torch.as_tensor(d_bias, dtype=torch.float32)

    if use_rc and len(pruned_blocks) > 0:
        min_b = min(pruned_blocks)
        for b in range(max(1, min_b), n_blk):
            if (b - 1) not in cuts:
                continue
            Dp, Kp = cuts[b - 1]
            if len(Dp) == 0 or len(Kp) == 0:
                continue
            Cov_p = stream_mc[b - 1]["Sigma_mlp_act_unbiased"]
            B_Kp = B_K_saved[b - 1]
            Cov_K_err = Cov_p[np.ix_(Kp, Dp)] - Cov_p[np.ix_(Kp, Kp)] @ B_Kp
            C_diff = W_orig[b - 1][Dp].T @ (Cov_K_err.T @ W_cur[b - 1][Kp])
            C_nn = stream_mc[b]["Sigma_pre_mlp"].copy()
            rw_b = S13.clip_block_rw(T["blocks"][b])
            idx_live = np.asarray(cuts[b][1] if b in cuts else np.arange(rw_b["R_eff"].shape[0]), dtype=np.int64)
            if len(idx_live) > 0:
                dR = S13.mmse_stream_read_comp(rw_b["R_eff"][idx_live], C_diff, C_nn, ridge=0.15)
                S13.apply_clip_read_deltas(Wm["blocks"][b], idx_live, dR)

    return Wm


# ===========================================================================
# Main Experiment
# ===========================================================================
def main():
    t0 = time.time()
    T = S13.load_clip_teacher()
    stream_mc = S13.clip_mean_cov_stream_prop(T)
    n_blk = len(T["blocks"])

    held_clip = S13.load_clip_data("held", n_photos=100)
    test_clip = S13.load_clip_data("test", n_photos=300)
    s0_held = S13.precompute_clip_stream(T, held_clip["X_img"], start_block=0)
    s0_test = S13.precompute_clip_stream(T, test_clip["X_img"], start_block=0)

    ev_held_0 = S13.FastClipEvaluatorFull(T, s0_held, start_block=0, ref_data=held_clip, block_idx=None)
    ev_test_0 = S13.FastClipEvaluatorFull(T, s0_test, start_block=0, ref_data=test_clip, block_idx=None)
    assert ev_test_0.identity_max_kl < 1e-4, f"Identity failed: {ev_test_0.identity_max_kl}"
    print(f"CLIP start=0 ready on DEV={S13.DEV} (id_max_kl={ev_test_0.identity_max_kl:.2e})", flush=True)

    # Teacher stream stats on 50 held photos
    rms_T, mu_T, final_rms_T, final_mu_T = measure_stream_stats(T, held_clip["X_img"], n=50)
    norm_mu_T = max(float(np.linalg.norm(final_mu_T)), 1e-12)

    # -----------------------------------------------------------------------
    # Part A: Collapse Diagnostic on Held (n=100)
    # -----------------------------------------------------------------------
    mag50_cuts = {b: S13.make_mag_cut_clip(T["blocks"][b], del_frac=0.50) for b in range(n_blk)}

    print("\n=== Part A1: Single-Block 50% Mag Cuts (b=0..11, n=100 held) ===", flush=True)
    single_blk_diag = {}
    for b in range(n_blk):
        sub_cut = {b: mag50_cuts[b]}
        Zm = build_multilayer_clip(T, stream_mc, sub_cut, mode="Z_multi")
        Sm = build_multilayer_clip(T, stream_mc, sub_cut, mode="sib_fold_unbiased")
        rZ, _ = ev_held_0.eval_model(Zm)
        rS, _ = ev_held_0.eval_model(Sm)
        _, _, f_rms_Z, f_mu_Z = measure_stream_stats(Zm, held_clip["X_img"], n=50)
        _, _, f_rms_S, f_mu_S = measure_stream_stats(Sm, held_clip["X_img"], n=50)
        rec = 1.0 - rS["kl"] / max(rZ["kl"], 1e-12)
        single_blk_diag[str(b)] = dict(
            Z_kl=round(rZ["kl"], 5), Z_top1=round(rZ["top1"], 4),
            sib_kl=round(rS["kl"], 5), sib_rec=round(rec, 4), sib_top1=round(rS["top1"], 4),
            Z_final_rms=round(f_rms_Z, 4), sib_final_rms=round(f_rms_S, 4),
            Z_mu_shift=round(float(np.linalg.norm(f_mu_Z - final_mu_T)) / norm_mu_T, 4),
        )
        print(f"  blk {b:2d}: Z_kl={rZ['kl']:.4f} top1={rZ['top1']*100:5.1f}% | sib rec={rec*100:+5.1f}% top1={rS['top1']*100:5.1f}% | fRMS={f_rms_S:.3f} (T={final_rms_T:.3f})", flush=True)

    print("\n=== Part A2: Cumulative Backward 50% Cuts (11 -> 0..11, n=100 held) ===", flush=True)
    cum_blk_diag = {}
    for start_b in range(n_blk - 1, -1, -1):
        sub_cut = {b: mag50_cuts[b] for b in range(start_b, n_blk)}
        Zm = build_multilayer_clip(T, stream_mc, sub_cut, mode="Z_multi")
        Sm = build_multilayer_clip(T, stream_mc, sub_cut, mode="sib_fold_unbiased")
        rZ, _ = ev_held_0.eval_model(Zm)
        rS, _ = ev_held_0.eval_model(Sm)
        _, _, f_rms_Z, f_mu_Z = measure_stream_stats(Zm, held_clip["X_img"], n=50)
        _, _, f_rms_S, f_mu_S = measure_stream_stats(Sm, held_clip["X_img"], n=50)
        rec = 1.0 - rS["kl"] / max(rZ["kl"], 1e-12)
        cum_blk_diag[f"{start_b}_to_11"] = dict(
            Z_kl=round(rZ["kl"], 5), Z_top1=round(rZ["top1"], 4),
            sib_kl=round(rS["kl"], 5), sib_rec=round(rec, 4), sib_top1=round(rS["top1"], 4),
            Z_final_rms=round(f_rms_Z, 4), sib_final_rms=round(f_rms_S, 4),
            Z_mu_shift=round(float(np.linalg.norm(f_mu_Z - final_mu_T)) / norm_mu_T, 4),
            sib_mu_shift=round(float(np.linalg.norm(f_mu_S - final_mu_T)) / norm_mu_T, 4),
        )
        print(f"  {start_b:2d}..11: Z_kl={rZ['kl']:.4f} top1={rZ['top1']*100:5.1f}% | sib_kl={rS['kl']:.4f} rec={rec*100:+5.1f}% top1={rS['top1']*100:5.1f}% | fRMS={f_rms_S:.3f} muShift={cum_blk_diag[f'{start_b}_to_11']['sib_mu_shift']:.3f}", flush=True)

    # -----------------------------------------------------------------------
    # Part B: Pure-Weight Global Neuron-Tree 50% Cut (tree_50pct)
    # -----------------------------------------------------------------------
    tree50_cuts, tree_del_fracs = compute_global_tree_cuts(T, stream_mc, del_frac=0.50, min_keep_per_blk=64)
    print("\n=== Part B: Global Neuron-Tree 50% Cut Profile (per-block deleted fraction) ===", flush=True)
    print("  " + ", ".join(f"b{b}:{tree_del_fracs[str(b)]*100:.0f}%" for b in range(n_blk)), flush=True)

    # -----------------------------------------------------------------------
    # Part C: Full Test Evaluation (n=300)
    # -----------------------------------------------------------------------
    regimes = [
        ("blocks_7_to_11_mag50", {b: mag50_cuts[b] for b in range(7, 12)}),
        ("all_12_blocks_mag50", mag50_cuts),
        ("all_12_blocks_tree50", tree50_cuts),
    ]
    modes = [
        "Z_multi",
        "sib_fold_unbiased",
        "sib_plus_gelu_mean",
        "global_tree_recent_bubbling",
        "global_tree_plus_gelu_mean",
        "global_tree_plus_rms_preserve",
        "global_tree_plus_mean_and_rms",
        "global_tree_plus_rc",
        "random_null",
    ]

    partC_out = {}
    print("\n=== Part C: Multi-Layer Global-Graph Calculation (Test n=300) ===", flush=True)
    for rname, cuts_r in regimes:
        Zm = build_multilayer_clip(T, stream_mc, cuts_r, mode="Z_multi")
        res_Z, kl_Z = ev_test_0.eval_model(Zm)
        builds, kls, rms_track, mu_shift_track = {}, {}, {}, {}

        for mname in modes:
            bm = Zm if mname == "Z_multi" else build_multilayer_clip(T, stream_mc, cuts_r, mode=mname)
            r, kl = ev_test_0.eval_model(bm)
            r["rec_all"] = 1.0 - r["kl"] / max(res_Z["kl"], 1e-12)
            builds[mname] = {kk: round(vv, 5) for kk, vv in r.items()}
            kls[mname] = kl

            if mname in ("Z_multi", "sib_fold_unbiased", "global_tree_recent_bubbling",
                         "global_tree_plus_rms_preserve", "global_tree_plus_mean_and_rms"):
                rms_b, _, f_rms_b, f_mu_b = measure_stream_stats(bm, held_clip["X_img"], n=50)
                rms_track[mname] = [round(x, 3) for x in rms_b] + [round(f_rms_b, 3)]
                mu_shift_track[mname] = round(float(np.linalg.norm(f_mu_b - final_mu_T)) / norm_mu_T, 4)

        boots = {
            "sib_vs_rand": S13.paired_boot_diff(kls["sib_fold_unbiased"], kls["random_null"], kl_Z),
            "tree_vs_rand": S13.paired_boot_diff(kls["global_tree_recent_bubbling"], kls["random_null"], kl_Z),
            "tree_vs_sib": S13.paired_boot_diff(kls["global_tree_recent_bubbling"], kls["sib_fold_unbiased"], kl_Z),
            "rms_vs_tree": S13.paired_boot_diff(kls["global_tree_plus_rms_preserve"], kls["global_tree_recent_bubbling"], kl_Z),
            "meanrms_vs_tree": S13.paired_boot_diff(kls["global_tree_plus_mean_and_rms"], kls["global_tree_recent_bubbling"], kl_Z),
        }
        partC_out[rname] = dict(
            rms_teacher_held50=[round(x, 3) for x in rms_T] + [round(final_rms_T, 3)],
            rms_by_build_held50=rms_track,
            final_mu_shift_by_build=mu_shift_track,
            builds=builds,
            bootstrap=boots,
        )
        print(f"  [{rname}]", flush=True)
        for mname in modes:
            r = builds[mname]
            print(f"    {mname:<30} KL={r['kl']:.4f} rec={r['rec_all']*100:+6.2f}% top1={r['top1']*100:5.1f}% agree={r['agree']*100:5.1f}%", flush=True)
        print(f"    Teacher RMS (0..11,end): {partC_out[rname]['rms_teacher_held50']}", flush=True)
        print(f"    Z_multi RMS (0..11,end): {rms_track['Z_multi']}", flush=True)
        print(f"    Tree+RMS    (0..11,end): {rms_track['global_tree_plus_rms_preserve']}", flush=True)
        print(f"    CI tree_vs_rand={boots['tree_vs_rand']} | rms_vs_tree={boots['rms_vs_tree']}", flush=True)

    out = dict(
        checks=dict(clip_start0_identity_max_kl=round(ev_test_0.identity_max_kl, 8), dev=S13.DEV, dtype=str(ev_test_0.dtype)),
        partA_collapse_diagnostic=dict(single_block=single_blk_diag, cumulative_backward=cum_blk_diag),
        partB_tree_50pct_del_fracs=tree_del_fracs,
        partC_multilayer_results=partC_out,
        elapsed_sec=round(time.time() - t0, 2),
    )
    out_path = os.path.join(S13.OUT_DIR, "exp3_clip_12block_tree.json")
    json.dump(out, open(out_path, "w"), indent=1)
    print(f"\nSaved {out_path} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

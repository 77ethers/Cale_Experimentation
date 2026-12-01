"""Experiment 3b (Session 13b): Fixing the 3 Exact Bugs Diagnosed in Exp 2 & Exp 3.

1. Part A — Block 0 Anisotropy Fix (n=100 held):
   Tests anisotropic patch_w+pos Sigma_0 (vs isotropic -201.4% blowup) across ridge in {0.15, 0.25, 0.50}
   and checks 0..11 cumulative backward cuts on held.
2. Part B — CLIP Block 9 Tool_A & TwinRival with Positive-Pole Slope (n=300 test):
   Replaces collapsed stein_gelu (+0.0125 median) with positive-pole p_fire_pos (and 0.5 check).
3. Part C — LayerNorm-Jacobian Global Neuron-Tree 50% Cut (tree_50pct_v2 & relreach_50pct) vs mag_50pct:
   Uses rel_reach = (sd_z * ||W||) / s_rms[b] and per-block normalized downstream read coupling
   across all 12 CLIP blocks on n=300 test.

Outputs: research/clean/neurons/out/s13/exp3b_clip_fixes.json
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
rng = np.random.default_rng(1304)


@torch.no_grad()
def measure_stream_rms(W_mod, X_img, n=50):
    Wd = S13._to_dtype(W_mod, S13.DEV, torch.float32)
    x = vitgen.embed(Wd, X_img[:n].to(S13.DEV).float())
    rms_list = []
    for B in Wd["blocks"]:
        if B["q_w"].shape[0]:
            x = x + vitgen.attn(vitgen.norm(x, B["ln1"]), B)
        xc = x - x.mean(dim=-1, keepdim=True)
        rms_list.append(round(float(xc.pow(2).mean().sqrt()), 3))
        if B["fc_w"].shape[0]:
            x = x + F.linear(F.gelu(F.linear(vitgen.norm(x, B["ln2"]), B["fc_w"], B["fc_b"])), B["pr_w"], B["pr_b"])
    xc_f = x - x.mean(dim=-1, keepdim=True)
    rms_list.append(round(float(xc_f.pow(2).mean().sqrt()), 3))
    return rms_list


def compute_iso_blk0_cov(T):
    d = int(T["cls"].numel())
    g_pre = T["ln_pre"]["g"].detach().double().cpu().numpy()
    Sig = (float(np.median(np.abs(g_pre)) ** 2)) * np.eye(d, dtype=np.float64)
    B0 = T["blocks"][0]
    ln1_g = B0["ln1"]["g"].detach().double().cpu().numpy()
    Sc1 = S13._center_cov(Sig)
    rms1 = math.sqrt(max(float(np.trace(Sc1)) / d, 1e-12))
    Sig_h1 = (Sc1 / (rms1 * rms1)) * np.outer(ln1_g, ln1_g)
    v_w = B0["v_w"].detach().double().cpu().numpy()
    o_w = B0["o_w"].detach().double().cpu().numpy()
    Sig_pre = Sig + 0.1 * (o_w @ (v_w @ Sig_h1 @ v_w.T) @ o_w.T)
    Sc2 = S13._center_cov(Sig_pre)
    s_rms = math.sqrt(max(float(np.trace(Sc2)) / d, 1e-12))
    rw0 = S13.clip_block_rw(B0)
    G0 = rw0["R_eff"] @ (Sc2 / (s_rms * s_rms)) @ rw0["R_eff"].T
    return S13.arc_cosine_second_moment(G0, act="relu")


# ===========================================================================
# Part B Helpers: Positive-Pole CLIP Block 9 Tool A & Twin+Rival
# ===========================================================================
def gather_pool(T, stream_mc, target_blk, mlp_blocks, include_blk_attn=False):
    writers = []
    for ell in mlp_blocks:
        rw_p = S13.clip_block_rw(T["blocks"][ell])
        # Use unbiased sd_z (from Sigma_mlp_act_unbiased diag) or sd_z*0.5 as scale-consistent std
        # Notice Cov_unb diag = 0.5 * var_z (for zero-mean ReLU); use exact biased_relu_moments(eff_b, var_z)[3] for pos pole!
        var_pos = S13.biased_relu_moments(rw_p["eff_b"], np.maximum(stream_mc[ell]["sd_z"] ** 2, 1e-12))[3]
        writers.append(dict(
            kind="mlp", blk=ell, W=rw_p["W"],
            var=var_pos, Cov=stream_mc[ell]["Sigma_mlp_act_unbiased"],
        ))
    if include_blk_attn:
        o_w = T["blocks"][target_blk]["o_w"].detach().double().cpu().numpy()
        Sig_v = stream_mc[target_blk]["Sigma_v"]
        writers.append(dict(
            kind="attn_ov", blk=target_blk, W=o_w.T,
            var=np.maximum(np.diag(Sig_v), 1e-12), Cov=Sig_v,
        ))
    return writers


def solve_L1_pos_pole(T, stream_mc, target_blk, D, writers, k=8, slope_mode="pfire_pos"):
    rw_t = S13.clip_block_rw(T["blocks"][target_blk])
    R_D = rw_t["R_eff"][D]
    s_rms = stream_mc[target_blk]["s_rms"]
    if slope_mode == "pfire_pos":
        slope_D = stream_mc[target_blk]["p_fire_pos"][D]
    elif slope_mode == "half":
        slope_D = np.full(len(D), 0.5, dtype=np.float64)
    else:
        raise ValueError(slope_mode)

    W_P = np.vstack([w["W"] for w in writers])
    var_P = np.concatenate([w["var"] for w in writers])
    sigma_P = np.sqrt(np.maximum(var_P, 1e-12))

    scores = np.maximum(R_D @ W_P.T, 0.0) * sigma_P[None, :]
    beta_P = np.zeros((len(D), W_P.shape[0]), dtype=np.float64)
    for j in range(len(D)):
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
        budget_z = (float(slope_D[j]) / s_rms) * float(w_s.max())
        beta_P[j, S] = u * budget_z / sigma_P[S]
    return beta_P


def apply_blk9_edits(T, target_blk, D, K, writers, beta_P, dW_K):
    Wm = S13.zero_clip_mlp(T, target_blk, D)
    W_D = S13.clip_block_rw(T["blocks"][target_blk])["W"][D]
    if beta_P.shape[1] > 0 and float(np.abs(beta_P).max()) > 0.0:
        dW_P = beta_P.T @ W_D
        off = 0
        for w in writers:
            nw = w["W"].shape[0]
            sub = dW_P[off:off + nw]
            off += nw
            if float(np.abs(sub).max()) == 0.0:
                continue
            if w["kind"] == "mlp":
                Wm["blocks"][w["blk"]]["pr_w"] += torch.as_tensor(sub.T, dtype=torch.float32)
            elif w["kind"] == "attn_ov":
                Wm["blocks"][w["blk"]]["o_w"] += torch.as_tensor(sub.T, dtype=torch.float32)
    if len(K) > 0 and float(np.abs(dW_K).max()) > 0.0:
        Wm["blocks"][target_blk]["pr_w"][:, torch.as_tensor(K, dtype=torch.long)] += torch.as_tensor(
            dW_K.T, dtype=torch.float32
        )
    return Wm


# ===========================================================================
# Part C Helpers: LayerNorm-Jacobian Global Tree 50% Cuts & Multi-Layer Build
# ===========================================================================
def compute_global_tree_cuts_v2(T, stream_mc, del_frac=0.50, min_keep_per_blk=256):
    """Compute both `tree_50pct_v2` (LayerNorm-Jacobian reach * per-block normalized down read)
    and `relreach_50pct` (LayerNorm-Jacobian reach alone)."""
    n_blk = len(T["blocks"])
    rw_all = [S13.clip_block_rw(T["blocks"][b]) for b in range(n_blk)]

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
    proj = T["proj"].detach().double().cpu().numpy()
    R_proj = proj.T * g_post[None, :]
    s_final = max(stream_mc[-1]["s_rms"], 1e-6)
    R_proj = (R_proj - R_proj.mean(axis=1, keepdims=True)) / s_final

    # Compute mean per-block read energy of block b=0..10 to calibrate R_proj as 1 downstream block
    rel_reach_all = []
    down_read_all = []
    for b in range(n_blk):
        W_b = rw_all[b]["W"]
        # LayerNorm Jacobian: sd_z[b, i] * ||W_{b, i}||_2 / s_rms[b] (no exponential tail crush!)
        rel_r = (stream_mc[b]["sd_z"] * np.linalg.norm(W_b, axis=1)) / max(stream_mc[b]["s_rms"], 1e-6)
        rel_reach_all.append(rel_r)

        E_proj = np.sum((W_b @ R_proj.T) ** 2, axis=1)
        if b < n_blk - 1:
            E_blks = np.zeros(len(W_b), dtype=np.float64)
            for ell in range(b + 1, n_blk):
                R_mlp_l = rw_all[ell]["R_eff"] / max(stream_mc[ell]["s_rms"], 1e-6)
                E_blks += np.sum((W_b @ R_mlp_l.T) ** 2, axis=1)
                E_blks += np.sum((W_b @ R_attn_list[ell].T) ** 2, axis=1)
            E_blk_avg = E_blks / float(n_blk - 1 - b)
            # Scale proj energy to comparable single-block energy scale
            scale_p = float(np.mean(E_blk_avg)) / max(float(np.mean(E_proj)), 1e-12)
            E_down = E_blk_avg + scale_p * E_proj
        else:
            # Block 11 feeds proj directly; calibrate relative to Block 10's avg downstream read
            E_down = E_proj
        down_read_all.append(E_down)

    # Calibrate Block 11 E_down mean to match Block 10 E_down mean so Block 11 isn't trivially scaled differently
    if n_blk >= 2:
        cal_11 = float(np.mean(down_read_all[-2])) / max(float(np.mean(down_read_all[-1])), 1e-12)
        down_read_all[-1] *= cal_11

    def select_cut(scores_per_blk):
        items = []
        for b in range(n_blk):
            sc = scores_per_blk[b]
            for i in range(len(sc)):
                items.append((float(sc[i]), b, i))
        items.sort(key=lambda x: x[0])
        target_del = int(round(del_frac * len(items)))
        kept = [len(scores_per_blk[b]) for b in range(n_blk)]
        del_sets = [set() for _ in range(n_blk)]
        for _, b, i in items:
            if sum(len(s) for s in del_sets) >= target_del:
                break
            if kept[b] - 1 >= min_keep_per_blk:
                del_sets[b].add(i)
                kept[b] -= 1
        cuts, fracs = {}, {}
        for b in range(n_blk):
            m = len(scores_per_blk[b])
            Db = sorted(del_sets[b])
            Kb = [i for i in range(m) if i not in del_sets[b]]
            cuts[b] = (Db, Kb)
            fracs[str(b)] = round(len(Db) / m, 4)
        return cuts, fracs

    imp_v2 = [rel_reach_all[b] * np.sqrt(np.maximum(down_read_all[b], 1e-12)) for b in range(n_blk)]
    cuts_v2, fracs_v2 = select_cut(imp_v2)
    cuts_rr, fracs_rr = select_cut(rel_reach_all)
    return cuts_v2, fracs_v2, cuts_rr, fracs_rr


def build_multilayer_v2(T, stream_mc, cuts, mode, ridge_b0=0.15, skip_b0_fold=False,
                        lookback=3, rms_cap=1.35):
    Wm = copy.deepcopy(T)
    n_blk = len(T["blocks"])
    for b, (Db, _) in cuts.items():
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

    use_parents = mode in ("global_tree_recent_bubbling", "global_tree_plus_rms_preserve")
    use_rms = mode == "global_tree_plus_rms_preserve"

    for b in sorted(cuts.keys(), reverse=True):
        Db, Kb = cuts[b]
        if len(Db) == 0 or len(Kb) == 0:
            continue
        if b == 0 and skip_b0_fold and mode != "random_null":
            continue
        Cov_unb = stream_mc[b]["Sigma_mlp_act_unbiased"]
        ridge_b = ridge_b0 if b == 0 else 0.15
        B_K, r2 = S13.solve_sibling_and_r2(Cov_unb, Db, Kb, ridge=ridge_b)
        W_Db = W_cur[b][Db]

        if mode == "random_null":
            perm_D = rng.choice(W_cur[b].shape[0], len(Db), replace=False)
            dW_K = B_K @ W_cur[b][perm_D]
            Wm["blocks"][b]["pr_w"][:, torch.as_tensor(Kb, dtype=torch.long)] += torch.as_tensor(dW_K.T, dtype=torch.float32)
            continue

        if use_parents and b > 0:
            surv_blks = list(range(max(0, b - lookback), b))
            writers = []
            for ell in surv_blks:
                K_ell = cuts[ell][1] if ell in cuts else list(range(W_cur[ell].shape[0]))
                if len(K_ell) == 0:
                    continue
                rw_e = S13.clip_block_rw(T["blocks"][ell])
                var_pos = S13.biased_relu_moments(rw_e["eff_b"][K_ell], np.maximum(stream_mc[ell]["sd_z"][K_ell] ** 2, 1e-12))[3]
                writers.append(dict(blk=ell, K_idx=np.asarray(K_ell, dtype=np.int64), W=W_cur[ell][K_ell], var=var_pos))
            if len(writers) > 0:
                W_P = np.vstack([w["W"] for w in writers])
                sigma_P = np.sqrt(np.maximum(np.concatenate([w["var"] for w in writers]), 1e-12))
                R_D = S13.clip_block_rw(T["blocks"][b])["R_eff"][Db]
                s_rms = stream_mc[b]["s_rms"]
                pf_D = stream_mc[b]["p_fire_pos"][Db]
                scores = np.maximum(R_D @ W_P.T, 0.0) * sigma_P[None, :]
                beta_P = np.zeros((len(Db), W_P.shape[0]), dtype=np.float64)
                for j in range(len(Db)):
                    sc = scores[j]
                    S = np.argsort(-sc)[:8]
                    S = S[sc[S] > 0]
                    if len(S) == 0 or float(sc[S].sum()) < 1e-12:
                        continue
                    u = sc[S] / float(sc[S].sum())
                    beta_P[j, S] = u * ((float(pf_D[j]) / s_rms) * float(sc[S].max())) / sigma_P[S]
                dW_P = (beta_P * (1.0 - r2)[:, None]).T @ W_Db
                off = 0
                for w in writers:
                    nw = len(w["K_idx"])
                    sub = dW_P[off:off + nw]
                    off += nw
                    if float(np.abs(sub).max()) == 0.0:
                        continue
                    ell = w["blk"]
                    W_cur[ell][w["K_idx"]] += sub
                    Wm["blocks"][ell]["pr_w"][:, torch.as_tensor(w["K_idx"], dtype=torch.long)] += torch.as_tensor(
                        sub.T, dtype=torch.float32
                    )

        dW_K = B_K @ W_Db
        W_cur[b][Kb] += dW_K
        Wm["blocks"][b]["pr_w"][:, torch.as_tensor(Kb, dtype=torch.long)] += torch.as_tensor(dW_K.T, dtype=torch.float32)

        if use_rms:
            tr_orig = max(float(np.sum((Cov_unb @ W_orig[b]) * W_orig[b])), 1e-12)
            W_K_new = W_cur[b][Kb]
            tr_reb = max(float(np.sum((Cov_unb[np.ix_(Kb, Kb)] @ W_K_new) * W_K_new)), 1e-12)
            gain = min(max(math.sqrt(tr_orig / tr_reb), 1.0), rms_cap)
            if gain > 1.0:
                Wm["blocks"][b]["pr_w"][:, torch.as_tensor(Kb, dtype=torch.long)] *= gain
                W_cur[b][Kb] *= gain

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
    s6_test = S13.precompute_clip_stream(T, test_clip["X_img"], start_block=6)

    ev_held_0 = S13.FastClipEvaluatorFull(T, s0_held, start_block=0, ref_data=held_clip, block_idx=None)
    ev_test_0 = S13.FastClipEvaluatorFull(T, s0_test, start_block=0, ref_data=test_clip, block_idx=None)
    ev_test_6 = S13.FastClipEvaluatorFull(T, s6_test, start_block=6, ref_data=test_clip, block_idx=9)
    assert ev_test_0.identity_max_kl < 1e-4, f"Identity failed: {ev_test_0.identity_max_kl}"
    print(f"Evaluators ready on DEV={S13.DEV} (id_max_kl={ev_test_0.identity_max_kl:.2e})", flush=True)

    mag50_cuts = {b: S13.make_mag_cut_clip(T["blocks"][b], del_frac=0.50) for b in range(n_blk)}

    # -----------------------------------------------------------------------
    # Part A: Block 0 Anisotropy Fix Check (n=100 held)
    # -----------------------------------------------------------------------
    print("\n=== Part A: Block 0 Anisotropy Fix (n=100 held) ===", flush=True)
    D0, K0 = mag50_cuts[0]
    Z0 = S13.zero_clip_mlp(T, 0, D0)
    rZ0, _ = ev_held_0.eval_model(Z0)
    Cov0_iso = compute_iso_blk0_cov(T)
    Cov0_aniso = stream_mc[0]["Sigma_mlp_act_unbiased"]
    W0_D = S13.clip_block_rw(T["blocks"][0])["W"][D0]

    partA_b0 = {"Z": dict(kl=round(rZ0["kl"], 5), top1=round(rZ0["top1"], 4))}
    for tag, C0, rg in [
        ("iso_r0.15", Cov0_iso, 0.15),
        ("aniso_r0.15", Cov0_aniso, 0.15),
        ("aniso_r0.25", Cov0_aniso, 0.25),
        ("aniso_r0.50", Cov0_aniso, 0.50),
    ]:
        Bk0, _ = S13.solve_sibling_and_r2(C0, D0, K0, ridge=rg)
        bm0 = copy.deepcopy(Z0)
        bm0["blocks"][0]["pr_w"][:, torch.as_tensor(K0, dtype=torch.long)] += torch.as_tensor((Bk0 @ W0_D).T, dtype=torch.float32)
        r0, _ = ev_held_0.eval_model(bm0)
        rec0 = 1.0 - r0["kl"] / max(rZ0["kl"], 1e-12)
        partA_b0[tag] = dict(kl=round(r0["kl"], 5), rec=round(rec0, 4), top1=round(r0["top1"], 4))
        print(f"  blk0 {tag:<14}: KL={r0['kl']:.4f} rec={rec0*100:+6.1f}% top1={r0['top1']*100:5.1f}%", flush=True)

    # Pick best aniso ridge on held (or skip blk0 fold if best aniso rec < 0)
    best_b0_rg, best_b0_rec = 0.15, -1e9
    for rg in (0.15, 0.25, 0.50):
        rc = partA_b0[f"aniso_r{rg:.2f}"]["rec"]
        if rc > best_b0_rec:
            best_b0_rec, best_b0_rg = rc, rg
    skip_b0_fold = best_b0_rec < 0.0

    # Check 0..11 cumulative on held
    partA_cum = {}
    Z_all_h = build_multilayer_v2(T, stream_mc, mag50_cuts, mode="Z_multi")
    rZ_ah, _ = ev_held_0.eval_model(Z_all_h)
    partA_cum["Z_0_11"] = dict(kl=round(rZ_ah["kl"], 5), top1=round(rZ_ah["top1"], 4))
    for tag, sk in [("sib_aniso_all", False), ("sib_skip_blk0", True)]:
        bm = build_multilayer_v2(T, stream_mc, mag50_cuts, mode="sib_fold_aniso", ridge_b0=best_b0_rg, skip_b0_fold=sk)
        rh, _ = ev_held_0.eval_model(bm)
        rec = 1.0 - rh["kl"] / max(rZ_ah["kl"], 1e-12)
        partA_cum[tag] = dict(kl=round(rh["kl"], 5), rec=round(rec, 4), top1=round(rh["top1"], 4))
        print(f"  0..11 {tag:<16}: KL={rh['kl']:.4f} rec={rec*100:+5.1f}% top1={rh['top1']*100:5.1f}%", flush=True)

    # -----------------------------------------------------------------------
    # Part B: CLIP Block 9 Positive-Pole Tool A & Twin+Rival (n=300 test)
    # -----------------------------------------------------------------------
    print("\n=== Part B: CLIP Block 9 Positive-Pole Tool A & Twin+Rival (n=300 test) ===", flush=True)
    Dm50, Km50 = S13.make_mag_cut_clip(T["blocks"][9], del_frac=0.50)
    br9 = S13.make_branch_ladder_cuts_clip(T, 9, 8, n_parents=24, children_per_parent=12)
    Db75, Kb75 = br9["ladder"][0.75]["D"], br9["ladder"][0.75]["K"]
    wr_b1 = gather_pool(T, stream_mc, 9, [8], include_blk_attn=False)
    wr_rec = gather_pool(T, stream_mc, 9, [6, 7, 8], include_blk_attn=False)
    wr_rec_at = gather_pool(T, stream_mc, 9, [6, 7, 8], include_blk_attn=True)

    rw9 = S13.clip_block_rw(T["blocks"][9])
    Cov9_unb = stream_mc[9]["Sigma_mlp_act_unbiased"]
    partB_out = {}
    for cname, D, K, K_sib, K_unrel in [
        ("mag_50pct", Dm50, Km50, [], []),
        ("br_75pct", Db75, Kb75, br9["ladder"][0.75]["K_sib"], br9["ladder"][0.75]["K_unrel"]),
    ]:
        Z = S13.zero_clip_mlp(T, 9, D)
        rZ, kl_Z = ev_test_6.eval_model(Z, K=K, K_sib=K_sib, K_unrel=K_unrel)
        W_D = rw9["W"][D]
        B_K_unb, r2_unb = S13.solve_sibling_and_r2(Cov9_unb, D, K, ridge=0.15)

        bP_b1 = solve_L1_pos_pole(T, stream_mc, 9, D, wr_b1, k=8, slope_mode="pfire_pos")
        bP_rec_pf = solve_L1_pos_pole(T, stream_mc, 9, D, wr_rec, k=8, slope_mode="pfire_pos")
        bP_rec_hf = solve_L1_pos_pole(T, stream_mc, 9, D, wr_rec, k=8, slope_mode="half")
        bP_at_pf = solve_L1_pos_pole(T, stream_mc, 9, D, wr_rec_at, k=8, slope_mode="pfire_pos")

        # Twin+Rival leftover using p_fire_pos cross-covariance in unbiased scale
        R_K = rw9["R_eff"][K]
        s_rms9 = stream_mc[9]["s_rms"]
        pf_K = stream_mc[9]["p_fire_pos"][K]
        Cov_KP = np.hstack([
            (pf_K / s_rms9)[:, None] * ((R_K @ w["W"].T) @ w["Cov"]) for w in wr_rec
        ])
        # Scale Cov_KP to match Cov9_unb units via sqrt(diag(Cov9_unb) / var_pos)
        var9_pos = S13.biased_relu_moments(rw9["eff_b"], np.maximum(stream_mc[9]["sd_z"] ** 2, 1e-12))[3]
        sc_K = np.sqrt(np.maximum(np.diag(Cov9_unb)[K], 1e-12) / np.maximum(var9_pos[K], 1e-12))
        sc_D = np.sqrt(np.maximum(np.diag(Cov9_unb)[D], 1e-12) / np.maximum(var9_pos[D], 1e-12))
        KK = Cov9_unb[np.ix_(K, K)]
        KD = Cov9_unb[np.ix_(K, D)]
        tr_K = max(float(np.trace(KK)) / len(K), 1e-12)
        B_K_tr_pf = S13.solve_spd(KK + 0.15 * tr_K * np.eye(len(K)), KD - (Cov_KP @ (bP_rec_pf * sc_D[:, None]).T) * sc_K[:, None])
        B_K_tr_hf = S13.solve_spd(KK + 0.15 * tr_K * np.eye(len(K)), KD - (Cov_KP @ (bP_rec_hf * sc_D[:, None]).T) * sc_K[:, None])

        perm_D = rng.choice(3072, len(D), replace=False)
        cands = [
            ("Tool_B_unbiased", apply_blk9_edits(T, 9, D, K, [], np.zeros((len(D), 0)), B_K_unb @ W_D)),
            ("Tool_A_b1_pfire", apply_blk9_edits(T, 9, D, K, wr_b1, bP_b1, np.zeros((len(K), 768)))),
            ("Tool_A_recent_pfire", apply_blk9_edits(T, 9, D, K, wr_rec, bP_rec_pf, np.zeros((len(K), 768)))),
            ("Tool_A_recent_half", apply_blk9_edits(T, 9, D, K, wr_rec, bP_rec_hf, np.zeros((len(K), 768)))),
            ("Tool_A_recent_attn_pfire", apply_blk9_edits(T, 9, D, K, wr_rec_at, bP_at_pf, np.zeros((len(K), 768)))),
            ("Unified_Convex_pfire", apply_blk9_edits(T, 9, D, K, wr_rec, bP_rec_pf * (1.0 - r2_unb)[:, None], (B_K_unb * r2_unb[None, :]) @ W_D)),
            ("TwinRival_recent_pfire", apply_blk9_edits(T, 9, D, K, wr_rec, bP_rec_pf, B_K_tr_pf @ W_D)),
            ("TwinRival_recent_half", apply_blk9_edits(T, 9, D, K, wr_rec, bP_rec_hf, B_K_tr_hf @ W_D)),
            ("rand_null", apply_blk9_edits(T, 9, perm_D, K, wr_rec, bP_rec_pf, B_K_tr_pf @ rw9["W"][perm_D])),
        ]
        builds, kls = {"Z": {kk: round(vv, 5) for kk, vv in rZ.items()}}, {"Z": kl_Z}
        for tag, bm in cands:
            r, kl = ev_test_6.eval_model(bm, K=K, K_sib=K_sib, K_unrel=K_unrel)
            r["rec_all"] = 1.0 - r["kl"] / max(rZ["kl"], 1e-12)
            builds[tag] = {kk: round(vv, 5) for kk, vv in r.items()}
            kls[tag] = kl
        boots = {
            "A_recent_pfire_vs_rand": S13.paired_boot_diff(kls["Tool_A_recent_pfire"], kls["rand_null"], kl_Z),
            "TR_pfire_vs_Bunb": S13.paired_boot_diff(kls["TwinRival_recent_pfire"], kls["Tool_B_unbiased"], kl_Z),
            "TR_pfire_vs_rand": S13.paired_boot_diff(kls["TwinRival_recent_pfire"], kls["rand_null"], kl_Z),
        }
        partB_out[cname] = dict(builds=builds, bootstrap=boots)
        print(f"  [{cname}]", flush=True)
        for tag, _ in cands:
            r = builds[tag]
            print(f"    {tag:<26} KL={r['kl']:.4f} rec={r['rec_all']*100:+6.2f}% top1={r['top1']*100:5.1f}% drift={r['kept_all_post_drift']*100:4.2f}%", flush=True)

    # -----------------------------------------------------------------------
    # Part C: LayerNorm-Jacobian Global Tree 50% Cuts vs mag_50pct (n=300 test)
    # -----------------------------------------------------------------------
    cuts_v2, fracs_v2, cuts_rr, fracs_rr = compute_global_tree_cuts_v2(T, stream_mc, del_frac=0.50, min_keep_per_blk=256)
    print("\n=== Part C: LayerNorm-Jacobian Global Tree 50% Cut Profiles ===", flush=True)
    print("  tree_50pct_v2:   " + ", ".join(f"b{b}:{fracs_v2[str(b)]*100:.0f}%" for b in range(n_blk)), flush=True)
    print("  relreach_50pct:  " + ", ".join(f"b{b}:{fracs_rr[str(b)]*100:.0f}%" for b in range(n_blk)), flush=True)

    rms_T = measure_stream_rms(T, held_clip["X_img"], n=50)
    partC_out = {}
    for rname, cuts_r in [
        ("all_12_blocks_mag50", mag50_cuts),
        ("all_12_blocks_tree50_v2", cuts_v2),
        ("all_12_blocks_relreach50", cuts_rr),
    ]:
        Zm = build_multilayer_v2(T, stream_mc, cuts_r, mode="Z_multi")
        res_Z, kl_Z = ev_test_0.eval_model(Zm)
        builds, kls, rms_track = {}, {}, {}
        modes_c = ["Z_multi", "sib_fold_aniso", "global_tree_recent_bubbling", "global_tree_plus_rms_preserve", "random_null"]
        for mname in modes_c:
            bm = Zm if mname == "Z_multi" else build_multilayer_v2(
                T, stream_mc, cuts_r, mode=mname, ridge_b0=best_b0_rg, skip_b0_fold=skip_b0_fold
            )
            r, kl = ev_test_0.eval_model(bm)
            r["rec_all"] = 1.0 - r["kl"] / max(res_Z["kl"], 1e-12)
            builds[mname] = {kk: round(vv, 5) for kk, vv in r.items()}
            kls[mname] = kl
            if mname in ("Z_multi", "sib_fold_aniso", "global_tree_plus_rms_preserve"):
                rms_track[mname] = measure_stream_rms(bm, held_clip["X_img"], n=50)

        boots = {
            "sib_vs_rand": S13.paired_boot_diff(kls["sib_fold_aniso"], kls["random_null"], kl_Z),
            "tree_vs_rand": S13.paired_boot_diff(kls["global_tree_recent_bubbling"], kls["random_null"], kl_Z),
            "rms_vs_sib": S13.paired_boot_diff(kls["global_tree_plus_rms_preserve"], kls["sib_fold_aniso"], kl_Z),
        }
        partC_out[rname] = dict(
            rms_teacher_held50=rms_T, rms_by_build_held50=rms_track,
            builds=builds, bootstrap=boots,
        )
        print(f"\n  [{rname}] (skip_b0_fold={skip_b0_fold}, ridge_b0={best_b0_rg})", flush=True)
        for mname in modes_c:
            r = builds[mname]
            print(f"    {mname:<30} KL={r['kl']:.4f} rec={r['rec_all']*100:+6.2f}% top1={r['top1']*100:5.1f}% agree={r['agree']*100:5.1f}%", flush=True)
        print(f"    Teacher RMS: {rms_T}", flush=True)
        print(f"    Z_multi RMS: {rms_track['Z_multi']}", flush=True)
        print(f"    Tree+RMS:    {rms_track['global_tree_plus_rms_preserve']}", flush=True)

    out = dict(
        checks=dict(clip_start0_identity_max_kl=round(ev_test_0.identity_max_kl, 8), dev=S13.DEV, dtype=str(ev_test_0.dtype)),
        partA_block0_fix=dict(single_blk0=partA_b0, best_b0_rg=best_b0_rg, skip_b0_fold=skip_b0_fold, cum_0_11=partA_cum),
        partB_block9_pos_pole=partB_out,
        partC_profiles=dict(tree_50pct_v2=fracs_v2, relreach_50pct=fracs_rr),
        partC_multilayer=partC_out,
        elapsed_sec=round(time.time() - t0, 2),
    )
    out_path = os.path.join(S13.OUT_DIR, "exp3b_clip_fixes.json")
    json.dump(out, open(out_path, "w"), indent=1)
    print(f"\nSaved {out_path} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

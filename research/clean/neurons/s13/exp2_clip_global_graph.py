"""Experiment 2 (Session 13): CLIP Global Read-Write Graph, Attention OV Parents & Exact GELU Mean+Cov.

Closes Blocker #2 from first principles:
  1. Global Computation-Graph Audit (Blocks 6 & 9): decomposes each neuron's read variance across ALL
     upstream writers in the residual stream (ln_pre, b-1 MLP, earlier MLPs 0..b-2, block b Attn OV, earlier Attn OV).
  2. Propagates BOTH residual-stream mean vector mu (768,) AND covariance Sigma (768, 768) with exact
     24-point Gauss-Hermite GELU moments (fixing ReLU/zero-mean bias bug).
  3. Cleanly ablates unbiased arc_cosine vs exact GELU covariance, exact GELU mean restoration (pr_b),
     nearby global MLPs (b-3..b-1) vs all earlier MLPs (0..b-1) vs Attention OV, Twin+Rival leftover solve,
     downstream GC/GGC read comp, and Tenet #6 vectorized per-neuron K read comp.

Outputs: research/clean/neurons/out/s13/exp2_clip_global_graph.json
"""
import copy
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s13_common as S13  # noqa: E402

torch.set_grad_enabled(False)
rng = np.random.default_rng(1302)


# ===========================================================================
# PART A: Pure-Weight Global Read-Write Computation Graph Audit
# ===========================================================================
def audit_global_read_sources(T, stream_mc, target_blk):
    """Decompose target_blk MLP neurons' read variance across all upstream writers in the residual stream."""
    rw_t = S13.clip_block_rw(T["blocks"][target_blk])
    R_eff = rw_t["R_eff"]

    d = int(T["cls"].numel())
    g_pre = T["ln_pre"]["g"].detach().double().cpu().numpy()
    Sigma_0 = (float(np.median(np.abs(g_pre)) ** 2)) * np.eye(d, dtype=np.float64)

    def read_var(Sig):
        Sc = S13._center_cov(Sig)
        return np.sum((R_eff @ Sc) * R_eff, axis=1)

    v_ln_pre = read_var(Sigma_0)
    v_b1_mlp = read_var(stream_mc[target_blk - 1]["Sigma_mlp_write"]) if target_blk >= 1 else np.zeros(len(R_eff))
    v_earlier_mlps = np.zeros(len(R_eff))
    for ell in range(max(0, target_blk - 1)):
        v_earlier_mlps += read_var(stream_mc[ell]["Sigma_mlp_write"])
    v_blk_attn = read_var(stream_mc[target_blk]["Sigma_attn_write"])
    v_earlier_attn = np.zeros(len(R_eff))
    for ell in range(target_blk):
        v_earlier_attn += read_var(stream_mc[ell]["Sigma_attn_write"])

    v_tot = np.maximum(v_ln_pre + v_b1_mlp + v_earlier_mlps + v_blk_attn + v_earlier_attn, 1e-12)
    shares = {
        "ln_pre": float(np.mean(v_ln_pre / v_tot)),
        "b_minus_1_mlp": float(np.mean(v_b1_mlp / v_tot)),
        "earlier_mlps_0_to_b2": float(np.mean(v_earlier_mlps / v_tot)),
        "block_b_attn_ov": float(np.mean(v_blk_attn / v_tot)),
        "earlier_attn_ov_0_to_b1": float(np.mean(v_earlier_attn / v_tot)),
    }
    shares["all_upstream_mlps_plus_attn"] = round(
        shares["b_minus_1_mlp"] + shares["earlier_mlps_0_to_b2"] + shares["block_b_attn_ov"] + shares["earlier_attn_ov_0_to_b1"],
        4,
    )
    return {k: round(v, 4) for k, v in shares.items()}


# ===========================================================================
# Global-Graph Upstream Pool & Twin+Rival Solver (ZERO images)
# ===========================================================================
def gather_upstream_pool(T, stream_mc, target_blk, mlp_blocks=None, include_attn_mode="none"):
    """Collect upstream writers (writes W_P, var, m1, Cov) feeding target_blk."""
    writers = []
    if mlp_blocks is None:
        mlp_blocks = list(range(target_blk))
    for ell in mlp_blocks:
        rw_p = S13.clip_block_rw(T["blocks"][ell])
        if rw_p["W"].shape[0] == 0:
            continue
        writers.append(dict(
            kind="mlp", blk=ell, W=rw_p["W"],
            var=stream_mc[ell]["var_a_gelu"], m1=stream_mc[ell]["m1_gelu"],
            Cov=stream_mc[ell]["Cov_mlp_act_gelu"],
        ))
    if include_attn_mode == "block_b":
        attn_blks = [target_blk]
    elif include_attn_mode == "all":
        attn_blks = list(range(target_blk + 1))
    elif include_attn_mode == "none":
        attn_blks = []
    else:
        raise ValueError(include_attn_mode)

    for ell in attn_blks:
        o_w = T["blocks"][ell]["o_w"].detach().double().cpu().numpy()
        if o_w.shape[1] == 0:
            continue
        Sig_v = stream_mc[ell]["Sigma_v"]
        var_v = np.maximum(np.diag(Sig_v), 1e-12)
        writers.append(dict(
            kind="attn_ov", blk=ell, W=o_w.T,
            var=var_v, m1=np.zeros(o_w.shape[1], dtype=np.float64),
            Cov=Sig_v,
        ))
    return writers


def solve_global_L1_parents(T, stream_mc, target_blk, D, writers, k=8):
    """Positive L1 credit-split across any global writer pool (MLPs and/or Attention OV)."""
    rw_t = S13.clip_block_rw(T["blocks"][target_blk])
    R_D = rw_t["R_eff"][D]
    s_rms = stream_mc[target_blk]["s_rms"]
    stein_D = stream_mc[target_blk]["stein_gelu"][D]

    if len(writers) == 0 or len(D) == 0:
        return [], np.zeros((len(D), 0), dtype=np.float64), np.zeros((0, 768)), np.zeros(0), np.zeros(0)

    W_P = np.vstack([w["W"] for w in writers])
    var_P = np.concatenate([w["var"] for w in writers])
    m1_P = np.concatenate([w["m1"] for w in writers])
    sigma_P = np.sqrt(np.maximum(var_P, 1e-12))

    L_DP = R_D @ W_P.T
    scores = np.maximum(L_DP, 0.0) * sigma_P[None, :]
    beta_P = np.zeros((len(D), W_P.shape[0]), dtype=np.float64)

    for j in range(len(D)):
        sc = scores[j]
        if k is None or k >= len(sc):
            S = np.where(sc > 0)[0]
        else:
            S = np.argsort(-sc)[:k]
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

    return writers, beta_P, W_P, var_P, m1_P


def compute_Cov_KP(T, stream_mc, target_blk, K, writers, Cov_KP_full=None):
    """Exact Stein/Bussgang cross-covariance Cov(a_K, a_P) in matched coordinates."""
    if Cov_KP_full is not None:
        return Cov_KP_full[K]
    if len(writers) == 0 or len(K) == 0:
        return np.zeros((len(K), 0), dtype=np.float64)
    rw_t = S13.clip_block_rw(T["blocks"][target_blk])
    R_K = rw_t["R_eff"][K]
    s_rms = stream_mc[target_blk]["s_rms"]
    stein_K = stream_mc[target_blk]["stein_gelu"][K]

    cols = []
    for w in writers:
        C_block = (stein_K / s_rms)[:, None] * ((R_K @ w["W"].T) @ w["Cov"])
        cols.append(C_block)
    return np.hstack(cols)


def apply_writer_and_sibling_edits(T, target_blk, D, K, writers, beta_P, dW_K, d_bias=None):
    """Zero out D in target_blk and apply parent writer edits, kept-sibling edits, and optional mean bias."""
    Wm = S13.zero_clip_mlp(T, target_blk, D)
    rw_t = S13.clip_block_rw(T["blocks"][target_blk])
    W_D = rw_t["W"][D]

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

    if d_bias is not None and float(np.abs(d_bias).max()) > 0.0:
        Wm["blocks"][target_blk]["pr_b"] += torch.as_tensor(d_bias, dtype=torch.float32)

    return Wm


def build_clip_variant(T, stream_mc, target_blk, D, K, mode, k_par=8, ridge_K=0.15, pre_pools=None):
    """Build one named pure-weight CLIP Block 9 repair variant."""
    rw_t = S13.clip_block_rw(T["blocks"][target_blk])
    W_D = rw_t["W"][D]
    Cov_unb = stream_mc[target_blk]["Sigma_mlp_act_unbiased"]
    Cov_gelu = stream_mc[target_blk]["Cov_mlp_act_gelu"]
    m1_g = stream_mc[target_blk]["m1_gelu"]

    B_K_unb, r2_unb = S13.solve_sibling_and_r2(Cov_unb, D, K, ridge=ridge_K)

    if mode == "Tool_B_unbiased":
        return apply_writer_and_sibling_edits(T, target_blk, D, K, [], np.zeros((len(D), 0)), B_K_unb @ W_D), {}

    if mode == "Tool_B_unbiased_plus_gelu_mean":
        d_mu_D = m1_g[D] - (B_K_unb.T @ m1_g[K])
        return apply_writer_and_sibling_edits(
            T, target_blk, D, K, [], np.zeros((len(D), 0)), B_K_unb @ W_D, d_bias=d_mu_D @ W_D
        ), {}

    if mode == "Tool_B_gelu_cov":
        B_K_g, _ = S13.solve_sibling_and_r2(Cov_gelu, D, K, ridge=ridge_K)
        return apply_writer_and_sibling_edits(T, target_blk, D, K, [], np.zeros((len(D), 0)), B_K_g @ W_D), {}

    if mode in ("Tool_A_b1", "Tool_A_recent_mlps", "Tool_A_all_mlps", "Tool_A_recent_plus_blk9_attn"):
        pool_key = {
            "Tool_A_b1": "b1",
            "Tool_A_recent_mlps": "recent_mlps",
            "Tool_A_all_mlps": "all_mlps",
            "Tool_A_recent_plus_blk9_attn": "recent_plus_attn",
        }[mode]
        wr = pre_pools[pool_key]["wr"]
        wr, beta_P, _, _, _ = solve_global_L1_parents(T, stream_mc, target_blk, D, wr, k=k_par)
        return apply_writer_and_sibling_edits(T, target_blk, D, K, wr, beta_P, np.zeros((len(K), 768))), {}

    if mode in (
        "Unified_Recent_Convex",
        "TwinRival_Recent_MLPs",
        "TwinRival_Recent_MLPs_plus_gelu_mean",
        "TwinRival_Recent_MLPs_Attn",
    ):
        pool_key = "recent_plus_attn" if mode == "TwinRival_Recent_MLPs_Attn" else "recent_mlps"
        wr = pre_pools[pool_key]["wr"]
        Cov_KP_full = pre_pools[pool_key]["Cov_KP_full"]
        wr, beta_P, _, _, m1_P = solve_global_L1_parents(T, stream_mc, target_blk, D, wr, k=k_par)
        Cov_KP = compute_Cov_KP(T, stream_mc, target_blk, K, wr, Cov_KP_full=Cov_KP_full)

        if mode == "Unified_Recent_Convex":
            beta_eff = beta_P * (1.0 - r2_unb)[:, None]
            B_K = B_K_unb * r2_unb[None, :]
        else:
            beta_eff = beta_P
            KK = Cov_unb[np.ix_(K, K)]
            KD = Cov_unb[np.ix_(K, D)]
            tr_K = max(float(np.trace(KK)) / max(len(K), 1), 1e-12)
            # Note: Cov_unb is in uncentered arc_cosine units; match Cov_KP via sqrt(diag(Cov_unb)/diag(Cov_gelu))
            scale_K = np.sqrt(np.maximum(np.diag(Cov_unb)[K], 1e-12) / np.maximum(np.diag(Cov_gelu)[K], 1e-12))
            scale_D = np.sqrt(np.maximum(np.diag(Cov_unb)[D], 1e-12) / np.maximum(np.diag(Cov_gelu)[D], 1e-12))
            Cov_KP_matched = (Cov_KP @ (beta_eff * scale_D[:, None]).T) * scale_K[:, None]
            RHS = KD - Cov_KP_matched
            B_K = S13.solve_spd(KK + ridge_K * tr_K * np.eye(len(K)), RHS)

        d_bias = None
        if mode == "TwinRival_Recent_MLPs_plus_gelu_mean":
            d_mu_D = m1_g[D] - (beta_eff @ m1_P) - (B_K.T @ m1_g[K])
            d_bias = d_mu_D @ W_D

        Wm = apply_writer_and_sibling_edits(T, target_blk, D, K, wr, beta_eff, B_K @ W_D, d_bias=d_bias)
        return Wm, dict(wr=wr, beta_eff=beta_eff, B_K=B_K, neg_K_frac=float((B_K < 0).mean()))

    raise ValueError(mode)


def apply_downstream_gc_ggc_rc(T, stream_mc, Wm, target_blk, D, K, B_K):
    """Apply zero-drift grandchild (target_blk+1) and great-grandchild (target_blk+2) read comp."""
    rw_t = S13.clip_block_rw(T["blocks"][target_blk])
    W_D = rw_t["W"][D]
    W_K = rw_t["W"][K]
    Cov_t = stream_mc[target_blk]["Sigma_mlp_act_unbiased"]
    KK = Cov_t[np.ix_(K, K)]
    KD = Cov_t[np.ix_(K, D)]
    W_K_new = W_K + B_K @ W_D
    Cov_K_err = KD - KK @ B_K
    C_diff = W_D.T @ (Cov_K_err.T @ W_K_new)

    Wm_rc = copy.deepcopy(Wm)
    for b_dn in (target_blk + 1, target_blk + 2):
        if b_dn >= len(T["blocks"]):
            break
        rw_dn = S13.clip_block_rw(T["blocks"][b_dn])
        C_nn = stream_mc[b_dn]["Sigma_pre_mlp"].copy()
        dR = S13.mmse_stream_read_comp(rw_dn["R_eff"], C_diff, C_nn, ridge=0.10)
        S13.apply_clip_read_deltas(Wm_rc["blocks"][b_dn], np.arange(rw_dn["R_eff"].shape[0]), dR)
    return Wm_rc


def apply_per_neuron_conditional_K_rc(T, stream_mc, Wm, target_blk, D, K, wr, beta_eff):
    """Tenet #6 test: vectorized per-neuron conditional read comp on K using each neuron's true pre-GELU var."""
    if len(wr) == 0 or len(K) == 0:
        return Wm
    rw_t = S13.clip_block_rw(T["blocks"][target_blk])
    W_D = rw_t["W"][D]
    R_K = rw_t["R_eff"][K]
    s_rms = stream_mc[target_blk]["s_rms"]
    dW_P = beta_eff.T @ W_D
    var_zk = np.maximum(np.sum((R_K @ stream_mc[target_blk]["Sigma_x_hat"]) * R_K, axis=1), 1e-12)

    Wm_rc = copy.deepcopy(Wm)
    dR_K = np.zeros_like(R_K)

    off = 0
    for w in wr:
        nw = w["W"].shape[0]
        dW_w = dW_P[off:off + nw]
        off += nw
        if float(np.abs(dW_w).max()) == 0.0:
            continue
        mod = np.where(np.linalg.norm(dW_w, axis=1) > 1e-12)[0]
        if len(mod) == 0:
            continue
        diag_cov = np.maximum(np.diag(w["Cov"])[mod], 1e-12)
        m_v = max(float(np.mean(diag_cov)), 1e-12)
        W_mod_d = dW_w[mod] / s_rms
        W_mod_n = (w["W"][mod] + dW_w[mod]) / s_rms
        proj_delta = R_K @ W_mod_d.T

        H = m_v * (W_mod_n.T @ W_mod_n)
        H = 0.5 * (H + H.T)
        lam, Q = np.linalg.eigh(H)
        lam = np.maximum(lam, 0.0)
        G_rhs = -(proj_delta * diag_cov[None, :]) @ W_mod_n
        dR = ((G_rhs @ Q) / (lam[None, :] + var_zk[:, None])) @ Q.T
        dR -= dR.mean(axis=1, keepdims=True)
        dR_K += dR

    S13.apply_clip_read_deltas(Wm_rc["blocks"][target_blk], K, dR_K)
    return Wm_rc


def main():
    t0 = time.time()
    T = S13.load_clip_teacher()
    stream_mc = S13.clip_mean_cov_stream_prop(T)
    print(f"Pure-weight mean+cov stream ready in {time.time() - t0:.2f}s (DEV={S13.DEV})", flush=True)

    # Part A: Global read-write variance decomposition on Blocks 6 and 9
    audit = {
        "block_6": audit_global_read_sources(T, stream_mc, 6),
        "block_9": audit_global_read_sources(T, stream_mc, 9),
    }
    print("\n=== Part A: Global Read-Write Coverage Audit ===", flush=True)
    for bname, sh in audit.items():
        print(f"  [{bname}] {sh}", flush=True)

    # Precompute upstream writer pools & Cov_KP_full once for Block 9
    all_idx = np.arange(3072)
    pool_specs = {
        "b1": ([8], "none"),
        "recent_mlps": ([6, 7, 8], "none"),
        "all_mlps": (list(range(9)), "none"),
        "recent_plus_attn": ([6, 7, 8], "block_b"),
    }
    pre_pools = {}
    for pkey, (m_blks, a_mode) in pool_specs.items():
        wr_m = gather_upstream_pool(T, stream_mc, 9, mlp_blocks=m_blks, include_attn_mode=a_mode)
        pre_pools[pkey] = dict(wr=wr_m, Cov_KP_full=compute_Cov_KP(T, stream_mc, 9, all_idx, wr_m))

    # Evaluators: held (start=6, n=80), test start=8, start=6, start=0
    held_clip = S13.load_clip_data("held", n_photos=80)
    test_clip = S13.load_clip_data("test", n_photos=300)
    s6_held = S13.precompute_clip_stream(T, held_clip["X_img"], start_block=6)
    s8_test = S13.precompute_clip_stream(T, test_clip["X_img"], start_block=8)
    s6_test = S13.precompute_clip_stream(T, test_clip["X_img"], start_block=6)
    s0_test = S13.precompute_clip_stream(T, test_clip["X_img"], start_block=0)

    ev_held = S13.FastClipEvaluatorFull(T, s6_held, start_block=6, ref_data=held_clip, block_idx=9)
    ev_test_8 = S13.FastClipEvaluatorFull(T, s8_test, start_block=8, ref_data=test_clip, block_idx=9)
    ev_test_6 = S13.FastClipEvaluatorFull(T, s6_test, start_block=6, ref_data=test_clip, block_idx=9)
    ev_test_0 = S13.FastClipEvaluatorFull(T, s0_test, start_block=0, ref_data=test_clip, block_idx=9)
    assert ev_test_0.identity_max_kl < 1e-4 and ev_test_6.identity_max_kl < 1e-4
    print(f"Evaluators ready (id_max_kl 0/6/8 = {ev_test_0.identity_max_kl:.2e}/{ev_test_6.identity_max_kl:.2e}/{ev_test_8.identity_max_kl:.2e})", flush=True)

    Dm50, Km50 = S13.make_mag_cut_clip(T["blocks"][9], del_frac=0.50)
    br9 = S13.make_branch_ladder_cuts_clip(T, 9, 8, n_parents=24, children_per_parent=12)
    Db75, Kb75 = br9["ladder"][0.75]["D"], br9["ladder"][0.75]["K"]
    _, kl_Zh_m = ev_held.eval_model(S13.zero_clip_mlp(T, 9, Dm50))
    _, kl_Zh_b = ev_held.eval_model(S13.zero_clip_mlp(T, 9, Db75))

    print("\n=== Held-Split Selection (n=80): Global Twin+Rival Mode & k_par ===", flush=True)
    held_sel = {}
    best_cfg = None
    best_score = -1e9
    for mode in ("TwinRival_Recent_MLPs", "TwinRival_Recent_MLPs_plus_gelu_mean", "TwinRival_Recent_MLPs_Attn"):
        for k_par in (8, 16):
            recs = []
            for D_c, K_c, kl_Zh in [(Dm50, Km50, kl_Zh_m), (Db75, Kb75, kl_Zh_b)]:
                Wm, _ = build_clip_variant(T, stream_mc, 9, D_c, K_c, mode=mode, k_par=k_par, ridge_K=0.15, pre_pools=pre_pools)
                rh, _ = ev_held.eval_model(Wm)
                recs.append(1.0 - rh["kl"] / max(float(kl_Zh.mean()), 1e-12))
            avg_r = float(np.mean(recs))
            key = f"{mode}_k{k_par}"
            held_sel[key] = dict(mag50=round(recs[0], 5), br75=round(recs[1], 5), avg=round(avg_r, 5))
            print(f"  {key:<42} mag50={recs[0]*100:+5.1f}% br75={recs[1]*100:+5.1f}%", flush=True)
            if avg_r > best_score:
                best_score = avg_r
                best_cfg = dict(mode=mode, k_par=k_par, key=key)
    print(f"  -> Locked best on HELD: {best_cfg['key']}", flush=True)

    # Part B: Full Test Evaluation
    cut_list = []
    for frac in (0.10, 0.25, 0.50, 0.75, 0.90):
        Dm, Km = S13.make_mag_cut_clip(T["blocks"][9], del_frac=frac)
        cut_list.append((f"mag_{int(frac * 100)}pct", Dm, Km, [], []))
    for frac in (0.25, 0.50, 0.75, 1.00):
        c = br9["ladder"][frac]
        cut_list.append((f"br_{int(frac * 100)}pct", c["D"], c["K"], c["K_sib"], c["K_unrel"]))

    core_cuts = {"mag_25pct", "mag_50pct", "mag_75pct", "br_75pct", "br_100pct"}
    all_mlp_cuts = {"mag_50pct", "br_75pct"}
    modes_core = [
        "Tool_B_unbiased",
        "Tool_B_unbiased_plus_gelu_mean",
        "Tool_B_gelu_cov",
        "Tool_A_b1",
        "Tool_A_recent_mlps",
        "Tool_A_recent_plus_blk9_attn",
        "Unified_Recent_Convex",
        "TwinRival_Recent_MLPs",
        "TwinRival_Recent_MLPs_plus_gelu_mean",
        "TwinRival_Recent_MLPs_Attn",
    ]
    modes_light = ["Tool_B_unbiased", "Tool_A_recent_mlps", best_cfg["mode"]]
    ev8_modes = {"Tool_B_unbiased", "Tool_B_unbiased_plus_gelu_mean", "Tool_B_gelu_cov", "Tool_A_b1"}

    test_out = {}
    print("\n=== Part B: Test Split (n=300) CLIP Block 9 Global Graph & GELU Mean+Cov ===", flush=True)
    for cname, D, K, K_sib, K_unrel in cut_list:
        is_core = cname in core_cuts
        modes_use = list(modes_core) if is_core else list(modes_light)
        if cname in all_mlp_cuts:
            modes_use.append("Tool_A_all_mlps")

        Z = S13.zero_clip_mlp(T, 9, D)
        res_Z, kl_Z = ev_test_8.eval_model(Z, K=K, K_sib=K_sib, K_unrel=K_unrel)

        builds, kls = {"Z": {kk: round(vv, 5) for kk, vv in res_Z.items()}}, {"Z": kl_Z}
        saved_tr = None
        for mname in modes_use:
            Wm, info_m = build_clip_variant(T, stream_mc, 9, D, K, mode=mname,
                                            k_par=best_cfg["k_par"], ridge_K=0.15, pre_pools=pre_pools)
            ev_u = ev_test_0 if mname == "Tool_A_all_mlps" else (ev_test_8 if mname in ev8_modes else ev_test_6)
            r, kl = ev_u.eval_model(Wm, K=K, K_sib=K_sib, K_unrel=K_unrel)
            r["rec_all"] = 1.0 - r["kl"] / max(res_Z["kl"], 1e-12)
            builds[mname] = {kk: round(vv, 5) for kk, vv in r.items()}
            kls[mname] = kl
            if mname == best_cfg["mode"]:
                saved_tr = (Wm, info_m)

        Wm_tr, info_tr = saved_tr
        if is_core:
            Wm_tr_gc = apply_downstream_gc_ggc_rc(T, stream_mc, Wm_tr, 9, D, K, info_tr["B_K"])
            r_gc, kl_gc = ev_test_6.eval_model(Wm_tr_gc, K=K, K_sib=K_sib, K_unrel=K_unrel)
            r_gc["rec_all"] = 1.0 - r_gc["kl"] / max(res_Z["kl"], 1e-12)
            builds["TwinRival_plus_GC_GGC_RC"] = {kk: round(vv, 5) for kk, vv in r_gc.items()}
            kls["TwinRival_plus_GC_GGC_RC"] = kl_gc

            Wm_krc = apply_per_neuron_conditional_K_rc(T, stream_mc, Wm_tr, 9, D, K, info_tr["wr"], info_tr["beta_eff"])
            r_krc, kl_krc = ev_test_6.eval_model(Wm_krc, K=K, K_sib=K_sib, K_unrel=K_unrel)
            r_krc["rec_all"] = 1.0 - r_krc["kl"] / max(res_Z["kl"], 1e-12)
            builds["TwinRival_plus_PerNeuron_K_RC"] = {kk: round(vv, 5) for kk, vv in r_krc.items()}
            kls["TwinRival_plus_PerNeuron_K_RC"] = kl_krc

        perm_D = rng.choice(3072, len(D), replace=False)
        W_Dr = S13.clip_block_rw(T["blocks"][9])["W"][perm_D]
        Wm_rand = apply_writer_and_sibling_edits(
            T, 9, perm_D, K, info_tr["wr"], info_tr["beta_eff"], info_tr["B_K"] @ W_Dr
        )
        r_rn, kl_rn = ev_test_6.eval_model(Wm_rand, K=K, K_sib=K_sib, K_unrel=K_unrel)
        r_rn["rec_all"] = 1.0 - r_rn["kl"] / max(res_Z["kl"], 1e-12)
        builds["rand_null"] = {kk: round(vv, 5) for kk, vv in r_rn.items()}
        kls["rand_null"] = kl_rn

        boots = {
            "tr_vs_rand": S13.paired_boot_diff(kls[best_cfg["mode"]], kls["rand_null"], kl_Z),
            "tr_vs_Bunb": S13.paired_boot_diff(kls[best_cfg["mode"]], kls["Tool_B_unbiased"], kl_Z),
        }
        if is_core:
            boots["recentA_vs_b1A"] = S13.paired_boot_diff(kls["Tool_A_recent_mlps"], kls["Tool_A_b1"], kl_Z)
            boots["attnA_vs_recentA"] = S13.paired_boot_diff(kls["Tool_A_recent_plus_blk9_attn"], kls["Tool_A_recent_mlps"], kl_Z)
            boots["gc_vs_tr"] = S13.paired_boot_diff(kls["TwinRival_plus_GC_GGC_RC"], kls[best_cfg["mode"]], kl_Z)
        test_out[cname] = dict(n_deleted=len(D), builds=builds, bootstrap=boots)

        a_b1_s = f"{builds['Tool_A_b1']['rec_all']*100:+5.1f}%" if is_core else "  n/a "
        a_at_s = f"{builds['Tool_A_recent_plus_blk9_attn']['rec_all']*100:+5.1f}%" if is_core else "  n/a "
        gc_s = f"{builds['TwinRival_plus_GC_GGC_RC']['rec_all']*100:+5.1f}%" if is_core else "  n/a "
        print(
            f"  {cname:<10} (|D|={len(D):4d}): "
            f"A_b1={a_b1_s} | A_rec={builds['Tool_A_recent_mlps']['rec_all']*100:+5.1f}% | A_attn={a_at_s} "
            f"| B_unb={builds['Tool_B_unbiased']['rec_all']*100:+5.1f}% "
            f"| TR={builds[best_cfg['mode']]['rec_all']*100:+5.1f}% "
            f"| +GC={gc_s} "
            f"| drift={builds[best_cfg['mode']]['kept_all_post_drift']*100:4.2f}%",
            flush=True,
        )

    out = dict(
        checks=dict(
            clip_start0_identity_max_kl=round(ev_test_0.identity_max_kl, 8),
            clip_start6_identity_max_kl=round(ev_test_6.identity_max_kl, 8),
            clip_start8_identity_max_kl=round(ev_test_8.identity_max_kl, 8),
            dtype=str(ev_test_0.dtype),
        ),
        partA_global_audit=audit,
        best_held_config=best_cfg,
        held_selection=held_sel,
        partB_test_cuts=test_out,
        elapsed_sec=round(time.time() - t0, 2),
    )
    out_path = os.path.join(S13.OUT_DIR, "exp2_clip_global_graph.json")
    json.dump(out, open(out_path, "w"), indent=1)
    print(f"\nSaved {out_path} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

"""Experiment 1 (Session 12): Kept-Sibling Read Compensation (Backlog #1) & CLIP Biased-Gaussian Scale Fix.

Tests on CLIP ViT-B/16 (Blocks 7 and 9, 50% general cut AND 75% branch cut):
  1. Diagnostic on `held` (n=100):
     - Pure-weight biased-Gaussian `s_rms` vs actual `held` stream RMS entering block b `ln2`.
     - Upstream alignment shares across blocks (`b-1`, `b-3..b-1`, attn).
     - Parent stream SNR quantiles (`R^2 = corr(a_p, x_in . w_p)^2` — Crowded-Stream SNR Limit).
     - Multi-parent L1-split (`b-1` k=1,8 vs `b-3..b-1` k=8; Stein factor `p_fire[d]` vs `0.5`).
  2. Head-to-head Kept-Sibling Read Compensation on `test` (n=300, `start_blk = block_idx - 1`):
     - Z (deleted baseline)
     - par_rand (matched random-child null)
     - par_unproj (block b-1 multi-parent L1 k=8, biased-Gaussian scaled)
     - par_orth_local32 & par_orth_glob256 (Session 11 orthogonality baselines)
     - par_rc_treelocal_unscaled (naive unscaled tree-local — demonstrates crowding trap)
     - par_rc_treelocal_snr (exact SNR-weighted tree-local sibling-only compensation — edits ONLY K_sib!)
     - par_rc_global_snr (exact SNR-weighted global MMSE across all K) + par_rc_rand (matched-norm null)
     - par_rc_plus_attn_snr (+ SNR-weighted attention q/k/v compensation)
     - sib_fold_only (Tool B reference using centered biased Sigma_mlp_act, 0% drift)

Outputs: research/clean/neurons/out/s12/exp1_read_compensation.json
"""
import copy
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s12_common as S12  # noqa: E402
import board  # noqa: E402
import vitgen  # noqa: E402
import s4_common as S4  # noqa: E402

torch.set_grad_enabled(False)
rng = np.random.default_rng(1201)


def compute_multiparent_deltas(T, stream_info, block_idx, D, parent_blocks, k=8, use_pfire=True):
    """Pure-weight biased-Gaussian multi-parent L1 credit-split across `parent_blocks`."""
    rw_c = S12.clip_block_rw(T["blocks"][block_idx])
    s_rms = stream_info[block_idx]["s_rms"]
    p_fire_c = stream_info[block_idx]["p_fire"]
    R_D = rw_c["R_eff"][D]
    W_D = rw_c["W"][D]

    W_P_list, var_P_list = [], []
    for pb in parent_blocks:
        rw_p = S12.clip_block_rw(T["blocks"][pb])
        W_P_list.append(rw_p["W"])
        var_P_list.append(stream_info[pb]["var_a"])

    W_P = np.vstack(W_P_list)
    var_P = np.concatenate(var_P_list)
    sigma_P = np.sqrt(np.maximum(var_P, 1e-12))

    L_DP = R_D @ W_P.T
    scores = np.maximum(L_DP, 0.0) * sigma_P[None, :]

    dW_P = np.zeros_like(W_P)
    beta_P = np.zeros((len(D), W_P.shape[0]), dtype=np.float64)
    for j, d_idx in enumerate(D):
        sc = scores[j]
        if k is None or k >= W_P.shape[0]:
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
        stein_d = float(p_fire_c[d_idx]) if use_pfire else 0.5
        budget_z = (stein_d / s_rms) * float(w_s.max())
        b_s = u * budget_z / sigma_P[S]
        beta_P[j, S] = b_s
        dW_P[S] += b_s[:, None] * W_D[j][None, :]

    dW_by_blk = {}
    offset = 0
    for pb in parent_blocks:
        mp = T["blocks"][pb]["pr_w"].shape[1]
        dW_by_blk[pb] = dW_P[offset:offset + mp]
        offset += mp
    return dW_by_blk, dW_P, W_P, var_P, beta_P


def apply_parent_deltas(W_base, dW_by_blk):
    W_m = copy.deepcopy(W_base)
    for pb, dW in dW_by_blk.items():
        if float(np.abs(dW).max()) > 0.0:
            W_m["blocks"][pb]["pr_w"] = W_m["blocks"][pb]["pr_w"] + torch.as_tensor(dW.T, dtype=torch.float32)
    return W_m


@torch.no_grad()
def run_diagnostic_held(T, stream_info, block_idx, held_data, s_pre_held):
    """Held-split diagnostic (n=100): s_rms accuracy, upstream shares, parent SNR R^2, and parent scope."""
    Td = vitgen.to(T, S12.DEV)
    n = len(s_pre_held)
    start_blk = max(0, block_idx - 3)
    x_ln2_in, act_prev_list = [], []
    for i in range(0, n, 100):
        x = s_pre_held[i:i + 100].to(S12.DEV).float()
        for b in range(start_blk, block_idx):
            B_b = Td["blocks"][b]
            x = x + vitgen.attn(vitgen.norm(x, B_b["ln1"]), B_b)
            act_b = F.gelu(F.linear(vitgen.norm(x, B_b["ln2"]), B_b["fc_w"], B_b["fc_b"]))
            if b == block_idx - 1:
                act_prev_list.append(act_b.cpu())
            x = x + F.linear(act_b, B_b["pr_w"], B_b["pr_b"])
        B = Td["blocks"][block_idx]
        x = x + vitgen.attn(vitgen.norm(x, B["ln1"]), B)
        x_ln2_in.append(x.cpu())

    X_in = torch.cat(x_ln2_in)
    X_cent = X_in - X_in.mean(dim=-1, keepdim=True)
    actual_rms = float(X_cent.pow(2).mean().sqrt())
    pw_rms = stream_info[block_idx]["s_rms"]

    # Crowded-stream SNR: R^2 = corr(a_p, x_in . w_p)^2 across block b-1 parents
    act_p = torch.cat(act_prev_list).reshape(-1, 3072)[::7]
    x_s = X_in.reshape(-1, 768)[::7]
    W_prev = T["blocks"][block_idx - 1]["pr_w"].T.cpu()
    W_prev_c = W_prev - W_prev.mean(dim=-1, keepdim=True)
    proj = x_s @ W_prev_c.T
    a_c = act_p - act_p.mean(0, keepdim=True)
    p_c = proj - proj.mean(0, keepdim=True)
    den = (a_c.pow(2).sum(0).sqrt() * p_c.pow(2).sum(0).sqrt()).clamp_min(1e-12)
    r2_all = ((a_c * p_c).sum(0) / den).pow(2).numpy()

    # Pure-weight alignment shares across earlier blocks
    rw_b = S12.clip_block_rw(T["blocks"][block_idx])
    R_b = rw_b["R_eff"]
    align_shares = {}
    tot_energy = 0.0
    for ell in range(block_idx):
        rw_l = S12.clip_block_rw(T["blocks"][ell])
        sig_l = np.sqrt(stream_info[ell]["var_a"])
        E_l = float(np.sum(((R_b @ rw_l["W"].T) * sig_l[None, :]) ** 2))
        align_shares[f"blk_{ell}_mlp"] = E_l
        tot_energy += E_l
    o_w = T["blocks"][block_idx]["o_w"].double().numpy()
    E_attn = float(np.sum((R_b @ o_w) ** 2)) * 0.1
    align_shares[f"blk_{block_idx}_attn"] = E_attn
    tot_energy += E_attn
    align_pct = {k: round(v / max(tot_energy, 1e-12), 4) for k, v in align_shares.items()}

    # Parent scope & Stein factor check on held 50% cut
    D_mag, K_mag = S12.make_mag_cut_clip(T["blocks"][block_idx], del_frac=0.5)
    Z = S12.zero_clip_mlp(T, block_idx, D_mag)
    res_Z, _, _ = S12.eval_clip_multilevel(Z, s_pre_held, start_blk, held_data, block_idx, K_mag)
    scope_res = {"Z_held_kl": round(res_Z["kl"], 5)}
    for tag, pbs, kk, use_pf in [
        ("b1_k1_pfire", [block_idx - 1], 1, True),
        ("b1_k8_pfire", [block_idx - 1], 8, True),
        ("b1_k8_half", [block_idx - 1], 8, False),
        ("b3to1_k8_pfire", [block_idx - 3, block_idx - 2, block_idx - 1], 8, True),
    ]:
        pbs_valid = [p for p in pbs if p >= 0]
        dW_blk, _, _, _, _ = compute_multiparent_deltas(
            T, stream_info, block_idx, D_mag, pbs_valid, k=kk, use_pfire=use_pf
        )
        Wm = apply_parent_deltas(Z, dW_blk)
        r, _, _ = S12.eval_clip_multilevel(Wm, s_pre_held, start_blk, held_data, block_idx, K_mag)
        scope_res[tag] = dict(kl=round(r["kl"], 5), rec=round(1.0 - r["kl"] / max(res_Z["kl"], 1e-12), 4))

    return dict(
        actual_held_ln2_rms=round(actual_rms, 4),
        pure_weight_s_rms=round(pw_rms, 4),
        rms_ratio_pw_over_actual=round(pw_rms / max(actual_rms, 1e-12), 4),
        parent_stream_r2_quantiles={
            "p50": round(float(np.percentile(r2_all, 50)), 4),
            "p90": round(float(np.percentile(r2_all, 90)), 4),
            "p99": round(float(np.percentile(r2_all, 99)), 4),
        },
        b1_share=round(align_pct.get(f"blk_{block_idx - 1}_mlp", 0.0), 4),
        b3_to_1_share=round(sum(align_pct.get(f"blk_{p}_mlp", 0.0) for p in range(max(0, block_idx - 3), block_idx)), 4),
        attn_share=round(align_pct.get(f"blk_{block_idx}_attn", 0.0), 4),
        parent_scope_held=scope_res,
    )


def run_cut_comparison(T, stream_info, block_idx, test_data, s_pre_test, cut_name, D, K, K_sib, K_unrel):
    """Run all read-compensation and baseline builds on `test` starting at `block_idx - 1`."""
    start_blk = max(0, block_idx - 1)
    parent_blocks = [block_idx - 1]

    _, _, ref_acts = S12.eval_clip_multilevel(
        T, s_pre_test, start_blk, test_data, block_idx, K, K_sib=K_sib, K_unrel=K_unrel
    )
    Z = S12.zero_clip_mlp(T, block_idx, D)
    res_Z, kl_Z, _ = S12.eval_clip_multilevel(
        Z, s_pre_test, start_blk, test_data, block_idx, K, K_sib=K_sib, K_unrel=K_unrel, ref_acts=ref_acts
    )
    assert res_Z["kept_all_post_drift"] < 1e-5

    dW_blk, dW_P, W_P_orig, var_P, beta_P = compute_multiparent_deltas(
        T, stream_info, block_idx, D, parent_blocks, k=8, use_pfire=True
    )
    W_P_new = W_P_orig + dW_P

    # Matched random-child null for parent write
    m_tot = T["blocks"][block_idx]["fc_w"].shape[0]
    perm_D = rng.choice(m_tot, len(D), replace=False)
    rw_c = S12.clip_block_rw(T["blocks"][block_idx])
    dW_blk_rand = {block_idx - 1: beta_P.T @ rw_c["W"][perm_D]}

    # Orthogonality baselines
    R_K = rw_c["R_eff"][K]
    _, _, Vt_k = np.linalg.svd(R_K, full_matrices=False)
    V256 = Vt_k[:256].T
    dW_P_glob256 = dW_P - (dW_P @ V256) @ V256.T
    L_KP = R_K @ W_P_orig.T
    L_KP_abs = np.abs(L_KP)
    dW_P_loc32 = dW_P.copy()
    for p_i in np.where(np.linalg.norm(dW_P, axis=1) > 1e-12)[0]:
        top_k = np.argsort(-L_KP_abs[:, p_i])[:32]
        _, s_l, vt_l = np.linalg.svd(R_K[top_k], full_matrices=False)
        V_l = vt_l[s_l > 1e-6 * s_l[0]].T
        dW_P_loc32[p_i] = dW_P_loc32[p_i] - (dW_P_loc32[p_i] @ V_l) @ V_l.T

    # Read compensations
    s_rms = stream_info[block_idx]["s_rms"]
    Sigma_pre_mlp = stream_info[block_idx]["Sigma_pre_mlp"]
    Sigma_ln1_in = stream_info[block_idx]["Sigma_in"]
    K_sib_set = set(K_sib)
    sib_mask = np.array([k_idx in K_sib_set for k_idx in K], dtype=bool)

    dR_treelocal_unscaled = S12.tree_local_read_compensate(
        R_K, sib_mask, W_P_orig, W_P_new, L_KP, var_P, s_rms, top_m=16, unscaled=True
    )
    dR_treelocal_snr = S12.tree_local_read_compensate(
        R_K, sib_mask, W_P_orig, W_P_new, L_KP, var_P, s_rms, top_m=16, unscaled=False
    )
    dR_global_snr = S12.mmse_read_compensate_global(
        R_K, Sigma_pre_mlp, W_P_orig, W_P_new, var_P, ridge=1e-3
    )

    # Matched random-delta null for SNR read comp (same row norms as dR_global_snr)
    row_norms = np.linalg.norm(dR_global_snr, axis=1, keepdims=True)
    rand_dir = rng.normal(size=dR_global_snr.shape)
    rand_dir -= rand_dir.mean(axis=1, keepdims=True)
    rand_dir /= np.maximum(np.linalg.norm(rand_dir, axis=1, keepdims=True), 1e-12)
    dR_rand = rand_dir * row_norms

    def make_par_with_rc(dR_k, comp_attn=False):
        Wm = apply_parent_deltas(Z, dW_blk)
        S12.apply_clip_read_deltas(Wm["blocks"][block_idx], K, dR_k)
        if comp_attn:
            B = Wm["blocks"][block_idx]
            g1 = B["ln1"]["g"].detach().double().cpu().numpy()
            b1 = B["ln1"]["b"].detach().double().cpu().numpy()
            g1_safe = np.where(np.abs(g1) > 1e-4, g1, np.where(g1 >= 0, 1e-4, -1e-4))
            for key_w, key_b in (("q_w", "q_b"), ("k_w", "k_b"), ("v_w", "v_b")):
                W_mat = B[key_w].detach().double().cpu().numpy()
                R_att = W_mat * g1[None, :]
                R_att_c = R_att - R_att.mean(axis=1, keepdims=True)
                dR_att = S12.mmse_read_compensate_global(
                    R_att_c, Sigma_ln1_in, W_P_orig, W_P_new, var_P, ridge=1e-3
                )
                dW_att = dR_att / g1_safe[None, :]
                B[key_w] = B[key_w] + torch.as_tensor(dW_att, dtype=B[key_w].dtype)
                B[key_b] = B[key_b] - torch.as_tensor(dW_att @ b1, dtype=B[key_b].dtype)
        return Wm

    # Tool B kept-sibling fold using centered biased Sigma_mlp_act (0% drift)
    Sigma_mlp = stream_info[block_idx]["Sigma_mlp_act"]
    K_KK = Sigma_mlp[np.ix_(K, K)]
    tr_KK = float(np.trace(K_KK)) / max(len(K), 1)
    beta_sib = np.linalg.solve(K_KK + 0.15 * tr_KK * np.eye(len(K)), Sigma_mlp[np.ix_(K, D)]).T
    Wm_sib = copy.deepcopy(Z)
    Wm_sib["blocks"][block_idx]["pr_w"][:, torch.as_tensor(K, dtype=torch.long)] += torch.as_tensor(
        rw_c["W"][D].T @ beta_sib, dtype=torch.float32
    )

    cands = [
        ("Z", Z),
        ("par_rand", apply_parent_deltas(Z, dW_blk_rand)),
        ("par_unproj", apply_parent_deltas(Z, dW_blk)),
        ("par_orth_local32", apply_parent_deltas(Z, {block_idx - 1: dW_P_loc32})),
        ("par_orth_glob256", apply_parent_deltas(Z, {block_idx - 1: dW_P_glob256})),
        ("par_rc_treelocal_unscaled", make_par_with_rc(dR_treelocal_unscaled)),
        ("par_rc_treelocal_snr", make_par_with_rc(dR_treelocal_snr)),
        ("par_rc_global_snr", make_par_with_rc(dR_global_snr)),
        ("par_rc_plus_attn_snr", make_par_with_rc(dR_global_snr, comp_attn=True)),
        ("par_rc_rand", make_par_with_rc(dR_rand)),
        ("sib_fold_only", Wm_sib),
    ]

    builds, kls = {}, {}
    for tag, bm in cands:
        r, kl, _ = S12.eval_clip_multilevel(
            bm, s_pre_test, start_blk, test_data, block_idx, K, K_sib=K_sib, K_unrel=K_unrel, ref_acts=ref_acts
        )
        r["rec_all"] = 1.0 - r["kl"] / max(res_Z["kl"], 1e-12)
        builds[tag] = {kk: round(vv, 5) for kk, vv in r.items()}
        kls[tag] = kl

    boots = {
        "unproj_vs_rand": S4.paired_boot_diff(kls["par_unproj"], kls["par_rand"], kl_Z),
        "treelocal_snr_vs_unproj": S4.paired_boot_diff(kls["par_rc_treelocal_snr"], kls["par_unproj"], kl_Z),
        "global_snr_vs_unproj": S4.paired_boot_diff(kls["par_rc_global_snr"], kls["par_unproj"], kl_Z),
        "global_snr_vs_rc_rand": S4.paired_boot_diff(kls["par_rc_global_snr"], kls["par_rc_rand"], kl_Z),
        "global_snr_vs_orth256": S4.paired_boot_diff(kls["par_rc_global_snr"], kls["par_orth_glob256"], kl_Z),
    }

    print(f"\n=== Exp 1: Block {block_idx} [{cut_name}] (|D|={len(D)}, |K_sib|={len(K_sib)}, |K_unrel|={len(K_unrel)}) ===", flush=True)
    for tag, r in builds.items():
        print(
            f"  {tag:<26} KL={r['kl']:.4f} rec={r['rec_all']*100:+6.2f}% top1={r['top1']:.3f} "
            f"| sib={r['kept_sib_post_drift']*100:5.2f}% unrel={r['kept_unrel_post_drift']*100:5.2f}% "
            f"attn={r['attn_drift']*100:4.2f}% gc={r['gc_drift']*100:5.2f}% ggc={r['ggc_drift']*100:5.2f}%",
            flush=True,
        )
    print(f"  CI unproj vs rand:       {boots['unproj_vs_rand']}", flush=True)
    print(f"  CI treelocal_snr vs unp: {boots['treelocal_snr_vs_unproj']}", flush=True)
    print(f"  CI global_snr vs unp:    {boots['global_snr_vs_unproj']}", flush=True)

    return dict(
        n_deleted=len(D), n_kept=len(K), n_k_sib=len(K_sib), n_k_unrel=len(K_unrel),
        builds=builds, bootstrap=boots,
    )


def main():
    T = board.clip_teacher()
    held_diag = S12.load_clip_data("held", n_photos=100)
    test_data = S12.load_clip_data("test", n_photos=300)

    s0_test = S12.precompute_clip_stream(T, test_data["X_img"], start_block=0)
    _, K_all = S12.make_mag_cut_clip(T["blocks"][9], del_frac=0.0)
    res_id, kl_id, _ = S12.eval_clip_multilevel(T, s0_test, 0, test_data, 9, K_all)
    assert float(kl_id.max()) < 1e-3, f"CLIP identity failed: {kl_id.max()}"

    stream_info = S12.clip_pure_weight_stream_cov(T)
    out = {
        "checks": {"identity_max_kl": round(float(kl_id.max()), 7), "identity_top1": round(res_id["top1"], 4)},
        "blocks": {},
    }

    for block_idx in (7, 9):
        s_pre_held = S12.precompute_clip_stream(T, held_diag["X_img"], start_block=max(0, block_idx - 3))
        diag = run_diagnostic_held(T, stream_info, block_idx, held_diag, s_pre_held)
        assert diag["rms_ratio_pw_over_actual"] < 2.0, f"s_rms ratio too high: {diag['rms_ratio_pw_over_actual']}"

        print(f"\n=== Diagnostic Held (Block {block_idx}) ===", flush=True)
        print(
            f"  s_rms: pure_weight={diag['pure_weight_s_rms']:.3f} vs held={diag['actual_held_ln2_rms']:.3f} "
            f"(ratio={diag['rms_ratio_pw_over_actual']:.3f})",
            flush=True,
        )
        print(f"  Parent SNR R^2 quantiles: {diag['parent_stream_r2_quantiles']}", flush=True)
        print(
            f"  Upstream shares: b-1={diag['b1_share']*100:.1f}%, b-3..b-1={diag['b3_to_1_share']*100:.1f}%, "
            f"attn={diag['attn_share']*100:.1f}%",
            flush=True,
        )
        print(f"  Held scope: {diag['parent_scope_held']}", flush=True)

        s_pre_test = S12.precompute_clip_stream(T, test_data["X_img"], start_block=block_idx - 1)

        # Cut A: 50% general magnitude cut
        D50, K50 = S12.make_mag_cut_clip(T["blocks"][block_idx], del_frac=0.5)
        _, dW_P50, W_P50, _, _ = compute_multiparent_deltas(T, stream_info, block_idx, D50, [block_idx - 1], k=8)
        rw_c = S12.clip_block_rw(T["blocks"][block_idx])
        mod_mask = np.linalg.norm(dW_P50, axis=1) > 1e-12
        sib_score = np.abs(rw_c["R_eff"][K50] @ W_P50[mod_mask].T).max(axis=1) if np.any(mod_mask) else np.zeros(len(K50))
        q_hi, q_lo = np.percentile(sib_score, 75), np.percentile(sib_score, 25)
        K50_sib = [K50[i] for i in range(len(K50)) if sib_score[i] >= q_hi]
        K50_unrel = [K50[i] for i in range(len(K50)) if sib_score[i] <= q_lo]

        res_mag50 = run_cut_comparison(
            T, stream_info, block_idx, test_data, s_pre_test, "mag_50pct", D50, K50, K50_sib, K50_unrel
        )

        # Cut B: 75% branch cut
        br = S12.make_branch_ladder_cuts_clip(T, block_idx, block_idx - 1, n_parents=24, children_per_parent=12)
        c75 = br["ladder"][0.75]
        res_br75 = run_cut_comparison(
            T, stream_info, block_idx, test_data, s_pre_test, "branch_75pct",
            c75["D"], c75["K"], c75["K_sib"], c75["K_unrel"],
        )

        out["blocks"][f"block_{block_idx}"] = dict(
            diagnostic_held=diag,
            mag_50pct=res_mag50,
            branch_75pct=res_br75,
        )

    out_path = os.path.join(S12.OUT_DIR, "exp1_read_compensation.json")
    json.dump(out, open(out_path, "w"), indent=1)
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()

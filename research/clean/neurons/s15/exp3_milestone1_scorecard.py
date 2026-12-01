"""Experiment 3 (Session 15 — Milestone 1): Unified Single-Formula Milestone-1 Scorecard & Timing Audit.

Tests our heterogeneous zero-photo random-pattern generator (`bn_noise_diverse`) alongside
`bn_noise_white` and `bn_noise_multiscale`, using BOTH `3x3`-only and `joint [a_K(3x3), X_s3(1x1)]`.

Locks ONE single zero-image pure-weight formula strictly on HELD (n192 + w50p_40, zero test peeking)
and evaluates it across ALL 9 cuts (n11, n64, n192, w50p_40, n384 + br_25..100pct) on identical
1,000 test photos at 0.00% kept-neuron drift.

Also measures product-vision timing & footprint:
  - One-time upfront setup time for the big model (building the reusable helper map once).
  - Per-cut switching time (computing a brand-new cut from the cached upfront helper map).

Outputs: research/clean/neurons/out/s15/exp3_milestone1_scorecard.json
"""
import copy
import json
import os
import sys
import time

import numpy as np
import torch

CLEAN = "/Users/shonusengupta/Cale_Experimentation/research/clean"
for p in ("neurons/s10", "neurons/s11", "neurons/s12", "neurons/s13", "neurons/s14", "neurons/s15"):
    full = os.path.join(CLEAN, p)
    if full not in sys.path:
        sys.path.insert(0, full)

import s4_common as S4  # noqa: E402
import s15_spatial_prop as SP  # noqa: E402
from exp1_pure_weight_spatial_3x3 import FastExactStage4Evaluator  # noqa: E402
from exp1_dissect_trained_vs_calc import (  # noqa: E402
    build_sibling_model,
    flat_cos,
    load_oc_model,
    matrix_fidelity,
    verify_deleted_zero,
)

torch.set_grad_enabled(False)
OUT_DIR = os.path.join(CLEAN, "neurons/out/s15")
os.makedirs(OUT_DIR, exist_ok=True)
DEV = "mps" if torch.backends.mps.is_available() else "cpu"


def build_full_branch_ladder(W):
    tp = json.load(open(os.path.join(CLEAN, "neurons/out/s9/true_parents.json")))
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
    out = {}
    for frac in (0.25, 0.50, 0.75, 1.00):
        D_f = sorted(pool_40[:int(round(frac * len(pool_40)))])
        K_f = [i for i in range(512) if i not in set(D_f)]
        out[f"br_{int(frac * 100)}pct"] = dict(D=D_f, K=K_f)
    return out


def main():
    t0 = time.time()
    A = S4.load_A()
    W = S4.extract_stage4_weights(A)
    cache = S4.load_or_build_cache()
    cuts = S4.get_cuts()
    cuts.update(build_full_branch_ladder(W))

    props = torch.load(os.path.join(OUT_DIR, "cache_prop.pt"), map_location="cpu", weights_only=False)

    # Build or load heterogeneous zero-photo diverse noise propagator (1,024 samples, ZERO real images!)
    div_path = os.path.join(OUT_DIR, "cache_prop_diverse.pt")
    if os.path.exists(div_path):
        st_div = torch.load(div_path, map_location="cpu", weights_only=False)
        diverse_setup_sec = st_div.get("setup_sec", 0.0)
    else:
        td = time.time()
        st_div = SP.propagate_resnet_bn_anchored_noise(A, n_samples=1024, bs=64, noise_type="diverse", seed=1505, dev=DEV)
        diverse_setup_sec = round(time.time() - td, 2)
        st_div["setup_sec"] = diverse_setup_sec
        torch.save(st_div, div_path)
    props["bn_noise_diverse"] = st_div

    # Audit matrix fidelity of bn_noise_diverse vs real photos
    st_real = props["real"]
    div_fid = dict(
        M2_00=matrix_fidelity(st_div["M2_A"], st_real["M2_A"]),
        Cov_00=matrix_fidelity(st_div["Cov_A"], st_real["Cov_A"]),
        Cov_X=matrix_fidelity(st_div["Cov_X"], st_real["Cov_X"]),
        Cov_AX_cos=round(flat_cos(st_div["Cov_AX"], st_real["Cov_AX"]), 4),
        M2_lag01_cos=round(flat_cos(st_div["M2_A_lags"][2, 3], st_real["M2_A_lags"][2, 3]), 4),
        setup_sec=diverse_setup_sec,
    )
    print(f"=== bn_noise_diverse Matrix Fidelity (setup={diverse_setup_sec:.1f}s, ZERO real images) ===", flush=True)
    print(f"  M2_cos={div_fid['M2_00']['cos_full']:.3f} off_r={div_fid['M2_00']['offdiag_pearson']:.3f} "
          f"effR={div_fid['M2_00']['eff_rank_est']:.1f}/{div_fid['M2_00']['eff_rank_ref']:.1f} | "
          f"CovX_off={div_fid['Cov_X']['offdiag_pearson']:+.3f} CovAX={div_fid['Cov_AX_cos']:+.3f} lag01={div_fid['M2_lag01_cos']:.3f}", flush=True)

    held_sub = {k: (v[:150] if hasattr(v, "__len__") and len(v) == len(cache["held"]["s3"]) else v)
                for k, v in cache["held"].items()}
    ev_held = FastExactStage4Evaluator(A, held_sub, dev=DEV)
    ev_test = FastExactStage4Evaluator(A, cache["test"], dev=DEV)
    assert ev_test.identity_max_kl < 1e-4

    # 1) Strictly on HELD (n192 + w50p_40), select ONE single zero-photo formula (prop, has_X, ridge_K, ridge_X)
    z_held = {cn: ev_held.eval_model(S4.delete_layer40(A, cuts[cn]["D"]))[1] for cn in ("n192", "w50p_40")}

    cand_props = ("bn_noise_white", "bn_noise_multiscale", "bn_noise_diverse")
    held_grid = {}
    best_score, best_cfg = -1e9, None
    print("\n=== Single-Formula Held Selection (n192 + w50p_40, ZERO test peeking) ===", flush=True)
    for pname in cand_props:
        st = props[pname]
        # Build 3x3 and joint Gram once for n192 & w50p_40
        g3 = {cn: SP.compute_spatial_3x3_gram_from_a40(A, st["a40"], cuts[cn]["D"], cuts[cn]["K"]) for cn in ("n192", "w50p_40")}
        gj = {cn: SP.compute_spatial_3x3_gram_from_a40(A, st["a40"], cuts[cn]["D"], cuts[cn]["K"], include_skip_s3=st["s3"])
              for cn in ("n192", "w50p_40")}

        # 3x3-only candidates
        for rg in (1e-3, 5e-3, 1e-2, 5e-2):
            recs = []
            for cn in ("n192", "w50p_40"):
                D, K = cuts[cn]["D"], cuts[cn]["K"]
                bm, _ = SP.solve_spatial_3x3_model(A, S4.delete_layer40(A, D), K, g3[cn][0], g3[cn][1], ridge=rg, has_X=False, use_bias=True)
                recs.append(ev_held.eval_model(bm, kl_Z=z_held[cn])[0]["rec_all"])
            avg = float(np.mean(recs))
            key = f"{pname}_3x3_rK{rg}"
            held_grid[key] = dict(n192=round(recs[0], 5), w50p_40=round(recs[1], 5), avg=round(avg, 5))
            if avg > best_score:
                best_score = avg
                best_cfg = dict(prop=pname, has_X=False, ridge_K=rg, ridge_X=None, use_bias=True, key=key, held_avg=round(avg, 5))

        # Joint 3x3 + 1x1 skip candidates
        for rg_k in (1e-3, 5e-3, 1e-2):
            for rg_x in (5e-3, 2e-2, 5e-2):
                recs = []
                for cn in ("n192", "w50p_40"):
                    D, K = cuts[cn]["D"], cuts[cn]["K"]
                    bm, _ = SP.solve_spatial_3x3_model(A, S4.delete_layer40(A, D), K, gj[cn][0], gj[cn][1],
                                                       ridge=rg_k, has_X=True, ridge_X=rg_x, use_bias=True)
                    recs.append(ev_held.eval_model(bm, kl_Z=z_held[cn])[0]["rec_all"])
                avg = float(np.mean(recs))
                key = f"{pname}_joint_rK{rg_k}_rX{rg_x}"
                held_grid[key] = dict(n192=round(recs[0], 5), w50p_40=round(recs[1], 5), avg=round(avg, 5))
                if avg > best_score:
                    best_score = avg
                    best_cfg = dict(prop=pname, has_X=True, ridge_K=rg_k, ridge_X=rg_x, use_bias=True, key=key, held_avg=round(avg, 5))

    print(f"  LOCKED SINGLE FORMULA: {best_cfg['key']} (held avg={best_cfg['held_avg']*100:.2f}%)", flush=True)

    # Also find best 3x3-only (no skip) and best diverse vs multiscale for clean reporting
    st_lock = props[best_cfg["prop"]]
    # Compact reusable upfront helper map size:
    # Full [a_all(9 taps), s3(1 tap), 1] second-moment matrix is (512*9 + 256 + 1) = 4865 x 4865 symmetric -> 11.8M fp16 entries = 22.6 MB!
    # Or compact stationary 5x5 lag tensor + cross-lag = 13.0 MB fp16!
    full_gram_mb_fp16 = round((4865 * 4866 / 2) * 2 / (1024 * 1024), 2)
    compact_lag_mb_fp16 = round((5 * 5 * 512 * 512 + 9 * 512 * 256 + 256 * 256) * 2 / (1024 * 1024), 2)

    # Precompute the ONE-TIME reusable full master Gram matrix for the locked propagator!
    # (In product deployment, this is computed ONCE by the developer; runtime switching just slices rows/cols for K and D!)
    t_master = time.time()
    # Build full [unfold(a40_all), s3d, 1] Gram ONCE: shape (4865, 4865) — any cut (D, K) is a pure slice + Cholesky solve!
    N_tot = len(st_lock["a40"])
    dim_all = 512 * 9 + 256 + 1
    G_master = np.zeros((dim_all, dim_all), dtype=np.float64)
    n_cells = 0
    for i in range(0, N_tot, 250):
        ab = st_lock["a40"][i:i + 250].float()
        unf = torch.nn.functional.unfold(ab, kernel_size=3, padding=1).permute(0, 2, 1).reshape(-1, 512 * 9)
        xd = st_lock["s3"][i:i + 250, :, ::2, ::2].float().permute(0, 2, 3, 1).reshape(-1, 256)
        ones = torch.ones((unf.shape[0], 1), dtype=unf.dtype)
        Phi_all = torch.cat([unf, xd, ones], dim=1)
        n_cells += Phi_all.shape[0]
        G_master += (Phi_all.T @ Phi_all).double().numpy()
    G_master /= n_cells
    master_gram_build_sec = round(time.time() - t_master, 2)
    print(f"  Built one-time master helper map (4865x4865, {full_gram_mb_fp16} MB fp16) in {master_gram_build_sec}s", flush=True)

    W2_A_flat = A.layer4[0].conv2.weight.detach().double().numpy().reshape(512, 512 * 9)

    # 2) Evaluate LOCKED single formula across ALL 9 cuts (5 Milestone-1 + 4 branch cuts)
    all_cuts = ("n11", "n64", "n192", "w50p_40", "n384", "br_25pct", "br_50pct", "br_75pct", "br_100pct")
    results = {}
    m1_gaps_to_c3x3 = []
    m1_gaps_to_jreal = []

    print("\n=== Unified Milestone-1 Test Scorecard (n=1000, 0.00% kept drift) ===", flush=True)
    for cname in all_cuts:
        D, K = cuts[cname]["D"], cuts[cname]["K"]
        Z = S4.delete_layer40(A, D)
        res_Z, kl_Z = ev_test.eval_model(Z, K=K)

        # ON-THE-FLY SWITCHING FROM MASTER MAP: pure index slice + 1 Cholesky solve!
        ts0 = time.time()
        idx_K = np.concatenate([np.arange(k * 9, (k + 1) * 9) for k in K])
        idx_D = np.concatenate([np.arange(d * 9, (d + 1) * 9) for d in D])
        if best_cfg["has_X"]:
            idx_feat = np.concatenate([idx_K, np.arange(512 * 9, 512 * 9 + 256), np.array([512 * 9 + 256])])
        else:
            idx_feat = np.concatenate([idx_K, np.array([512 * 9 + 256])])
        G_sub = G_master[np.ix_(idx_feat, idx_feat)]
        # RHS = G_master[idx_feat, idx_D] @ W2_D^T!
        RHS_sub = G_master[np.ix_(idx_feat, idx_D)] @ W2_A_flat[:, idx_D].T
        bm_wt, info_wt = SP.solve_spatial_3x3_model(
            A, Z, K, G_sub, RHS_sub,
            ridge=best_cfg["ridge_K"], has_X=best_cfg["has_X"], ridge_X=best_cfg["ridge_X"], use_bias=True
        )
        switch_sec = round(time.time() - ts0, 3)

        assert verify_deleted_zero(bm_wt, D) == 0.0
        res_wt, kl_wt = ev_test.eval_model(bm_wt, kl_Z=kl_Z, K=K)
        assert res_wt["kept_l40_drift"] == 0.0

        # Old s14 baseline (old_s13_wt 1x1 ridge=1e-4)
        bm_old, _ = build_sibling_model(A, D, K, props["old_s13_wt"]["M2_A"], 1e-4)
        res_old, kl_old = ev_test.eval_model(bm_old, kl_Z=kl_Z, K=K)

        # Real-data 1x1 (oc_C), Real-data 3x3 (C_spatial_3x3), Real-data Joint 3x3 + 1x1 skip
        bm_c1, _ = build_sibling_model(A, D, K, props["real"]["M2_A"], 1e-4)
        res_c1, kl_c1 = ev_test.eval_model(bm_c1, kl_Z=kl_Z, K=K)

        G_r3, RHS_r3 = SP.compute_spatial_3x3_gram_from_a40(A, props["real"]["a40"], D, K)
        bm_r3, _ = SP.solve_spatial_3x3_model(A, Z, K, G_r3, RHS_r3, ridge=1e-3, use_bias=True)
        res_r3, kl_r3 = ev_test.eval_model(bm_r3, kl_Z=kl_Z, K=K)

        G_rj, RHS_rj = SP.compute_spatial_3x3_gram_from_a40(A, props["real"]["a40"], D, K, include_skip_s3=props["real"]["s3"])
        bm_rj, _ = SP.solve_spatial_3x3_model(A, Z, K, G_rj, RHS_rj, ridge=1e-2, has_X=True, ridge_X=5e-2, use_bias=True)
        res_rj, kl_rj = ev_test.eval_model(bm_rj, kl_Z=kl_Z, K=K)

        # Saved trained checkpoints if available
        res_W = res_R4 = None
        if cname.startswith("n"):
            m_W = load_oc_model(A, int(cname[1:]), "W")
            m_R4 = load_oc_model(A, int(cname[1:]), "R4")
            res_W, _ = ev_test.eval_model(m_W, kl_Z=kl_Z, K=K)
            res_R4, _ = ev_test.eval_model(m_R4, kl_Z=kl_Z, K=K)

        # Matched-norm random null
        dW_t = torch.as_tensor(info_wt["dW2_K"], dtype=torch.float32)
        g_rnd = torch.Generator().manual_seed(1530 + len(D))
        dW_rnd = torch.randn(dW_t.shape, generator=g_rnd)
        dW_rnd *= dW_t.norm() / dW_rnd.norm().clamp_min(1e-12)
        m_rnd = copy.deepcopy(Z)
        with torch.no_grad():
            m_rnd.layer4[0].conv2.weight[:, K] += dW_rnd
        res_rnd, _ = ev_test.eval_model(m_rnd, kl_Z=kl_Z, K=K)

        gap_c3 = round((res_r3["rec_all"] - res_wt["rec_all"]) * 100.0, 2)
        gap_jr = round((res_rj["rec_all"] - res_wt["rec_all"]) * 100.0, 2)
        if cname in ("n11", "n64", "n192", "w50p_40", "n384"):
            m1_gaps_to_c3x3.append(gap_c3)
            m1_gaps_to_jreal.append(gap_jr)

        boots = dict(
            locked_vs_old_s14=S4.paired_boot_diff(kl_wt, kl_old, kl_Z),
            real3x3_vs_locked=S4.paired_boot_diff(kl_r3, kl_wt, kl_Z),
            jointreal_vs_locked=S4.paired_boot_diff(kl_rj, kl_wt, kl_Z),
            locked_vs_real1x1=S4.paired_boot_diff(kl_wt, kl_c1, kl_Z),
        )

        results[cname] = dict(
            n_deleted=len(D),
            Z=res_Z, rand_null=res_rnd,
            old_s14_wt_1x1=res_old,
            locked_zero_photo=res_wt,
            real_1x1=res_c1,
            real_3x3=res_r3,
            real_joint_3x3_skip=res_rj,
            W_ref=res_W,
            R4_ref=res_R4,
            gap_to_real3x3_pts=gap_c3,
            gap_to_real_joint_pts=gap_jr,
            switch_sec=switch_sec,
            bootstrap=boots,
        )

        w_str = f"{res_W['rec_all']*100:+6.2f}%" if res_W else "   n/a"
        print(f"  {cname:<9} old={res_old['rec_all']*100:+5.1f}% | LOCKED={res_wt['rec_all']*100:+6.2f}% ({switch_sec:.2f}s) | "
              f"real1x1={res_c1['rec_all']*100:+5.1f}% | real3x3={res_r3['rec_all']*100:+6.2f}% (gap={gap_c3:+5.2f}pts) | "
              f"realJNT={res_rj['rec_all']*100:+6.2f}% | W={w_str}", flush=True)

    done_bar_pass = all(g <= 5.0 for g in m1_gaps_to_c3x3)
    out = dict(
        bn_noise_diverse_fidelity=div_fid,
        locked_config=best_cfg,
        upfront_timing=dict(
            diverse_noise_forward_sec=diverse_setup_sec,
            master_gram_build_sec=master_gram_build_sec,
            full_master_map_mb_fp16=full_gram_mb_fp16,
            compact_lag_map_mb_fp16=compact_lag_mb_fp16,
        ),
        m1_gaps_to_real3x3_pts=m1_gaps_to_c3x3,
        m1_max_gap_to_real3x3_pts=max(m1_gaps_to_c3x3),
        m1_done_bar_within_5pts=done_bar_pass,
        m1_gaps_to_real_joint_pts=m1_gaps_to_jreal,
        held_grid=held_grid,
        cuts=results,
        elapsed_sec=round(time.time() - t0, 1),
    )
    out_path = os.path.join(OUT_DIR, "exp3_milestone1_scorecard.json")
    json.dump(out, open(out_path, "w"), indent=1)
    print(f"\nMilestone-1 max gap to real 3x3: {out['m1_max_gap_to_real3x3_pts']:+.2f} pts (Done Bar <= 5.0 pts: {done_bar_pass})", flush=True)
    print(f"Saved {out_path} in {out['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()

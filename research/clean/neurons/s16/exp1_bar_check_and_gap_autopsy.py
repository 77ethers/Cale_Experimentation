"""Phase 1 (Session 16 — Milestone 1):
  Check 1A: Oracle-Map Milestone-1 Bar Check (does Stage-1 joint [3x3 + skip] wiring math
            ALREADY leave ONLY child-frequency tuning when given an oracle co-firing map?)
  Check 1B: Fast PSD-Safe Matrix-Surgery Autopsy of `bn_noise_multiscale` vs. `real` G_master
            (pinpoints which exact ingredient owns the 7-12 pt zero-photo gap in <20s).

Strict Milestone-1 scope: ResNet-18 Stage-4 layer4.0 single-layer cuts ONLY, 0.00% kept drift.
Outputs: research/clean/neurons/out/s16/exp1_bar_and_autopsy.json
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
for p in ("neurons/s10", "neurons/s11", "neurons/s12", "neurons/s13", "neurons/s14", "neurons/s15", "neurons/s16"):
    full = os.path.join(CLEAN, p)
    if full not in sys.path:
        sys.path.insert(0, full)

import s4_common as S4  # noqa: E402
import cut_config as CC  # noqa: E402
from exp1_pure_weight_spatial_3x3 import FastExactStage4Evaluator  # noqa: E402
from exp1_dissect_trained_vs_calc import load_oc_model, verify_deleted_zero, flat_cos  # noqa: E402
from exp2_train_from_calc import apply_bn2_eval, fast_stage4_forward, precompute_l40_write_cache  # noqa: E402
from exp3_milestone1_scorecard import build_full_branch_ladder  # noqa: E402

torch.set_grad_enabled(True)
OUT_DIR = os.path.join(CLEAN, "neurons/out/s16")
os.makedirs(OUT_DIR, exist_ok=True)
DEV = "mps" if torch.backends.mps.is_available() else "cpu"


# ===========================================================================
# Training helper for Check 1A: Joint Child-Frequency Tuning vs Free Training
# ===========================================================================
def train_joint_stage4(
    A, D, K, pre_tr, zA_tr, pre_he, zA_he, pre_te, zA_te, lab_te, kl_Z_te,
    mode, init_dW2=None, init_dSKIP=None, init_bn2_b=None, bases=None,
    steps=160, bs=32, lr=3e-2, lr_skip=3e-5, lr_bn=3e-4, seed=1610,
):
    """Fast exact Stage-4 write training on identical editable set:
       layer4.0.conv2[:, K] + layer4.0.downsample[0] + layer4.0.bn2.
    """
    torch.set_grad_enabled(True)
    b0 = A.layer4[0]
    b1 = copy.deepcopy(A.layer4[1]).to(DEV).eval()
    pool = A.avgpool.to(DEV)
    fc = copy.deepcopy(A.fc).to(DEV).eval()
    for p in list(b1.parameters()) + list(fc.parameters()):
        p.requires_grad_(False)

    bn2_rm = b0.bn2.running_mean.detach().to(DEV).float()
    bn2_rv = b0.bn2.running_var.detach().to(DEV).float()
    bn2_eps = float(b0.bn2.eps)
    bn2_w0 = b0.bn2.weight.detach().to(DEV).float()
    bn2_b0 = b0.bn2.bias.detach().to(DEV).float()

    if mode in ("child_freq_only", "child_freq_plus_bn2"):
        bases_t = dict(
            B_K_mat=torch.as_tensor(bases["B_K_mat"], dtype=torch.float32, device=DEV),
            B_X_mat=torch.as_tensor(bases["B_X_mat"], dtype=torch.float32, device=DEV) if bases["B_X_mat"] is not None else None,
            child_bias=torch.as_tensor(bases["child_bias"], dtype=torch.float32, device=DEV),
            W2_D_flat=torch.as_tensor(bases["W2_D_flat"], dtype=torch.float32, device=DEV),
            s2_np=torch.as_tensor(bases["s2_np"], dtype=torch.float32, device=DEV),
            zero_skip=torch.zeros((256, 512), dtype=torch.float32, device=DEV),
            nK=bases["nK"],
            nD=bases["nD"],
        )
        p_s = torch.ones(len(D), dtype=torch.float32, device=DEV, requires_grad=True)
        train_bn = (mode == "child_freq_plus_bn2")
        p_bnw = bn2_w0.clone().requires_grad_(train_bn)
        p_bnb_delta = torch.zeros(512, dtype=torch.float32, device=DEV, requires_grad=train_bn)
        params = [dict(params=[p_s], lr=lr)]
        if train_bn:
            params.append(dict(params=[p_bnw, p_bnb_delta], lr=lr_bn))
    elif mode == "free_joint":
        p_dW = torch.as_tensor(init_dW2, dtype=torch.float32, device=DEV).clone().requires_grad_(True)
        p_dX = torch.as_tensor(init_dSKIP, dtype=torch.float32, device=DEV).clone().requires_grad_(True)
        p_bnw = bn2_w0.clone().requires_grad_(True)
        p_bnb = torch.as_tensor(init_bn2_b, dtype=torch.float32, device=DEV).clone().requires_grad_(True)
        params = [
            dict(params=[p_dW], lr=lr),
            dict(params=[p_dX], lr=lr_skip),
            dict(params=[p_bnw, p_bnb], lr=lr_bn),
        ]
    else:
        raise ValueError(mode)

    opt = torch.optim.AdamW(params, weight_decay=0.0)
    g = torch.Generator().manual_seed(seed)

    def current_tensors():
        if mode in ("child_freq_only", "child_freq_plus_bn2"):
            dW, dX, db = CC.contract_per_child_bases_torch(bases_t, p_s)
            return dW, dX, p_bnw, bn2_b0 + db + p_bnb_delta
        return p_dW, p_dX, p_bnw, p_bnb

    @torch.no_grad()
    def eval_split(pre, zA, n_use, dW, dX, bnw, bnb):
        zs = []
        for i in range(0, n_use, 250):
            sl = slice(i, min(i + 250, n_use))
            zs.append(fast_stage4_forward(b1, pool, fc, pre, sl, dW, dX, bnw, bnb, bn2_rm, bn2_rv, bn2_eps).cpu())
        z = torch.cat(zs)
        kl = S4.kl_rows(zA[:n_use], z).numpy().astype(np.float64)
        return kl, z

    he_n = min(400, len(zA_he))
    te_n = len(zA_te)

    with torch.no_grad():
        dW0, dX0, bnw0, bnb0 = current_tensors()
        kl_h0, _ = eval_split(pre_he, zA_he, he_n, dW0, dX0, bnw0, bnb0)
        best_he = float(kl_h0.mean())
        best_step = 0
        best_pack = (dW0.detach().cpu().clone(), dX0.detach().cpu().clone(), bnw0.detach().cpu().clone(), bnb0.detach().cpu().clone())
        best_s = p_s.detach().cpu().numpy().copy() if mode != "free_joint" else None

    warm = max(5, steps // 10)
    base_lrs = [gr["lr"] for gr in opt.param_groups]
    eval_every = max(40, steps // 4)

    for step in range(1, steps + 1):
        f_lr = (step / warm) if step <= warm else 0.5 * (1.0 + math.cos(math.pi * (step - warm) / max(steps - warm, 1)))
        for gr, blr in zip(opt.param_groups, base_lrs):
            gr["lr"] = blr * max(f_lr, 0.05)

        idx = torch.randint(0, len(zA_tr), (bs,), generator=g)
        dW, dX, bnw, bnb = current_tensors()
        zm = fast_stage4_forward(b1, pool, fc, pre_tr, idx, dW, dX, bnw, bnb, bn2_rm, bn2_rv, bn2_eps)
        loss = S4.kl_rows(zA_tr[idx].to(DEV).float(), zm).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

        if step % eval_every == 0 or step == steps:
            with torch.no_grad():
                dWe, dXe, bnwe, bnbe = current_tensors()
                kl_h, _ = eval_split(pre_he, zA_he, he_n, dWe, dXe, bnwe, bnbe)
                mh = float(kl_h.mean())
                if mh < best_he:
                    best_he = mh
                    best_step = step
                    best_pack = (dWe.detach().cpu().clone(), dXe.detach().cpu().clone(), bnwe.detach().cpu().clone(), bnbe.detach().cpu().clone())
                    if mode != "free_joint":
                        best_s = p_s.detach().cpu().numpy().copy()

    with torch.no_grad():
        bw, bx, bnw, bnb = [t.to(DEV) for t in best_pack]
        kl_te, z_te = eval_split(pre_te, zA_te, te_n, bw, bx, bnw, bnb)
        kl_tr, _ = eval_split(pre_tr, zA_tr, min(300, len(zA_tr)), bw, bx, bnw, bnb)

    res = dict(
        best_step=int(best_step),
        best_held_kl=round(best_he, 6),
        train_kl=round(float(kl_tr.mean()), 6),
        test_kl=round(float(kl_te.mean()), 6),
        rec_all=round(float(1.0 - kl_te.mean() / max(kl_Z_te.mean(), 1e-12)), 5),
        top1=round(float((z_te.argmax(1).numpy() == lab_te).mean()), 4),
    )
    if best_s is not None:
        res["s_median"] = round(float(np.median(best_s)), 3)
        res["s_p10"] = round(float(np.percentile(best_s, 10)), 3)
        res["s_p90"] = round(float(np.percentile(best_s, 90)), 3)
    return res, kl_te, best_pack


# ===========================================================================
# Check 1B: PSD-Safe Matrix-Surgery Autopsy of G_wt vs. G_real
# ===========================================================================
def psd_matrix_surgery(G_wt, G_real, Cov_A_wt, Cov_A_real):
    """Build strictly PSD surgical Grams + principal-subspace alignment diagnostics."""
    F_dim = 512 * 9 + 256

    def split_mc(G):
        m = G[:F_dim, -1].copy()
        C = G[:F_dim, :F_dim] - np.outer(m, m)
        return m, 0.5 * (C + C.T)

    def rebuild(m, C):
        G = np.zeros_like(G_wt)
        G[:F_dim, :F_dim] = 0.5 * (C + C.T) + np.outer(m, m)
        G[:F_dim, -1] = m
        G[-1, :F_dim] = m
        G[-1, -1] = 1.0
        return 0.5 * (G + G.T)

    m_w, C_w = split_mc(G_wt)
    m_r, C_r = split_mc(G_real)
    sd_w = np.sqrt(np.maximum(np.diag(C_w), 1e-12))
    sd_r = np.sqrt(np.maximum(np.diag(C_r), 1e-12))

    # 1) Swap mean + per-feature variance ONLY (exact G_wt correlation matrix -> guaranteed PSD!)
    Corr_w = C_w / np.outer(sd_w, sd_w)
    G_swap_mean_var = rebuild(m_r, Corr_w * np.outer(sd_r, sd_r))

    # 2) Swap eigenvalue spectrum ONLY (keep G_wt's exact eigenvectors -> guaranteed PSD!)
    evals_w, evecs_w = torch.linalg.eigh(torch.from_numpy(C_w.astype(np.float32)))
    evals_r = torch.clamp(torch.linalg.eigvalsh(torch.from_numpy(C_r.astype(np.float32))), min=0.0)
    C_swap_spec = (evecs_w * evals_r[None, :]) @ evecs_w.T
    G_swap_spec = rebuild(m_w, C_swap_spec.double().numpy())

    # 3) Swap BOTH mean+var AND spectrum (still pure G_wt correlation eigenvectors!)
    evals_s, evecs_s = torch.linalg.eigh(torch.from_numpy((Corr_w * np.outer(sd_r, sd_r)).astype(np.float32)))
    C_swap_mv_spec = (evecs_s * evals_r[None, :]) @ evecs_s.T
    G_swap_mv_spec = rebuild(m_r, C_swap_mv_spec.double().numpy())

    # 4) PSD convex blend 50/50 (checks if G_wt merely lacks directions or actively fights G_real)
    G_blend_50 = 0.5 * G_wt + 0.5 * G_real

    # 5) Subspace alignment of 512x512 Cov_A eigenvectors (how well do top-k directions match?)
    ew, Vw = np.linalg.eigh(0.5 * (Cov_A_wt + Cov_A_wt.T))
    er, Vr = np.linalg.eigh(0.5 * (Cov_A_real + Cov_A_real.T))
    # Sort descending
    ew, Vw = ew[::-1], Vw[:, ::-1]
    er, Vr = er[::-1], Vr[:, ::-1]
    subspace = {}
    for k in (10, 25, 50, 100, 200):
        # Fraction of real variance captured by top-k wt eigenvectors vs top-k real eigenvectors
        proj_wt = np.sum((Vw[:, :k].T @ Cov_A_real @ Vw[:, :k]).diagonal())
        proj_real = float(np.sum(er[:k]))
        overlap = float(np.sum((Vw[:, :k].T @ Vr[:, :k]) ** 2) / k)
        subspace[f"top{k}"] = dict(
            real_var_captured_by_wt_topK_ratio=round(float(proj_wt / max(proj_real, 1e-12)), 4),
            mean_sq_principal_cos=round(overlap, 4),
        )
    # Also check how much variance in real photos sits in the bottom 450 directions of wt!
    real_var_in_wt_top50 = float(np.sum((Vw[:, :50].T @ Cov_A_real @ Vw[:, :50]).diagonal()) / np.sum(er))
    real_var_in_real_top50 = float(np.sum(er[:50]) / np.sum(er))
    wt_var_in_wt_top50 = float(np.sum(ew[:50]) / np.sum(ew))
    subspace["var_share_top50"] = dict(
        wt_energy_in_wt_top50=round(wt_var_in_wt_top50, 4),
        real_energy_in_real_top50=round(real_var_in_real_top50, 4),
        real_energy_in_wt_top50=round(real_var_in_wt_top50, 4),
    )

    return dict(
        swap_mean_var=G_swap_mean_var,
        swap_spectrum_only=G_swap_spec,
        swap_mean_var_and_spec=G_swap_mv_spec,
        blend_50_50=G_blend_50,
    ), subspace


def main():
    t0 = time.time()
    A = S4.load_A()
    W = S4.extract_stage4_weights(A)
    cache = S4.load_or_build_cache()
    cuts = S4.get_cuts()
    cuts.update(build_full_branch_ladder(W))

    props = torch.load(os.path.join(CLEAN, "neurons/out/s15/cache_prop.pt"), map_location="cpu", weights_only=False)
    held_sub = {k: (v[:150] if hasattr(v, "__len__") and len(v) == len(cache["held"]["s3"]) else v)
                for k, v in cache["held"].items()}
    ev_held = FastExactStage4Evaluator(A, held_sub, dev=DEV)
    ev_test = FastExactStage4Evaluator(A, cache["test"], dev=DEV)
    assert ev_test.identity_max_kl < 1e-4

    print("Building master Grams (real & bn_noise_multiscale)...", flush=True)
    tg = time.time()
    G_real = CC.build_master_gram(props["real"]["a40"], props["real"]["s3"])
    G_wt = CC.build_master_gram(props["bn_noise_multiscale"]["a40"], props["bn_noise_multiscale"]["s3"])
    print(f"  Built both 4865x4865 master Grams in {time.time()-tg:.2f}s", flush=True)

    cc_checks = CC.run_cut_config_self_checks(A, G_real, cuts["n192"]["D"], cuts["n192"]["K"])
    print(f"CutConfig self-checks PASSED: {cc_checks}", flush=True)

    # =========================================================================
    # CHECK 1B: Fast PSD-Safe Matrix-Surgery Autopsy (~25s total!)
    # =========================================================================
    print("\n=== CHECK 1B: Fast PSD-Safe Matrix-Surgery Autopsy (G_wt vs G_real) ===", flush=True)
    ts = time.time()
    hybrids, subspace = psd_matrix_surgery(G_wt, G_real, props["bn_noise_multiscale"]["Cov_A"], props["real"]["Cov_A"])
    print(f"  Built PSD hybrids & subspace audit in {time.time()-ts:.2f}s", flush=True)
    print(f"  Subspace alignment: {json.dumps(subspace)}", flush=True)

    autopsy = {}
    for cname in ("n192", "w50p_40", "n384", "br_25pct"):
        D, K = cuts[cname]["D"], cuts[cname]["K"]
        cfg = CC.CutConfig(D=D, K=K, name=cname)
        Z = S4.delete_layer40(A, D)
        _, kl_Z_he = ev_held.eval_model(Z, K=K)
        _, kl_Z_te = ev_test.eval_model(Z, K=K)

        row = {}
        # 1) Fine ridge check on HELD (n=150), test winner on n=1000
        bm_w0, _ = CC.apply_cut_config(A, G_wt, cfg, ridge_K=1e-3, has_X=True, ridge_X=5e-3)
        row["wt_joint_base"] = ev_test.eval_model(bm_w0, kl_Z=kl_Z_te, K=K)[0]["rec_all"]

        best_he, best_rk, best_rx = -1e9, 1e-3, 5e-3
        for rK in (1e-5, 1e-4, 1e-3, 1e-2):
            for rX in (1e-4, 1e-3, 5e-3, 5e-2):
                bm_f, _ = CC.apply_cut_config(A, G_wt, cfg, ridge_K=rK, has_X=True, ridge_X=rX)
                sc = ev_held.eval_model(bm_f, kl_Z=kl_Z_he, K=K)[0]["rec_all"]
                if sc > best_he:
                    best_he, best_rk, best_rx = sc, rK, rX
        bm_wf, _ = CC.apply_cut_config(A, G_wt, cfg, ridge_K=best_rk, has_X=True, ridge_X=best_rx)
        row["wt_joint_fine_ridge"] = dict(
            rec=ev_test.eval_model(bm_wf, kl_Z=kl_Z_te, K=K)[0]["rec_all"],
            rK=best_rk, rX=best_rx,
        )

        # 2) Decompose 3x3-only vs joint (shows exact skip contribution in wt vs real)
        bm_w3, _ = CC.apply_cut_config(A, G_wt, cfg, ridge_K=1e-3, has_X=False)
        bm_r3, _ = CC.apply_cut_config(A, G_real, cfg, ridge_K=1e-3, has_X=False)
        bm_rj, _ = CC.apply_cut_config(A, G_real, cfg, ridge_K=1e-2, has_X=True, ridge_X=5e-2)
        row["wt_3x3_only"] = ev_test.eval_model(bm_w3, kl_Z=kl_Z_te, K=K)[0]["rec_all"]
        row["real_3x3_only"] = ev_test.eval_model(bm_r3, kl_Z=kl_Z_te, K=K)[0]["rec_all"]
        row["real_joint"] = ev_test.eval_model(bm_rj, kl_Z=kl_Z_te, K=K)[0]["rec_all"]
        row["wt_skip_gain_pts"] = round((row["wt_joint_base"] - row["wt_3x3_only"]) * 100.0, 2)
        row["real_skip_gain_pts"] = round((row["real_joint"] - row["real_3x3_only"]) * 100.0, 2)

        # 3) Strictly PSD surgical hybrids (evaluate cleanly on test at matched ridge)
        for hname, G_h in hybrids.items():
            rK_h = 1e-2 if hname == "blend_50_50" else 1e-3
            rX_h = 5e-2 if hname == "blend_50_50" else 5e-3
            bm_h, _ = CC.apply_cut_config(A, G_h, cfg, ridge_K=rK_h, has_X=True, ridge_X=rX_h)
            row[hname] = ev_test.eval_model(bm_h, kl_Z=kl_Z_te, K=K)[0]["rec_all"]

        autopsy[cname] = row
        print(
            f"  {cname:<8} wt3x3={row['wt_3x3_only']*100:5.2f}% wtJ={row['wt_joint_base']*100:5.2f}% (fine={row['wt_joint_fine_ridge']['rec']*100:5.2f}%) "
            f"| +meanVar={row['swap_mean_var']*100:5.2f}% +spec={row['swap_spectrum_only']*100:5.2f}% "
            f"+mvSpec={row['swap_mean_var_and_spec']*100:5.2f}% | blend50={row['blend_50_50']*100:5.2f}% "
            f"| real3x3={row['real_3x3_only']*100:5.2f}% realJ={row['real_joint']*100:5.2f}% "
            f"(skipGain wt={row['wt_skip_gain_pts']:+.1f} vs real={row['real_skip_gain_pts']:+.1f})",
            flush=True,
        )

    # =========================================================================
    # CHECK 1A: Oracle-Map True Milestone-1 Bar Check!
    # Does Stage-1 joint [3x3 + skip] + ONLY child-frequency tuning match full free training?
    # =========================================================================
    print("\n=== CHECK 1A: Oracle-Map True Milestone-1 Bar (Child-Freq Only vs Full Free Write Training) ===", flush=True)
    bar_check = {}
    for cname in ("n11", "n192", "w50p_40", "n384"):
        tc = time.time()
        D, K = cuts[cname]["D"], cuts[cname]["K"]
        cfg = CC.CutConfig(D=D, K=K, name=cname)
        Z = S4.delete_layer40(A, D)
        _, kl_Z_te = ev_test.eval_model(Z, K=K)

        with torch.no_grad():
            pre_tr = precompute_l40_write_cache(A, cache["train"]["s3"], K)
            pre_he = precompute_l40_write_cache(A, cache["held"]["s3"], K)
            pre_te = precompute_l40_write_cache(A, cache["test"]["s3"], K)

        bm_s1, info_s1 = CC.apply_cut_config(A, G_real, cfg, ridge_K=1e-2, has_X=True, ridge_X=5e-2)
        res_s1, kl_s1 = ev_test.eval_model(bm_s1, kl_Z=kl_Z_te, K=K)
        bases_s1 = CC.extract_per_child_joint_bases(A, G_real, cfg, ridge_K=1e-2, has_X=True, ridge_X=5e-2)
        bn2_b_s1 = (A.layer4[0].bn2.bias.detach().double().numpy() + info_s1["d_bn2_bias"]).astype(np.float32)

        # 1) Child-frequency tuning ONLY (|D| scalars!)
        res_cf, kl_cf, _ = train_joint_stage4(
            A, D, K, pre_tr, cache["train"]["zA"], pre_he, cache["held"]["zA"],
            pre_te, cache["test"]["zA"], cache["test"]["labels"], kl_Z_te,
            mode="child_freq_only", bases=bases_s1, steps=160, bs=32, lr=3e-2, seed=1610,
        )

        # 2) Child-frequency + bn2
        res_cf_bn, kl_cf_bn, _ = train_joint_stage4(
            A, D, K, pre_tr, cache["train"]["zA"], pre_he, cache["held"]["zA"],
            pre_te, cache["test"]["zA"], cache["test"]["labels"], kl_Z_te,
            mode="child_freq_plus_bn2", bases=bases_s1, steps=160, bs=32, lr=3e-2, lr_bn=3e-4, seed=1610,
        )

        # 3) Full unconstrained write training starting from Stage-1 (conv2[:, K] + downsample + bn2)
        lr_f = 5e-5 if cname == "n11" else 3e-4
        lr_sk = 1e-5 if cname == "n11" else 5e-5
        res_free_s1, kl_free_s1, _ = train_joint_stage4(
            A, D, K, pre_tr, cache["train"]["zA"], pre_he, cache["held"]["zA"],
            pre_te, cache["test"]["zA"], cache["test"]["labels"], kl_Z_te,
            mode="free_joint", init_dW2=info_s1["dW2_K"], init_dSKIP=info_s1["dSKIP"], init_bn2_b=bn2_b_s1,
            steps=240, bs=32, lr=lr_f, lr_skip=lr_sk, lr_bn=lr_f, seed=1610,
        )

        res_W = None
        if cname.startswith("n"):
            m_W = load_oc_model(A, int(cname[1:]), "W")
            res_W, _ = ev_test.eval_model(m_W, kl_Z=kl_Z_te, K=K)

        gap_free_vs_cf = round((res_free_s1["rec_all"] - res_cf["rec_all"]) * 100.0, 2)
        gap_free_vs_cfbn = round((res_free_s1["rec_all"] - res_cf_bn["rec_all"]) * 100.0, 2)
        boots = dict(
            cf_vs_s1=S4.paired_boot_diff(kl_cf, kl_s1, kl_Z_te),
            free_vs_cf=S4.paired_boot_diff(kl_free_s1, kl_cf, kl_Z_te),
            free_vs_cfbn=S4.paired_boot_diff(kl_free_s1, kl_cf_bn, kl_Z_te),
        )

        bar_check[cname] = dict(
            stage1_real_joint=res_s1,
            child_freq_only=res_cf,
            child_freq_plus_bn2=res_cf_bn,
            free_from_stage1=res_free_s1,
            oc_W_4000=res_W,
            gap_free_minus_cf_pts=gap_free_vs_cf,
            gap_free_minus_cfbn_pts=gap_free_vs_cfbn,
            bootstrap=boots,
            sec=round(time.time() - tc, 1),
        )
        w_s = f"{res_W['rec_all']*100:5.2f}%" if res_W else "  n/a"
        print(
            f"  {cname:<8} S1={res_s1['rec_all']*100:5.2f}% -> CF_only={res_cf['rec_all']*100:5.2f}% "
            f"| CF+bn2={res_cf_bn['rec_all']*100:5.2f}% | FreeFromS1={res_free_s1['rec_all']*100:5.2f}% "
            f"(gap vs CF={gap_free_vs_cf:+.2f}pts, vs CF+bn2={gap_free_vs_cfbn:+.2f}pts) | oc_W={w_s} ({time.time()-tc:.1f}s)",
            flush=True,
        )

    out = dict(
        cut_config_checks=cc_checks,
        subspace_alignment=subspace,
        autopsy_1B=autopsy,
        oracle_bar_check_1A=bar_check,
        elapsed_sec=round(time.time() - t0, 1),
    )
    out_path = os.path.join(OUT_DIR, "exp1_bar_and_autopsy.json")
    json.dump(out, open(out_path, "w"), indent=1)
    print(f"\nSaved {out_path} in {out['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()

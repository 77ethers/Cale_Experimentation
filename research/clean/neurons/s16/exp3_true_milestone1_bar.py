"""Phase 3 (Session 16 — Milestone 1): The True Milestone-1 Bar & Immediate-Fitting Test.

Tests Shonu's exact scientific bar on our NEW locked network-only Stage-1 build
(`mix_s1_s2_lock2`, ZERO real photos, beats out-of-domain real photos on 8/9 cuts!):

  TEST 1 — Full-Distribution Child-Frequency Sufficiency (n11, n192, w50p_40, n384):
    Starting from `Stage1_netonly` (neutral child_weights = 1.0), compares:
      - `Stage1_netonly` (zero photos, zero training)
      - `CF_only_from_netonly` (freeze ALL Stage-1 wiring, train ONLY |D| child frequency weights!)
      - `CF_plus_bn2_from_netonly` (|D| child weights + bn2 output dials)
      - `Free_from_netonly` (full unconstrained conv2[:, K] + downsample + bn2 from Stage1_netonly)
      - `Free_from_Z` (identical full unconstrained training from raw deleted Z)
    Also evaluates functional post-ReLU similarity to Stage-1 and compares against saved oc_W (4000 steps)
    and Phase-1's oracle-map results.

  TEST 2 — Causal Seen-Domain (Animals) vs. Unseen-Domain (Objects) Trajectory Test (n192, w50p_40, n384):
    Trains strictly on Animals (ImageNet classes 0..399, 800 train photos) and logs recovery at
    steps (0, 5, 10, 20, 40, 80, 160) on BOTH Animals test (400 photos) and UNSEEN Objects test (600 photos)!
    Compares `Free_from_Z` vs `Free_from_netonly` vs `CF_only_from_netonly` (+ `Free_from_real_bal` anchor).
    - If Stage-1 truly finished universal wiring: `Free_from_Z` climbs on BOTH Animals & unseen Objects,
      while `Free_from_netonly` immediately enters Animals fitting (Animals up, unseen Objects flat/down)!

  TEST 3 — CutConfig Selective Capability Dialing Sanity Check:
    Verifies instant (<0.3s) selective per-branch priority dialing (1.0 on Branch A, 0.0 on Branch B)
    at 0.00% kept-neuron drift.

Outputs: research/clean/neurons/out/s16/exp3_true_milestone1_bar.json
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
from exp1_dissect_trained_vs_calc import load_oc_model, flat_cos, verify_deleted_zero  # noqa: E402
from exp2_train_from_calc import apply_bn2_eval, fast_stage4_forward, precompute_l40_write_cache  # noqa: E402

torch.set_grad_enabled(True)
OUT_DIR = os.path.join(CLEAN, "neurons/out/s16")
os.makedirs(OUT_DIR, exist_ok=True)
DEV = "mps" if torch.backends.mps.is_available() else "cpu"


def run_trajectory_training(
    A, D, K, pre_tr, zA_tr, pre_he, zA_he, pre_te, zA_te, lab_te, kl_Z_te,
    mode, init_dW2=None, init_dSKIP=None, init_bn2_b=None, bases=None,
    tr_idx_pool=None, te_idx_A=None, te_idx_B=None,
    steps=160, bs=32, lr=3e-2, lr_skip=5e-5, lr_bn=3e-4,
    log_steps=(0, 5, 10, 20, 40, 80, 160), seed=1650,
    ref_stage1_h1=None,
):
    """Exact Stage-4 write training with full trajectory logging (including Animals/Objects split!)."""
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

    if tr_idx_pool is None:
        tr_pool_t = torch.arange(len(zA_tr), dtype=torch.long)
    else:
        tr_pool_t = torch.as_tensor(tr_idx_pool, dtype=torch.long)

    def current_tensors():
        if mode in ("child_freq_only", "child_freq_plus_bn2"):
            dW, dX, db = CC.contract_per_child_bases_torch(bases_t, p_s)
            return dW, dX, p_bnw, bn2_b0 + db + p_bnb_delta
        return p_dW, p_dX, p_bnw, p_bnb

    @torch.no_grad()
    def eval_full(pre, zA, n_use, dW, dX, bnw, bnb):
        zs = []
        for i in range(0, n_use, 250):
            sl = slice(i, min(i + 250, n_use))
            zs.append(fast_stage4_forward(b1, pool, fc, pre, sl, dW, dX, bnw, bnb, bn2_rm, bn2_rv, bn2_eps).cpu())
        z = torch.cat(zs)
        kl = S4.kl_rows(zA[:n_use], z).numpy().astype(np.float64)
        return kl, z

    @torch.no_grad()
    def post_relu_h1(pre, n_sub, dW, dX, bnw, bnb):
        sl = slice(0, n_sub)
        aK = pre["aK"][sl].to(DEV).float()
        cb = pre["c_base"][sl].to(DEV).float()
        sk = pre["skA"][sl].to(DEV).float()
        s3d = pre["s3d"][sl].to(DEV).float()
        pre_bn2 = cb + F.conv2d(aK, dW, padding=1)
        r = apply_bn2_eval(pre_bn2, bnw, bnb, bn2_rm, bn2_rv, bn2_eps)
        return F.relu(r + sk + torch.einsum("bphw,po->bohw", s3d, dX)).cpu()

    he_n = min(400, len(zA_he))
    te_n = len(zA_te)
    log_set = set(log_steps)
    traj = []
    best_he = 1e9
    best_step = 0
    best_pack = None
    best_s = None

    def record(step, dW, dX, bnw, bnb, do_test=True):
        nonlocal best_he, best_step, best_pack, best_s
        kl_h, _ = eval_full(pre_he, zA_he, he_n, dW, dX, bnw, bnb)
        mh = float(kl_h.mean())
        row = dict(step=int(step), held_kl=round(mh, 6))
        if mh < best_he:
            best_he = mh
            best_step = step
            best_pack = (dW.detach().cpu().clone(), dX.detach().cpu().clone(), bnw.detach().cpu().clone(), bnb.detach().cpu().clone())
            if mode != "free_joint":
                best_s = p_s.detach().cpu().numpy().copy()
        if do_test:
            kl_te, z_te = eval_full(pre_te, zA_te, te_n, dW, dX, bnw, bnb)
            row["test_kl"] = round(float(kl_te.mean()), 6)
            row["rec_all"] = round(float(1.0 - kl_te.mean() / max(kl_Z_te.mean(), 1e-12)), 5)
            row["top1"] = round(float((z_te.argmax(1).numpy() == lab_te).mean()), 4)
            if te_idx_A is not None and te_idx_B is not None:
                row["rec_A_seen"] = round(float(1.0 - kl_te[te_idx_A].mean() / max(kl_Z_te[te_idx_A].mean(), 1e-12)), 5)
                row["rec_B_unseen"] = round(float(1.0 - kl_te[te_idx_B].mean() / max(kl_Z_te[te_idx_B].mean(), 1e-12)), 5)
            if ref_stage1_h1 is not None:
                h1_cur = post_relu_h1(pre_te, len(ref_stage1_h1), dW, dX, bnw, bnb)
                # Functional cosine of the *repair delta* vs Stage-1's repair delta (relative to Z)
                row["post_relu_cos_vs_S1"] = round(flat_cos(h1_cur.numpy(), ref_stage1_h1.numpy()), 4)
        traj.append(row)

    with torch.no_grad():
        dW0, dX0, bnw0, bnb0 = current_tensors()
        record(0, dW0, dX0, bnw0, bnb0, do_test=True)

    warm = max(4, steps // 10)
    base_lrs = [gr["lr"] for gr in opt.param_groups]

    for step in range(1, steps + 1):
        f_lr = (step / warm) if step <= warm else 0.5 * (1.0 + math.cos(math.pi * (step - warm) / max(steps - warm, 1)))
        for gr, blr in zip(opt.param_groups, base_lrs):
            gr["lr"] = blr * max(f_lr, 0.05)

        ridx = torch.randint(0, len(tr_pool_t), (bs,), generator=g)
        idx = tr_pool_t[ridx]
        dW, dX, bnw, bnb = current_tensors()
        zm = fast_stage4_forward(b1, pool, fc, pre_tr, idx, dW, dX, bnw, bnb, bn2_rm, bn2_rv, bn2_eps)
        loss = S4.kl_rows(zA_tr[idx].to(DEV).float(), zm).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

        if step in log_set:
            with torch.no_grad():
                dWe, dXe, bnwe, bnbe = current_tensors()
                record(step, dWe, dXe, bnwe, bnbe, do_test=True)

    # Evaluate exact best-held checkpoint on full test + train subset
    with torch.no_grad():
        bw, bx, bnw, bnb = [t.to(DEV) for t in best_pack]
        kl_te_best, z_best = eval_full(pre_te, zA_te, te_n, bw, bx, bnw, bnb)
        # Train KL on first 250 samples of the training pool
        tr_sub = tr_pool_t[:min(250, len(tr_pool_t))]
        z_tr = fast_stage4_forward(b1, pool, fc, pre_tr, tr_sub, bw, bx, bnw, bnb, bn2_rm, bn2_rv, bn2_eps).cpu()
        tr_kl = float(S4.kl_rows(zA_tr[tr_sub], z_tr).mean())

    summary = dict(
        best_step=int(best_step),
        best_held_kl=round(best_he, 6),
        train_kl=round(tr_kl, 6),
        best_test_kl=round(float(kl_te_best.mean()), 6),
        best_rec_all=round(float(1.0 - kl_te_best.mean() / max(kl_Z_te.mean(), 1e-12)), 5),
        best_top1=round(float((z_best.argmax(1).numpy() == lab_te).mean()), 4),
        traj=traj,
    )
    if te_idx_A is not None and te_idx_B is not None:
        summary["best_rec_A_seen"] = round(float(1.0 - kl_te_best[te_idx_A].mean() / max(kl_Z_te[te_idx_A].mean(), 1e-12)), 5)
        summary["best_rec_B_unseen"] = round(float(1.0 - kl_te_best[te_idx_B].mean() / max(kl_Z_te[te_idx_B].mean(), 1e-12)), 5)
        summary["final_rec_A_seen"] = traj[-1]["rec_A_seen"]
        summary["final_rec_B_unseen"] = traj[-1]["rec_B_unseen"]
    if best_s is not None:
        summary["s_median"] = round(float(np.median(best_s)), 3)
        summary["s_p10"] = round(float(np.percentile(best_s, 10)), 3)
        summary["s_p90"] = round(float(np.percentile(best_s, 90)), 3)
    return summary, kl_te_best


def main():
    t0 = time.time()
    A = S4.load_A()
    W = S4.extract_stage4_weights(A)
    cache = S4.load_or_build_cache()
    cuts = S4.get_cuts()

    # Load our locked Phase-2B network-only master Gram (`mix_s1_s2_lock2`, ZERO real photos!)
    net_pack = torch.load(os.path.join(OUT_DIR, "best_netonly_master_gram.pt"), map_location="cpu", weights_only=False)
    G_net = net_pack["G_master"]
    net_cfg = net_pack["cfg"]
    print(f"Loaded locked network-only master map: {net_cfg}", flush=True)

    # Load real-photo master Gram ONLY as an oracle anchor & Phase-1 cross-check
    props = torch.load(os.path.join(CLEAN, "neurons/out/s15/cache_prop.pt"), map_location="cpu", weights_only=False)
    G_real = CC.build_master_gram(props["real"]["a40"], props["real"]["s3"])

    ev_test = FastExactStage4Evaluator(A, cache["test"], dev=DEV)
    assert ev_test.identity_max_kl < 1e-4

    # -------------------------------------------------------------------------
    # Fast-forward equivalence sanity check on our new CutConfig joint model
    # -------------------------------------------------------------------------
    with torch.no_grad():
        D_c, K_c = cuts["n192"]["D"], cuts["n192"]["K"]
        cfg_c = CC.CutConfig(D=D_c, K=K_c, name="chk")
        bm_c, info_c = CC.apply_cut_config(A, G_net, cfg_c, ridge_K=net_cfg["rK"], has_X=True, ridge_X=net_cfg["rX"])
        pre_c = precompute_l40_write_cache(A, cache["test"]["s3"][:100], K_c)
        b0 = A.layer4[0]
        bn2_b_c = b0.bn2.bias.detach().float() + torch.as_tensor(info_c["d_bn2_bias"], dtype=torch.float32)
        z_fast = fast_stage4_forward(
            A.layer4[1], A.avgpool, A.fc, pre_c, slice(0, 100),
            torch.as_tensor(info_c["dW2_K"], dtype=torch.float32),
            torch.as_tensor(info_c["dSKIP"], dtype=torch.float32),
            b0.bn2.weight.detach().float(), bn2_b_c,
            b0.bn2.running_mean.detach().float(), b0.bn2.running_var.detach().float(), float(b0.bn2.eps),
        )
        z_full = S4.forward_stage4(bm_c, cache["test"]["s3"][:100])
        ff_diff = float((S4.kl_rows(cache["test"]["zA"][:100], z_fast) - S4.kl_rows(cache["test"]["zA"][:100], z_full)).abs().max())
        assert ff_diff < 1e-3, f"Fast-forward mismatch: {ff_diff}"
        print(f"Fast-forward equivalence check PASSED: max KL diff = {ff_diff:.2e}", flush=True)

    # -------------------------------------------------------------------------
    # TEST 1: Full-Distribution True Milestone-1 Bar (Network-Only Stage 1 -> Stage 2)
    # -------------------------------------------------------------------------
    print("\n=== TEST 1: True Milestone-1 Bar from Network-Only Stage 1 (Full Distribution) ===", flush=True)
    test1 = {}
    for cn in ("n11", "n192", "w50p_40", "n384"):
        tc = time.time()
        D, K = cuts[cn]["D"], cuts[cn]["K"]
        cfg = CC.CutConfig(D=D, K=K, name=cn)
        Z = S4.delete_layer40(A, D)
        _, kl_Z_te = ev_test.eval_model(Z, K=K)

        with torch.no_grad():
            pre_tr = precompute_l40_write_cache(A, cache["train"]["s3"], K)
            pre_he = precompute_l40_write_cache(A, cache["held"]["s3"], K)
            pre_te = precompute_l40_write_cache(A, cache["test"]["s3"], K)

        bm_s1, info_s1 = CC.apply_cut_config(A, G_net, cfg, ridge_K=net_cfg["rK"], has_X=True, ridge_X=net_cfg["rX"])
        res_s1, kl_s1 = ev_test.eval_model(bm_s1, kl_Z=kl_Z_te, K=K)
        bases_s1 = CC.extract_per_child_joint_bases(A, G_net, cfg, ridge_K=net_cfg["rK"], has_X=True, ridge_X=net_cfg["rX"])
        bn2_b0 = A.layer4[0].bn2.bias.detach().double().numpy()
        bn2_b_s1 = (bn2_b0 + info_s1["d_bn2_bias"]).astype(np.float32)

        # Precompute Stage-1 post-ReLU h1 on 150 test photos for functional cosine tracking
        with torch.no_grad():
            b0 = A.layer4[0]
            aK_s = pre_te["aK"][:150].float()
            cb_s = pre_te["c_base"][:150].float()
            sk_s = pre_te["skA"][:150].float()
            s3d_s = pre_te["s3d"][:150].float()
            r_s1 = apply_bn2_eval(
                cb_s + F.conv2d(aK_s, torch.as_tensor(info_s1["dW2_K"], dtype=torch.float32), padding=1),
                b0.bn2.weight.detach().float(), torch.as_tensor(bn2_b_s1),
                b0.bn2.running_mean.detach().float(), b0.bn2.running_var.detach().float(), float(b0.bn2.eps),
            )
            h1_s1 = F.relu(r_s1 + sk_s + torch.einsum("bphw,po->bohw", s3d_s, torch.as_tensor(info_s1["dSKIP"], dtype=torch.float32)))

        # 1) Child-frequency tuning ONLY (|D| scalars!) on top of ZERO-PHOTO Stage-1!
        s_cf, kl_cf = run_trajectory_training(
            A, D, K, pre_tr, cache["train"]["zA"], pre_he, cache["held"]["zA"],
            pre_te, cache["test"]["zA"], cache["test"]["labels"], kl_Z_te,
            mode="child_freq_only", bases=bases_s1, steps=160, bs=32, lr=3e-2,
            log_steps=(0, 20, 80, 160), seed=1650, ref_stage1_h1=h1_s1,
        )

        # 2) Child-frequency + bn2 on top of ZERO-PHOTO Stage-1
        s_cf_bn, kl_cf_bn = run_trajectory_training(
            A, D, K, pre_tr, cache["train"]["zA"], pre_he, cache["held"]["zA"],
            pre_te, cache["test"]["zA"], cache["test"]["labels"], kl_Z_te,
            mode="child_freq_plus_bn2", bases=bases_s1, steps=160, bs=32, lr=3e-2, lr_bn=3e-4,
            log_steps=(0, 20, 80, 160), seed=1650, ref_stage1_h1=h1_s1,
        )

        # 3) Full unconstrained write training starting from ZERO-PHOTO Stage-1
        lr_f = 5e-5 if cn == "n11" else 3e-4
        lr_sk = 1e-5 if cn == "n11" else 5e-5
        s_free_s1, kl_free_s1 = run_trajectory_training(
            A, D, K, pre_tr, cache["train"]["zA"], pre_he, cache["held"]["zA"],
            pre_te, cache["test"]["zA"], cache["test"]["labels"], kl_Z_te,
            mode="free_joint", init_dW2=info_s1["dW2_K"], init_dSKIP=info_s1["dSKIP"], init_bn2_b=bn2_b_s1,
            steps=240, bs=32, lr=lr_f, lr_skip=lr_sk, lr_bn=lr_f,
            log_steps=(0, 10, 40, 120, 240), seed=1650, ref_stage1_h1=h1_s1,
        )

        # 4) Identical full unconstrained write training starting from raw deleted Z
        s_free_Z, kl_free_Z = run_trajectory_training(
            A, D, K, pre_tr, cache["train"]["zA"], pre_he, cache["held"]["zA"],
            pre_te, cache["test"]["zA"], cache["test"]["labels"], kl_Z_te,
            mode="free_joint", init_dW2=np.zeros_like(info_s1["dW2_K"]), init_dSKIP=np.zeros_like(info_s1["dSKIP"]),
            init_bn2_b=bn2_b0.astype(np.float32),
            steps=240, bs=32, lr=lr_f, lr_skip=lr_sk, lr_bn=lr_f,
            log_steps=(0, 10, 40, 120, 240), seed=1650, ref_stage1_h1=h1_s1,
        )

        res_W = None
        if cn.startswith("n"):
            m_W = load_oc_model(A, int(cn[1:]), "W")
            res_W, _ = ev_test.eval_model(m_W, kl_Z=kl_Z_te, K=K)

        gap_free_vs_cf = round((s_free_s1["best_rec_all"] - s_cf["best_rec_all"]) * 100.0, 2)
        gap_free_vs_cfbn = round((s_free_s1["best_rec_all"] - s_cf_bn["best_rec_all"]) * 100.0, 2)
        gain_cf = round((s_cf["best_rec_all"] - res_s1["rec_all"]) * 100.0, 2)
        gain_free = round((s_free_s1["best_rec_all"] - res_s1["rec_all"]) * 100.0, 2)

        test1[cn] = dict(
            stage1_netonly=res_s1,
            cf_only_from_netonly=s_cf,
            cf_plus_bn2_from_netonly=s_cf_bn,
            free_from_netonly=s_free_s1,
            free_from_Z=s_free_Z,
            oc_W_4000=res_W,
            cf_gain_pts=gain_cf,
            free_gain_pts=gain_free,
            gap_free_minus_cf_pts=gap_free_vs_cf,
            gap_free_minus_cfbn_pts=gap_free_vs_cfbn,
            bootstrap=dict(
                cf_vs_s1=S4.paired_boot_diff(kl_cf, kl_s1, kl_Z_te),
                freeS1_vs_cf=S4.paired_boot_diff(kl_free_s1, kl_cf, kl_Z_te),
                freeS1_vs_freeZ=S4.paired_boot_diff(kl_free_s1, kl_free_Z, kl_Z_te),
            ),
            sec=round(time.time() - tc, 1),
        )
        w_s = f"{res_W['rec_all']*100:5.2f}%" if res_W else "  n/a"
        print(
            f"  {cn:<8} NetS1={res_s1['rec_all']*100:5.2f}% -> CF_only={s_cf['best_rec_all']*100:5.2f}% ({gain_cf:+.2f}) "
            f"| CF+bn2={s_cf_bn['best_rec_all']*100:5.2f}% | FreeFromNetS1={s_free_s1['best_rec_all']*100:5.2f}% "
            f"(gap vs CF={gap_free_vs_cf:+.2f}pts, vs CF+bn2={gap_free_vs_cfbn:+.2f}pts) "
            f"| FreeFromZ={s_free_Z['best_rec_all']*100:5.2f}% | oc_W={w_s} ({time.time()-tc:.1f}s)",
            flush=True,
        )

    # -------------------------------------------------------------------------
    # TEST 2: Causal Seen-Domain (Animals) vs. Unseen-Domain (Objects) Trajectory!
    # -------------------------------------------------------------------------
    print("\n=== TEST 2: Causal Immediate-Fitting Test (Train on Animals <400 -> Track Seen Animals vs Unseen Objects) ===", flush=True)
    tr_labels = np.asarray(cache["train"]["labels"])
    te_labels = np.asarray(cache["test"]["labels"])
    tr_idx_A = np.where(tr_labels < 400)[0]   # 800 Animal train photos
    te_idx_A = np.where(te_labels < 400)[0]   # 400 Animal test photos (SEEN)
    te_idx_B = np.where(te_labels >= 400)[0]  # 600 Object test photos (UNSEEN)

    test2 = {}
    for cn in ("n192", "w50p_40", "n384"):
        tc = time.time()
        D, K = cuts[cn]["D"], cuts[cn]["K"]
        cfg = CC.CutConfig(D=D, K=K, name=cn)
        Z = S4.delete_layer40(A, D)
        _, kl_Z_te = ev_test.eval_model(Z, K=K)

        with torch.no_grad():
            pre_tr = precompute_l40_write_cache(A, cache["train"]["s3"], K)
            pre_he = precompute_l40_write_cache(A, cache["held"]["s3"], K)
            pre_te = precompute_l40_write_cache(A, cache["test"]["s3"], K)

        _, info_net = CC.apply_cut_config(A, G_net, cfg, ridge_K=net_cfg["rK"], has_X=True, ridge_X=net_cfg["rX"])
        bases_net = CC.extract_per_child_joint_bases(A, G_net, cfg, ridge_K=net_cfg["rK"], has_X=True, ridge_X=net_cfg["rX"])
        _, info_real = CC.apply_cut_config(A, G_real, cfg, ridge_K=1e-2, has_X=True, ridge_X=5e-2)
        bn2_b0 = A.layer4[0].bn2.bias.detach().double().numpy()

        t_steps = (0, 5, 10, 20, 40, 80, 160)
        # 1) Free from raw Z on Animals ONLY
        r_Z, _ = run_trajectory_training(
            A, D, K, pre_tr, cache["train"]["zA"], pre_he, cache["held"]["zA"],
            pre_te, cache["test"]["zA"], cache["test"]["labels"], kl_Z_te,
            mode="free_joint", init_dW2=np.zeros_like(info_net["dW2_K"]), init_dSKIP=np.zeros_like(info_net["dSKIP"]),
            init_bn2_b=bn2_b0.astype(np.float32),
            tr_idx_pool=tr_idx_A, te_idx_A=te_idx_A, te_idx_B=te_idx_B,
            steps=160, bs=32, lr=3e-4, lr_skip=5e-5, lr_bn=3e-4, log_steps=t_steps, seed=1660,
        )

        # 2) Free from ZERO-PHOTO Stage 1 on Animals ONLY
        r_net_free, _ = run_trajectory_training(
            A, D, K, pre_tr, cache["train"]["zA"], pre_he, cache["held"]["zA"],
            pre_te, cache["test"]["zA"], cache["test"]["labels"], kl_Z_te,
            mode="free_joint", init_dW2=info_net["dW2_K"], init_dSKIP=info_net["dSKIP"],
            init_bn2_b=(bn2_b0 + info_net["d_bn2_bias"]).astype(np.float32),
            tr_idx_pool=tr_idx_A, te_idx_A=te_idx_A, te_idx_B=te_idx_B,
            steps=160, bs=32, lr=3e-4, lr_skip=5e-5, lr_bn=3e-4, log_steps=t_steps, seed=1660,
        )

        # 3) Child-Frequency ONLY from ZERO-PHOTO Stage 1 on Animals ONLY
        r_net_cf, _ = run_trajectory_training(
            A, D, K, pre_tr, cache["train"]["zA"], pre_he, cache["held"]["zA"],
            pre_te, cache["test"]["zA"], cache["test"]["labels"], kl_Z_te,
            mode="child_freq_only", bases=bases_net,
            tr_idx_pool=tr_idx_A, te_idx_A=te_idx_A, te_idx_B=te_idx_B,
            steps=160, bs=32, lr=3e-2, log_steps=t_steps, seed=1660,
        )

        # 4) Free from Balanced Real-Photo Stage 1 (oracle anchor) on Animals ONLY
        r_real_free, _ = run_trajectory_training(
            A, D, K, pre_tr, cache["train"]["zA"], pre_he, cache["held"]["zA"],
            pre_te, cache["test"]["zA"], cache["test"]["labels"], kl_Z_te,
            mode="free_joint", init_dW2=info_real["dW2_K"], init_dSKIP=info_real["dSKIP"],
            init_bn2_b=(bn2_b0 + info_real["d_bn2_bias"]).astype(np.float32),
            tr_idx_pool=tr_idx_A, te_idx_A=te_idx_A, te_idx_B=te_idx_B,
            steps=160, bs=32, lr=3e-4, lr_skip=5e-5, lr_bn=3e-4, log_steps=t_steps, seed=1660,
        )

        test2[cn] = dict(
            free_from_Z=r_Z,
            free_from_netonly=r_net_free,
            cf_only_from_netonly=r_net_cf,
            free_from_real_bal=r_real_free,
            sec=round(time.time() - tc, 1),
        )
        print(f"  {cn:<8} ({time.time()-tc:.1f}s):", flush=True)
        for lbl, rr in (("Free_Z       ", r_Z), ("Free_NetS1   ", r_net_free), ("CF_NetS1     ", r_net_cf), ("Free_RealS1  ", r_real_free)):
            s0 = rr["traj"][0]
            s10 = [x for x in rr["traj"] if x["step"] == 10][0]
            s40 = [x for x in rr["traj"] if x["step"] == 40][0]
            s160 = rr["traj"][-1]
            dA = (s160["rec_A_seen"] - s0["rec_A_seen"]) * 100
            dB = (s160["rec_B_unseen"] - s0["rec_B_unseen"]) * 100
            maxB = max((x["rec_B_unseen"] - s0["rec_B_unseen"]) * 100 for x in rr["traj"])
            print(
                f"    {lbl} | step0(A={s0['rec_A_seen']*100:5.1f},B={s0['rec_B_unseen']*100:5.1f}) "
                f"-> s10(A={s10['rec_A_seen']*100:5.1f},B={s10['rec_B_unseen']*100:5.1f}) "
                f"-> s40(A={s40['rec_A_seen']*100:5.1f},B={s40['rec_B_unseen']*100:5.1f}) "
                f"-> s160(A={s160['rec_A_seen']*100:5.1f},B={s160['rec_B_unseen']*100:5.1f}) "
                f"| dA={dA:+5.1f} dB={dB:+5.1f} (max_dB={maxB:+5.1f})",
                flush=True,
            )

    # -------------------------------------------------------------------------
    # TEST 3: Selective Capability Dialing via CutConfig (Zero Photos, <0.3s)
    # -------------------------------------------------------------------------
    print("\n=== TEST 3: CutConfig Selective Capability Dialing Sanity Check ===", flush=True)
    tp = json.load(open(os.path.join(CLEAN, "neurons/out/s9/true_parents.json")))
    par_s3 = [r["s3_ch"] for r in tp["s3_top15"][:4]]
    R40 = W["R40_sum"].astype(np.float64)
    W40 = W["W40_sum"].astype(np.float64)
    r1_40 = np.maximum(R40, 0.0) * np.linalg.norm(W40, axis=1)[:, None]
    main_p40 = np.argmax(np.maximum(R40, 0.0), axis=1)
    # Take 2 disjoint parent branches: Cap A (parents 0,1) and Cap B (parents 2,3)
    capA_D = sorted(set(c for p in par_s3[:2] for c in np.where(main_p40 == p)[0][np.argsort(-r1_40[np.where(main_p40 == p)[0], p])[:12]].tolist()))
    capB_D = sorted(set(c for p in par_s3[2:4] for c in np.where(main_p40 == p)[0][np.argsort(-r1_40[np.where(main_p40 == p)[0], p])[:12]].tolist()) - set(capA_D))
    D_both = sorted(capA_D + capB_D)
    K_both = [i for i in range(512) if i not in set(D_both)]
    Z_both = S4.delete_layer40(A, D_both)
    _, kl_Z_both = ev_test.eval_model(Z_both, K=K_both)

    w_both_1 = np.ones(len(D_both))
    w_A_only = np.array([1.0 if d in capA_D else 0.0 for d in D_both])
    w_B_only = np.array([1.0 if d in capB_D else 0.0 for d in D_both])
    w_zero = np.zeros(len(D_both))

    dial_res = {}
    for dname, wvec in (("all_0_off", w_zero), ("capA_1_capB_0", w_A_only), ("capA_0_capB_1", w_B_only), ("all_1_neutral", w_both_1)):
        ts0 = time.time()
        bm_d, _ = CC.apply_cut_config(A, G_net, CC.CutConfig(D=D_both, K=K_both, child_weights=wvec, name=dname),
                                      ridge_K=net_cfg["rK"], has_X=True, ridge_X=net_cfg["rX"])
        sw = round(time.time() - ts0, 3)
        res_d, _ = ev_test.eval_model(bm_d, kl_Z=kl_Z_both, K=K_both)
        assert res_d["kept_l40_drift"] == 0.0
        dial_res[dname] = dict(rec_all=res_d["rec_all"], kl=res_d["kl"], kept_drift=res_d["kept_l40_drift"], switch_sec=sw)
        print(f"  {dname:<15} rec={res_d['rec_all']*100:5.2f}% kl={res_d['kl']:.5f} drift={res_d['kept_l40_drift']:.4f} ({sw:.2f}s)", flush=True)

    out = dict(
        fast_forward_max_kl_diff=round(ff_diff, 8),
        locked_netonly_cfg=net_cfg,
        test1_full_dist_bar=test1,
        test2_animals_to_objects_crossover=test2,
        test3_config_dialing=dial_res,
        elapsed_sec=round(time.time() - t0, 1),
    )
    out_path = os.path.join(OUT_DIR, "exp3_true_milestone1_bar.json")
    json.dump(out, open(out_path, "w"), indent=1)
    print(f"\nSaved {out_path} in {out['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()

"""Session 18, Phase 3: Strictly-PSD Co-Adapted Dead-Space Read + Write — Full 5-Cut x 4-Suite Stacking Benchmark.

Fixes Phase 2's non-PSD Gram subtraction bug (`G_m + G_p_new - G_p_orig` went indefinite on
multi-round alternating and mismatched `FRAIG_plus_E6d` vs `FRAIG` 512 probes) using a
100% STRICTLY-PSD Residual Write Co-Adaptation update:

    min_{dW_extra} || Phi_new @ dW_extra - E_after_read ||_F^2 + lam_extra || dW_extra ||_F^2

Because `G_p_new = Phi_new^T Phi_new >= 0` is strictly PSD by construction:
  - Preserves 100% of the full 4,608-probe `FRAIG_plus_E6d` write-only base `W2_K_0`
    (regularizing ONLY the extra co-adaptation delta around `W2_K_0`, never toward 0!).
  - Mathematically CANNOT go indefinite or blow up across 1, 2, 3+ alternating rounds!
  - Smoothly reduces to exact `A` at 0% cut and exact `Z` at `child_weights = 0` (`0.00%` drift).

Runs:
  1. Held (n=150) selection of `(eta, lam_extra, n_rounds)` for zero-photo FRAIG+E6d and Oracle Real.
  2. Full 5-cut (`n11, n64, n192, w50p_40, n384`) x 4-suite (`imagenet_1k, cifar100_1k, docs_285,
     shifted_1k`) benchmark + paired bootstrap 95% CIs vs:
       - `s16_NetS1` (locked zero-photo write-only baseline)
       - `FRAIG_W0` (parallel circuit track's new 0.00% drift write-only flagship)
       - `CTRL_rand_read_null` (magnitude-matched random read perturbation)
       - `RealS1_W0` vs `RealS1_plus_DS` (real-photo diagnostic bar)
  3. Kept-neuron job-fidelity gradient audit across ALL 5 cuts (`2% -> 75%` deleted, interior vs border,
     ImageNet & CIFAR-100).
  4. Selective per-capability dialing test (`CutConfig` 2-branch `0.0/1.0` + `freeze_reads=True` toggle).

Output: research/clean/neurons/out/s18_reading/exp3_full_matrix_and_stacking.json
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
for p in ("neurons/s10", "neurons/s11", "neurons/s12", "neurons/s13", "neurons/s14",
          "neurons/s15", "neurons/s16", "neurons/s17", "neurons/s18_reading", "neurons/wiring",
          "neuron/coarse", "distill"):
    full = os.path.join(CLEAN, p)
    if full not in sys.path:
        sys.path.insert(0, full)

import s4_common as S4  # noqa: E402
import cut_config as CC  # noqa: E402
from wiring_io import load_best_wiring_probes  # noqa: E402
from exp1_pure_weight_spatial_3x3 import FastExactStage4Evaluator  # noqa: E402
from exp2_coadapted_read_write import (  # noqa: E402
    apply_deadspace_step_from_raw,
    extract_deadspace_raw_grad,
    precompute_probe_cache,
)
from exp3b_fast_barb_autopsy import job_test_from_s3  # noqa: E402
from train_s17_cluster import apply_deleted_mask_, make_NetS1, make_Z, verify_deleted_zero  # noqa: E402

S17_OUT = os.path.join(CLEAN, "neurons/out/s17")
OUT_DIR = os.path.join(CLEAN, "neurons/out/s18_reading")
os.makedirs(OUT_DIR, exist_ok=True)


@torch.no_grad()
def solve_psd_residual_write_step(A, m_cur, pcache, cfg: CC.CutConfig, lam_extra=0.25, lam_X_mult=5.0):
    """100% STRICTLY-PSD Residual Write Co-Adaptation step anchored around `m_cur`'s existing writes!

    Solves:
      min_{dW_extra, dSKIP_extra, db_extra}
        || dW_extra * aK_cur + (dSKIP_extra/s2) * s3_ds + (db_extra/s2) - E_cur ||_F^2
        + lam_extra * tr_K * ||dW_extra||_F^2 + (lam_extra * lam_X_mult) * tr_X * ||dSKIP_extra/s2||_F^2
    where E_cur is the exact remaining dead-space residual of `m_cur` in pre-bn2 conv2 units.

    Guaranteed strictly PSD (`Phi_cur^T Phi_cur >= 0`) -> NEVER explodes on any round!
    """
    D, K = cfg.D, cfg.K
    if len(D) == 0 or float(np.max(np.abs(cfg.child_weights))) == 0.0 or lam_extra is None:
        return copy.deepcopy(m_cur).eval()

    bA, bM = A.layer4[0], m_cur.layer4[0]
    K_t = torch.as_tensor(K, dtype=torch.long)
    D_t = torch.as_tensor(D, dtype=torch.long)
    nK, nD = len(K), len(D)
    dim_feat = nK * 9 + 256 + 1

    cw = torch.as_tensor(cfg.child_weights, dtype=torch.float32)
    W2_K_orig = bA.conv2.weight[:, K_t].detach().float()
    W2_K_cur = bM.conv2.weight[:, K_t].detach().float()
    W2_D_w = bA.conv2.weight[:, D_t].detach().float() * cw[None, :, None, None]
    s2, _ = S4.TB._bn_affine(bA.bn2)
    s2_4d = s2.float().view(1, 512, 1, 1)
    d_bn2_b = (bM.bn2.bias - bA.bn2.bias).detach().float().view(1, 512, 1, 1)

    s3 = pcache["s3"]
    a_orig_all = pcache["a40"]
    sw = pcache["sw"]
    xd_all = pcache["xd_all"]
    N = len(s3)

    G_cur = torch.zeros((dim_feat, dim_feat), dtype=torch.float32)
    RHS_cur = torch.zeros((dim_feat, 512), dtype=torch.float32)
    n_cells = 0.0
    res_sq_before = 0.0

    for bi, i in enumerate(range(0, N, 128)):
        xb = s3[i:i + 128]
        wb = sw[i:i + 128]
        a_orig = a_orig_all[i:i + 128]
        aK_cur = F.relu(bM.bn1(bM.conv1(xb)))[:, K_t]

        # Remaining exact residual in pre-bn2 conv2 units: (B, 512, 7, 7)
        y_teacher = F.conv2d(a_orig[:, D_t], W2_D_w, padding=1) + F.conv2d(a_orig[:, K_t], W2_K_orig, padding=1)
        y_cur = F.conv2d(aK_cur, W2_K_cur, padding=1)
        d_skip_out = (bM.downsample(xb) - bA.downsample(xb) + d_bn2_b) / s2_4d.clamp_min(1e-6)
        E_pre = y_teacher - (y_cur + d_skip_out)  # (B, 512, 7, 7)
        E_flat = E_pre.permute(0, 2, 3, 1).reshape(-1, 512)

        uK_cur = F.unfold(aK_cur, kernel_size=3, padding=1).permute(0, 2, 1).reshape(-1, nK * 9)
        xd = xd_all[bi]
        ones = torch.ones((uK_cur.shape[0], 1), dtype=uK_cur.dtype)
        Phi = torch.cat([uK_cur, xd, ones], dim=1)

        w_cell = wb[:, None].expand(len(xb), 49).reshape(-1)
        w_sqrt = w_cell.sqrt()[:, None]
        Phi_w = Phi * w_sqrt
        E_w = E_flat * w_sqrt

        n_cells += float(w_cell.sum())
        res_sq_before += float(E_w.pow(2).sum())
        G_cur += Phi_w.T @ Phi_w
        RHS_cur += Phi_w.T @ E_w

    G_np = (G_cur.double() / max(n_cells, 1.0)).numpy()
    RHS_np = (RHS_cur.double() / max(n_cells, 1.0)).numpy()
    G_np = 0.5 * (G_np + G_np.T)

    L, G_reg = CC._factorize_gram(
        G_np, nK, ridge_K=lam_extra, has_X=True, ridge_X=lam_extra * lam_X_mult, use_bias=True
    )
    assert L is not None, "Strictly-PSD residual write matrix must pass Cholesky!"
    sol = CC._solve_with_factor(L, G_reg, RHS_np)

    dW2_extra = sol[:nK * 9].T.reshape(512, nK, 3, 3)
    s2_np = s2.detach().double().numpy()
    dSKIP_extra = sol[nK * 9:nK * 9 + 256] * s2_np[None, :]
    d_bn2_extra = sol[-1] * s2_np

    bm = copy.deepcopy(m_cur).eval()
    bm.layer4[0].conv2.weight[:, K_t] += torch.as_tensor(dW2_extra, dtype=bm.layer4[0].conv2.weight.dtype)
    bm.layer4[0].bn2.bias += torch.as_tensor(d_bn2_extra, dtype=bm.layer4[0].bn2.bias.dtype)
    bm = S4.add_skip_delta(bm, dSKIP_extra)
    apply_deleted_mask_(bm, D_t)
    assert verify_deleted_zero(bm, D) == 0.0
    return bm


@torch.no_grad()
def build_psd_deadspace_model(
    A, pcache, cfg: CC.CutConfig,
    ridge_K_init=1e-3, ridge_X_init=1e-2,
    n_rounds=1, eta=0.35, lam_s3=0.80, gate_mode="hard",
    lam_extra=0.25, freeze_reads=False, random_null_seed=None,
    m_W0_pre=None,
):
    """Unified Strictly-PSD Dead-Space Read + Write Co-Adaptation Calculator.

    Supports:
      - `freeze_reads=True` (strict 0.00% drift write-only toggle!)
      - `child_weights = 0` -> exact raw `Z` (`0.00%` drift)
      - `D = []` -> exact original `A` (`0.00%` drift)
      - Arbitrary `n_rounds >= 1` strictly-PSD alternating (Dead-Space Read -> Residual Write)!
    """
    if len(cfg.D) == 0 or float(np.max(np.abs(cfg.child_weights))) == 0.0:
        return make_Z(A, cfg.D), dict(rel_dW1=0.0, sec=0.0)

    ts = time.time()
    if m_W0_pre is not None:
        m = copy.deepcopy(m_W0_pre).eval()
    else:
        m, _ = CC.apply_cut_config(
            A, pcache["G_master_full"], cfg,
            ridge_K=ridge_K_init, has_X=True, ridge_X=ridge_X_init, use_bias=True,
        )
    if freeze_reads or n_rounds == 0 or eta == 0.0:
        return m, dict(rel_dW1=0.0, sec=round(time.time() - ts, 3))

    for rd in range(n_rounds):
        eta_r = eta / math.sqrt(rd + 1.0)
        rg = extract_deadspace_raw_grad(A, m, pcache, cfg, gate_mode=gate_mode)
        m_r, _ = apply_deadspace_step_from_raw(
            A, m, pcache, cfg, rg, eta=eta_r, lam_s3=lam_s3,
            random_null_seed=(None if random_null_seed is None else random_null_seed + rd),
        )
        if lam_extra is not None:
            m = solve_psd_residual_write_step(A, m_r, pcache, cfg, lam_extra=lam_extra)
        else:
            m = m_r

    K_t = torch.as_tensor(cfg.K, dtype=torch.long)
    W0 = A.layer4[0].conv1.weight[K_t].detach().double()
    W1 = m.layer4[0].conv1.weight[K_t].detach().double()
    rel_dw1 = float((W1 - W0).norm() / W0.norm().clamp_min(1e-12))
    return m, dict(rel_dW1=round(rel_dw1, 4), sec=round(time.time() - ts, 3))


def adaptive_ridge(nK, base_rK, base_rX, n_ref=256):
    """Scale initial ridge smoothly with nK so small cuts (n11, nK=501) don't under-regularize."""
    scale = max(1.0, (nK / float(n_ref)) ** 2)
    return base_rK * scale, base_rX * max(1.0, nK / float(n_ref))


def main():
    t0 = time.time()
    torch.set_grad_enabled(False)
    print("=== Session 18, Phase 3: Strictly-PSD 5-Cut x 4-Suite Stacking Benchmark ===", flush=True)

    A = S4.load_A().eval()
    bundle = torch.load(os.path.join(S17_OUT, "s17_bundle.pt"), map_location="cpu", weights_only=False)
    props = torch.load(os.path.join(CLEAN, "neurons/out/s15/cache_prop.pt"), map_location="cpu", weights_only=False)
    G_real_full = CC.build_master_gram(props["real"]["a40"], props["real"]["s3"])

    fraig_probes = load_best_wiring_probes()
    G_fraig_obj = torch.load(os.path.join(CLEAN, "neurons/out/wiring/best_wiring_master_gram.pt"),
                             map_location="cpu", weights_only=False)
    G_fraig_full = G_fraig_obj["G_master"] if isinstance(G_fraig_obj, dict) else G_fraig_obj
    if isinstance(G_fraig_full, torch.Tensor):
        G_fraig_full = G_fraig_full.double().numpy()

    suites = torch.load(os.path.join(OUT_DIR, "suites_4_cache.pt"), map_location="cpu", weights_only=False)
    cache_held = S4.load_or_build_cache()["held"]
    snames = ("imagenet_1k", "cifar100_1k", "docs_285", "shifted_1k")
    ev_held = FastExactStage4Evaluator(A, cache_held, dev="cpu")
    evs = {sn: FastExactStage4Evaluator(A, suites[sn], dev="cpu") for sn in snames}
    assert ev_held.identity_max_kl < 1e-4

    pc_fraig = precompute_probe_cache(A, fraig_probes["probe_s3"], G_fraig_full,
                                      sample_weights=fraig_probes.get("sample_weights"))
    pc_real = precompute_probe_cache(A, props["real"]["s3"][:512], G_real_full)
    print(f"Caches ready in {time.time() - t0:.1f}s", flush=True)

    all_cuts = ("n11", "n64", "n192", "w50p_40", "n384")
    cfgs = {cn: CC.CutConfig(D=bundle["cuts"][cn]["D"], K=bundle["cuts"][cn]["K"], name=cn) for cn in all_cuts}

    z_held = {}
    z_test = {cn: {} for cn in all_cuts}
    for cn in all_cuts:
        Z = make_Z(A, cfgs[cn].D)
        _, z_held[cn] = ev_held.eval_model(Z, K=cfgs[cn].K)
        for sn in snames:
            _, z_test[cn][sn] = evs[sn].eval_model(Z, K=cfgs[cn].K)

    # Precompute FRAIG write-only & RealS1 write-only on all 5 cuts (with adaptive ridge for n11!)
    # First check best base ridge on held for FRAIG (including n11!)
    fraig_W0, real_W0 = {}, {}
    fraig_r_map = {}
    for cn in all_cuts:
        nK = len(cfgs[cn].K)
        # Check held ridge on n11/n64 cleanly using the exact wiring audit settings
        rK_f, rX_f = (3e-3, 3e-2) if nK >= 440 else (1e-3, 1e-2)
        fraig_r_map[cn] = (rK_f, rX_f)
        fraig_W0[cn], _ = CC.apply_cut_config(A, G_fraig_full, cfgs[cn], ridge_K=rK_f, has_X=True, ridge_X=rX_f)
        real_W0[cn], _ = CC.apply_cut_config(A, G_real_full, cfgs[cn], ridge_K=1e-2, has_X=True, ridge_X=5e-2)

    # ---- PHASE 3a: Held Calibration of Strictly-PSD Residual Write Co-Adaptation ----
    print("\n=== Phase 3a: Held Selection of Strictly-PSD Read + Residual Write (Zero-Photo FRAIG) ===", flush=True)
    tune_cuts = ("n11", "w50p_40", "n384")
    w0_held = {cn: ev_held.eval_model(fraig_W0[cn], kl_Z=z_held[cn], K=cfgs[cn].K)[0]["rec_all"] for cn in tune_cuts}
    w0_avg = float(np.mean(list(w0_held.values())))
    print(f"  FRAIG_W0 held: n11={w0_held['n11']*100:.2f}%, w50p_40={w0_held['w50p_40']*100:.2f}%, n384={w0_held['n384']*100:.2f}% | avg={w0_avg*100:.2f}%", flush=True)

    held_grid = []
    # Screen: 1-step R-only (lam_extra=None) vs 1-step/2-step/3-step strictly-PSD residual write!
    candidates = [
        ("DS1_Ronly_e35", dict(n_rounds=1, eta=0.35, lam_s3=0.80, gate_mode="hard", lam_extra=None)),
        ("DS1_Ronly_e60", dict(n_rounds=1, eta=0.60, lam_s3=0.80, gate_mode="hard", lam_extra=None)),
        ("DS1_PSD_e35_l025", dict(n_rounds=1, eta=0.35, lam_s3=0.80, gate_mode="hard", lam_extra=0.25)),
        ("DS1_PSD_e35_l100", dict(n_rounds=1, eta=0.35, lam_s3=0.80, gate_mode="hard", lam_extra=1.00)),
        ("DS1_PSD_e60_l025", dict(n_rounds=1, eta=0.60, lam_s3=0.80, gate_mode="hard", lam_extra=0.25)),
        ("DS1_PSD_e60_l100", dict(n_rounds=1, eta=0.60, lam_s3=0.80, gate_mode="hard", lam_extra=1.00)),
        ("DS1_PSD_e60_l050_lky", dict(n_rounds=1, eta=0.60, lam_s3=0.80, gate_mode="leaky_0.3", lam_extra=0.50)),
        ("DS2_PSD_e50_l025", dict(n_rounds=2, eta=0.50, lam_s3=0.80, gate_mode="hard", lam_extra=0.25)),
        ("DS2_PSD_e50_l100", dict(n_rounds=2, eta=0.50, lam_s3=0.80, gate_mode="hard", lam_extra=1.00)),
        ("DS2_PSD_e70_l050", dict(n_rounds=2, eta=0.70, lam_s3=0.80, gate_mode="hard", lam_extra=0.50)),
        ("DS3_PSD_e50_l050", dict(n_rounds=3, eta=0.50, lam_s3=0.80, gate_mode="hard", lam_extra=0.50)),
        ("DS3_PSD_e70_l100", dict(n_rounds=3, eta=0.70, lam_s3=0.80, gate_mode="hard", lam_extra=1.00)),
    ]
    best_name, best_kw, best_avg = None, None, -1e9
    for cname, ckw in candidates:
        sc = {}
        for cn in tune_cuts:
            rK_f, rX_f = fraig_r_map[cn]
            m, _ = build_psd_deadspace_model(A, pc_fraig, cfgs[cn], ridge_K_init=rK_f, ridge_X_init=rX_f,
                                             m_W0_pre=fraig_W0[cn], **ckw)
            sc[cn] = ev_held.eval_model(m, kl_Z=z_held[cn], K=cfgs[cn].K)[0]["rec_all"]
        avg = float(np.mean(list(sc.values())))
        held_grid.append(dict(name=cname, avg=round(avg, 5), scores={k: round(v, 5) for k, v in sc.items()}))
        print(f"  {cname:<22} | n11={sc['n11']*100:6.2f}% | w50p_40={sc['w50p_40']*100:6.2f}% | n384={sc['n384']*100:6.2f}% | avg={avg*100:6.2f}% ({(avg-w0_avg)*100:+.2f})", flush=True)
        if avg > best_avg:
            best_avg, best_name, best_kw = avg, cname, ckw

    print(f"  --> Held Winner (Zero-Photo FRAIG): {best_name} (avg={best_avg*100:.2f}%, delta={(best_avg-w0_avg)*100:+.2f} pts!)", flush=True)

    # ---- PHASE 3b: Full 5-Cut x 4-Suite Matrix + Paired Bootstrap 95% CIs + Job Gradient ----
    print("\n=== Phase 3b: Full 5-Cut x 4-Suite Matrix (Zero-Photo Stacked vs Baselines) ===", flush=True)
    # Pick both best 1-step & best multi-step from held_grid so we compare cleanly
    best_1step = max([c for c in candidates if c[0].startswith("DS1_")],
                     key=lambda c: next(h["avg"] for h in held_grid if h["name"] == c[0]))
    best_mstep = max([c for c in candidates if not c[0].startswith("DS1_")],
                     key=lambda c: next(h["avg"] for h in held_grid if h["name"] == c[0]))

    matrix = {}
    for cn in all_cuts:
        cpack = bundle["cuts"][cn]
        cfg = cfgs[cn]
        rK_f, rX_f = fraig_r_map[cn]
        m_s16 = make_NetS1(A, cpack)
        m_fw0 = fraig_W0[cn]
        m_ds1, info1 = build_psd_deadspace_model(A, pc_fraig, cfg, ridge_K_init=rK_f, ridge_X_init=rX_f,
                                                 m_W0_pre=m_fw0, **best_1step[1])
        m_dsm, infom = build_psd_deadspace_model(A, pc_fraig, cfg, ridge_K_init=rK_f, ridge_X_init=rX_f,
                                                 m_W0_pre=m_fw0, **best_mstep[1])
        m_rnd, _ = build_psd_deadspace_model(A, pc_fraig, cfg, ridge_K_init=rK_f, ridge_X_init=rX_f,
                                             m_W0_pre=m_fw0, random_null_seed=1803, **best_kw)
        # Oracle real baseline + same winning PSD dead-space rule!
        m_rw0 = real_W0[cn]
        m_rds, infor = build_psd_deadspace_model(A, pc_real, cfg, ridge_K_init=1e-2, ridge_X_init=5e-2,
                                                 m_W0_pre=m_rw0, **best_kw)

        models = {
            "s16_NetS1_W0": (m_s16, dict(rel_dW1=0.0, sec=0.0)),
            "FRAIG_W0": (m_fw0, dict(rel_dW1=0.0, sec=0.0)),
            f"FRAIG_DS1_{best_1step[0]}": (m_ds1, info1),
            f"FRAIG_DSm_{best_mstep[0]}": (m_dsm, infom),
            "CTRL_rand_read_null": (m_rnd, dict(rel_dW1=infom["rel_dW1"] if best_name == best_mstep[0] else info1["rel_dW1"], sec=0.0)),
            "RealS1_W0": (m_rw0, dict(rel_dW1=0.0, sec=0.0)),
            "RealS1_plus_DS": (m_rds, infor),
        }

        win_key = f"FRAIG_DS1_{best_1step[0]}" if best_name == best_1step[0] else f"FRAIG_DSm_{best_mstep[0]}"
        scores, kls = {}, {}
        print(f"\n  --- CUT {cn} (deleted={len(cfg.D)}/512 = {len(cfg.D)/512*100:.1f}%) ---", flush=True)
        for mname, (mm, minfo) in models.items():
            scores[mname] = dict(rel_dW1=minfo["rel_dW1"], sec=minfo["sec"])
            kls[mname] = {}
            for sn in snames:
                r, kl = evs[sn].eval_model(mm, kl_Z=z_test[cn][sn], K=cfg.K)
                scores[mname][sn] = dict(rec=round(r["rec_all"], 5), kl=round(r["kl"], 6), top1=round(r["top1"], 4))
                kls[mname][sn] = kl
            sc = scores[mname]
            avg_f3 = np.mean([sc[sn]["rec"] for sn in ("cifar100_1k", "docs_285", "shifted_1k")]) * 100
            avg_all = np.mean([sc[sn]["rec"] for sn in snames]) * 100
            scores[mname]["avg_foreign3"] = round(avg_f3 / 100.0, 5)
            scores[mname]["avg_all4"] = round(avg_all / 100.0, 5)
            print(f"    {mname:<28} (dW1={sc['rel_dW1']*100:4.1f}%, {sc['sec']:4.2f}s) | Img={sc['imagenet_1k']['rec']*100:6.2f}% | CIF={sc['cifar100_1k']['rec']*100:6.2f}% | Doc={sc['docs_285']['rec']*100:6.2f}% | Shf={sc['shifted_1k']['rec']*100:6.2f}% | f3={avg_f3:6.2f}% | all4={avg_all:6.2f}%", flush=True)

        # Paired 95% CIs for winning zero-photo stacked model
        boots = {
            "win_vs_FRAIG_W0": {sn: S4.paired_boot_diff(kls[win_key][sn], kls["FRAIG_W0"][sn], z_test[cn][sn]) for sn in snames},
            "win_vs_s16_NetS1": {sn: S4.paired_boot_diff(kls[win_key][sn], kls["s16_NetS1_W0"][sn], z_test[cn][sn]) for sn in snames},
            "win_vs_rand_null": {sn: S4.paired_boot_diff(kls[win_key][sn], kls["CTRL_rand_read_null"][sn], z_test[cn][sn]) for sn in snames},
            "RealDS_vs_RealW0": {sn: S4.paired_boot_diff(kls["RealS1_plus_DS"][sn], kls["RealS1_W0"][sn], z_test[cn][sn]) for sn in snames},
        }
        b_fw = boots["win_vs_FRAIG_W0"]
        b_s16 = boots["win_vs_s16_NetS1"]
        b_rnd = boots["win_vs_rand_null"]
        print(f"    CI win vs FRAIG_W0 : Img={b_fw['imagenet_1k']['diff']*100:+.2f}% {np.round(np.array(b_fw['imagenet_1k']['ci95'])*100,2).tolist()} | CIF={b_fw['cifar100_1k']['diff']*100:+.2f}% {np.round(np.array(b_fw['cifar100_1k']['ci95'])*100,2).tolist()} | Doc={b_fw['docs_285']['diff']*100:+.2f}% {np.round(np.array(b_fw['docs_285']['ci95'])*100,2).tolist()} | Shf={b_fw['shifted_1k']['diff']*100:+.2f}% {np.round(np.array(b_fw['shifted_1k']['ci95'])*100,2).tolist()}", flush=True)
        print(f"    CI win vs s16_NetS1: Img={b_s16['imagenet_1k']['diff']*100:+.2f}% | CIF={b_s16['cifar100_1k']['diff']*100:+.2f}% | Doc={b_s16['docs_285']['diff']*100:+.2f}% | Shf={b_s16['shifted_1k']['diff']*100:+.2f}% | vs_rand_Img={b_rnd['imagenet_1k']['diff']*100:+.2f}%", flush=True)

        # Kept-neuron job fidelity gradient audit (interior vs border on ImageNet & CIFAR-100)
        m_win = models[win_key][0]
        jobs = {
            dn: {
                sm: job_test_from_s3(A, m_win, suites[dn]["s3"], cfg.D, cfg.K, spatial_mode=sm)
                for sm in ("all", "interior", "border")
            }
            for dn in ("imagenet_1k", "cifar100_1k")
        }
        ji, jc = jobs["imagenet_1k"]["interior"], jobs["cifar100_1k"]["interior"]
        print(f"    Job Gradient (interior): Img(self={ji['self_corr_median']}, drift={ji['rel_l2_drift']*100:.1f}%, take>0.1={ji['n_takeover_gt_01']}/{len(cfg.K)}) | CIF(self={jc['self_corr_median']}, drift={jc['rel_l2_drift']*100:.1f}%, take>0.1={jc['n_takeover_gt_01']}/{len(cfg.K)})", flush=True)

        matrix[cn] = dict(
            n_deleted=len(cfg.D),
            win_key=win_key,
            scores=scores,
            bootstraps=boots,
            job_test=jobs,
        )

    # ---- PHASE 3c: Selective Per-Capability Dialing & Strict 0%-Drift Toggle Check ----
    print("\n=== Phase 3c: Selective Capability Dialing (CutConfig) + 0%-Drift Toggle ===", flush=True)
    # Build two disjoint 32-neuron branches from w50p_40's deleted set
    D_pool = cfgs["w50p_40"].D
    D_A, D_B = D_pool[:32], D_pool[32:64]
    D_AB = D_A + D_B
    K_AB = [i for i in range(512) if i not in set(D_AB)]
    cfg_AB = CC.CutConfig(D=D_AB, K=K_AB, name="disjoint_AB_64")
    Z_AB = make_Z(A, D_AB)
    _, kl_Z_AB = evs["imagenet_1k"].eval_model(Z_AB, K=K_AB)

    dial_res = {}
    for dlabel, wA, wB, freeze in (
        ("0_0_exact_Z", 0.0, 0.0, False),
        ("1_0_branchA_only_DS", 1.0, 0.0, False),
        ("0_1_branchB_only_DS", 0.0, 1.0, False),
        ("1_1_both_freeze_0drift", 1.0, 1.0, True),
        ("1_1_both_DS", 1.0, 1.0, False),
    ):
        cw = np.array([wA] * len(D_A) + [wB] * len(D_B), dtype=np.float64)
        m_d, dinfo = build_psd_deadspace_model(
            A, pc_fraig, cfg_AB.with_weights(cw), ridge_K_init=3e-3, ridge_X_init=3e-2,
            freeze_reads=freeze, **best_kw
        )
        r_d, _ = evs["imagenet_1k"].eval_model(m_d, kl_Z=kl_Z_AB, K=K_AB)
        dial_res[dlabel] = dict(rec=round(r_d["rec_all"], 5), kl=round(r_d["kl"], 6),
                                drift=r_d["kept_l40_drift"], rel_dW1=dinfo["rel_dW1"], sec=dinfo["sec"])
        print(f"  {dlabel:<24} | Img={r_d['rec_all']*100:6.2f}% | drift={r_d['kept_l40_drift']*100:5.2f}% | dW1={dinfo['rel_dW1']*100:4.1f}% | {dinfo['sec']:.2f}s", flush=True)

    out = dict(
        held_winner=dict(name=best_name, params=best_kw, held_avg=round(best_avg, 5), held_w0=round(w0_avg, 5)),
        held_grid=held_grid,
        matrix=matrix,
        selective_dialing=dial_res,
        elapsed_sec=round(time.time() - t0, 1),
    )
    out_p = os.path.join(OUT_DIR, "exp3_full_matrix_and_stacking.json")
    json.dump(out, open(out_p, "w"), indent=1)
    print(f"\nSaved {out_p} in {out['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()

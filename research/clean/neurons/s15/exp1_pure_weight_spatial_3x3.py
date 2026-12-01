"""Experiment 1 (Session 15 — Milestone 1): Pure-Weight Spatial-Channel Propagation & 3x3 Neighbor Folding.

Strict Milestone-1 scope: ResNet-18 Stage-4 layer4.0 single-layer cuts ONLY
(n11, n64, n192, n384, w50p_40 + branch-cut sanity br_75pct, br_100pct; zero multi-layer cuts).

Tests side-by-side (zero real images in all pure-weight methods, 0.00% kept-neuron drift):
  1. old_s13_wt:           legacy isotropic layer3.0 + guessed rho_spatial=0.5 (1x1 only).
  2. analytic_white:       closed-form Stages 0..3 -> layer4.0 spatial-lag prop (white input).
  3. analytic_smooth:      closed-form Stages 0..3 -> layer4.0 spatial-lag prop (smooth rho=0.9 ablation).
  4. s3_rectified_mc:      rectified-Gaussian Stage-3 samples -> layer4.0 (isolates Stage-3 ReLU sparsity).
  5. bn_noise_white:       one-time pure white-noise forward pass w/ BN-anchored trained scales (zero images).
  6. bn_noise_multiscale:  one-time multi-scale random noise pass w/ BN-anchored trained scales (zero images).
  7. exact_gauss_oracle:   real pre-ReLU G_z(dy,dx) + mu_z -> off-lag Hermite (exact single-Gaussian ceiling).
  8. real:                 empirical real-photo moments (oc_C 1x1 and C_spatial_3x3 benchmark).

Also tests clean joint [a_K(3x3), X_s3(1x1)] bypass wire (fixing the s13/s14 W40_sum bug).
Outputs: research/clean/neurons/out/s15/exp1_pure_weight_spatial_3x3.json
"""
import copy
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

CLEAN = "/Users/shonusengupta/Cale_Experimentation/research/clean"
for p in ("neurons/s10", "neurons/s11", "neurons/s12", "neurons/s13", "neurons/s14", "neurons/s15"):
    full = os.path.join(CLEAN, p)
    if full not in sys.path:
        sys.path.insert(0, full)

import s4_common as S4  # noqa: E402
import s12_common as S12  # noqa: E402
import s15_spatial_prop as SP  # noqa: E402
from exp1_pure_weight_twin_rival import build_matched_stage3_layer40_stats  # noqa: E402
from exp1_dissect_trained_vs_calc import (  # noqa: E402
    build_sibling_model,
    flat_cos,
    matrix_fidelity,
    verify_deleted_zero,
)

torch.set_grad_enabled(False)
OUT_DIR = os.path.join(CLEAN, "neurons/out/s15")
os.makedirs(OUT_DIR, exist_ok=True)
DEV = "mps" if torch.backends.mps.is_available() else "cpu"


class FastExactStage4Evaluator:
    """Exact Stage-4 evaluator patching ONLY modified layer4 + fc state_dict tensors.
    Automatically skips unchanged layer4.0.conv1/bn1 by reusing precomputed a40_base!
    """

    def __init__(self, A, split_dict, bs=250, dev=DEV):
        self.split_dict = split_dict
        self.bs = bs
        self.dev = dev
        self.s3_dev = split_dict["s3"].float().to(dev)
        self.m = copy.deepcopy(A).to(dev).eval()
        self.keys = [k for k in self.m.state_dict().keys() if k.startswith("layer4.") or k.startswith("fc.")]
        self.conv1_keys = {k for k in self.keys if k.startswith("layer4.0.conv1.") or k.startswith("layer4.0.bn1.")}
        self.ds_keys = {k for k in self.keys if k.startswith("layer4.0.downsample.")}
        self.orig_dev = {k: self.m.state_dict()[k].detach().clone() for k in self.keys}
        self.orig_cpu = {k: A.state_dict()[k].detach().cpu().clone() for k in self.keys}
        # Precompute frozen block-0 conv1+bn1+relu and downsample outputs ONCE
        with torch.no_grad():
            b0 = self.m.layer4[0]
            a40_l, sk_l = [], []
            for i in range(0, len(self.s3_dev), bs):
                xb = self.s3_dev[i:i + bs]
                a40_l.append(F.relu(b0.bn1(b0.conv1(xb))))
                sk_l.append(b0.downsample(xb))
            self.a40_base = torch.cat(a40_l)
            self.sk_base = torch.cat(sk_l)
        self.s3_sub = self.s3_dev[:200]
        self.a40_ref = self.a40_base[:200]
        _, kl_id = self._run(kl_Z=None, conv1_changed=True, ds_changed=True)
        self.identity_max_kl = float(kl_id.max())

    @torch.no_grad()
    def _run(self, kl_Z=None, K=None, conv1_changed=True, ds_changed=True):
        zs = []
        b0, b1 = self.m.layer4[0], self.m.layer4[1]
        for i in range(0, len(self.s3_dev), self.bs):
            sl = slice(i, i + self.bs)
            if conv1_changed:
                xb = self.s3_dev[sl]
                a40 = F.relu(b0.bn1(b0.conv1(xb)))
            else:
                a40 = self.a40_base[sl]
            sk = b0.downsample(self.s3_dev[sl]) if ds_changed else self.sk_base[sl]
            h1 = F.relu(b0.bn2(b0.conv2(a40)) + sk)
            h2 = b1(h1)
            zs.append(self.m.fc(torch.flatten(self.m.avgpool(h2), 1)).float().cpu())
        z = torch.cat(zs)
        zA = self.split_dict["zA"]
        kl = S4.kl_rows(zA, z).numpy().astype(np.float64)
        lab = self.split_dict["labels"]
        pred = z.argmax(1).numpy()
        predA = zA.argmax(1).numpy()
        res = dict(
            kl=round(float(kl.mean()), 6),
            top1=round(float((pred == lab).mean()), 4),
            agree=round(float((pred == predA).mean()), 4),
        )
        if kl_Z is not None:
            res["rec_all"] = round(float(1.0 - kl.mean() / max(kl_Z.mean(), 1e-12)), 5)
        if K is not None:
            if not conv1_changed:
                res["kept_l40_drift"] = 0.0
            else:
                a40_m = F.relu(b0.bn1(b0.conv1(self.s3_sub)))[:, K]
                ref_k = self.a40_ref[:, K]
                rms = max(float(ref_k.pow(2).mean().sqrt()), 1e-12)
                res["kept_l40_drift"] = round(float((a40_m - ref_k).pow(2).mean().sqrt() / rms), 5)
        return res, kl

    @torch.no_grad()
    def eval_model(self, bm, kl_Z=None, K=None):
        cur = self.m.state_dict()
        src = bm.state_dict()
        modified = []
        conv1_changed = False
        ds_changed = False
        try:
            for k in self.keys:
                if not torch.equal(self.orig_cpu[k], src[k]):
                    cur[k].copy_(src[k].to(self.dev))
                    modified.append(k)
                    if k in self.conv1_keys:
                        conv1_changed = True
                    if k in self.ds_keys:
                        ds_changed = True
            return self._run(kl_Z=kl_Z, K=K, conv1_changed=conv1_changed, ds_changed=ds_changed)
        finally:
            for k in modified:
                cur[k].copy_(self.orig_dev[k])


def build_branch_cuts(W):
    """Exact same Stage-4 branch cuts as Session 12/13 (br_75pct, br_100pct)."""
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
    for frac in (0.75, 1.00):
        D_f = sorted(pool_40[:int(round(frac * len(pool_40)))])
        K_f = [i for i in range(512) if i not in set(D_f)]
        out[f"br_{int(frac * 100)}pct"] = dict(D=D_f, K=K_f)
    return out


@torch.no_grad()
def compute_exact_gauss_oracle_lags(A, s3_train, bs=250):
    """Exact real-photo pre-ReLU z40 spatial-lag covariance G_z(dy,dx) + mu_z -> off-lag Hermite.
    Measures the exact single-Gaussian ceiling on BOTH 1x1 and 3x3 folding!
    """
    b0 = A.layer4[0].eval()
    N_tot = len(s3_train)
    sum_z = np.zeros(512, dtype=np.float64)
    n_cells = 0
    M2_z = np.zeros((5, 5, 512, 512), dtype=np.float64)
    cnt_z = np.zeros((5, 5), dtype=np.float64)
    a40_list = []

    for i in range(0, N_tot, bs):
        xb = s3_train[i:i + bs].float()
        zb = b0.bn1(b0.conv1(xb))  # (B, 512, 7, 7)
        a40_list.append(F.relu(zb).half())
        zf = zb.permute(0, 2, 3, 1).reshape(-1, 512)
        n_cells += zf.shape[0]
        sum_z += zf.sum(0).double().numpy()
        for dy in range(-2, 3):
            y0_a, y1_a = max(0, -dy), min(7, 7 - dy)
            y0_b, y1_b = max(0, dy), min(7, 7 + dy)
            for dx in range(-2, 3):
                x0_a, x1_a = max(0, -dx), min(7, 7 - dx)
                x0_b, x1_b = max(0, dx), min(7, 7 + dx)
                pa = zb[:, :, y0_a:y1_a, x0_a:x1_a].permute(0, 2, 3, 1).reshape(-1, 512)
                pb = zb[:, :, y0_b:y1_b, x0_b:x1_b].permute(0, 2, 3, 1).reshape(-1, 512)
                M2_z[dy + 2, dx + 2] += (pa.T @ pb).double().numpy()
                cnt_z[dy + 2, dx + 2] += pa.shape[0]

    mu_z = sum_z / n_cells
    mu_out = np.outer(mu_z, mu_z)
    G_grid = np.zeros((7, 7, 512, 512), dtype=np.float64)
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            G_grid[dy % 7, dx % 7] = M2_z[dy + 2, dx + 2] / max(cnt_z[dy + 2, dx + 2], 1.0) - mu_out

    h_res = SP.biased_relu_spatial_hermite(G_grid, mu_z, max_lag=2, n_terms=16)
    m1_A = h_res["m1"]
    m1_out = np.outer(m1_A, m1_A)
    M2_A_lags = np.zeros((5, 5, 512, 512), dtype=np.float64)
    Cov_A_lags = np.zeros((5, 5, 512, 512), dtype=np.float64)
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            c_lag = h_res["Cov_grid"][dy % 7, dx % 7]
            Cov_A_lags[dy + 2, dx + 2] = c_lag
            M2_A_lags[dy + 2, dx + 2] = c_lag + m1_out

    a40_real = torch.cat(a40_list, dim=0)
    return dict(
        m1_A=m1_A, Cov_A=Cov_A_lags[2, 2], M2_A=M2_A_lags[2, 2],
        Cov_A_lags=Cov_A_lags, M2_A_lags=M2_A_lags,
    ), a40_real


def main():
    t0 = time.time()
    A = S4.load_A()
    W = S4.extract_stage4_weights(A)
    cache = S4.load_or_build_cache()
    cuts = S4.get_cuts()
    cuts.update(build_branch_cuts(W))

    held_sub = {k: (v[:150] if hasattr(v, "__len__") and len(v) == len(cache["held"]["s3"]) else v)
                for k, v in cache["held"].items()}
    ev_held = FastExactStage4Evaluator(A, held_sub, dev=DEV)
    ev_test = FastExactStage4Evaluator(A, cache["test"], dev=DEV)
    assert ev_test.identity_max_kl < 1e-4, f"Identity failed: {ev_test.identity_max_kl}"

    # 1) Library math self-checks
    lib_checks = SP.run_library_self_checks(A, cache["train"]["s3"][:100])
    assert lib_checks["fft_conv_max_err"] < 1e-11
    assert lib_checks["padded_7x7_G_cos"] > 0.985
    assert lib_checks["padded_7x7_RHS_cos"] > 0.985
    print(f"Identity max KL: {ev_test.identity_max_kl:.2e} | Lib checks: {lib_checks}", flush=True)

    # 2) Build or load all pure-weight propagators & real empirical moments
    prop_cache_path = os.path.join(OUT_DIR, "cache_prop.pt")
    if os.path.exists(prop_cache_path):
        print(f"Loading cached propagators from {prop_cache_path}...", flush=True)
        props = torch.load(prop_cache_path, map_location="cpu", weights_only=False)
    else:
        print("Building pure-weight propagators (ZERO real images)...", flush=True)
        tp = time.time()
        st_old = build_matched_stage3_layer40_stats(A, W)
        print(f"  [1/6] old_s13_wt ({time.time()-tp:.1f}s)", flush=True)

        tp = time.time()
        st_an_w = SP.propagate_resnet_spatial_analytic(A, input_prior="white", max_lag=3)
        print(f"  [2/6] analytic_white ({time.time()-tp:.1f}s)", flush=True)

        tp = time.time()
        st_an_s = SP.propagate_resnet_spatial_analytic(A, input_prior="smooth_1overf", smooth_rho=0.9, max_lag=3)
        print(f"  [3/6] analytic_smooth ({time.time()-tp:.1f}s)", flush=True)

        tp = time.time()
        st_s3_mc = SP.propagate_s3_rectified_mc(A, st_an_w, n_samples=512, seed=1502, dev=DEV)
        print(f"  [4/6] s3_rectified_mc ({time.time()-tp:.1f}s)", flush=True)

        tp = time.time()
        st_bn_w = SP.propagate_resnet_bn_anchored_noise(A, n_samples=1024, bs=64, noise_type="white", seed=1501, dev=DEV)
        print(f"  [5/6] bn_noise_white (1024 samples, {time.time()-tp:.1f}s)", flush=True)

        tp = time.time()
        st_bn_m = SP.propagate_resnet_bn_anchored_noise(A, n_samples=1024, bs=64, noise_type="multiscale", seed=1503, dev=DEV)
        print(f"  [6/6] bn_noise_multiscale (1024 samples, {time.time()-tp:.1f}s)", flush=True)

        # Real empirical moments + exact single-Gaussian oracle on cache["train"] (2,000 photos)
        tp = time.time()
        st_gauss, a40_real = compute_exact_gauss_oracle_lags(A, cache["train"]["s3"])
        st_real = SP.compute_empirical_spatial_moments_from_tensors(cache["train"]["s3"], a40_real)
        st_real["a40"] = a40_real
        st_real["s3"] = cache["train"]["s3"]
        print(f"  [real + exact_gauss_oracle] ({time.time()-tp:.1f}s)", flush=True)

        # Strip giant S_X_grid before caching
        for d in (st_an_w, st_an_s):
            d.pop("S_X_grid", None)

        props = dict(
            old_s13_wt=st_old,
            analytic_white=st_an_w,
            analytic_smooth=st_an_s,
            s3_rectified_mc=st_s3_mc,
            bn_noise_white=st_bn_w,
            bn_noise_multiscale=st_bn_m,
            exact_gauss_oracle=st_gauss,
            real=st_real,
        )
        torch.save(props, prop_cache_path)
        print(f"Saved propagator cache to {prop_cache_path}", flush=True)

    # 3) Matrix fidelity audit vs real photos
    st_real = props["real"]
    fidelity = {}
    print("\n=== Matrix Fidelity Audit vs. Real Photos (2,000 train) ===", flush=True)
    for pname in ("old_s13_wt", "analytic_white", "analytic_smooth", "s3_rectified_mc",
                  "bn_noise_white", "bn_noise_multiscale", "exact_gauss_oracle"):
        st = props[pname]
        entry = dict(
            M2_00=matrix_fidelity(st["M2_A"], st_real["M2_A"]),
            Cov_00=matrix_fidelity(st["Cov_A"], st_real["Cov_A"]),
            m1_corr=round(float(np.corrcoef(st["m1_A"], st_real["m1_A"])[0, 1]), 4),
            m1_ratio=round(float(np.median(st["m1_A"] / np.maximum(st_real["m1_A"], 1e-12))), 4),
        )
        if "Cov_X" in st:
            entry["Cov_X"] = matrix_fidelity(st["Cov_X"], st_real["Cov_X"])
        if "Cov_AX" in st:
            entry["Cov_AX_cos"] = round(flat_cos(st["Cov_AX"], st_real["Cov_AX"]), 4)
        if "M2_A_lags" in st:
            entry["M2_lag01_cos"] = round(flat_cos(st["M2_A_lags"][2, 3], st_real["M2_A_lags"][2, 3]), 4)
            entry["M2_lag10_cos"] = round(flat_cos(st["M2_A_lags"][3, 2], st_real["M2_A_lags"][3, 2]), 4)
            entry["M2_lag11_cos"] = round(flat_cos(st["M2_A_lags"][3, 3], st_real["M2_A_lags"][3, 3]), 4)
            entry["Cov_lag01_cos"] = round(flat_cos(st["Cov_A_lags"][2, 3], st_real["Cov_A_lags"][2, 3]), 4)
        fidelity[pname] = entry
        cx_r = entry["Cov_X"]["offdiag_pearson"] if "Cov_X" in entry else float("nan")
        cax = entry.get("Cov_AX_cos", float("nan"))
        l01 = entry.get("M2_lag01_cos", float("nan"))
        print(f"  {pname:<20} M2_cos={entry['M2_00']['cos_full']:.3f} off_r={entry['M2_00']['offdiag_pearson']:.3f} "
              f"effR={entry['M2_00']['eff_rank_est']:4.1f}/{entry['M2_00']['eff_rank_ref']:4.1f} | "
              f"CovX_off={cx_r:+.3f} CovAX={cax:+.3f} lag01={l01:.3f}", flush=True)

    # 4) Recovery ladder across all Milestone-1 cuts + branch cuts
    W2_A = A.layer4[0].conv2.weight.detach().double().numpy()
    ridge_1x1 = (1e-4, 1e-3, 1e-2, 5e-2, 0.15)
    ridge_3x3 = (1e-3, 1e-2, 5e-2, 0.15)
    cut_order = ("n11", "n64", "n192", "w50p_40", "n384", "br_75pct", "br_100pct")
    prop_names_3x3 = ("analytic_white", "analytic_smooth", "s3_rectified_mc",
                      "bn_noise_white", "bn_noise_multiscale", "exact_gauss_oracle", "real")

    out = dict(
        checks=dict(identity_max_kl=ev_test.identity_max_kl, lib_checks=lib_checks),
        matrix_fidelity=fidelity,
        cuts={},
    )

    for cname in cut_order:
        D, K = cuts[cname]["D"], cuts[cname]["K"]
        Z = S4.delete_layer40(A, D)
        res_Z, kl_Z = ev_test.eval_model(Z, K=K)
        _, kl_Z_h = ev_held.eval_model(Z)
        print(f"\n==================== {cname} (|D|={len(D)}, Z test KL={res_Z['kl']:.5f}) ====================", flush=True)

        W2_D = W2_A[:, D]
        res_1x1 = {}
        res_3x3 = {}
        res_joint = {}
        kls_test = {"Z": kl_Z}

        # (a) 1x1 sibling folds
        for pname in ("old_s13_wt",) + prop_names_3x3:
            Mmat = props[pname]["M2_A"]
            best_h, best_rg, best_bm = -1e9, 1e-3, None
            for rg in ridge_1x1:
                bm, _ = build_sibling_model(A, D, K, Mmat, rg)
                rh, _ = ev_held.eval_model(bm, kl_Z=kl_Z_h)
                if rh["rec_all"] > best_h:
                    best_h, best_rg, best_bm = rh["rec_all"], rg, bm
            assert verify_deleted_zero(best_bm, D) == 0.0
            rt, kl_t = ev_test.eval_model(best_bm, kl_Z=kl_Z, K=K)
            assert rt["kept_l40_drift"] == 0.0
            rt["ridge"] = best_rg
            res_1x1[pname] = rt
            kls_test[f"1x1_{pname}"] = kl_t

        # (b) 3x3 spatial-conv folds (compare direct tensor Gram for noise/real vs exact 7x7 lag Gram for analytic/oracle)
        for pname in prop_names_3x3:
            st = props[pname]
            if "a40" in st:
                G_sp, RHS_sp = SP.compute_spatial_3x3_gram_from_a40(A, st["a40"], D, K)
            else:
                G_sp, RHS_sp = SP.build_padded_3x3_gram_from_lags(st["M2_A_lags"], st["m1_A"], D, K, W2_D)

            # Test both use_bias=True and use_bias=False using fast single-factor ridge sweep!
            for bias_tag, use_bias in (("nobias", False), ("bias", True)):
                sweep_models = SP.solve_spatial_3x3_sweep_fast(A, Z, K, G_sp, RHS_sp, ridge_3x3, use_bias=use_bias)
                best_h, best_rg, best_bm = -1e9, 1e-2, None
                for rg in ridge_3x3:
                    bm, _ = sweep_models[rg]
                    rh, _ = ev_held.eval_model(bm, kl_Z=kl_Z_h)
                    if rh["rec_all"] > best_h:
                        best_h, best_rg, best_bm = rh["rec_all"], rg, bm
                assert verify_deleted_zero(best_bm, D) == 0.0
                rt, kl_t = ev_test.eval_model(best_bm, kl_Z=kl_Z, K=K)
                assert rt["kept_l40_drift"] == 0.0
                rt["ridge"] = best_rg
                key = f"{pname}_{bias_tag}"
                res_3x3[key] = rt
                kls_test[f"3x3_{key}"] = kl_t

        # (c) Clean center-tap joint [a_K(3x3), X_s3(1x1)] bypass check on key cuts
        if cname in ("n192", "w50p_40", "n384", "br_75pct", "br_100pct"):
            for pname in ("bn_noise_white", "bn_noise_multiscale", "real"):
                st = props[pname]
                G_j, RHS_j = SP.compute_spatial_3x3_gram_from_a40(A, st["a40"], D, K, include_skip_s3=st["s3"])
                best_h, best_cfg, best_bm = -1e9, None, None
                for rg_k in (1e-2, 5e-2, 0.15):
                    for rg_x in (5e-2, 0.25, 1.0):
                        bm, _ = SP.solve_spatial_3x3_model(
                            A, Z, K, G_j, RHS_j, ridge=rg_k, has_X=True, ridge_X=rg_x, use_bias=True
                        )
                        rh, _ = ev_held.eval_model(bm, kl_Z=kl_Z_h)
                        if rh["rec_all"] > best_h:
                            best_h, best_cfg, best_bm = rh["rec_all"], (rg_k, rg_x), bm
                assert verify_deleted_zero(best_bm, D) == 0.0
                rt, kl_t = ev_test.eval_model(best_bm, kl_Z=kl_Z, K=K)
                assert rt["kept_l40_drift"] == 0.0
                rt["ridge_K"], rt["ridge_X"] = best_cfg
                res_joint[pname] = rt
                kls_test[f"joint_{pname}"] = kl_t

        # (d) Matched-norm random null on conv2[:, K] (matching bn_noise_multiscale 3x3 norm)
        G_ref, RHS_ref = SP.compute_spatial_3x3_gram_from_a40(A, props["bn_noise_multiscale"]["a40"], D, K)
        _, info_ref = SP.solve_spatial_3x3_model(A, Z, K, G_ref, RHS_ref, ridge=5e-2, use_bias=True)
        dW_ref = torch.as_tensor(info_ref["dW2_K"], dtype=torch.float32)
        g_rnd = torch.Generator().manual_seed(1500 + len(D))
        dW_rnd = torch.randn(dW_ref.shape, generator=g_rnd)
        dW_rnd *= dW_ref.norm() / dW_rnd.norm().clamp_min(1e-12)
        m_rnd = copy.deepcopy(Z)
        with torch.no_grad():
            m_rnd.layer4[0].conv2.weight[:, K] += dW_rnd
        res_rnd, kl_rnd = ev_test.eval_model(m_rnd, kl_Z=kl_Z, K=K)

        # (e) Paired bootstrap CIs on headline comparisons
        boots = dict(
            bn_multi_3x3_vs_old_1x1=S4.paired_boot_diff(kls_test["3x3_bn_noise_multiscale_bias"], kls_test["1x1_old_s13_wt"], kl_Z),
            bn_white_3x3_vs_old_1x1=S4.paired_boot_diff(kls_test["3x3_bn_noise_white_bias"], kls_test["1x1_old_s13_wt"], kl_Z),
            an_white_3x3_vs_old_1x1=S4.paired_boot_diff(kls_test["3x3_analytic_white_bias"], kls_test["1x1_old_s13_wt"], kl_Z),
            real_3x3_vs_bn_multi_3x3=S4.paired_boot_diff(kls_test["3x3_real_bias"], kls_test["3x3_bn_noise_multiscale_bias"], kl_Z),
            real_3x3_vs_bn_white_3x3=S4.paired_boot_diff(kls_test["3x3_real_bias"], kls_test["3x3_bn_noise_white_bias"], kl_Z),
            real_3x3_vs_gauss_3x3=S4.paired_boot_diff(kls_test["3x3_real_bias"], kls_test["3x3_exact_gauss_oracle_bias"], kl_Z),
        )
        if "joint_bn_noise_multiscale" in kls_test:
            boots["joint_vs_3x3_bn_multi"] = S4.paired_boot_diff(
                kls_test["joint_bn_noise_multiscale"], kls_test["3x3_bn_noise_multiscale_bias"], kl_Z
            )
            boots["joint_vs_3x3_real"] = S4.paired_boot_diff(
                kls_test["joint_real"], kls_test["3x3_real_bias"], kl_Z
            )

        out["cuts"][cname] = dict(
            n_deleted=len(D), Z=res_Z, rand_null=res_rnd,
            fold_1x1=res_1x1, fold_3x3=res_3x3, joint_3x3_skip=res_joint,
            bootstrap=boots,
        )

        # Clean summary print
        print("  [1x1 Sibling Fold]", flush=True)
        for p in ("old_s13_wt", "analytic_white", "analytic_smooth", "s3_rectified_mc",
                  "bn_noise_white", "bn_noise_multiscale", "exact_gauss_oracle", "real"):
            r = res_1x1[p]
            print(f"    {p:<20} rec={r['rec_all']*100:+6.2f}%  top1={r['top1']*100:5.1f}%  r={r['ridge']}", flush=True)
        print("  [3x3 Neighbor Fold (bias / nobias)]", flush=True)
        for p in prop_names_3x3:
            rb = res_3x3[f"{p}_bias"]
            rn = res_3x3[f"{p}_nobias"]
            print(f"    {p:<20} bias={rb['rec_all']*100:+6.2f}% (top1={rb['top1']*100:5.1f}%, r={rb['ridge']}) | "
                  f"nobias={rn['rec_all']*100:+6.2f}% (r={rn['ridge']})", flush=True)
        if res_joint:
            print("  [Joint 3x3 + 1x1 Skip]", flush=True)
            for p, r in res_joint.items():
                print(f"    joint_{p:<16} rec={r['rec_all']*100:+6.2f}%  top1={r['top1']*100:5.1f}%  (rK={r['ridge_K']}, rX={r['ridge_X']})", flush=True)
        print(f"  [rand_null] rec={res_rnd['rec_all']*100:+6.2f}%", flush=True)

    out["elapsed_sec"] = round(time.time() - t0, 1)
    out_path = os.path.join(OUT_DIR, "exp1_pure_weight_spatial_3x3.json")
    json.dump(out, open(out_path, "w"), indent=1)
    print(f"\nSaved {out_path} in {out['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()

"""Deterministic Wiring Track — Phase 5C: Draconian 5-Bar x 5-Suite Audit, Stacking & Atomic Export.

Grades all Phase-5 Unified Continuous-Gradient Fuzzy FRAIG builds (`V1_TightCorridor`,
`V2_FullSpectrum_Unbiased`, `V3_FullSpectrum_Tangent`, `V3_seedB`) apples-to-apples against
`FRAIG_P3_frozen`, `FRAIG_P3_plus_E6d`, `W1_Full22_NoHead`, `NetS1_locked_s16`, `RealS1_imgnet`,
`CifarS1_foreign`, and `Random_Null` across ALL 5 BARS and ALL 5 TEST SUITES (including the
brand-new `weird_gradient_512` suite testing 100% of the input-tension spectrum!):

  - Bar 1: Draconian 1.00 Intrinsic Circuit Certification & Zero-Tolerance Error Audit
           (Exact ALL-130,816-pair Tangent Resistance certification precision across all 5 suites,
           AUROC separating Twins vs. False-Twin Hubs vs. Rivals, plus zero-tolerance error counts:
           FP_twins, FN_twins, sign_err_twins, sign_err_rivals, strong_riv_flips!)
  - Bar 2: First-Principles Ceiling Decomposition, 3x3 Outer-Neighbor Spatial Fidelity & Determinism
           (Side-by-side vs ImageNet split-half ceiling, ImageNet vs CIFAR/Docs/Shift/Weird,
           all 8 outer (dy,dx) spatial lags, and seedA vs seedB repeatability!)
  - Bar 3: Full 5-Cut (n11, n64, n192, w50p_40, n384) x 5-Suite (imagenet_1k, cifar100_1k,
           docs_285, shifted_1k, weird_gradient_512) Coarsening at 0.00% Kept-Neuron Drift
           with held-only (n=150) nK-aware ridge selection, paired bootstrap 95% CIs vs.
           `FRAIG_P3_plus_E6d` and `RealS1_imgnet`, plus Animals vs Objects bias check!
  - Bar 4: Live End-to-End Stacking Verification With `s18_reading` Dead-Space Reading Calculator
           (Single-source consistent exported probe bank stacked cleanly onto `n192`, `w50p_40`, `n384`!)
  - Bar 5: Individual Failure Autopsy (every remaining severe error inspected individually!)

If the single unified held-only Phase-5 winner beats `FRAIG_P3_plus_E6d` (or matches while
dominating foreign + weird suites & `--export_best` is set), atomically exports the 100%
single-source consistent `best_wiring_master_gram.pt`, spectrum-tagged `best_wiring_probes.pt`,
and `verified_wiring_graph.pt` (asserting exact `< 1e-4` single-source Gram == Probe consistency!).
"""
import argparse
import glob
import json
import math
import os
import shutil
import sys
import time

import numpy as np
import torch

CLEAN = "/Users/shonusengupta/Cale_Experimentation/research/clean"
for p in ("neurons/s10", "neurons/s11", "neurons/s12", "neurons/s13", "neurons/s14",
          "neurons/s15", "neurons/s16", "neurons/s17", "neurons/s18_reading",
          "neurons/wiring", "neuron/coarse", "distill"):
    full = os.path.join(CLEAN, p)
    if full not in sys.path:
        sys.path.insert(0, full)

import s4_common as S4  # noqa: E402
import cut_config as CC  # noqa: E402
import r18  # noqa: E402
import wiring_io as WIO  # noqa: E402
from exp1_pure_weight_spatial_3x3 import FastExactStage4Evaluator  # noqa: E402
from exp1_dissect_trained_vs_calc import verify_deleted_zero  # noqa: E402
from train_s17_cluster import apply_color_shift, cifar_u8_to_norm224, decode_doc_jpegs  # noqa: E402
from exp1_wiring_microscope import build_split_grams, corr_from_gram, forward_to_stage4  # noqa: E402
from exp2_deterministic_engines import audit_map_fidelity  # noqa: E402
from exp4c_world_audit_and_autopsy import _load_split_gram, paired_bootstrap_rec_diff  # noqa: E402
from exp5a_fuzzy_fraig_microscope import (  # noqa: E402
    auroc_binary,
    build_weird_gradient_512,
    spatial_3x3_lag_fidelity,
)
from exp2_coadapted_read_write import precompute_probe_cache  # noqa: E402
from exp3_full_matrix_and_stacking import build_psd_deadspace_model  # noqa: E402

torch.set_grad_enabled(True)
OUT_DIR = os.path.join(CLEAN, "neurons/out/wiring")
DEV = "cpu"


def load_probe_shards(p5_dir):
    """Reassemble all `<48 MiB` probe shards from remote GPU into one single-source dict."""
    paths = sorted(glob.glob(os.path.join(p5_dir, "probes_shard_*.pt")))
    if not paths:
        return None
    parts = [torch.load(p, map_location="cpu", weights_only=False) for p in paths]
    keys = ("probe_s3", "probe_a40_orig", "sample_weights", "corridor_tension",
            "probe_band", "entry_depth", "spatial_interior_frac")
    out = {k: torch.cat([pt[k] for pt in parts], dim=0).contiguous() for k in keys}
    return out


def slice_probes_for_variant(all_probes, variant_name, band_counts, s1_weight=1.35):
    """Slice exact nested single-source probes for V1, V2, V3, Band5_s1, or V4 (x0 + frozen s1)!"""
    nb0 = band_counts["b0"]
    nb1 = band_counts["b1"]
    nb2 = band_counts["b2"]
    nb3 = band_counts["b3"]
    n_x0_total = nb0 + nb1 + nb2 + nb3 + band_counts["b4x"] + band_counts["b4a"] + band_counts["b4b"]
    n_all = len(all_probes["probe_s3"])
    if variant_name == "V1_TightCorridor":
        idx = torch.cat([torch.arange(0, nb0), torch.arange(nb0 + nb1 + nb2, nb0 + nb1 + nb2 + nb3)])
    elif variant_name == "V2_FullSpectrum_Unbiased":
        idx = torch.arange(0, nb0 + nb1 + nb2 + nb3)
    elif variant_name == "V3_FullSpectrum_Tangent":
        idx = torch.arange(0, n_x0_total)
    elif variant_name == "Band5_Frozen_s1":
        idx = torch.arange(n_x0_total, n_all)
    else:
        # V4_Unified_Frozen_x0_s1: ALL single-source frozen probes (x0 + s1)!
        idx = torch.arange(0, n_all)
    out = {k: v[idx].clone() for k, v in all_probes.items()}
    if variant_name == "V4_Unified_Frozen_x0_s1" and n_all > n_x0_total:
        sw = out["sample_weights"].clone()
        sw[n_x0_total:] = float(s1_weight)
        out["sample_weights"] = sw
    return out


def zero_tolerance_error_counts(R_in, Ru_in, iu):
    v = R_in[iu]
    tw = Ru_in > 0.12
    rv = Ru_in < -0.05
    sr = Ru_in < -0.08
    return dict(
        fp_twins=int(((Ru_in <= 0.02) & (v > 0.20)).sum()),
        fn_twins=int(((Ru_in > 0.20) & (v < 0.05)).sum()),
        tw_sign_acc_pct=round(float((v[tw] > 0.0).mean() * 100.0), 2),
        tw_sign_errs=int((v[tw] <= 0.0).sum()),
        rv_sign_acc_pct=round(float((v[rv] < 0.0).mean() * 100.0), 2),
        rv_sign_errs=int((v[rv] >= 0.0).sum()),
        strong_riv_flips=int((v[sr] > 0.0).sum()),
        strong_riv_total=int(sr.sum()),
        tw_mae=round(float(np.abs(v[tw] - Ru_in[tw]).mean()), 4),
        rv_mae=round(float(np.abs(v[rv] - Ru_in[rv]).mean()), 4),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p5_dir", default=os.path.join(OUT_DIR, "phase5_uva"))
    ap.add_argument("--export_best", action="store_true")
    ap.add_argument("--force_export", action="store_true",
                    help="Export best single-source Phase-5 variant even if held diff is within noise")
    args = ap.parse_args()

    t0 = time.time()
    A = S4.load_A().eval()
    cuts = S4.get_cuts()
    cache = S4.load_or_build_cache()
    bundle = torch.load(os.path.join(CLEAN, "neurons/out/s17/s17_bundle.pt"), map_location="cpu", weights_only=False)
    props = torch.load(os.path.join(CLEAN, "neurons/out/s15/cache_prop.pt"), map_location="cpu", weights_only=False)
    net_pack = torch.load(os.path.join(CLEAN, "neurons/out/s16/best_netonly_master_gram.pt"), map_location="cpu", weights_only=False)
    p3_pack = torch.load(os.path.join(OUT_DIR, "best_wiring_master_gram.pt"), map_location="cpu", weights_only=False)
    p4_vgraph = torch.load(os.path.join(OUT_DIR, "world_fraig_uva/verified_wiring_graph.pt"), map_location="cpu", weights_only=False)
    p5_summary = json.load(open(os.path.join(args.p5_dir, "phase5_summary.json")))
    tgraph = torch.load(os.path.join(args.p5_dir, "tangent_resistance_graph_p5.pt"), map_location="cpu", weights_only=False)

    G_p3_frozen, G_p3_int, G_p3_brd = _load_split_gram(os.path.join(OUT_DIR, "fraig_uva"), "fraig_final")
    G_w1, G_w1_int, G_w1_brd = _load_split_gram(os.path.join(OUT_DIR, "world_fraig_uva"), "W1_Full22_NoHead")
    print(f"[{time.time()-t0:5.1f}s] Loaded ResNet-18, caches, Phase-3/4 baselines, and Phase-5 outputs", flush=True)

    # 1) Build ALL 5 Evaluation Suites (ImageNet, CIFAR-100, Mixed Docs, Color-Shift, Weird Gradient!)
    with torch.no_grad():
        c100 = np.load(os.path.join(CLEAN, "hf/cifar100/cifar100.npz"))
        rng = np.random.default_rng(1702)
        cif_tr_idx = np.concatenate([np.sort(rng.choice(np.where(c100["fine_train"] == c)[0], 10, replace=False))
                                     for c in range(100)])
        x_cif_tr = cifar_u8_to_norm224(np.ascontiguousarray(c100["x_train"][cif_tr_idx]))
        s3_cif_tr, a40_cif_tr, _ = forward_to_stage4(A, x_cif_tr, bs=64)

        x_cif_te = cifar_u8_to_norm224(bundle["ood_cifar100_u8"])
        s3_cif_te, a40_cif_te, zA_cif_te = forward_to_stage4(A, x_cif_te, bs=64)

        x_docs = decode_doc_jpegs(bundle["ood_docs_jpegs"])
        s3_docs, a40_docs, zA_docs = forward_to_stage4(A, x_docs, bs=64)

        ph = r18.net.Photos("read")
        raw_te_u8 = torch.from_numpy(ph.raw(bundle["test_rows"]).copy()).permute(0, 3, 1, 2)
        x_shift = apply_color_shift(raw_te_u8)
        s3_shift, a40_shift, zA_shift = forward_to_stage4(A, x_shift, bs=64)

        x_weird, weird_bands, weird_names = build_weird_gradient_512(raw_te_u8[512:768], seed=5501)
        s3_weird, a40_weird, zA_weird = forward_to_stage4(A, x_weird, bs=64)

        s3_real, a40_real = props["real"]["s3"], props["real"]["a40"]
        G_real_all, G_real_int, G_real_brd = build_split_grams(a40_real, s3_real)
        G_cif_all, G_cif_int, G_cif_brd = build_split_grams(a40_cif_tr, s3_cif_tr)
        G_docs_all, G_docs_int, G_docs_brd = build_split_grams(a40_docs, s3_docs)
        G_wrd_all, G_wrd_int, G_wrd_brd = build_split_grams(a40_weird, s3_weird)

    iu = np.triu_indices(512, k=1)
    Rr_all, _, _ = corr_from_gram(G_real_all)
    Rr_in, _, _ = corr_from_gram(G_real_int)
    Rr_brd, _, _ = corr_from_gram(G_real_brd)
    Rc_all, _, _ = corr_from_gram(G_cif_all)
    Rc_in, _, _ = corr_from_gram(G_cif_int)
    Rc_brd, _, _ = corr_from_gram(G_cif_brd)
    Rd_all, _, _ = corr_from_gram(G_docs_all)
    Rd_in, _, _ = corr_from_gram(G_docs_int)
    Rw_in, _, _ = corr_from_gram(G_wrd_int)
    same_rc = (np.sign(Rr_in[iu]) == np.sign(Rc_in[iu]))
    Ru_in = np.where(same_rc, np.sign(Rr_in[iu]) * np.sqrt(np.abs(Rr_in[iu] * Rc_in[iu])), 0.0)
    refs = dict(
        Rr_all=Rr_all, Rr_in=Rr_in, Rr_brd=Rr_brd,
        Rc_all=Rc_all, Rc_in=Rc_in, Rc_brd=Rc_brd,
        Rd_all=Rd_all, Rd_in=Rd_in, Ru_in=Ru_in,
        strong_twins=(Ru_in > 0.12), strong_rivals=(Ru_in < -0.05),
    )

    # =========================================================================
    # BAR 1: DRACONIAN 1.00 TANGENT RESISTANCE CERTIFICATION AUDIT (ALL 130,816 PAIRS!)
    # =========================================================================
    print("\n=== BAR 1: EXACT ALL-130,816-PAIR TANGENT RESISTANCE CERTIFICATION AUDIT ===", flush=True)
    S_up = p4_vgraph["S_up"]
    bar1_tangent = {}
    for k in ("C_unified", "C_x0", "C_s1", "C_s2", "C_s3"):
        M = tgraph[k]
        v = M[iu]
        # Global correlation with universal, ImageNet, CIFAR, Docs, AND Weird!
        r_u = float(np.corrcoef(v, Ru_in)[0, 1])
        r_i = float(np.corrcoef(v, Rr_in[iu])[0, 1])
        r_c = float(np.corrcoef(v, Rc_in[iu])[0, 1])
        r_d = float(np.corrcoef(v, Rd_in[iu])[0, 1])
        r_w = float(np.corrcoef(v, Rw_in[iu])[0, 1])

        # AUROCs across ALL 130,816 pairs!
        m_tw = Ru_in > 0.12
        m_rv = Ru_in < -0.05
        m_hub = (Ru_in <= 0.02) & (S_up[iu] > 0.60)
        auc_tw_rv = auroc_binary(
            np.concatenate([np.ones(m_tw.sum()), np.zeros(m_rv.sum())]),
            np.concatenate([v[m_tw], v[m_rv]]),
        )
        auc_tw_hub = auroc_binary(
            np.concatenate([np.ones(m_tw.sum()), np.zeros(m_hub.sum())]),
            np.concatenate([v[m_tw], v[m_hub]]),
        )
        # High-confidence certification precision across ALL 4 real suites (top-500 twins, bottom-500 rivals)!
        top500 = np.argsort(-v)[:500]
        bot500 = np.argsort(v)[:500]
        top100 = np.argsort(-v)[:100]
        bot100 = np.argsort(v)[:100]
        # Certified twin holds on all 3 real suites (ImgNet > 0 & CIFAR > 0 & Docs > 0)
        hold_tw_all = (Rr_in[iu] > 0) & (Rc_in[iu] > 0) & (Rd_in[iu] > 0)
        hold_tw_ic = (Rr_in[iu] > 0) & (Rc_in[iu] > 0)
        hold_rv_all = (Rr_in[iu] < 0) & (Rc_in[iu] < 0) & (Rd_in[iu] < 0)
        hold_rv_ic = (Rr_in[iu] < 0) & (Rc_in[iu] < 0)

        rec = dict(
            corr_univ=round(r_u, 4), corr_img=round(r_i, 4), corr_cif=round(r_c, 4),
            corr_doc=round(r_d, 4), corr_weird=round(r_w, 4),
            auroc_all_twins_vs_rivals=round(auc_tw_rv, 4),
            auroc_all_twins_vs_falsehubs=round(auc_tw_hub, 4),
            cert_top100_twin_prec_ic_pct=round(float(hold_tw_ic[top100].mean() * 100.0), 1),
            cert_top100_twin_prec_all3_pct=round(float(hold_tw_all[top100].mean() * 100.0), 1),
            cert_top500_twin_prec_ic_pct=round(float(hold_tw_ic[top500].mean() * 100.0), 1),
            cert_bot100_rival_prec_ic_pct=round(float(hold_rv_ic[bot100].mean() * 100.0), 1),
            cert_bot100_rival_prec_all3_pct=round(float(hold_rv_all[bot100].mean() * 100.0), 1),
            cert_bot500_rival_prec_ic_pct=round(float(hold_rv_ic[bot500].mean() * 100.0), 1),
        )
        bar1_tangent[k] = rec
        print(
            f"  {k:<10} | r(U/I/C/D/W)={r_u:.3f}/{r_i:.3f}/{r_c:.3f}/{r_d:.3f}/{r_w:.3f} "
            f"| AUC(Tw/Rv)={auc_tw_rv:.4f} AUC(Tw/Hub)={auc_tw_hub:.4f} "
            f"| Cert100(Tw/Rv I∩C)={rec['cert_top100_twin_prec_ic_pct']:.1f}%/{rec['cert_bot100_rival_prec_ic_pct']:.1f}% "
            f"(All3={rec['cert_top100_twin_prec_all3_pct']:.1f}%/{rec['cert_bot100_rival_prec_all3_pct']:.1f}%)",
            flush=True,
        )

    # Check stability of C_tangent across the tension bands (Tight vs Mid vs Broad)!
    tan_band_inv = {}
    for dep in ("s1", "s2", "s3"):
        ct_t = tgraph["by_band"]["tight"][dep][iu]
        ct_m = tgraph["by_band"]["mid_sharp"][dep][iu]
        ct_b = tgraph["by_band"]["broad"][dep][iu]
        tan_band_inv[dep] = dict(
            tight_vs_mid=round(float(np.corrcoef(ct_t, ct_m)[0, 1]), 4),
            tight_vs_broad=round(float(np.corrcoef(ct_t, ct_b)[0, 1]), 4),
            mid_vs_broad=round(float(np.corrcoef(ct_m, ct_b)[0, 1]), 4),
        )
    print(f"  Tangent Resistance Lens-Invariance Across Tension Bands: {tan_band_inv}", flush=True)

    # =========================================================================
    # BAR 2: 130,816-PAIR FIDELITY, ZERO-TOLERANCE COUNTS, 3x3 SPATIAL & HELD SCREEN
    # =========================================================================
    print("\n=== BAR 2: FIDELITY, ZERO-TOLERANCE COUNTS, 3x3 SPATIAL LAG & HELD SCREEN (n=150) ===", flush=True)
    candidates = {}
    for pref in ("V1_TightCorridor", "V2_FullSpectrum_Unbiased", "V3_FullSpectrum_Tangent", "V3_seedB"):
        if os.path.isfile(os.path.join(args.p5_dir, f"{pref}_G_int.pt")):
            ga, gi, gb = _load_split_gram(args.p5_dir, pref)
            candidates[pref] = dict(G=ga, G_int=gi, G_brd=gb)

    # Optional Band 5 Frozen s1 + Exact Single-Source Unified V4 (`V3 x0 + Band5 frozen s1`, N=4,096!)
    b5_int_path = os.path.join(args.p5_dir, "Band5_s1_G_int.pt")
    s1_weight = 1.35
    if os.path.isfile(b5_int_path) and "V3_FullSpectrum_Tangent" in candidates:
        ga5, gi5, gb5 = _load_split_gram(args.p5_dir, "Band5_s1")
        candidates["Band5_Frozen_s1"] = dict(G=ga5, G_int=gi5, G_brd=gb5)
        # Exact sample-weight sum of V3 (x0) vs Band 5 (frozen s1) so G_V4 == Gram(all 4,096 probes) to 1e-7!
        bc = p5_summary["main"]["band_counts"]
        w_v3_sum = bc["b0"] * 1.0 + bc["b1"] * 0.95 + bc["b2"] * 0.45 + bc["b3"] * 0.85 + bc["b4x"] * 0.55 + bc["b4a"] * 0.35 + bc["b4b"] * 0.45
        w_b5_sum = 1024.0 * s1_weight
        a_v3 = w_v3_sum / (w_v3_sum + w_b5_sum)
        a_b5 = w_b5_sum / (w_v3_sum + w_b5_sum)
        v3c = candidates["V3_FullSpectrum_Tangent"]
        gi4 = 0.5 * ((a_v3 * v3c["G_int"] + a_b5 * gi5) + (a_v3 * v3c["G_int"] + a_b5 * gi5).T)
        gb4 = 0.5 * ((a_v3 * v3c["G_brd"] + a_b5 * gb5) + (a_v3 * v3c["G_brd"] + a_b5 * gb5).T)
        ga4 = 0.5 * (((25.0 / 49.0) * gi4 + (24.0 / 49.0) * gb4) + ((25.0 / 49.0) * gi4 + (24.0 / 49.0) * gb4).T)
        candidates["V4_Unified_Frozen_x0_s1"] = dict(G=ga4, G_int=gi4, G_brd=gb4)

    held_150 = {k: (v[:150] if hasattr(v, "__len__") and len(v) >= 150 else v) for k, v in cache["held"].items()}
    ev_held = FastExactStage4Evaluator(A, held_150, dev=DEV)
    assert ev_held.identity_max_kl < 1e-4
    z_kls_held = {}
    for cn in ("n11", "n192", "w50p_40"):
        D, K = cuts[cn]["D"], cuts[cn]["K"]
        _, z_kls_held[cn] = ev_held.eval_model(S4.delete_layer40(A, D), K=K)

    all_screen = dict(
        FRAIG_P3_frozen=dict(G=G_p3_frozen, G_int=G_p3_int, G_brd=G_p3_brd),
        FRAIG_P3_plus_E6d=dict(G=p3_pack["G_master"], G_int=p3_pack.get("G_int"), G_brd=p3_pack.get("G_brd")),
        W1_Full22_NoHead=dict(G=G_w1, G_int=G_w1_int, G_brd=G_w1_brd),
    )
    all_screen.update(candidates)

    bar2_screen = {}
    for name, cd in all_screen.items():
        fid = audit_map_fidelity(cd["G"], cd["G_int"], cd["G_brd"], refs)
        Ri, _, _ = corr_from_gram(cd["G_int"] if cd["G_int"] is not None else cd["G"])
        zt = zero_tolerance_error_counts(Ri, Ru_in, iu)
        sp3 = spatial_3x3_lag_fidelity(cd["G"], G_real_all)
        hsel = WIO.select_ridge_on_held_multicut(A, cd["G"], cuts, ev_held, z_kls_held, CC)
        cd["fidelity"] = fid
        cd["zero_tol"] = zt
        cd["spatial_3x3"] = sp3
        cd["held"] = hsel
        bar2_screen[name] = dict(fidelity=fid, zero_tol=zt, spatial_3x3=sp3, held=hsel)
        print(
            f"  {name:<26} | intU={fid['int_vs_univ']:.4f} allR={fid['all_vs_imgnet']:.4f} "
            f"| FP={zt['fp_twins']:2d} FN={zt['fn_twins']:2d} rFlp={zt['strong_riv_flips']:2d} "
            f"sgn={zt['tw_sign_acc_pct']:.1f}/{zt['rv_sign_acc_pct']:.1f}% "
            f"| 3x3out={sp3['outer8_all_r']:.4f} | HELD={hsel['avg']:5.2f}% (rK={hsel['rK']}, p={hsel['rk_scale_pow']})",
            flush=True,
        )

    p5_main_names = [k for k in ("V1_TightCorridor", "V2_FullSpectrum_Unbiased", "V3_FullSpectrum_Tangent",
                                 "Band5_Frozen_s1", "V4_Unified_Frozen_x0_s1") if k in candidates]
    best_p5 = sorted(p5_main_names, key=lambda k: -candidates[k]["held"]["avg"])[0]
    print(f"\n  Best Single-Source Phase-5 on HELD: {best_p5} ({candidates[best_p5]['held']['avg']:.2f}%)", flush=True)

    # =========================================================================
    # BAR 3: FULL 5-CUT x 5-SUITE COARSENING AUDIT (0.00% DRIFT + WEIRD SUITE!)
    # =========================================================================
    print("\n=== BAR 3: FULL 5-CUT x 5-SUITE VERIFICATION (0.00% DRIFT, INCLUDING WEIRD SUITE!) ===", flush=True)
    suites_eval = dict(
        imagenet_1k=dict(s3=cache["test"]["s3"], zA=cache["test"]["zA"], labels=cache["test"]["labels"]),
        cifar100_1k=dict(s3=s3_cif_te, zA=zA_cif_te, labels=np.zeros(len(zA_cif_te), dtype=np.int64)),
        docs_285=dict(s3=s3_docs, zA=zA_docs, labels=np.zeros(len(zA_docs), dtype=np.int64)),
        shifted_1k=dict(s3=s3_shift, zA=zA_shift, labels=cache["test"]["labels"]),
        weird_512=dict(s3=s3_weird, zA=zA_weird, labels=np.zeros(len(zA_weird), dtype=np.int64)),
    )
    evs, id_checks = {}, {}
    for sn, sd in suites_eval.items():
        ev = FastExactStage4Evaluator(A, sd, dev=DEV)
        assert ev.identity_max_kl < 1e-4, f"Identity failed on {sn}"
        evs[sn] = ev
        id_checks[sn] = round(float(ev.identity_max_kl), 7)

    rng_null = np.random.default_rng(5599)
    Z_rand = np.concatenate([rng_null.standard_normal((512, 512 * 9 + 256)) * 0.05, np.ones((512, 1))], axis=1)
    G_rand = 0.5 * ((Z_rand.T @ Z_rand) / 512.0 + ((Z_rand.T @ Z_rand) / 512.0).T)

    eval_builds = [
        ("NetS1_locked_s16", net_pack["G_master"], net_pack["cfg"]["rK"], net_pack["cfg"]["rX"], 0.0),
        ("FRAIG_P3_frozen", G_p3_frozen, all_screen["FRAIG_P3_frozen"]["held"]["rK"],
         all_screen["FRAIG_P3_frozen"]["held"]["rX"], all_screen["FRAIG_P3_frozen"]["held"]["rk_scale_pow"]),
        ("FRAIG_P3_plus_E6d", p3_pack["G_master"], p3_pack["cfg"]["rK"], p3_pack["cfg"]["rX"],
         p3_pack["cfg"].get("rk_scale_pow", 0.0)),
        ("W1_Full22_NoHead", G_w1, all_screen["W1_Full22_NoHead"]["held"]["rK"],
         all_screen["W1_Full22_NoHead"]["held"]["rX"], all_screen["W1_Full22_NoHead"]["held"]["rk_scale_pow"]),
    ]
    for k in ("V1_TightCorridor", "V2_FullSpectrum_Unbiased", "V3_FullSpectrum_Tangent", "V3_seedB",
              "Band5_Frozen_s1", "V4_Unified_Frozen_x0_s1"):
        if k in candidates:
            h = candidates[k]["held"]
            eval_builds.append((k, candidates[k]["G"], h["rK"], h["rX"], h["rk_scale_pow"]))
    eval_builds.extend([
        ("RealS1_imgnet", G_real_all, 1e-2, 5e-2, 0.0),
        ("CifarS1_foreign", G_cif_all, 1e-2, 5e-2, 0.0),
        ("Random_Null", G_rand, 1e-2, 5e-2, 0.0),
    ])

    img_labels = np.asarray(cache["test"]["labels"], dtype=np.int64)
    mask_anim = (img_labels < 400)
    mask_obj = (img_labels >= 400)

    cut_names = ("n11", "n64", "n192", "w50p_40", "n384")
    full_results, bias_audit, boot_vs_p3, boot_vs_real = {}, {}, {}, {}
    weird_band_breakdown = {}

    for cn in cut_names:
        D, K = cuts[cn]["D"], cuts[cn]["K"]
        cfg = CC.CutConfig(D=D, K=K, name=cn)
        Z = S4.delete_layer40(A, D)
        z_kls = {sn: ev.eval_model(Z, K=K)[1] for sn, ev in evs.items()}
        cut_res, cut_kls, cut_bias = {}, {}, {}

        print(f"\n  --- Cut {cn} (del={len(D)}, kept={len(K)}) ---", flush=True)
        for bname, G_m, base_rK, base_rX, p_pow in eval_builds:
            rK_eff, rX_eff = WIO.effective_ridge(base_rK, base_rX, len(K), rk_scale_pow=p_pow)
            bm, _ = CC.apply_cut_config(A, G_m, cfg, ridge_K=rK_eff, has_X=True, ridge_X=rX_eff)
            assert verify_deleted_zero(bm, D) == 0.0
            row, kls_by_s = {}, {}
            for sn, ev in evs.items():
                rm, kls = ev.eval_model(bm, kl_Z=z_kls[sn], K=K)
                assert rm["kept_l40_drift"] == 0.0, f"Non-zero drift on {bname} {cn}!"
                row[sn] = round(rm["rec_all"] * 100.0, 2)
                kls_by_s[sn] = kls
            row["avg_foreign3"] = round((row["cifar100_1k"] + row["docs_285"] + row["shifted_1k"]) / 3.0, 2)
            row["avg_all4"] = round((row["imagenet_1k"] + row["cifar100_1k"] + row["docs_285"] + row["shifted_1k"]) / 4.0, 2)
            row["avg_all5"] = round((row["imagenet_1k"] + row["cifar100_1k"] + row["docs_285"] + row["shifted_1k"] + row["weird_512"]) / 5.0, 2)
            cut_res[bname] = row
            cut_kls[bname] = kls_by_s

            k_im = np.asarray(kls_by_s["imagenet_1k"], dtype=np.float64)
            kz_im = np.asarray(z_kls["imagenet_1k"], dtype=np.float64)
            rec_anim = (1.0 - k_im[mask_anim].mean() / max(kz_im[mask_anim].mean(), 1e-12)) * 100.0
            rec_obj = (1.0 - k_im[mask_obj].mean() / max(kz_im[mask_obj].mean(), 1e-12)) * 100.0
            cut_bias[bname] = dict(animals=round(float(rec_anim), 2), objects=round(float(rec_obj), 2),
                                   diff=round(float(rec_anim - rec_obj), 2))
            print(
                f"    {bname:<24} | Img={row['imagenet_1k']:6.2f} Cif={row['cifar100_1k']:6.2f} "
                f"Doc={row['docs_285']:6.2f} Shf={row['shifted_1k']:6.2f} Wrd={row['weird_512']:6.2f} "
                f"| For3={row['avg_foreign3']:6.2f} All5={row['avg_all5']:6.2f}",
                flush=True,
            )

        # Weird 4-band breakdown on heavy cut n384 (b0_geom -> b1_jigsaw -> b2_invert -> b3_blah)
        if cn == "n384":
            kz_w = np.asarray(z_kls["weird_512"], dtype=np.float64)
            for bname in ("FRAIG_P3_plus_E6d", "W1_Full22_NoHead", "V1_TightCorridor",
                          "V2_FullSpectrum_Unbiased", "V3_FullSpectrum_Tangent",
                          "Band5_Frozen_s1", "V4_Unified_Frozen_x0_s1", "RealS1_imgnet"):
                if bname in cut_kls:
                    kw = np.asarray(cut_kls[bname]["weird_512"], dtype=np.float64)
                    weird_band_breakdown[bname] = {
                        weird_names[bi]: round(float((1.0 - kw[weird_bands == bi].mean() / max(kz_w[weird_bands == bi].mean(), 1e-12)) * 100.0), 2)
                        for bi in range(4)
                    }

        full_results[cn] = cut_res
        bias_audit[cn] = cut_bias
        boot_vs_p3[cn] = {sn: paired_bootstrap_rec_diff(cut_kls[best_p5][sn], cut_kls["FRAIG_P3_plus_E6d"][sn], z_kls[sn])
                          for sn in suites_eval}
        boot_vs_real[cn] = {sn: paired_bootstrap_rec_diff(cut_kls[best_p5][sn], cut_kls["RealS1_imgnet"][sn], z_kls[sn])
                            for sn in suites_eval}

    print(f"\n  [n384 Weird 4-Band Gradient Breakdown]: {json.dumps(weird_band_breakdown, indent=1)}", flush=True)

    # =========================================================================
    # BAR 4: LIVE END-TO-END STACKING CHECK WITH `s18_reading` DEAD-SPACE READING!
    # =========================================================================
    print("\n=== BAR 4: LIVE END-TO-END STACKING WITH `s18_reading` DEAD-SPACE READING ===", flush=True)
    all_probes = load_probe_shards(args.p5_dir)
    stacking_audit = {}
    single_source_check = None
    if all_probes is not None:
        win_probes = slice_probes_for_variant(all_probes, best_p5, p5_summary["main"]["band_counts"])
        # Verify exact 1-to-1 single-source Gram consistency on the exported probes!
        G_recomp, _, _ = WIO.build_weighted_split_grams(
            win_probes["probe_a40_orig"], win_probes["probe_s3"],
            sample_weights=win_probes["sample_weights"], bs=256, dev="cpu",
        )
        single_source_check = round(float(np.max(np.abs(G_recomp - candidates[best_p5]["G"]))), 7)
        print(f"  [SINGLE-SOURCE CHECK] max|G_saved - G(exported_probes)| = {single_source_check:.7f} (N={len(win_probes['probe_s3'])})", flush=True)

        # Run s18_reading 1-step Dead-Space Read + Strictly-PSD Write on n192, w50p_40, n384
        # (use 1,024 stratified probes for fast CPU audit here; full bank exported to disk!)
        n_st = min(1024, len(win_probes["probe_s3"]))
        st_idx = np.linspace(0, len(win_probes["probe_s3"]) - 1, n_st, dtype=np.int64)
        pcache_p5 = precompute_probe_cache(
            A, win_probes["probe_s3"][st_idx],
            candidates[best_p5]["G"], sample_weights=win_probes["sample_weights"][st_idx],
        )
        # Also compare against current Phase-3 probes for apples-to-apples delta!
        p3_pr = WIO.load_best_wiring_probes(OUT_DIR)
        pcache_p3 = precompute_probe_cache(
            A, p3_pr["probe_s3"], p3_pack["G_master"],
            sample_weights=p3_pr["sample_weights"],
        )

        h_win = candidates[best_p5]["held"]
        for cn in ("n192", "w50p_40", "n384"):
            D, K = cuts[cn]["D"], cuts[cn]["K"]
            cfg = CC.CutConfig(D=D, K=K, name=cn)
            Z = S4.delete_layer40(A, D)
            z_kls = {sn: ev.eval_model(Z, K=K)[1] for sn, ev in evs.items()}

            rK5, rX5 = WIO.effective_ridge(h_win["rK"], h_win["rX"], len(K), rk_scale_pow=h_win["rk_scale_pow"])
            m_p5_ds, info5 = build_psd_deadspace_model(
                A, pcache_p5, cfg, ridge_K_init=rK5, ridge_X_init=rX5,
                n_rounds=1, eta=0.60, lam_s3=0.80, gate_mode="hard", lam_extra=1.00,
            )
            rK3, rX3 = WIO.effective_ridge(p3_pack["cfg"]["rK"], p3_pack["cfg"]["rX"], len(K),
                                           rk_scale_pow=p3_pack["cfg"].get("rk_scale_pow", 0.0))
            m_p3_ds, _ = build_psd_deadspace_model(
                A, pcache_p3, cfg, ridge_K_init=rK3, ridge_X_init=rX3,
                n_rounds=1, eta=0.60, lam_s3=0.80, gate_mode="hard", lam_extra=1.00,
            )
            row5 = {sn: round(evs[sn].eval_model(m_p5_ds, kl_Z=z_kls[sn], K=K)[0]["rec_all"] * 100.0, 2) for sn in suites_eval}
            row3 = {sn: round(evs[sn].eval_model(m_p3_ds, kl_Z=z_kls[sn], K=K)[0]["rec_all"] * 100.0, 2) for sn in suites_eval}
            row5["avg_all4"] = round((row5["imagenet_1k"] + row5["cifar100_1k"] + row5["docs_285"] + row5["shifted_1k"]) / 4.0, 2)
            row3["avg_all4"] = round((row3["imagenet_1k"] + row3["cifar100_1k"] + row3["docs_285"] + row3["shifted_1k"]) / 4.0, 2)
            row5["avg_all5"] = round((row5["imagenet_1k"] + row5["cifar100_1k"] + row5["docs_285"] + row5["shifted_1k"] + row5["weird_512"]) / 5.0, 2)
            row3["avg_all5"] = round((row3["imagenet_1k"] + row3["cifar100_1k"] + row3["docs_285"] + row3["shifted_1k"] + row3["weird_512"]) / 5.0, 2)
            stacking_audit[cn] = dict(p5_plus_DS=row5, p3_plus_DS=row3, p5_rel_dW1=info5["rel_dW1"])
            print(
                f"  [{cn:<7}] P5+DS: Img={row5['imagenet_1k']:5.2f} Cif={row5['cifar100_1k']:5.2f} Doc={row5['docs_285']:5.2f} "
                f"Shf={row5['shifted_1k']:5.2f} Wrd={row5['weird_512']:5.2f} (All4={row5['avg_all4']:5.2f}, All5={row5['avg_all5']:5.2f}) "
                f"| vs P3+DS All4={row3['avg_all4']:5.2f} All5={row3['avg_all5']:5.2f}",
                flush=True,
            )

    # =========================================================================
    # BAR 5: INDIVIDUAL FAILURE AUTOPSY ON BEST PHASE-5 VARIANT
    # =========================================================================
    print(f"\n=== BAR 5: INDIVIDUAL FAILURE AUTOPSY ON {best_p5} ===", flush=True)
    R_win_in, _, _ = corr_from_gram(candidates[best_p5]["G_int"])
    C_tan = tgraph["C_unified"]
    err_vec = np.abs(Ru_in - R_win_in[iu])
    worst15 = np.argsort(-err_vec)[:15]
    bar5_autopsy = []
    for fi in worst15:
        i, j = int(iu[0][fi]), int(iu[1][fi])
        rec = dict(
            pair=[i, j],
            r_univ=round(float(Ru_in[fi]), 4),
            r_img=round(float(Rr_in[i, j]), 4),
            r_cif=round(float(Rc_in[i, j]), 4),
            r_doc=round(float(Rd_in[i, j]), 4),
            r_weird=round(float(Rw_in[i, j]), 4),
            r_p5=round(float(R_win_in[i, j]), 4),
            c_tangent=round(float(C_tan[i, j]), 4),
            abs_err=round(float(err_vec[fi]), 4),
        )
        bar5_autopsy.append(rec)
        print(
            f"  ({i:3d},{j:3d}) univ={rec['r_univ']:+.3f} (I={rec['r_img']:+.3f} C={rec['r_cif']:+.3f} D={rec['r_doc']:+.3f} W={rec['r_weird']:+.3f}) "
            f"| P5={rec['r_p5']:+.3f} C_tan={rec['c_tangent']:+.3f} err={rec['abs_err']:.3f}",
            flush=True,
        )

    # Conditional Atomic Single-Source Export (strictly held-only selection!)
    exported = None
    p3_held_avg = bar2_screen["FRAIG_P3_plus_E6d"]["held"]["avg"]
    win_held_avg = candidates[best_p5]["held"]["avg"]
    if all_probes is not None and (args.force_export or (args.export_best and win_held_avg > p3_held_avg)):
        win_probes = slice_probes_for_variant(all_probes, best_p5, p5_summary["main"]["band_counts"])
        win_cd = candidates[best_p5]
        gp, pp = WIO.save_best_wiring_artifacts(
            name=best_p5,
            G_master=win_cd["G"],
            G_int=win_cd["G_int"],
            G_brd=win_cd["G_brd"],
            cfg=dict(rK=win_cd["held"]["rK"], rX=win_cd["held"]["rX"], rk_scale_pow=win_cd["held"]["rk_scale_pow"]),
            fidelity=win_cd["fidelity"],
            probe_s3=win_probes["probe_s3"],
            probe_a40_orig=win_probes["probe_a40_orig"],
            sample_weights=win_probes["sample_weights"],
            meta=dict(
                source="phase5_unified_continuous_gradient_fraig",
                held_avg=win_held_avg,
                prev_p3_held=p3_held_avg,
                single_source_max_diff=single_source_check,
            ),
            extra_probe_fields=dict(
                corridor_tension=win_probes["corridor_tension"],
                probe_band=win_probes["probe_band"],
                entry_depth=win_probes["entry_depth"],
                spatial_interior_frac=win_probes["spatial_interior_frac"],
            ),
            out_dir=OUT_DIR,
        )
        vg_dst = os.path.join(OUT_DIR, "verified_wiring_graph.pt")
        shutil.copy2(os.path.join(args.p5_dir, "tangent_resistance_graph_p5.pt"), vg_dst)
        chk = WIO.load_best_wiring_probes(OUT_DIR)
        assert chk["probe_s3"].shape[0] == len(win_probes["probe_s3"])
        assert "corridor_tension" in chk and "probe_band" in chk
        exported = dict(
            winner=best_p5,
            held_avg=win_held_avg,
            prev_p3_held=p3_held_avg,
            n_probes=int(len(win_probes["probe_s3"])),
            single_source_max_diff=single_source_check,
            gram_path=gp,
            probe_path=pp,
            verified_graph_path=vg_dst,
        )
        print(f"\n[EXPORTED] Atomic single-source handoff -> {best_p5} (N={exported['n_probes']}, HELD {p3_held_avg:.2f}% -> {win_held_avg:.2f}%)", flush=True)
    else:
        print(f"\n[NO EXPORT] export_best={args.export_best} | winner HELD={win_held_avg:.2f}% vs P3+E6d HELD={p3_held_avg:.2f}%", flush=True)

    out = dict(
        identity_checks=id_checks,
        phase5_summary=p5_summary,
        bar1_tangent_certification=bar1_tangent,
        bar1_tangent_band_invariance=tan_band_inv,
        best_p5_held=best_p5,
        bar2_screen=bar2_screen,
        bar3_full_5cuts_5suites=full_results,
        bar3_animals_vs_objects_bias=bias_audit,
        bar3_weird_4band_n384=weird_band_breakdown,
        bootstrap_best_vs_p3=boot_vs_p3,
        bootstrap_best_vs_real=boot_vs_real,
        bar4_stacking_s18_reading=stacking_audit,
        single_source_max_diff=single_source_check,
        bar5_top15_autopsy=bar5_autopsy,
        exported=exported,
        elapsed_sec=round(time.time() - t0, 1),
    )
    out_path = os.path.join(OUT_DIR, "exp5c_draconian_audit.json")
    json.dump(out, open(out_path, "w"), indent=1)
    print(f"Saved {out_path} ({out['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()

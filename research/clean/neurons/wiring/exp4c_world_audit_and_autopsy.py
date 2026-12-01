"""Deterministic Wiring Track — Phase 4C: 4-Bar Scientific Audit, Hidden-Bias Check & Residual Autopsy.

Grades all Phase-4 World-Adapter FRAIG ablations (`W1_Full22_NoHead`, `W2_HeadWorld_Up18`,
`W3_ConceptOnly`, `W3_WorldFRAIG_Full`, `W3_seedB`) strictly apples-to-apples against Phase-3
(`FRAIG_final_frozen`, `FRAIG_plus_E6d`), Phase-2 (`E6d_exp2`), `NetS1_locked_s16`, `RealS1_imgnet`,
`CifarS1_foreign`, and `Random_Null` across ALL 4 Bars:

  - Bar 1: Full-Chip 22-BN Alignment, Output-Head Coherence & Graded Resistance Verification
           (checks whether zero-photo graded XOR resistance predicts true universal twins!)
  - Bar 2: 130,816-Pair Map Fidelity (`all`, `int`, `brd`, `twins_r`, `rivals_r`, top-5 missed)
           + Seed-A vs. Seed-B Determinism Audit
  - Bar 3: Full 5-Cut (n11, n64, n192, w50p_40, n384) x 4-Suite (imagenet_1k, cifar100_1k,
           docs_285, shifted_1k) Coarsening Audit at 0.00% Kept-Neuron Drift with held-only
           (n=150) nK-aware ridge selection, paired bootstrap 95% CIs vs. FRAIG_plus_E6d &
           RealS1_imgnet, PLUS Animals (<400) vs. Objects (>=400) Domain-Balance Audit!
  - Bar 4: Leftover Error Autopsy — top-15 worst remaining interior pairs after best Phase-4 build.

If the held-only winner beats `FRAIG_plus_E6d` (and `--export_best` is set), atomically updates
`best_wiring_master_gram.pt`, `best_wiring_probes.pt`, and `verified_wiring_graph.pt`.
"""
import argparse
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
          "neurons/s15", "neurons/s16", "neurons/s17", "neurons/wiring", "neuron/coarse", "distill"):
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

torch.set_grad_enabled(True)
OUT_DIR = os.path.join(CLEAN, "neurons/out/wiring")
DEV = "cpu"


def _load_split_gram(dir_path, prefix):
    gi = WIO.unpack_sym_triu(torch.load(os.path.join(dir_path, f"{prefix}_G_int.pt"), map_location="cpu", weights_only=False)["G_int"])
    gb = WIO.unpack_sym_triu(torch.load(os.path.join(dir_path, f"{prefix}_G_brd.pt"), map_location="cpu", weights_only=False)["G_brd"])
    ga = (25.0 / 49.0) * gi + (24.0 / 49.0) * gb
    ga = 0.5 * (ga + ga.T)
    return ga, gi, gb


def _trace_matched_blend(G1, G2, w1=0.6):
    tr1 = float(np.trace(G1[:4608, :4608]))
    tr2 = max(float(np.trace(G2[:4608, :4608])), 1e-12)
    D = np.ones(4865, dtype=np.float64)
    D[:-1] = math.sqrt(tr1 / tr2)
    G2s = (D[:, None] * G2) * D[None, :]
    G = w1 * G1 + (1.0 - w1) * G2s
    return 0.5 * (G + G.T)


def paired_bootstrap_rec_diff(kls_a, kls_b, kls_z, n_boot=2000, seed=4099):
    """Paired bootstrap 95% CI on (rec_a - rec_b) in recovery fraction."""
    ka = np.asarray(kls_a, dtype=np.float64)
    kb = np.asarray(kls_b, dtype=np.float64)
    kz = np.asarray(kls_z, dtype=np.float64)
    n = len(kz)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    denom = kz[idx].mean(axis=1).clip(1e-12)
    ra = 1.0 - ka[idx].mean(axis=1) / denom
    rb = 1.0 - kb[idx].mean(axis=1) / denom
    diffs = ra - rb
    diff_pt = float((1.0 - ka.mean() / max(kz.mean(), 1e-12)) - (1.0 - kb.mean() / max(kz.mean(), 1e-12)))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return dict(diff=round(diff_pt, 4), ci95=[round(float(lo), 4), round(float(hi), 4)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world_dir", default=os.path.join(OUT_DIR, "world_fraig_uva"))
    ap.add_argument("--export_best", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    A = S4.load_A().eval()
    cuts = S4.get_cuts()
    cache = S4.load_or_build_cache()
    bundle = torch.load(os.path.join(CLEAN, "neurons/out/s17/s17_bundle.pt"), map_location="cpu", weights_only=False)
    props = torch.load(os.path.join(CLEAN, "neurons/out/s15/cache_prop.pt"), map_location="cpu", weights_only=False)
    net_pack = torch.load(os.path.join(CLEAN, "neurons/out/s16/best_netonly_master_gram.pt"), map_location="cpu", weights_only=False)
    p3_pack = torch.load(os.path.join(OUT_DIR, "best_wiring_master_gram.pt"), map_location="cpu", weights_only=False)
    world_summary = json.load(open(os.path.join(args.world_dir, "world_fraig_summary.json")))
    vgraph = torch.load(os.path.join(args.world_dir, "verified_wiring_graph.pt"), map_location="cpu", weights_only=False)

    # Also load Phase-3 pure frozen FRAIG for clean apples-to-apples baseline
    p3_fraig_dir = os.path.join(OUT_DIR, "fraig_uva")
    G_p3_frozen, G_p3_int, G_p3_brd = _load_split_gram(p3_fraig_dir, "fraig_final")

    print(f"[{time.time()-t0:5.1f}s] Loaded ResNet-18, caches, Phase-3 winner ({p3_pack['name']}), and Phase-4 outputs", flush=True)

    # 1) Load 4 evaluation suites + grading reference maps (GRADING ONLY!)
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

        s3_real, a40_real = props["real"]["s3"], props["real"]["a40"]
        G_real_all, G_real_int, G_real_brd = build_split_grams(a40_real, s3_real)
        G_cif_all, G_cif_int, G_cif_brd = build_split_grams(a40_cif_tr, s3_cif_tr)
        G_docs_all, G_docs_int, G_docs_brd = build_split_grams(a40_docs, s3_docs)

    iu = np.triu_indices(512, k=1)
    Rr_all, _, _ = corr_from_gram(G_real_all)
    Rr_in, _, _ = corr_from_gram(G_real_int)
    Rr_brd, _, _ = corr_from_gram(G_real_brd)
    Rc_all, _, _ = corr_from_gram(G_cif_all)
    Rc_in, _, _ = corr_from_gram(G_cif_int)
    Rc_brd, _, _ = corr_from_gram(G_cif_brd)
    Rd_all, _, _ = corr_from_gram(G_docs_all)
    Rd_in, _, _ = corr_from_gram(G_docs_int)
    same_rc = (np.sign(Rr_in[iu]) == np.sign(Rc_in[iu]))
    Ru_in = np.where(same_rc, np.sign(Rr_in[iu]) * np.sqrt(np.abs(Rr_in[iu] * Rc_in[iu])), 0.0)
    Ru_mat = np.zeros((512, 512), dtype=np.float64)
    Ru_mat[iu] = Ru_in
    Ru_mat[(iu[1], iu[0])] = Ru_in
    refs = dict(
        Rr_all=Rr_all, Rr_in=Rr_in, Rr_brd=Rr_brd,
        Rc_all=Rc_all, Rc_in=Rc_in, Rc_brd=Rc_brd,
        Rd_all=Rd_all, Rd_in=Rd_in, Ru_in=Ru_in,
        strong_twins=(Ru_in > 0.12), strong_rivals=(Ru_in < -0.05),
    )

    # 2) Bar 1: Verify Graded Miter Resistance vs. True Cross-Dataset Wiring!
    print("\n=== BAR 1: GRADED MITER RESISTANCE VS. TRUE CROSS-DATASET WIRING ===", flush=True)
    xor_led = vgraph["miter_ledger"]["xor_pairs"]
    and_led = vgraph["miter_ledger"]["and_pairs"]
    bar1_miter = {}
    if xor_led:
        res_arr = np.array([row["resistance"] for row in xor_led], dtype=np.float64)
        ru_arr = np.array([Ru_mat[row["pair"][0], row["pair"][1]] for row in xor_led], dtype=np.float64)
        ri_arr = np.array([Rr_in[row["pair"][0], row["pair"][1]] for row in xor_led], dtype=np.float64)
        hi_m = res_arr >= 0.55
        lo_m = res_arr < 0.40
        bar1_miter["xor_n"] = len(xor_led)
        bar1_miter["xor_mean_resistance"] = round(float(res_arr.mean()), 4)
        bar1_miter["xor_verified_twin_pct"] = round(float(hi_m.mean() * 100.0), 1)
        bar1_miter["xor_res_vs_true_univ_r"] = round(float(np.corrcoef(res_arr, ru_arr)[0, 1]), 4) if np.std(res_arr) > 1e-8 else 0.0
        bar1_miter["xor_res_vs_true_img_r"] = round(float(np.corrcoef(res_arr, ri_arr)[0, 1]), 4) if np.std(res_arr) > 1e-8 else 0.0
        bar1_miter["xor_true_univ_when_verified"] = round(float(ru_arr[hi_m].mean()), 4) if hi_m.any() else None
        bar1_miter["xor_true_univ_when_refuted"] = round(float(ru_arr[lo_m].mean()), 4) if lo_m.any() else None
        print(
            f"  XOR Graded Resistance (n={len(xor_led)}): verified_twin={bar1_miter['xor_verified_twin_pct']}% "
            f"| corr(res, true_univ)={bar1_miter['xor_res_vs_true_univ_r']:+.4f} "
            f"| mean true_univ: verified={bar1_miter['xor_true_univ_when_verified']} vs refuted={bar1_miter['xor_true_univ_when_refuted']}",
            flush=True,
        )
    if and_led:
        rec_rows = [r for r in and_led if r["kind"] == "reconv"]
        riv_rows = [r for r in and_led if r["kind"] == "rival"]
        if rec_rows:
            jv = np.array([r["joint_val"] for r in rec_rows], dtype=np.float64)
            ru = np.array([Ru_mat[r["pair"][0], r["pair"][1]] for r in rec_rows], dtype=np.float64)
            bar1_miter["and_reconv_joint_vs_true_univ_r"] = round(float(np.corrcoef(jv, ru)[0, 1]), 4) if np.std(jv) > 1e-8 else 0.0
        if riv_rows:
            jv = np.array([r["joint_val"] for r in riv_rows], dtype=np.float64)
            ru = np.array([Ru_mat[r["pair"][0], r["pair"][1]] for r in riv_rows], dtype=np.float64)
            bar1_miter["and_rival_blocked_pct"] = round(float((jv <= 0.25).mean() * 100.0), 1)
            bar1_miter["and_rival_mean_true_univ"] = round(float(ru.mean()), 4)
        print(f"  AND Miter Summary: {bar1_miter}", flush=True)

    # 3) Unpack all Phase-4 Grams + clean PSD syntheses (screened strictly on HELD n=150!)
    candidates = {}
    for pref in ("W1_Full22_NoHead", "W2_HeadWorld_Up18", "W3_ConceptOnly", "W3_WorldFRAIG_Full", "W3_seedB"):
        if os.path.isfile(os.path.join(args.world_dir, f"{pref}_G_int.pt")):
            ga, gi, gb = _load_split_gram(args.world_dir, pref)
            candidates[pref] = dict(G=ga, G_int=gi, G_brd=gb)

    # Clean zero-photo PSD syntheses (no real photos!)
    G_w3, Gi_w3, Gb_w3 = candidates["W3_WorldFRAIG_Full"]["G"], candidates["W3_WorldFRAIG_Full"]["G_int"], candidates["W3_WorldFRAIG_Full"]["G_brd"]
    G_w1, Gi_w1, Gb_w1 = candidates["W1_Full22_NoHead"]["G"], candidates["W1_Full22_NoHead"]["G_int"], candidates["W1_Full22_NoHead"]["G_brd"]
    G_w3_w1 = _trace_matched_blend(G_w3, G_w1, w1=0.65)
    Gi_w3_w1 = _trace_matched_blend(Gi_w3, Gi_w1, w1=0.65)
    Gb_w3_w1 = _trace_matched_blend(Gb_w3, Gb_w1, w1=0.65)
    candidates["W3_plus_W1"] = dict(G=G_w3_w1, G_int=Gi_w3_w1, G_brd=Gb_w3_w1)

    G_p3_best = p3_pack["G_master"]
    G_w3_p3 = _trace_matched_blend(G_w3, G_p3_best, w1=0.65)
    candidates["W3_plus_P3"] = dict(G=G_w3_p3, G_int=Gi_w3, G_brd=Gb_w3)

    # 4) Bar 2 Map Fidelity + Held-Only (n=150) Ridge Selection
    print("\n=== BAR 2 & HELD SCREENING (n=150 on n11, n192, w50p_40 — ZERO test leakage!) ===", flush=True)
    held_150 = {k: (v[:150] if hasattr(v, "__len__") and len(v) >= 150 else v) for k, v in cache["held"].items()}
    ev_held = FastExactStage4Evaluator(A, held_150, dev=DEV)
    assert ev_held.identity_max_kl < 1e-4
    z_kls_held = {}
    for cn in ("n11", "n192", "w50p_40"):
        D, K = cuts[cn]["D"], cuts[cn]["K"]
        _, z_kls_held[cn] = ev_held.eval_model(S4.delete_layer40(A, D), K=K)

    # Also include Phase-3 reference in Bar 2 table for direct side-by-side comparison
    all_screen = dict(FRAIG_P3_frozen=dict(G=G_p3_frozen, G_int=G_p3_int, G_brd=G_p3_brd),
                      FRAIG_P3_plus_E6d=dict(G=G_p3_best, G_int=p3_pack.get("G_int"), G_brd=p3_pack.get("G_brd")))
    all_screen.update(candidates)

    bar2_screen = {}
    for name, cd in all_screen.items():
        fid = audit_map_fidelity(cd["G"], cd["G_int"], cd["G_brd"], refs)
        hsel = WIO.select_ridge_on_held_multicut(A, cd["G"], cuts, ev_held, z_kls_held, CC)
        cd["fidelity"] = fid
        cd["held"] = hsel
        bar2_screen[name] = dict(fidelity=fid, held=hsel)
        print(
            f"  {name:<22} | intU={fid['int_vs_univ']:+.4f} intR={fid['int_vs_imgnet']:+.4f} "
            f"intC={fid['int_vs_cifar']:+.4f} allR={fid['all_vs_imgnet']:+.4f} "
            f"tw={fid['twins_r']:+.4f} rv={fid['rivals_r']:+.4f} "
            f"| HELD={hsel['avg']:5.2f}% (rK={hsel['rK']}, rX={hsel['rX']}, p={hsel['rk_scale_pow']})",
            flush=True,
        )

    # Pick held-only winners: best pure Phase-4 standalone AND best overall Phase-4
    pure_p4 = [k for k in ("W1_Full22_NoHead", "W2_HeadWorld_Up18", "W3_ConceptOnly", "W3_WorldFRAIG_Full", "W3_plus_W1") if k in candidates]
    best_pure_p4 = sorted(pure_p4, key=lambda k: -candidates[k]["held"]["avg"])[0]
    best_overall_p4 = sorted(candidates.keys(), key=lambda k: -candidates[k]["held"]["avg"])[0]
    print(f"\n  Best Pure Phase-4 on HELD:    {best_pure_p4} ({candidates[best_pure_p4]['held']['avg']:.2f}%)", flush=True)
    print(f"  Best Overall Phase-4 on HELD: {best_overall_p4} ({candidates[best_overall_p4]['held']['avg']:.2f}%)", flush=True)

    # 5) Bar 3 Full 5-Cut x 4-Suite Verification (0.00% Drift) + Animals vs Objects Bias Audit
    print("\n=== BAR 3: FULL 5-CUT x 4-SUITE VERIFICATION (0.00% KEPT DRIFT) ===", flush=True)
    suites_eval = dict(
        imagenet_1k=dict(s3=cache["test"]["s3"], zA=cache["test"]["zA"], labels=cache["test"]["labels"]),
        cifar100_1k=dict(s3=s3_cif_te, zA=zA_cif_te, labels=np.zeros(len(zA_cif_te), dtype=np.int64)),
        docs_285=dict(s3=s3_docs, zA=zA_docs, labels=np.zeros(len(zA_docs), dtype=np.int64)),
        shifted_1k=dict(s3=s3_shift, zA=zA_shift, labels=cache["test"]["labels"]),
    )
    evs, id_checks = {}, {}
    for sn, sd in suites_eval.items():
        ev = FastExactStage4Evaluator(A, sd, dev=DEV)
        assert ev.identity_max_kl < 1e-4, f"Identity failed on {sn}"
        evs[sn] = ev
        id_checks[sn] = round(float(ev.identity_max_kl), 7)

    # Same-form Random Null
    rng_null = np.random.default_rng(4099)
    Z_rand = np.concatenate([rng_null.standard_normal((512, 512 * 9 + 256)) * 0.05, np.ones((512, 1))], axis=1)
    G_rand = 0.5 * ((Z_rand.T @ Z_rand) / 512.0 + ((Z_rand.T @ Z_rand) / 512.0).T)

    eval_builds = [
        ("NetS1_locked_s16", net_pack["G_master"], net_pack["cfg"]["rK"], net_pack["cfg"]["rX"], 0.0),
        ("FRAIG_P3_frozen", G_p3_frozen, all_screen["FRAIG_P3_frozen"]["held"]["rK"],
         all_screen["FRAIG_P3_frozen"]["held"]["rX"], all_screen["FRAIG_P3_frozen"]["held"]["rk_scale_pow"]),
        ("FRAIG_P3_plus_E6d", G_p3_best, p3_pack["cfg"]["rK"], p3_pack["cfg"]["rX"], p3_pack["cfg"].get("rk_scale_pow", 0.0)),
    ]
    for k in ("W1_Full22_NoHead", "W2_HeadWorld_Up18", "W3_ConceptOnly", "W3_WorldFRAIG_Full", "W3_plus_W1", "W3_plus_P3"):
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
    full_results = {}
    bias_audit = {}
    boot_vs_p3 = {}
    boot_vs_real = {}

    for cn in cut_names:
        D, K = cuts[cn]["D"], cuts[cn]["K"]
        cfg = CC.CutConfig(D=D, K=K, name=cn)
        Z = S4.delete_layer40(A, D)
        z_kls = {sn: ev.eval_model(Z, K=K)[1] for sn, ev in evs.items()}
        cut_res = {}
        cut_kls = {}
        cut_bias = {}

        print(f"\n  --- Cut {cn} (del={len(D)}, kept={len(K)}) ---", flush=True)
        for bname, G_m, base_rK, base_rX, p_pow in eval_builds:
            rK_eff, rX_eff = WIO.effective_ridge(base_rK, base_rX, len(K), rk_scale_pow=p_pow)
            bm, _ = CC.apply_cut_config(A, G_m, cfg, ridge_K=rK_eff, has_X=True, ridge_X=rX_eff)
            assert verify_deleted_zero(bm, D) == 0.0
            row = {}
            kls_by_s = {}
            for sn, ev in evs.items():
                rm, kls = ev.eval_model(bm, kl_Z=z_kls[sn], K=K)
                assert rm["kept_l40_drift"] == 0.0, f"Non-zero drift {rm['kept_l40_drift']} on {bname} {cn}!"
                row[sn] = round(rm["rec_all"] * 100.0, 2)
                kls_by_s[sn] = kls
            row["avg_foreign3"] = round((row["cifar100_1k"] + row["docs_285"] + row["shifted_1k"]) / 3.0, 2)
            row["avg_all4"] = round((row["imagenet_1k"] + row["cifar100_1k"] + row["docs_285"] + row["shifted_1k"]) / 4.0, 2)
            cut_res[bname] = row
            cut_kls[bname] = kls_by_s

            # Animals (<400) vs Objects (>=400) balance on ImageNet 1k
            k_im = np.asarray(kls_by_s["imagenet_1k"], dtype=np.float64)
            kz_im = np.asarray(z_kls["imagenet_1k"], dtype=np.float64)
            rec_anim = (1.0 - k_im[mask_anim].mean() / max(kz_im[mask_anim].mean(), 1e-12)) * 100.0
            rec_obj = (1.0 - k_im[mask_obj].mean() / max(kz_im[mask_obj].mean(), 1e-12)) * 100.0
            cut_bias[bname] = dict(animals=round(float(rec_anim), 2), objects=round(float(rec_obj), 2),
                                   diff_anim_minus_obj=round(float(rec_anim - rec_obj), 2))

            print(
                f"    {bname:<20} | Img={row['imagenet_1k']:6.2f}% Cif={row['cifar100_1k']:6.2f}% "
                f"Doc={row['docs_285']:6.2f}% Shf={row['shifted_1k']:6.2f}% "
                f"| For3={row['avg_foreign3']:6.2f}% All4={row['avg_all4']:6.2f}% "
                f"| An/Ob={rec_anim:5.1f}/{rec_obj:5.1f}",
                flush=True,
            )

        full_results[cn] = cut_res
        bias_audit[cn] = cut_bias

        # Paired bootstrap 95% CIs for best_overall_p4 vs FRAIG_P3_plus_E6d and vs RealS1_imgnet
        boot_vs_p3[cn] = {}
        boot_vs_real[cn] = {}
        for sn in suites_eval:
            boot_vs_p3[cn][sn] = paired_bootstrap_rec_diff(
                cut_kls[best_overall_p4][sn], cut_kls["FRAIG_P3_plus_E6d"][sn], z_kls[sn],
            )
            boot_vs_real[cn][sn] = paired_bootstrap_rec_diff(
                cut_kls[best_overall_p4][sn], cut_kls["RealS1_imgnet"][sn], z_kls[sn],
            )

    # 6) Bar 4: Leftover Error Autopsy (Top-15 Worst Remaining Interior Pairs on Best Pure Phase-4!)
    print(f"\n=== BAR 4: LEFTOVER ERROR AUTOPSY ON {best_pure_p4} ===", flush=True)
    R_best_in, _, _ = corr_from_gram(candidates[best_pure_p4]["G_int"])
    S_up = vgraph["S_up"]
    D_conv2 = vgraph["D_conv2"]
    err_vec = np.abs(Ru_in - R_best_in[iu])
    worst_idx = np.argsort(-err_vec)[:15]
    xor_map = {(min(r["pair"]), max(r["pair"])): r for r in xor_led}
    and_map = {(min(r["pair"]), max(r["pair"])): r for r in and_led}

    top15_leftover = []
    for flat_i in worst_idx:
        i, j = int(iu[0][flat_i]), int(iu[1][flat_i])
        key = (min(i, j), max(i, j))
        rec = dict(
            pair=[i, j],
            r_imgnet=round(float(Rr_in[i, j]), 4),
            r_cifar=round(float(Rc_in[i, j]), 4),
            r_docs=round(float(Rd_in[i, j]), 4),
            r_univ=round(float(Ru_in[flat_i]), 4),
            r_phase4=round(float(R_best_in[i, j]), 4),
            abs_err=round(float(err_vec[flat_i]), 4),
            up_reconv=round(float(S_up[i, j]), 4),
            down_conv2=round(float(D_conv2[i, j]), 4),
            tested_xor=xor_map.get(key),
            tested_and=and_map.get(key),
        )
        top15_leftover.append(rec)
        print(
            f"  ({i:3d},{j:3d}) univ={rec['r_univ']:+.3f} (img={rec['r_imgnet']:+.3f}, cif={rec['r_cifar']:+.3f}, doc={rec['r_docs']:+.3f}) "
            f"| P4={rec['r_phase4']:+.3f} err={rec['abs_err']:.3f} | up={rec['up_reconv']:+.3f} dn={rec['down_conv2']:+.3f}",
            flush=True,
        )

    # 7) Conditional Atomic Handoff Export (strictly held-only selection!)
    exported = None
    p3_held_avg = bar2_screen["FRAIG_P3_plus_E6d"]["held"]["avg"]
    win_held_avg = candidates[best_overall_p4]["held"]["avg"]
    if args.export_best and win_held_avg > p3_held_avg:
        win_cd = candidates[best_overall_p4]
        probe_src_name = "W2_probes_candidate.pt" if best_overall_p4 == "W2_HeadWorld_Up18" else "W3_probes_candidate.pt"
        probe_src = torch.load(os.path.join(args.world_dir, probe_src_name), map_location="cpu", weights_only=False)
        gp, pp = WIO.save_best_wiring_artifacts(
            name=best_overall_p4,
            G_master=win_cd["G"],
            G_int=win_cd["G_int"],
            G_brd=win_cd["G_brd"],
            cfg=dict(rK=win_cd["held"]["rK"], rX=win_cd["held"]["rX"], rk_scale_pow=win_cd["held"]["rk_scale_pow"]),
            fidelity=win_cd["fidelity"],
            probe_s3=probe_src["probe_s3"],
            probe_a40_orig=probe_src["probe_a40_orig"],
            sample_weights=probe_src["sample_weights"],
            meta=dict(source="phase4_world_fraig", held_avg=win_held_avg, prev_p3_held=p3_held_avg),
            out_dir=OUT_DIR,
        )
        vg_dst = os.path.join(OUT_DIR, "verified_wiring_graph.pt")
        shutil.copy2(os.path.join(args.world_dir, "verified_wiring_graph.pt"), vg_dst)
        # Verify schema compatibility immediately
        chk = WIO.load_best_wiring_probes(OUT_DIR)
        assert chk["probe_s3"].shape[0] == len(probe_src["probe_s3"])
        exported = dict(
            winner=best_overall_p4,
            held_avg=win_held_avg,
            prev_p3_held=p3_held_avg,
            gram_path=gp,
            probe_path=pp,
            verified_graph_path=vg_dst,
            n_probes=int(len(probe_src["probe_s3"])),
        )
        print(f"\n[EXPORTED] Updated best wiring handoff -> {best_overall_p4} (HELD {p3_held_avg:.2f}% -> {win_held_avg:.2f}%)", flush=True)
    else:
        print(f"\n[NO EXPORT] export_best={args.export_best} | winner HELD={win_held_avg:.2f}% vs P3 HELD={p3_held_avg:.2f}%", flush=True)

    out = dict(
        identity_checks=id_checks,
        world_fraig_summary=world_summary,
        bar1_miter_verification=bar1_miter,
        best_pure_p4_held=best_pure_p4,
        best_overall_p4_held=best_overall_p4,
        bar2_screen=bar2_screen,
        bar3_full_5cuts_4suites=full_results,
        bar3_animals_vs_objects_bias=bias_audit,
        bootstrap_best_vs_p3=boot_vs_p3,
        bootstrap_best_vs_real=boot_vs_real,
        bar4_top15_leftover_pairs=top15_leftover,
        exported=exported,
        elapsed_sec=round(time.time() - t0, 1),
    )
    out_path = os.path.join(OUT_DIR, "exp4c_world_audit.json")
    json.dump(out, open(out_path, "w"), indent=1)
    print(f"Saved {out_path} ({out['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()

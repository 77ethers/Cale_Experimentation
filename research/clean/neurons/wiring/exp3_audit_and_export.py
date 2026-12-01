"""Deterministic Wiring Track — Phase 3 Local 3-Bar Audit & Handoff Exporter.

Grades the remote GPU-pulled zero-photo frozen-chip FRAIG / SAT Sweeping outputs strictly apples-to-apples
across ALL 3 Bars on local Mac exact reference suites:
  - Bar 1: Exact Frozen-Chip Miter Truth & BN Operating-Envelope Alignment (0 data!)
  - Bar 2: Round-by-Round Convergence, Hard Twins/Rivals, Top-15 Missed Reconvergent Pairs,
           and Seed-A vs. Seed-B vs. Seed-Free Determinism Audit
  - Bar 3: Full 5-Cut (n11, n64, n192, w50p_40, n384) x 4-Suite (ImageNet 1k, CIFAR-100 1k,
           Mixed Docs 285, Color-Shifted 1k) Coarsening Audit at 0.00% Kept-Neuron Drift
           with nK-aware held-only (n=150) ridge selection and paired bootstrap 95% CIs
           against BOTH `NetS1_locked` (s16) and `E6d_agnostic_raw_l1` (wiring/exp2)!

Exports:
  - `research/clean/neurons/out/wiring/exp3_fraig_audit.json`
  - `research/clean/neurons/out/wiring/best_wiring_master_gram.pt` (if beating held reference, or versioned)
  - `research/clean/neurons/out/wiring/best_wiring_probes.pt` (clean handoff for parallel `s18_reading/`)
"""
import argparse
import json
import math
import os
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
from exp1_wiring_microscope import (  # noqa: E402
    build_deterministic_dct_basis,
    build_split_grams,
    corr_from_gram,
    forward_to_stage4,
)
from exp2_deterministic_engines import audit_map_fidelity  # noqa: E402

torch.set_grad_enabled(True)
OUT_DIR = os.path.join(CLEAN, "neurons/out/wiring")
DEV = "cpu"


def _load_triu(path, key):
    pack = torch.load(path, map_location="cpu", weights_only=False)
    return WIO.unpack_sym_triu(pack[key])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fraig_dir", default=os.path.join(OUT_DIR, "fraig_uva"))
    ap.add_argument("--export_best", action="store_true", help="Update best_wiring_master_gram.pt & best_wiring_probes.pt")
    args = ap.parse_args()

    t0 = time.time()
    A = S4.load_A().eval()
    cuts = S4.get_cuts()
    cache = S4.load_or_build_cache()
    bundle = torch.load(os.path.join(CLEAN, "neurons/out/s17/s17_bundle.pt"), map_location="cpu", weights_only=False)
    props = torch.load(os.path.join(CLEAN, "neurons/out/s15/cache_prop.pt"), map_location="cpu", weights_only=False)
    net_pack = torch.load(os.path.join(CLEAN, "neurons/out/s16/best_netonly_master_gram.pt"), map_location="cpu", weights_only=False)
    exp2_pack = torch.load(os.path.join(OUT_DIR, "best_wiring_master_gram.pt"), map_location="cpu", weights_only=False)
    fraig_summary = json.load(open(os.path.join(args.fraig_dir, "fraig_summary.json")))

    print(f"[{time.time()-t0:5.1f}s] Loaded ResNet-18, caches, s16 NetS1, exp2 best ({exp2_pack['name']}), and FRAIG summary", flush=True)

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

        # Deterministic DCT border anchor (0 randomness, 0 photos)
        x_dct = build_deterministic_dct_basis()
        s3_dct, a40_dct, _ = forward_to_stage4(A, x_dct, bs=64)
        _, _, G_dct_brd = build_split_grams(a40_dct, s3_dct)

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
    refs = dict(
        Rr_all=Rr_all, Rr_in=Rr_in, Rr_brd=Rr_brd,
        Rc_all=Rc_all, Rc_in=Rc_in, Rc_brd=Rc_brd,
        Rd_all=Rd_all, Rd_in=Rd_in, Ru_in=Ru_in,
        strong_twins=(Ru_in > 0.12), strong_rivals=(Ru_in < -0.05),
    )

    # 2) Unpack FRAIG Grams (round-by-round + seed-free + clean syntheses)
    G_fraig_int = _load_triu(os.path.join(args.fraig_dir, "fraig_final_G_int.pt"), "G_int")
    G_fraig_brd = _load_triu(os.path.join(args.fraig_dir, "fraig_final_G_brd.pt"), "G_brd")
    G_fraig_all = 0.5 * (((25.0 / 49.0) * G_fraig_int + (24.0 / 49.0) * G_fraig_brd)
                         + ((25.0 / 49.0) * G_fraig_int + (24.0 / 49.0) * G_fraig_brd).T)

    candidates = {
        "FRAIG_r0_hum": dict(G=_load_triu(os.path.join(args.fraig_dir, "fraig_round0_G_all.pt"), "G_all"), G_int=None, G_brd=None),
        "FRAIG_s1_topo": dict(G=_load_triu(os.path.join(args.fraig_dir, "fraig_stage1_G_all.pt"), "G_all"), G_int=None, G_brd=None),
        "FRAIG_final_frozen": dict(G=G_fraig_all, G_int=G_fraig_int, G_brd=G_fraig_brd),
    }
    p_r2 = os.path.join(args.fraig_dir, "fraig_round2_G_all.pt")
    if os.path.isfile(p_r2):
        candidates["FRAIG_r2_mid"] = dict(G=_load_triu(p_r2, "G_all"), G_int=None, G_brd=None)
    p_sf = os.path.join(args.fraig_dir, "fraig_seedfree_G_all.pt")
    if os.path.isfile(p_sf):
        candidates["FRAIG_seedfree"] = dict(G=_load_triu(p_sf, "G_all"), G_int=None, G_brd=None)

    # Clean PSD-safe zero-photo syntheses (selected STRICTLY on held n=150!)
    # (a) FRAIG frozen + deterministic DCT border anchor (15% trace-matched)
    tr_fb = float(np.trace(G_fraig_brd[:4608, :4608]))
    tr_db = max(float(np.trace(G_dct_brd[:4608, :4608])), 1e-12)
    D_sc = np.ones(4865, dtype=np.float64)
    D_sc[:-1] = math.sqrt(tr_fb / tr_db)
    G_dct_brd_sc = (D_sc[:, None] * G_dct_brd) * D_sc[None, :]
    G_brd_mix = 0.85 * G_fraig_brd + 0.15 * G_dct_brd_sc
    G_fraig_dct = (25.0 / 49.0) * G_fraig_int + (24.0 / 49.0) * G_brd_mix
    G_fraig_dct = 0.5 * (G_fraig_dct + G_fraig_dct.T)
    candidates["FRAIG_plus_DCTbrd"] = dict(G=G_fraig_dct, G_int=G_fraig_int, G_brd=G_brd_mix)

    # (b) FRAIG frozen + Phase-2 E6d ATPG blend (trace-matched 50/50 PSD convex combo)
    G_e6d = exp2_pack["G_master"]
    tr_f = float(np.trace(G_fraig_all[:4608, :4608]))
    tr_e = max(float(np.trace(G_e6d[:4608, :4608])), 1e-12)
    D_e = np.ones(4865, dtype=np.float64)
    D_e[:-1] = math.sqrt(tr_f / tr_e)
    G_e6d_sc = (D_e[:, None] * G_e6d) * D_e[None, :]
    G_combo = 0.6 * G_fraig_all + 0.4 * G_e6d_sc
    G_combo = 0.5 * (G_combo + G_combo.T)
    candidates["FRAIG_plus_E6d"] = dict(G=G_combo, G_int=G_fraig_int, G_brd=G_fraig_brd)

    # Also test Phase-2 E6d with our upgraded nK-aware held ridge selector!
    candidates["E6d_exp2_nKridge"] = dict(G=G_e6d, G_int=exp2_pack.get("G_int"), G_brd=exp2_pack.get("G_brd"))

    # 3) Bar 2 Map Fidelity + Multi-Cut Held-Only (n=150) Ridge Screening (n11 + n192 + w50p_40!)
    print("\n=== BAR 2 & HELD SCREENING (n=150 on n11, n192, w50p_40 — ZERO test leakage!) ===", flush=True)
    held_150 = {k: (v[:150] if hasattr(v, "__len__") and len(v) >= 150 else v) for k, v in cache["held"].items()}
    ev_held = FastExactStage4Evaluator(A, held_150, dev=DEV)
    assert ev_held.identity_max_kl < 1e-4
    z_kls_held = {}
    for cn in ("n11", "n192", "w50p_40"):
        D, K = cuts[cn]["D"], cuts[cn]["K"]
        _, z_kls_held[cn] = ev_held.eval_model(S4.delete_layer40(A, D), K=K)

    screen = {}
    for name, cd in candidates.items():
        fid = audit_map_fidelity(cd["G"], cd["G_int"], cd["G_brd"], refs)
        hsel = WIO.select_ridge_on_held_multicut(A, cd["G"], cuts, ev_held, z_kls_held, CC)
        cd["fidelity"] = fid
        cd["held"] = hsel
        screen[name] = dict(fidelity=fid, held=hsel)
        print(
            f"  {name:<22} | intU={fid['int_vs_univ']:+.4f} allR={fid['all_vs_imgnet']:+.4f} "
            f"allC={fid['all_vs_cifar']:+.4f} tw={fid['twins_r']:+.3f} rv={fid['rivals_r']:+.3f} "
            f"| HELD(3cut)={hsel['avg']:5.2f}% (rK={hsel['rK']}, rX={hsel['rX']}, p={hsel['rk_scale_pow']}) "
            f"| top5={fid['top5_missed_int']}",
            flush=True,
        )

    # 4) Bar 3 Full 5-Cut x 4-Suite Verification (0.00% Kept-Neuron Drift)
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

    # Pick overall held winner among new FRAIG candidates (excluding E6d_exp2_nKridge)
    fraig_only = [k for k in candidates if k.startswith("FRAIG_")]
    best_fraig = sorted(fraig_only, key=lambda k: -candidates[k]["held"]["avg"])[0]
    print(f"  Best FRAIG build on HELD: {best_fraig} ({candidates[best_fraig]['held']['avg']:.2f}%)", flush=True)

    # Same-form Random Null
    rng_null = np.random.default_rng(3099)
    Z_rand = np.concatenate([rng_null.standard_normal((512, 512 * 9 + 256)) * 0.05, np.ones((512, 1))], axis=1)
    G_rand = 0.5 * ((Z_rand.T @ Z_rand) / 512.0 + ((Z_rand.T @ Z_rand) / 512.0).T)

    eval_builds = [
        ("NetS1_locked_s16", net_pack["G_master"], net_pack["cfg"]["rK"], net_pack["cfg"]["rX"], 0.0),
        ("E6d_exp2_orig", G_e6d, exp2_pack["cfg"]["rK"], exp2_pack["cfg"]["rX"], 0.0),
        ("E6d_exp2_nKridge", G_e6d, candidates["E6d_exp2_nKridge"]["held"]["rK"],
         candidates["E6d_exp2_nKridge"]["held"]["rX"], candidates["E6d_exp2_nKridge"]["held"]["rk_scale_pow"]),
        ("FRAIG_r0_hum", candidates["FRAIG_r0_hum"]["G"], candidates["FRAIG_r0_hum"]["held"]["rK"],
         candidates["FRAIG_r0_hum"]["held"]["rX"], candidates["FRAIG_r0_hum"]["held"]["rk_scale_pow"]),
        ("FRAIG_final_frozen", candidates["FRAIG_final_frozen"]["G"], candidates["FRAIG_final_frozen"]["held"]["rK"],
         candidates["FRAIG_final_frozen"]["held"]["rX"], candidates["FRAIG_final_frozen"]["held"]["rk_scale_pow"]),
    ]
    for extra_k in ("FRAIG_seedfree", "FRAIG_plus_DCTbrd", "FRAIG_plus_E6d"):
        if extra_k in candidates and extra_k not in [b[0] for b in eval_builds]:
            h = candidates[extra_k]["held"]
            eval_builds.append((extra_k, candidates[extra_k]["G"], h["rK"], h["rX"], h["rk_scale_pow"]))
    eval_builds.extend([
        ("RealS1_imgnet", G_real_all, 1e-2, 5e-2, 0.0),
        ("CifarS1_foreign", G_cif_all, 1e-2, 5e-2, 0.0),
        ("Random_Null", G_rand, 1e-2, 5e-2, 0.0),
    ])

    cut_names = ("n11", "n64", "n192", "w50p_40", "n384")
    full_results = {}
    boot_vs_nets1 = {}
    boot_vs_e6d = {}

    for cn in cut_names:
        D, K = cuts[cn]["D"], cuts[cn]["K"]
        cfg = CC.CutConfig(D=D, K=K, name=cn)
        Z = S4.delete_layer40(A, D)
        z_kls = {sn: ev.eval_model(Z, K=K)[1] for sn, ev in evs.items()}

        cut_res, kls_store = {}, {}
        for bname, G_m, rK, rX, p_pow in eval_builds:
            rK_eff, rX_eff = WIO.effective_ridge(rK, rX, len(K), rk_scale_pow=p_pow)
            bm, _ = CC.apply_cut_config(A, G_m, cfg, ridge_K=rK_eff, has_X=True, ridge_X=rX_eff)
            assert verify_deleted_zero(bm, D) == 0.0
            s_out = {}
            kls_store[bname] = {}
            for sn, ev in evs.items():
                r_m, kl_v = ev.eval_model(bm, kl_Z=z_kls[sn], K=K)
                assert r_m["kept_l40_drift"] == 0.0
                s_out[sn] = round(r_m["rec_all"] * 100.0, 2)
                kls_store[bname][sn] = kl_v
            s_out["avg_foreign3"] = round((s_out["cifar100_1k"] + s_out["docs_285"] + s_out["shifted_1k"]) / 3.0, 2)
            s_out["avg_all4"] = round((s_out["imagenet_1k"] + s_out["cifar100_1k"] + s_out["docs_285"] + s_out["shifted_1k"]) / 4.0, 2)
            cut_res[bname] = s_out

        boot_vs_nets1[cn] = {
            sn: S4.paired_boot_diff(kls_store[best_fraig][sn], kls_store["NetS1_locked_s16"][sn], z_kls[sn])
            for sn in ("imagenet_1k", "cifar100_1k", "docs_285", "shifted_1k")
        }
        boot_vs_e6d[cn] = {
            sn: S4.paired_boot_diff(kls_store[best_fraig][sn], kls_store["E6d_exp2_orig"][sn], z_kls[sn])
            for sn in ("imagenet_1k", "cifar100_1k", "docs_285", "shifted_1k")
        }
        full_results[cn] = cut_res

        print(f"\n  --- Cut {cn} ({len(D)} deleted) --- [ImgNet | CIFAR | Docs | Shift | F3 | A4]", flush=True)
        for bname, _, _, _, _ in eval_builds:
            r = cut_res[bname]
            print(f"    {bname:<22} | {r['imagenet_1k']:5.1f}% | {r['cifar100_1k']:5.1f}% | {r['docs_285']:5.1f}% | {r['shifted_1k']:5.1f}% | F3={r['avg_foreign3']:5.1f}% | A4={r['avg_all4']:5.1f}%", flush=True)
        b_e6 = " | ".join(
            f"{sn[:4]}={boot_vs_e6d[cn][sn]['diff']*100:+.2f} [{boot_vs_e6d[cn][sn]['ci95'][0]*100:+.2f},{boot_vs_e6d[cn][sn]['ci95'][1]*100:+.2f}]"
            for sn in ("imagenet_1k", "cifar100_1k", "docs_285", "shifted_1k")
        )
        print(f"    Bootstrap ({best_fraig} vs E6d): {b_e6}", flush=True)

    # 5) Export clean handoff artifacts for `s18_reading/`!
    exported = None
    if args.export_best:
        probes = torch.load(os.path.join(args.fraig_dir, "fraig_probes_handoff.pt"), map_location="cpu", weights_only=False)
        win = candidates[best_fraig]
        gp, pp = WIO.save_best_wiring_artifacts(
            name=best_fraig,
            G_master=win["G"],
            G_int=win["G_int"] if win["G_int"] is not None else G_fraig_int,
            G_brd=win["G_brd"] if win["G_brd"] is not None else G_fraig_brd,
            cfg=dict(rK=win["held"]["rK"], rX=win["held"]["rX"], rk_scale_pow=win["held"]["rk_scale_pow"]),
            fidelity=win["fidelity"],
            probe_s3=probes["probe_s3"],
            probe_a40_orig=probes["probe_a40_orig"],
            sample_weights=probes["sample_weights"],
            meta=probes["meta"],
            out_dir=OUT_DIR,
        )
        # Immediate read-only loader sanity test!
        chk = WIO.load_best_wiring_probes(OUT_DIR)
        assert chk["probe_s3"].shape[1:] == (256, 14, 14) and chk["probe_a40_orig"].shape[1:] == (512, 7, 7)
        exported = dict(
            winner=best_fraig,
            gram_path=gp,
            probe_path=pp,
            probe_mb=round(os.path.getsize(pp) / 1e6, 2),
            n_probes=int(len(chk["probe_s3"])),
        )
        print(f"\n  [EXPORTED] {best_fraig} -> {pp} ({exported['probe_mb']} MB, {exported['n_probes']} probes) [LOADER PASSED!]", flush=True)

    out = dict(
        identity_checks=id_checks,
        fraig_summary=fraig_summary,
        best_fraig_held=best_fraig,
        bar2_screen=screen,
        bar3_full_5cuts_4suites=full_results,
        bootstrap_best_vs_nets1=boot_vs_nets1,
        bootstrap_best_vs_e6d=boot_vs_e6d,
        exported=exported,
        elapsed_sec=round(time.time() - t0, 1),
    )
    out_path = os.path.join(OUT_DIR, "exp3_fraig_audit.json")
    json.dump(out, open(out_path, "w"), indent=1)
    print(f"Saved {out_path} in {out['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()

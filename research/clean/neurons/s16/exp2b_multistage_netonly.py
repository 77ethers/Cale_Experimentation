"""Phase 2B (Session 16 — Milestone 1): Multi-Stage BN-Anchored Network-Only Probing
(Building directly on Phase 2's discovery that `sparse_s2_trainbn` jumped M2_cos 0.851 -> 0.910,
 M2_effR 20.8 -> 39.7/38.8, lag01 0.890 -> 0.928 in 4.8 seconds with ZERO real photos!).

Tests strictly zero-photo, architecture-agnostic BN-anchored probes across stages:
  1. `bn_noise_multiscale`    (layer 0 -> layer4.0; early spatial correlations)
  2. `sparse_s1_trainbn`      (layer 1 -> layer2 -> layer3 -> layer4.0; mid-layer correlations, no stem washout)
  3. `sparse_s2_trainbn`      (layer 2 -> layer3 -> layer4.0; M2_cos=0.910, M2_effR=39.7!)
  4. `sparse_s3_trainbn`      (layer 3 -> layer4.0; direct parent-layer sparse probing + templates)
  5. `lock_open_s2_trainbn`   (BN-anchored balanced feature-space lock opening of ALL 512 neurons equally!)
  6. Multi-stage network-only blends combining complementary layers (locked strictly on HELD n192 + w50p_40).

Also compares the locked network-only formula against BOTH:
  - In-domain real-photo map, AND
  - Out-of-domain real-photo map (AnimalsMap -> Objects, ObjectsMap -> Animals)
across all 9 cuts!

Outputs: research/clean/neurons/out/s16/exp2b_multistage_netonly.json
         research/clean/neurons/out/s16/best_netonly_master_gram.pt (updated if held improves!)
"""
import copy
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CLEAN = "/Users/shonusengupta/Cale_Experimentation/research/clean"
for p in ("neurons/s10", "neurons/s11", "neurons/s12", "neurons/s13", "neurons/s14", "neurons/s15", "neurons/s16"):
    full = os.path.join(CLEAN, p)
    if full not in sys.path:
        sys.path.insert(0, full)

import s4_common as S4  # noqa: E402
import s15_spatial_prop as SP  # noqa: E402
import cut_config as CC  # noqa: E402
from exp1_pure_weight_spatial_3x3 import FastExactStage4Evaluator  # noqa: E402
from exp1_dissect_trained_vs_calc import verify_deleted_zero  # noqa: E402
from exp3_milestone1_scorecard import build_full_branch_ladder  # noqa: E402
from exp2_network_only_mapping import _audit_fidelity, _compute_stats_and_gram, extract_sparse_s2_to_s3  # noqa: E402

torch.set_grad_enabled(True)
OUT_DIR = os.path.join(CLEAN, "neurons/out/s16")
os.makedirs(OUT_DIR, exist_ok=True)
DEV = "mps" if torch.backends.mps.is_available() else "cpu"


def _set_bn_anchored(mod):
    """Set BatchNorm2d layers to batch-normalize while preserving trained bn.weight/bias and never altering buffers."""
    mod.eval()
    for m in mod.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.train()
            m.momentum = 0.0
    return mod


@torch.no_grad()
def extract_sparse_s1_trainbn(A, n_samples=1024, bs=64, seed=1631):
    """Inject sparse localized heavy-tailed activations at layer1 (64x56x56) -> BN-anchored layer2 -> layer3 -> layer4.0."""
    m = _set_bn_anchored(copy.deepcopy(A))
    s1_w = A.layer1[1].bn2.weight.detach().abs().float().clamp_min(0.05)
    s1_w = s1_w / s1_w.mean().clamp_min(1e-6)

    # Layer2.0 positive read templates (128, 64, 3, 3)
    s2_sc, _ = S4.TB._bn_affine(A.layer2[0].bn1)
    W20 = F.relu((A.layer2[0].conv1.weight * s2_sc[:, None, None, None]).detach().float())
    W20 = W20 / W20.flatten(1).norm(dim=1).clamp_min(1e-6)[:, None, None, None]

    gen = torch.Generator().manual_seed(seed)
    perm2 = torch.cat([torch.randperm(128, generator=gen) for _ in range((n_samples * 8) // 128 + 2)])
    ptr = 0
    s3_list, a40_list = [], []

    for i in range(0, n_samples, bs):
        cur = min(bs, n_samples - i)
        h1_batch = []
        for b in range(cur):
            idx_g = i + b
            h = torch.zeros((64, 56, 56), dtype=torch.float32)
            p_keep = 0.20 + 0.35 * float(torch.rand(1, generator=gen))
            ch_mask = (torch.rand((64, 1, 1), generator=gen) < p_keep).float()
            for sz in (56, 28, 14, 7):
                z = torch.randn((1, 64, sz, sz), generator=gen)
                if sz != 56:
                    z = F.interpolate(z, size=(56, 56), mode="bilinear", align_corners=False)
                h += z[0]
            h = F.relu(h) * ch_mask * s1_w[:, None, None]
            if idx_g % 2 == 0:
                for _ in range(6):
                    p = int(perm2[ptr])
                    ptr += 1
                    ry = int(torch.randint(0, 26, (1,), generator=gen)) * 2
                    rx = int(torch.randint(0, 26, (1,), generator=gen)) * 2
                    h[:, ry:ry + 3, rx:rx + 3] += 2.5 * W20[p]
            rms = h.pow(2).mean().sqrt().clamp_min(1e-5)
            h1_batch.append(h * (0.45 / rms))
        h1 = torch.stack(h1_batch, dim=0)
        h2 = m.layer2(h1)
        s3 = m.layer3(h2)
        a40 = F.relu(m.layer4[0].bn1(m.layer4[0].conv1(s3)))
        s3_list.append(s3.half())
        a40_list.append(a40.half())
    return torch.cat(s3_list, dim=0), torch.cat(a40_list, dim=0)


@torch.no_grad()
def extract_sparse_s3_trainbn(A, n_samples=1024, bs=64, seed=1632):
    """Inject sparse localized multi-scale activations directly at layer3 (256x14x14) + layer4.0 templates -> BN-anchored layer4.0."""
    b0 = _set_bn_anchored(copy.deepcopy(A.layer4[0]))
    s3_w = A.layer3[1].bn2.weight.detach().abs().float().clamp_min(0.05)
    s3_w = s3_w / s3_w.mean().clamp_min(1e-6)

    s1_40, _ = S4.TB._bn_affine(A.layer4[0].bn1)
    W40 = F.relu((A.layer4[0].conv1.weight * s1_40[:, None, None, None]).detach().float())
    W40 = W40 / W40.flatten(1).norm(dim=1).clamp_min(1e-6)[:, None, None, None]

    gen = torch.Generator().manual_seed(seed)
    perm4 = torch.cat([torch.randperm(512, generator=gen) for _ in range((n_samples * 8) // 512 + 2)])
    ptr = 0
    s3_list, a40_list = [], []

    for i in range(0, n_samples, bs):
        cur = min(bs, n_samples - i)
        s3_b = []
        for b in range(cur):
            idx_g = i + b
            h = torch.zeros((256, 14, 14), dtype=torch.float32)
            p_keep = 0.15 + 0.35 * float(torch.rand(1, generator=gen))
            ch_mask = (torch.rand((256, 1, 1), generator=gen) < p_keep).float()
            for sz in (14, 7, 4):
                z = torch.randn((1, 256, sz, sz), generator=gen)
                if sz != 14:
                    z = F.interpolate(z, size=(14, 14), mode="bilinear", align_corners=False)
                h += z[0]
            h = F.relu(h) * ch_mask * s3_w[:, None, None]
            if idx_g % 2 == 0:
                for _ in range(6):
                    c = int(perm4[ptr])
                    ptr += 1
                    ry = int(torch.randint(0, 6, (1,), generator=gen)) * 2
                    rx = int(torch.randint(0, 6, (1,), generator=gen)) * 2
                    h[:, ry:ry + 3, rx:rx + 3] += 2.0 * W40[c]
            rms = h.pow(2).mean().sqrt().clamp_min(1e-5)
            s3_b.append(h * (0.24 / rms))
        s3 = torch.stack(s3_b, dim=0)
        a40 = F.relu(b0.bn1(b0.conv1(s3)))
        s3_list.append(s3.half())
        a40_list.append(a40.half())
    return torch.cat(s3_list, dim=0), torch.cat(a40_list, dim=0)


def extract_lock_open_s2_trainbn(A, n_samples=512, steps=18, bs=64, lr=0.18, seed=1633):
    """BN-anchored balanced feature-space lock-opening from layer2 -> layer3 -> layer4.0!
    Every single layer4.0 neuron 0..511 gets exact equal target turns, while BN-anchoring preserves
    every channel's exact trained scale/bias (fixing Phase 2's eval-BN scale explosion).
    """
    torch.set_grad_enabled(True)
    l3 = _set_bn_anchored(copy.deepcopy(A.layer3))
    b40_c1 = copy.deepcopy(A.layer4[0].conv1).eval()
    b40_bn1 = _set_bn_anchored(copy.deepcopy(A.layer4[0].bn1))
    for mod in (l3, b40_c1, b40_bn1):
        for p in mod.parameters():
            p.requires_grad_(False)

    gen = torch.Generator().manual_seed(seed)
    perm_primary = torch.randperm(512, generator=gen)
    s3_list, a40_list = [], []

    for start in range(0, n_samples, bs):
        cur = min(bs, n_samples - start)
        u0 = torch.zeros((cur, 128, 28, 28), dtype=torch.float32)
        for sz in (28, 14, 7):
            z = torch.randn((cur, 128, sz, sz), generator=gen)
            if sz != 28:
                z = F.interpolate(z, size=(28, 28), mode="bilinear", align_corners=False)
            u0 += z
        u0 = u0 * 0.25 + 0.05
        U = u0.clone().requires_grad_(True)
        opt = torch.optim.Adam([U], lr=lr)

        tgt_mask = torch.zeros((cur, 512, 7, 7), dtype=torch.float32)
        for b in range(cur):
            g_idx = start + b
            c_main = int(perm_primary[g_idx % 512])
            cy = int(torch.randint(1, 6, (1,), generator=gen))
            cx = int(torch.randint(1, 6, (1,), generator=gen))
            tgt_mask[b, c_main, max(0, cy - 1):min(7, cy + 2), max(0, cx - 1):min(7, cx + 2)] = 1.0
            for _ in range(3):
                c_sec = int(torch.randint(0, 512, (1,), generator=gen))
                sy = int(torch.randint(0, 6, (1,), generator=gen))
                sx = int(torch.randint(0, 6, (1,), generator=gen))
                tgt_mask[b, c_sec, sy:sy + 2, sx:sx + 2] = 0.5

        for _ in range(steps):
            H2 = F.relu(U)
            s3 = l3(H2)
            z40 = b40_bn1(b40_c1(s3))
            act_loss = -torch.tanh(z40 / 1.5).mul(tgt_mask).sum() / tgt_mask.sum().clamp_min(1.0)
            reg_l2 = 0.03 * H2.pow(2).mean()
            reg_l1 = 0.02 * H2.mean()
            loss = act_loss + reg_l2 + reg_l1
            opt.zero_grad()
            loss.backward()
            opt.step()

        with torch.no_grad():
            H2_f = F.relu(U)
            s3_f = l3(H2_f)
            a40_f = F.relu(b40_bn1(b40_c1(s3_f)))
            s3_list.append(s3_f.half())
            a40_list.append(a40_f.half())
    return torch.cat(s3_list, dim=0), torch.cat(a40_list, dim=0)


def main():
    t0 = time.time()
    A = S4.load_A()
    W = S4.extract_stage4_weights(A)
    cache = S4.load_or_build_cache()
    cuts = S4.get_cuts()
    cuts.update(build_full_branch_ladder(W))

    props = torch.load(os.path.join(CLEAN, "neurons/out/s15/cache_prop.pt"), map_location="cpu", weights_only=False)
    st_real = props["real"]
    G_real = CC.build_master_gram(st_real["a40"], st_real["s3"])

    held_sub = {k: (v[:150] if hasattr(v, "__len__") and len(v) == len(cache["held"]["s3"]) else v)
                for k, v in cache["held"].items()}
    ev_held = FastExactStage4Evaluator(A, held_sub, dev=DEV)
    ev_test = FastExactStage4Evaluator(A, cache["test"], dev=DEV)

    # 1) Build all BN-anchored multi-stage probes (strictly ZERO real photos!)
    probes = {}
    probes["bn_noise_multiscale"] = (props["bn_noise_multiscale"]["s3"], props["bn_noise_multiscale"]["a40"], 0.0)
    print("=== Building Multi-Stage BN-Anchored Network-Only Probes (ZERO real photos) ===", flush=True)
    for name, fn in (
        ("sparse_s1_trainbn", lambda: extract_sparse_s1_trainbn(A, n_samples=1024)),
        ("sparse_s2_trainbn", lambda: extract_sparse_s2_to_s3(A, n_samples=1024, bn_mode="train", seed=1621)),
        ("sparse_s3_trainbn", lambda: extract_sparse_s3_trainbn(A, n_samples=1024)),
        ("lock_open_s2_trainbn", lambda: extract_lock_open_s2_trainbn(A, n_samples=512, steps=18, bs=64)),
    ):
        ts = time.time()
        s3_e, a40_e = fn()
        sec = round(time.time() - ts, 2)
        probes[name] = (s3_e, a40_e, sec)
        print(f"  Built {name:<22} ({len(a40_e)} samples, {sec:5.1f}s) | "
              f"s3_std={s3_e.float().std():.3f} a40_zero={(a40_e==0).float().mean():.3f} a40_std={a40_e.float().std():.3f}", flush=True)

    grams, fidelities = {}, {}
    print("\n=== Matrix Fidelity Audit vs. Real Photos ===", flush=True)
    for name, (s3_e, a40_e, sec) in probes.items():
        st_e, G_e = _compute_stats_and_gram(s3_e, a40_e)
        fid = _audit_fidelity(st_e, st_real)
        fid["setup_sec"] = sec
        grams[name] = G_e
        fidelities[name] = fid
        print(f"  {name:<22} M2_cos={fid['M2_cos']:.3f} M2_off={fid['M2_off_r']:.3f} M2_R={fid['M2_effR']:4.1f} | "
              f"Cov_off={fid['Cov_off_r']:.3f} Cov_R={fid['Cov_effR']:5.1f}/98.7 | "
              f"CovAX={fid['CovAX_cos']:+.3f} lag01={fid['lag01_cos']:.3f} sub50={fid['top50_subspace_cos']:.3f}", flush=True)

    # Multi-stage complementary blends (all 100% network-only!)
    def _mix(items):
        Gm = np.zeros_like(G_real)
        for w, nm in items:
            Gm += w * grams[nm]
        return 0.5 * (Gm + Gm.T)

    blend_specs = {
        "mix_ms_s1": [(0.5, "bn_noise_multiscale"), (0.5, "sparse_s1_trainbn")],
        "mix_ms_s2": [(0.5, "bn_noise_multiscale"), (0.5, "sparse_s2_trainbn")],
        "mix_ms_lock2": [(0.5, "bn_noise_multiscale"), (0.5, "lock_open_s2_trainbn")],
        "mix_s1_s2": [(0.5, "sparse_s1_trainbn"), (0.5, "sparse_s2_trainbn")],
        "mix_ms_s1_s2": [(0.34, "bn_noise_multiscale"), (0.33, "sparse_s1_trainbn"), (0.33, "sparse_s2_trainbn")],
        "mix_ms_s1_s2_lock2": [(0.25, "bn_noise_multiscale"), (0.25, "sparse_s1_trainbn"),
                               (0.25, "sparse_s2_trainbn"), (0.25, "lock_open_s2_trainbn")],
        "mix_s1_s2_lock2": [(0.34, "sparse_s1_trainbn"), (0.33, "sparse_s2_trainbn"), (0.33, "lock_open_s2_trainbn")],
        "mix_ms_s1_s2_s3": [(0.25, "bn_noise_multiscale"), (0.25, "sparse_s1_trainbn"),
                            (0.25, "sparse_s2_trainbn"), (0.25, "sparse_s3_trainbn")],
    }
    for bname, spec in blend_specs.items():
        grams[bname] = _mix(spec)
        # Also audit matrix fidelity of the concatenated mixture!
        s3_cat = torch.cat([probes[nm][0] for _, nm in spec], dim=0)
        a40_cat = torch.cat([probes[nm][1] for _, nm in spec], dim=0)
        st_b = SP.compute_empirical_spatial_moments_from_tensors(s3_cat, a40_cat)
        fidelities[bname] = _audit_fidelity(st_b, st_real)

    # 2) Held-only selection (n192 + w50p_40, ZERO test peeking!)
    print("\n=== Held-Only Selection (n192 + w50p_40, n=150 held, ZERO test peeking) ===", flush=True)
    z_he = {cn: ev_held.eval_model(S4.delete_layer40(A, cuts[cn]["D"]))[1] for cn in ("n192", "w50p_40")}
    held_scores = {}
    best_score, best_cfg = -1e9, None
    for gname, Gm in grams.items():
        best_g, best_rk, best_rx, best_pair = -1e9, None, None, None
        for rK in (1e-3, 5e-3, 1e-2):
            for rX in (5e-3, 2e-2):
                recs = []
                for cn in ("n192", "w50p_40"):
                    cfg = CC.CutConfig(D=cuts[cn]["D"], K=cuts[cn]["K"], name=cn)
                    bm, _ = CC.apply_cut_config(A, Gm, cfg, ridge_K=rK, has_X=True, ridge_X=rX)
                    recs.append(ev_held.eval_model(bm, kl_Z=z_he[cn])[0]["rec_all"])
                avg = float(np.mean(recs))
                if avg > best_g:
                    best_g, best_rk, best_rx, best_pair = avg, rK, rX, recs
        held_scores[gname] = dict(n192=round(best_pair[0], 5), w50p_40=round(best_pair[1], 5),
                                  avg=round(best_g, 5), rK=best_rk, rX=best_rx)
        f = fidelities[gname]
        print(f"  {gname:<22} held={best_g*100:5.2f}% (n192={best_pair[0]*100:5.2f}%, w50p={best_pair[1]*100:5.2f}%) "
              f"[rK={best_rk}, rX={best_rx}] | M2_cos={f['M2_cos']:.3f} M2_off={f['M2_off_r']:.3f} sub50={f['top50_subspace_cos']:.3f}", flush=True)
        if best_g > best_score:
            best_score = best_g
            best_cfg = dict(name=gname, rK=best_rk, rX=best_rx, held_avg=round(best_g, 5))

    print(f"\n  LOCKED MULTI-STAGE NETWORK-ONLY FORMULA: {best_cfg}", flush=True)

    # Save best network-only master Gram for Phase 3!
    torch.save(dict(G_master=grams[best_cfg["name"]], cfg=best_cfg), os.path.join(OUT_DIR, "best_netonly_master_gram.pt"))

    # 3) Full 9-cut test scorecard + Out-of-Domain Real comparison!
    tr_labels = np.asarray(cache["train"]["labels"])
    te_labels = np.asarray(cache["test"]["labels"])
    tr_idx_A = np.where(tr_labels < 400)[0]
    tr_idx_B = np.where(tr_labels >= 400)[0]
    te_idx_A = np.where(te_labels < 400)[0]
    te_idx_B = np.where(te_labels >= 400)[0]
    G_real_A = CC.build_master_gram(st_real["a40"][tr_idx_A], st_real["s3"][tr_idx_A])
    G_real_B = CC.build_master_gram(st_real["a40"][tr_idx_B], st_real["s3"][tr_idx_B])

    print("\n=== Full 9-Cut Test Scorecard (n=1000, 0.00% kept drift) + Out-of-Domain Real Comparison ===", flush=True)
    all_cuts = ("n11", "n64", "n192", "w50p_40", "n384", "br_25pct", "br_50pct", "br_75pct", "br_100pct")
    G_best = grams[best_cfg["name"]]
    G_ms = grams["bn_noise_multiscale"]
    cut_results = {}

    for cn in all_cuts:
        D, K = cuts[cn]["D"], cuts[cn]["K"]
        cfg = CC.CutConfig(D=D, K=K, name=cn)
        Z = S4.delete_layer40(A, D)
        res_Z, kl_Z = ev_test.eval_model(Z, K=K)

        ts0 = time.time()
        bm_best, _ = CC.apply_cut_config(A, G_best, cfg, ridge_K=best_cfg["rK"], has_X=True, ridge_X=best_cfg["rX"])
        sw_sec = round(time.time() - ts0, 3)
        assert verify_deleted_zero(bm_best, D) == 0.0
        res_best, kl_best = ev_test.eval_model(bm_best, kl_Z=kl_Z, K=K)
        assert res_best["kept_l40_drift"] == 0.0

        bm_ms, _ = CC.apply_cut_config(A, G_ms, cfg, ridge_K=1e-3, has_X=True, ridge_X=5e-3)
        res_ms, kl_ms = ev_test.eval_model(bm_ms, kl_Z=kl_Z, K=K)

        bm_rj, _ = CC.apply_cut_config(A, G_real, cfg, ridge_K=1e-2, has_X=True, ridge_X=5e-2)
        res_rj, kl_rj = ev_test.eval_model(bm_rj, kl_Z=kl_Z, K=K)

        # Out-of-domain real-photo map score (evaluate A-map on B-test & B-map on A-test -> combined OOD KL!)
        bm_rA, _ = CC.apply_cut_config(A, G_real_A, cfg, ridge_K=1e-2, has_X=True, ridge_X=5e-2)
        bm_rB, _ = CC.apply_cut_config(A, G_real_B, cfg, ridge_K=1e-2, has_X=True, ridge_X=5e-2)
        _, kl_rA = ev_test.eval_model(bm_rA, kl_Z=kl_Z, K=K)
        _, kl_rB = ev_test.eval_model(bm_rB, kl_Z=kl_Z, K=K)
        kl_ood = np.empty_like(kl_Z)
        kl_ood[te_idx_A] = kl_rB[te_idx_A]  # Objects map tested on unseen Animals
        kl_ood[te_idx_B] = kl_rA[te_idx_B]  # Animals map tested on unseen Objects
        rec_ood = round(float(1.0 - kl_ood.mean() / max(kl_Z.mean(), 1e-12)), 5)

        cut_results[cn] = dict(
            n_deleted=len(D),
            s15_ms_joint=res_ms,
            new_multistage_netonly=res_best,
            real_joint_ood=rec_ood,
            real_joint_indomain=res_rj,
            switch_sec=sw_sec,
            gain_vs_s15_pts=round((res_best["rec_all"] - res_ms["rec_all"]) * 100.0, 2),
            gap_to_ood_real_pts=round((rec_ood - res_best["rec_all"]) * 100.0, 2),
            gap_to_indomain_real_pts=round((res_rj["rec_all"] - res_best["rec_all"]) * 100.0, 2),
            boot_new_vs_s15=S4.paired_boot_diff(kl_best, kl_ms, kl_Z),
            boot_ood_vs_new=S4.paired_boot_diff(kl_ood, kl_best, kl_Z),
        )
        print(
            f"  {cn:<9} s15={res_ms['rec_all']*100:5.2f}% | NEW={res_best['rec_all']*100:5.2f}% ({sw_sec:.2f}s, {cut_results[cn]['gain_vs_s15_pts']:+.2f}pts) "
            f"| Real_OOD={rec_ood*100:5.2f}% (gap={cut_results[cn]['gap_to_ood_real_pts']:+.2f}pts) "
            f"| Real_InDom={res_rj['rec_all']*100:5.2f}%",
            flush=True,
        )

    out = dict(
        fidelities=fidelities,
        held_scores=held_scores,
        locked_config=best_cfg,
        cuts=cut_results,
        elapsed_sec=round(time.time() - t0, 1),
    )
    out_path = os.path.join(OUT_DIR, "exp2b_multistage_netonly.json")
    json.dump(out, open(out_path, "w"), indent=1)
    print(f"\nSaved {out_path} in {out['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()

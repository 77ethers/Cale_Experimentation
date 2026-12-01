"""Experiment 1 (Session 10): Analytic Stage-4 coarse-write calculations, kept-neuron interference &
orthogonality audit, kept-sibling subtraction + volume hedging, and non-downsample identity-skip check.

ZERO ImageNet photos used to build any calculation (weights + generic input r18_self only).
Precomputes frozen block-0 output once per cut for fast skip evaluation (~4x faster on CPU).
Outputs: research/clean/neurons/out/s10/exp1_calc.json
"""
import copy
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s4_common as S4  # noqa: E402

torch.set_grad_enabled(False)
rng = np.random.default_rng(10)


@torch.no_grad()
def gen_stage40_stats(A, s3_gen):
    """Extract Stage-3 stride-2 downsampled activations and layer4.0 inner activations on generic input."""
    b0 = A.layer4[0]
    x = s3_gen.float()
    x_down = x[:, :, ::2, ::2].permute(0, 2, 3, 1).reshape(-1, 256)
    a40 = F.relu(b0.bn1(b0.conv1(x))).permute(0, 2, 3, 1).reshape(-1, 512)
    return x_down.double().numpy(), a40.double().numpy()


@torch.no_grad()
def photo_masks_for_cut(A, s3_split, D, K):
    """Activation-based photo masks (NO class labels): D-active (top 25%), D-quiet (bottom 25%),
    s3:69-strong (top 15%), and K-dominant (high K firing, low D firing)."""
    b0 = A.layer4[0]
    d_e, k_e, p69 = [], [], []
    for i in range(0, len(s3_split), 256):
        xb = s3_split[i:i + 256].float()
        a = F.relu(b0.bn1(b0.conv1(xb)))
        d_e.append(a[:, D].mean((1, 2, 3)).numpy())
        k_e.append(a[:, K].mean((1, 2, 3)).numpy())
        p69.append(xb[:, 69].amax((1, 2)).numpy())
    d_e = np.concatenate(d_e)
    k_e = np.concatenate(k_e)
    p69 = np.concatenate(p69)
    return dict(
        D_active=np.where(d_e >= np.percentile(d_e, 75))[0],
        D_quiet=np.where(d_e <= np.percentile(d_e, 25))[0],
        s3_69_strong=np.where(p69 >= np.percentile(p69, 85))[0],
        K_dom=np.where((k_e >= np.median(k_e)) & (d_e <= np.median(d_e)))[0],
    )


@torch.no_grad()
def precompute_b0(Z, s3_split, bs=256):
    b0 = Z.layer4[0].eval()
    base_list, s3d_list = [], []
    for i in range(0, len(s3_split), bs):
        xb = s3_split[i:i + bs].float()
        r = b0.bn2(b0.conv2(F.relu(b0.bn1(b0.conv1(xb)))))
        sk = b0.downsample(xb)
        base_list.append((r + sk).half())
        s3d_list.append(xb[:, :, ::2, ::2].half())
    return torch.cat(base_list), torch.cat(s3d_list)


@torch.no_grad()
def eval_skip_fast(A, pre_b0, dSKIP, split_dict, kl_Z=None, masks=None, bs=256):
    """Exact Stage-4 evaluation from precomputed frozen block-0 output + skip delta dSKIP (256, 512)."""
    base, s3d = pre_b0
    b1, pool, fc = A.layer4[1], A.avgpool, A.fc
    dsk_t = torch.as_tensor(dSKIP, dtype=torch.float32)
    zs = []
    for i in range(0, len(base), bs):
        delta = torch.einsum("bphw,po->bohw", s3d[i:i + bs].float(), dsk_t)
        h1 = F.relu(base[i:i + bs].float() + delta)
        zs.append(fc(torch.flatten(pool(b1(h1)), 1)).float())
    z = torch.cat(zs)
    zA = split_dict["zA"]
    kl = S4.kl_rows(zA, z).numpy().astype(np.float64)
    lab = split_dict["labels"]
    pred = z.argmax(1).numpy()
    predA = zA.argmax(1).numpy()
    res = dict(kl=float(kl.mean()), top1=float((pred == lab).mean()), agree=float((pred == predA).mean()))
    if kl_Z is not None:
        res["rec_all"] = float(1.0 - kl.mean() / max(kl_Z.mean(), 1e-12))
    if masks:
        for k, idx in masks.items():
            idx = np.asarray(idx)
            res[f"kl_{k}"] = float(kl[idx].mean())
            if kl_Z is not None:
                res[f"rec_{k}"] = float(1.0 - kl[idx].mean() / max(kl_Z[idx].mean(), 1e-12))
    return res, kl


def main():
    A = S4.load_A()
    W = S4.extract_stage4_weights(A)
    cache = S4.load_or_build_cache()
    cuts = S4.get_cuts()

    # ---- Sanity checks before any result ----
    m_id = S4.delete_layer40(A, [])
    res_id, kl_id = S4.eval_stage4(m_id, cache["test"])
    assert kl_id.max() < 1e-4, f"Identity check failed: max KL = {kl_id.max()}"

    test_delta = rng.normal(0, 0.05, size=(256, 512)).astype(np.float32)
    m_rt = S4.add_skip_delta(copy.deepcopy(A), test_delta)
    W_rt = S4.extract_stage4_weights(m_rt)
    rt_err = float(np.abs((W_rt["SKIP"] - W["SKIP"]) - test_delta).max())
    assert rt_err < 1e-5, f"Skip round-trip failed: {rt_err}"

    # Verify fast precomputed skip eval equals full eval_stage4
    pre_chk = precompute_b0(A, cache["test"]["s3"][:100])
    _, kl_fast = eval_skip_fast(A, pre_chk, test_delta,
                                dict(zA=cache["test"]["zA"][:100], labels=cache["test"]["labels"][:100]))
    _, kl_full = S4.eval_stage4(m_rt, dict(s3=cache["test"]["s3"][:100], zA=cache["test"]["zA"][:100],
                                           labels=cache["test"]["labels"][:100]))
    fast_err = float(np.abs(kl_fast - kl_full).max())
    assert fast_err < 1e-3, f"Fast eval mismatch: {fast_err}"

    # Generic input stats (ZERO real ImageNet photos)
    X_gen, A40_gen = gen_stage40_stats(A, cache["gen"]["s3"])
    s3_std = X_gen.std(0) + 1e-8
    x2_mean = (X_gen ** 2).mean(0) + 1e-8

    R40_pos = np.maximum(W["R40_sum"], 0.0)
    R40_ctr_pos = np.maximum(W["R40_ctr"], 0.0)
    main_parent = np.argmax(R40_pos * s3_std[None, :], axis=1)

    out = {
        "checks": {
            "identity_max_kl": round(float(kl_id.max()), 8),
            "identity_top1": round(res_id["top1"], 4),
            "skip_roundtrip_max_err": round(rt_err, 8),
            "fast_eval_max_kl_diff": round(fast_err, 6),
        },
        "cuts_layer40": {},
        "identity_skip_layer41": {},
    }

    XX_gen = X_gen.T @ X_gen / len(X_gen)
    XA_gen = X_gen.T @ A40_gen / len(X_gen)
    tr_XX = float(np.trace(XX_gen)) / 256.0

    for cname in ("n11", "n64", "n192", "n384", "w50p_40"):
        c = cuts[cname]
        D, K = c["D"], c["K"]
        Z = S4.delete_layer40(A, D)
        masks_te = photo_masks_for_cut(A, cache["test"]["s3"], D, K)

        pre_te = precompute_b0(Z, cache["test"]["s3"])
        pre_he = precompute_b0(Z, cache["held"]["s3"])
        zeros_skip = np.zeros((256, 512), dtype=np.float64)
        res_Z_te, kl_Z_te = eval_skip_fast(A, pre_te, zeros_skip, cache["test"], masks=masks_te)

        # Build 1: Pure weights, single R1 main parent (g = 0.5 ReLU prior, zero data)
        dSKIP_wt_tree = np.zeros((256, 512), dtype=np.float64)
        for d in D:
            p = int(main_parent[d])
            dSKIP_wt_tree[p] += 0.5 * R40_pos[d, p] * W["W40_sum"][d]

        # Build 2: Pure weights, all positive Stage-3 parents (g = 0.5)
        dSKIP_wt_allpos = 0.5 * (R40_ctr_pos[D].T @ W["W40_sum"][D])

        # Build 3: Generic-input 1D slope, single R1 main parent (ZERO ImageNet photos)
        dSKIP_gen_tree = np.zeros((256, 512), dtype=np.float64)
        alpha_gen_tree = {}
        for d in D:
            p = int(main_parent[d])
            alpha = float(max(XA_gen[p, d] / x2_mean[p], 0.0))
            alpha_gen_tree[d] = (p, alpha)
            dSKIP_gen_tree[p] += alpha * W["W40_sum"][d]

        # Build 4: Generic-input single-parent s3:69 ONLY
        dSKIP_gen_s69 = np.zeros((256, 512), dtype=np.float64)
        for d in D:
            alpha = float(max(XA_gen[69, d] / x2_mean[69], 0.0))
            dSKIP_gen_s69[69] += alpha * W["W40_sum"][d]

        # Build 5: Generic-input ridge over ALL 256 Stage-3 parents
        beta_all_s3 = np.linalg.solve(XX_gen + 0.1 * tr_XX * np.eye(256), XA_gen[:, D])
        dSKIP_gen_allpos = beta_all_s3 @ W["W40_sum"][D]

        # Build 6: Kept-write orthogonalized versions
        Uk, _, _ = np.linalg.svd(W["W40_sum"][K].T, full_matrices=False)
        Uk_sub = Uk[:, :min(len(K), 256)]
        dSKIP_gen_tree_orthK = dSKIP_gen_tree - (dSKIP_gen_tree @ Uk_sub) @ Uk_sub.T
        dSKIP_gen_all_orthK = dSKIP_gen_allpos - (dSKIP_gen_allpos @ Uk_sub) @ Uk_sub.T

        # Build 7: Same-form random-child null
        dSKIP_rand = np.zeros((256, 512), dtype=np.float64)
        perm_pool = rng.choice(512, len(D), replace=False)
        for i_d, d in enumerate(D):
            p, alpha = alpha_gen_tree[d]
            dSKIP_rand[p] += alpha * W["W40_sum"][int(perm_pool[i_d])]

        # Build 8: Volume-hedged calc_gen_tree & calc_gen_allpos (1 scalar gamma picked on held)
        gammas = (0.1, 0.2, 0.35, 0.5, 0.7, 1.0)
        best_g_tree, best_kl_tree = 1.0, 1e9
        for g in gammas:
            r_h, _ = eval_skip_fast(A, pre_he, g * dSKIP_gen_tree, cache["held"])
            if r_h["kl"] < best_kl_tree:
                best_kl_tree, best_g_tree = r_h["kl"], g
        best_g_all, best_kl_all = 1.0, 1e9
        for g in gammas:
            r_h, _ = eval_skip_fast(A, pre_he, g * dSKIP_gen_allpos, cache["held"])
            if r_h["kl"] < best_kl_all:
                best_kl_all, best_g_all = r_h["kl"], g

        # Build 9: Shonu's Kept-Sibling Subtraction (parent skip + kept-sibling residual fold, generic input ONLY)
        A_K_gen = A40_gen[:, K]
        KK_gen = A_K_gen.T @ A_K_gen / len(A_K_gen)
        tr_KK = float(np.trace(KK_gen)) / max(len(K), 1)
        E_D_gen = A40_gen[:, D].copy()
        for idx_d, d in enumerate(D):
            p, alpha = alpha_gen_tree[d]
            E_D_gen[:, idx_d] -= alpha * X_gen[:, p]
        KE_gen = A_K_gen.T @ E_D_gen / len(A_K_gen)
        beta_subK = np.linalg.solve(KK_gen + 0.1 * tr_KK * np.eye(len(K)), KE_gen).T
        KA_gen = A_K_gen.T @ A40_gen[:, D] / len(A_K_gen)
        beta_Konly = np.linalg.solve(KK_gen + 0.1 * tr_KK * np.eye(len(K)), KA_gen).T

        def fold_K_writes(base_m, beta_dk):
            m = copy.deepcopy(base_m)
            W2a = A.layer4[0].conv2.weight.detach()
            add = torch.einsum("dk,odhw->okhw", torch.as_tensor(beta_dk, dtype=W2a.dtype), W2a[:, D])
            with torch.no_grad():
                m.layer4[0].conv2.weight[:, K] += add
            return m

        # Verify kept layer4.0 sibling activations are BIT-FOR-BIT unchanged under parent-skip calculation
        m_gt = S4.add_skip_delta(copy.deepcopy(Z), dSKIP_gen_tree)
        x_chk = cache["test"]["s3"][:100].float()
        aK_A = F.relu(A.layer4[0].bn1(A.layer4[0].conv1(x_chk)))[:, K]
        aK_gt = F.relu(m_gt.layer4[0].bn1(m_gt.layer4[0].conv1(x_chk)))[:, K]
        kept_l40_max_diff = float((aK_A - aK_gt).abs().max())
        assert kept_l40_max_diff == 0.0, f"Kept layer4.0 changed: {kept_l40_max_diff}"

        rows, kls = {}, {}
        rows["Z"] = {kk: round(vv, 5) for kk, vv in res_Z_te.items()}
        kls["Z"] = kl_Z_te

        skip_builds = {
            "calc_rand": dSKIP_rand,
            "calc_wt_tree": dSKIP_wt_tree,
            "calc_wt_allpos": dSKIP_wt_allpos,
            "calc_gen_s69": dSKIP_gen_s69,
            "calc_gen_tree": dSKIP_gen_tree,
            "calc_gen_tree_hedge": best_g_tree * dSKIP_gen_tree,
            "calc_gen_tree_orthK": dSKIP_gen_tree_orthK,
            "calc_gen_allpos": dSKIP_gen_allpos,
            "calc_gen_allpos_hedge": best_g_all * dSKIP_gen_allpos,
            "calc_gen_allpos_orthK": dSKIP_gen_all_orthK,
        }
        for bname, dsk in skip_builds.items():
            r, k = eval_skip_fast(A, pre_te, dsk, cache["test"], kl_Z=kl_Z_te, masks=masks_te)
            rows[bname] = {kk: round(vv, 5) for kk, vv in r.items()}
            kls[bname] = k

        full_builds = {
            "calc_gen_Konly": fold_K_writes(Z, beta_Konly),
            "calc_gen_tree_subK": fold_K_writes(m_gt, beta_subK),
        }
        if cname.startswith("n"):
            for tag in ("C", "W", "L", "R4"):
                p_ck = os.path.join(S4.CLEAN, f"onecoarse/results/oc_ladder/{cname}/{tag}.pt")
                if os.path.exists(p_ck):
                    ck = torch.load(p_ck, map_location="cpu", weights_only=False)
                    mt = S4.load_A()
                    mt.load_state_dict(ck["state"] if "state" in ck else ck)
                    full_builds[f"ladder_{tag}"] = mt

        for bname, bm in full_builds.items():
            r, k = S4.eval_stage4(bm, cache["test"], kl_Z=kl_Z_te, masks=masks_te)
            rows[bname] = {kk: round(vv, 5) for kk, vv in r.items()}
            kls[bname] = k

        neg_share_subK = float((beta_subK < 0).mean())
        neg_share_Konly = float((beta_Konly < 0).mean())
        boots = {
            "wt_tree_vs_rand_all": S4.paired_boot_diff(kls["calc_wt_tree"], kls["calc_rand"], kl_Z_te),
            "gen_tree_vs_rand_all": S4.paired_boot_diff(kls["calc_gen_tree"], kls["calc_rand"], kl_Z_te),
            "gen_tree_vs_rand_Dact": S4.paired_boot_diff(kls["calc_gen_tree"], kls["calc_rand"], kl_Z_te, masks_te["D_active"]),
            "gen_allpos_hedge_vs_rand_all": S4.paired_boot_diff(kls["calc_gen_allpos_hedge"], kls["calc_rand"], kl_Z_te),
            "orthK_vs_unproj_Dquiet": S4.paired_boot_diff(kls["calc_gen_tree_orthK"], kls["calc_gen_tree"], kl_Z_te, masks_te["D_quiet"]),
            "subK_vs_tree_all": S4.paired_boot_diff(kls["calc_gen_tree_subK"], kls["calc_gen_tree"], kl_Z_te),
            "subK_vs_Konly_all": S4.paired_boot_diff(kls["calc_gen_tree_subK"], kls["calc_gen_Konly"], kl_Z_te),
        }

        out["cuts_layer40"][cname] = {
            "n_deleted": len(D),
            "n_kept": len(K),
            "kept_l40_max_act_diff": kept_l40_max_diff,
            "best_hedge_gamma_tree": best_g_tree,
            "best_hedge_gamma_allpos": best_g_all,
            "neg_weight_share_subK": round(neg_share_subK, 4),
            "neg_weight_share_Konly": round(neg_share_Konly, 4),
            "builds": rows,
            "bootstrap": boots,
        }
        print(f"\n=== Cut {cname} (deleted={len(D)}, kept={len(K)}, kept_l40_diff={kept_l40_max_diff}) ===", flush=True)
        print(f"  hedge gamma: tree={best_g_tree}, allpos={best_g_all} | neg share subK={neg_share_subK:.3f} vs Konly={neg_share_Konly:.3f}", flush=True)
        for bname, r in rows.items():
            print(f"  {bname:<24} KL={r['kl']:.4f} rec={r.get('rec_all', 0):+.3f} "
                  f"(D_act={r.get('rec_D_active', 0):+.3f}, D_quiet={r.get('rec_D_quiet', 0):+.3f}, K_dom={r.get('rec_K_dom', 0):+.3f}) "
                  f"top1={r['top1']:.3f} agree={r['agree']:.3f}", flush=True)

    # =========================================================================
    # NON-DOWNSAMPLE IDENTITY-SKIP CHECK: layer4.0 -> layer4.1 (w50p_41)
    # =========================================================================
    c41 = cuts["w50p_41"]
    D41, K41 = c41["D"], c41["K"]
    Z41 = S4.delete_layer41(A, D41)
    res_Z41, kl_Z41 = S4.eval_stage4(Z41, cache["test"])

    b0A, b1A = A.layer4[0], A.layer4[1]
    xg = cache["gen"]["s3"].float()
    a40_g = F.relu(b0A.bn1(b0A.conv1(xg)))
    h1_g = F.relu(b0A.bn2(b0A.conv2(a40_g)) + b0A.downsample(xg))
    a41_g = F.relu(b1A.bn1(b1A.conv1(h1_g)))
    P_g = a40_g.permute(0, 2, 3, 1).reshape(-1, 512).double().numpy()
    C_g = a41_g.permute(0, 2, 3, 1).reshape(-1, 512).double().numpy()

    W40_pos = np.maximum(W["W40_sum"], 0.0)
    pos_link = W["R41_sum"] @ W40_pos.T
    par41 = np.argmax(pos_link, axis=1)

    p2_mean = (P_g ** 2).mean(0) + 1e-8
    PC_mean = (P_g.T @ C_g) / len(P_g)
    dW40_unproj = np.zeros((512, 512), dtype=np.float64)
    dW40_rand = np.zeros((512, 512), dtype=np.float64)
    perm41 = rng.choice(512, len(D41), replace=False)
    for idx_d, d in enumerate(D41):
        p = int(par41[d])
        alpha = float(max(PC_mean[p, d] / p2_mean[p], 0.0))
        dW40_unproj[p] += alpha * W["W41_sum"][d]
        dW40_rand[p] += alpha * W["W41_sum"][int(perm41[idx_d])]

    Rk = W["R41_sum"][K41]
    _, Sk_r, Vt_r = np.linalg.svd(Rk, full_matrices=False)
    V_r = Vt_r[Sk_r > 1e-6 * Sk_r[0]].T
    dW40_perp = dW40_unproj - (dW40_unproj @ V_r) @ V_r.T
    orth_err = float(np.abs(Rk @ dW40_perp.T).max())
    assert orth_err < 1e-5, f"Perp projection error: {orth_err}"
    V_r128 = Vt_r[:128].T
    dW40_perp128 = dW40_unproj - (dW40_unproj @ V_r128) @ V_r128.T

    def inject_l40_write(base_m, dW_parent_stream, scale=1.0):
        m = copy.deepcopy(base_m)
        s2, _ = S4.TB._bn_affine(m.layer4[0].bn2)
        d = torch.as_tensor(scale * dW_parent_stream, dtype=m.layer4[0].conv2.weight.dtype)
        add = (d.T / s2[:, None])[:, :, None, None].expand(-1, -1, 3, 3) / 9.0
        with torch.no_grad():
            m.layer4[0].conv2.weight += add
        return m

    xt = cache["test"]["s3"][:200].float()
    h1_A_t = A.layer4[0](xt)
    a41K_A = F.relu(A.layer4[1].bn1(A.layer4[1].conv1(h1_A_t)))[:, K41]

    id_builds = {}
    for name, dW_mat in (("unproj", dW40_unproj), ("perp_ker256", dW40_perp), ("perp_top128", dW40_perp128), ("rand", dW40_rand)):
        best_g, best_kl = 1.0, 1e9
        for g in (0.1, 0.25, 0.5, 1.0):
            mg = inject_l40_write(Z41, dW_mat, scale=g)
            rh, _ = S4.eval_stage4(mg, cache["held"])
            if rh["kl"] < best_kl:
                best_kl, best_g = rh["kl"], g
        for tag, sc in ((name, 1.0), (f"{name}_hedge", best_g)):
            mm = inject_l40_write(Z41, dW_mat, scale=sc)
            r, _ = S4.eval_stage4(mm, cache["test"], kl_Z=kl_Z41)
            h1_m = mm.layer4[0](xt)
            a41K_m = F.relu(mm.layer4[1].bn1(mm.layer4[1].conv1(h1_m)))[:, K41]
            sib_rms = float((a41K_m - a41K_A).pow(2).mean().sqrt())
            sib_rel = sib_rms / float(a41K_A.pow(2).mean().sqrt())
            id_builds[tag] = dict(
                scale=sc,
                kl=round(r["kl"], 5),
                rec_all=round(r["rec_all"], 4),
                top1=round(r["top1"], 4),
                agree=round(r["agree"], 4),
                kept_l41_rel_drift=round(sib_rel, 4),
            )

    out["identity_skip_layer41"] = {
        "n_deleted": len(D41),
        "n_kept": len(K41),
        "Z_kl": round(res_Z41["kl"], 5),
        "Z_top1": round(res_Z41["top1"], 4),
        "perp_orth_max_err": round(orth_err, 8),
        "energy_retained_ker256": round(float(np.linalg.norm(dW40_perp) ** 2 / max(np.linalg.norm(dW40_unproj) ** 2, 1e-12)), 4),
        "builds": id_builds,
    }

    print(f"\n=== Identity-skip check (layer4.0 -> layer4.1, 50% deleted, NO downsample) ===", flush=True)
    print(f"  Z41 KL={res_Z41['kl']:.4f} top1={res_Z41['top1']:.3f} | ker256 orth_err={orth_err:.2e} energy_kept={out['identity_skip_layer41']['energy_retained_ker256']:.3f}", flush=True)
    for tag, r in id_builds.items():
        print(f"  {tag:<20} scale={r['scale']:<4} KL={r['kl']:.4f} rec={r['rec_all']:+.3f} top1={r['top1']:.3f} kept_l41_drift={r['kept_l41_rel_drift']:.4f}", flush=True)

    json.dump(out, open(os.path.join(S4.OUT, "exp1_calc.json"), "w"), indent=1)
    print(f"\nSaved {os.path.join(S4.OUT, 'exp1_calc.json')}", flush=True)


if __name__ == "__main__":
    main()

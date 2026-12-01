"""Experiment 2 (Session 10): Training on top of the Stage-4 analytic calculation.
Tests whether training's edge over calculation comes mainly from tilting the scalar child shares
alpha_{p,d} inside span(u_D) toward the training distribution's child frequencies.

Precomputes frozen layer4.0 residual stream r_Z and original skip sk_A once per cut for ~3x faster CPU training.
Cuts tested: n192, n384 (oc_ladder) and w50p_40 (general 50% layer4.0 cut).
Outputs: research/clean/neurons/out/s10/exp2_tilting.json
"""
import copy
import json
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s4_common as S4  # noqa: E402
from exp1_calc_and_interference import gen_stage40_stats, photo_masks_for_cut  # noqa: E402

torch.set_grad_enabled(True)
DEV = S4.DEV
rng = np.random.default_rng(102)


def project_shares(dSKIP, parents_of_D, W40_sum):
    """For each parent p that lost children D(p), recover effective scalar shares alpha_{p,d}
    by least-squares projection of dSKIP[p] onto {W40_sum[d] : d in D(p)}."""
    by_p = {}
    for d, p in parents_of_D.items():
        by_p.setdefault(p, []).append(d)
    shares = {}
    for p, ds in by_p.items():
        U = W40_sum[ds].T  # (512, k)
        b, *_ = np.linalg.lstsq(U, dSKIP[p], rcond=None)
        for d, val in zip(ds, b):
            shares[d] = float(val)
    return shares


def span_decomposition(dSKIP, D, K, W40_sum):
    """Split Frobenius energy of dSKIP across active rows into: span(u_D), span(u_K) outside D, and outside."""
    rows = np.where(np.linalg.norm(dSKIP, axis=1) > 1e-8)[0]
    M = dSKIP[rows]
    tot = float(np.sum(M ** 2))
    if tot < 1e-12:
        return dict(in_D=0.0, in_K_only=0.0, outside=0.0, floor_D=0.0, floor_K=0.0)
    Ud, Sd, _ = np.linalg.svd(W40_sum[D].T, full_matrices=False)
    Ud = Ud[:, Sd > 1e-6 * Sd[0]]
    M_D = (M @ Ud) @ Ud.T
    e_D = float(np.sum(M_D ** 2))

    Wk_orth = W40_sum[K] - (W40_sum[K] @ Ud) @ Ud.T
    Uk, Sk, _ = np.linalg.svd(Wk_orth.T, full_matrices=False)
    Uk = Uk[:, Sk > 1e-6 * max(Sk[0], 1e-12)] if len(Sk) else np.zeros((512, 0))
    M_rem = M - M_D
    M_K = (M_rem @ Uk) @ Uk.T if Uk.shape[1] > 0 else np.zeros_like(M_rem)
    e_K = float(np.sum(M_K ** 2))
    e_out = max(0.0, tot - e_D - e_K)
    return dict(
        in_D=round(e_D / tot, 4),
        in_K_only=round(e_K / tot, 4),
        outside=round(e_out / tot, 4),
        floor_D=round(Ud.shape[1] / 512.0, 4),
        floor_K=round(Uk.shape[1] / 512.0, 4),
    )


@torch.no_grad()
def precompute_frozen_b0(Z_base, s3_split, bs=256):
    """Precompute r_Z + sk_A (base pre-ReLU s4b0 stream) and stride-2 downsampled s3 (N, 256, 7, 7)."""
    b0 = Z_base.layer4[0].to(DEV).eval()
    base_list, s3d_list = [], []
    for i in range(0, len(s3_split), bs):
        xb = s3_split[i:i + bs].to(DEV).float()
        r = b0.bn2(b0.conv2(F.relu(b0.bn1(b0.conv1(xb)))))
        sk = b0.downsample(xb)
        base_list.append((r + sk).half().cpu())
        s3d_list.append(xb[:, :, ::2, ::2].half().cpu())
    return torch.cat(base_list), torch.cat(s3d_list)


def train_fast_skip_or_shares(Z_base, pre_tr, zA_tr, pre_he, zA_he, D, main_parent, alpha_init, W40_sum,
                              mode="shares", start="calc", steps=150, bs=64, lr=3e-2, seed=0):
    """Fast exact Stage-4 skip training using precomputed frozen block-0 output."""
    m = copy.deepcopy(Z_base).to(DEV).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    b1, pool, fc = m.layer4[1], m.avgpool, m.fc

    p_idx_np = np.array([int(main_parent[d]) for d in D], dtype=np.int64)
    active_parents = sorted(set(p_idx_np.tolist()))
    p_idx = torch.as_tensor(p_idx_np, dtype=torch.long, device=DEV)
    ap_t = torch.as_tensor(active_parents, dtype=torch.long, device=DEV)
    U_D = torch.as_tensor(W40_sum[D], dtype=torch.float32, device=DEV)

    alpha_calc = torch.tensor([alpha_init[d] for d in D], dtype=torch.float32, device=DEV)
    dsk_calc = torch.zeros(256, 512, dtype=torch.float32, device=DEV)
    dsk_calc.index_add_(0, p_idx, alpha_calc[:, None] * U_D)

    if mode == "shares":
        param = (alpha_calc.clone() if start == "calc" else torch.zeros_like(alpha_calc)).requires_grad_(True)
    else:
        init_d = dsk_calc[active_parents].clone() if start == "calc" else torch.zeros(len(active_parents), 512, device=DEV)
        param = init_d.requires_grad_(True)

    opt = torch.optim.AdamW([param], lr=lr, weight_decay=0.0)
    g = torch.Generator().manual_seed(seed)
    base_tr, s3d_tr = pre_tr
    base_he, s3d_he = pre_he

    def cur_dskip():
        if mode == "shares":
            dsk = torch.zeros(256, 512, dtype=torch.float32, device=DEV)
            dsk.index_add_(0, p_idx, param[:, None] * U_D)
            return dsk
        dsk = torch.zeros(256, 512, dtype=torch.float32, device=DEV)
        dsk[ap_t] = param
        return dsk

    def fwd(base_b, s3d_b, dsk):
        # s3d_b: (B, 256, 7, 7), dsk: (256, 512) -> delta: (B, 512, 7, 7)
        delta = torch.einsum("bphw,po->bohw", s3d_b, dsk)
        h1 = F.relu(base_b + delta)
        h2 = b1(h1)
        return fc(torch.flatten(pool(h2), 1))

    @torch.no_grad()
    def eval_held():
        dsk = cur_dskip()
        n_h = min(500, len(base_he))
        zs = [fwd(base_he[i:i + 250].to(DEV).float(), s3d_he[i:i + 250].to(DEV).float(), dsk).cpu()
              for i in range(0, n_h, 250)]
        return float(S4.kl_rows(zA_he[:n_h], torch.cat(zs)).mean())

    best_hk = eval_held()
    best_p = param.detach().clone()
    best_step = 0
    for step in range(1, steps + 1):
        f_lr = 0.5 * (1.0 + math.cos(math.pi * (step - 1) / steps))
        opt.param_groups[0]["lr"] = lr * f_lr
        idx = torch.randint(0, len(base_tr), (bs,), generator=g)
        dsk = cur_dskip()
        zm = fwd(base_tr[idx].to(DEV).float(), s3d_tr[idx].to(DEV).float(), dsk)
        loss = S4.kl_rows(zA_tr[idx].to(DEV).float(), zm).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step == steps // 2 or step == steps:
            hk = eval_held()
            if hk < best_hk:
                best_hk = hk
                best_p = param.detach().clone()
                best_step = step

    with torch.no_grad():
        if mode == "shares":
            dsk = torch.zeros(256, 512, dtype=torch.float32, device=DEV)
            dsk.index_add_(0, p_idx, best_p[:, None] * U_D)
            alpha_dict = {d: float(v) for d, v in zip(D, best_p.cpu().numpy())}
        else:
            dsk = torch.zeros(256, 512, dtype=torch.float32, device=DEV)
            dsk[ap_t] = best_p
            alpha_dict = None
    dsk_np = dsk.cpu().numpy()
    m_out = S4.add_skip_delta(copy.deepcopy(Z_base), dsk_np)
    return m_out, dsk_np, alpha_dict, dict(best_held_kl=round(best_hk, 5), best_step=best_step)


@torch.no_grad()
def child_train_importance(A, s3_tr, W40_sum):
    b0 = A.layer4[0]
    e2 = np.zeros(512, dtype=np.float64)
    cnt = 0
    for i in range(0, len(s3_tr), 256):
        xb = s3_tr[i:i + 256].float()
        a = F.relu(b0.bn1(b0.conv1(xb))).double()
        e2 += a.pow(2).sum((0, 2, 3)).numpy()
        cnt += a.shape[0] * 49
    e2 /= cnt
    wnorm2 = np.sum(W40_sum ** 2, axis=1)
    return e2 * wnorm2, e2


def perm_spearman(x, y, groups, n_perm=2000):
    rho = float(spearmanr(x, y)[0])
    null = np.empty(n_perm)
    uniq = np.unique(groups)
    for t in range(n_perm):
        xp = x.copy()
        for g in uniq:
            m = groups == g
            if m.sum() > 1:
                xp[m] = rng.permutation(xp[m])
        null[t] = float(spearmanr(xp, y)[0])
    pct = float((null < rho).mean())
    lo, hi = np.percentile(null, [2.5, 97.5])
    return dict(rho=round(rho, 4), pct=round(pct, 4), null_95=[round(float(lo), 4), round(float(hi), 4)])


def main():
    A = S4.load_A()
    W = S4.extract_stage4_weights(A)
    cache = S4.load_or_build_cache()
    cuts = S4.get_cuts()

    X_gen, A40_gen = gen_stage40_stats(A, cache["gen"]["s3"])
    s3_std = X_gen.std(0) + 1e-8
    x2_mean = (X_gen ** 2).mean(0) + 1e-8
    XA_gen = X_gen.T @ A40_gen / len(X_gen)
    R40_pos = np.maximum(W["R40_sum"], 0.0)
    main_parent = np.argmax(R40_pos * s3_std[None, :], axis=1)

    imp_tr, e2_tr = child_train_importance(A, cache["train"]["s3"], W["W40_sum"])
    e2_gen = (A40_gen ** 2).mean(0) + 1e-12
    ratio_tr_gen = e2_tr / e2_gen

    # ---- Planted check for share projection ----
    D_chk = cuts["n192"]["D"]
    par_map_chk = {d: int(main_parent[d]) for d in D_chk}
    by_p = {}
    for d, p in par_map_chk.items():
        by_p.setdefault(p, []).append(d)
    p_plant = max(by_p, key=lambda p: len(by_p[p]))
    d_plant = by_p[p_plant][0]
    dsk_pl = np.zeros((256, 512), dtype=np.float64)
    for d in D_chk:
        dsk_pl[par_map_chk[d]] += 0.1 * W["W40_sum"][d]
    dsk_pl[p_plant] += 0.5 * W["W40_sum"][d_plant]
    rec_sh = project_shares(dsk_pl, par_map_chk, W["W40_sum"])
    vals_p = sorted([(rec_sh[d], d) for d in by_p[p_plant]], reverse=True)
    plant_rank = [d for _, d in vals_p].index(d_plant) + 1
    assert plant_rank == 1, f"Planted share recovery failed: rank {plant_rank}"

    out = {
        "planted_check": {
            "parent": int(p_plant),
            "n_children_in_parent": len(by_p[p_plant]),
            "target_child": int(d_plant),
            "recovered_rank": plant_rank,
            "recovered_share": round(rec_sh[d_plant], 4),
        },
        "cuts": {},
    }

    for cname in ("n192", "n384", "w50p_40"):
        c = cuts[cname]
        D, K = c["D"], c["K"]
        Z = S4.delete_layer40(A, D)
        masks_te = photo_masks_for_cut(A, cache["test"]["s3"], D, K)
        res_Z, kl_Z = S4.eval_stage4(Z, cache["test"], masks=masks_te)

        # Precompute frozen block-0 base stream once for this cut!
        pre_tr = precompute_frozen_b0(Z, cache["train"]["s3"])
        pre_he = precompute_frozen_b0(Z, cache["held"]["s3"])

        par_map = {d: int(main_parent[d]) for d in D}
        active_parents = sorted(set(par_map.values()))
        alpha_gen = {}
        dSKIP_calc = np.zeros((256, 512), dtype=np.float64)
        for d in D:
            p = par_map[d]
            a = float(max(XA_gen[p, d] / x2_mean[p], 0.0))
            alpha_gen[d] = a
            dSKIP_calc[p] += a * W["W40_sum"][d]
        m_calc = S4.add_skip_delta(copy.deepcopy(Z), dSKIP_calc)
        res_calc, kl_calc = S4.eval_stage4(m_calc, cache["test"], kl_Z=kl_Z, masks=masks_te)

        # 1) train_shares (ONLY scalar alpha_d inside span(u_D), starting from calc)
        m_shares, dsk_shares, alpha_tr, info_shares = train_fast_skip_or_shares(
            Z, pre_tr, cache["train"]["zA"], pre_he, cache["held"]["zA"],
            D, main_parent, alpha_gen, W["W40_sum"], mode="shares", start="calc", steps=80, bs=32, lr=4e-2,
        )
        info_shares["lr"] = 4e-2

        # 2) train_skip_free (full 512-dim active skip columns, starting from calc)
        m_free, dsk_free, _, info_free = train_fast_skip_or_shares(
            Z, pre_tr, cache["train"]["zA"], pre_he, cache["held"]["zA"],
            D, main_parent, alpha_gen, W["W40_sum"], mode="free", start="calc", steps=80, bs=32, lr=5e-3,
        )
        info_free["lr"] = 5e-3

        # 3) train_skip_fromZ (same as free, starting from Z = no calculation)
        m_fromZ, dsk_fromZ, _, info_fromZ = train_fast_skip_or_shares(
            Z, pre_tr, cache["train"]["zA"], pre_he, cache["held"]["zA"],
            D, main_parent, alpha_gen, W["W40_sum"], mode="free", start="Z", steps=80, bs=32, lr=5e-3,
        )
        info_fromZ["lr"] = 5e-3

        # Evaluate all on test
        evals = {"Z": res_Z, "calc_gen_tree": res_calc}
        kls = {"Z": kl_Z, "calc_gen_tree": kl_calc}
        for tag, bm in (("train_shares", m_shares), ("train_skip_free", m_free), ("train_skip_fromZ", m_fromZ)):
            r, k = S4.eval_stage4(bm, cache["test"], kl_Z=kl_Z, masks=masks_te)
            evals[tag] = {kk: round(vv, 5) for kk, vv in r.items()}
            kls[tag] = k

        gap_free = kl_calc.mean() - kls["train_skip_free"].mean()
        gap_shares = kl_calc.mean() - kls["train_shares"].mean()
        share_of_edge = float(gap_shares / gap_free) if abs(gap_free) > 1e-8 else 0.0

        span_free = span_decomposition(dsk_free, D, K, W["W40_sum"])
        span_delta = span_decomposition(dsk_free - dSKIP_calc, D, K, W["W40_sum"])
        cos_fromZ_vs_calc = float(
            np.sum(dsk_fromZ * dSKIP_calc)
            / max(np.linalg.norm(dsk_fromZ) * np.linalg.norm(dSKIP_calc), 1e-12)
        )
        cos_free_vs_calc = float(
            np.sum(dsk_free * dSKIP_calc)
            / max(np.linalg.norm(dsk_free) * np.linalg.norm(dSKIP_calc), 1e-12)
        )

        proj_free = project_shares(dsk_free, par_map, W["W40_sum"])
        arr_gen = np.array([alpha_gen[d] for d in D])
        arr_sh = np.array([alpha_tr[d] for d in D])
        arr_fr = np.array([proj_free[d] for d in D])
        arr_imp = np.array([imp_tr[d] for d in D])
        arr_e2 = np.array([e2_tr[d] for d in D])
        arr_rat = np.array([ratio_tr_gen[d] for d in D])
        arr_grp = np.array([par_map[d] for d in D])

        tilt_corrs = {
            "shares_delta_vs_train_e2": perm_spearman(arr_sh - arr_gen, arr_e2, arr_grp),
            "shares_delta_vs_train_imp": perm_spearman(arr_sh - arr_gen, arr_imp, arr_grp),
            "shares_val_vs_train_e2": perm_spearman(arr_sh, arr_e2, arr_grp),
            "shares_ratio_vs_tr_gen_ratio": perm_spearman(arr_sh / np.maximum(arr_gen, 1e-4), arr_rat, arr_grp),
            "free_proj_delta_vs_train_e2": perm_spearman(arr_fr - arr_gen, arr_e2, arr_grp),
            "free_proj_val_vs_train_e2": perm_spearman(arr_fr, arr_e2, arr_grp),
        }

        out["cuts"][cname] = {
            "n_deleted": len(D),
            "n_active_parents": len(active_parents),
            "builds": evals,
            "train_info": dict(shares=info_shares, free=info_free, fromZ=info_fromZ),
            "share_of_skip_edge_from_tilting_only": round(share_of_edge, 4),
            "cos_fromZ_vs_calc": round(cos_fromZ_vs_calc, 4),
            "cos_free_vs_calc": round(cos_free_vs_calc, 4),
            "span_free_total": span_free,
            "span_free_minus_calc": span_delta,
            "tilt_correlations": tilt_corrs,
            "alpha_summary": {
                "gen_mean": round(float(arr_gen.mean()), 4),
                "trained_shares_mean": round(float(arr_sh.mean()), 4),
                "trained_shares_std": round(float(arr_sh.std()), 4),
                "corr_gen_vs_trained": round(float(spearmanr(arr_gen, arr_sh)[0]), 4),
            },
        }
        print(f"\n=== Exp 2 Tilting: {cname} (|D|={len(D)}, active_parents={len(active_parents)}) ===", flush=True)
        for tag, r in evals.items():
            print(f"  {tag:<20} KL={r['kl']:.4f} rec={r.get('rec_all', 0):+.3f} top1={r['top1']:.3f}", flush=True)
        print(f"  Scalar child-share tilting captures {share_of_edge*100:.1f}% of unconstrained skip gain over calc!", flush=True)
        print(f"  cos(fromZ, calc)={cos_fromZ_vs_calc:+.3f}, cos(free, calc)={cos_free_vs_calc:+.3f}", flush=True)
        print(f"  span(free): in_D={span_free['in_D']:.3f} (floor {span_free['floor_D']:.3f}), in_K={span_free['in_K_only']:.3f}", flush=True)
        print(f"  tilt Spearman vs train e2: delta={tilt_corrs['shares_delta_vs_train_e2']['rho']:+.3f} (pct {tilt_corrs['shares_delta_vs_train_e2']['pct']:.3f}), "
              f"val={tilt_corrs['shares_val_vs_train_e2']['rho']:+.3f} (pct {tilt_corrs['shares_val_vs_train_e2']['pct']:.3f})", flush=True)

    json.dump(out, open(os.path.join(S4.OUT, "exp2_tilting.json"), "w"), indent=1)
    print(f"\nSaved {os.path.join(S4.OUT, 'exp2_tilting.json')}", flush=True)


if __name__ == "__main__":
    main()

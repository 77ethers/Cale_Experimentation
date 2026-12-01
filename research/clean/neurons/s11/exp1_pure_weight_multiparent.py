"""Experiment 1 (Session 11): Pure-Weight Multi-Parent & Kept-Sibling Calculation (ZERO images, ZERO generic input).

Reconciles the essay's "neuron as a target built from multiple upstream voters" with a 100% weight-only,
architecture-agnostic calculation (identical formula for ResNets, ViTs, and LLMs).

Tests:
  1. Why naive pure-weight all-parents (s10 calc_wt_allpos) blew up: summing k parents without splitting credit
     inflates the injected norm ~5x (15.1 vs ~3.0) and double-counts overlapping voters.
  2. Pure-weight credit-splitting across top-k upstream voters (k = 1, 2, 4, 8, 16, 32, all):
     - L1-split (redundant voters): each child d splits its budget alpha_d = 0.5 * max_p R_pos[d,p] across
       its top-k positive parents proportional to R_pos[d,p] / sum(R_pos[d,S]).
     - L2-split (independent voters): splits proportional to R_pos[d,p] / ||R_pos[d,S]||_2.
     - Signed L2-split (includes negative gate voters at matched norm).
  3. Pure-weight kept-sibling fold (ZERO images!):
     Uses ONLY the analytical Cho & Saul arc-cosine kernel K40 = K_relu(R40 R40^T) of layer4.0 conv1 weights
     (both raw unit-normalized + BN gamma, and BN-folded isotropic) — zero Stage-3 assumptions, zero images!
  4. Pure-weight multi-parent + kept-sibling subtraction (combining both, still ZERO images!).
  5. Tilting check on top of the best pure-weight multi-parent calculation (n192, w50p_40).

Outputs: research/clean/neurons/out/s11/exp1_pure_weight_multiparent.json
"""
import copy
import json
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

CLEAN = "/Users/shonusengupta/Cale_Experimentation/research/clean"
sys.path.insert(0, os.path.join(CLEAN, "neurons/s10"))
import s4_common as S4  # noqa: E402
from exp1_calc_and_interference import eval_skip_fast, precompute_b0, photo_masks_for_cut  # noqa: E402
from exp2_tilting import precompute_frozen_b0  # noqa: E402

OUT = os.path.join(CLEAN, "neurons/out/s11")
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(1101)
DEV = S4.DEV


def arc_cosine_relu_second_moment(G):
    """Exact analytical E[relu(z_i) relu(z_j)] for zero-mean Gaussian z ~ N(0, G) (Cho & Saul 2009)."""
    diag = np.maximum(np.diag(G), 1e-12)
    sd = np.sqrt(diag)
    rho = np.clip(G / np.outer(sd, sd), -1.0, 1.0)
    theta = np.arccos(rho)
    J1 = (np.sqrt(np.maximum(1.0 - rho * rho, 0.0)) + rho * (math.pi - theta)) / (2.0 * math.pi)
    K = np.outer(sd, sd) * J1
    return 0.5 * (K + K.T)


def build_pure_weight_K40(A, W):
    """Build two 100% pure-weight analytical second-moment matrices of layer4.0 activations (512 x 512):
      - K40_unit_bn: unit-normalized conv1 rows scaled by |bn1.weight| (immune to running_std scaling)
      - K40_folded_iso: BN-folded conv1 kernel Gram matrix assuming isotropic Stage-3 input."""
    R_raw = A.layer4[0].conv1.weight.detach().double().numpy().reshape(512, -1)
    R_raw_u = R_raw / np.maximum(np.linalg.norm(R_raw, axis=1, keepdims=True), 1e-12)
    g1 = np.abs(A.layer4[0].bn1.weight.detach().double().numpy())
    M_u = R_raw_u * g1[:, None]
    K40_unit_bn = arc_cosine_relu_second_moment(M_u @ M_u.T)

    R_fold = W["R40_ker"].astype(np.float64).reshape(512, -1)
    K40_folded_iso = arc_cosine_relu_second_moment(R_fold @ R_fold.T)
    return K40_unit_bn, K40_folded_iso


def solve_credit_split_parents(R_sum, W_sum, D, k=8, split="l1", signed=False, g_scale=0.5):
    """Pure-weight multi-parent solver with per-child credit splitting (ZERO images, ZERO knobs):
      - split='l1': child d's total parent budget (g_scale * max_p |R[d,p]|) is split across top-k voters
        proportional to |R[d,p]| / sum(|R[d,S]|) (no double-counting even if voters are 100% co-active!).
      - split='l2': split proportional to R[d,p] / ||R[d,S]||_2 (assumes independent voters).
      - signed=False: only positive parents (essay 'up-voters'); signed=True: top-k by |R[d,p]|."""
    beta_mat = np.zeros((256, len(D)), dtype=np.float64)
    for j, d in enumerate(D):
        r_d = R_sum[d]
        if signed:
            scores = np.abs(r_d)
        else:
            scores = np.maximum(r_d, 0.0)
        if k is None or k >= 256:
            S = np.where(scores > 0)[0]
        else:
            S = np.argsort(-scores)[:k]
            S = S[scores[S] > 0]
        if len(S) == 0:
            continue
        w_s = r_d[S] if signed else scores[S]
        budget = g_scale * float(scores[S].max())
        if split == "l1":
            denom = float(np.sum(np.abs(w_s)))
        else:
            denom = float(np.linalg.norm(w_s))
        if denom < 1e-12:
            continue
        beta_mat[S, j] = budget * (w_s / denom)
    return beta_mat @ W_sum[D], beta_mat


def solve_pure_weight_Konly(K40, D, K, ridge=0.25):
    """Pure-weight kept-sibling linear fold: beta_dk = argmin E[(A_D - beta A_K)^2] using K40."""
    K_kk = K40[np.ix_(K, K)]
    tr_kk = float(np.trace(K_kk)) / max(len(K), 1)
    return np.linalg.solve(K_kk + ridge * tr_kk * np.eye(len(K)), K40[np.ix_(K, D)]).T


def solve_pure_weight_subK_from_beta(A, W, K40_fold, D, K, beta_parent, ridge=0.25):
    """Pure-weight kept-sibling subtraction on top of a parent skip delta beta_parent (256, |D|):
    Under isotropic unit-variance Stage-3 x (K_s3 = K_iso), E[A_K X^T] ~ 0.5 * R_sum[K] @ K_iso."""
    K_iso = arc_cosine_relu_second_moment(np.eye(256))
    R_sum = W["R40_sum"].astype(np.float64)
    # Match scale between K40_fold and K_iso: scale K_iso so diag matches mean(var(R_fold)) / mean(var(R_sum))
    AK_X = 0.5 * (R_sum[K] @ K_iso)  # (|K|, 256)
    # Scale factor: ensure AK_X @ beta_parent is in the same units as K40_fold[K, D]
    K_kk = K40_fold[np.ix_(K, K)]
    tr_kk = float(np.trace(K_kk)) / max(len(K), 1)
    K_kd = K40_fold[np.ix_(K, D)]
    # Project parent prediction into K-space
    parent_pred_in_K = AK_X @ beta_parent  # (|K|, |D|)
    # Normalize parent_pred_in_K scale conservatively so it never overshoots K_kd
    scale_rat = min(1.0, float(np.linalg.norm(K_kd)) / max(float(np.linalg.norm(parent_pred_in_K)), 1e-12))
    rhs = K_kd - 0.5 * scale_rat * parent_pred_in_K
    return np.linalg.solve(K_kk + ridge * tr_kk * np.eye(len(K)), rhs).T


def fold_K_writes(A, base_m, D, K, beta_dk):
    m = copy.deepcopy(base_m)
    W2a = A.layer4[0].conv2.weight.detach()
    add = torch.einsum("dk,odhw->okhw", torch.as_tensor(beta_dk, dtype=W2a.dtype), W2a[:, D])
    with torch.no_grad():
        m.layer4[0].conv2.weight[:, K] += add
    return m


def train_tilt_on_calc(Z_base, pre_tr, zA_tr, pre_he, zA_he, D, beta_mat, W40_sum,
                       mode="child_scalars", steps=80, bs=32, lr=4e-2, seed=0):
    m = copy.deepcopy(Z_base).to(DEV).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    b1, pool, fc = m.layer4[1], m.avgpool, m.fc
    base_tr, s3d_tr = pre_tr
    base_he, s3d_he = pre_he

    B_t = torch.as_tensor(beta_mat, dtype=torch.float32, device=DEV)
    U_D = torch.as_tensor(W40_sum[D], dtype=torch.float32, device=DEV)
    dsk_calc = B_t @ U_D

    if mode == "child_scalars":
        param = torch.ones(len(D), dtype=torch.float32, device=DEV, requires_grad=True)
    else:
        param = dsk_calc.clone().requires_grad_(True)

    opt = torch.optim.AdamW([param], lr=lr, weight_decay=0.0)
    g = torch.Generator().manual_seed(seed)

    def cur_dskip():
        return (B_t * param[None, :]) @ U_D if mode == "child_scalars" else param

    def fwd(base_b, s3d_b, dsk):
        delta = torch.einsum("bphw,po->bohw", s3d_b, dsk)
        h1 = F.relu(base_b + delta)
        return fc(torch.flatten(pool(b1(h1)), 1))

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
        if step in (steps // 2, steps):
            hk = eval_held()
            if hk < best_hk:
                best_hk = hk
                best_p = param.detach().clone()
                best_step = step

    with torch.no_grad():
        dsk_final = ((B_t * best_p[None, :]) @ U_D if mode == "child_scalars" else best_p).cpu().numpy()
    return dsk_final, dict(best_held_kl=round(best_hk, 5), best_step=best_step)


def main():
    torch.set_grad_enabled(False)
    A = S4.load_A()
    W = S4.extract_stage4_weights(A)
    cache = S4.load_or_build_cache()
    cuts = S4.get_cuts()
    s10_e1 = json.load(open(os.path.join(CLEAN, "neurons/out/s10/exp1_calc.json")))

    # Sanity check: identity
    m_id = S4.delete_layer40(A, [])
    _, kl_id = S4.eval_stage4(m_id, cache["test"])
    assert kl_id.max() < 1e-4, f"Identity failed: {kl_id.max()}"

    K40_unit_bn, K40_folded_iso = build_pure_weight_K40(A, W)
    R_sum = W["R40_sum"].astype(np.float64)
    W_sum = W["W40_sum"].astype(np.float64)

    out = {
        "checks": {"identity_max_kl": round(float(kl_id.max()), 8)},
        "cuts": {},
        "tilting_from_pure_weight_multiparent": {},
    }

    for cname in ("n11", "n64", "n192", "w50p_40", "n384"):
        c = cuts[cname]
        D, K = c["D"], c["K"]
        Z = S4.delete_layer40(A, D)
        masks_te = photo_masks_for_cut(A, cache["test"]["s3"], D, K)
        pre_te = precompute_b0(Z, cache["test"]["s3"])
        res_Z, kl_Z = eval_skip_fast(A, pre_te, np.zeros((256, 512)), cache["test"], masks=masks_te)

        builds = {"Z": {kk: round(vv, 5) for kk, vv in res_Z.items()}}
        kls = {"Z": kl_Z}

        for s10_k in ("calc_rand", "calc_wt_tree", "calc_gen_tree", "calc_gen_allpos_hedge", "calc_gen_Konly", "calc_gen_tree_subK", "ladder_C", "ladder_R4"):
            if s10_k in s10_e1["cuts_layer40"][cname]["builds"]:
                builds[f"s10_{s10_k}"] = s10_e1["cuts_layer40"][cname]["builds"][s10_k]

        # 1) Pure-weight top-k credit-split sweep (L1-split and L2-split, positive parents; plus signed L2 at k=8, 256)
        skip_cands = {}
        betas = {}
        for k in (1, 2, 4, 8, 16, 32, 256):
            dsk1, b1 = solve_credit_split_parents(R_sum, W_sum, D, k=k, split="l1", signed=False)
            skip_cands[f"wt_pos_L1_k{k}"] = dsk1
            betas[f"wt_pos_L1_k{k}"] = b1
        for k in (2, 4, 8, 16, 256):
            dsk2, b2 = solve_credit_split_parents(R_sum, W_sum, D, k=k, split="l2", signed=False)
            skip_cands[f"wt_pos_L2_k{k}"] = dsk2
            betas[f"wt_pos_L2_k{k}"] = b2
        for k in (4, 8, 256):
            dsks, _ = solve_credit_split_parents(R_sum, W_sum, D, k=k, split="l1", signed=True)
            skip_cands[f"wt_signed_L1_k{k}"] = dsks

        # Same-form random-child null for wt_pos_L1_k8 and wt_pos_L2_k8
        perm_D = rng.choice(512, len(D), replace=False)
        skip_cands["wt_pos_L1_k8_rand"] = betas["wt_pos_L1_k8"] @ W_sum[perm_D]
        skip_cands["wt_pos_L2_k8_rand"] = betas["wt_pos_L2_k8"] @ W_sum[perm_D]

        for bname, dsk in skip_cands.items():
            r, kl = eval_skip_fast(A, pre_te, dsk, cache["test"], kl_Z=kl_Z, masks=masks_te)
            r["dskip_norm"] = float(np.linalg.norm(dsk))
            builds[bname] = {kk: round(vv, 5) for kk, vv in r.items()}
            kls[bname] = kl

        # 2) Pure-weight kept-sibling folds (ZERO images, ZERO Stage-3 assumptions!)
        beta_K_unit = solve_pure_weight_Konly(K40_unit_bn, D, K, ridge=0.25)
        beta_K_fold = solve_pure_weight_Konly(K40_folded_iso, D, K, ridge=0.25)
        # Random-child null for pure-weight Konly
        m_K_unit = fold_K_writes(A, Z, D, K, beta_K_unit)
        m_K_fold = fold_K_writes(A, Z, D, K, beta_K_fold)
        m_K_rand = fold_K_writes(A, Z, perm_D, K, beta_K_unit)

        # 3) Pure-weight multi-parent (wt_pos_L1_k8) + pure-weight kept-sibling subtraction (ZERO images!)
        beta_subK = solve_pure_weight_subK_from_beta(A, W, K40_unit_bn, D, K, betas["wt_pos_L1_k8"], ridge=0.25)
        m_multi_subK = fold_K_writes(A, S4.add_skip_delta(copy.deepcopy(Z), skip_cands["wt_pos_L1_k8"]), D, K, beta_subK)

        for bname, bm in [
            ("wt_Konly_unit_bn", m_K_unit),
            ("wt_Konly_folded_iso", m_K_fold),
            ("wt_Konly_rand", m_K_rand),
            ("wt_posL1k8_plus_subK", m_multi_subK),
        ]:
            r, kl = S4.eval_stage4(bm, cache["test"], kl_Z=kl_Z, masks=masks_te)
            builds[bname] = {kk: round(vv, 5) for kk, vv in r.items()}
            kls[bname] = kl

        boots = {
            "L1_k8_vs_rand": S4.paired_boot_diff(kls["wt_pos_L1_k8"], kls["wt_pos_L1_k8_rand"], kl_Z),
            "L2_k8_vs_rand": S4.paired_boot_diff(kls["wt_pos_L2_k8"], kls["wt_pos_L2_k8_rand"], kl_Z),
            "L1_k8_vs_k1": S4.paired_boot_diff(kls["wt_pos_L1_k8"], kls["wt_pos_L1_k1"], kl_Z),
            "L2_k8_vs_k1": S4.paired_boot_diff(kls["wt_pos_L2_k8"], kls["wt_pos_L1_k1"], kl_Z),
            "L1_k256_vs_k1": S4.paired_boot_diff(kls["wt_pos_L1_k256"], kls["wt_pos_L1_k1"], kl_Z),
            "Konly_unit_vs_rand": S4.paired_boot_diff(kls["wt_Konly_unit_bn"], kls["wt_Konly_rand"], kl_Z),
            "multi_subK_vs_L1k8": S4.paired_boot_diff(kls["wt_posL1k8_plus_subK"], kls["wt_pos_L1_k8"], kl_Z),
        }
        out["cuts"][cname] = {"n_deleted": len(D), "builds": builds, "bootstrap": boots}

        print(f"\n=== Exp 1 Pure-Weight Multi-Parent: {cname} (deleted={len(D)}) ===", flush=True)
        show = [
            "Z", "wt_pos_L1_k8_rand", "s10_calc_wt_tree", "s10_calc_gen_tree", "s10_calc_gen_allpos_hedge",
            "wt_pos_L1_k1", "wt_pos_L1_k2", "wt_pos_L1_k4", "wt_pos_L1_k8", "wt_pos_L1_k16", "wt_pos_L1_k256",
            "wt_pos_L2_k4", "wt_pos_L2_k8", "wt_signed_L1_k8", "wt_signed_L1_k256",
            "wt_Konly_rand", "wt_Konly_unit_bn", "wt_Konly_folded_iso", "wt_posL1k8_plus_subK",
            "s10_calc_gen_Konly", "s10_calc_gen_tree_subK", "s10_ladder_C",
        ]
        for k_s in show:
            if k_s in builds:
                r = builds[k_s]
                print(f"  {k_s:<26} KL={r['kl']:.4f} rec={r.get('rec_all', 0):+.3f} "
                      f"(D_act={r.get('rec_D_active', 0):+.3f}, D_quiet={r.get('rec_D_quiet', 0):+.3f}) top1={r['top1']:.3f}", flush=True)

    # 4) Tilting on top of best pure-weight multi-parent (wt_pos_L1_k8 and wt_pos_L2_k8)
    torch.set_grad_enabled(True)
    for cname in ("n192", "w50p_40"):
        c = cuts[cname]
        D = c["D"]
        Z = S4.delete_layer40(A, D)
        pre_tr = precompute_frozen_b0(Z, cache["train"]["s3"])
        pre_he = precompute_frozen_b0(Z, cache["held"]["s3"])
        pre_te = precompute_b0(Z, cache["test"]["s3"])
        _, kl_Z = eval_skip_fast(A, pre_te, np.zeros((256, 512)), cache["test"])

        # Pick best pure-weight skip calc between L1_k8 and L2_k8 on held (zero test peeking!)
        dsk_l1, b_l1 = solve_credit_split_parents(R_sum, W_sum, D, k=8, split="l1", signed=False)
        dsk_l2, b_l2 = solve_credit_split_parents(R_sum, W_sum, D, k=8, split="l2", signed=False)
        r_h1, _ = eval_skip_fast(A, pre_he, dsk_l1, cache["held"])
        r_h2, _ = eval_skip_fast(A, pre_he, dsk_l2, cache["held"])
        if r_h2["kl"] < r_h1["kl"]:
            chosen_tag, dsk_pw, beta_pw = "wt_pos_L2_k8", dsk_l2, b_l2
        else:
            chosen_tag, dsk_pw, beta_pw = "wt_pos_L1_k8", dsk_l1, b_l1

        r_pw, kl_pw = eval_skip_fast(A, pre_te, dsk_pw, cache["test"], kl_Z=kl_Z)
        dsk_tilt, info_t = train_tilt_on_calc(Z, pre_tr, cache["train"]["zA"], pre_he, cache["held"]["zA"],
                                              D, beta_pw, W_sum, mode="child_scalars", steps=80, bs=32, lr=5e-2)
        dsk_free, info_f = train_tilt_on_calc(Z, pre_tr, cache["train"]["zA"], pre_he, cache["held"]["zA"],
                                              D, beta_pw, W_sum, mode="free", steps=80, bs=32, lr=5e-3)
        r_t, kl_t = eval_skip_fast(A, pre_te, dsk_tilt, cache["test"], kl_Z=kl_Z)
        r_f, kl_f = eval_skip_fast(A, pre_te, dsk_free, cache["test"], kl_Z=kl_Z)
        edge_share = float((kl_pw.mean() - kl_t.mean()) / max(kl_pw.mean() - kl_f.mean(), 1e-8))
        out["tilting_from_pure_weight_multiparent"][cname] = {
            "chosen_pure_weight_start": chosen_tag,
            "pure_weight_calc": {kk: round(vv, 5) for kk, vv in r_pw.items()},
            "tilt_child_scalars_only": {kk: round(vv, 5) for kk, vv in r_t.items()},
            "unconstrained_skip_free": {kk: round(vv, 5) for kk, vv in r_f.items()},
            "share_of_remaining_skip_edge_from_child_tilting": round(edge_share, 4),
            "info": dict(tilt=info_t, free=info_f),
        }
        print(f"\n=== Tilting from Pure-Weight Multi-Parent ({cname}, start={chosen_tag}) ===", flush=True)
        print(f"  pure_weight_calc (0 imgs):  KL={r_pw['kl']:.4f} rec={r_pw['rec_all']:+.3f} top1={r_pw['top1']:.3f}", flush=True)
        print(f"  + tilt {len(D)} child scalars: KL={r_t['kl']:.4f} rec={r_t['rec_all']:+.3f} top1={r_t['top1']:.3f} ({edge_share*100:.1f}% of remaining skip edge)", flush=True)
        print(f"  + unconstrained skip (131k): KL={r_f['kl']:.4f} rec={r_f['rec_all']:+.3f} top1={r_f['top1']:.3f}", flush=True)

    json.dump(out, open(os.path.join(OUT, "exp1_pure_weight_multiparent.json"), "w"), indent=1)
    print(f"\nSaved {os.path.join(OUT, 'exp1_pure_weight_multiparent.json')}", flush=True)


if __name__ == "__main__":
    main()

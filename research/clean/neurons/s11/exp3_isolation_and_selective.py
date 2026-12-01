"""Experiment 3 (Session 11): True Isolation Audit & Selective Per-Capability Coarsening Pilot.

Part A — Isolation Audit (Why did D_quiet and K_dom improve in Session 10?):
  1. True-zero parent check (n11): bucket test photos by whether parent s3:69 is OFF (max==0), LOW, or STRONG.
     Verify literally 0.0000 KL change where s3:69 == 0.
  2. Layer-mean baseline control (w50p_40, n384): add back ONLY a constant mean write vector (no parent dependence!)
     to measure how much of calc_rand (+10.7% / +22.9%) and D_quiet recovery was simply restoring the missing layer mean.
  3. Shared-parent collateral spill (n11): find photos where s3:69 fires strongly WITHOUT activating its 11 deleted
     children (firing for kept siblings instead). Check whether single-parent calc hurts those photos, and whether
     pure-weight kept-sibling subtraction (subK) cancels that spill.

Part B — Selective Per-Capability Coarsening Pilot (ResNet-18 layer4.0, pure weights ONLY — ZERO images!):
  1. Pick two distinct, minimally overlapping Stage-3 parents from s9/true_parents.json (Cap A to coarsen, Cap B to
     keep fine-grained), verified label-free on held activations (low co-firing correlation).
  2. Delete ONLY Cap A's fine children in layer4.0 (top 32 children of Parent A excluding Cap B's children),
     leaving all of Cap B intact.
  3. Apply pure-weight coarse calculations (1-parent pA only, multi-parent L1-split k=8, pure-weight kept-sibling
     fold Konly, and pA + subK_wt).
  4. Report exact KL, recovery, top-1, and teacher agreement separately on:
     - Cap A photos (Parent A active, Parent B quiet)
     - Cap B photos (Parent B active, Parent A quiet — should stay virtually untouched!)
     - Overlap photos (both A and B active)
     - CapA_exact_zero photos (Parent A == 0 -> verify 0.0000 change under pA_only!)

Outputs: research/clean/neurons/out/s11/exp3_isolation_and_selective.json
"""
import copy
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

CLEAN = "/Users/shonusengupta/Cale_Experimentation/research/clean"
for p in ("neurons/s10", "neurons/s11"):
    full = os.path.join(CLEAN, p)
    if full not in sys.path:
        sys.path.insert(0, full)

import s4_common as S4  # noqa: E402
from exp1_calc_and_interference import eval_skip_fast, precompute_b0, gen_stage40_stats  # noqa: E402
from exp1_pure_weight_multiparent import (  # noqa: E402
    build_pure_weight_K40,
    fold_K_writes,
    solve_credit_split_parents,
    solve_pure_weight_Konly,
    solve_pure_weight_subK_from_beta,
)

OUT = os.path.join(CLEAN, "neurons/out/s11")
os.makedirs(OUT, exist_ok=True)
torch.set_grad_enabled(False)


@torch.no_grad()
def eval_constant_bias(A, pre_b0, bias_512, split_dict, kl_Z=None, masks=None, bs=256):
    """Evaluate adding ONLY a spatially uniform constant vector bias_512 (no parent input dependence at all!)
    to pre-ReLU s4b0."""
    base, _ = pre_b0
    b1, pool, fc = A.layer4[1], A.avgpool, A.fc
    b_t = torch.as_tensor(bias_512, dtype=torch.float32).view(1, 512, 1, 1)
    zs = []
    for i in range(0, len(base), bs):
        h1 = F.relu(base[i:i + bs].float() + b_t)
        zs.append(fc(torch.flatten(pool(b1(h1)), 1)).float())
    z = torch.cat(zs)
    zA = split_dict["zA"]
    kl = S4.kl_rows(zA, z).numpy().astype(np.float64)
    res = dict(kl=float(kl.mean()), top1=float((z.argmax(1).numpy() == split_dict["labels"]).mean()))
    if kl_Z is not None:
        res["rec_all"] = float(1.0 - kl.mean() / max(kl_Z.mean(), 1e-12))
    if masks:
        for k, idx in masks.items():
            idx = np.asarray(idx)
            if len(idx):
                res[f"kl_{k}"] = float(kl[idx].mean())
                if kl_Z is not None:
                    res[f"rec_{k}"] = float(1.0 - kl[idx].mean() / max(kl_Z[idx].mean(), 1e-12))
    return res, kl


def main():
    A = S4.load_A()
    W = S4.extract_stage4_weights(A)
    cache = S4.load_or_build_cache()
    cuts = S4.get_cuts()

    K40_unit_bn, _ = build_pure_weight_K40(A, W)
    R_sum = W["R40_sum"].astype(np.float64)
    W_sum = W["W40_sum"].astype(np.float64)

    s3_te = cache["test"]["s3"].float()           # (1000, 256, 14, 14)
    s3d_te = s3_te[:, :, ::2, ::2]                # (1000, 256, 7, 7) — exact stride-2 downsample input!
    b0A = A.layer4[0]
    a40_te = torch.cat([F.relu(b0A.bn1(b0A.conv1(s3_te[i:i + 250]))) for i in range(0, len(s3_te), 250)])

    out = {"partA_isolation_audit": {}, "partB_selective_coarsening": {}}

    # =====================================================================
    # PART A1: True-zero parent check & shared-parent spill on n11
    # =====================================================================
    c11 = cuts["n11"]
    D11, K11 = c11["D"], c11["K"]
    Z11 = S4.delete_layer40(A, D11)
    pre11 = precompute_b0(Z11, cache["test"]["s3"])
    _, kl_Z11 = eval_skip_fast(A, pre11, np.zeros((256, 512)), cache["test"])

    # Pure-weight s3:69 skip edit for n11 (g=0.5)
    dsk_69 = np.zeros((256, 512), dtype=np.float64)
    beta_69 = np.zeros((256, len(D11)), dtype=np.float64)
    for j, d in enumerate(D11):
        a = 0.5 * max(R_sum[d, 69], 0.0)
        dsk_69[69] += a * W_sum[d]
        beta_69[69, j] = a
    _, kl_69 = eval_skip_fast(A, pre11, dsk_69, cache["test"])

    # Pure-weight kept-sibling subtraction on top of dsk_69
    beta_subK_11 = solve_pure_weight_subK_from_beta(A, W, K40_unit_bn, D11, K11, beta_69, ridge=0.25)
    m_69_subK = fold_K_writes(A, S4.add_skip_delta(copy.deepcopy(Z11), dsk_69), D11, K11, beta_subK_11)
    _, kl_69_subK = S4.eval_stage4(m_69_subK, cache["test"])

    # Pure-weight Konly (no parent edit at all)
    beta_K11 = solve_pure_weight_Konly(K40_unit_bn, D11, K11, ridge=0.25)
    m_K11 = fold_K_writes(A, Z11, D11, K11, beta_K11)
    _, kl_K11 = S4.eval_stage4(m_K11, cache["test"])

    p69_max = s3d_te[:, 69].amax((1, 2)).numpy()
    p69_mean = s3d_te[:, 69].mean((1, 2)).numpy()
    d11_mean = a40_te[:, D11].mean((1, 2, 3)).numpy()

    idx_zero = np.where(p69_max == 0.0)[0]
    idx_low = np.where((p69_max > 0.0) & (p69_mean <= np.percentile(p69_mean[p69_max > 0], 50)))[0]
    idx_strong = np.where(p69_mean >= np.percentile(p69_mean, 85))[0]
    idx_spill = np.where((p69_mean >= np.percentile(p69_mean, 70)) & (d11_mean <= np.percentile(d11_mean, 50)))[0]

    max_diff_zero = float(np.abs(kl_69[idx_zero] - kl_Z11[idx_zero]).max()) if len(idx_zero) else 0.0
    assert max_diff_zero < 1e-6, f"Expected exact zero change when parent == 0, got {max_diff_zero}"

    buckets_n11 = {}
    for bname, idx in [("p69_exact_zero", idx_zero), ("p69_low", idx_low),
                       ("p69_strong_top15", idx_strong), ("p69_high_but_D11_low_spill", idx_spill)]:
        kz = float(kl_Z11[idx].mean()) if len(idx) else 0.0
        k69 = float(kl_69[idx].mean()) if len(idx) else 0.0
        ksb = float(kl_69_subK[idx].mean()) if len(idx) else 0.0
        kk = float(kl_K11[idx].mean()) if len(idx) else 0.0
        buckets_n11[bname] = dict(
            n=int(len(idx)),
            kl_Z=round(kz, 5),
            kl_s69=round(k69, 5),
            rec_s69=round(1.0 - k69 / max(kz, 1e-12), 4) if kz > 0 else 0.0,
            kl_s69_subK=round(ksb, 5),
            rec_s69_subK=round(1.0 - ksb / max(kz, 1e-12), 4) if kz > 0 else 0.0,
            kl_Konly_wt=round(kk, 5),
            rec_Konly_wt=round(1.0 - kk / max(kz, 1e-12), 4) if kz > 0 else 0.0,
        )

    out["partA_isolation_audit"]["n11_parent_buckets"] = {
        "max_abs_kl_diff_when_p69_zero": round(max_diff_zero, 10),
        "buckets": buckets_n11,
    }

    # =====================================================================
    # PART A2: Constant layer-mean baseline control on w50p_40 and n384
    # =====================================================================
    _, A40_gen = gen_stage40_stats(A, cache["gen"]["s3"])
    mean_controls = {}
    for cname in ("w50p_40", "n384"):
        c = cuts[cname]
        D, K = c["D"], c["K"]
        Z = S4.delete_layer40(A, D)
        pre = precompute_b0(Z, cache["test"]["s3"])
        _, kl_Z = eval_skip_fast(A, pre, np.zeros((256, 512)), cache["test"])

        # True test-unrelated constant mean write vector (zero input dependence!)
        bias_gen_mean = A40_gen[:, D].mean(0) @ W_sum[D]
        # Pure-weight constant mean proxy (using |bn1.weight| / sqrt(2*pi))
        g1 = np.abs(A.layer4[0].bn1.weight.detach().double().numpy())
        bias_wt_mean = (g1[D] / np.sqrt(2.0 * np.pi)) @ W_sum[D]
        r_gm, _ = eval_constant_bias(A, pre, bias_gen_mean, cache["test"], kl_Z=kl_Z)
        r_wm, _ = eval_constant_bias(A, pre, bias_wt_mean, cache["test"], kl_Z=kl_Z)
        # Input-dependent pure-weight L1-split k=8 for direct comparison
        dsk_l1, _ = solve_credit_split_parents(R_sum, W_sum, D, k=8, split="l1", signed=False)
        r_l1, _ = eval_skip_fast(A, pre, dsk_l1, cache["test"], kl_Z=kl_Z)
        mean_controls[cname] = {
            "Z_kl": round(float(kl_Z.mean()), 5),
            "constant_mean_gen": {kk: round(vv, 5) for kk, vv in r_gm.items()},
            "constant_mean_pure_wt": {kk: round(vv, 5) for kk, vv in r_wm.items()},
            "pure_wt_L1_k8": {kk: round(vv, 5) for kk, vv in r_l1.items()},
        }
    out["partA_isolation_audit"]["layer_mean_baseline_control"] = mean_controls

    print("=== Part A1: n11 True-Zero Parent Isolation & Spill Check ===", flush=True)
    print(f"  Exact zero parent (n={len(idx_zero)}): max |KL(s69) - KL(Z)| = {max_diff_zero:.2e}", flush=True)
    for bname, v in buckets_n11.items():
        print(f"  {bname:<28} n={v['n']:>3} | KL_Z={v['kl_Z']:.4f} -> s69={v['kl_s69']:.4f} ({v['rec_s69']*100:+5.1f}%) "
              f"| +subK={v['kl_s69_subK']:.4f} ({v['rec_s69_subK']*100:+5.1f}%) | Konly={v['kl_Konly_wt']:.4f} ({v['rec_Konly_wt']*100:+5.1f}%)", flush=True)

    print("\n=== Part A2: Constant Layer-Mean Restoration vs Input-Dependent Parent Calculation ===", flush=True)
    for cname, v in mean_controls.items():
        print(f"  {cname}: Z={v['Z_kl']:.4f} | const_mean(gen)={v['constant_mean_gen']['rec_all']*100:+5.1f}% "
              f"| const_mean(wt)={v['constant_mean_pure_wt']['rec_all']*100:+5.1f}% "
              f"| pure_wt_L1_k8={v['pure_wt_L1_k8']['rec_all']*100:+5.1f}%", flush=True)

    # =====================================================================
    # PART B: Selective Per-Capability Coarsening Pilot
    # =====================================================================
    tp = json.load(open(os.path.join(CLEAN, "neurons/out/s9/true_parents.json")))
    cand_parents = [r["s3_ch"] for r in tp["s3_top15"][:10]]
    s3_he = cache["held"]["s3"].float()[:, :, ::2, ::2].mean((2, 3)).numpy()

    V40_norm = np.linalg.norm(W_sum, axis=1)
    r1_score = np.maximum(R_sum, 0.0) * V40_norm[:, None]
    pA = 69
    top32_A = set(np.argsort(-r1_score[:, pA])[:32].tolist())

    best_pB, best_score = None, 1e9
    for p in cand_parents:
        if p == pA:
            continue
        corr_ab = float(np.corrcoef(s3_he[:, pA], s3_he[:, p])[0, 1])
        top32_p = set(np.argsort(-r1_score[:, p])[:32].tolist())
        ov = len(top32_A & top32_p)
        sc = abs(corr_ab) + 0.05 * ov
        if sc < best_score:
            best_score, best_pB = sc, p

    pB = best_pB
    top32_B = set(np.argsort(-r1_score[:, pB])[:32].tolist())
    D_A = sorted(top32_A - top32_B)
    K_A = [i for i in range(512) if i not in set(D_A)]
    corr_AB_held = float(np.corrcoef(s3_he[:, pA], s3_he[:, pB])[0, 1])

    pA_te = s3d_te[:, pA].mean((1, 2)).numpy()
    pB_te = s3d_te[:, pB].mean((1, 2)).numpy()
    pA_max = s3d_te[:, pA].amax((1, 2)).numpy()
    hi_A = pA_te >= np.percentile(pA_te, 80)
    hi_B = pB_te >= np.percentile(pB_te, 80)
    lo_A = pA_te <= np.percentile(pA_te, 40)
    lo_B = pB_te <= np.percentile(pB_te, 40)

    sel_masks = {
        "CapA_only": np.where(hi_A & lo_B)[0],
        "CapB_only_protected": np.where(hi_B & lo_A)[0],
        "Both_A_and_B": np.where(hi_A & hi_B)[0],
        "CapA_exact_zero": np.where(pA_max == 0.0)[0],
    }

    Z_A = S4.delete_layer40(A, D_A)
    pre_ZA = precompute_b0(Z_A, cache["test"]["s3"])
    res_ZA, kl_ZA = eval_skip_fast(A, pre_ZA, np.zeros((256, 512)), cache["test"], masks=sel_masks)

    # Pure-weight builds (ZERO images!):
    # 1) Single parent pA only
    dsk_pA = np.zeros((256, 512), dtype=np.float64)
    beta_pA = np.zeros((256, len(D_A)), dtype=np.float64)
    for j, d in enumerate(D_A):
        a = 0.5 * max(R_sum[d, pA], 0.0)
        dsk_pA[pA] += a * W_sum[d]
        beta_pA[pA, j] = a
    # 2) Pure-weight multi-parent L1-split (k=8)
    dsk_L1k8, beta_L1k8 = solve_credit_split_parents(R_sum, W_sum, D_A, k=8, split="l1", signed=False)
    # 3) Pure-weight multi-parent L2-split (k=8)
    dsk_L2k8, _ = solve_credit_split_parents(R_sum, W_sum, D_A, k=8, split="l2", signed=False)
    # 4) Pure-weight kept-sibling fold Konly
    beta_KA = solve_pure_weight_Konly(K40_unit_bn, D_A, K_A, ridge=0.25)
    m_KA = fold_K_writes(A, Z_A, D_A, K_A, beta_KA)
    # 5) Pure-weight pA + kept-sibling subtraction (subK)
    beta_subK_pA = solve_pure_weight_subK_from_beta(A, W, K40_unit_bn, D_A, K_A, beta_pA, ridge=0.25)
    m_pA_subK = fold_K_writes(A, S4.add_skip_delta(copy.deepcopy(Z_A), dsk_pA), D_A, K_A, beta_subK_pA)
    # 6) Pure-weight L1_k8 + kept-sibling subtraction (subK)
    beta_subK_L1 = solve_pure_weight_subK_from_beta(A, W, K40_unit_bn, D_A, K_A, beta_L1k8, ridge=0.25)
    m_L1_subK = fold_K_writes(A, S4.add_skip_delta(copy.deepcopy(Z_A), dsk_L1k8), D_A, K_A, beta_subK_L1)

    lab_te = cache["test"]["labels"]
    predA = cache["test"]["zA"].argmax(1).numpy()
    full_top1 = {k: round(float((predA[idx] == lab_te[idx]).mean()), 4) for k, idx in sel_masks.items() if len(idx)}

    def eval_with_agree(bm, is_Z=False):
        r, kl = S4.eval_stage4(bm, cache["test"], kl_Z=(None if is_Z else kl_ZA), masks=sel_masks)
        z_tmp = S4.forward_stage4(bm, cache["test"]["s3"])
        p_tmp = z_tmp.argmax(1).numpy()
        for mk, idx in sel_masks.items():
            if len(idx):
                r[f"agree_{mk}"] = float((p_tmp[idx] == predA[idx]).mean())
                r[f"top1_{mk}"] = float((p_tmp[idx] == lab_te[idx]).mean())
        return {kk: round(vv, 5) for kk, vv in r.items()}

    sel_builds = {
        "Z_CapA_deleted": eval_with_agree(Z_A, is_Z=True),
        "wt_pA_only": eval_with_agree(S4.add_skip_delta(copy.deepcopy(Z_A), dsk_pA)),
        "wt_L1_k8": eval_with_agree(S4.add_skip_delta(copy.deepcopy(Z_A), dsk_L1k8)),
        "wt_L2_k8": eval_with_agree(S4.add_skip_delta(copy.deepcopy(Z_A), dsk_L2k8)),
        "wt_Konly_unit": eval_with_agree(m_KA),
        "wt_pA_plus_subK": eval_with_agree(m_pA_subK),
        "wt_L1k8_plus_subK": eval_with_agree(m_L1_subK),
    }

    out["partB_selective_coarsening"] = {
        "parent_A": int(pA),
        "parent_B_protected": int(pB),
        "held_corr_A_vs_B": round(corr_AB_held, 4),
        "n_deleted_CapA": len(D_A),
        "overlap_top32_children_excluded": len(top32_A & top32_B),
        "bucket_sizes": {k: int(len(v)) for k, v in sel_masks.items()},
        "full_A_top1_by_bucket": full_top1,
        "builds": sel_builds,
    }

    print(f"\n=== Part B: Selective Coarsening Pilot (Coarsen Cap A s3:{pA}, Protect Cap B s3:{pB}, r={corr_AB_held:+.3f}, |D_A|={len(D_A)}) ===", flush=True)
    print(f"  Bucket sizes: {out['partB_selective_coarsening']['bucket_sizes']}", flush=True)
    for tag, r in sel_builds.items():
        print(f"  {tag:<18} | CapA: KL={r['kl_CapA_only']:.4f} (rec {r.get('rec_CapA_only',0)*100:+5.1f}%, agr {r['agree_CapA_only']*100:4.1f}%) "
              f"| CapB(prot): KL={r['kl_CapB_only_protected']:.4f} (agr {r['agree_CapB_only_protected']*100:4.1f}%) "
              f"| Both: KL={r['kl_Both_A_and_B']:.4f} | A==0: KL={r['kl_CapA_exact_zero']:.4f}", flush=True)

    json.dump(out, open(os.path.join(OUT, "exp3_isolation_and_selective.json"), "w"), indent=1)
    print(f"\nSaved {os.path.join(OUT, 'exp3_isolation_and_selective.json')}", flush=True)


if __name__ == "__main__":
    main()

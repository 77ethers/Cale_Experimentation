"""Step 2 (Session 9): Test Read & Write on Stage-4-only removal (oc_ladder n11, n64, n192, n384).

In oc_ladder, ONLY layer4.0 inner neurons D (the top n readers of s3:69) are deleted.
Stages 1-3 and layer4.1 (grandchildren) are intact.
We test:
  1. Read: in R (where Stage 3 is free, saved at n11 and n384), does s3:69 keep its read (weight cosine, vecread s3)?
  2. Write: in R4 and R, does s3:69's direct skip write change (layer4.0.downsample col 69 into s4b0) point toward
     its deleted direct children's writes D (both in s4b0 weight space and in vecread s4b0 concept space),
     against random same-size sets of layer4.0 writes and against kept layer4.0 writes?
  3. Also check across all 256 Stage-3 channels whether channels that lost more children change more and aim at them.

Read-only. Output: research/clean/neurons/out/s9/stage4_removal.json"""
import json
import os
import sys

import numpy as np
import torch
from scipy.stats import rankdata, spearmanr

CLEAN = "/Users/shonusengupta/Cale_Experimentation/research/clean"
for p in ("distill", "distill/tree", "distill/fanout", "vecread"):
    sys.path.insert(0, os.path.join(CLEAN, p))
import board  # noqa: E402
import build as TB  # noqa: E402
import vecread as vr  # noqa: E402

torch.set_grad_enabled(False)
OUT = os.path.join(CLEAN, "neurons/out/s9")
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(9)

A = board.r18_A().cpu().eval()
b0A = A.layer4[0]
s1A, _ = TB._bn_affine(b0A.bn1)
s2A, _ = TB._bn_affine(b0A.bn2)
sdA, _ = TB._bn_affine(b0A.downsample[1])

# A's layer4.0 writes into s4b0 (512 stream, 512 inner), summed 3x3, bn2-scaled
W40_A = (b0A.conv2.weight.sum((2, 3)) * s2A[:, None]).numpy().T  # (512 inner, 512 stream)
R40_A = (b0A.conv1.weight.sum((2, 3)) * s1A[:, None]).numpy()    # (512 inner, 256 s3)
V40_norm = np.linalg.norm(W40_A, axis=1)
SKIP_A = (b0A.downsample[0].weight[:, :, 0, 0] * sdA[:, None]).numpy().T  # (256 s3, 512 stream)

# s3:69's read in A: layer3[1].conv2 row 69 (bn2-scaled) and layer3[0] downsample/conv2 row 69
def s3_read_weights(m):
    b1 = m.layer3[1]
    sc, _ = TB._bn_affine(b1.bn2)
    return (b1.conv2.weight * sc[:, None, None, None]).reshape(256, -1).numpy()

READ_S3_A = s3_read_weights(A)

# Vecread dictionaries for A (s4b0 for writes, s3 for s3:69 read)
dic_s4b0 = vr.Dictionary("s4b0", net="A")
dic_s3 = vr.Dictionary("s3", net="A")

def unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-12)

def cos(a, b):
    return float(unit(a) @ unit(b))

def prof(dic, V, kind):
    whiten = vr.METRIC[kind]
    D_ = dic.metric(dic.D, whiten)
    D_ = D_ / np.linalg.norm(D_, axis=1, keepdims=True)
    D_ = D_[dic.kept]
    V = np.atleast_2d(np.asarray(V, float))
    U = dic.metric(V @ dic.cov.T if kind == "read" else V, whiten)
    S = (U / np.linalg.norm(U, axis=1, keepdims=True)) @ D_.T
    if kind == "read":
        m, sd = dic.read_null(whiten)
        S = (S - m) / sd
    return S

def sp(a, B):
    ra = rankdata(a); ra = (ra - ra.mean()) / np.linalg.norm(ra - ra.mean())
    RB = np.apply_along_axis(rankdata, 1, np.atleast_2d(B)); RB = RB - RB.mean(1, keepdims=True)
    return (RB / np.linalg.norm(RB, axis=1, keepdims=True)) @ ra

# Precompute vecread write profiles of all 512 A layer4.0 neurons in s4b0
P_W40_A = prof(dic_s4b0, W40_A, "write")  # (512, n_kept_concepts)
P_S3_A = prof(dic_s3, np.eye(256), "read")  # s3 dictionary for channel 69 unit vector check

def load_ladder(n, build):
    path = os.path.join(CLEAN, f"onecoarse/results/oc_ladder/n{n}/{build}.pt")
    if not os.path.exists(path):
        return None
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = board.r18_A().cpu().eval()
    m.load_state_dict(ck["state"] if "state" in ck else ck)
    return m

results = {"planted_check": {}, "cuts": {}}

# Planted check: add a small component of deleted child 305's write onto SKIP_A[69], verify detection
pl_dw = 0.2 * unit(W40_A[305])
pl_cos = float(unit(pl_dw) @ unit(W40_A[305]))
pl_all = unit(W40_A) @ unit(pl_dw)
results["planted_check"] = {
    "planted_child": 305,
    "cos_with_305": round(pl_cos, 4),
    "rank_of_305_among_512": int((pl_all > pl_all[305]).sum() + 1),
}

for n in (11, 64, 192, 384):
    meta = json.load(open(os.path.join(CLEAN, f"onecoarse/results/oc_ladder/n{n}/oc_ladder.json")))
    D = sorted(meta["D"])
    K = [i for i in range(512) if i not in set(D)]
    # R1 weights from s3:69 to each child in D (for weighted target)
    r1_scores = np.maximum(R40_A[D, 69], 0.0) * V40_norm[D]
    r1_w = r1_scores / max(r1_scores.sum(), 1e-12)

    # Targets in s4b0 weight space: mean write of D, R1-weighted write of D, and span projection R^2
    mean_D = W40_A[D].mean(0)
    weighted_D = (W40_A[D] * r1_w[:, None]).sum(0)
    mean_K = W40_A[K].mean(0)

    # Subspace basis for D (orthonormal basis of W40_A[D])
    Ud, Sd, _ = np.linalg.svd(W40_A[D].T, full_matrices=False)
    Ud = Ud[:, Sd > 1e-6]
    # Equal-size random sets of all 512 neurons (and from K up to len(K)) for null comparison
    rand_sets = [rng.choice(512, len(D), replace=False) for _ in range(200)]
    rand_sets_K = [rng.choice(K, min(len(D), len(K)), replace=False) for _ in range(200)]

    cut_res = {"n": n, "builds": {}}
    for build in ("L", "R4", "R"):
        m = load_ladder(n, build)
        if m is None:
            continue
        b0 = m.layer4[0]
        sd_m, _ = TB._bn_affine(b0.downsample[1])
        SKIP_m = (b0.downsample[0].weight[:, :, 0, 0] * sd_m[:, None]).numpy().T  # (256, 512)
        dSKIP = SKIP_m - SKIP_A
        dw69 = dSKIP[69]
        dw_norms = np.linalg.norm(dSKIP, axis=1)
        rank69 = int((dw_norms > dw_norms[69]).sum() + 1)

        # Read check in layer3
        READ_S3_m = s3_read_weights(m)
        read69_cos = cos(READ_S3_m[69], READ_S3_A[69])
        all_read_cos = [cos(READ_S3_m[i], READ_S3_A[i]) for i in range(256)]

        # Write alignment of dw69 with D vs random sets of K (both weight space and vecread)
        entry = {
            "s3_69_read_weight_cos": round(read69_cos, 6),
            "s3_all_read_cos_median": round(float(np.median(all_read_cos)), 6),
            "s3_69_skip_orig_norm": round(float(np.linalg.norm(SKIP_A[69])), 4),
            "s3_69_skip_change_norm": round(float(dw_norms[69]), 4),
            "s3_69_skip_change_rank_of_256": rank69,
        }

        if dw_norms[69] > 1e-6:
            # 1) Weight space cosine with mean_D, weighted_D, mean_K
            c_meanD = cos(dw69, mean_D)
            c_wD = cos(dw69, weighted_D)
            c_meanK = cos(dw69, mean_K)
            # Null: cos with mean of random len(D)-sets from K (and all 512)
            null_c_K = np.array([cos(dw69, W40_A[st].mean(0)) for st in rand_sets])
            # Subspace share of dw69 energy inside span(W40_A[D]) vs same-rank random kept span
            u69 = unit(dw69)
            span_D = float(np.sum((u69 @ Ud) ** 2))
            null_span = []
            for st in rand_sets_K[:50]:
                Uk, Sk, _ = np.linalg.svd(W40_A[st].T, full_matrices=False)
                Uk = Uk[:, Sk > 1e-6]
                null_span.append(float(np.sum((u69 @ Uk) ** 2)))
            # Individual children correlations
            ind_cos = unit(W40_A) @ u69
            top10_matches = np.argsort(-ind_cos)[:10].tolist()
            n_top10_in_D = sum(i in set(D) for i in top10_matches)

            # 2) Vecread concept space (s4b0)
            p_dw69 = prof(dic_s4b0, dw69, "write")[0]
            sp_all = sp(p_dw69, P_W40_A)
            sp_meanD = float(sp(p_dw69, P_W40_A[D].mean(0))[0])
            null_sp_mean = np.array([float(sp(p_dw69, P_W40_A[st].mean(0))[0]) for st in rand_sets])

            # 3) Across all 256 s3 channels: correlation between how much positive R1 mass was deleted in D and skip change norm
            s3_lost_mass = np.maximum(R40_A[D, :], 0.0).sum(0)
            rho_lost_vs_change = float(spearmanr(s3_lost_mass, dw_norms)[0])

            entry.update({
                "weight_cos_mean_D": round(c_meanD, 4),
                "weight_cos_weighted_D": round(c_wD, 4),
                "weight_cos_mean_K": round(c_meanK, 4),
                "weight_cos_null_K_50_95": [round(float(np.percentile(null_c_K, q)), 4) for q in (50, 95)],
                "weight_cos_pct_vs_randK": round(float((null_c_K < c_meanD).mean()), 3),
                "span_D_energy_share": round(span_D, 4),
                "span_null_K_mean": round(float(np.mean(null_span)), 4),
                "top10_individual_matches_in_D": f"{n_top10_in_D}/10 (chance {len(D)/512:.2f})",
                "mean_ind_cos_D": round(float(ind_cos[D].mean()), 4),
                "mean_ind_cos_K": round(float(ind_cos[K].mean()), 4),
                "vecread_spearman_mean_D": round(sp_meanD, 4),
                "vecread_pct_vs_randK": round(float((null_sp_mean < sp_meanD).mean()), 3),
                "vecread_mean_sp_D": round(float(sp_all[D].mean()), 4),
                "vecread_mean_sp_K": round(float(sp_all[K].mean()), 4),
                "all256_s3_rho_lost_children_vs_skip_change": round(rho_lost_vs_change, 3),
            })
        cut_res["builds"][build] = entry

    results["cuts"][str(n)] = cut_res

json.dump(results, open(os.path.join(OUT, "stage4_removal.json"), "w"), indent=1)

print("Planted check:", results["planted_check"])
print("\n=== Stage-4-only removal (oc_ladder): s3:69 Read & Write ===")
for n, cr in results["cuts"].items():
    print(f"\n--- Cut n={n} of 512 deleted in layer4.0 ---")
    for b, e in cr["builds"].items():
        if e["s3_69_skip_change_norm"] < 1e-6:
            print(f"  [{b}] read_cos={e['s3_69_read_weight_cos']:.4f} | skip frozen (change=0)")
        else:
            print(f"  [{b}] read_cos={e['s3_69_read_weight_cos']:.4f} | skip_change={e['s3_69_skip_change_norm']:.3f} "
                  f"(rank {e['s3_69_skip_change_rank_of_256']}/256)")
            print(f"       weight cos vs D_mean={e['weight_cos_mean_D']:+.3f} (weighted={e['weight_cos_weighted_D']:+.3f}, "
                  f"K_mean={e['weight_cos_mean_K']:+.3f}, null95={e['weight_cos_null_K_50_95'][1]:+.3f}, pct={e['weight_cos_pct_vs_randK']:.3f})")
            print(f"       span_D={e['span_D_energy_share']:.3f} (randK={e['span_null_K_mean']:.3f}) | "
                  f"top10 in D: {e['top10_individual_matches_in_D']} | vecread sp(D)={e['vecread_spearman_mean_D']:+.3f} (pct={e['vecread_pct_vs_randK']:.3f})")
            print(f"       all 256 s3 rho(lost_children, skip_change)={e['all256_s3_rho_lost_children_vs_skip_change']:+.3f}")

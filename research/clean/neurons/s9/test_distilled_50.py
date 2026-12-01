"""Step 3 (Session 9): Test Read & Write on the 50% distilled network (W50P_s0_ph4) using the SAME metrics
as Step 2 (oc_ladder), on:
  A) Verified positive kept Stage-3 stream parents (s3 -> layer4.0 direct children), apples-to-apples with s3:69
     in oc_ladder (n=192, n=384), AND
  B) Verified positive kept layer4.0 inner parents (l40:91, l40:502, etc. -> layer4.1 direct children).

Includes:
  - Known-answer checks in vecread (s3 reads, s4b0 writes, s4b1 writes)
  - Planted synthetic write check
  - Both raw change and layer-mean-removed / unit-direction change on surviving stream channels
  - Random-cut-neuron null of the same size

Read-only. Output: research/clean/neurons/out/s9/distilled_50.json"""
import json
import os
import sys

import numpy as np
import torch
from scipy.stats import rankdata

CLEAN = "/Users/shonusengupta/Cale_Experimentation/research/clean"
for p in ("distill", "distill/tree", "distill/fanout", "vecread"):
    sys.path.insert(0, os.path.join(CLEAN, p))
import board  # noqa: E402
import build as TB  # noqa: E402
import nets  # noqa: E402
import vecread as vr  # noqa: E402

torch.set_grad_enabled(False)
OUT = os.path.join(CLEAN, "neurons/out/s9")
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(9)

A = board.r18_A().cpu().eval()
P = nets.load("W50P")
sc = torch.load(
    os.path.join(CLEAN, "neuron/results/coarse/r18/distill_whole/W50P_s0_ph4_scores.pt"),
    map_location="cpu",
    weights_only=False,
)

# Kept channel indices in W50P_s0_ph4 (maps student index -> A index)
kept_s3 = list(map(int, sc["kept"]["stream"][2]))
kept_s4 = list(map(int, sc["kept"]["stream"][3]))
kept_31 = list(map(int, sc["kept"]["inner"][2][1]))
kept_40 = list(map(int, sc["kept"]["inner"][3][0]))
kept_41 = list(map(int, sc["kept"]["inner"][3][1]))
kept_s3_set, kept_40_set, kept_41_set = set(kept_s3), set(kept_40), set(kept_41)
cut_40 = [c for c in range(512) if c not in kept_40_set]
cut_41 = [c for c in range(512) if c not in kept_41_set]

def unit(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-12)

def cos(a, b):
    return float(unit(a) @ unit(b))

def sp(a, B):
    ra = rankdata(a); ra = (ra - ra.mean()) / np.linalg.norm(ra - ra.mean())
    RB = np.apply_along_axis(rankdata, 1, np.atleast_2d(B)); RB = RB - RB.mean(1, keepdims=True)
    return (RB / np.linalg.norm(RB, axis=1, keepdims=True)) @ ra

def prof(dic, V, kind, keys):
    whiten = vr.METRIC[kind]
    D_ = dic.metric(dic.D, whiten)
    D_ = D_ / np.linalg.norm(D_, axis=1, keepdims=True)
    pos = {int(k): i for i, k in enumerate(dic.key)}
    D_ = D_[[pos[k] for k in keys]]
    V = np.atleast_2d(np.asarray(V, float))
    U = dic.metric(V @ dic.cov.T if kind == "read" else V, whiten)
    S = (U / np.linalg.norm(U, axis=1, keepdims=True)) @ D_.T
    if kind == "read":
        m, sd = dic.read_null(whiten)
        kp = {int(k): i for i, k in enumerate(dic.key[dic.kept])}
        S = (S - m[[kp[k] for k in keys]]) / sd[[kp[k] for k in keys]]
    return S

# ---- Extract A and W50P weights
b0A, b1A = A.layer4[0], A.layer4[1]
b0P, b1P = P.layer4[0], P.layer4[1]

# Stage-3 read weights: layer3[1].conv2 (bn2-scaled), sliced on kept inputs in A for fair comparison
sc3A, _ = TB._bn_affine(A.layer3[1].bn2)
sc3P, _ = TB._bn_affine(P.layer3[1].bn2)
R_s3_A = (A.layer3[1].conv2.weight * sc3A[:, None, None, None]).numpy()  # (256, 256, 3, 3)
R_s3_P = (P.layer3[1].conv2.weight * sc3P[:, None, None, None]).numpy()  # (128, 128, 3, 3)

# Stage-3 -> s4b0 skip write (downsample)
sdA, _ = TB._bn_affine(b0A.downsample[1])
sdP, _ = TB._bn_affine(b0P.downsample[1])
SKIP_A = (b0A.downsample[0].weight[:, :, 0, 0] * sdA[:, None]).numpy().T  # (256 s3, 512 s4)
SKIP_P = (b0P.downsample[0].weight[:, :, 0, 0] * sdP[:, None]).numpy().T  # (128 s3, 256 s4)

# A's layer4.0 reads and writes
s1_40A, _ = TB._bn_affine(b0A.bn1)
s2_40A, _ = TB._bn_affine(b0A.bn2)
R40_A = (b0A.conv1.weight.sum((2, 3)) * s1_40A[:, None]).numpy()  # (512 l4.0, 256 s3)
W40_A = (b0A.conv2.weight.sum((2, 3)) * s2_40A[:, None]).numpy().T  # (512 l4.0, 512 s4b0)
V40_norm = np.linalg.norm(W40_A, axis=1)

# layer4.0 writes in W50P (256, 256) and layer4.0 reads (conv1 * bn1)
W40_P = nets.writes(P, "s4b0")
s1_40P, _ = TB._bn_affine(b0P.bn1)
R40_P_ker = (b0P.conv1.weight * s1_40P[:, None, None, None]).reshape(256, -1).numpy()
R40_A_ker = (b0A.conv1.weight * s1_40A[:, None, None, None]).numpy()  # (512, 256, 3, 3)

# A's layer4.1 writes into s4b1 (512, 512)
W41_A = nets.writes(A, "s4b1")

# ---- Vecread dictionaries & known-answer checks
d_s3_A, d_s3_P = vr.Dictionary("s3", net="A"), vr.Dictionary("s3", net="W50P")
K_s3 = vr.shared_entries(d_s3_A, d_s3_P)

d_s4b0_A, d_s4b0_P = vr.Dictionary("s4b0", net="A"), vr.Dictionary("s4b0", net="W50P")
K_s4b0 = vr.shared_entries(d_s4b0_A, d_s4b0_P)

d_s4b1_A, d_s4b1_P = vr.Dictionary("s4b1", net="A"), vr.Dictionary("s4b1", net="W50P")
K_s4b1_split = [k for k in K_s4b0 if k in set(vr.shared_entries(d_s4b1_A, d_s4b1_P)) & set(vr.shared_entries(d_s4b0_A, d_s4b1_A))]

# Known-answer check 1: Stage-3 stream unit vectors (does s3 channel j in W50P match s3 channel p in A?)
P_s3_A = prof(d_s3_A, np.eye(256), "write", K_s3)
P_s3_P = prof(d_s3_P, np.eye(128), "write", K_s3)
S_s3 = sp(P_s3_A[kept_s3[0]], P_s3_P)
rk_s3 = [int((sp(P_s3_A[p], P_s3_P) > sp(P_s3_A[p], P_s3_P[[j]])[0]).sum() + 1) for j, p in enumerate(kept_s3)]

# Known-answer check 2: Stage-3 skip writes in s4b0 (does skip[j] in W50P find skip[p] in A?)
P_skip_A = prof(d_s4b0_A, SKIP_A, "write", K_s4b0)
P_skip_P = prof(d_s4b0_P, SKIP_P, "write", K_s4b0)
rk_skip = [int((sp(P_skip_A[p], P_skip_P) > sp(P_skip_A[p], P_skip_P[[j]])[0]).sum() + 1) for j, p in enumerate(kept_s3)]

# Known-answer check 3: layer4.0 writes in s4b0
P_w40_A = prof(d_s4b0_A, W40_A, "write", K_s4b0)
P_w40_P = prof(d_s4b0_P, W40_P, "write", K_s4b0)
rk_w40 = [int((sp(P_w40_A[p], P_w40_P) > sp(P_w40_A[p], P_w40_P[[j]])[0]).sum() + 1) for j, p in enumerate(kept_40)]

# For split layer4.0 -> layer4.1 vecread
P_w40_A_sp = prof(d_s4b0_A, W40_A, "write", K_s4b1_split)
P_w40_P_sp = prof(d_s4b0_P, W40_P, "write", K_s4b1_split)
P_w41_A_sp = prof(d_s4b1_A, W41_A, "write", K_s4b1_split)

# ---- Load true_parents.json from Step 1
tp = json.load(open(os.path.join(OUT, "true_parents.json")))

# ---- PART A: Kept Stage-3 stream parents -> cut layer4.0 direct children in W50P_s0_ph4
# Compute skip-write change on the 256 kept s4 stream channels, plus unit-direction change, plus vecread change
SKIP_A_sub = SKIP_A[kept_s3][:, kept_s4]  # (128, 256)
dSKIP_raw = SKIP_P - SKIP_A_sub
dSKIP_unit = unit(SKIP_P) - unit(SKIP_A_sub)
dSKIP_resid = dSKIP_raw - dSKIP_raw.mean(0, keepdims=True)
dSKIP_uresid = dSKIP_unit - dSKIP_unit.mean(0, keepdims=True)

P_skip_sh = P_skip_P - P_skip_A[kept_s3]
P_skip_sh_resid = P_skip_sh - P_skip_sh.mean(0, keepdims=True)

W40_A_sub = W40_A[:, kept_s4]  # A's layer4.0 writes projected onto the 256 surviving s4 stream channels

# Planted test on surviving stream channels
pl_vec = dSKIP_uresid[0] + 0.5 * unit(W40_A_sub[cut_40[0]])
pl_all = unit(W40_A_sub[cut_40]) @ unit(pl_vec)
planted_s3 = {
    "target_cut_child": cut_40[0],
    "rank_among_256_cut": int((pl_all > pl_all[0]).sum() + 1),
}

# All kept Stage-3 parents from Step 1 that have >=4 cut children in top 11 (or test top 10 + 78)
s3_parent_ids = [r["s3_ch"] for r in tp["s3_top15"] if r["kept_in_W50P"] and r["n_cut_in_top11"] >= 4]
score_s3_40 = R40_A * V40_norm[:, None]

s3_results = []
for p in s3_parent_ids:
    j = kept_s3.index(p)
    # Read check: weight cosine on kept inputs (kept_31), and vecread Spearman + rank in s3
    wA = R_s3_A[p][kept_31].reshape(-1)
    wP = R_s3_P[j].reshape(-1)
    read_w_cos = cos(wA, wP)
    sp_s3_all = sp(P_s3_A[p], P_s3_P)
    read_vr_sp = float(sp_s3_all[j])
    read_vr_rk = int((sp_s3_all > sp_s3_all[j]).sum() + 1)

    # Top-11 children of s3:p (same rule as oc_ladder), split into cut vs kept in W50P
    top11 = np.argsort(-score_s3_40[:, p])[:11].tolist()
    D_cut = [c for c in top11 if c not in kept_40_set]
    D_kept = [c for c in top11 if c in kept_40_set]
    r1_w = np.maximum(score_s3_40[D_cut, p], 0.0)
    r1_w = r1_w / max(r1_w.sum(), 1e-12)

    # Targets in surviving 256-dim stream space
    w_mean_D = W40_A_sub[D_cut].mean(0)
    w_wt_D = (W40_A_sub[D_cut] * r1_w[:, None]).sum(0)
    rand_sets = [rng.choice(cut_40, len(D_cut), replace=False) for _ in range(500)]

    # Test both raw-resid and unit-resid skip write change
    dw_raw = dSKIP_resid[j]
    dw_uni = dSKIP_uresid[j]
    c_raw_wt = cos(dw_raw, w_wt_D)
    c_uni_wt = cos(dw_uni, w_wt_D)
    c_uni_mn = cos(dw_uni, w_mean_D)
    null_uni_mn = np.array([cos(dw_uni, W40_A_sub[st].mean(0)) for st in rand_sets])
    null_raw_mn = np.array([cos(dw_raw, W40_A_sub[st].mean(0)) for st in rand_sets])

    # Individual top-10 among cut_40
    ind = unit(W40_A_sub[cut_40]) @ unit(dw_uni)
    top10_cut = [cut_40[k] for k in np.argsort(-ind)[:10]]
    hits_top10 = sum(c in set(D_cut) for c in top10_cut)

    # Vecread s4b0 profile shift
    vr_sh = P_skip_sh_resid[j]
    vr_sp_D = float(sp(vr_sh, P_w40_A[D_cut].mean(0))[0])
    null_vr = np.array([float(sp(vr_sh, P_w40_A[st].mean(0))[0]) for st in rand_sets])

    s3_results.append({
        "s3_ch": p,
        "w50p_idx": j,
        "n_cut_of_11": len(D_cut),
        "cut_children": D_cut,
        "read_weight_cos": round(read_w_cos, 3),
        "read_vecread_sp": round(read_vr_sp, 3),
        "read_vecread_rank_128": read_vr_rk,
        "skip_orig_norm": round(float(np.linalg.norm(SKIP_A[p])), 3),
        "skip_kept_sub_norm": round(float(np.linalg.norm(SKIP_A_sub[j])), 3),
        "skip_W50P_norm": round(float(np.linalg.norm(SKIP_P[j])), 3),
        "write_cos_raw_resid_wtD": round(c_raw_wt, 3),
        "write_cos_unit_resid_wtD": round(c_uni_wt, 3),
        "write_cos_unit_resid_meanD": round(c_uni_mn, 3),
        "write_pct_unit_vs_rand_cut": round(float((null_uni_mn < c_uni_mn).mean()), 3),
        "write_pct_raw_vs_rand_cut": round(float((null_raw_mn < cos(dw_raw, w_mean_D)).mean()), 3),
        "top10_cut_matches_in_D": f"{hits_top10}/10 (chance {10*len(D_cut)/len(cut_40):.2f})",
        "vecread_sp_D": round(vr_sp_D, 3),
        "vecread_pct_vs_rand_cut": round(float((null_vr < vr_sp_D).mean()), 3),
    })

# ---- PART B: Top positive kept layer4.0 parents -> cut layer4.1 children in W50P_s0_ph4
d_r3_A, d_r3_P = vr.Dictionary("s3k", net="A"), vr.Dictionary("s3k", net="W50P")
K_r3 = vr.shared_entries(d_r3_A, d_r3_P)
P_r40_A = prof(d_r3_A, R40_A_ker.reshape(512, -1), "read", K_r3)
P_r40_P = prof(d_r3_P, R40_P_ker, "read", K_r3)

SH_w40 = P_w40_P_sp - P_w40_A_sp[kept_40]
SH_w40_resid = SH_w40 - SH_w40.mean(0, keepdims=True)

l40_results = []
for row in tp["l40_pos_top15"][:6]:
    p = row["parent"]
    j = kept_40.index(p)
    D_cut = row["cut_kids"]
    # Read check: weight cos on kept s3 channels, and vecread s3k rank/sp
    r_w_cos = cos(R40_A_ker[p][kept_s3].reshape(-1), R40_P_ker[j])
    sp_r = sp(P_r40_A[p], P_r40_P)
    r_vr_sp = float(sp_r[j])
    r_vr_rk = int((sp_r > sp_r[j]).sum() + 1)

    # Write check in vecread split space (layer4.0 write change in s4b0 vs layer4.1 cut children writes in s4b1)
    rand_41 = [rng.choice(cut_41, len(D_cut), replace=False) for _ in range(500)]
    vr_sh = SH_w40_resid[j]
    vr_sp_D = float(sp(vr_sh, P_w41_A_sp[D_cut].mean(0))[0])
    null_41 = np.array([float(sp(vr_sh, P_w41_A_sp[st].mean(0))[0]) for st in rand_41])

    l40_results.append({
        "l40_ch": p,
        "w50p_idx": j,
        "n_cut": len(D_cut),
        "cut_children": D_cut,
        "read_weight_cos": round(r_w_cos, 3),
        "read_vecread_sp": round(r_vr_sp, 3),
        "read_vecread_rank_256": r_vr_rk,
        "write_vecread_sp_D": round(vr_sp_D, 3),
        "write_vecread_pct_vs_rand_cut": round(float((null_41 < vr_sp_D).mean()), 3),
    })

out = {
    "known_answers": {
        "s3_stream_median_rank_128": float(np.median(rk_s3)),
        "s3_stream_top1": round(float(np.mean(np.array(rk_s3) == 1)), 3),
        "s3_skip_write_median_rank_128": float(np.median(rk_skip)),
        "s3_skip_write_top1": round(float(np.mean(np.array(rk_skip) == 1)), 3),
        "l40_write_median_rank_256": float(np.median(rk_w40)),
        "l40_write_top1": round(float(np.mean(np.array(rk_w40) == 1)), 3),
    },
    "planted_s3_check": planted_s3,
    "s3_parents_summary": {
        "n_tested": len(s3_results),
        "read_weight_cos_median": round(float(np.median([r["read_weight_cos"] for r in s3_results])), 3),
        "read_vecread_sp_median": round(float(np.median([r["read_vecread_sp"] for r in s3_results])), 3),
        "write_cos_unit_resid_wtD_median": round(float(np.median([r["write_cos_unit_resid_wtD"] for r in s3_results])), 3),
        "write_pct_unit_median": round(float(np.median([r["write_pct_unit_vs_rand_cut"] for r in s3_results])), 3),
        "vecread_pct_median": round(float(np.median([r["vecread_pct_vs_rand_cut"] for r in s3_results])), 3),
    },
    "s3_parents": s3_results,
    "l40_positive_parents": l40_results,
}
json.dump(out, open(os.path.join(OUT, "distilled_50.json"), "w"), indent=1)

print("Known answers:", out["known_answers"])
print("Planted check:", out["planted_s3_check"])
print("\n=== W50P_s0_ph4 (50% distilled): Kept Stage-3 Parents -> layer4.0 cut children ===")
print(f"{'s3':>4} {'cut':>4} {'rd_w':>6} {'rd_vr(rk)':>11} {'wr_wtD':>7} {'pct_u':>6} {'pct_r':>6} {'top10':>15} {'vr_sp(pct)':>12}")
for r in s3_results:
    print(f"{r['s3_ch']:>4} {r['n_cut_of_11']:>2}/11 {r['read_weight_cos']:>6.3f} "
          f"{r['read_vecread_sp']:>5.3f}({r['read_vecread_rank_128']:>3}) "
          f"{r['write_cos_unit_resid_wtD']:>+7.3f} {r['write_pct_unit_vs_rand_cut']:>6.3f} {r['write_pct_raw_vs_rand_cut']:>6.3f} "
          f"{r['top10_cut_matches_in_D']:>15} {r['vecread_sp_D']:>+5.3f}({r['vecread_pct_vs_rand_cut']:.2f})")

print("\n=== W50P_s0_ph4: Top positive layer4.0 Parents -> layer4.1 cut children ===")
for r in l40_results:
    print(f"  l40:{r['l40_ch']:>3} cut={r['n_cut']} | read_w={r['read_weight_cos']:.3f} read_vr={r['read_vecread_sp']:.3f} (rk {r['read_vecread_rank_256']}/256) "
          f"| write_vr_sp={r['write_vecread_sp_D']:+.3f} (pct {r['write_vecread_pct_vs_rand_cut']:.2f})")

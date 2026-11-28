"""Session 8: Shonu's parent theory on neuron 184 (plan approved 2026-11-27, predictions in SESSIONS.md session 8).

Theory: the parent's read stays; its write points toward its CUT children; training only sets each child's share;
the shares may come from the tree.

Object (picked by): full-network layer4.0 inner parents kept by the trained 50% network that lose children, children by
the tree rule tr["parent"] (s5/children.py): 184 (main), then 0, 484, 446, 420 (second row, for T3).
Scale: vecread WRITE profiles (raw cosine, tool metric), all read in ONE dictionary per network (one space: layer4.0 and layer4.1
write into the same 512-channel stream). Run 1 used s4b1: known answer FAILED (rank 184 of 256). Now s4b0 (default). Concepts = vr.shared_entries(A s4b1, W50P s4b1).
Change of a kept parent = profile(trained copy's write, W50P dict) - profile(its full-network write, A dict).
Layer-wide part = mean change over all 256 kept layer4.0 neurons (as session 6 C1); 'resid' = change - mean.

T1: Spearman(resid of 184, each cut child's write profile). Null: all 256 cut layer4.1 neurons; mean of the 4 cut
    children vs 1,000 random 4-sets of cut neurons.
T2: least squares of resid on the 4 cut children's profiles (+ intercept): 4 weights vs ONE common weight on their sum.
    Gain = R2(4) - R2(1). Null: the same for 1,000 random 4-sets of cut neurons.
T3: per parent (5 parents), shares = the 4-weight fit's coefficients; Spearman(shares, child strength from the tree,
    tr["strength"][("m", 7)], weights + generic input) over all cut children. Null: shares shuffled inside each parent.
Planted: resid + one cut child's profile (scaled to resid's norm): T1 must rank it first, T2 must give it the largest share.
Read-only. Output: neurons/out/s8/write_theory.json (small)."""
import json
import os
import sys

import numpy as np
from scipy.stats import rankdata, spearmanr

CLEAN = "/Users/shonusengupta/Cale_Experimentation/research/clean"
sys.path.insert(0, os.path.join(CLEAN, "vecread"))
import torch  # noqa: E402
import nets  # noqa: E402
import vecread as vr  # noqa: E402

OUT = os.path.join(CLEAN, "neurons/out/s8")
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(8)

s = torch.load(os.path.join(CLEAN, "neuron/results/coarse/r18/distill_whole/W50P_s0_ph4_scores.pt"),
               map_location="cpu", weights_only=False)
kin40 = list(map(int, s["kept"]["inner"][3][0]))
kin41 = list(map(int, s["kept"]["inner"][3][1]))
cut41 = [c for c in range(512) if c not in kin41]
d = torch.load(os.path.join(CLEAN, "distill/tree/out/cache_r18_724b03416e.pt"), weights_only=False)
tr = d["tr"]; names, par = tr["names"], tr["parent"]
kids = {}
for g, p in par.items():
    if p >= 0 and names[p][0] == "m" and names[p][1] == 6 and names[g][0] == "m" and names[g][1] == 7:
        kids.setdefault(names[p][2], []).append(names[g][2])
strength41 = tr["strength"][("m", 7)].numpy()

PARENTS = [184, 0, 484, 446, 420]
CUTK = {p: sorted(c for c in kids[p] if c not in kin41) for p in PARENTS}
assert CUTK[184] == [17, 116, 143, 500], CUTK[184]
assert kin40.index(184) == 90 and all(p in kin40 for p in PARENTS)

A, P = nets.load("A"), nets.load("W50P")
SPACE = sys.argv[1] if len(sys.argv) > 1 else "s4b0"   # space for layer4.0 writes; s4b1 failed the known answer (run 1)
SPLIT = "split" in sys.argv     # run 4 (advisor): each write in its own space: layer4.0 in s4b0, layer4.1 in s4b1
dA, dP = vr.Dictionary(SPACE, net="A"), vr.Dictionary(SPACE, net="W50P")
dA1, dP1 = (vr.Dictionary("s4b1", net="A"), vr.Dictionary("s4b1", net="W50P")) if SPLIT else (dA, dP)
K = vr.shared_entries(dA, dP)
if SPLIT:
    K1 = set(vr.shared_entries(dA1, dP1)) & set(vr.shared_entries(dA, dA1))
    K = [k for k in K if k in K1]


def wprof(dic, V, keys=None):
    """Raw-cosine write profile (tool metric for writes) of rows of V over the shared keys K."""
    D = dic.metric(dic.D, vr.METRIC["write"] == "whitened")
    D = D / np.linalg.norm(D, axis=1, keepdims=True)
    pos = {int(k): i for i, k in enumerate(dic.key)}
    D = D[[pos[k] for k in (K if keys is None else keys)]]
    U = np.atleast_2d(np.asarray(V, float))
    return (U / np.linalg.norm(U, axis=1, keepdims=True)) @ D.T


def sp(a, B):
    ra = rankdata(a); ra = (ra - ra.mean()) / np.linalg.norm(ra - ra.mean())
    RB = np.apply_along_axis(rankdata, 1, np.atleast_2d(B)); RB = RB - RB.mean(1, keepdims=True)
    return (RB / np.linalg.norm(RB, axis=1, keepdims=True)) @ ra


def r2(y, X):
    X1 = np.column_stack([np.ones(len(y)), X])
    b, *_ = np.linalg.lstsq(X1, y, rcond=None)
    e = y - X1 @ b
    return 1 - e @ e / ((y - y.mean()) @ (y - y.mean())), b[1:]


def gain(y, C):
    """R2 with one weight per child minus R2 with one common weight on their sum."""
    rk, b = r2(y, C.T)
    r1, _ = r2(y, C.sum(0)[:, None])
    return rk, r1, rk - r1, b


WA40, WP40 = nets.writes(A, "s4b0"), nets.writes(P, "s4b0")          # (512, 512), (256, 256)
WA41 = nets.writes(A, "s4b1")                                         # (512, 512)
CENTER = "center" in sys.argv          # tool fix after run 2's planted T1 = rank 2: remove the layer's common profile
PA40, PP40, PA41 = wprof(dA, WA40), wprof(dP, WP40), wprof(dA1, WA41)
if CENTER:
    PA40, PP40, PA41 = PA40 - PA40.mean(0), PP40 - PP40.mean(0), PA41 - PA41.mean(0)
SH = PP40 - PA40[kin40]                                               # change of every kept layer4.0 neuron
mean_sh = SH.mean(0)
out = {"n_concepts": len(K), "cut_children": {str(p): CUTK[p] for p in PARENTS}}

# known answer: 184's write finds trained 184 (channel 90) among the 256 trained layer4.0 writes
kr = sp(PA40[184], PP40)
out["known_answer_rank_of_256"] = int((kr > kr[90]).sum() + 1)
out["known_answer_rho"] = round(float(kr[90]), 3)
WP41 = nets.writes(P, "s4b1")
PP41 = wprof(dP1, WP41)
if CENTER:
    PP41 = PP41 - PP41.mean(0)
kr41 = [int((sp(PA41[c], PP41) > sp(PA41[c], PP41[[j]])[0]).sum() + 1) for j, c in enumerate(kin41)]
out["known_answer_layer41_median_rank_of_256"] = float(np.median(kr41))
out["known_answer_layer41_top1"] = float(np.mean(np.array(kr41) == 1))
out["space"] = SPACE + ("+s4b1 for layer4.1" if SPLIT else "")
kst = list(map(int, s["kept"]["stream"][3]))
out["stream_ch242_kept"] = 242 in kst
out["stream_ch392_kept"] = 392 in kst
out["rho_184change_vs_mean_change"] = round(float(sp(SH[90], mean_sh[None])[0]), 3)

sets = np.array([rng.choice(cut41, 4, replace=False) for _ in range(1000)])


def t1(res, cutk):
    c_all = sp(res, PA41); null = c_all[cut41]
    mean_v = float(sp(res, PA41[cutk].mean(0))[0])
    nullm = np.array([sp(res, PA41[st].mean(0))[0] for st in sets])
    return {"null_cut_5_50_95": [round(float(np.percentile(null, q)), 3) for q in (5, 50, 95)],
            "kids": {c: (round(float(c_all[c]), 3), int((null > c_all[c]).sum() + 1)) for c in cutk},
            "mean_cut": (round(mean_v, 3), float((nullm < mean_v).mean()))}


def t2(res, cutk):
    rk, r1, g, b = gain(res, PA41[cutk])
    ng = np.array([gain(res, PA41[st])[2] for st in sets])
    nr1 = np.array([gain(res, PA41[st])[1] for st in sets])
    return {"R2_k": round(float(rk), 3), "R2_common": round(float(r1), 3), "gain": round(float(g), 3),
            "gain_pct_vs_random": float((ng < g).mean()), "R2_common_pct_vs_random": float((nr1 < r1).mean()),
            "shares": {c: round(float(x), 3) for c, x in zip(cutk, b)}}


res184 = SH[90] - mean_sh
out["T1_raw_change"] = t1(SH[90], CUTK[184])
out["T1"] = t1(res184, CUTK[184])
out["T2"] = t2(res184, CUTK[184])

# planted: add cut child 116's profile at resid's norm
pl = res184 + PA41[116] * np.linalg.norm(res184) / np.linalg.norm(PA41[116])
pt1, pt2 = t1(pl, CUTK[184]), t2(pl, CUTK[184])
out["planted_116"] = {"T1_rank_among_cut": pt1["kids"][116][1],
                      "T2_largest_share": max(pt2["shares"], key=pt2["shares"].get)}

plant = {}
for f in (0.5, 1.0, 2.0):
    rk = []
    for c in rng.choice(cut41, 20, replace=False):
        q = res184 + f * PA41[c] * np.linalg.norm(res184) / np.linalg.norm(PA41[c])
        ca = sp(q, PA41); nl = ca[cut41]
        rk.append(int((nl > ca[c]).sum() + 1))
    plant[str(f)] = {"median_rank_of_256": float(np.median(rk)), "share_rank1": float(np.mean(np.array(rk) == 1))}
out["planted_random20"] = plant

# T3: shares against tree strength over all cut children of the 5 parents
rows = []
for p in PARENTS:
    resp = SH[kin40.index(p)] - mean_sh
    _, _, _, b = gain(resp, PA41[CUTK[p]])
    out.setdefault("T3_per_parent", {})[str(p)] = {"T1": t1(resp, CUTK[p])["mean_cut"],
                                                    "shares": {c: round(float(x), 3) for c, x in zip(CUTK[p], b)}}
    rows += [(p, c, float(x), float(strength41[c])) for c, x in zip(CUTK[p], b)]
sh = np.array([r[2] for r in rows]); st = np.array([r[3] for r in rows]); grp = np.array([r[0] for r in rows])
rho = float(spearmanr(sh, st)[0])
null = []
for _ in range(2000):
    x = sh.copy()
    for p in PARENTS:
        m = grp == p; x[m] = rng.permutation(x[m])
    null.append(spearmanr(x, st)[0])
null = np.array(null)
out["T3"] = {"n_children": len(rows), "rho_shares_vs_strength": round(rho, 3),
             "null_2.5_97.5": [round(float(np.percentile(null, q)), 3) for q in (2.5, 97.5)],
             "pct": float((null < rho).mean())}

json.dump(out, open(os.path.join(OUT, f"write_theory_{SPACE}{'_split' if SPLIT else ''}{'_center' if CENTER else ''}.json"), "w"), indent=1, default=str)
print(json.dumps(out, indent=1, default=str))

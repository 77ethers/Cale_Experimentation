"""Session 6: vecread on the 7 children of neuron 184, against the shift from neuron 184's read to trained 184's read.
Read-only: saved weights + saved vecread dictionaries. Prediction first: SESSIONS.md, session 6 (P1, P2).

Object (picked by): neuron 184 = full network layer4.0 inner ch 184. Children = the tree rule tr["parent"]
(s5/children.py): layer4.1 inner 17, 116, 143, 226, 237, 463, 500. Cut in the trained 50% network: 17, 116, 143, 500.
Profiles = vecread read profiles (z vs random reads, whitened pattern), concepts shared by the s3k and s4k dictionaries.
Null for each child: all layer4.1 inner neurons the trained 50% network cuts (256). Mean of 4 cut children: 1,000
random sets of 4 cut neurons. Output: neurons/out/s6/children_read.json + printed tables."""
import json, os, sys
import numpy as np
from scipy.stats import rankdata, spearmanr
CLEAN = "/Users/shonusengupta/Cale_Experimentation/research/clean"
sys.path.insert(0, os.path.join(CLEAN, "vecread"))
import torch
import compare as C, vecread as vr

KIDS = [17, 116, 143, 226, 237, 463, 500]
CUT, KEPT = [17, 116, 143, 500], [226, 237, 463]
s = torch.load(os.path.join(CLEAN, "neuron/results/coarse/r18/distill_whole/W50P_s0_ph4_scores.pt"),
               map_location="cpu", weights_only=False)
kin41 = list(map(int, s["kept"]["inner"][3][1]))
assert all(c not in kin41 for c in CUT) and all(c in kin41 for c in KEPT), "kept sets differ from DEFINITIONS"
cut_all = [c for c in range(512) if c not in kin41]

dA3, dP3, dA4, dAw = C.dic("A", "read"), C.dic("W50P", "read"), C.dic("A", "read41"), C.dic("A", "write")
grp = lambda d: {int(k): set(g.tolist()) for k, g, ok in zip(d.key, d.groups, d.kept) if ok}
g3, g4, gw = grp(dA3), grp(dA4), grp(dAw)
K = [k for k in vr.shared_entries(dA3, dP3) if k in g4 and g4[k] == g3[k]]
Kw = [k for k in K if k in gw and gw[k] == g3[k]]
name = {int(k): (n, c) for k, n, c in zip(dA3.key, dA3.names, dA3.cat)}


def zprof(dic, V, keys, kind="read"):
    """Raw tool-metric profile (read: z vs random reads; write: raw cosine) of rows of V over keys."""
    whiten = vr.METRIC[kind]
    D = dic.metric(dic.D, whiten); D = D / np.linalg.norm(D, axis=1, keepdims=True)
    pos = {int(k): i for i, k in enumerate(dic.key)}
    D = D[[pos[k] for k in keys]]
    V = np.atleast_2d(np.asarray(V, float))
    U = dic.metric(V @ dic.cov.T if kind == "read" else V, whiten)
    S = (U / np.linalg.norm(U, axis=1, keepdims=True)) @ D.T
    if kind == "read":
        m, sd = dic.read_null(whiten)
        kp = {int(k): i for i, k in enumerate(dic.key[dic.kept])}
        idx = [kp[k] for k in keys]
        S = (S - m[idx]) / sd[idx]
    return S


def sp(a, B):
    """Spearman of vector a with each row of B."""
    ra = rankdata(a); ra = (ra - ra.mean()) / np.linalg.norm(ra - ra.mean())
    RB = np.apply_along_axis(rankdata, 1, np.atleast_2d(B)); RB = RB - RB.mean(1, keepdims=True)
    return (RB / np.linalg.norm(RB, axis=1, keepdims=True)) @ ra


p184 = zprof(dA3, C.vecs("A")["read"][184], K)[0]
pT = zprof(dP3, C.vecs("W50P")["read"][90], K)[0]
shift = pT - p184
R41 = zprof(dA4, C.vecs("A")["read41"], K)            # all 512 layer4.1 reads
w184 = zprof(dAw, C.vecs("A")["write"][184], Kw, "write")[0]
R41w = zprof(dA4, C.vecs("A")["read41"], Kw)

out = {"n_concepts": len(K), "n_concepts_write": len(Kw), "check_184_vs_trained": float(spearmanr(p184, pT)[0])}
rows = {}
for tag, ref in (("shift", shift), ("read184", p184), ("readT184", pT)):
    c_all = sp(ref, R41)
    null = c_all[cut_all]
    rows[tag] = c_all
    out[tag] = {"null_cut_median": float(np.median(null)), "null_cut_95": float(np.percentile(null, 95)),
                "null_cut_5": float(np.percentile(null, 5)),
                "kids": {c: {"rho": round(float(c_all[c]), 3),
                             "rank_among_cut": int((null > c_all[c]).sum() + 1)} for c in KIDS}}
    rng = np.random.default_rng(6)
    sets = np.array([rng.choice(cut_all, 4, replace=False) for _ in range(1000)])
    nullm = np.array([sp(ref, R41[st].mean(0))[0] for st in sets])
    for nm, grpk in (("mean_cut4", CUT), ("mean_kept3", KEPT)):
        v = float(sp(ref, R41[grpk].mean(0))[0])
        out[tag][nm] = {"rho": round(v, 3), "pct_vs_random4": float((nullm < v).mean())}
cw = sp(w184, R41w)
out["write184"] = {"null_all_median": float(np.median(cw)), "null_all_95": float(np.percentile(cw, 95)),
                   "kids": {c: {"rho": round(float(cw[c]), 3), "rank_among_512": int((cw > cw[c]).sum() + 1)}
                            for c in KIDS}}

# concept table: the 15 largest gains and losses of the shift, each child's z on them
o = np.argsort(-shift)
tab = []
for i in list(o[:15]) + list(o[::-1][:15]):
    k = K[i]
    tab.append({"concept": name[k][0], "cat": name[k][1], "184": round(float(p184[i]), 2), "T184": round(float(pT[i]), 2),
                "shift": round(float(shift[i]), 2), **{str(c): round(float(R41[c, i]), 2) for c in KIDS}})
out["shift_table"] = tab
cards = {}
for c in KIDS:
    oo = np.argsort(-R41[c])
    cards[c] = {"up": [(name[K[i]][0], round(float(R41[c, i]), 2)) for i in oo[:12]],
                "down": [(name[K[i]][0], round(float(R41[c, i]), 2)) for i in oo[::-1][:12]]}
out["child_cards"] = cards
json.dump(out, open(os.path.join(CLEAN, "neurons/out/s6/children_read.json"), "w"), indent=1)

print("concepts", len(K), "| write concepts", len(Kw), "| 184 vs trained 184 Spearman %.3f" % out["check_184_vs_trained"])
for tag in ("shift", "read184", "readT184"):
    r = out[tag]
    print("\n== child read vs %s | null (256 cut neurons): 5th %.3f median %.3f 95th %.3f" %
          (tag, r["null_cut_5"], r["null_cut_median"], r["null_cut_95"]))
    for c in KIDS:
        print("  child %3d %-4s rho %6.3f  rank among 256 cut: %d" % (c, "cut" if c in CUT else "kept", r["kids"][c]["rho"], r["kids"][c]["rank_among_cut"]))
    print("  mean of 4 cut: rho %.3f, above %.1f%% of random 4-sets | mean of 3 kept: rho %.3f, above %.1f%%" %
          (r["mean_cut4"]["rho"], 100 * r["mean_cut4"]["pct_vs_random4"], r["mean_kept3"]["rho"], 100 * r["mean_kept3"]["pct_vs_random4"]))
r = out["write184"]
print("\n== child read vs 184's WRITE | all 512: median %.3f 95th %.3f" % (r["null_all_median"], r["null_all_95"]))
for c in KIDS:
    print("  child %3d rho %6.3f rank %d / 512" % (c, r["kids"][c]["rho"], r["kids"][c]["rank_among_512"]))
print("\n== shift table (z): concept | 184 | trained | shift |", " ".join("c%d" % c for c in KIDS))
for t in tab:
    print("  %-26s %5.2f %5.2f %5.2f |" % (t["concept"][:26], t["184"], t["T184"], t["shift"]), " ".join("%5.1f" % t[str(c)] for c in KIDS))
print("\n== child cards (top 12 up / down)")
for c in KIDS:
    print("  child %d (%s) UP:" % (c, "cut" if c in CUT else "kept"), ", ".join("%s %.1f" % x for x in cards[c]["up"]))
    print("     DOWN:", ", ".join("%s %.1f" % x for x in cards[c]["down"]))

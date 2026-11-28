"""Session 6 controls (read-only, saved weights + dictionaries).
C1: is trained 184's shift its own, or shared by all kept layer4.0 neurons? Rerun P1 on the shift with the mean removed.
C2: can the cross-space scale see a tree link? For every layer4.0 parent and its tr["parent"] children in layer4.1,
    rank the child's s4k read against the parent's s4b0 write among all 512 layer4.1 reads. Chance median ~256.
C3: kept children 226, 237, 463 against their trained copies (read41).
C4: P2 rows with each child's score as a percentile among all 512 layer4.1 reads (base rate removed)."""
import json, os, sys
import numpy as np
CLEAN = "/Users/shonusengupta/Cale_Experimentation/research/clean"
sys.path.insert(0, os.path.join(CLEAN, "neurons/s6"))
sys.argv = ["x"]
import children_read as R          # reuses its profiles (runs it once; prints its tables to /dev/null below)
import torch
C, vr = R.C, R.vr
s = R.s
kin40 = list(map(int, s["kept"]["inner"][3][0]))
out = {}

# C1
PA = R.zprof(R.dA3, C.vecs("A")["read"][kin40], R.K)
PT = R.zprof(R.dP3, C.vecs("W50P")["read"], R.K)          # trained index j = copy of kin40[j]
SH = PT - PA
i184 = kin40.index(184)
mean_sh = SH.mean(0)
own = SH[i184]
rho_mean = float(R.sp(own, mean_sh[None])[0])
others = np.delete(SH, i184, 0)
rho_others = R.sp(own, others)
resid = own - mean_sh
c_all = R.sp(resid, R.R41); null = c_all[R.cut_all]
out["C1"] = {"rho_184shift_vs_mean_shift": round(rho_mean, 3),
             "rho_184shift_vs_other_shifts_median": round(float(np.median(rho_others)), 3),
             "resid_null_cut": [round(float(np.percentile(null, q)), 3) for q in (5, 50, 95)],
             "resid_kids": {c: (round(float(c_all[c]), 3), int((null > c_all[c]).sum() + 1)) for c in R.KIDS}}
rng = np.random.default_rng(6)
sets = np.array([rng.choice(R.cut_all, 4, replace=False) for _ in range(1000)])
nullm = np.array([R.sp(resid, R.R41[st].mean(0))[0] for st in sets])
v = float(R.sp(resid, R.R41[R.CUT].mean(0))[0]); out["C1"]["resid_mean_cut4"] = (round(v, 3), float((nullm < v).mean()))
v = float(R.sp(resid, R.R41[R.KEPT].mean(0))[0]); out["C1"]["resid_mean_kept3"] = (round(v, 3), float((nullm < v).mean()))

# C2
d = torch.load(os.path.join(CLEAN, "distill/tree/out/cache_r18_724b03416e.pt"), weights_only=False)
tr = d["tr"]; names, par = tr["names"], tr["parent"]
W40 = R.zprof(R.dAw, C.vecs("A")["write"], R.Kw, "write")      # all 512 layer4.0 writes
RB = np.apply_along_axis(lambda x: (x - x.mean()), 1, np.apply_along_axis(__import__("scipy.stats").stats.rankdata, 1, R.R41w))
RB /= np.linalg.norm(RB, axis=1, keepdims=True)
RW = np.apply_along_axis(lambda x: (x - x.mean()), 1, np.apply_along_axis(__import__("scipy.stats").stats.rankdata, 1, W40))
RW /= np.linalg.norm(RW, axis=1, keepdims=True)
S = RW @ RB.T                                                  # (512 parents' writes, 512 layer4.1 reads)
ranks = []
for g, p in par.items():
    if p < 0:
        continue
    cn, pn = names[g], names[p]
    if cn[0] == "m" and cn[1] == 7 and pn[0] == "m" and pn[1] == 6:
        row = S[pn[2]]
        ranks.append(int((row > row[cn[2]]).sum() + 1))
ranks = np.array(ranks)
out["C2"] = {"n_links": len(ranks), "median_rank_of_512": float(np.median(ranks)), "share_top10pct": float((ranks <= 51).mean()),
             "clarity_kids": {c: round(float(tr["clarity"][tr["gid"][("m", 7, c)]]), 3) for c in R.KIDS}}

# C3
out["C3"] = {c: C.match(("A", c), ("W50P", R.kin41.index(c)), kinds=("read41",))["read41"] for c in R.KEPT}

# C4
pct = lambda c, i: float((R.R41[:, i] < R.R41[c, i]).mean())
o = np.argsort(-R.shift)
rows = []
for i in list(o[:15]) + list(o[::-1][:15]):
    rows.append([R.name[R.K[i]][0], round(float(R.shift[i]), 2)] + [round(pct(c, i), 2) for c in R.KIDS])
out["C4"] = rows
json.dump(out, open(os.path.join(CLEAN, "neurons/out/s6/controls.json"), "w"), indent=1, default=str)
print("C1", json.dumps(out["C1"]))
print("C2", json.dumps(out["C2"]))
print("C3", json.dumps(out["C3"]))
print("C4 concept | shift | percentile among 512 layer4.1 reads for", R.KIDS)
for r in rows:
    print("  %-24s %5.2f |" % (r[0][:24], r[1]), " ".join("%4.2f" % x for x in r[2:]))

"""Second checks of the shared concept scale (2026-11-27, after review of cards_nets.py).

C3 Retrieval: for each matched pair (A ch k and its known copy in the other net), the rank of the copy among ALL
   vectors of the other net by profile Spearman (1 = the copy is the best match). Chance median rank = n / 2.
     A layer4.0 inner vs W95's own copies (486) and vs W50P's own copies (256)
C4 Positive control for every net (incl. the random starts W50R and W5): the output layer is shared by all nets. Head row c of A against head
   row c of the other net, read on s4b1 (write kind, final ReLU ignored as in demo_head.py). Pairing is by output
   index only; no class name, no photo selection. 200 rows (seeded), candidates = all 1,000 rows.
Output: results/checks_nets.json. Usage: python checks_nets.py
"""
import json
import os

import numpy as np
import cards_nets as CN
import nets
import vecread as vr

RNG = np.random.default_rng(31)


def profiles(dic, V, kind, keys):
    return vr.ranked_profiles(dic, V, kind, keys)


def ranks(Pa, Pb, pairs):
    """Rank of b's true partner among all rows of Pb, for each (row of Pa, row of Pb) pair."""
    C = Pa @ Pb.T
    r = [int((C[i] > C[i, j]).sum()) + 1 for i, j in pairs]
    return {"n": len(r), "n_candidates": int(Pb.shape[0]), "top1_share": round(float(np.mean(np.array(r) == 1)), 3),
            "top5_share": round(float(np.mean(np.array(r) <= 5)), 3), "median_rank": float(np.median(r)),
            "spearman_true_median": round(float(np.median([C[i, j] for i, j in pairs])), 3)}


def main():
    out = {}
    M = {n: nets.load(n) for n in CN.NETS}
    V = {n: {"write": nets.writes(m, "s4b0"), "read": nets.reads(m)} for n, m in M.items()}
    # C3
    c3 = {}
    dic = {n: {k: vr.Dictionary(CN.SPACE[k], net=n) for k in CN.SPACE} for n in CN.NETS}
    for n in ("W95", "W50P"):
        kept = CN.p_kept(n)
        for kind in ("write", "read"):
            keys = vr.shared_entries(dic["A"][kind], dic[n][kind])
            c3[f"{kind} A->{n} own copy"] = ranks(profiles(dic["A"][kind], V["A"][kind], kind, keys),
                                                 profiles(dic[n][kind], V[n][kind], kind, keys),
                                                 [(a, j) for j, a in enumerate(kept)])
    out["C3_retrieval"] = c3
    print(json.dumps(c3, indent=1), flush=True)
    # C4
    c4 = {}
    rows = sorted(RNG.choice(1000, 200, replace=False).tolist())
    dA = vr.Dictionary("s4b1", net="A")
    for n in CN.NETS:
        dN = vr.Dictionary("s4b1", net=n)
        keys = vr.shared_entries(dA, dN)
        Pa = profiles(dA, M["A"].fc.weight.numpy()[rows], "write", keys)
        Pn = profiles(dN, M[n].fc.weight.numpy(), "write", keys)
        c4[f"head A->{n}"] = ranks(Pa, Pn, list(enumerate(rows)))
    out["C4_head_rows_s4b1"] = c4
    print(json.dumps(c4, indent=1), flush=True)
    json.dump(out, open(os.path.join(vr.RES, "checks_nets.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

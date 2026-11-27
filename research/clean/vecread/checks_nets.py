"""Second checks of the shared concept scale (2026-11-27, after review of cards_nets.py).

C1 v2's unmerged layer4.0 nodes carry A's exact read and write (assert), and their index is right.
C2 Do the concept directions themselves move between A and v2? v2's stream is in A's channel order (stream not cut),
   so the same entry's direction can be compared directly: cosine of A's and v2's direction, per space.
C3 Retrieval: for each matched pair (A ch k and its known copy in the other net), the rank of the copy among ALL
   vectors of the other net by profile Spearman (1 = the copy is the best match). Chance median rank = n / 2.
     A layer4.0 inner vs W50P's own copies (256), A vs v2 unmerged nodes (107; candidates: all 256 v2 nodes)
C4 Positive control for every net (incl. W50R): the output layer is shared by all nets. Head row c of A against head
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
    G6 = CN.v2_groups()
    singles = [(i, M_[0]) for i, M_ in enumerate(G6) if len(M_) == 1]
    # C1
    for kind in ("write", "read"):
        d = max(float(np.abs(V["v2"][kind][i] - V["A"][kind][a]).max()) for i, a in singles)
        assert d < 1e-5, (kind, d)
    out["C1_single_nodes_equal_A"] = {"n": len(singles), "max_abs_diff_ok": True}
    # C2
    c2 = {}
    for space in ("s3", "s3k", "s4b0", "s4b1"):
        dA, dV = vr.Dictionary(space, net="A"), vr.Dictionary(space, net="v2")
        keys = vr.shared_entries(dA, dV)
        pa, pv = {int(k): i for i, k in enumerate(dA.key)}, {int(k): i for i, k in enumerate(dV.key)}
        cs = [float(dA.D[pa[k]] @ dV.D[pv[k]] / np.linalg.norm(dA.D[pa[k]]) / np.linalg.norm(dV.D[pv[k]])) for k in keys]
        Ua = dA.D[[pa[k] for k in keys]]
        Ua = Ua / np.linalg.norm(Ua, axis=1, keepdims=True)
        Uv = dV.D[[pv[k] for k in keys]]
        Uv = Uv / np.linalg.norm(Uv, axis=1, keepdims=True)
        self_top = float(np.mean(np.argmax(Ua @ Uv.T, axis=1) == np.arange(len(keys))))
        c2[space] = {"shared": len(keys), "cos_same_entry_5th_median_95th": [round(float(np.percentile(cs, q)), 3) for q in (5, 50, 95)],
                     "A_entry_finds_own_v2_entry_top1": round(self_top, 3)}
    out["C2_direction_A_vs_v2_raw_cosine"] = c2
    print(json.dumps(c2, indent=1), flush=True)
    # C3
    c3 = {}
    dic = {n: {k: vr.Dictionary(CN.SPACE[k], net=n) for k in CN.SPACE} for n in CN.NETS}
    kept = CN.w50p_kept()
    for kind in ("write", "read"):
        keys = vr.shared_entries(dic["A"][kind], dic["W50P"][kind])
        c3[f"{kind} A->W50P own copy"] = ranks(profiles(dic["A"][kind], V["A"][kind], kind, keys),
                                              profiles(dic["W50P"][kind], V["W50P"][kind], kind, keys),
                                              [(a, j) for j, a in enumerate(kept)])
        keys = vr.shared_entries(dic["A"][kind], dic["v2"][kind])
        c3[f"{kind} A->v2 unmerged node"] = ranks(profiles(dic["A"][kind], V["A"][kind], kind, keys),
                                                 profiles(dic["v2"][kind], V["v2"][kind], kind, keys),
                                                 [(a, i) for i, a in singles])
    out["C3_retrieval"] = c3
    print(json.dumps(c3, indent=1), flush=True)
    # C4
    c4 = {}
    rows = sorted(RNG.choice(1000, 200, replace=False).tolist())
    dA = vr.Dictionary("s4b1", net="A")
    for n in ("A", "v2", "W50P", "W50R"):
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

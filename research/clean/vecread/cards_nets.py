"""Cross-network check and the neuron-study cards (plan of 2026-11-27, checks written before the run).

Each vector is read in its OWN network's dictionary; two vectors are compared by the rank correlation (Spearman) of
their concept-score profiles over the entries kept in both networks (vecread.compare_nets). No channel map is used.

Vectors (layer4.0 inner neurons, nets.py): write = conv2 column x bn2 scale, 3 x 3 summed (space s4b0, raw cosine);
read = conv1 row x bn1 scale (space s3k, whitened pattern, hub z).

Checks:
  known answer   a vector against itself in A (must be 1.0)
  floor          1,000 mismatched pairs: random neuron i of net 1 against random neuron j of net 2 (5th / median / 95th)
  matched        pairs that are known to be the SAME channel, one tool step apart:
                   A ch k against W50P's own copy of ch k (all 256 kept inner channels; a trained change)
                   A ch k against v2's single (unmerged) node k (same weights; only the upstream stream changed)
Objects (neurons/SESSIONS.md): X = A ch 184, Z = v2 node holding ch 184 (group [184, 300]), P90 = W50P_s0_ph4's copy of
ch 184, Y139 = W50R_s0 ch 139 (best firing match of X, session 1; a random-start channel, session 3).
Output: results/neuron_study_cards.md and .json. Usage: python cards_nets.py
"""
import json
import os
import sys

import numpy as np
import torch

import nets
import vecread as vr

RNG = np.random.default_rng(27)
NETS = ("A", "v2", "W50P", "W50R")
SPACE = {"write": "s4b0", "read": "s3k"}


def v2_groups():
    for p in ("distill", "distill/tree", "distill/fanout"):
        sys.path.insert(0, os.path.join(nets.CLEAN, p))
    import build as TB
    import board
    A = board.r18_A().cpu().eval()
    d = torch.load(os.path.join(nets.CLEAN, "distill/tree/out/cache_r18_724b03416e.pt"), weights_only=False)
    TB.COARSE_PARENT = False
    TB.WRITE_PARTNER = False
    return TB.r18_groups(A, d["tr"], 0.5)[0][6]                     # block 6 = layer4.0


def w50p_kept():
    s = torch.load(os.path.join(nets.D, f"{nets.STUDENTS['W50P']}_scores.pt"), map_location="cpu", weights_only=False)
    return [int(i) for i in s["kept"]["inner"][3][0]]                # layer4.0 inner: student index -> A channel


def spread(x):
    x = np.asarray(x, float)
    return {"n": int(len(x)), "5th": round(float(np.percentile(x, 5)), 3), "median": round(float(np.median(x)), 3),
            "95th": round(float(np.percentile(x, 95)), 3)}


def main():
    models = {n: nets.load(n) for n in NETS}
    V = {n: {"write": nets.writes(m, "s4b0"), "read": nets.reads(m)} for n, m in models.items()}
    dic, held = {}, {}
    for n in NETS:
        vr.set_net(n)
        dic[n] = {k: vr.Dictionary(SPACE[k], net=n) for k in SPACE}
        held[n] = vr.Held(net=n)
    G6 = v2_groups()
    zi = [i for i, M in enumerate(G6) if 184 in M][0]
    kept = w50p_kept()
    p90 = kept.index(184)
    obj = {"X": ("A", 184), "Z": ("v2", zi), "P90": ("W50P", p90), "Y139": ("W50R", 139)}
    res = {"objects": {k: {"net": n, "index": i} for k, (n, i) in obj.items()} | {"Z_group": G6[zi]}}

    def cmp(n1, i1, n2, i2, kind, keys=None, top=0):
        return vr.compare_nets(dic[n1][kind], V[n1][kind][i1], dic[n2][kind], V[n2][kind][i2], kind, keys=keys, top=top)

    checks = {}
    for kind in ("write", "read"):
        c = {"known_answer_A_A": cmp("A", 184, "A", 184, kind)["spearman"]}
        for n2 in ("v2", "W50P", "W50R"):
            keys = vr.shared_entries(dic["A"][kind], dic[n2][kind])
            sp = [cmp("A", int(RNG.integers(512)), n2, int(RNG.integers(len(V[n2][kind]))), kind, keys)["spearman"]
                  for _ in range(1000)]
            c[f"floor_A_{n2}"] = spread(sp) | {"shared_entries": len(keys)}
        keys = vr.shared_entries(dic["A"][kind], dic["W50P"][kind])
        c["matched_A_W50P_same_channel"] = spread([cmp("A", a, "W50P", j, kind, keys)["spearman"] for j, a in enumerate(kept)])
        keys = vr.shared_entries(dic["A"][kind], dic["v2"][kind])
        singles = [(i, M[0]) for i, M in enumerate(G6) if len(M) == 1]
        c["matched_A_v2_single_nodes"] = spread([cmp("A", a, "v2", i, kind, keys)["spearman"] for i, a in singles])
        checks[kind] = c
        print(kind, json.dumps(c, indent=1), flush=True)
    res["checks"] = checks

    pairs = [("X", "Z"), ("X", "P90"), ("Z", "P90"), ("X", "Y139"), ("P90", "Y139"), ("Z", "Y139")]
    res["pairs"] = {}
    for kind in ("write", "read"):
        for a, b in pairs:
            (n1, i1), (n2, i2) = obj[a], obj[b]
            r = cmp(n1, i1, n2, i2, kind)
            bm = vr.best_matches(dic[n1][kind], V[n1][kind][i1], dic[n2][kind], V[n2][kind], kind)
            res["pairs"][f"{kind} {a}-{b}"] = {k: r[k] for k in ("n_shared", "spearman", "pearson", "top5_shared")} | {
                "rank_of_b_among_net2": bm["order"].index(i2) + 1, "n_net2": len(V[n2][kind]), "net2_top3": bm["top"][:3]}
    res["cards"] = {}
    for name, (n, i) in obj.items():
        for kind in ("write", "read"):
            r = vr.read_vector(dic[n][kind], V[n][kind][i], kind, held=held[n], top=8)
            res["cards"][f"{name} {kind}"] = {k: v for k, v in r.items() if not k.startswith("_")}
    json.dump(res, open(os.path.join(vr.RES, "neuron_study_cards.json"), "w"), indent=1, default=str)
    write_md(res)


def write_md(res):
    L = ["# Neuron-study cards on the shared concept scale (vecread, 2026-11-27)", "",
         "Made by `cards_nets.py`. Each vector is read in its own network's dictionary. A pair is compared by the "
         "Spearman correlation of the two concept-score profiles over the entries kept in both networks.", "",
         "## Objects", "", "| Name | Network | Index |", "|---|---|---|"]
    L += [f"| {k} | {v['net']} | {v['index']} |" for k, v in res["objects"].items() if k != "Z_group"]
    L += ["", f"Z = v2 node holding the A group {res['objects']['Z_group']}.", "", "## Checks (written before the run)", "",
          "| Check | Write (s4b0): 5th / median / 95th | Read (s3k): 5th / median / 95th |", "|---|---|---|"]
    cw, cr = res["checks"]["write"], res["checks"]["read"]
    L.append(f"| Known answer: X against itself in A | {cw['known_answer_A_A']} | {cr['known_answer_A_A']} |")
    for k in cw:
        if k == "known_answer_A_A":
            continue
        f = lambda d: f"{d['5th']} / {d['median']} / {d['95th']} (n {d['n']})"
        L.append(f"| {k.replace('_', ' ')} | {f(cw[k])} | {f(cr[k])} |")
    L += ["", "## Pairs", "", "Rank = where the second neuron falls when ALL neurons of its network are ranked against the first "
          "(1 = best match; chance median = half the count). Rank is the number to quote for one pair; the floors above are wide.", "",
          "| Pair | Write Spearman | Write rank | Read Spearman | Read rank |", "|---|---|---|---|---|"]
    P = res["pairs"]
    for k in [k[6:] for k in P if k.startswith("write ")]:
        w, r = P[f"write {k}"], P[f"read {k}"]
        L.append(f"| {k} | {w['spearman']} | {w['rank_of_b_among_net2']} / {w['n_net2']} | {r['spearman']} | "
                 f"{r['rank_of_b_among_net2']} / {r['n_net2']} |")
    L += ["", "## Cards", "", "Nouns here are Broden concept names: a comparison scale, not a neuron reading "
          "(neuron jobs come from `research/clean/NEURON-CHECKLIST.md`).", ""]
    for k, card in res["cards"].items():
        L.append(vr.card_md(k, card).replace("# ", "### ", 1))
    open(os.path.join(vr.RES, "neuron_study_cards.md"), "w").write("\n".join(L))


if __name__ == "__main__":
    main()

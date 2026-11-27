"""Cross-network check and the neuron-study cards (plan of 2026-11-27, checks written before the run).

Each vector is read in its OWN network's dictionary; two vectors are compared by the rank correlation (Spearman) of
their concept-score profiles over the entries kept in both networks (vecread.compare_nets). No channel map is used.

Vectors (layer4.0 inner neurons, nets.py): write = conv2 column x bn2 scale, 3 x 3 summed (space s4b0, raw cosine);
read = conv1 row x bn1 scale (space s3k, whitened pattern, hub z).

Checks:
  known answer   a vector against itself in A (must be 1.0)
  floor          1,000 mismatched pairs: random neuron i of A against random neuron j of net 2 (5th / median / 95th)
  matched        A ch k against its own trained copy (W95 and W50P started from A's channels; all kept inner channels)
Objects (neurons/SESSIONS.md): X = A ch 184; P95 / P90 = X's trained copies in W95P_s0 / W50P_s0_ph4; Y139 = W50R_s0
ch 139 (best firing match of X, session 1). For W5 (random start, 26 inner channels) X's best matches are listed.
Our calculated builds keep A's stream channels, so their vectors are read in A's dictionary (compare.py).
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
NETS = ("A", "W95", "W50P", "W50R", "W5")
SPACE = {"write": "s4b0", "read": "s3k"}


def p_kept(net="W50P"):
    s = torch.load(os.path.join(nets.D, f"{nets.STUDENTS[net]}_scores.pt"), map_location="cpu", weights_only=False)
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
    kept = {n: p_kept(n) for n in ("W95", "W50P")}
    obj = {"X": ("A", 184), "P95": ("W95", kept["W95"].index(184)), "P90": ("W50P", kept["W50P"].index(184)),
           "Y139": ("W50R", 139)}
    res = {"objects": {k: {"net": n, "index": i} for k, (n, i) in obj.items()}}

    def cmp(n1, i1, n2, i2, kind, keys=None, top=0):
        return vr.compare_nets(dic[n1][kind], V[n1][kind][i1], dic[n2][kind], V[n2][kind][i2], kind, keys=keys, top=top)

    checks = {}
    for kind in ("write", "read"):
        c = {"known_answer_A_A": cmp("A", 184, "A", 184, kind)["spearman"]}
        for n2 in ("W95", "W50P", "W50R", "W5"):
            keys = vr.shared_entries(dic["A"][kind], dic[n2][kind])
            sp = [cmp("A", int(RNG.integers(512)), n2, int(RNG.integers(len(V[n2][kind]))), kind, keys)["spearman"]
                  for _ in range(1000)]
            c[f"floor_A_{n2}"] = spread(sp) | {"shared_entries": len(keys)}
        for n2 in ("W95", "W50P"):
            keys = vr.shared_entries(dic["A"][kind], dic[n2][kind])
            c[f"matched_A_{n2}_same_channel"] = spread([cmp("A", a, n2, j, kind, keys)["spearman"]
                                                       for j, a in enumerate(kept[n2])])
        checks[kind] = c
        print(kind, json.dumps(c, indent=1), flush=True)
    res["checks"] = checks

    pairs = [("X", "P95"), ("X", "P90"), ("X", "Y139"), ("P95", "P90"), ("P90", "Y139")]
    res["pairs"] = {}
    for kind in ("write", "read"):
        for a, b in pairs:
            (n1, i1), (n2, i2) = obj[a], obj[b]
            r = cmp(n1, i1, n2, i2, kind)
            bm = vr.best_matches(dic[n1][kind], V[n1][kind][i1], dic[n2][kind], V[n2][kind], kind)
            res["pairs"][f"{kind} {a}-{b}"] = {k: r[k] for k in ("n_shared", "spearman", "pearson", "top5_shared")} | {
                "rank_of_b_among_net2": bm["order"].index(i2) + 1, "n_net2": len(V[n2][kind]), "net2_top3": bm["top"][:3]}
    res["best_of_X"] = {}
    for n2 in ("W95", "W50P", "W50R", "W5"):
        for kind in ("write", "read"):
            bm = vr.best_matches(dic["A"][kind], V["A"][kind][184], dic[n2][kind], V[n2][kind], kind)
            res["best_of_X"][f"{kind} {n2}"] = bm["top"][:5]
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
    L += [f"| {k} | {v['net']} | {v['index']} |" for k, v in res["objects"].items() ]
    L += ["", "## Checks (written before the run)", "",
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
    L += ["", "## X's best matches in each trained network (channel, Spearman; best first)", "",
          "| Network | Write | Read |", "|---|---|---|"]
    B = res["best_of_X"]
    for n2 in ("W95", "W50P", "W50R", "W5"):
        f = lambda t: ", ".join(f"{j} ({c})" for j, c in t)
        L.append(f"| {n2} | {f(B['write ' + n2])} | {f(B['read ' + n2])} |")
    L += ["", "## Cards", "", "Nouns here are Broden concept names: a comparison scale, not a neuron reading "
          "(neuron jobs come from `research/clean/NEURON-CHECKLIST.md`).", ""]
    for k, card in res["cards"].items():
        L.append(vr.card_md(k, card).replace("# ", "### ", 1))
    open(os.path.join(vr.RES, "neuron_study_cards.md"), "w").write("\n".join(L))


if __name__ == "__main__":
    main()

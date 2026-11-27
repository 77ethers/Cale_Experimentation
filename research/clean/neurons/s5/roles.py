"""Session 5, step 1: tree roles of branch [184, 300] (A layer4.0 inner = block 6). Read-only, saved files."""
import os, sys, torch
CLEAN = "/Users/shonusengupta/Cale_Experimentation/research/clean"
sys.path[:0] = [os.path.join(CLEAN, "distill/tree"), os.path.join(CLEAN, "distill"), CLEAN]
import build as TB
d = torch.load(os.path.join(CLEAN, "distill/tree/out/cache_r18_724b03416e.pt"), weights_only=False)
tr = d["tr"]; names = tr["names"]; gid = tr["gid"]; par = tr["parent"]
def nm(g):
    n = names[g]
    return "stem ch %d" % n[1] if n[0] == "e" else "block %d inner ch %d" % (n[1], n[2])
B = 6
for c in (184, 300):
    g = gid[("m", B, c)]; chain = TB.chains(par, [g])[g]
    print(c, "parent:", nm(par[g]), "| clarity %.2f" % tr["clarity"][g], "| chain:", [nm(a) for a in chain])
P = par[gid[("m", B, 184)]]
sibs = [i for i in range(512) if par[gid[("m", B, i)]] == P]
print("all block-6 children of 184's parent:", sibs)
# v2 groups
import board
A = board.r18_A().cpu().eval()
TB.COARSE_PARENT = False; TB.WRITE_PARTNER = False
G, info = TB.r18_groups(A, tr, 0.5)
print("block 6 cut level:", info[6].get("level"))
for M in G[6]:
    if 184 in M or 300 in M: print("v2 block-6 group:", M)
pn = names[P]
if pn[0] == "m":
    for M in G[pn[1]]:
        if pn[2] in M: print("v2 group holding the parent:", M, "(block %d)" % pn[1])
# W50P_s0_ph4 kept sets
s = torch.load(os.path.join(CLEAN, "neuron/results/coarse/r18/distill_whole/W50P_s0_ph4_scores.pt"), map_location="cpu", weights_only=False)
k = s["kept"]; inner6 = list(map(int, k["inner"][3][0]))
for c in (184, 300) + tuple(sibs):
    print("W50P l4.0 inner ch", c, "kept as student ch", inner6.index(c) if c in inner6 else None)
if pn[0] == "m":
    st, b = divmod(pn[1], 2); kin = list(map(int, k["inner"][st][b]))
    print("W50P parent kept as student ch", kin.index(pn[2]) if pn[2] in kin else None)

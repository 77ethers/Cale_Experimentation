"""Session 5, step 1: children of full-network layer4.0 inner neurons (block 6) in the saved tree, and which
children the trained 50% network cuts. Read-only, saved files. Rule (plan, written first): keep 184 if the trained
50% network cuts some of its children; else take the layer4.0 parent with the most children cut."""
import os, sys, torch
CLEAN = "/Users/shonusengupta/Cale_Experimentation/research/clean"
d = torch.load(os.path.join(CLEAN, "distill/tree/out/cache_r18_724b03416e.pt"), weights_only=False)
tr = d["tr"]; names = tr["names"]; gid = tr["gid"]; par = tr["parent"]
s = torch.load(os.path.join(CLEAN, "neuron/results/coarse/r18/distill_whole/W50P_s0_ph4_scores.pt"),
               map_location="cpu", weights_only=False)
kin = s["kept"]["inner"]          # [stage][block] -> kept full-network channels, in student order


def kept(b, c):
    st, bb = divmod(b, 2)
    k = list(map(int, kin[st][bb]))
    return k.index(c) if c in k else None


kids = {}
for g, p in par.items():
    if p < 0:
        continue
    pn = names[p]
    if pn[0] == "m" and pn[1] == 6:
        kids.setdefault(pn[2], []).append(names[g])

def show(c):
    ch = sorted(kids.get(c, []))
    cut = [n for n in ch if kept(n[1], n[2]) is None]
    print("parent: full network layer4.0 inner neuron %d | kept in trained 50%% as channel %s" % (c, kept(6, c)))
    print("  children:", ["block %d ch %d" % (n[1], n[2]) for n in ch])
    print("  cut in trained 50%%: %d of %d:" % (len(cut), len(ch)), ["block %d ch %d" % (n[1], n[2]) for n in cut])
    return len(cut), len(ch)

print("== neuron 184")
show(184)
print("== layer4.0 inner parents, ranked by children cut in the trained 50% network (parent itself kept)")
rows = []
for c, ch in kids.items():
    if kept(6, c) is None:
        continue
    cut = sum(kept(n[1], n[2]) is None for n in ch)
    rows.append((cut, len(ch), c))
rows.sort(reverse=True)
for cut, n, c in rows[:10]:
    print("  neuron %d: %d of %d children cut" % (c, cut, n))
print("parents with any children:", len(kids), "| of those kept in trained 50%:", len(rows))

# calculated 50% network (page v2 setting, as in roles.py): what happens to 184 and its children
sys.path[:0] = [os.path.join(CLEAN, "distill/tree"), os.path.join(CLEAN, "distill"), CLEAN]
import build as TB, board
A = board.r18_A().cpu().eval()
TB.COARSE_PARENT = False; TB.WRITE_PARTNER = False
G, info = TB.r18_groups(A, tr, 0.5)
ch184 = sorted(n[2] for n in kids[184])
print("== calculated 50% network")
print("  block 6 group holding 184:", [M for M in G[6] if 184 in M])
for M in G[7]:
    hit = [c for c in M if c in ch184]
    if hit:
        print("  block 7 group", M, "holds children", hit)

"""Step 1 (Session 9): Audit parent-child links on real images to separate true positive parents from
double-negative artifacts (like neuron 184), and check which Stage-3 and Stage-4 parents lose children in
oc_ladder (Stage-4-only removal) and W50P_s0_ph4 (50% whole-network distillation).

Read-only. Outputs: research/clean/neurons/out/s9/clean_parents.json"""
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

CLEAN = "/Users/shonusengupta/Cale_Experimentation/research/clean"
for p in ("distill", "distill/tree", "distill/fanout"):
    sys.path.insert(0, os.path.join(CLEAN, p))
import board  # noqa: E402
import build as TB  # noqa: E402

torch.set_grad_enabled(False)
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
OUT = os.path.join(CLEAN, "neurons/out/s9")
os.makedirs(OUT, exist_ok=True)

PX = np.load(os.path.join(CLEAN, "hf/imagenet/val_224.npy"), mmap_mode="r")
ROWS = np.arange(0, 50000, 25)  # 2,000 val photos -> 98,000 cells on 7x7, 392,000 on 14x14
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

# Load tree and W50P_s0_ph4 kept indices
d = torch.load(os.path.join(CLEAN, "distill/tree/out/cache_r18_724b03416e.pt"), weights_only=False)
tr = d["tr"]
names, par = tr["names"], tr["parent"]

sc = torch.load(
    os.path.join(CLEAN, "neuron/results/coarse/r18/distill_whole/W50P_s0_ph4_scores.pt"),
    map_location="cpu",
    weights_only=False,
)
kept_s3_stream = list(map(int, sc["kept"]["stream"][2]))
kept_s4_stream = list(map(int, sc["kept"]["stream"][3]))
kept_40 = list(map(int, sc["kept"]["inner"][3][0]))
kept_41 = list(map(int, sc["kept"]["inner"][3][1]))
kept_40_set, kept_41_set = set(kept_40), set(kept_41)

# Children of layer4.0 parents in layer4.1 (by r18_tree)
kids40 = {}
for g, p in par.items():
    if p >= 0 and names[p][0] == "m" and names[p][1] == 6 and names[g][0] == "m" and names[g][1] == 7:
        kids40.setdefault(names[p][2], []).append(names[g][2])

# Children of layer3.1 (block 5) or layer3.0 (block 4) in layer4.0 (block 6)
kids_s3_tree = {}
for g, p in par.items():
    if p >= 0 and names[g][0] == "m" and names[g][1] == 6:
        kids_s3_tree.setdefault(names[p], []).append(names[g][2])

# oc_ladder s3:69 D lists
oc_D = {}
for n in (11, 64, 192, 384):
    j = json.load(open(os.path.join(CLEAN, f"onecoarse/results/oc_ladder/n{n}/oc_ladder.json")))
    oc_D[n] = j["D"]

# Compute activations on 2,000 val photos
A = board.r18_A().eval().to(DEV)
b0, b1 = A.layer4[0], A.layer4[1]

s3_69_maxpool = []  # max over 3x3 window aligned to 7x7 cells (stride 2, padding 1)
act40 = []
act41 = []
for a in range(0, len(ROWS), 250):
    x = (torch.from_numpy(np.asarray(PX[ROWS[a:a + 250]])).permute(0, 3, 1, 2).float() / 255 - MEAN) / STD
    s3 = A.layer3(A.layer2(A.layer1(A.maxpool(A.relu(A.bn1(A.conv1(x.to(DEV))))))))
    # 3x3 window max of s3[:, 69] matching b0.conv1 (stride=2, padding=1)
    s3_69_win = F.max_pool2d(s3[:, 69:70], kernel_size=3, stride=2, padding=1).flatten(1)  # (N, 49)
    s3_69_maxpool.append(s3_69_win.reshape(-1).cpu())
    h40 = F.relu(b0.bn1(b0.conv1(s3)))  # (N, 512, 7, 7)
    act40.append(h40.permute(0, 2, 3, 1).reshape(-1, 512).cpu())
    h41 = b1.bn1(b1.conv1(b0(s3)))  # pre-ReLU (N, 512, 7, 7), same convention as s7/parent_on.py
    act41.append(h41.permute(0, 2, 3, 1).reshape(-1, 512).cpu())

s3_69_w = torch.cat(s3_69_maxpool)  # (N_cells,)
H40 = torch.cat(act40)  # (N_cells, 512)
H41 = torch.cat(act41)  # (N_cells, 512)

# Weight analysis for layer4.0 -> layer4.1 links (bn2-scaled writes, bn1-scaled reads)
A_cpu = A.cpu()
b0c, b1c = A_cpu.layer4[0], A_cpu.layer4[1]
s2, _ = TB._bn_affine(b0c.bn2)
W40 = (b0c.conv2.weight.sum((2, 3)) * s2[:, None]).numpy()  # (512 stream, 512 inner)
s1, _ = TB._bn_affine(b1c.bn1)
R41 = (b1c.conv1.weight.sum((2, 3)) * s1[:, None]).numpy()  # (512 inner, 512 stream)

# 1. Inspect s3:69
s3_69_top20_thr = float(torch.quantile(s3_69_w, 0.80))
s3_69_on = s3_69_w > s3_69_top20_thr
s3_info = {
    "s3_69_kept_in_W50P": 69 in kept_s3_stream,
    "s3_69_idx_in_W50P": kept_s3_stream.index(69) if 69 in kept_s3_stream else None,
    "s3_69_top20_thresh": round(s3_69_top20_thr, 4),
    "oc_ladder_overlap_with_W50P_cut": {},
    "s3_69_n11_firing": {},
}
for n in (11, 64, 192, 384):
    cut_in_w50 = [c for c in oc_D[n] if c not in kept_40_set]
    s3_info["oc_ladder_overlap_with_W50P_cut"][str(n)] = {
        "n_cut_in_W50P": len(cut_in_w50),
        "n_kept_in_W50P": len(oc_D[n]) - len(cut_in_w50),
    }

# Firing link for s3:69 -> its 11 children (on H40, or pre-ReLU? H40 > 0)
for c in oc_D[11]:
    k = H40[:, c]
    top1 = k >= torch.quantile(k, 0.99)
    # correlation on cells
    r = float(np.corrcoef(s3_69_w.numpy(), k.numpy())[0, 1])
    s3_info["s3_69_n11_firing"][str(c)] = {
        "kept_in_W50P": c in kept_40_set,
        "parent_top20_at_child_top1pct": round(float(s3_69_on[top1].float().mean()), 3),
        "corr_with_window_max": round(r, 3),
    }

# Also check kept Stage-3 stream channels in W50P that are major parents in r18_tree (via block 4/5 -> block 6)
# Wait: in r18_tree, parents of block 6 (layer4.0) are block 4/5 inner neurons or stem, not s3 stream channels.
# Check top Stage-3 stream channels by how many W50P-cut layer4.0 children read them positively!
b0_s1, _ = TB._bn_affine(b0c.bn1)
R40 = (b0c.conv1.weight.sum((2, 3)) * b0_s1[:, None]).numpy()  # (512 layer4.0, 256 s3)

# 2. Audit ALL kept layer4.0 parents with >= 2 cut children in W50P_s0_ph4
rows40 = []
for p in kept_40:
    ch = sorted(kids40.get(p, []))
    cut_ch = [c for c in ch if c not in kept_41_set]
    kept_ch = [c for c in ch if c in kept_41_set]
    if len(cut_ch) < 2:
        continue
    par_vals = H40[:, p]
    par_on = par_vals > 0
    par_rate = float(par_on.float().mean())
    if par_rate < 1e-4:
        continue
    w_col = W40[:, p]
    max_pos_w = float(w_col.max())
    min_neg_w = float(w_col.min())
    top_ch_idx = int(np.argmax(np.abs(w_col)))
    top_ch_val = float(w_col[top_ch_idx])

    # Positive-channel fraction of the R1 weight link to cut children
    pos_link_shares = []
    lifts = []
    on_shares = []
    corrs = []
    child_details = []
    par_np = par_vals.numpy()
    for c in ch:
        k = H41[:, c]
        top1 = k >= torch.quantile(k, 0.99)
        on_top1 = float(par_on[top1].float().mean())
        lift = on_top1 / par_rate
        corr = float(np.corrcoef(par_np, k.numpy())[0, 1])
        parts = R41[c] * w_col  # per stream channel contribution to linear R1 link
        pos_stream_share = float(parts[w_col > 0].sum() / max(parts.sum(), 1e-8))
        if c in cut_ch:
            lifts.append(lift)
            on_shares.append(on_top1)
            corrs.append(corr)
            pos_link_shares.append(pos_stream_share)
        child_details.append({
            "ch": c,
            "cut": c not in kept_41_set,
            "parent_on_top1pct": round(on_top1, 3),
            "lift": round(lift, 2),
            "corr": round(corr, 3),
            "pos_write_link_share": round(pos_stream_share, 2),
            "clarity": round(float(tr["clarity"][tr["gid"][("m", 7, c)]]), 3),
        })

    rows40.append({
        "parent": p,
        "w50p_idx": kept_40.index(p),
        "n_children": len(ch),
        "n_cut": len(cut_ch),
        "n_kept": len(kept_ch),
        "cut_children": cut_ch,
        "kept_children": kept_ch,
        "parent_rate": round(par_rate, 3),
        "top_write_ch": top_ch_idx,
        "top_write_val": round(top_ch_val, 2),
        "top_write_kept_in_W50P": top_ch_idx in kept_s4_stream,
        "mean_lift_cut": round(float(np.mean(lifts)), 2),
        "min_lift_cut": round(float(np.min(lifts)), 2),
        "mean_on_top1_cut": round(float(np.mean(on_shares)), 3),
        "mean_corr_cut": round(float(np.mean(corrs)), 3),
        "mean_pos_write_link_share": round(float(np.mean(pos_link_shares)), 2),
        "children": child_details,
    })

rows40.sort(key=lambda r: (r["mean_corr_cut"], r["mean_lift_cut"]), reverse=True)

out = {
    "s3_69": s3_info,
    "n_layer40_parents_with_2plus_cut": len(rows40),
    "top15_positive_layer40_parents": rows40[:15],
    "bottom5_layer40_parents": rows40[-5:],
    "neuron_184": next((r for r in rows40 if r["parent"] == 184), None),
}
json.dump(out, open(os.path.join(OUT, "clean_parents.json"), "w"), indent=1)

print("=== Stage-3 parent s3:69 ===")
print(json.dumps(s3_info, indent=2))
print(f"\n=== Kept layer4.0 parents with >=2 cut children in W50P ({len(rows40)} total) ===")
print(f"{'parent':>6} {'n_cut/tot':>9} {'rate':>6} {'top_w_ch':>10} {'pos_lnk':>7} {'on@top1':>7} {'lift':>6} {'corr':>7}")
for r in rows40[:15]:
    print(f"{r['parent']:>6} {r['n_cut']:>2}/{r['n_children']:<6} {r['parent_rate']:>6.3f} "
          f"{r['top_write_ch']:>4}({r['top_write_val']:+.2f}) {r['mean_pos_write_link_share']:>7.2f} "
          f"{r['mean_on_top1_cut']:>7.3f} {r['mean_lift_cut']:>6.2f} {r['mean_corr_cut']:>7.3f}")
print("  ...")
for r in rows40[-5:]:
    print(f"{r['parent']:>6} {r['n_cut']:>2}/{r['n_children']:<6} {r['parent_rate']:>6.3f} "
          f"{r['top_write_ch']:>4}({r['top_write_val']:+.2f}) {r['mean_pos_write_link_share']:>7.2f} "
          f"{r['mean_on_top1_cut']:>7.3f} {r['mean_lift_cut']:>6.2f} {r['mean_corr_cut']:>7.3f}")

"""Find verified positive parents kept in W50P_s0_ph4 at both Stage 3 -> layer4.0 and layer4.0 -> layer4.1,
so we don't repeat the double-negative mistake of neuron 184."""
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
ROWS = np.arange(0, 50000, 25)  # 2,000 val photos
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

sc = torch.load(
    os.path.join(CLEAN, "neuron/results/coarse/r18/distill_whole/W50P_s0_ph4_scores.pt"),
    map_location="cpu",
    weights_only=False,
)
kept_s3 = list(map(int, sc["kept"]["stream"][2]))
kept_40 = list(map(int, sc["kept"]["inner"][3][0]))
kept_41 = list(map(int, sc["kept"]["inner"][3][1]))
kept_40_set, kept_41_set = set(kept_40), set(kept_41)

A = board.r18_A().eval().to(DEV)
b0, b1 = A.layer4[0], A.layer4[1]

s3_win_list, h40_list, h41_list = [], [], []
for a in range(0, len(ROWS), 250):
    x = (torch.from_numpy(np.asarray(PX[ROWS[a:a + 250]])).permute(0, 3, 1, 2).float() / 255 - MEAN) / STD
    s3 = A.layer3(A.layer2(A.layer1(A.maxpool(A.relu(A.bn1(A.conv1(x.to(DEV))))))))
    s3_win_list.append(F.max_pool2d(s3, kernel_size=3, stride=2, padding=1).permute(0, 2, 3, 1).reshape(-1, 256).cpu())
    h40 = F.relu(b0.bn1(b0.conv1(s3)))
    h40_list.append(h40.permute(0, 2, 3, 1).reshape(-1, 512).cpu())
    h41 = b1.bn1(b1.conv1(b0(s3)))
    h41_list.append(h41.permute(0, 2, 3, 1).reshape(-1, 512).cpu())

S3W = torch.cat(s3_win_list)  # (98000, 256)
H40 = torch.cat(h40_list)     # (98000, 512)
H41 = torch.cat(h41_list)     # (98000, 512)

A_cpu = A.cpu()
b0c, b1c = A_cpu.layer4[0], A_cpu.layer4[1]
s1_40, _ = TB._bn_affine(b0c.bn1)
s2_40, _ = TB._bn_affine(b0c.bn2)
s1_41, _ = TB._bn_affine(b1c.bn1)
s2_41, _ = TB._bn_affine(b1c.bn2)

# Stage-3 -> layer4.0 score (exact oc_ladder.ranking formula for every s3 channel!)
R40 = b0c.conv1.weight.sum((2, 3)) * s1_40[:, None]  # (512, 256)
V40_norm = (b0c.conv2.weight * s2_40[None, :, None, None]).pow(2).sum((0, 2, 3)).sqrt()
score_s3_40 = R40 * V40_norm[:, None]  # (512 layer4.0, 256 s3)

# For each kept s3 channel, take its top-11 readers in layer4.0 (oc_ladder n=11 rule)
s3_rows = []
# Compare against s3:69 as reference!
for p in kept_s3 + [69]:
    order = torch.argsort(-score_s3_40[:, p])[:11].tolist()
    cut_c = [c for c in order if c not in kept_40_set]
    pv = S3W[:, p]
    thr = torch.quantile(pv, 0.80)
    if float(thr) <= 0:
        continue
    pon = pv > thr
    if float(pon.float().mean()) < 0.05:
        continue
    lifts, corrs = [], []
    for c in order:
        k = H40[:, c]
        top1 = k >= torch.quantile(k, 0.99)
        lifts.append(float(pon[top1].float().mean()) / float(pon.float().mean()))
        corrs.append(float(np.corrcoef(pv.numpy(), k.numpy())[0, 1]))
    s3_rows.append({
        "s3_ch": p,
        "kept_in_W50P": p in kept_s3,
        "n_cut_in_top11": len(cut_c),
        "top11": order,
        "cut_in_top11": cut_c,
        "mean_lift_top11": round(float(np.mean(lifts)), 2),
        "min_lift_top11": round(float(np.min(lifts)), 2),
        "mean_corr_top11": round(float(np.mean(corrs)), 3),
        "top_r1_score": round(float(score_s3_40[order[0], p]), 3),
    })

s3_rows.sort(key=lambda r: (r["n_cut_in_top11"] >= 4, r["mean_corr_top11"]), reverse=True)

# Now check layer4.0 -> layer4.1 using POSITIVE-channel weight link:
# Only channels where layer4.0 writes POSITIVELY can directly excite layer4.1 past ReLU(s4b0)!
W40_sum = b0c.conv2.weight.sum((2, 3)) * s2_40[:, None]  # (512 stream, 512 layer4.0)
R41_sum = b1c.conv1.weight.sum((2, 3)) * s1_41[:, None]  # (512 layer4.1, 512 stream)
V41_norm = (b1c.conv2.weight * s2_41[None, :, None, None]).pow(2).sum((0, 2, 3)).sqrt()

# Positive-only part of W40_sum:
W40_pos = W40_sum.clamp_min(0.0)
pos_link = (R41_sum @ W40_pos) * V41_norm[:, None]  # (512 layer4.1, 512 layer4.0)
# Assign each layer4.1 neuron to its strongest positive-write layer4.0 parent (or rank top-8 per kept parent)
best_pos_p = pos_link.argmax(1)  # (512,)

l40_pos_rows = []
for p in kept_40:
    # Top 8 layer4.1 children by positive-write link (or those whose argmax among all 512 layer4.0 is p)
    kids_arg = [c for c in range(512) if int(best_pos_p[c]) == p]
    cut_arg = [c for c in kids_arg if c not in kept_41_set]
    if len(cut_arg) < 2:
        continue
    pv = H40[:, p]
    pon = pv > 0
    prate = float(pon.float().mean())
    if prate < 0.01:
        continue
    lifts, corrs = [], []
    for c in cut_arg:
        k = H41[:, c]
        top1 = k >= torch.quantile(k, 0.99)
        lifts.append(float(pon[top1].float().mean()) / prate)
        corrs.append(float(np.corrcoef(pv.numpy(), k.numpy())[0, 1]))
    l40_pos_rows.append({
        "parent": p,
        "n_kids_pos_argmax": len(kids_arg),
        "n_cut": len(cut_arg),
        "cut_kids": cut_arg,
        "kept_kids": [c for c in kids_arg if c in kept_41_set],
        "rate": round(prate, 3),
        "mean_lift_cut": round(float(np.mean(lifts)), 2),
        "mean_corr_cut": round(float(np.mean(corrs)), 3),
    })

l40_pos_rows.sort(key=lambda r: (r["mean_corr_cut"], r["mean_lift_cut"]), reverse=True)

out = {"s3_top15": s3_rows[:15], "s3_69": next(r for r in s3_rows if r["s3_ch"] == 69),
       "l40_pos_top15": l40_pos_rows[:15]}
json.dump(out, open(os.path.join(OUT, "true_parents.json"), "w"), indent=1)

print("=== Top kept Stage-3 stream parents (with >=4 cut in top11) + s3:69 ref ===")
for r in s3_rows[:12]:
    print(f"  s3:{r['s3_ch']:>3} kept={str(r['kept_in_W50P']):<5} cut={r['n_cut_in_top11']:>2}/11 "
          f"lift={r['mean_lift_top11']:.2f} (min {r['min_lift_top11']:.2f}) corr={r['mean_corr_top11']:.3f} r1={r['top_r1_score']:.2f}")
r69 = out["s3_69"]
print(f"  [REF s3:69] kept={r69['kept_in_W50P']} cut={r69['n_cut_in_top11']}/11 "
      f"lift={r69['mean_lift_top11']:.2f} corr={r69['mean_corr_top11']:.3f} r1={r69['top_r1_score']:.2f}")

print(f"\n=== Top kept layer4.0 parents by POSITIVE-write link ({len(l40_pos_rows)} with >=2 cut) ===")
for r in l40_pos_rows[:12]:
    print(f"  l40:{r['parent']:>3} cut={r['n_cut']:>2}/{r['n_kids_pos_argmax']:<2} rate={r['rate']:.3f} "
          f"lift={r['mean_lift_cut']:.2f} corr={r['mean_corr_cut']:.3f}")

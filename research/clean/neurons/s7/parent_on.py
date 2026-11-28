"""Session 7: is neuron 184 on when its children fire? All cells of 10,000 READ photos (every 5th val photo).
Also the weight link: child read (conv1 summed 3x3, bn1 scale) . 184 write (conv2 column summed, bn2 scale)."""
import json, os, sys
import numpy as np, torch, torch.nn.functional as F
CLEAN = "/Users/shonusengupta/Cale_Experimentation/research/clean"
for p in ("distill", "distill/tree"):
    sys.path.insert(0, os.path.join(CLEAN, p))
import build as TB, board
torch.set_grad_enabled(False)
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
PX = np.load(os.path.join(CLEAN, "hf/imagenet/val_224.npy"), mmap_mode="r")
READ = np.arange(0, 50000, 5)
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
KIDS = [17, 116, 143, 226, 237, 463, 500]; P = 184
A = board.r18_A().eval().to(DEV); b0, b1 = A.layer4[0], A.layer4[1]
s2, _ = TB._bn_affine(b0.bn2); w = (b0.conv2.weight[:, P].sum((1, 2)) * s2)
s1, _ = TB._bn_affine(b1.bn1); link = (b1.conv1.weight.sum((2, 3)) * s1[:, None]) @ w
rk = (-link).argsort().argsort()
par, kid = [], []
for a in range(0, len(READ), 250):
    x = (torch.from_numpy(np.asarray(PX[READ[a:a + 250]])).permute(0, 3, 1, 2).float() / 255 - MEAN) / STD
    s3 = A.layer3(A.layer2(A.layer1(A.maxpool(A.relu(A.bn1(A.conv1(x.to(DEV))))))))
    par.append(F.relu(b0.bn1(b0.conv1(s3)))[:, P].flatten().cpu())
    kid.append(b1.bn1(b1.conv1(b0(s3)))[:, KIDS].permute(1, 0, 2, 3).flatten(1).cpu())
par = torch.cat(par); kid = torch.cat(kid, 1)
on = par > 0
out = {"parent_rate": round(float(on.float().mean()), 3)}
for j, c in enumerate(KIDS):
    k = kid[j]; top = k >= k.quantile(0.99); bot = k <= k.quantile(0.01)
    out[c] = {"weight_link": round(float(link[c]), 3), "link_rank_of_512": int(rk[c]) + 1,
              "corr_all_cells": round(float(np.corrcoef(par.numpy(), k.numpy())[0, 1]), 3),
              "parent_on_when_child_fires": round(float(on[k > 0].float().mean()), 3),
              "parent_on_child_top1pct": round(float(on[top].float().mean()), 3),
              "parent_on_child_bottom1pct": round(float(on[bot].float().mean()), 3),
              "child_mean_parent_on": round(float(k[on].mean()), 3), "child_mean_parent_off": round(float(k[~on].mean()), 3)}
os.makedirs(os.path.join(CLEAN, "neurons/out/s7"), exist_ok=True)
json.dump(out, open(os.path.join(CLEAN, "neurons/out/s7/_key/parent_on.json"), "w"), indent=1)
print(json.dumps(out, indent=0))

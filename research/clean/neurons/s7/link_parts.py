"""Session 7: which stream channels carry the weight link from neuron 184's write to each child's read."""
import os, sys, torch
CLEAN = "/Users/shonusengupta/Cale_Experimentation/research/clean"
sys.path[:0] = [os.path.join(CLEAN, "distill"), os.path.join(CLEAN, "distill/tree")]
import build as TB, board
A = board.r18_A().eval(); b0, b1 = A.layer4[0], A.layer4[1]
s2, _ = TB._bn_affine(b0.bn2); w = b0.conv2.weight[:, 184].sum((1, 2)) * s2
s1, _ = TB._bn_affine(b1.bn1); R = b1.conv1.weight.sum((2, 3)) * s1[:, None]
o = w.abs().argsort(descending=True)[:6]
print("184 write, largest stream channels:", [(int(c), round(float(w[c]), 3)) for c in o], "| ch237:", round(float(w[237]), 3), "rank", int((w.abs() > w[237].abs()).sum()) + 1)
for k in [17, 116, 143, 226, 237, 463, 500]:
    p = R[k] * w; t = p.argsort(descending=True)[:3]
    print(k, "link", round(float(p.sum()), 2), "| top parts", [(int(c), round(float(p[c]), 2)) for c in t], "| read on ch237", round(float(R[k, 237]), 3), "part", round(float(p[237]), 2))

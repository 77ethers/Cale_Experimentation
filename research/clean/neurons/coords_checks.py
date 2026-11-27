# scale: neurons=every channel of layer1-3 outputs; net=A, W100R, W50R, W5R s0/s1; photos=5 ImageNet val photos (set 1, reading only); where=mac
"""Session 3 tool checks for coords.py. Is the low match a limit of the measure?
  pre    stage output BEFORE the final ReLU (a rotation of the same content survives this; a post-ReLU map may not)
  nb3    post-ReLU, the student cell predicted from A's 3 x 3 neighbourhood (spatial offset)
Pairs: A->W100R, A->W50R, W100R->W50R (same recipe: the fair size step), W5R_s1->W5R_s0 (same recipe and size: seed only).
Held-out photo (leave one out), ridge, lambda picked from a grid by the median held-out fit."""
import json, os, sys
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import coords as C  # noqa: E402

torch.set_grad_enabled(False)
ROWS = C.SETS["set1"]


def load5(seed):
    d = torch.load(os.path.join(C.CLEAN, f"neuron/results/coarse/r18/distill_whole/W5R_s{seed}.pt"), map_location="cpu", weights_only=False)
    m = C.wide18.Student(tuple(d["widths"])); m.load_state_dict(d["state"]); return m.eval()


def acts(m):
    x = (torch.from_numpy(np.asarray(C.PX[ROWS])).permute(0, 3, 1, 2).float() / 255 - C.MEAN) / C.STD
    h = m.maxpool(m.relu(m.bn1(m.conv1(x))))
    out = {}
    for s, layer in enumerate([m.layer1, m.layer2, m.layer3]):
        h = layer[0](h)
        b = layer[1]
        i = b.relu(b.bn1(b.conv1(h)))
        pre = b.bn2(b.conv2(i)) + h
        h = torch.relu(pre)
        out[f"l{s+1}"] = {"post": h, "pre": pre}
    return out


def cells(T):                       # (P, C, H, W) -> (P, H*W, C) double
    return T.flatten(2).permute(0, 2, 1).double()


def nb3(T):                         # (P, C, H, W) -> (P, H*W, 9C): 3 x 3 neighbourhood, zero pad
    P, Cc, H, W = T.shape
    u = F.unfold(T, 3, padding=1)   # (P, 9C, H*W)
    return u.permute(0, 2, 1).double()


def fit(S, A):
    """Student channels from A features, leave one photo out. Returns median held-out R2 (all), and best-single R2."""
    aS, aA = C.alive(S), C.alive(A)
    S, A = S[..., aS], A[..., aA]
    rk, rall, lam = C.loo(S, A)
    return {"R2_all": float(rall.median()), "R2_1": float(rk[0].median()), "lam": lam}


def main():
    nets = {n: C.load(n) for n in ["A", "W100R", "W50R"]}
    nets["W5R_s0"], nets["W5R_s1"] = load5(0), load5(1)
    Fz = {n: acts(m) for n, m in nets.items()}
    pairs = [("A", "W100R"), ("A", "W50R"), ("W100R", "W50R"), ("W5R_s1", "W5R_s0"), ("A", "W5R_s0")]
    res = {}
    for L in ["l1", "l2", "l3"]:
        for src, dst in pairs:
            r = {}
            for kind in ["post", "pre"]:
                S, A = cells(Fz[dst][L][kind]), cells(Fz[src][L][kind])
                r[kind] = fit(S, A)
                r[kind + "_reverse"] = fit(A, S)
                Cm = C.corr(S.reshape(-1, S.shape[-1])[:, C.alive(S)], A.reshape(-1, A.shape[-1])[:, C.alive(A)])
                r[kind + "_best_r"] = float(Cm.max(1).values.median())
            if L != "l3":
                r["nb3"] = fit(cells(Fz[dst][L]["post"]), nb3(Fz[src][L]["post"]))
            res[f"{L} {src}->{dst}"] = r
            print(f"{L} {src:7s}->{dst:7s} | post: r {r['post_best_r']:.2f} R2_1 {r['post']['R2_1']:.2f} all {r['post']['R2_all']:.2f} rev {r['post_reverse']['R2_all']:.2f}"
                  f" | pre: r {r['pre_best_r']:.2f} R2_1 {r['pre']['R2_1']:.2f} all {r['pre']['R2_all']:.2f} rev {r['pre_reverse']['R2_all']:.2f}"
                  + (f" | nb3 all {r['nb3']['R2_all']:.2f}" if "nb3" in r else ""), flush=True)
    json.dump(res, open(os.path.join(C.OUT, "coords_checks.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

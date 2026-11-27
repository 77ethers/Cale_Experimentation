# scale: neurons=every channel of 6 layers (stem, layer1-4 outputs, layer4.0 inner); net=A, W100R, W95R, W50R, W5R; photos=2 sets of 5 ImageNet val photos (reading only); where=mac
"""Session 3 (neurons/SESSIONS.md): are a trained student's channels just a reordering of A's?

Per layer, per student, on 5 photos (set 1 = val 0, 10000, ..., 40000; set 2 = val 5000, 15000, ..., 45000):
  M0  stem filters by weights only (BN-scaled), best cosine per student filter. Null = a random-init stem.
  M1  correlation over cells: best A channel per student channel; one-to-one (Hungarian) mean r.
  M2  held-out-photo fit (leave one photo out) of each student channel from: best single A channel, the best k
      A channels (greedy, k = 1..8), all A channels (ridge). k90 = smallest k with R2_k >= .9 * R2_all.
  M3  reverse: each A channel from all student channels (ridge, held-out photo).
  Null  M1 and M2 with photos mismatched (student photo i paired with A photo i+1).
Checks: A vs A, A vs shuffled A, planted 2-channel merges of A.
No class labels. Usage (through the torch lock):
  curves/.venv/bin/python -I distill/fanout/torchq.py --who s3 -- curves/.venv/bin/python -I neurons/coords.py"""
import json, os, sys
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

CLEAN = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(CLEAN, "neurons", "out", "s3"); os.makedirs(OUT, exist_ok=True)
for p in ("distill", "distill/fanout"):
    sys.path.insert(0, os.path.join(CLEAN, p))
import board, wide18  # noqa: E402
torch.set_grad_enabled(False)
torch.manual_seed(0)
PX = np.load(os.path.join(CLEAN, "hf/imagenet/val_224.npy"), mmap_mode="r")
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
SETS = {"set1": [0, 10000, 20000, 30000, 40000], "set2": [5000, 15000, 25000, 35000, 45000]}
LAYERS = ["stem", "l1", "l2", "l3", "l4", "l4.0in"]
KMAX = 8
LAMS = [1e-3, 1e-2, 1e-1, 1.0]        # ridge strength, times the number of training cells (features standardized)


def load(name):
    if name == "A":
        return board.r18_A().eval()
    d = torch.load(os.path.join(CLEAN, f"neuron/results/coarse/r18/distill_whole/{name}_s0.pt"), map_location="cpu", weights_only=False)
    m = wide18.Student(tuple(d["widths"])); m.load_state_dict(d["state"]); return m.eval()


def acts(m, rows):
    x = (torch.from_numpy(np.asarray(PX[rows])).permute(0, 3, 1, 2).float() / 255 - MEAN) / STD
    out = {}
    h = m.maxpool(m.relu(m.bn1(m.conv1(x)))); out["stem"] = h
    h = m.layer1(h); out["l1"] = h
    h = m.layer2(h); out["l2"] = h
    h = m.layer3(h); out["l3"] = h
    b0 = m.layer4[0]; out["l4.0in"] = b0.bn1(b0.conv1(h))        # pre-activation, as read3.py reads X and Y
    out["l4"] = m.layer4(h)
    # (photos, C, H, W) -> (photos, cells, C), float64
    return {k: v.flatten(2).permute(0, 2, 1).double() for k, v in out.items()}


def zs(M, mu=None, sd=None):
    if mu is None:
        mu, sd = M.mean(0), M.std(0)
    return (M - mu) / sd.clamp_min(1e-8), mu, sd


def alive(T):
    return T.reshape(-1, T.shape[-1]).std(0) > 1e-6


def corr(S, A):
    s, _, _ = zs(S); a, _, _ = zs(A)
    return (s.T @ a) / (len(s) - 1)


def r2(y, p):
    return 1 - ((y - p) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0).clamp_min(1e-12)


def ridge_pred(Xtr, Ytr, Xte, lam):
    xt, mu, sd = zs(Xtr); xe, _, _ = zs(Xte, mu, sd)
    ym = Ytr.mean(0)
    G = xt.T @ xt + lam * len(xt) * torch.eye(xt.shape[1], dtype=xt.dtype)
    W = torch.linalg.solve(G, xt.T @ (Ytr - ym))
    return xe @ W + ym


def omp_pred(Xtr, Ytr, Xte, kmax=KMAX):
    """Greedy (orthogonal matching pursuit) per target column. Returns preds per k (list of (n_te, T)) and chosen idx."""
    xt, mu, sd = zs(Xtr); xe, _, _ = zs(Xte, mu, sd)
    ym = Ytr.mean(0); Y = Ytr - ym
    T = Y.shape[1]; sel = torch.zeros(T, 0, dtype=torch.long); R = Y.clone(); preds = []
    for k in range(kmax):
        sc = (xt.T @ R).abs()                                       # (F, T)
        if k:
            sc.scatter_(0, sel.T, -1.0)
        sel = torch.cat([sel, sc.argmax(0)[:, None]], 1)            # (T, k+1)
        Xs = xt.T[sel]                                              # (T, k+1, n)
        G = Xs @ Xs.transpose(1, 2) + 1e-6 * len(xt) * torch.eye(k + 1, dtype=xt.dtype)
        b = torch.linalg.solve(G, Xs @ Y.T[:, :, None])             # (T, k+1, 1)
        R = Y - (Xs.transpose(1, 2) @ b)[..., 0].T
        Xe = xe.T[sel]                                              # (T, k+1, n_te)
        preds.append((Xe.transpose(1, 2) @ b)[..., 0].T + ym)
    return preds, sel


def loo(S, A, roll=0):
    """S, A: (photos, cells, C). Leave one photo out. roll != 0 pairs S photo i with A photo i+roll (null)."""
    P = S.shape[0]
    A = torch.roll(A, roll, 0) if roll else A
    yt, pk, pall = [], [[] for _ in range(KMAX)], {l: [] for l in LAMS}
    for p in range(P):
        tr = [q for q in range(P) if q != p]
        Xtr, Ytr = A[tr].reshape(-1, A.shape[-1]), S[tr].reshape(-1, S.shape[-1])
        Xte, Yte = A[p], S[p]
        yt.append(Yte)
        preds, _ = omp_pred(Xtr, Ytr, Xte)
        for k in range(KMAX):
            pk[k].append(preds[k])
        for l in LAMS:
            pall[l].append(ridge_pred(Xtr, Ytr, Xte, l))
    Y = torch.cat(yt)
    rk = torch.stack([r2(Y, torch.cat(pk[k])) for k in range(KMAX)])          # (KMAX, T)
    rl = {l: r2(Y, torch.cat(pall[l])) for l in LAMS}
    best_l = max(LAMS, key=lambda l: rl[l].median().item())
    return rk, rl[best_l], best_l


def summarize(S, A, tag):
    """S, A: (photos, cells, C), dead channels already removed."""
    Sf, Af = S.reshape(-1, S.shape[-1]), A.reshape(-1, A.shape[-1])
    C = corr(Sf, Af)
    best = C.max(1).values
    ri, ci = linear_sum_assignment(-C.numpy()) if C.shape[0] <= C.shape[1] else linear_sum_assignment(-C.numpy().T)
    hung = C.numpy()[ri, ci] if C.shape[0] <= C.shape[1] else C.numpy().T[ri, ci]
    rk, rall, lam = loo(S, A)
    rk_n, rall_n, _ = loo(S, A, roll=1)
    ok = rall > 0.1
    k90 = torch.full((rall.shape[0],), KMAX + 1, dtype=torch.long)
    for k in range(KMAX - 1, -1, -1):
        k90[(rk[k] >= 0.9 * rall) & ok] = k + 1
    rev, _ = None, None
    rv = loo(A, S)[1]                                                        # reverse: A channels from student
    q = lambda t, f=np.median: float(f(t.numpy())) if len(t) else None
    res = {
        "n_student": int(S.shape[-1]), "n_A": int(A.shape[-1]), "cells": int(Sf.shape[0]),
        "M1_best_r_median": q(best), "M1_best_r_p10": q(best, lambda a: np.percentile(a, 10)),
        "M1_share_best_r_gt_.8": q((best > .8).double(), np.mean),
        "M1_hungarian_mean_r": float(hung.mean()),
        "M2_lambda": lam,
        "M2_R2_1_median": q(rk[0][ok]), "M2_R2_all_median": q(rall[ok]),
        "M2_R2_k_median": [q(rk[k][ok]) for k in range(KMAX)],
        "M2_share_fit_gt_.1": q(ok.double(), np.mean),
        "M2_k90_median": q(k90[ok].double()), "M2_share_k90_eq_1": q((k90[ok] == 1).double(), np.mean),
        "M2_share_k90_gt_KMAX": q((k90[ok] > KMAX).double(), np.mean),
        "M3_reverse_R2_median": q(rv), "M3_reverse_share_gt_.5": q((rv > .5).double(), np.mean),
        "null_R2_1_median": q(rk_n[0]), "null_R2_all_median": q(rall_n),
    }
    print(f"  {tag:22s} r~{res['M1_best_r_median']:.2f} hung {res['M1_hungarian_mean_r']:.2f} | R2 1ch {res['M2_R2_1_median']:.2f} "
          f"all {res['M2_R2_all_median']:.2f} k90~{res['M2_k90_median']} (=1: {res['M2_share_k90_eq_1']:.2f}) | rev {res['M3_reverse_R2_median']:.2f} "
          f"| null 1ch {res['null_R2_1_median']:.2f} all {res['null_R2_all_median']:.2f}", flush=True)
    return res, C, rk, rall, k90


def stem_weights(A, m):
    def f(net):
        g = net.bn1.weight / (net.bn1.running_var + net.bn1.eps).sqrt()
        w = net.conv1.weight * g[:, None, None, None]
        return torch.nn.functional.normalize(w.flatten(1), dim=1)
    cs = f(m) @ f(A).T
    return float(cs.max(1).values.median()), float((cs.max(1).values > .8).float().mean())


def main():
    nets = {n: load(n) for n in ["A", "W100R", "W95R", "W50R", "W5R"]}
    rnd = wide18.Student((64, 128, 256, 512)).eval()
    res = {"stem_weights": {n: stem_weights(nets["A"], nets[n]) for n in ["W100R", "W95R", "W50R", "W5R"]}}
    res["stem_weights"]["random_init_null"] = stem_weights(nets["A"], rnd)
    print("M0 stem weights (median best cos, share > .8):", res["stem_weights"], flush=True)
    keep = {}
    for sname, rows in SETS.items():
        F = {n: acts(m, rows) for n, m in nets.items()}
        res[sname] = {}
        print(f"== {sname} {rows}", flush=True)
        # checks on l3: A vs A, shuffled A, planted 2-channel merges
        A3 = F["A"]["l3"]; al = alive(A3); A3 = A3[..., al]
        perm = torch.randperm(A3.shape[-1])
        chk = {}
        r, C, _, _, _ = summarize(A3, A3, "check A vs A")
        chk["A_vs_A"] = r
        r, C, _, _, _ = summarize(A3[..., perm], A3, "check shuffled A")
        ri, ci = linear_sum_assignment(-C.numpy())
        chk["shuffle_recovered"] = float((torch.tensor(ci) == perm[ri]).double().mean())
        pairs = torch.randperm(A3.shape[-1])[: 2 * 64].view(64, 2)
        merged = A3[..., pairs[:, 0]] + A3[..., pairs[:, 1]]
        r, _, _, _, _ = summarize(merged, A3, "check planted merges")
        chk["planted_merge"] = r
        res[sname]["checks"] = chk
        print(f"  shuffle recovered: {chk['shuffle_recovered']:.3f}", flush=True)
        for L in LAYERS:
            A_ = F["A"][L]; aA = alive(A_)
            res[sname][L] = {"A_dead": int((~aA).sum())}
            for n in ["W100R", "W95R", "W50R", "W5R"]:
                S_ = F[n][L]; aS = alive(S_)
                r, C, rk, rall, k90 = summarize(S_[..., aS], A_[..., aA], f"{L} {n}")
                r["student_dead"] = int((~aS).sum())
                res[sname][L][n] = r
                if n == "W50R" and L in ("l3", "l4.0in") and sname == "set1":
                    keep[L] = (S_, A_, aS, aA, k90, rall)
    # analysis: W50R channels with the largest k90 at l3 and l4.0in (set 1), their A channels on all 5 photos
    ana = {}
    for L, (S_, A_, aS, aA, k90, rall) in keep.items():
        sidx = torch.nonzero(aS)[:, 0]; aidx = torch.nonzero(aA)[:, 0]
        Sf = S_[..., aS].reshape(-1, int(aS.sum())); Af = A_[..., aA].reshape(-1, int(aA.sum()))
        preds, sel = omp_pred(Af, Sf, Af, kmax=4)
        Ca = corr(Af, Af)
        order = torch.argsort(-(k90.double() + rall))
        rows = []
        for j in order[:12].tolist():
            grp = sel[j].tolist()
            sub = Ca[grp][:, grp]
            rows.append({"student_ch": int(sidx[j]), "k90": int(k90[j]), "R2_all": float(rall[j]),
                         "A_channels_first4": [int(aidx[g]) for g in grp],
                         "A_group_mean_cofire_r": float(sub[~torch.eye(len(grp), dtype=torch.bool)].mean())})
        rnd_pairs = Ca[torch.triu(torch.ones_like(Ca, dtype=torch.bool), 1)]
        ana[L] = {"top_k90_channels": rows, "A_pair_r_median_null": float(rnd_pairs.median()),
                  "A_pair_r_p90_null": float(rnd_pairs.quantile(.9))}
        if L == "l4.0in":                                                    # Y = W50R ch 139, X = A ch 184
            j = int((sidx == 139).nonzero()[0, 0])
            ana[L]["Y139"] = {"k90": int(k90[j]), "R2_all": float(rall[j]), "R2_k": [float(t) for t in torch.stack([r2(Sf[:, j:j+1], p[:, j:j+1])[0] for p in preds])],
                              "A_channels_first4": [int(aidx[g]) for g in sel[j].tolist()]}
    res["analysis_set1"] = ana
    json.dump(res, open(os.path.join(OUT, "coords.json"), "w"), indent=1)
    print(json.dumps(ana, indent=1))


if __name__ == "__main__":
    main()

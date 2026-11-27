# scale: neurons=every channel of stem, layer1-3 outputs; net=A, W100R, W50R, W50P_s0, W50P_s0_ph4, W95P_s0; photos=10 ImageNet val photos (sets 1+2, reading only); where=mac
"""Session 3 checks, round 2 (advisor review):
  photos   are 5 photos enough? leave-one-out with 4 training photos (set 1) vs 9 (sets 1+2 pooled)
  width    reverse fit (A from student) with a random half of W100R's channels vs W50R's channels (width matched)
  start    P students (started from A's own top channels, cut_from_a) vs R students (from random): do they stay near A?
  stitch   map A's l1 into the student's l1 (ridge, 4 photos), run the student's layer2, compare with its own l2
All medians are over ALL live channels (no fit > .1 filter)."""
import json, os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import coords as C  # noqa: E402

torch.set_grad_enabled(False)
torch.manual_seed(0)
ALL10 = C.SETS["set1"] + C.SETS["set2"]


def loadx(name):
    d = torch.load(os.path.join(C.CLEAN, f"neuron/results/coarse/r18/distill_whole/{name}.pt"), map_location="cpu", weights_only=False)
    m = C.wide18.Student(tuple(d["widths"])); m.load_state_dict(d["state"]); return m.eval()


def live(S):
    return S[..., C.alive(S)]


def fit_all(S, A):
    S, A = live(S), live(A)
    rk, rall, lam = C.loo(S, A)
    return float(rall.median()), float(rk[0].median())


def main():
    nets = {"A": C.load("A"), "W100R": C.load("W100R"), "W50R": C.load("W50R")}
    for n in ["W50P_s0", "W50P_s0_ph4", "W95P_s0"]:
        nets[n] = loadx(n)
    F10 = {n: C.acts(m, ALL10) for n, m in nets.items()}
    F5 = {n: {k: v[:5] for k, v in f.items()} for n, f in F10.items()}
    res = {"photos": {}, "width": {}, "start": {}, "stitch": {}}

    print("== photos: train on 4 vs 9 (A -> student, all-channel held-out R2, median over all channels)")
    for L in ["l1", "l2", "l3"]:
        for n in ["W100R", "W50R"]:
            a4, _ = fit_all(F5[n][L], F5["A"][L]); a9, _ = fit_all(F10[n][L], F10["A"][L])
            res["photos"][f"{L} {n}"] = {"train4": a4, "train9": a9}
            print(f"  {L} {n:6s} train4 {a4:.2f} train9 {a9:.2f}", flush=True)

    print("== width-matched reverse: A from student channels (10 photos, train 9)")
    for L in ["l1", "l2", "l3"]:
        S50 = live(F10["W50R"][L]); S100 = live(F10["W100R"][L]); A_ = live(F10["A"][L])
        _, r50, _ = C.loo(A_, S50)
        halves = []
        for t in range(3):
            idx = torch.randperm(S100.shape[-1])[: S50.shape[-1]]
            halves.append(float(C.loo(A_, S100[..., idx])[1].median()))
        full = float(C.loo(A_, S100)[1].median())
        res["width"][L] = {"W50R": float(r50.median()), "W100R_half_x3": halves, "W100R_full": full}
        print(f"  {L} W50R {r50.median():.2f} | W100R random half {np.round(halves, 2)} | W100R full {full:.2f}", flush=True)

    print("== start: P (from A's channels) vs R (from random), against A, 10 photos")
    for L in ["stem", "l1", "l2", "l3"]:
        for n in ["W100R", "W50R", "W50P_s0", "W50P_s0_ph4", "W95P_s0"]:
            S, A_ = live(F10[n][L]), live(F10["A"][L])
            Cm = C.corr(S.reshape(-1, S.shape[-1]), A_.reshape(-1, A_.shape[-1]))
            best = Cm.max(1).values
            rk, rall, _ = C.loo(S, A_)
            r = {"best_r": float(best.median()), "share_gt_.8": float((best > .8).double().mean()),
                 "R2_1": float(rk[0].median()), "R2_all": float(rall.median())}
            res["start"][f"{L} {n}"] = r
            print(f"  {L:4s} {n:12s} best r {r['best_r']:.2f} (>.8: {r['share_gt_.8']:.2f}) R2 1ch {r['R2_1']:.2f} all {r['R2_all']:.2f}", flush=True)

    print("== stitch: A l1 -> map -> student layer2, vs the student's own l2 (leave one photo out, set 1)")
    x = (torch.from_numpy(np.asarray(C.PX[C.SETS['set1']])).permute(0, 3, 1, 2).float() / 255 - C.MEAN) / C.STD
    for n in ["W100R", "W50R", "W50P_s0"]:
        m, A = nets[n], nets["A"]
        hA = A.layer1(A.maxpool(A.relu(A.bn1(A.conv1(x)))))                  # (5, 64, 56, 56)
        hS = m.layer1(m.maxpool(m.relu(m.bn1(m.conv1(x)))))
        own2 = m.layer2(hS)
        Ac, Sc = C.cells(hA) if hasattr(C, "cells") else None, None
        Ac = hA.flatten(2).permute(0, 2, 1).double(); Sc = hS.flatten(2).permute(0, 2, 1).double()
        scores, null = [], []
        for p in range(5):
            tr = [q for q in range(5) if q != p]
            for roll, store in ((0, scores), (1, null)):
                Atr = torch.roll(Ac, roll, 0)
                pred = C.ridge_pred(Atr[tr].reshape(-1, Ac.shape[-1]), Sc[tr].reshape(-1, Sc.shape[-1]), Atr[p], 1e-2)
                h = pred.clamp_min(0).float().T.reshape(1, Sc.shape[-1], 56, 56)   # back to a ReLU'd map
                st2 = m.layer2(h)
                y = own2[p:p + 1].flatten(2)[0].T.double(); yh = st2.flatten(2)[0].T.double()
                store.append((y, yh))
        def agg(lst):
            Y = torch.cat([a for a, _ in lst]); P = torch.cat([b for _, b in lst])
            ok = Y.std(0) > 1e-6
            return float(C.r2(Y[:, ok], P[:, ok]).median()), float(((Y - P).norm() / Y.norm()))
        s, nl = agg(scores), agg(null)
        res["stitch"][n] = {"l2_R2_median": s[0], "l2_rel_err": s[1], "null_R2_median": nl[0], "null_rel_err": nl[1]}
        print(f"  {n:8s} stitched l2: R2 median {s[0]:.2f}, rel. error {s[1]:.2f} | photo-mismatched null: R2 {nl[0]:.2f}, rel. error {nl[1]:.2f}", flush=True)
    json.dump(res, open(os.path.join(C.OUT, "coords_checks2.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

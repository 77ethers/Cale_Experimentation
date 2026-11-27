# scale: neurons=every conv filter of every A-start (P) student (stem to l4 + fc); net=A + 12 saved P students, 5 checkpoint runs; photos=weights only, except KL per checkpoint on the 2,000 held photos; where=mac
"""Session 4 (neurons/SESSIONS.md): does an A-start (P) student get better by leaving A's coordinates?

Each P student starts as A cut to its kept channels (wide18.cut_from_a, kept sets in <run>_scores.pt).
So every student filter has ONE source filter in A: A's weight at (kept out, kept in).

Per conv layer group (stem, l<s>.inner = block conv1, l<s>.stream = conv2 + downsample, fc):
  own_cos   cosine of the student filter with its own source filter (weights only; a per-filter scale, e.g. BN, cancels)
  own_best  share of student filters whose best A filter (A restricted to the kept inputs) is their own source
  rel       ||W_student - W_source|| / ||W_source||
  null      the same for a random-init student of the same widths (torchvision init)
Seeds (W50P_s0 vs W50P_s1, same kept sets, same start): per filter drift d = W - W_source, with the W_source
  direction projected out (weight decay shrinks every filter toward 0, which would make all drifts agree).
  seed_cos  median cosine of the two seeds' drifts on the same filter. Null: filter o of s0 against filter o+1 of s1.
  mag_r     correlation over filters of (1 - own_cos) in s0 and s1: do the same filters drift more?
Trajectory: every saved checkpoint of a run, with KL to A on the 2,000 held photos (the trainer's held split).
No class labels. Usage (through the torch lock):
  curves/.venv/bin/python -I distill/fanout/torchq.py --who s4 -- curves/.venv/bin/python -I neurons/drift.py
"""
import glob
import json
import os
import re
import sys

import numpy as np
import torch
import torch.nn.functional as F

CLEAN = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(CLEAN, "neuron/results/coarse/r18/distill_whole")
OUT = os.path.join(CLEAN, "neurons", "out", "s4"); os.makedirs(OUT, exist_ok=True)
for p in ("distill", "neuron/coarse"):
    sys.path.insert(0, os.path.join(CLEAN, p))
import wide18  # noqa: E402
import r18  # noqa: E402
from train_whole import split  # noqa: E402
torch.set_grad_enabled(False)

FINALS = ["W95P_s0", "W95P_s1", "W50P_s0", "W50P_s1", "W50P_s0_x2", "W50P_s0_mix", "W50P_s0_ph", "W50P_s0_ph4",
          "W50G_s0", "W50W_s0_ph", "W5P_s0", "W5P_s0_m"]
TRAJ = ["W95P_s0", "W50P_s0", "W50P_s1", "W50P_s0_ph4", "W5P_s0"]
KEPT_FROM = {"W50W_s0_ph": "W50P_s0_x2"}        # trained on from W50P_s0_x2, no scores file of its own


def kept_of(run):
    s = torch.load(os.path.join(D, f"{KEPT_FROM.get(run, run)}_scores.pt"), map_location="cpu", weights_only=False)
    k = s["kept"]
    if "kept2" in s:                              # two-step cut (G): A -> 75% (kept), then that student -> 50% (kept2)
        k2 = s["kept2"]
        k = dict(stream=[k["stream"][i][k2["stream"][i]] for i in range(4)],
                 inner=[[k["inner"][i][b][k2["inner"][i][b]] for b in range(2)] for i in range(4)])
    return k


def conv_map(k):
    """(student module name, group, out idx into A, in idx into A) for every conv, as in wide18.cut_from_a."""
    st, inn = k["stream"], k["inner"]
    rows = [("conv1", "stem", st[0], torch.arange(3))]
    for s in range(4):
        prev = st[s - 1] if s > 0 else st[0]
        for b in range(2):
            src_in = prev if b == 0 else st[s]
            p = f"layer{s + 1}.{b}"
            rows.append((f"{p}.conv1", f"l{s + 1}.inner", inn[s][b], src_in))
            rows.append((f"{p}.conv2", f"l{s + 1}.stream", st[s], inn[s][b]))
            if s > 0 and b == 0:
                rows.append((f"{p}.downsample.0", f"l{s + 1}.stream", st[s], src_in))
    rows.append(("fc", "fc", torch.arange(1000), st[3]))
    return rows


GROUPS = ["stem"] + [f"l{s}.{t}" for s in range(1, 5) for t in ("inner", "stream")] + ["fc"]


def a_weight(A, name):
    return dict(A.named_parameters())[name + ".weight"]


def A_weight_rows(A, name, in_idx):
    """A's filters over ALL A outputs, restricted to the kept inputs, one row per filter."""
    Wa = a_weight(A, name)
    return Wa[:, in_idx].reshape(Wa.shape[0], -1)


def filter_stats(Ws, A_full_rows, out_idx):
    """Ws: student filters (n, d). A_full_rows: A filters over ALL A outputs, restricted to kept inputs (N, d)."""
    src = A_full_rows[out_idx]
    own = F.cosine_similarity(Ws, src, dim=1)
    allc = F.normalize(Ws, dim=1) @ F.normalize(A_full_rows, dim=1).T
    best = (allc.argmax(1) == out_idx).float()
    rel = (Ws - src).norm(dim=1) / src.norm(dim=1).clamp_min(1e-12)
    return own, best, rel, src


def drift(A, state, k):
    """Per group: list of per-filter own_cos, own_best, rel; plus the raw per-filter drift (for the seed read)."""
    per = {g: dict(own=[], best=[], rel=[]) for g in GROUPS}
    dvec = {}
    for name, g, out_idx, in_idx in conv_map(k):
        Wa = a_weight(A, name)
        Wa_rows = Wa[:, in_idx].reshape(Wa.shape[0], -1)
        Ws = state[name + ".weight"].float().reshape(len(out_idx), -1)
        own, best, rel, src = filter_stats(Ws, Wa_rows, out_idx)
        per[g]["own"].append(own); per[g]["best"].append(best); per[g]["rel"].append(rel)
        d = Ws - src
        u = F.normalize(src, dim=1)
        dvec[name] = (d - (d * u).sum(1, keepdim=True) * u, own)
    return {g: {m: torch.cat(v[m]) for m in v} for g, v in per.items()}, dvec


def summ(per):
    return {g: dict(own_med=float(v["own"].median()), own_mean=float(v["own"].mean()),
                    best=float(v["best"].mean()), rel_med=float(v["rel"].median())) for g, v in per.items()}


def load_state(path):
    d = torch.load(path, map_location="cpu", weights_only=False)
    return {kk.replace("_orig_mod.", ""): v for kk, v in d["state"].items()}


def held_kl_fn():
    ph = r18.net.Photos("read")
    rows = split(ph.lab)["held"]
    dev = r18.DEV
    x = torch.cat([ph.tensor(rows[a:a + 250]).float() for a in range(0, len(rows), 250)])
    A = r18.load_a().to(dev).eval()

    def logits(m):
        return torch.cat([m(x[a:a + 250].to(dev)).float().cpu() for a in range(0, len(x), 250)])
    za = F.log_softmax(logits(A), 1)

    def kl(m):
        zs = F.log_softmax(logits(m.to(dev).eval()), 1)
        return float((za.exp() * (za - zs)).sum(1).mean())
    return kl


def main():
    A = r18.load_a().cpu().eval()
    res = dict(tool_checks={}, finals={}, null={}, traj={}, seeds={})

    # Tool check 1: the cut itself (step 0) scores own_cos 1, own_best ~1.
    k50 = kept_of("W50P_s0")
    sd0 = {}
    for name, g, out_idx, in_idx in conv_map(k50):
        Wa = a_weight(A, name)
        sd0[name + ".weight"] = Wa[out_idx][:, in_idx]
    per0, _ = drift(A, sd0, k50)
    res["tool_checks"]["cut_itself"] = summ(per0)
    # Null: random init of the same widths.
    for f, run in ((0.95, "W95P_s0"), (0.5, "W50P_s0"), (0.05, "W5P_s0")):
        m = wide18.make_student(f, seed=0)
        res["null"][run] = summ(drift(A, m.state_dict(), kept_of(run))[0])

    for run in FINALS:
        p = os.path.join(D, f"{run}.pt")
        res["finals"][run] = summ(drift(A, load_state(p), kept_of(run))[0])
        js = json.load(open(os.path.join(D, f"{run}.json")))
        res["finals"][run]["_test_kl"] = js["test"]["kl"]
        print(run, "done", flush=True)

    # Seeds: W50P_s0 vs W50P_s1 (same kept sets, checked in session 4 setup).
    k = kept_of("W50P_s0")
    assert all(torch.equal(a, b) for a, b in zip(k["stream"], kept_of("W50P_s1")["stream"]))
    _, d0 = drift(A, load_state(os.path.join(D, "W50P_s0.pt")), k)
    _, d1 = drift(A, load_state(os.path.join(D, "W50P_s1.pt")), k)
    seeds = {}
    for name, g, *_ in conv_map(k):
        a, oa = d0[name]; b, ob = d1[name]
        c = F.cosine_similarity(a, b, dim=1)
        cn = F.cosine_similarity(a, torch.roll(b, 1, 0), dim=1)
        ma, mb = (1 - oa).numpy(), (1 - ob).numpy()
        r = float(np.corrcoef(ma, mb)[0, 1]) if ma.std() > 0 and mb.std() > 0 else float("nan")
        seeds.setdefault(g, dict(c=[], cn=[], r=[]))
        seeds[g]["c"].append(c); seeds[g]["cn"].append(cn); seeds[g]["r"].append(r)
    res["seeds"] = {g: dict(seed_cos=float(torch.cat(v["c"]).median()), null_cos=float(torch.cat(v["cn"]).median()),
                            mag_r=float(np.nanmean(v["r"]))) for g, v in seeds.items()}
    print("seeds done", flush=True)

    kl = held_kl_fn()
    for run in TRAJ:
        js = json.load(open(os.path.join(D, f"{run}.json")))
        f = js["f"]; kk = kept_of(run)
        files = glob.glob(os.path.join(D, "ckpt", f"{run}_[0-9]*.pt"))
        steps = sorted(int(re.search(r"_(\d+)\.pt$", x).group(1)) for x in files)
        rows = []
        for st in steps:
            sd = load_state(os.path.join(D, "ckpt", f"{run}_{st}.pt"))
            m = wide18.Student(tuple(js["widths"])); m.load_state_dict(sd)
            row = dict(step=st, held_kl=kl(m), groups=summ(drift(A, sd, kk)[0]))
            rows.append(row)
            print(run, st, round(row["held_kl"], 4), flush=True)
        res["traj"][run] = dict(curve=js.get("curve", []), rows=rows)

    json.dump(res, open(os.path.join(OUT, "drift.json"), "w"), indent=1)
    print("saved", os.path.join(OUT, "drift.json"))


if __name__ == "__main__":
    main()

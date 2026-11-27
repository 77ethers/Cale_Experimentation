# scale: neurons=every conv filter of 4 P students; net=A, W50P_s0, W50P_s0_ph, W50P_s0_ph4, W5P_s0 (+ W50P_s0 ckpts); photos=none (weights only); where=mac
"""Session 4 checks on drift.py (neurons/SESSIONS.md entry 4).

C1 planted null for 'own best': per filter, a planted filter = its source direction * c + a random direction
   perpendicular to the source * sqrt(1 - c^2), with c = that filter's measured own cos. If the measured own best
   is BELOW the planted one, the real drift points toward other A filters (more than a random drift does).
   Also: the 95th percentile of |own cos| for a random-init student (is .2 at 5% above chance?).
C2 what moved in steps 1-300 (own cos stayed 1.00): BN weight / bias / running mean / var and filter norm, against
   the cut, per checkpoint of W50P_s0.
C3 seed-style read on W50P_s0 against W50P_s0_ph (different photos, same start): cosine of the two drifts.
C4 X = A layer4.0 inner ch 184: kept? own cos in each run, drift cosine between runs.
Usage: curves/.venv/bin/python -I distill/fanout/torchq.py --who s4 -- curves/.venv/bin/python -I neurons/drift_checks.py
"""
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from drift import A_weight_rows, D, OUT, conv_map, kept_of, load_state  # noqa: E402
import drift  # noqa: E402
import wide18  # noqa: E402
import r18  # noqa: E402
torch.set_grad_enabled(False)
torch.manual_seed(0)


def per_filter(A, sd, k):
    """name -> (group, Ws rows, src rows, A rows restricted to kept inputs, out idx)."""
    out = {}
    for name, g, oi, ii in conv_map(k):
        Wa = A_weight_rows(A, name, ii)
        Ws = sd[name + ".weight"].float().reshape(len(oi), -1)
        out[name] = (g, Ws, Wa[oi], Wa, oi)
    return out


def best_share(W, Wa, oi):
    return float(((F.normalize(W, dim=1) @ F.normalize(Wa, dim=1).T).argmax(1) == oi).float().mean())


def c1(A, run):
    k = kept_of(run)
    pf = per_filter(A, load_state(os.path.join(D, f"{run}.pt")), k)
    f = json.load(open(os.path.join(D, f"{run}.json")))["f"]
    rnd = wide18.make_student(f, seed=1).state_dict()
    rows = {}
    for name, (g, Ws, src, Wa, oi) in pf.items():
        c = F.cosine_similarity(Ws, src, dim=1).clamp(-1, 1)
        u = F.normalize(src, dim=1)
        z = torch.randn_like(src)
        z = F.normalize(z - (z * u).sum(1, keepdim=True) * u, dim=1)
        planted = u * c[:, None] + z * (1 - c ** 2).clamp_min(0).sqrt()[:, None]
        rc = F.cosine_similarity(rnd[name + ".weight"].float().reshape(len(oi), -1), src, dim=1).abs()
        r = rows.setdefault(g, dict(real=[], planted=[], n=[], dim=[], rnd95=[]))
        r["real"].append(best_share(Ws, Wa, oi) * len(oi)); r["planted"].append(best_share(planted, Wa, oi) * len(oi))
        r["n"].append(len(oi)); r["dim"].append(Ws.shape[1]); r["rnd95"].append(rc)
    return {g: dict(real=sum(v["real"]) / sum(v["n"]), planted=sum(v["planted"]) / sum(v["n"]),
                    dim=int(np.median(v["dim"])), rivals=None, rnd_abs_cos_p95=float(torch.cat(v["rnd95"]).quantile(.95)))
            for g, v in rows.items()}


def c2(A, run="W50P_s0"):
    k = kept_of(run)
    names = [n for n, *_ in conv_map(k) if n != "fc"]
    bn_of = {n: n.replace("conv1", "bn1").replace("conv2", "bn2").replace("downsample.0", "downsample.1") for n in names}
    ref = {}
    for n, g, oi, ii in conv_map(k):
        if n == "fc":
            continue
        b = bn_of[n]
        ref[n] = dict(w=dict(A.named_parameters())[b + ".weight"][oi], b=dict(A.named_parameters())[b + ".bias"][oi],
                      m=dict(A.named_buffers())[b + ".running_mean"][oi], v=dict(A.named_buffers())[b + ".running_var"][oi],
                      norm=A_weight_rows(A, n, ii)[oi].norm(dim=1))
    out = []
    for st in (1, 3, 10, 30, 100, 300, 1000, 3000, 10000, 32812):
        sd = load_state(os.path.join(D, "ckpt", f"{run}_{st}.pt"))
        acc = {q: [] for q in ("bn_w", "bn_b", "run_mean", "run_var", "norm")}
        for n in ref:
            b = bn_of[n]
            def rel(x, y):
                return float((x - y).norm() / y.norm().clamp_min(1e-12))
            acc["bn_w"].append(rel(sd[b + ".weight"], ref[n]["w"]))
            acc["bn_b"].append(rel(sd[b + ".bias"], ref[n]["b"]))
            acc["run_mean"].append(rel(sd[b + ".running_mean"], ref[n]["m"]))
            acc["run_var"].append(rel(sd[b + ".running_var"], ref[n]["v"]))
            nw = sd[n + ".weight"].float().reshape(len(ref[n]["norm"]), -1).norm(dim=1)
            acc["norm"].append(float((nw / ref[n]["norm"]).median()))
        out.append(dict(step=st, **{q: float(np.median(v)) for q, v in acc.items()}))
    return out


def drifts(A, run, k):
    pf = per_filter(A, load_state(os.path.join(D, f"{run}.pt")), k)
    out = {}
    for name, (g, Ws, src, Wa, oi) in pf.items():
        d = Ws - src
        u = F.normalize(src, dim=1)
        out[name] = (g, d - (d * u).sum(1, keepdim=True) * u, F.cosine_similarity(Ws, src, dim=1), oi)
    return out


def c3(A, a="W50P_s0", b="W50P_s0_ph"):
    k = kept_of(a)
    kb = kept_of(b)
    same = all(torch.equal(x, y) for x, y in zip(k["stream"], kb["stream"])) and all(
        torch.equal(x, y) for s in range(4) for x, y in zip(k["inner"][s], kb["inner"][s]))
    if not same:
        return dict(same_kept=False)
    da, db = drifts(A, a, k), drifts(A, b, k)
    g_out = {}
    for n in da:
        g, x, _, _ = da[n]; _, y, _, _ = db[n]
        r = g_out.setdefault(g, dict(c=[], cn=[]))
        r["c"].append(F.cosine_similarity(x, y, dim=1)); r["cn"].append(F.cosine_similarity(x, torch.roll(y, 1, 0), dim=1))
    return dict(same_kept=True, groups={g: dict(cos=float(torch.cat(v["c"]).median()), null=float(torch.cat(v["cn"]).median()))
                                       for g, v in g_out.items()})


def c4(A, ch=184, runs=("W50P_s0", "W50P_s1", "W50P_s0_ph", "W50P_s0_ph4", "W5P_s0")):
    out = {}
    dd = {}
    for run in runs:
        k = kept_of(run)
        kept = k["inner"][3][0]
        hit = (kept == ch).nonzero()
        if len(hit) == 0:
            out[run] = dict(kept=False)
            continue
        i = int(hit[0])
        d = drifts(A, run, k)["layer4.0.conv1"]
        out[run] = dict(kept=True, student_index=i, own_cos=float(d[2][i]))
        dd[run] = (d[1][i], kept)
    if "W50P_s0" in dd:
        for run in dd:
            if run != "W50P_s0" and torch.equal(dd[run][1], dd["W50P_s0"][1]):
                out[run]["drift_cos_vs_W50P_s0"] = float(F.cosine_similarity(dd[run][0], dd["W50P_s0"][0], dim=0))
    return out


def main():
    A = r18.load_a().cpu().eval()
    res = dict(c1={run: c1(A, run) for run in ("W50P_s0", "W50P_s0_ph4", "W5P_s0")})
    print("c1 done", flush=True)
    res["c2"] = c2(A); print("c2 done", flush=True)
    res["c3"] = c3(A); print("c3 done", flush=True)
    res["c4"] = c4(A); print("c4 done", flush=True)
    json.dump(res, open(os.path.join(OUT, "drift_checks.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

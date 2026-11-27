# scale: neurons=every conv filter of W5P_s0 and W50P_s0; net=A + 2 students; photos=none; where=mac
"""Session 4 check C6: per conv, the share of real filters whose own cos is above the 95th percentile of |cos| between
the source and 2,000 random Gaussian directions of the same input size (cos of a random direction depends only on size)."""
import os, sys, json
import torch, torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from drift import D, OUT, conv_map, kept_of, load_state, A_weight_rows  # noqa: E402
import r18  # noqa: E402
torch.set_grad_enabled(False); torch.manual_seed(0)
A = r18.load_a().cpu().eval()
res = {}
for run in ("W5P_s0", "W50P_s0"):
    k = kept_of(run); sd = load_state(os.path.join(D, f"{run}.pt")); rows = []
    for name, g, oi, ii in conv_map(k):
        src = A_weight_rows(A, name, ii)[oi]
        Ws = sd[name + ".weight"].float().reshape(len(oi), -1)
        own = F.cosine_similarity(Ws, src, dim=1)
        d = src.shape[1]
        z = F.normalize(torch.randn(2000, d), dim=1)
        p95 = float((z @ F.normalize(src[0], dim=0)).abs().quantile(.95))
        rows.append(dict(conv=name, group=g, n=len(oi), dim=d, p95=p95, own_med=float(own.median()),
                         above=int((own > p95).sum())))
    res[run] = rows
    print(run)
    for r in rows:
        print(f"  {r['conv']:22s} n {r['n']:4d} dim {r['dim']:5d} p95 {r['p95']:.2f} own_med {r['own_med']:.2f} above {r['above']}/{r['n']}")
    tot = sum(r['above'] for r in rows if r['conv'] != 'fc'); n = sum(r['n'] for r in rows if r['conv'] != 'fc')
    print(f"  conv filters above chance: {tot}/{n} = {tot/n:.2f}")
json.dump(res, open(os.path.join(OUT, "null5.json"), "w"), indent=1)

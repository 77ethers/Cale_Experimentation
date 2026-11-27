# scale: neurons=all BN layers; net=A cut to 50% and 5% (P start); photos=2,000 train-split photos (BN stats) + 2,000 held (KL); where=mac
"""Session 4 check C5: how much of the early P repair is only BatchNorm re-measuring its inputs?
The plain cut (wide18.cut_from_a with the saved scores), then the same cut with BN running stats re-estimated on
2,000 train-split photos (centre crops, no weight change). Held KL of both. Compare with the checkpoints (drift.json)."""
import os, sys, json
import torch, torch.nn as nn, torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from drift import D, OUT, held_kl_fn  # noqa: E402
import wide18, r18  # noqa: E402
from train_whole import split  # noqa: E402
torch.set_grad_enabled(False)
A = r18.load_a().cpu().eval()
ph = r18.net.Photos("read"); rows = split(ph.lab)["train"][::14][:2000]
xc = torch.cat([ph.tensor(rows[a:a + 250]).float() for a in range(0, len(rows), 250)])
kl = held_kl_fn(); dev = r18.DEV
res = {}
for f, run in ((0.5, "W50P_s0"), (0.05, "W5P_s0")):
    sc = torch.load(os.path.join(D, f"{run}_scores.pt"), map_location="cpu", weights_only=False)["scores"]
    m, _ = wide18.cut_from_a(A, f, sc)
    k0 = kl(m)
    for mod in m.modules():
        if isinstance(mod, nn.BatchNorm2d):
            mod.reset_running_stats(); mod.momentum = None
    m.to(dev).train()
    for a in range(0, len(xc), 250):
        m(xc[a:a + 250].to(dev))
    k1 = kl(m)
    res[run] = dict(cut=k0, cut_bn_recal=k1)
    print(run, "cut", round(k0, 3), "cut + BN re-measured", round(k1, 3), flush=True)
json.dump(res, open(os.path.join(OUT, "bn_recal.json"), "w"), indent=1)

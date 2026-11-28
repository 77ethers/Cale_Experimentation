"""Known answer for the s4k space (session 6, 2026-11-27): every layer4.1 inner neuron that W50P keeps must find its own
trained copy among all 256 W50P layer4.1 inner reads. Bar (written before the run, from s3k): median rank <= 2.
Reference row: the same check on s3k (layer4.0) with the same code. Output: results/checks_s4k.json."""
import json, os
import numpy as np
import torch
import compare as C, vecread as vr

CLEAN = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
s = torch.load(os.path.join(CLEAN, "neuron/results/coarse/r18/distill_whole/W50P_s0_ph4_scores.pt"),
               map_location="cpu", weights_only=False)
out = {}
for kind, (st, b) in (("read", (3, 0)), ("read41", (3, 1))):
    kin = list(map(int, s["kept"]["inner"][st][b]))
    dA, dP = C.dic("A", kind), C.dic("W50P", kind)
    keys = vr.shared_entries(dA, dP)
    PA = vr.ranked_profiles(dA, C.vecs("A")[kind][kin], "read", keys)
    PP = vr.ranked_profiles(dP, C.vecs("W50P")[kind], "read", keys)
    S = PA @ PP.T                                   # (256 kept A neurons, 256 W50P neurons)
    ranks = np.array([int((S[i] > S[i, i]).sum() + 1) for i in range(len(kin))])
    out[kind] = {"space": C.SPACE[kind], "n_keys": len(keys), "median_rank": float(np.median(ranks)),
                 "top1": float((ranks == 1).mean()), "top5": float((ranks <= 5).mean()), "of": S.shape[1],
                 "pass": bool(np.median(ranks) <= 2)}
    print(kind, out[kind], flush=True)
json.dump(out, open(os.path.join(vr.RES, "checks_s4k.json"), "w"), indent=1)

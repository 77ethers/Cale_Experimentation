"""Session 6 fix (2026-11-27): the shift and the P2 test on PATTERN anchors only (texture, color, material).
Same profiles as children_read.py (imported, so the numbers are the same objects); only the anchor set changes.
For each child: the percentile, among all 512 layer4.1 reads, of its mean z on the shift's 6 largest pattern gains
and on its 6 largest pattern losses (C4's base-rate removal). Read-only. Output: out/s6/pattern_shift.json."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import children_read as R  # noqa: E402
import compare as C  # noqa: E402
import vecread as vr  # noqa: E402

P = [i for i, k in enumerate(R.K) if vr.is_pattern([R.name[k][0]], [R.name[k][1]])[0]]
o = sorted(P, key=lambda i: -R.shift[i])
gain, loss = o[:6], o[::-1][:6]
row = lambda i: (R.name[R.K[i]][0], round(float(R.p184[i]), 2), round(float(R.pT[i]), 2))
out = {"n_pattern": len(P), "gain": [row(i) for i in gain], "loss": [row(i) for i in loss], "kids": {}}
for nm, S in (("gain", gain), ("loss", loss)):
    m = R.R41[:, S].mean(1)
    for c in R.KIDS:
        out["kids"].setdefault(c, {})[nm] = round(float((m < m[c]).mean()), 2)
out["write184"] = C.card_text(("A", 184), kinds=("write",))["write"]
json.dump(out, open(os.path.join(R.CLEAN, "neurons/out/s6/pattern_shift.json"), "w"), indent=1)

print("\n=== PATTERN anchors only:", len(P))
print("gain:", ", ".join(f"{n} {a:+.1f} -> {b:+.1f}" for n, a, b in out["gain"]))
print("loss:", ", ".join(f"{n} {a:+.1f} -> {b:+.1f}" for n, a, b in out["loss"]))
for c in R.KIDS:
    print(f"child {c} ({'cut' if c in R.CUT else 'kept'}): gain pct {out['kids'][c]['gain']}, loss pct {out['kids'][c]['loss']}")
print("184 write:", out["write184"])

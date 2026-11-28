# scale: neurons=the 7 children of neuron 184 (full network layer4.1 inner 17, 116, 143, 226, 237, 463, 500); net=A only; photos=20,000 ImageNet val (reading + judge only); where=mac
"""Session 7: checklist reading of the 7 children of neuron 184 (NEURON-CHECKLIST.md steps 1-5 + judge sheets).
The same tool as neurons/read3.py (used on neuron 184), moved one layer down.

Usage (through the torch lock):
  curves/.venv/bin/python -I distill/fanout/torchq.py --who s7 -- curves/.venv/bin/python -I neurons/s7/children_crops.py

Object (picked by): children of neuron 184 by the tree rule tr["parent"] (neurons/s5/children.py, DEFINITIONS.md).
Per child (layer4.1 inner channel, 7 x 7 grid), on READ photos (every 5th val photo, offset 0):
  crops    pos pole = each photo's max cell, neg pole = min cell (pre-activation, bn1 out). Bands: top = ranks 0-15,
           strong = 16 evenly spaced from ranks 16-250. Window = 4 cells centred on the cell, grey outside the photo.
  votes    the READ: per layer4.0 output channel (the stream it reads, after ReLU), its share of the pre-activation at
           the pole cells (3 x 3 kernel, stride 1, bn1 scale). Each voter is shown by the intersection image of its own
           top windows in the stream.
  parent   neuron 184's activation (layer4.0 inner, after ReLU, same 7 x 7 grid) at the child's pole cells, against
           its mean over all cells and photos. Is the parent on when the child fires?
Judge sheets (held photos, every 5th val photo, offset 1): per child and pole, 24 target crops + 24 distractors (the
top crop of 24 other layer4.1 inner channels, not children of 184, seeded), shuffled, numbered. Key in out/s7/_key/.
No class labels anywhere."""
import json, os, sys, zlib
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
CLEAN = "/Users/shonusengupta/Cale_Experimentation/research/clean"
OUT = os.path.join(CLEAN, "neurons", "out", "s7"); KEY = os.path.join(OUT, "_key")
os.makedirs(OUT, exist_ok=True); os.makedirs(KEY, exist_ok=True)
for p in ("distill", "distill/tree", "distill/fanout"):
    sys.path.insert(0, os.path.join(CLEAN, p))
import build as TB, board  # noqa: E402
torch.set_grad_enabled(False)
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
PX = np.load(os.path.join(CLEAN, "hf/imagenet/val_224.npy"), mmap_mode="r")
READ = np.arange(0, 50000, 5)
HELD = np.arange(1, 50000, 5)
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
PARENT = 184
KIDS = [17, 116, 143, 226, 237, 463, 500]
CUT = {17, 116, 143, 500}
# blind ids: readers and judges see only these (shuffled order, fixed seed)
_perm = np.random.default_rng(1207).permutation(len(KIDS))
BLIND = {KIDS[i]: f"C{n + 1}" for n, i in enumerate(_perm)}

A = board.r18_A().cpu().eval()
rng = np.random.default_rng(7)
DISTR = [int(c) for c in rng.choice([c for c in range(512) if c not in KIDS], 24, replace=False)]
UNITS = KIDS + DISTR
K = 32


def aff(bn):
    return TB._bn_affine(bn)


def prep(rows):
    return (torch.from_numpy(np.asarray(PX[rows])).permute(0, 3, 1, 2).float() / 255 - MEAN) / STD


def topk_merge(old, vals, idx):
    if old is None:
        return vals, idx
    v = torch.cat([old[0], vals], 1); i = torch.cat([old[1], idx], 1)
    t = v.topk(K, dim=1)
    return t.values, torch.gather(i, 1, t.indices)


def stream(m, x):
    s3 = m.layer3(m.layer2(m.layer1(m.maxpool(m.relu(m.bn1(m.conv1(x)))))))
    b0 = m.layer4[0]
    par = F.relu(b0.bn1(b0.conv1(s3)))[:, PARENT]
    return b0(s3), par


def forward(rows, want_top):
    m = A.to(DEV); b1 = m.layer4[1]
    maps, pars, s4top = [], [], None
    for a in range(0, len(rows), 250):
        s4, par = stream(m, prep(rows[a:a + 250]).to(DEV))
        maps.append(b1.bn1(b1.conv1(s4))[:, UNITS].flatten(2).permute(0, 2, 1).cpu())
        pars.append(par.flatten(1).cpu())
        if want_top:
            flat = s4.flatten(2).permute(1, 0, 2).reshape(s4.shape[1], -1).cpu()
            tv = flat.topk(K, dim=1)
            s4top = topk_merge(s4top, tv.values, tv.indices + a * 49)
    m.cpu()
    M = torch.cat(maps)
    return {"maps": {u: M[..., j] for j, u in enumerate(UNITS)}, "par": torch.cat(pars), "s4top": s4top}


FW = forward(READ, True)
FH = forward(HELD, False)
print("forward done", flush=True)


# ------------------------------------------------------------------ drawing (as read3.py)
def band_cells(Mp, pole, n_top=16, n_strong=16):
    v = Mp if pole == "pos" else -Mp
    best = v.max(1)
    o = best.values.argsort(descending=True)
    sel = torch.cat([o[:n_top], o[torch.linspace(n_top, 250, n_strong).long()]]) if n_strong else o[:n_top]
    return [(int(i), int(best.indices[i]), float(Mp[i, best.indices[i]])) for i in sel]


def window(rows, img_i, cell, grid, cells=4):
    c = 224 // grid; w = cells * c
    im = np.pad(np.asarray(PX[rows[img_i]], np.float32), ((w, w), (w, w), (0, 0)), mode="constant", constant_values=128.0)
    rr, kk = divmod(int(cell), grid)
    cy, cx = int((rr + .5) * c) + w, int((kk + .5) * c) + w
    return im[cy - w // 2:cy + w // 2, cx - w // 2:cx + w // 2]


def edges(a):
    g = a.mean(2); gy, gx = np.gradient(g); return np.hypot(gx, gy)


def to_img(a, S, grey=False):
    if grey:
        a = a / (np.quantile(a, .99) + 1e-6) * 255
        a = np.repeat(np.clip(a, 0, 255)[..., None], 3, 2)
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).resize((S, S))


def tile(rows, i, cell, grid, T=120):
    t = Image.new("RGB", (2 * T, T), "white")
    t.paste(to_img(window(rows, i, cell, grid), T), (0, 0))
    whole = Image.fromarray(np.asarray(PX[rows[i]])).resize((T, T)); dw = ImageDraw.Draw(whole)
    c = T / grid; r_, k_ = divmod(cell, grid)
    dw.rectangle([(k_ + .5) * c - 2 * c, (r_ + .5) * c - 2 * c, (k_ + .5) * c + 2 * c, (r_ + .5) * c + 2 * c], outline="red", width=2)
    t.paste(whole, (T, 0))
    return t


def grid_sheet(tiles, labels, cols, path, title, T=120):
    rows_n = (len(tiles) + cols - 1) // cols
    img = Image.new("RGB", (cols * (2 * T + 10), 30 + rows_n * (T + 18)), "white"); dr = ImageDraw.Draw(img)
    dr.text((5, 5), title, fill="black")
    for n, (t, lab) in enumerate(zip(tiles, labels)):
        rr, cc = divmod(n, cols); x0, y0 = cc * (2 * T + 10), 30 + rr * (T + 18)
        img.paste(t, (x0, y0)); dr.text((x0, y0 + T + 2), lab, fill="black")
    img.save(path)


def intersect(rows, cells, grid):
    ws = [window(rows, i, c, grid) for i, c, _ in cells]
    return np.mean(ws, 0), np.mean([edges(w) for w in ws], 0)


def panel(items, path, title):
    S = 140
    img = Image.new("RGB", (2 * S + 300, 30 + len(items) * (S + 8)), "white"); dr = ImageDraw.Draw(img)
    dr.text((5, 5), title, fill="black")
    for r, (lab, cells, grid) in enumerate(items):
        c, e = intersect(READ, cells, grid)
        img.paste(to_img(c, S), (0, 30 + r * (S + 8))); img.paste(to_img(e, S, True), (S + 4, 30 + r * (S + 8)))
        dr.text((2 * S + 12, 30 + r * (S + 8) + S // 2), lab, fill="black")
    img.save(path)


def s4_cells(c, n=32):
    v, i = FW["s4top"]; i = i[c]
    return [(int(j // 49), int(j % 49), float(x)) for j, x in zip(i[:n], v[c][:n])]


# ------------------------------------------------------------------ per child
b1 = A.layer4[1]; s1, _ = aff(b1.bn1)
par_all = FW["par"]; par_mean = float(par_all.mean()); par_rate = float((par_all > 0).float().mean())
res = {"blind": {str(k): v for k, v in BLIND.items()}, "parent": PARENT, "parent_mean_all": round(par_mean, 4),
       "parent_fire_rate": round(par_rate, 3), "distractors": DISTR}
m = A.to(DEV)
for ch in KIDS:
    b = BLIND[ch]; Mp = FW["maps"][ch]
    out = {"blind": b, "cut_in_trained_50": ch in CUT, "fire_rate": round(float((Mp > 0).float().mean()), 3)}
    Kr = (b1.conv1.weight[ch] * s1[ch]).cpu()
    for pole in ("pos", "neg"):
        cells = band_cells(Mp, pole)
        grid_sheet([tile(READ, i, c, 7) for i, c, _ in cells], [("top" if n < 16 else "strong") + f" {v:.2f}" for n, (_, _, v) in enumerate(cells)],
                   4, os.path.join(OUT, f"{b}_{pole}_crops.png"), f"neuron {b}  pole {pole}  (4-cell windows, grey outside the photo + whole photo)")
        imgs = sorted({c[0] for c in cells}); pos_of = {im: j for j, im in enumerate(imgs)}
        s4, _ = stream(m, prep(READ[imgs]).to(DEV)); s4 = s4.cpu()
        V = []
        for im, cell, _ in cells:
            rr, cc = divmod(cell, 7)
            patch = F.pad(s4[pos_of[im]], (1, 1, 1, 1))[:, rr:rr + 3, cc:cc + 3]
            V.append((Kr * patch).sum((1, 2)))
        V = torch.stack(V).mean(0)
        up, dn = V.argsort(descending=True)[:5].tolist(), V.argsort()[:5].tolist()
        pv = [float(par_all[i, c]) for i, c, _ in cells[:16]]
        out[pole] = {"min_max": [round(cells[-1][2], 2), round(cells[0][2], 2)], "vote_sum": round(float(V.sum()), 3),
                     "up_voters": [(int(c), round(float(V[c]), 3)) for c in up], "down_voters": [(int(c), round(float(V[c]), 3)) for c in dn],
                     "parent_at_top16": round(float(np.mean(pv)), 4), "parent_on_share_top16": round(float(np.mean([v > 0 for v in pv])), 3)}
        items = [(f"{b} {pole} pole itself", cells, 7)]
        items += [(f"up voter s4:{c} ({float(V[c]):+.2f})", s4_cells(c), 7) for c in up[:3]]
        items += [(f"down voter s4:{c} ({float(V[c]):+.2f})", s4_cells(c), 7) for c in dn[:3]]
        panel(items, os.path.join(OUT, f"{b}_{pole}_intersect_voters.png"), f"neuron {b} {pole}: colour mean | edge mean")
    res[str(ch)] = out
m.cpu()

# ------------------------------------------------------------------ judge sheets (held photos)
key = {}
for ch in KIDS:
    b = BLIND[ch]; H = FH["maps"]
    for pole in ("pos", "neg"):
        tgt = band_cells(H[ch], pole, 24, 0)
        dis = [band_cells(H[c], "pos", 1, 0)[0] for c in DISTR]
        allc = [(c, 1) for c in tgt] + [(c, 0) for c in dis]
        order = np.random.default_rng(zlib.crc32(f"{b}{pole}".encode())).permutation(len(allc))
        allc = [allc[i] for i in order]
        sid = f"J_{b}_{pole}"
        grid_sheet([tile(HELD, i, c, 7) for (i, c, _), _ in allc], [f"#{n + 1}" for n in range(len(allc))], 6,
                   os.path.join(OUT, f"{sid}.png"), f"sheet {b} {pole} : 48 numbered tiles")
        key[sid] = [n + 1 for n, (_, t) in enumerate(allc) if t]
json.dump(key, open(os.path.join(KEY, "key.json"), "w"))
json.dump(res, open(os.path.join(KEY, "read.json"), "w"), indent=1)     # holds the blind map: readers never open _key/
print(json.dumps({str(ch): {"blind": res[str(ch)]["blind"], "fire": res[str(ch)]["fire_rate"],
                            "pos": res[str(ch)]["pos"]["min_max"], "neg": res[str(ch)]["neg"]["min_max"],
                            "par_pos": res[str(ch)]["pos"]["parent_at_top16"], "par_neg": res[str(ch)]["neg"]["parent_at_top16"]}
                  for ch in KIDS}, indent=0))
print("parent mean over all cells", round(par_mean, 4), "fire rate", round(par_rate, 3))

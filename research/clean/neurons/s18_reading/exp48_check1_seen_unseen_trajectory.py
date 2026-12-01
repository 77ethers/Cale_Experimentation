"""Milestone-1 Closeout — Check 1 (Fast 25x Precomputed-Trunk Edition: Seen-vs.-Unseen Trajectory Gate).

Exact non-circular Milestone-1 mechanistic bar (zero memorization, ground-truth labels):
  Precomputes frozen early-trunk features `(s3, zA)` ONCE across 2 augmented RandomResizedCrop+HFlip
  views of ALL ~11,200 ground-truth Animal training photos (`label < 400`, = 22,400 distinct views,
  ~2.2 GB fp16!), eliminating redundant 14-layer trunk + teacher passes so ALL 4 cuts x 2 wire scopes x
  5 starts run in ~6-10 minutes total on 1 GPU!

Starts (shared-batch `--multi`, per-start held-Animals LR selection from interior grid):
  1. `from_Z`              (raw deleted network)
  2. `from_NetS1_s16`      (old Session-16 zero-photo write-only build)
  3. `from_P5_OptB1_4k`    (new Phase-5 4,096 zero-photo probes + direct post-L40 solver)
  4. `from_P5_PostL41_4k`  (new Phase-5 4,096 zero-photo probes + 1-hop head-free post-L41 solver, l40-only)
  5. `from_Real_OptB1_2k`  (biased diagnostic: exact same post-L40 solver on 2,000 real ImageNet photos)

Evaluates at checkpoints `0, 25, 50, 100, 200, 400, 800, 1600, 2400` on ALL 5 splits:
  - `animals_seen` (<400, 400 test photos)
  - `objects_unseen` (>=400, 600 test photos)
  - `cifar100_1k` (1,000 foreign), `docs_285` (285 foreign), `shifted_1k` (1,000 color-shifted)
Plus `animals_train_clean` vs. `animals_held` anti-memorization audit and paired bootstrap 95% CIs!
"""
import argparse
import copy
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from torchvision.ops import roi_align

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s18_direct_cluster as dc  # noqa: E402
from exp47_check3_1hop_and_8192 import (  # noqa: E402
    build_weighted_master_gram_gpu,
    load_phase5_bank,
    solve_post_l41_lbfgs_gpu,
)

torch.set_grad_enabled(True)
USE_BF16 = (dc.DEV == "cuda") and bool(torch.cuda.is_bf16_supported())


def split_fn(lab):
    tr, held, te = [], [], []
    for c in range(1000):
        w = np.where(lab == c)[0]
        fit, odd = w[0::2], w[1::2]
        held += fit[8:10].tolist()
        te += odd[:5].tolist()
        tr += [i for k, i in enumerate(fit) if k not in (8, 9)] + odd[5:].tolist()
    return dict(train=np.array(tr), held=np.array(held), test=np.array(te))


@torch.no_grad()
def newton_schulz_5(G, steps=5, eps=1e-7):
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.float()
    transposed = X.shape[0] > X.shape[1]
    if transposed:
        X = X.T
    X = X / (X.norm() + eps)
    for _ in range(steps):
        A_m = X @ X.T
        B_m = b * A_m + c * (A_m @ A_m)
        X = a * X + B_m @ X
    if transposed:
        X = X.T
    return X.to(G.dtype)


class SpectralMuonAdamW:
    def __init__(self, params, lr=1e-3, wd=1e-4, momentum=0.95, lr_1d_scale=0.25):
        self.mat_params = [p for p in params if p.ndim >= 2]
        self.vec_params = [p for p in params if p.ndim < 2]
        self.lr = lr
        self.wd = wd
        self.momentum = momentum
        self.lr_1d_scale = lr_1d_scale
        self.bufs = {id(p): torch.zeros_like(p) for p in self.mat_params}
        self.adam = torch.optim.AdamW(self.vec_params, lr=lr * lr_1d_scale, weight_decay=0.0) if self.vec_params else None

    def set_lr(self, lr):
        self.lr = lr
        if self.adam is not None:
            for g in self.adam.param_groups:
                g["lr"] = lr * self.lr_1d_scale

    def zero_grad(self):
        for p in self.mat_params:
            p.grad = None
        if self.adam is not None:
            self.adam.zero_grad(set_to_none=True)

    @torch.no_grad()
    def step(self):
        lr = self.lr
        for p in self.mat_params:
            if p.grad is None:
                continue
            g = p.grad
            buf = self.bufs[id(p)]
            buf.mul_(self.momentum).add_(g)
            u = g.add(buf, alpha=self.momentum)
            u2d = u.reshape(u.shape[0], -1)
            orth = newton_schulz_5(u2d, steps=5).reshape_as(p)
            scale = 0.2 * math.sqrt(max(1.0, u2d.shape[0] / max(u2d.shape[1], 1)))
            if self.wd > 0:
                p.mul_(1.0 - lr * self.wd)
            p.add_(orth, alpha=-lr * scale)
        if self.adam is not None:
            self.adam.step()


def make_NetS1(A, cpack):
    m = dc.make_Z(A, cpack["D"])
    K_t = torch.as_tensor(cpack["K"], dtype=torch.long, device=dc.DEV)
    b0 = m.layer4[0]
    sd, _ = dc.bn_affine(b0.downsample[1])
    with torch.no_grad():
        b0.conv2.weight[:, K_t] += cpack["dW2_K"].to(dc.DEV, dtype=b0.conv2.weight.dtype)
        dskip = cpack["dSKIP"].to(dc.DEV, dtype=b0.downsample[0].weight.dtype)
        b0.downsample[0].weight[:, :, 0, 0] += dskip.T / sd[:, None]
        b0.bn2.bias += cpack["d_bn2_bias"].to(dc.DEV, dtype=b0.bn2.bias.dtype)
    dc.apply_deleted_mask_(m, torch.as_tensor(cpack["D"], dtype=torch.long, device=dc.DEV))
    return m


def forward_trunk_s3_gpu(A, xb):
    return A.layer3(A.layer2(A.layer1(A.maxpool(A.relu(A.bn1(A.conv1(xb)))))))


def sample_aug_batch(X_pool, bs, g, mix=0.25):
    idx = torch.randint(0, len(X_pool), (bs,), generator=g)
    img = X_pool[idx.to(X_pool.device)].to(dc.DEV, non_blocking=True).float() / 255.0
    area = torch.empty(bs).uniform_(0.35, 1.0, generator=g) * (256 * 256)
    logr = torch.empty(bs).uniform_(math.log(3 / 4), math.log(4 / 3), generator=g)
    w = (area * logr.exp()).sqrt().clamp(32, 256)
    h = (area / logr.exp()).sqrt().clamp(32, 256)
    x0 = torch.rand(bs, generator=g) * (256 - w)
    y0 = torch.rand(bs, generator=g) * (256 - h)
    boxes = torch.stack([torch.arange(bs).float(), x0, y0, x0 + w, y0 + h], 1).to(dc.DEV)
    out = roi_align(img, boxes, output_size=224, spatial_scale=1.0, sampling_ratio=2, aligned=True)
    flip = (torch.rand(bs, generator=g) < 0.5).to(dc.DEV)
    out = torch.where(flip.view(-1, 1, 1, 1), out.flip(3), out)
    if mix > 0 and torch.rand(1, generator=g).item() < mix:
        lam = torch.rand(bs, generator=g).to(dc.DEV).view(-1, 1, 1, 1)
        out = lam * out + (1.0 - lam) * out[torch.randperm(bs, generator=g).to(dc.DEV)]
    return (out - dc.MEAN.to(dc.DEV)) / dc.STD.to(dc.DEV)


@torch.no_grad()
def precompute_animals_s3_cache(A, X_animals, n_views=2, bs=256, seed=1848):
    """Precompute frozen early-trunk (s3, zA) fp16 cache across n_views augmented crops -> 25x speedup!"""
    N = len(X_animals)
    tot = N * n_views
    use_gpu = (dc.DEV == "cuda") and (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3) >= 15.0)
    store_dev = dc.DEV if use_gpu else "cpu"
    s3_cache = torch.empty((tot, 256, 14, 14), dtype=torch.float16, device=store_dev)
    zA_cache = torch.empty((tot, 1000), dtype=torch.float16, device=store_dev)
    g = torch.Generator().manual_seed(seed)
    pos = 0
    for v in range(n_views):
        for i in range(0, N, bs):
            cur = min(bs, N - i)
            img = X_animals[i:i + cur].to(dc.DEV, non_blocking=True).float() / 255.0
            if v == 0:
                # Center crop + optional flip
                x0 = torch.full((cur,), 16.0)
                y0 = torch.full((cur,), 16.0)
                boxes = torch.stack([torch.arange(cur).float(), x0, y0, x0 + 224.0, y0 + 224.0], 1).to(dc.DEV)
            else:
                area = torch.empty(cur).uniform_(0.35, 1.0, generator=g) * (256 * 256)
                logr = torch.empty(cur).uniform_(math.log(3 / 4), math.log(4 / 3), generator=g)
                w = (area * logr.exp()).sqrt().clamp(32, 256)
                h = (area / logr.exp()).sqrt().clamp(32, 256)
                x0 = torch.rand(cur, generator=g) * (256 - w)
                y0 = torch.rand(cur, generator=g) * (256 - h)
                boxes = torch.stack([torch.arange(cur).float(), x0, y0, x0 + w, y0 + h], 1).to(dc.DEV)
            out = roi_align(img, boxes, output_size=224, spatial_scale=1.0, sampling_ratio=2, aligned=True)
            flip = (torch.rand(cur, generator=g) < 0.5).to(dc.DEV)
            out = torch.where(flip.view(-1, 1, 1, 1), out.flip(3), out)
            xb = (out - dc.MEAN.to(dc.DEV)) / dc.STD.to(dc.DEV)
            s3 = forward_trunk_s3_gpu(A, xb)
            zA = A.fc(torch.flatten(A.avgpool(A.layer4(s3)), 1))
            s3_cache[pos:pos + cur] = s3.half().to(store_dev)
            zA_cache[pos:pos + cur] = zA.half().to(store_dev)
            pos += cur
    return s3_cache, zA_cache


def unfreeze_scope(m, scope):
    for p in m.parameters():
        p.requires_grad_(False)
    if scope == "l40_only":
        for p in m.layer4[0].parameters():
            p.requires_grad_(True)
    elif scope == "stage4_all":
        for mod in (m.layer4, m.fc):
            for p in mod.parameters():
                p.requires_grad_(True)
    else:
        raise ValueError(scope)
    return [p for p in m.parameters() if p.requires_grad]


def run_animals_trajectory(
    D, K, start_models, scope, s3_cache, zA_cache, suites, z_kls,
    animals_held_s3, animals_held_zA, animals_tr_s3, animals_tr_zA,
    steps=1600, pilot_steps=60, bs=128, log_steps=(0, 25, 50, 100, 200, 400, 800, 1600),
    smoke=False, seed=1848,
):
    D_t = torch.as_tensor(D, dtype=torch.long, device=dc.DEV)
    snames = ("animals_seen", "objects_unseen", "cifar100_1k", "docs_285", "shifted_1k")
    n_pool = len(s3_cache)

    # 1) Fair per-start pilot LR screen on animals_held (shared-batch across starts!)
    ts_p = time.time()
    lr_grid = [3e-4, 1e-3, 3e-3, 1e-2] if not smoke else [3e-4, 1e-3]
    pilot_steps = 8 if smoke else int(pilot_steps)
    names = list(start_models.keys())
    pilot_res = {nm: {} for nm in names}
    best_lr_map = {nm: lr_grid[0] for nm in names}
    best_hkl_map = {nm: 1e9 for nm in names}

    for lr in lr_grid:
        p_models, p_opts = {}, {}
        for nm in names:
            mp = copy.deepcopy(start_models[nm]).to(dc.DEV).eval()
            dc.apply_deleted_mask_(mp, D_t)
            p_models[nm] = mp
            p_opts[nm] = SpectralMuonAdamW(unfreeze_scope(mp, scope), lr=lr, wd=1e-4, lr_1d_scale=0.25)
        gp = torch.Generator().manual_seed(seed + 11)
        warm = max(2, pilot_steps // 10)
        for st in range(1, pilot_steps + 1):
            cur = lr * min(1.0, st / warm)
            idx = torch.randint(0, n_pool, (bs,), generator=gp).to(s3_cache.device)
            s3_b = s3_cache[idx].to(dc.DEV, non_blocking=True).float()
            zA_b = zA_cache[idx].to(dc.DEV, non_blocking=True).float()
            for nm in names:
                p_opts[nm].set_lr(cur)
                mp = p_models[nm]
                mp.eval()
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=USE_BF16):
                    zm = mp.fc(torch.flatten(mp.avgpool(mp.layer4(s3_b)), 1))
                loss = dc.kl_rows(zA_b, zm).mean()
                p_opts[nm].zero_grad()
                loss.backward()
                p_opts[nm].step()
                dc.apply_deleted_mask_(mp, D_t)
        for nm in names:
            _, hk = dc.eval_stage4(p_models[nm], animals_held_s3, animals_held_zA)
            hkl = float(hk.mean())
            pilot_res[nm][f"{lr:.0e}"] = round(hkl, 6)
            if np.isfinite(hkl) and hkl < best_hkl_map[nm]:
                best_hkl_map[nm] = hkl
                best_lr_map[nm] = lr
    print(f"    [{scope:<10}] pilot done in {time.time()-ts_p:.1f}s | best_lrs={best_lr_map}", flush=True)

    # 2) Full shared-batch trajectory across ALL starts (each at its own held-selected LR!)
    models, opts = {}, {}
    for nm in names:
        mm = copy.deepcopy(start_models[nm]).to(dc.DEV).eval()
        dc.apply_deleted_mask_(mm, D_t)
        models[nm] = mm
        opts[nm] = SpectralMuonAdamW(unfreeze_scope(mm, scope), lr=best_lr_map[nm], wd=1e-4, lr_1d_scale=0.25)

    trajs = {nm: [] for nm in names}
    kls_step0 = {nm: {} for nm in names}
    kls_peak_obj = {nm: dict(step=0, rec=-1e9, kls=None) for nm in names}
    kls_final = {nm: {} for nm in names}

    def eval_checkpoint(step):
        for nm in names:
            mm = models[nm]
            with torch.no_grad():
                assert dc.verify_deleted_zero(mm, D) == 0.0
            row = dict(step=int(step))
            cur_kls = {}
            for sn in snames:
                r, kl = dc.eval_stage4(mm, suites[sn]["s3_dev"], suites[sn]["zA"], kl_Z=z_kls[sn])
                row[sn] = r["rec"]
                row[f"{sn}_kl"] = r["kl"]
                cur_kls[sn] = kl
            row["foreign3"] = round(float(np.mean([row["cifar100_1k"], row["docs_285"], row["shifted_1k"]])), 5)
            row["unseen4"] = round(float(np.mean([row["objects_unseen"], row["cifar100_1k"], row["docs_285"], row["shifted_1k"]])), 5)
            if step == 0 or step == steps:
                _, k_tr = dc.eval_stage4(mm, animals_tr_s3, animals_tr_zA)
                _, k_he = dc.eval_stage4(mm, animals_held_s3, animals_held_zA)
                row["animals_train_kl"] = round(float(k_tr.mean()), 6)
                row["animals_held_kl"] = round(float(k_he.mean()), 6)
            trajs[nm].append(row)
            if step == 0:
                kls_step0[nm] = cur_kls
            if row["objects_unseen"] > kls_peak_obj[nm]["rec"]:
                kls_peak_obj[nm] = dict(step=int(step), rec=row["objects_unseen"], kls=cur_kls)
            if step == steps:
                kls_final[nm] = cur_kls

    log_set = set(log_steps)
    eval_checkpoint(0)

    g = torch.Generator().manual_seed(seed)
    warm = max(2, steps // 20)
    for st in range(1, steps + 1):
        f = (st / warm) if st <= warm else 0.5 * (1.0 + math.cos(math.pi * (st - warm) / max(1, steps - warm)))
        idx = torch.randint(0, n_pool, (bs,), generator=g).to(s3_cache.device)
        s3_b = s3_cache[idx].to(dc.DEV, non_blocking=True).float()
        zA_b = zA_cache[idx].to(dc.DEV, non_blocking=True).float()
        for nm in names:
            opts[nm].set_lr(best_lr_map[nm] * max(f, 0.05))
            mm = models[nm]
            mm.eval()
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=USE_BF16):
                zm = mm.fc(torch.flatten(mm.avgpool(mm.layer4(s3_b)), 1))
            loss = dc.kl_rows(zA_b, zm).mean()
            opts[nm].zero_grad()
            loss.backward()
            opts[nm].step()
            dc.apply_deleted_mask_(mm, D_t)

        if st in log_set:
            eval_checkpoint(st)
            if st in (400, 800, 1600, steps):
                print(f"      [{scope:<10}] step {st}/{steps} ({time.time()-ts_p:.1f}s)", flush=True)

    summary = {}
    for nm in names:
        t0_r, tf_r = trajs[nm][0], trajs[nm][-1]
        max_obj = max(r["objects_unseen"] for r in trajs[nm]) - t0_r["objects_unseen"]
        max_f3 = max(r["foreign3"] for r in trajs[nm]) - t0_r["foreign3"]
        max_u4 = max(r["unseen4"] for r in trajs[nm]) - t0_r["unseen4"]
        boot_peak = {sn: dc.paired_boot_diff(kls_peak_obj[nm]["kls"][sn], kls_step0[nm][sn], z_kls[sn]) for sn in snames}
        boot_final = {sn: dc.paired_boot_diff(kls_final[nm][sn], kls_step0[nm][sn], z_kls[sn]) for sn in snames}
        summary[nm] = dict(
            lr=best_lr_map[nm],
            step0=t0_r,
            final=tf_r,
            peak_obj_step=kls_peak_obj[nm]["step"],
            delta_seen_final=round(tf_r["animals_seen"] - t0_r["animals_seen"], 5),
            delta_obj_final=round(tf_r["objects_unseen"] - t0_r["objects_unseen"], 5),
            max_obj_climb=round(max_obj, 5),
            max_foreign3_climb=round(max_f3, 5),
            max_unseen4_climb=round(max_u4, 5),
            boot_peak_vs_s0=boot_peak,
            boot_final_vs_s0=boot_final,
        )
        print(
            f"    [{scope:<10}] {nm:<18} (lr={best_lr_map[nm]:.0e}) | "
            f"s0(An={t0_r['animals_seen']*100:5.1f} Ob={t0_r['objects_unseen']*100:5.1f} F3={t0_r['foreign3']*100:5.1f}) -> "
            f"fin(An={tf_r['animals_seen']*100:5.1f} Ob={tf_r['objects_unseen']*100:5.1f} F3={tf_r['foreign3']*100:5.1f}) | "
            f"max_climb: Ob={max_obj*100:+5.2f} F3={max_f3*100:+5.2f} (pk@{kls_peak_obj[nm]['step']}) | "
            f"tr/he={tf_r['animals_train_kl']:.4f}/{tf_r['animals_held_kl']:.4f}",
            flush=True,
        )

    return dict(best_lr_map=best_lr_map, pilot_hkl=pilot_res, trajs=trajs, summary=summary)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default="/tmp/gpu_scratch/s17_in/s17_bundle.pt")
    ap.add_argument("--shard_dirs", default="/tmp/gpu_scratch/phase5_wiring/out_p5_v2,/tmp/gpu_scratch/phase5_wiring/out_p5_s1")
    ap.add_argument("--clean_dir", default="/tmp/gpu_scratch/n6/clean")
    ap.add_argument("--out_dir", default="/tmp/gpu_scratch/m1_closeout")
    ap.add_argument("--out_name", default="exp48_check1_seen_unseen_trajectory.json")
    ap.add_argument("--cuts", default="n11,n192,w50p_40,n384")
    ap.add_argument("--steps", type=int, default=1600)
    ap.add_argument("--pilot_steps", type=int, default=60)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"=== Check 1 (Fast Cached-Trunk): Seen-vs-Unseen Trajectory Gate | DEV={dc.DEV} | smoke={args.smoke} ===", flush=True)

    p_net = os.path.join(args.clean_dir, "curves/map_agents/resnet18")
    if os.path.isdir(p_net) and p_net not in sys.path:
        sys.path.insert(0, p_net)
    import net  # noqa: E402

    bundle = torch.load(args.bundle, map_location="cpu", weights_only=False)
    dirs = [d.strip() for d in args.shard_dirs.split(",") if d.strip()]
    s3_4k, sw_4k, _ = load_phase5_bank(dirs, smoke=args.smoke)

    A = torchvision.models.resnet18(weights="IMAGENET1K_V1").to(dc.DEV).eval()
    for p in A.parameters():
        p.requires_grad_(False)
    G_4k = build_weighted_master_gram_gpu(A, s3_4k, sw_4k, bs=256)

    ph = net.Photos("read")
    sp = split_fn(ph.lab)
    train_rows = sp["train"]
    held_rows = bundle["held_rows"]
    test_rows = bundle["test_rows"]

    def _load_norm_rows(rows):
        return torch.cat([ph.tensor(rows[i:i + 500]).float() for i in range(0, len(rows), 500)])

    anim_tr_rows = train_rows[ph.lab[train_rows] < 400]
    if args.smoke:
        anim_tr_rows = anim_tr_rows[:128]
        args.steps = 12
        args.bs = 16
    print(f"Loading {len(anim_tr_rows)} ground-truth Animals-only train photos & precomputing 2-view s3 cache...", flush=True)
    X_animals = torch.empty((len(anim_tr_rows), 3, 256, 256), dtype=torch.uint8)
    for i in range(0, len(anim_tr_rows), 1000):
        part = anim_tr_rows[i:i + 1000]
        raw = torch.from_numpy(ph.raw(part).copy()).permute(0, 3, 1, 2).float()
        up = F.interpolate(raw, size=256, mode="bilinear", align_corners=False, antialias=True)
        X_animals[i:i + len(part)] = up.round().clamp(0, 255).to(torch.uint8)
    s3_cache, zA_cache = precompute_animals_s3_cache(A, X_animals, n_views=(1 if args.smoke else 2), bs=256)
    del X_animals
    print(f"Cached {len(s3_cache)} augmented Animal (s3, zA) views on {s3_cache.device} in {time.time()-t0:.1f}s!", flush=True)

    # Biased diagnostic 2,000 real ImageNet photos
    n_real = 32 if args.smoke else 2000
    real_rows = train_rows[::max(1, len(train_rows) // n_real)][:n_real]
    s3_real_2k = dc.forward_trunk_s3(A, _load_norm_rows(real_rows)).cpu()
    G_real_2k = build_weighted_master_gram_gpu(A, s3_real_2k, torch.ones(len(s3_real_2k)), bs=256)

    # Eval splits
    te_lab_all = ph.lab[test_rows].astype(np.int64)
    an_te_idx = np.where(te_lab_all < 400)[0]
    ob_te_idx = np.where(te_lab_all >= 400)[0]
    if args.smoke:
        an_te_idx, ob_te_idx = an_te_idx[:16], ob_te_idx[:16]
    n_ev = 32 if args.smoke else 1000

    anim_te_x = _load_norm_rows(test_rows[an_te_idx])
    obj_te_x = _load_norm_rows(test_rows[ob_te_idx])
    raw_te_u8 = torch.from_numpy(ph.raw(test_rows[:n_ev]).copy()).permute(0, 3, 1, 2)
    shift_x = dc.apply_color_shift(raw_te_u8)
    cifar_x = dc.cifar_u8_to_norm224(bundle["ood_cifar100_u8"][:n_ev])
    docs_x = dc.decode_doc_jpegs(bundle["ood_docs_jpegs"][:min(n_ev, len(bundle["ood_docs_jpegs"]))])

    he_lab_all = ph.lab[held_rows].astype(np.int64)
    an_he_rows = held_rows[he_lab_all < 400][:(16 if args.smoke else 400)]
    an_tr_clean_rows = anim_tr_rows[::max(1, len(anim_tr_rows) // (16 if args.smoke else 400))][:(16 if args.smoke else 400)]
    an_he_s3 = dc.forward_trunk_s3(A, _load_norm_rows(an_he_rows)).to(dc.DEV)
    an_tr_s3 = dc.forward_trunk_s3(A, _load_norm_rows(an_tr_clean_rows)).to(dc.DEV)
    with torch.no_grad():
        an_he_zA = A.fc(torch.flatten(A.avgpool(A.layer4(an_he_s3)), 1)).float().cpu()
        an_tr_zA = A.fc(torch.flatten(A.avgpool(A.layer4(an_tr_s3)), 1)).float().cpu()

    suites = {}
    for sn, xx in (
        ("animals_seen", anim_te_x),
        ("objects_unseen", obj_te_x),
        ("cifar100_1k", cifar_x),
        ("docs_285", docs_x),
        ("shifted_1k", shift_x),
    ):
        s3_d = dc.forward_trunk_s3(A, xx).to(dc.DEV)
        with torch.no_grad():
            zA = torch.cat([A.fc(torch.flatten(A.avgpool(A.layer4(s3_d[i:i + 256])), 1)).float().cpu() for i in range(0, len(s3_d), 256)])
        _, kl_id = dc.eval_stage4(A, s3_d, zA)
        assert float(kl_id.max()) < 1e-4
        suites[sn] = dict(s3_dev=s3_d, zA=zA)

    cut_list = ["n192"] if args.smoke else [c.strip() for c in args.cuts.split(",") if c.strip()]
    max_it = 3 if args.smoke else 60
    bs_lb = 16 if args.smoke else 512
    log_steps = (0, 4, 8, 12) if args.smoke else tuple(sorted(set([0, 25, 50, 100, 200, 400, 800, args.steps])))

    out = dict(dev=dc.DEV, smoke=args.smoke, n_animals_views=len(s3_cache), steps=args.steps, cuts={})
    for cn in cut_list:
        tc = time.time()
        cpack = bundle["cuts"][cn]
        D, K = cpack["D"], cpack["K"]
        print(f"\n================ CUT {cn} (deleted={len(D)}/512) ================", flush=True)

        m_Z = dc.make_Z(A, D)
        z_kls = {sn: dc.eval_stage4(m_Z, suites[sn]["s3_dev"], suites[sn]["zA"])[1] for sn in suites}
        m_net_s16 = make_NetS1(A, cpack)

        m_W0_4k = dc.apply_write_only_gram(A, G_4k, D, K, ridge_K=1e-4, ridge_X=1e-3)
        m_p5_l40, _ = dc.solve_direct_nonlinear_lbfgs_gpu(
            A, m_W0_4k, s3_4k, sw_4k, D, K, objective="post_relu", max_iter=max_it, prox_wd=0.0, bs=bs_lb
        )
        m_p5_l41, _ = solve_post_l41_lbfgs_gpu(
            A, m_p5_l40, s3_4k, sw_4k, D, K, unlock_l41=False, max_iter=max_it, bs=bs_lb
        )
        m_W0_real = dc.apply_write_only_gram(A, G_real_2k, D, K, ridge_K=1e-4, ridge_X=1e-3)
        m_real_l40, _ = dc.solve_direct_nonlinear_lbfgs_gpu(
            A, m_W0_real, s3_real_2k, None, D, K, objective="post_relu", max_iter=max_it, prox_wd=0.0, bs=bs_lb
        )

        starts = dict(
            from_Z=m_Z,
            from_NetS1_s16=m_net_s16,
            from_P5_OptB1_4k=m_p5_l40,
            from_P5_PostL41_4k=m_p5_l41,
            from_Real_OptB1_2k=m_real_l40,
        )

        print(f"    Built all 5 starts in {time.time()-tc:.1f}s!", flush=True)
        cut_out = {}
        for scope in ("l40_only", "stage4_all"):
            cut_out[scope] = run_animals_trajectory(
                D, K, starts, scope, s3_cache, zA_cache, suites, z_kls,
                an_he_s3, an_he_zA, an_tr_s3, an_tr_zA,
                steps=args.steps, pilot_steps=args.pilot_steps, bs=args.bs, log_steps=log_steps, smoke=args.smoke,
            )
        cut_out["sec"] = round(time.time() - tc, 1)
        out["cuts"][cn] = cut_out
        out["elapsed_sec"] = round(time.time() - t0, 1)
        json.dump(out, open(os.path.join(args.out_dir, args.out_name), "w"), indent=1)
        print(f"  Completed CUT {cn} in {cut_out['sec']}s (total {out['elapsed_sec']}s)", flush=True)

    print(f"\nSaved Check 1 in {out['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()

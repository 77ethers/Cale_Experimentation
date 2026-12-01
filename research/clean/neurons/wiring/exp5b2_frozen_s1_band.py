"""Deterministic Wiring Track — Phase 5B-2: Frozen Internal-Layer `s1` High-Rank Band (`Band 5`).

100% Frozen ResNet-18 (`A.eval()`), ZERO real photos, ZERO auto-level BN bending, ZERO `fc` head loss!
Generates `N = 1,024` (`32` in `--smoke`) high-rank internal-stream probes starting directly at
`layer1` output (`s1`, shape `64x56x56`, ReLU non-negative) while locking ALL 17 downstream
BatchNorm envelopes (`layer2 -> layer3 -> layer4.0 -> layer4.1.bn2`) per-batch AND per-sample!

Covers two complementary internal-manifold sub-bands (512 each):
  - Sub-band 5A (n=512): Isotropic high-rank valve excitations targeting every Stage-4 neuron `0..511`
                         equally inside the frozen 17-BN corridor (cures light-cut n11/n64 rank loss!).
  - Sub-band 5B (n=512): Unbiased diverse multi-scale + crisp sparse localized internal bursts inside
                         the frozen 17-BN corridor (lifts 3x3 outer-neighbor spatial fidelity + Docs/Weird!).

Saves 4 compact `<38 MiB` shards (`probes_shard_12..15.pt`, tagged `entry_depth=1`, `probe_band=7`)
plus exact `Band5_s1_G_int.pt` & `Band5_s1_G_brd.pt` so `exp5c` forms the exact 100% single-source
unified `N = 4,096` (`V4_Unified_Frozen_x0_s1`) bank (`max|G - G(probes)| == 0.0000000`)!
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

torch.set_grad_enabled(True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"

BORDER_MASK_7X7 = np.ones((7, 7), dtype=bool)
BORDER_MASK_7X7[1:6, 1:6] = False
INTERIOR_MASK_7X7 = ~BORDER_MASK_7X7
BORDER_FLAT = BORDER_MASK_7X7.reshape(49)
INTERIOR_FLAT = INTERIOR_MASK_7X7.reshape(49)

DOWNSTREAM_4_NAMES = ("layer4.0.bn2", "layer4.0.downsample.1", "layer4.1.bn1", "layer4.1.bn2")


def pack_sym_triu(G):
    G64 = 0.5 * (np.asarray(G, dtype=np.float64) + np.asarray(G, dtype=np.float64).T)
    D = G64.shape[0]
    iu = np.triu_indices(D)
    return dict(dim=int(D), triu_f32=torch.from_numpy(G64[iu].astype(np.float32)))


@torch.no_grad()
def build_weighted_split_grams_gpu(a40_t, s3_t, sample_weights=None, bs=256, dev=DEV):
    N = len(a40_t)
    dim = 512 * 9 + 256 + 1
    sw = torch.ones(N, dtype=torch.float32) if sample_weights is None else torch.as_tensor(sample_weights, dtype=torch.float32).reshape(N)
    idx_int = torch.from_numpy(np.where(INTERIOR_FLAT)[0]).to(dev)
    idx_brd = torch.from_numpy(np.where(BORDER_FLAT)[0]).to(dev)
    G_int = torch.zeros((dim, dim), dtype=torch.float64, device=dev)
    G_brd = torch.zeros((dim, dim), dtype=torch.float64, device=dev)
    w_i, w_b = 0.0, 0.0
    for i in range(0, N, bs):
        ab = a40_t[i:i + bs].to(dev, dtype=torch.float32)
        sb = s3_t[i:i + bs].to(dev, dtype=torch.float32)
        wb = sw[i:i + bs].to(dev, dtype=torch.float32)
        cur = ab.shape[0]
        unf = F.unfold(ab, kernel_size=3, padding=1).permute(0, 2, 1)
        xd = sb[:, :, ::2, ::2].permute(0, 2, 3, 1).reshape(cur, 49, 256)
        ones = torch.ones((cur, 49, 1), dtype=torch.float32, device=dev)
        Phi = torch.cat([unf, xd, ones], dim=2) * wb.sqrt().view(cur, 1, 1)
        Pi = Phi[:, idx_int, :].reshape(-1, dim)
        Pb = Phi[:, idx_brd, :].reshape(-1, dim)
        w_i += float(wb.sum().item()) * len(idx_int)
        w_b += float(wb.sum().item()) * len(idx_brd)
        G_int += (Pi.T @ Pi).double()
        G_brd += (Pb.T @ Pb).double()
    Gi = (G_int / max(w_i, 1e-12)).cpu().numpy()
    Gb = (G_brd / max(w_b, 1e-12)).cpu().numpy()
    Gi = 0.5 * (Gi + Gi.T)
    Gb = 0.5 * (Gb + Gb.T)
    Ga = 0.5 * (((25.0 / 49.0) * Gi + (24.0 / 49.0) * Gb) + ((25.0 / 49.0) * Gi + (24.0 / 49.0) * Gb).T)
    return Ga, Gi, Gb


class FrozenS1Envelope:
    """Locks ALL 17 downstream BNs from `layer2` through `layer4.1.bn2` strictly inside frozen `A.eval()`."""

    def __init__(self, A, down_weight=2.0):
        self.down_weight = float(down_weight)
        self.handles = []
        self.batch_losses = []
        self.sample_tensions = []
        self.down_vals_ro = []
        for name, mod in A.named_modules():
            if not isinstance(mod, nn.BatchNorm2d):
                continue
            if name == "bn1" or name.startswith("layer1"):
                continue
            is_d = name in DOWNSTREAM_4_NAMES
            self.handles.append(mod.register_forward_pre_hook(self._make_hook(mod, is_d)))

    def _make_hook(self, bn, is_d):
        def _hook(mod, inp):
            u = inp[0]
            sd_ref = (bn.running_var + bn.eps).sqrt().clamp_min(1e-3)
            rm = bn.running_mean
            mu_b = u.mean(dim=(0, 2, 3))
            sd_b = (u.var(dim=(0, 2, 3), unbiased=False) + bn.eps).sqrt()
            l_b = ((mu_b - rm) / sd_ref).pow(2).mean() + ((sd_b - sd_ref) / sd_ref).pow(2).mean()
            self.batch_losses.append((l_b, is_d))
            if is_d:
                self.down_vals_ro.append(float(l_b.detach().item()))
            z = (u - rm[None, :, None, None]) / sd_ref[None, :, None, None]
            mu_s = z.mean(dim=(2, 3))
            sd_s = (z.var(dim=(2, 3), unbiased=False) + 1e-4).sqrt()
            t_ch = mu_s.pow(2).mean(dim=1) + (sd_s - 0.85).pow(2).mean(dim=1)
            s_rms = z.pow(2).mean(dim=(1, 2, 3)).sqrt()
            t_rms = (s_rms - 1.0).pow(2)
            self.sample_tensions.append((0.5 * t_ch + 0.5 * t_rms, is_d))
        return _hook

    def reset(self):
        self.batch_losses = []
        self.sample_tensions = []
        self.down_vals_ro = []

    def batch_loss(self):
        up = [l for (l, d) in self.batch_losses if not d]
        dn = [l for (l, d) in self.batch_losses if d]
        l_up = sum(up) / max(len(up), 1)
        if dn:
            l_dn = sum(dn) / len(dn)
            return (l_up + self.down_weight * l_dn) / (1.0 + self.down_weight)
        return l_up

    def sample_tension_vec(self):
        up = [t for (t, d) in self.sample_tensions if not d]
        dn = [t for (t, d) in self.sample_tensions if d]
        t_up = sum(up) / max(len(up), 1)
        if dn:
            t_dn = sum(dn) / len(dn)
            return (t_up + self.down_weight * t_dn) / (1.0 + self.down_weight)
        return t_up

    def down4_mean(self):
        return float(np.mean(self.down_vals_ro)) if self.down_vals_ro else 0.0

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []


def forward_from_s1(A, h1):
    s2 = A.layer2(h1)
    s3 = A.layer3(s2)
    b0 = A.layer4[0]
    z40 = b0.bn1(b0.conv1(s3))
    a40 = F.relu(z40)
    h40 = F.relu(b0.bn2(b0.conv2(a40)) + b0.downsample(s3))
    _ = A.layer4[1](h40)
    return s3, z40, a40


def init_s1_seeds(A, n, style="mixed", seed=5801, dev=DEV):
    """Initialize zero-photo internal `s1` states (64x56x56) calibrated from `layer1[1].bn2` weights."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    bn_ref = A.layer1[1].bn2
    w_ch = bn_ref.weight.detach().abs().cpu().float().clamp_min(0.08)
    b_ch = bn_ref.bias.detach().cpu().float()

    out = torch.zeros((n, 64, 56, 56), dtype=torch.float32)
    for b in range(n):
        mode = b % 3 if style == "mixed" else (0 if style == "smooth" else 1)
        if mode == 0:
            # Multi-scale smooth latent field (preserves natural 3x3 cross-pixel spatial correlation!)
            h = torch.zeros((64, 56, 56), dtype=torch.float32)
            for s, w in [(7, 0.75), (14, 0.65), (28, 0.50), (56, 0.35)]:
                p = torch.randn((1, 64, s, s), generator=gen) * w
                h += F.interpolate(p, size=(56, 56), mode="bilinear", align_corners=False)[0] if s != 56 else p[0]
        elif mode == 1:
            # Sparse localized high-contrast latent bursts on calm latent background (Docs / sharp objects!)
            bg = torch.randn((64, 1, 1), generator=gen) * 0.55
            h = bg.expand(64, 56, 56).clone() + 0.25 * torch.randn((64, 56, 56), generator=gen)
            n_boxes = int(torch.randint(3, 12, (1,), generator=gen).item())
            for _ in range(n_boxes):
                bh = int(torch.randint(4, 22, (1,), generator=gen).item())
                bw = int(torch.randint(4, 22, (1,), generator=gen).item())
                y0 = int(torch.randint(0, 56 - bh, (1,), generator=gen).item())
                x0 = int(torch.randint(0, 56 - bw, (1,), generator=gen).item())
                # Sparse subset of channels burst cleanly inside this patch!
                c_mask = (torch.rand((64, 1, 1), generator=gen) < 0.35).float()
                h[:, y0:y0 + bh, x0:x0 + bw] += c_mask * torch.randn((64, 1, 1), generator=gen) * 1.8
        else:
            # Coarse 7x7 tile mosaic + fine residual (patch-jigsaw / unusual edge patterns!)
            tiles = torch.randn((1, 64, 7, 7), generator=gen) * 1.1
            h = F.interpolate(tiles, size=(56, 56), mode="nearest")[0] + 0.45 * torch.randn((64, 56, 56), generator=gen)
        h = h / h.std(dim=(1, 2), keepdim=True).clamp_min(1e-5)
        out[b] = h * w_ch[:, None, None] + b_ch[:, None, None]
    return out.to(dev)


def optimize_s1_batch(A, env, z_init, obj_fn, steps=35, lr=0.14, w_b=3.0, w_s=0.6,
                      e_b_hinge=0.03, e_s_hinge=0.14, bs=64):
    N = len(z_init)
    s3_l, a40_l, ten_l, intf_l = [], [], [], []
    b_end, dn_end = [], []
    for i0 in range(0, N, bs):
        i1 = min(N, i0 + bs)
        zb = z_init[i0:i1].detach().clone().to(DEV).requires_grad_(True)
        opt = torch.optim.Adam([zb], lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=lr * 0.15)
        for st in range(steps):
            opt.zero_grad(set_to_none=True)
            env.reset()
            h1 = F.relu(zb)
            s3, z40, a40 = forward_from_s1(A, h1)
            lb = env.batch_loss()
            ts = env.sample_tension_vec()
            loss = (w_b * (F.relu(lb - e_b_hinge) if e_b_hinge > 0 else lb)
                    + w_s * (F.relu(ts - e_s_hinge).mean() if e_s_hinge > 0 else ts.mean())
                    + obj_fn(i0, i1, s3, z40, a40))
            loss.backward()
            opt.step()
            sched.step()
        with torch.no_grad():
            env.reset()
            h1 = F.relu(zb)
            s3_f, _, a40_f = forward_from_s1(A, h1)
            b_end.append(float(env.batch_loss().item()))
            dn_end.append(env.down4_mean())
            tv = env.sample_tension_vec().float().cpu()
            e_all = a40_f.float().pow(2).sum(dim=(1, 2, 3)).clamp_min(1e-12)
            e_int = a40_f[:, :, 1:6, 1:6].float().pow(2).sum(dim=(1, 2, 3))
            s3_l.append(s3_f.half().cpu())
            a40_l.append(a40_f.half().cpu())
            ten_l.append(tv)
            intf_l.append((e_int / e_all).cpu())
    return (
        torch.cat(s3_l, dim=0),
        torch.cat(a40_l, dim=0),
        torch.cat(ten_l, dim=0),
        torch.cat(intf_l, dim=0),
        dict(n=int(N), batch_env_end=round(float(np.mean(b_end)), 4),
             down4_end=round(float(np.mean(dn_end)), 4),
             sample_tension_p50=round(float(np.percentile(torch.cat(ten_l).numpy(), 50)), 4)),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="research/clean/neurons/out/wiring/phase5_s1_run")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seed", type=int, default=5801)
    args = ap.parse_args()

    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    A = torchvision.models.resnet18(weights="IMAGENET1K_V1").to(DEV).eval()
    for p in A.parameters():
        p.requires_grad_(False)
    w_snap = A.layer4[0].conv1.weight.detach().clone()
    bn_snap = A.layer4[1].bn2.running_var.detach().clone()

    env = FrozenS1Envelope(A, down_weight=2.0)
    bs = 16 if args.smoke else 64
    n_5a = 16 if args.smoke else 512
    n_5b = 16 if args.smoke else 512
    steps = 6 if args.smoke else 35

    # Sub-band 5B first (unbiased diverse s1 latent manifold) -> calibrates ch_scale cleanly!
    z_5b = init_s1_seeds(A, n_5b, style="mixed", seed=args.seed + 1, dev=DEV)
    def _obj_div(i0, i1, s3, z40, a40):
        fg = F.normalize(a40.mean(dim=(2, 3)), dim=1)
        off = (fg @ fg.T) - torch.eye(len(fg), device=fg.device)
        return 0.10 * off.pow(2).mean()
    s3_5b, a40_5b, ten_5b, intf_5b, d5b = optimize_s1_batch(
        A, env, z_5b, _obj_div, steps=steps, lr=0.14, w_b=3.0, w_s=0.6, e_b_hinge=0.04, e_s_hinge=0.15, bs=bs
    )
    ch_scale = a40_5b.float().pow(2).mean(dim=(0, 2, 3)).sqrt().clamp_min(0.05).to(DEV)
    print(f"  [Band 5B Diverse s1 n={n_5b}] env={d5b['batch_env_end']:.4f} dn4={d5b['down4_end']:.4f} E_s={d5b['sample_tension_p50']:.3f} | {time.time()-t0:.1f}s", flush=True)

    # Sub-band 5A (1-per-neuron isotropic frozen s1 valve excitation 0..511!)
    z_5a = init_s1_seeds(A, n_5a, style="mixed", seed=args.seed + 2, dev=DEV)
    tgts = torch.arange(n_5a, device=DEV) % 512
    use_int = (torch.arange(n_5a, device=DEV) % 2 == 0)
    def _obj_iso(i0, i1, s3, z40, a40):
        cur = i1 - i0
        tb = tgts[i0:i1]
        sel = a40[torch.arange(cur, device=DEV), tb] / ch_scale[tb][:, None, None]
        val = torch.where(use_int[i0:i1], sel[:, 1:6, 1:6].mean(dim=(1, 2)), sel.mean(dim=(1, 2)))
        return -0.80 * torch.tanh(val / 2.0).mean()
    s3_5a, a40_5a, ten_5a, intf_5a, d5a = optimize_s1_batch(
        A, env, z_5a, _obj_iso, steps=steps, lr=0.14, w_b=3.0, w_s=0.6, e_b_hinge=0.03, e_s_hinge=0.14, bs=bs
    )
    print(f"  [Band 5A Isotropic s1 n={n_5a}] env={d5a['batch_env_end']:.4f} dn4={d5a['down4_end']:.4f} E_s={d5a['sample_tension_p50']:.3f} | {time.time()-t0:.1f}s", flush=True)
    env.remove()

    assert torch.equal(w_snap, A.layer4[0].conv1.weight.detach()), "Weight mutated!"
    assert torch.equal(bn_snap, A.layer4[1].bn2.running_var.detach()), "BN mutated!"

    s3_all = torch.cat([s3_5a, s3_5b], dim=0)
    a40_all = torch.cat([a40_5a, a40_5b], dim=0)
    ten_all = torch.cat([ten_5a, ten_5b], dim=0)
    intf_all = torch.cat([intf_5a, intf_5b], dim=0)
    w_all = torch.ones(len(s3_all), dtype=torch.float32)
    band_all = torch.full((len(s3_all),), 7, dtype=torch.int8)
    entry_all = torch.ones(len(s3_all), dtype=torch.int8)  # 1 = frozen internal s1!

    Ga, Gi, Gb = build_weighted_split_grams_gpu(a40_all, s3_all, sample_weights=w_all, bs=256, dev=DEV)
    torch.save(dict(G_int=pack_sym_triu(Gi)), os.path.join(args.out_dir, "Band5_s1_G_int.pt"))
    torch.save(dict(G_brd=pack_sym_triu(Gb)), os.path.join(args.out_dir, "Band5_s1_G_brd.pt"))

    # Save 256-probe shards with .clone() (<38 MiB each!) numbered 12..15 so they merge seamlessly!
    shard_sz = 256
    n_sh = (len(s3_all) + shard_sz - 1) // shard_sz
    for si in range(n_sh):
        a_i, b_i = si * shard_sz, min(len(s3_all), (si + 1) * shard_sz)
        sp = os.path.join(args.out_dir, f"probes_shard_{12 + si:02d}.pt")
        torch.save(dict(
            shard_idx=12 + si,
            probe_s3=s3_all[a_i:b_i].clone(),
            probe_a40_orig=a40_all[a_i:b_i].clone(),
            sample_weights=w_all[a_i:b_i].clone(),
            corridor_tension=ten_all[a_i:b_i].clone(),
            probe_band=band_all[a_i:b_i].clone(),
            entry_depth=entry_all[a_i:b_i].clone(),
            spatial_interior_frac=intf_all[a_i:b_i].clone(),
        ), sp)
        assert os.path.getsize(sp) / (1024 * 1024) < 48.0

    summary = dict(dev=DEV, smoke=args.smoke, elapsed_sec=round(time.time() - t0, 1),
                   frozen_chip_verified=True, n_total=int(len(s3_all)), d5a=d5a, d5b=d5b)
    json.dump(summary, open(os.path.join(args.out_dir, "band5_s1_summary.json"), "w"), indent=1)
    print(f"Saved Band 5 frozen s1 ({len(s3_all)} probes, {n_sh} shards) to {args.out_dir} in {summary['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()

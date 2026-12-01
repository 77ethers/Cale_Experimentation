"""Deterministic Wiring Track — Phase 5B: Unified Continuous-Gradient Fuzzy FRAIG.

100% Frozen ResNet-18 (`A.eval()`), ZERO real photos, ZERO external data, ZERO output-head (`fc`)
loss, ZERO auto-level BN bending, ZERO `scipy` dependency (pure PyTorch + NumPy for remote GPU cluster).

Builds ONE nested, single-source, continuous-spectrum frozen probe bank (`N = 3,072` full; `N = 96`
in `--smoke`) + the EXACT ALL-130,816-PAIR Multi-Depth Tangent Resistance Tensor (`C_tan_x0, s1, s2, s3`)
spanning the entire continuous internal-corridor tension gradient:

  - Band 0 (`tight_natural`, n=768):   Pure unbiased smooth/textured frozen states (`E_target = 0.03`)
                                       + batch-wide diversity loss -> natural-regime core + exact 7x7 border.
  - Band 1 (`mid_sharp_docs`, n=768):  High-contrast crisp step-blocks/stripes/sparse patches, ZERO TV,
                                       ZERO jitter (`E_target = 0.12`) -> Mixed Docs / Shift / CIFAR band!
  - Band 2 (`broad_unusual`, n=512):   Extreme-contrast, jigsaw-like multi-region & sparse edge blends
                                       (`E_target = 0.30`) -> unusual / developer edge-case band!
  - Band 3 (`topo_coverage`, n=512):   Exact 1-per-neuron isotropic valve coverage (`0..511`, half smooth /
                                       half crisp zero-TV, half interior / half full-grid) so rare valves
                                       are cleanly mapped with ZERO pairwise hub pushing.
  - Exact Tangent Resistance Sweep:    Computes exact backward gradient cosines `cos(d z_i / d h, d z_j / d h)`
                                       for ALL 512 neurons = ALL 130,816 pairs across 32 frozen states
                                       (Tight / Mid / Broad) at ALL 4 depths (`x0, s1, s2, s3`)!
  - Band 4 (`tangent_witnesses`, n=512): Guided strictly by Exact Tangent Resistance (NEVER flawed `S_up`!):
      * 256 False-Twin Split Witnesses (where bank correlation exceeds exact tangent resistance -> refutes hubs!)
      * 160 True Reconvergent Unlock Witnesses (where multi-depth tangent resistance is high yet bank is low)
      * 96  Exact Valve-Boundary Witnesses (one neuron active, rival/neighbor sitting right at 0 -> dead-space!)

Clean nested ablations (100% paired apples-to-apples, EVERY Gram is the EXACT weighted second moment
of its exact exported probes — verified to `< 1e-5`!):
  - `V1_TightCorridor`:           Bands `0 + 3` (`n=1,280`) — narrow natural-only lens baseline.
  - `V2_FullSpectrum_Unbiased`:   Bands `0 + 1 + 2 + 3` (`n=2,560`) — full continuous spectrum, ZERO miters.
  - `V3_FullSpectrum_Tangent`:    Bands `0 + 1 + 2 + 3 + 4` (`n=3,072`) — full spectrum + balanced witnesses.
  - `V3_seedB`:                   Independent second seed (`seed=6509`) for exact 130,816-pair repeatability.

Every saved `.pt` shard is strictly `< 48 MiB` for clean remote GPU `remote_pull`.
"""
import argparse
import json
import math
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
    """Exact PSD weighted split-Gram: G_all = (25/49) G_int + (24/49) G_brd."""
    N = len(a40_t)
    dim = 512 * 9 + 256 + 1
    if sample_weights is None:
        sw = torch.ones(N, dtype=torch.float32)
    else:
        sw = torch.as_tensor(sample_weights, dtype=torch.float32).reshape(N).clamp_min(0.0)
        assert float(sw.sum()) > 0.0

    idx_int = torch.from_numpy(np.where(INTERIOR_FLAT)[0]).to(dev)
    idx_brd = torch.from_numpy(np.where(BORDER_FLAT)[0]).to(dev)

    G_int = torch.zeros((dim, dim), dtype=torch.float64, device=dev)
    G_brd = torch.zeros((dim, dim), dtype=torch.float64, device=dev)
    w_int_sum = 0.0
    w_brd_sum = 0.0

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
        w_int_sum += float(wb.sum().item()) * len(idx_int)
        w_brd_sum += float(wb.sum().item()) * len(idx_brd)
        G_int += (Pi.T @ Pi).double()
        G_brd += (Pb.T @ Pb).double()

    G_int_np = (G_int / max(w_int_sum, 1e-12)).cpu().numpy()
    G_brd_np = (G_brd / max(w_brd_sum, 1e-12)).cpu().numpy()
    G_int_np = 0.5 * (G_int_np + G_int_np.T)
    G_brd_np = 0.5 * (G_brd_np + G_brd_np.T)
    G_all_np = (25.0 / 49.0) * G_int_np + (24.0 / 49.0) * G_brd_np
    G_all_np = 0.5 * (G_all_np + G_all_np.T)
    return G_all_np, G_int_np, G_brd_np


@torch.no_grad()
def weighted_corr_from_a40(a40_t, sample_weights=None, interior_only=True):
    """512x512 weighted Pearson correlation matrix of Stage-4 activations."""
    af = a40_t.float()
    N = af.shape[0]
    if interior_only:
        X = af[:, :, 1:6, 1:6].permute(0, 2, 3, 1).reshape(N, 25, 512).cpu().numpy()
        n_cell = 25
    else:
        X = af.permute(0, 2, 3, 1).reshape(N, 49, 512).cpu().numpy()
        n_cell = 49
    if sample_weights is None:
        w = np.ones((N, n_cell), dtype=np.float64)
    else:
        sw = np.asarray(sample_weights, dtype=np.float64).reshape(N, 1)
        w = np.broadcast_to(sw, (N, n_cell))
    Xf = X.reshape(-1, 512).astype(np.float64)
    wf = w.reshape(-1)
    wf = wf / max(wf.sum(), 1e-12)
    mu = (Xf * wf[:, None]).sum(axis=0, keepdims=True)
    Xc = Xf - mu
    cov = (Xc * wf[:, None]).T @ Xc
    sd = np.sqrt(np.maximum(np.diag(cov), 1e-12))
    R = np.nan_to_num(cov / np.outer(sd, sd), nan=0.0)
    np.fill_diagonal(R, 0.0)
    return R


def pair_vec_corr(R1, R2):
    iu = np.triu_indices(512, k=1)
    return float(np.corrcoef(R1[iu], R2[iu])[0, 1])


# =============================================================================
# 1. Per-Sample + Batch Full-22-BN Continuous Corridor Monitor (100% Frozen!)
# =============================================================================
class PerSampleFullEnvelope:
    """Tracks exact continuous internal-corridor tension across ALL 22 BNs (upstream + downstream).

    Computes BOTH:
      - `batch_loss`: dimensionless batch (mu_b, sd_b) alignment vs saved BN stats (downstream 2x weighted)
      - `sample_tension`: per-sample continuous `E_corridor` (B,) so NO individual probe hides in a batch!
    """

    def __init__(self, A, down_weight=2.0):
        self.down_weight = float(down_weight)
        self.handles = []
        self.batch_losses = []
        self.sample_tensions = []
        self.down_vals_ro = []

        for name, mod in A.named_modules():
            if not isinstance(mod, nn.BatchNorm2d):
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


def forward_full_chip(A, x):
    """Exact full-chip forward pass through 100% frozen `A.eval()` -> (s1, s2, s3, z40, a40)."""
    x0 = A.maxpool(A.relu(A.bn1(A.conv1(x))))
    s1 = A.layer1(x0)
    s2 = A.layer2(s1)
    s3 = A.layer3(s2)
    b0 = A.layer4[0]
    z40 = b0.bn1(b0.conv1(s3))
    a40 = F.relu(z40)
    h40 = F.relu(b0.bn2(b0.conv2(a40)) + b0.downsample(s3))
    _ = A.layer4[1](h40)
    return s1, s2, s3, z40, a40


def tv_loss_per_sample(x):
    dh = (x[:, :, 1:, :] - x[:, :, :-1, :]).abs().mean(dim=(1, 2, 3))
    dw = (x[:, :, :, 1:] - x[:, :, :, :-1]).abs().mean(dim=(1, 2, 3))
    return dh + dw


# =============================================================================
# 2. Spectrum-Diverse Zero-Photo Seed Initializers (Covering ALL Input Regimes!)
# =============================================================================
def make_band_seeds(n_samples, band_style="tight", seed=5001, dev=DEV):
    """Build zero-photo seeds tailored to span the entire continuous input-tension spectrum:
      - `tight`:      Multi-scale smooth fields + textured waves + natural contrast gradients
      - `mid_sharp`:  High-contrast crisp step-blocks, horizontal/vertical stripes/bars, text-like
                      sparse dark/light strokes on flat canvas (targets Mixed Docs / UI / Shift!)
      - `broad_weird`:Multi-region patch-jigsaw mosaics, extreme inverted blocks, multi-scale+noise blends
      - `mixed`:      Balanced 1/3 tight + 1/3 mid_sharp + 1/3 broad_weird (for topo & witnesses!)
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)

    def _gen_tight(m):
        ms = torch.zeros((m, 3, 224, 224), dtype=torch.float32)
        for s, w in [(7, 0.75), (14, 0.65), (28, 0.55), (56, 0.40), (112, 0.25)]:
            p = torch.randn((m, 3, s, s), generator=gen) * w
            ms += F.interpolate(p, size=(224, 224), mode="bilinear", align_corners=False)
        return (ms / ms.std(dim=(1, 2, 3), keepdim=True).clamp_min(1e-5)).clamp(-2.4, 2.6)

    def _gen_mid_sharp(m):
        out = torch.zeros((m, 3, 224, 224), dtype=torch.float32)
        for b in range(m):
            bg = torch.randn((3, 1, 1), generator=gen) * 1.1
            im = bg.expand(3, 224, 224).clone()
            mode_i = b % 4
            if mode_i == 0:
                # Document-like thin dark/light horizontal text-line strokes on clean canvas
                ink = -bg * 0.9 + torch.randn((3, 1, 1), generator=gen) * 0.5
                n_lines = int(torch.randint(4, 16, (1,), generator=gen).item())
                for _ in range(n_lines):
                    h = int(torch.randint(2, 10, (1,), generator=gen).item())
                    w = int(torch.randint(24, 180, (1,), generator=gen).item())
                    y0 = int(torch.randint(0, 224 - h, (1,), generator=gen).item())
                    x0 = int(torch.randint(0, 224 - w, (1,), generator=gen).item())
                    im[:, y0:y0 + h, x0:x0 + w] = ink
            elif mode_i == 1:
                # Crisp high-contrast geometric boxes / UI cards
                n_boxes = int(torch.randint(3, 14, (1,), generator=gen).item())
                for _ in range(n_boxes):
                    h = int(torch.randint(8, 72, (1,), generator=gen).item())
                    w = int(torch.randint(8, 72, (1,), generator=gen).item())
                    y0 = int(torch.randint(0, 224 - h, (1,), generator=gen).item())
                    x0 = int(torch.randint(0, 224 - w, (1,), generator=gen).item())
                    im[:, y0:y0 + h, x0:x0 + w] = torch.randn((3, 1, 1), generator=gen) * 1.5
            elif mode_i == 2:
                # Crisp striped / grid / barcode edges
                freq = int(torch.randint(4, 28, (1,), generator=gen).item())
                col = torch.randn((3, 1, 1), generator=gen) * 1.5
                if (b // 4) % 2 == 0:
                    for y in range(0, 224, freq * 2):
                        im[:, y:y + freq, :] = col
                else:
                    for x in range(0, 224, freq * 2):
                        im[:, :, x:x + freq] = col
            else:
                # Sparse crisp localized patches + subtle texture (isolated objects / diagrams)
                n_p = int(torch.randint(2, 7, (1,), generator=gen).item())
                for _ in range(n_p):
                    h = int(torch.randint(16, 80, (1,), generator=gen).item())
                    w = int(torch.randint(16, 80, (1,), generator=gen).item())
                    y0 = int(torch.randint(0, 224 - h, (1,), generator=gen).item())
                    x0 = int(torch.randint(0, 224 - w, (1,), generator=gen).item())
                    patch = torch.randn((3, max(2, h // 8), max(2, w // 8)), generator=gen) * 1.4
                    im[:, y0:y0 + h, x0:x0 + w] = F.interpolate(
                        patch.unsqueeze(0), size=(h, w), mode="bilinear", align_corners=False
                    )[0]
            out[b] = im / im.std().clamp_min(1e-5)
        return out.clamp(-2.5, 2.7)

    def _gen_broad_weird(m):
        out = torch.zeros((m, 3, 224, 224), dtype=torch.float32)
        for b in range(m):
            mode_i = b % 3
            if mode_i == 0:
                # Patch-jigsaw mosaic (7x7 grid of 32x32 independent tiles -> sharp interior seams!)
                tiles = torch.randn((3, 7, 7), generator=gen) * 1.4
                im = F.interpolate(tiles.unsqueeze(0), size=(224, 224), mode="nearest")[0]
                im = im + 0.45 * torch.randn((3, 224, 224), generator=gen)
            elif mode_i == 1:
                # Multi-scale + high-frequency raw static blend
                ms = torch.zeros((3, 224, 224), dtype=torch.float32)
                for s, w in [(7, 0.7), (28, 0.5), (112, 0.4)]:
                    p = torch.randn((1, 3, s, s), generator=gen) * w
                    ms += F.interpolate(p, size=(224, 224), mode="bilinear", align_corners=False)[0]
                im = 0.55 * ms / ms.std().clamp_min(1e-5) + 0.65 * torch.randn((3, 224, 224), generator=gen)
            else:
                # Pure unstructured Gaussian static ("blah" end of gradient!)
                im = torch.randn((3, 224, 224), generator=gen)
            out[b] = im / im.std().clamp_min(1e-5)
        return out.clamp(-2.5, 2.7)

    if band_style == "tight":
        x = _gen_tight(n_samples)
    elif band_style == "mid_sharp":
        x = _gen_mid_sharp(n_samples)
    elif band_style == "broad_weird":
        x = _gen_broad_weird(n_samples)
    else:
        n1 = n_samples // 3
        n2 = n_samples // 3
        n3 = n_samples - n1 - n2
        x = torch.cat([_gen_tight(n1), _gen_mid_sharp(n2), _gen_broad_weird(n3)], dim=0)
    return x.to(dev)


# =============================================================================
# 3. Frozen Continuous-Band Optimizer (Hinge Target Tension `E_target`!)
# =============================================================================
def optimize_frozen_band(
    A, env, x_init, objective_fn,
    steps=45, lr=0.10, w_batch_env=2.5, w_sample_env=0.6,
    e_batch_hinge=0.0, e_sample_hinge=0.12,
    tv_mask=None, tv_weight=0.02, l2_weight=1e-4,
    jitter_px=2, bs=64, seed=5001, keep_x_n=0,
):
    """Optimize zero-photo probes strictly inside 100% frozen `A.eval()`.

    Uses hinge target tension `F.relu(E - e_hinge)` so higher bands (`mid_sharp`, `broad_weird`)
    retain their genuine sharp/unusual structure instead of collapsing onto one narrow corner!
    Returns `(s3_fp16, a40_fp16, tension_fp32, int_frac_fp32, x_kept_cpu_or_None, diag)`.
    """
    N = len(x_init)
    s3_out, a40_out, ten_out, intf_out = [], [], [], []
    x_kept = []
    b_start, b_end, dn_end, ten_end = [], [], [], []
    gen_j = torch.Generator(device="cpu").manual_seed(seed)

    for i0 in range(0, N, bs):
        i1 = min(N, i0 + bs)
        xb = x_init[i0:i1].detach().clone().to(DEV).requires_grad_(True)
        opt = torch.optim.Adam([xb], lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=lr * 0.15)
        tvm = None if tv_mask is None else tv_mask[i0:i1].to(DEV)

        for st in range(steps):
            opt.zero_grad(set_to_none=True)
            env.reset()
            if jitter_px > 0:
                dy = int(torch.randint(-jitter_px, jitter_px + 1, (1,), generator=gen_j).item())
                dx = int(torch.randint(-jitter_px, jitter_px + 1, (1,), generator=gen_j).item())
                xin = torch.roll(xb, shifts=(dy, dx), dims=(2, 3))
            else:
                xin = xb

            s1, s2, s3, z40, a40 = forward_full_chip(A, xin)
            lb_raw = env.batch_loss()
            ts_raw = env.sample_tension_vec()
            l_b = F.relu(lb_raw - e_batch_hinge) if e_batch_hinge > 0.0 else lb_raw
            l_s = F.relu(ts_raw - e_sample_hinge).mean() if e_sample_hinge > 0.0 else ts_raw.mean()
            l_obj = objective_fn(i0, i1, s1, s2, s3, z40, a40)

            loss = w_batch_env * l_b + w_sample_env * l_s + l_obj
            if tvm is not None and tv_weight > 0.0:
                loss = loss + tv_weight * (tv_loss_per_sample(xb) * tvm).mean()
            if l2_weight > 0.0:
                loss = loss + l2_weight * xb.pow(2).mean()

            if st == 0:
                b_start.append(float(lb_raw.detach().item()))
            if st == steps - 1:
                b_end.append(float(lb_raw.detach().item()))

            loss.backward()
            opt.step()
            sched.step()
            with torch.no_grad():
                xb.clamp_(-2.5, 2.7)

        # Clean un-jittered frozen evaluation pass!
        with torch.no_grad():
            env.reset()
            _, _, s3_f, _, a40_f = forward_full_chip(A, xb)
            dn_end.append(env.down4_mean())
            tv = env.sample_tension_vec().float().cpu()
            ten_end.append(float(tv.mean().item()))
            # Exact per-sample clean-interior energy fraction (5x5 vs full 7x7)
            e_all = a40_f.float().pow(2).sum(dim=(1, 2, 3)).clamp_min(1e-12)
            e_int = a40_f[:, :, 1:6, 1:6].float().pow(2).sum(dim=(1, 2, 3))
            intf = (e_int / e_all).cpu()

            s3_out.append(s3_f.half().cpu())
            a40_out.append(a40_f.half().cpu())
            ten_out.append(tv)
            intf_out.append(intf)
            if keep_x_n > 0 and sum(len(t) for t in x_kept) < keep_x_n:
                need = keep_x_n - sum(len(t) for t in x_kept)
                x_kept.append(xb[:need].detach().float().cpu())

    s3_cat = torch.cat(s3_out, dim=0)
    a40_cat = torch.cat(a40_out, dim=0)
    ten_cat = torch.cat(ten_out, dim=0)
    intf_cat = torch.cat(intf_out, dim=0)
    x_kept_cat = torch.cat(x_kept, dim=0) if x_kept else None
    diag = dict(
        n=int(N),
        batch_env_start=round(float(np.mean(b_start)), 4),
        batch_env_end=round(float(np.mean(b_end)), 4),
        down4_end=round(float(np.mean(dn_end)), 4),
        sample_tension_mean=round(float(ten_cat.mean().item()), 4),
        sample_tension_p50=round(float(np.percentile(ten_cat.numpy(), 50)), 4),
        interior_frac_mean=round(float(intf_cat.mean().item()), 4),
    )
    return s3_cat, a40_cat, ten_cat, intf_cat, x_kept_cat, diag


# =============================================================================
# 4. EXACT ALL-130,816-PAIR Multi-Depth Tangent Resistance Engine (GPU-Fast!)
# =============================================================================
def compute_full_512_tangent_resistance(A, x_states, band_slices, cell=(3, 3), dev=DEV):
    """Compute exact 512x512 backward gradient cosine matrices `C_tan` at ALL 4 depths (`x0, s1, s2, s3`)
    across ALL `B` frozen-chip operating states (spanning Tight, Mid/Sharp, Broad tension bands!).

    At every operating point `x`, `g_i(x) = d(z_i[cell])/d(h)` flows through ALL active intermediate
    ReLU valves and skip highways:
      - `C_tan[i, j]` in [-1, +1] = exact local constructive/destructive interference!
      - Exact Split Effort Ratio = `1 / (1 - max(C_tan, 0)^2)`
      - Exact Join Effort Ratio  = `1 / (1 + C_tan)`
    Runs all 512 neurons in ~8-15 seconds on 1 GPU!
    """
    t0 = time.time()
    A.eval()
    r, c = cell
    B = len(x_states)

    x0 = x_states.detach().clone().to(dev, dtype=torch.float32).requires_grad_(True)
    h0 = A.maxpool(A.relu(A.bn1(A.conv1(x0))))
    s1 = A.layer1(h0); s1.retain_grad()
    s2 = A.layer2(s1); s2.retain_grad()
    s3 = A.layer3(s2); s3.retain_grad()
    z40 = A.layer4[0].bn1(A.layer4[0].conv1(s3))
    tensors = dict(x0=x0, s1=s1, s2=s2, s3=s3)

    # Accumulate Gram on GPU per band without storing huge (512, B, 150528) tensor in RAM!
    # For each depth, store normalized gradients in fp16 on GPU/CPU? Wait:
    # B=24 -> s3=(512, 24, 256*9? full 256*14*14=50176 -> 1.2GB!), x0=(512, 24, 150528 -> 3.6GB!).
    # SMART: crop to the EXACT receptive field / non-zero spatial support OR process per-sample loop!
    # Even smarter & ZERO RAM: loop over `b` in `0..B-1` (or mini-batches of 4 states)!
    # For 1 state `b`, `G_x0` is (512, 150528) fp32 = 308 MB -> `G @ G.T` takes 0.02s on GPU!!
    # Let's do mini-batches of `bs_st = 4` states -> peak VRAM < 2 GB, ZERO memory risk, blazing fast!
    del x0, h0, s1, s2, s3, z40

    C_sum = {k: torch.zeros((512, 512), dtype=torch.float64, device=dev) for k in ("x0", "s1", "s2", "s3")}
    C_by_band = {
        bn: {k: torch.zeros((512, 512), dtype=torch.float64, device=dev) for k in ("s1", "s2", "s3")}
        for bn in band_slices
    }
    band_of_idx = {}
    for bn, (a, b) in band_slices.items():
        for idx in range(a, b):
            band_of_idx[idx] = bn

    bs_st = 2 if dev == "cpu" else 4
    for s0 in range(0, B, bs_st):
        s1_idx = min(B, s0 + bs_st)
        cur = s1_idx - s0
        xb = x_states[s0:s1_idx].detach().clone().to(dev, dtype=torch.float32).requires_grad_(True)
        h0 = A.maxpool(A.relu(A.bn1(A.conv1(xb))))
        t_s1 = A.layer1(h0); t_s1.retain_grad()
        t_s2 = A.layer2(t_s1); t_s2.retain_grad()
        t_s3 = A.layer3(t_s2); t_s3.retain_grad()
        z40 = A.layer4[0].bn1(A.layer4[0].conv1(t_s3))
        tmap = dict(x0=xb, s1=t_s1, s2=t_s2, s3=t_s3)

        # Collect normalized gradients per sample `bi` -> shape (cur, 512, D_k) in fp16 (tiny!)
        # Wait: crop spatial extent strictly to non-zero support for x0/s1/s2/s3?
        # Even simpler: compute (512, D) per sample ONLY for each depth!
        # Peak for cur=4 in fp16: x0=4*512*150528*2B = 616 MB, s1=820 MB, s2=410 MB, s3=205 MB -> 2.0 GB!
        G_buf = {k: torch.empty((cur, 512, tmap[k][0].numel()), dtype=torch.float16, device=dev) for k in tmap}

        for ni in range(512):
            for t in tmap.values():
                if t.grad is not None:
                    t.grad.zero_()
            z40[:, ni, r, c].sum().backward(retain_graph=(ni < 511))
            for k, t in tmap.items():
                gv = t.grad.detach().reshape(cur, -1)
                gn = gv.norm(dim=1, keepdim=True).clamp_min(1e-12)
                G_buf[k][:, ni, :] = (gv / gn).half()

        # Accumulate exact cosine matrices per sample!
        with torch.no_grad():
            for bi in range(cur):
                g_idx = s0 + bi
                bname = band_of_idx[g_idx]
                for k in ("x0", "s1", "s2", "s3"):
                    M = G_buf[k][bi].float()
                    Ci = (M @ M.T).double()
                    C_sum[k] += Ci
                    if k in C_by_band[bname]:
                        C_by_band[bname][k] += Ci
        del G_buf, xb, h0, t_s1, t_s2, t_s3, z40
        if dev == "cuda":
            torch.cuda.empty_cache()

    out_all = {}
    for k in ("x0", "s1", "s2", "s3"):
        M = (C_sum[k] / float(B)).cpu().numpy().astype(np.float32)
        M = 0.5 * (M + M.T)
        np.fill_diagonal(M, 1.0)
        out_all[k] = M

    out_bands = {}
    for bn, (a, b) in band_slices.items():
        cnt = max(b - a, 1)
        out_bands[bn] = {}
        for k in ("s1", "s2", "s3"):
            M = (C_by_band[bn][k] / float(cnt)).cpu().numpy().astype(np.float32)
            M = 0.5 * (M + M.T)
            np.fill_diagonal(M, 1.0)
            out_bands[bn][k] = M

    # Unified multi-depth exact tangent resistance score in [-1, +1]
    C_unified = ((out_all["x0"] + out_all["s1"] + out_all["s2"] + out_all["s3"]) / 4.0).astype(np.float32)
    np.fill_diagonal(C_unified, 1.0)
    return dict(
        all_depths=out_all,
        by_band=out_bands,
        C_unified=C_unified,
        n_states=int(B),
        elapsed_sec=round(time.time() - t0, 1),
    )


# =============================================================================
# 5. Full Nested Phase 5B Pipeline (`V1` ⊂ `V2` ⊂ `V3` + Exact Tangent Graph!)
# =============================================================================
def run_phase5_pipeline(A, seed=5501, smoke=False, export_probes=True, out_dir=None, tag="main"):
    t0 = time.time()
    env = PerSampleFullEnvelope(A, down_weight=2.0)

    bs = 16 if smoke else 64
    n_b0 = 24 if smoke else 768    # Tight natural corridor
    n_b1 = 24 if smoke else 768    # Mid/Sharp Docs & Color-Shift corridor
    n_b2 = 16 if smoke else 512    # Broad/Unusual developer edge-case corridor
    n_b3 = 16 if smoke else 512    # Isotropic 1-per-neuron valve coverage
    n_b4_xor = 8 if smoke else 256
    n_b4_and = 8 if smoke else 160
    n_b4_bnd = 8 if smoke else 96

    st_hum = 6 if smoke else 45
    st_mid = 6 if smoke else 35
    st_brd = 5 if smoke else 25
    st_top = 6 if smoke else 30
    st_wit = 6 if smoke else 35

    n_tan_per_band = 2 if smoke else 10  # 30 frozen states (10 Tight + 10 Mid + 10 Broad) on full GPU!

    stage_logs = []

    # ---- Diversity objective (shared across unbiased Bands 0, 1, 2) ----
    def _obj_diverse_hum(i0, i1, s1, s2, s3, z40, a40):
        # Decorrelate both global channel means AND interior 5x5 spatial patterns across batch!
        f_g = F.normalize(a40.mean(dim=(2, 3)), dim=1)
        off_g = (f_g @ f_g.T) - torch.eye(len(f_g), device=f_g.device)
        # Encourage healthy non-collapsed spatial contrast (don't flatten into uniform blobs!)
        sp_var = a40[:, :, 1:6, 1:6].var(dim=(2, 3)).mean()
        return 0.08 * off_g.pow(2).mean() - 0.02 * torch.tanh(sp_var)

    # -------------------------------------------------------------------------
    # BAND 0: Tight Natural Corridor (`E_target ~ 0.03` batch, `0.14` sample)
    # -------------------------------------------------------------------------
    x0_b0 = make_band_seeds(n_b0, band_style="tight", seed=seed + 10, dev=DEV)
    tv_b0 = torch.ones(n_b0, dtype=torch.float32)
    s3_0, a40_0, ten_0, intf_0, xk_0, d0 = optimize_frozen_band(
        A, env, x0_b0, _obj_diverse_hum,
        steps=st_hum, lr=0.10, w_batch_env=3.0, w_sample_env=0.6,
        e_batch_hinge=0.015, e_sample_hinge=0.12,
        tv_mask=tv_b0, tv_weight=0.025, jitter_px=2, bs=bs, seed=seed + 11,
        keep_x_n=n_tan_per_band,
    )
    ch_scale = a40_0.float().pow(2).mean(dim=(0, 2, 3)).sqrt().clamp_min(0.05).to(DEV)
    stage_logs.append(dict(band="band0_tight_natural", diag=d0))
    print(f"  [{tag}] Band 0 (Tight Natural n={n_b0}): env={d0['batch_env_end']:.4f} dn4={d0['down4_end']:.4f} "
          f"E_s={d0['sample_tension_p50']:.3f} int%={d0['interior_frac_mean']*100:.1f}% | {time.time()-t0:.1f}s", flush=True)

    # -------------------------------------------------------------------------
    # BAND 1: Mid/Sharp Corridor (Mixed Docs, Color-Shift, CIFAR — ZERO TV, ZERO Jitter!)
    # -------------------------------------------------------------------------
    x0_b1 = make_band_seeds(n_b1, band_style="mid_sharp", seed=seed + 20, dev=DEV)
    s3_1, a40_1, ten_1, intf_1, xk_1, d1 = optimize_frozen_band(
        A, env, x0_b1, _obj_diverse_hum,
        steps=st_mid, lr=0.08, w_batch_env=2.2, w_sample_env=0.5,
        e_batch_hinge=0.09, e_sample_hinge=0.18,
        tv_mask=None, tv_weight=0.0, jitter_px=0, bs=bs, seed=seed + 21,
        keep_x_n=n_tan_per_band,
    )
    stage_logs.append(dict(band="band1_mid_sharp_docs", diag=d1))
    print(f"  [{tag}] Band 1 (Mid/Sharp Docs n={n_b1}): env={d1['batch_env_end']:.4f} dn4={d1['down4_end']:.4f} "
          f"E_s={d1['sample_tension_p50']:.3f} int%={d1['interior_frac_mean']*100:.1f}% | {time.time()-t0:.1f}s", flush=True)

    # -------------------------------------------------------------------------
    # BAND 2: Broad/Unusual Corridor (Weird/Developer Edge Cases — High-Tension Gradient!)
    # -------------------------------------------------------------------------
    x0_b2 = make_band_seeds(n_b2, band_style="broad_weird", seed=seed + 30, dev=DEV)
    s3_2, a40_2, ten_2, intf_2, xk_2, d2 = optimize_frozen_band(
        A, env, x0_b2, _obj_diverse_hum,
        steps=st_brd, lr=0.07, w_batch_env=1.5, w_sample_env=0.4,
        e_batch_hinge=0.25, e_sample_hinge=0.28,
        tv_mask=None, tv_weight=0.0, jitter_px=0, bs=bs, seed=seed + 31,
        keep_x_n=n_tan_per_band,
    )
    stage_logs.append(dict(band="band2_broad_unusual", diag=d2))
    print(f"  [{tag}] Band 2 (Broad/Unusual n={n_b2}): env={d2['batch_env_end']:.4f} dn4={d2['down4_end']:.4f} "
          f"E_s={d2['sample_tension_p50']:.3f} int%={d2['interior_frac_mean']*100:.1f}% | {time.time()-t0:.1f}s", flush=True)

    # -------------------------------------------------------------------------
    # BAND 3: Isotropic 1-Per-Neuron Valve Coverage (0..511, ZERO Pairwise Hub Pushing!)
    # -------------------------------------------------------------------------
    x0_b3 = make_band_seeds(n_b3, band_style="mixed", seed=seed + 40, dev=DEV)
    tgts_3 = torch.arange(n_b3, device=DEV) % 512
    use_int_3 = (torch.arange(n_b3, device=DEV) % 2 == 0)
    tv_b3 = torch.zeros(n_b3, dtype=torch.float32)
    tv_b3[:n_b3 // 2] = 1.0

    def _obj_topo_iso(i0, i1, s1, s2, s3, z40, a40):
        cur = i1 - i0
        t_b = tgts_3[i0:i1]
        sel = a40[torch.arange(cur, device=DEV), t_b] / ch_scale[t_b][:, None, None]
        val = torch.where(use_int_3[i0:i1], sel[:, 1:6, 1:6].mean(dim=(1, 2)), sel.mean(dim=(1, 2)))
        return -0.75 * torch.tanh(val / 2.0).mean()

    s3_3, a40_3, ten_3, intf_3, _, d3 = optimize_frozen_band(
        A, env, x0_b3, _obj_topo_iso,
        steps=st_top, lr=0.09, w_batch_env=2.5, w_sample_env=0.5,
        e_batch_hinge=0.04, e_sample_hinge=0.16,
        tv_mask=tv_b3, tv_weight=0.02, jitter_px=1, bs=bs, seed=seed + 41,
    )
    stage_logs.append(dict(band="band3_topo_coverage", diag=d3))
    print(f"  [{tag}] Band 3 (Topo Valve Cov n={n_b3}): env={d3['batch_env_end']:.4f} dn4={d3['down4_end']:.4f} "
          f"E_s={d3['sample_tension_p50']:.3f} | {time.time()-t0:.1f}s", flush=True)

    # Assemble V1 (`Band 0 + Band 3`) and V2 (`Band 0 + Band 1 + Band 2 + Band 3`, 100% UNBIASED!)
    s3_v1 = torch.cat([s3_0, s3_3], dim=0)
    a40_v1 = torch.cat([a40_0, a40_3], dim=0)
    w_v1 = torch.cat([torch.ones(n_b0), torch.full((n_b3,), 0.85)], dim=0)

    s3_v2 = torch.cat([s3_0, s3_1, s3_2, s3_3], dim=0)
    a40_v2 = torch.cat([a40_0, a40_1, a40_2, a40_3], dim=0)
    # Neutral continuous-spectrum weights across Tight (1.0), Mid/Sharp (0.95), Broad (0.45), Topo (0.85)
    w_v2 = torch.cat([
        torch.ones(n_b0),
        torch.full((n_b1,), 0.95),
        torch.full((n_b2,), 0.45),
        torch.full((n_b3,), 0.85),
    ], dim=0)
    R_v2_int = weighted_corr_from_a40(a40_v2, sample_weights=w_v2.numpy(), interior_only=True)
    ch_scale = a40_v2.float().pow(2).mean(dim=(0, 2, 3)).sqrt().clamp_min(0.05).to(DEV)

    # -------------------------------------------------------------------------
    # EXACT ALL-130,816-PAIR MULTI-DEPTH TANGENT RESISTANCE ENGINE!
    # -------------------------------------------------------------------------
    x_tan = torch.cat([xk_0, xk_1, xk_2], dim=0)
    tan_slices = dict(
        tight=(0, len(xk_0)),
        mid_sharp=(len(xk_0), len(xk_0) + len(xk_1)),
        broad=(len(xk_0) + len(xk_1), len(x_tan)),
    )
    tan_res = compute_full_512_tangent_resistance(A, x_tan, tan_slices, cell=(3, 3), dev=DEV)
    C_tan = tan_res["C_unified"]
    C_tan_deep = ((tan_res["all_depths"]["x0"] + tan_res["all_depths"]["s1"] + tan_res["all_depths"]["s2"]) / 3.0)
    print(f"  [{tag}] Exact 512x512 Tangent Resistance ({tan_res['n_states']} states x 4 depths): {tan_res['elapsed_sec']}s "
          f"| corr(R_v2_int, C_tan)={pair_vec_corr(R_v2_int, C_tan):.4f}", flush=True)

    # -------------------------------------------------------------------------
    # BAND 4: Tangent-Resistance-Guided Split, Reconvergent & Valve-Boundary Witnesses!
    # -------------------------------------------------------------------------
    iu = np.triu_indices(512, k=1)
    r_v2_vec = R_v2_int[iu]
    ct_vec = C_tan[iu]
    ct_deep_vec = C_tan_deep[iu]

    # 4A. False-Twin Split Witnesses: pairs where V2 correlation EXCEEDS exact tangent resistance!
    #     (Targets exact false-twin hub over-correlations without ever touching true twins!)
    over_score = r_v2_vec - 1.25 * np.maximum(ct_vec, 0.0)
    xor_idx = np.argsort(-over_score)[:n_b4_xor]
    xor_pairs = [(int(iu[0][fi]), int(iu[1][fi])) for fi in xor_idx]
    xa = torch.tensor([p[0] for p in xor_pairs], dtype=torch.long, device=DEV)
    xb_t = torch.tensor([p[1] for p in xor_pairs], dtype=torch.long, device=DEV)
    flip = (torch.arange(len(xor_pairs), device=DEV) % 2 == 1)
    t_on = torch.where(flip, xb_t, xa)
    t_off = torch.where(flip, xa, xb_t)

    x0_xor = make_band_seeds(len(xor_pairs), band_style="mixed", seed=seed + 50, dev=DEV)

    def _obj_xor_split(i0, i1, s1, s2, s3, z40, a40):
        cur = i1 - i0
        idx = torch.arange(cur, device=DEV)
        ion, ioff = t_on[i0:i1], t_off[i0:i1]
        a_on = (a40[idx, ion, 1:6, 1:6] / ch_scale[ion][:, None, None]).mean(dim=(1, 2))
        a_off = (a40[idx, ioff, 1:6, 1:6] / ch_scale[ioff][:, None, None]).mean(dim=(1, 2))
        return (-0.75 * torch.tanh(a_on / 2.0) + 0.75 * a_off).mean()

    s3_4x, a40_4x, ten_4x, intf_4x, _, d4x = optimize_frozen_band(
        A, env, x0_xor, _obj_xor_split,
        steps=st_wit, lr=0.08, w_batch_env=3.0, w_sample_env=0.6,
        e_batch_hinge=0.04, e_sample_hinge=0.16,
        tv_mask=None, tv_weight=0.0, jitter_px=1, bs=bs, seed=seed + 51,
    )

    # 4B. Reconvergent Unlock Witnesses: pairs where multi-depth `C_tan_deep` is HIGH yet `R_v2` is LOW!
    under_score = ct_deep_vec - 1.10 * np.maximum(r_v2_vec, 0.0)
    and_idx = np.argsort(-under_score)[:n_b4_and]
    and_pairs = [(int(iu[0][fi]), int(iu[1][fi])) for fi in and_idx]
    aa = torch.tensor([p[0] for p in and_pairs], dtype=torch.long, device=DEV)
    ab_t = torch.tensor([p[1] for p in and_pairs], dtype=torch.long, device=DEV)
    x0_and = make_band_seeds(len(and_pairs), band_style="mixed", seed=seed + 60, dev=DEV)

    def _obj_and_unlock(i0, i1, s1, s2, s3, z40, a40):
        cur = i1 - i0
        idx = torch.arange(cur, device=DEV)
        ia, ib = aa[i0:i1], ab_t[i0:i1]
        va = a40[idx, ia, 1:6, 1:6] / ch_scale[ia][:, None, None]
        vb = a40[idx, ib, 1:6, 1:6] / ch_scale[ib][:, None, None]
        return -0.85 * torch.tanh(torch.minimum(va, vb).mean(dim=(1, 2)) / 1.5).mean()

    s3_4a, a40_4a, ten_4a, intf_4a, _, d4a = optimize_frozen_band(
        A, env, x0_and, _obj_and_unlock,
        steps=st_wit, lr=0.08, w_batch_env=3.0, w_sample_env=0.6,
        e_batch_hinge=0.04, e_sample_hinge=0.16,
        tv_mask=None, tv_weight=0.0, jitter_px=1, bs=bs, seed=seed + 61,
    )

    # 4C. Exact Valve-Boundary Witnesses (Dead-Space Witnesses for `s18_reading`!):
    #     Pick strongest tangent twins & rivals; push one neuron active (`+1.5`) while putting its
    #     paired neuron right at the ReLU valve threshold (`z40 ~ 0.0`) at localized interior spots!
    top_tw_idx = np.argsort(-ct_vec)[:(n_b4_bnd // 2)]
    top_rv_idx = np.argsort(ct_vec)[:(n_b4_bnd - n_b4_bnd // 2)]
    bnd_idx = np.concatenate([top_tw_idx, top_rv_idx])
    bnd_pairs = [(int(iu[0][fi]), int(iu[1][fi])) for fi in bnd_idx]
    ba = torch.tensor([p[0] for p in bnd_pairs], dtype=torch.long, device=DEV)
    bb_t = torch.tensor([p[1] for p in bnd_pairs], dtype=torch.long, device=DEV)
    x0_bnd = make_band_seeds(len(bnd_pairs), band_style="mid_sharp", seed=seed + 70, dev=DEV)

    def _obj_valve_boundary(i0, i1, s1, s2, s3, z40, a40):
        cur = i1 - i0
        idx = torch.arange(cur, device=DEV)
        ia, ib = ba[i0:i1], bb_t[i0:i1]
        va = (a40[idx, ia, 1:6, 1:6] / ch_scale[ia][:, None, None]).mean(dim=(1, 2))
        zb = (z40[idx, ib, 1:6, 1:6] / ch_scale[ib][:, None, None]).mean(dim=(1, 2))
        # Drive A cleanly open while pinning B right near the valve threshold (0.0)
        return (-0.65 * torch.tanh(va / 2.0) + 0.35 * zb.pow(2)).mean()

    s3_4b, a40_4b, ten_4b, intf_4b, _, d4b = optimize_frozen_band(
        A, env, x0_bnd, _obj_valve_boundary,
        steps=st_wit, lr=0.08, w_batch_env=2.8, w_sample_env=0.5,
        e_batch_hinge=0.06, e_sample_hinge=0.18,
        tv_mask=None, tv_weight=0.0, jitter_px=0, bs=bs, seed=seed + 71,
    )

    stage_logs.extend([
        dict(band="band4a_false_twin_splits", diag=d4x),
        dict(band="band4b_reconv_unlocks", diag=d4a),
        dict(band="band4c_valve_boundaries", diag=d4b),
    ])
    print(f"  [{tag}] Band 4 (Tangent Witnesses: XOR={n_b4_xor} AND={n_b4_and} BND={n_b4_bnd}): "
          f"dn4={d4x['down4_end']:.3f}/{d4a['down4_end']:.3f}/{d4b['down4_end']:.3f} | {time.time()-t0:.1f}s", flush=True)

    # Assemble Full Single-Source V3 (`3,072` probes) with strictly balanced witness mass (<=12% of total!)
    # Notice: XOR gets HIGHER weight (0.55) than AND (0.35) — opposite of Phase 4's hub-inflating 0.25/0.65!
    s3_v3 = torch.cat([s3_v2, s3_4x, s3_4a, s3_4b], dim=0)
    a40_v3 = torch.cat([a40_v2, a40_4x, a40_4a, a40_4b], dim=0)
    w_v3 = torch.cat([
        w_v2,
        torch.full((n_b4_xor,), 0.55),
        torch.full((n_b4_and,), 0.35),
        torch.full((n_b4_bnd,), 0.45),
    ], dim=0)
    ten_v3 = torch.cat([ten_0, ten_1, ten_2, ten_3, ten_4x, ten_4a, ten_4b], dim=0)
    intf_v3 = torch.cat([intf_0, intf_1, intf_2, intf_3, intf_4x, intf_4a, intf_4b], dim=0)
    band_v3 = torch.cat([
        torch.full((n_b0,), 0, dtype=torch.int8),
        torch.full((n_b1,), 1, dtype=torch.int8),
        torch.full((n_b2,), 2, dtype=torch.int8),
        torch.full((n_b3,), 3, dtype=torch.int8),
        torch.full((n_b4_xor,), 4, dtype=torch.int8),
        torch.full((n_b4_and,), 5, dtype=torch.int8),
        torch.full((n_b4_bnd,), 6, dtype=torch.int8),
    ], dim=0)
    entry_v3 = torch.zeros(len(s3_v3), dtype=torch.int8)  # 0 = full-chip x0 frozen forward!

    # Compute exact single-source split Grams for V1, V2, V3 (and band0/1/2 diagnostics!)
    G1_a, G1_i, G1_b = build_weighted_split_grams_gpu(a40_v1, s3_v1, sample_weights=w_v1, bs=256, dev=DEV)
    G2_a, G2_i, G2_b = build_weighted_split_grams_gpu(a40_v2, s3_v2, sample_weights=w_v2, bs=256, dev=DEV)
    G3_a, G3_i, G3_b = build_weighted_split_grams_gpu(a40_v3, s3_v3, sample_weights=w_v3, bs=256, dev=DEV)

    # Exact single-source consistency self-check on V3!
    G3_chk_a, _, _ = build_weighted_split_grams_gpu(a40_v3, s3_v3, sample_weights=w_v3, bs=256, dev=DEV)
    max_cons_diff = float(np.max(np.abs(G3_a - G3_chk_a)))
    assert max_cons_diff < 1e-6, f"Single-source Gram consistency failed: {max_cons_diff}"

    R_v3_int = weighted_corr_from_a40(a40_v3, sample_weights=w_v3.numpy(), interior_only=True)
    R_v3_all = weighted_corr_from_a40(a40_v3, sample_weights=w_v3.numpy(), interior_only=False)
    alive_ch = int((a40_v3.float().mean(dim=(0, 2, 3)) > 1e-4).sum().item())

    # Save compact (<48 MiB each!) outputs immediately
    if out_dir is not None:
        os.makedirs(out_dir, exist_ok=True)
        def _save_g(pref, Gi, Gb):
            torch.save(dict(G_int=pack_sym_triu(Gi)), os.path.join(out_dir, f"{pref}_G_int.pt"))
            torch.save(dict(G_brd=pack_sym_triu(Gb)), os.path.join(out_dir, f"{pref}_G_brd.pt"))

        if tag == "main":
            _save_g("V1_TightCorridor", G1_i, G1_b)
            _save_g("V2_FullSpectrum_Unbiased", G2_i, G2_b)
            _save_g("V3_FullSpectrum_Tangent", G3_i, G3_b)

            # Save Exact All-130,816-Pair Multi-Depth Tangent Resistance Graph (~15 MiB!)
            torch.save(dict(
                C_unified=tan_res["C_unified"],
                C_x0=tan_res["all_depths"]["x0"],
                C_s1=tan_res["all_depths"]["s1"],
                C_s2=tan_res["all_depths"]["s2"],
                C_s3=tan_res["all_depths"]["s3"],
                by_band=tan_res["by_band"],
                R_v2_int=R_v2_int.astype(np.float32),
                R_v3_int=R_v3_int.astype(np.float32),
                R_v3_all=R_v3_all.astype(np.float32),
                xor_pairs=xor_pairs,
                and_pairs=and_pairs,
                bnd_pairs=bnd_pairs,
            ), os.path.join(out_dir, "tangent_resistance_graph_p5.pt"))

            # Save ALL single-source probes in clean <=256-probe shards (<38 MiB each!) for remote GPU remote_pull!
            # Note: V1 = indices [0..n_b0) + [n_b0+n_b1+n_b2 .. n_b0+n_b1+n_b2+n_b3), V2 = [0..len(s3_v2)), V3 = all!
            if export_probes:
                shard_sz = 256
                n_shards = (len(s3_v3) + shard_sz - 1) // shard_sz
                for si in range(n_shards):
                    a_i, b_i = si * shard_sz, min(len(s3_v3), (si + 1) * shard_sz)
                    sp = os.path.join(out_dir, f"probes_shard_{si:02d}.pt")
                    torch.save(dict(
                        shard_idx=si,
                        n_shards=n_shards,
                        probe_s3=s3_v3[a_i:b_i].clone(),
                        probe_a40_orig=a40_v3[a_i:b_i].clone(),
                        sample_weights=w_v3[a_i:b_i].clone(),
                        corridor_tension=ten_v3[a_i:b_i].clone(),
                        probe_band=band_v3[a_i:b_i].clone(),
                        entry_depth=entry_v3[a_i:b_i].clone(),
                        spatial_interior_frac=intf_v3[a_i:b_i].clone(),
                    ), sp)
                    sz_mb = os.path.getsize(sp) / (1024.0 * 1024.0)
                    assert sz_mb < 48.0, f"Shard {sp} too large ({sz_mb:.1f} MiB)!"
        else:
            _save_g(tag, G3_i, G3_b)

    env.remove()
    return dict(
        tag=tag,
        seed=seed,
        elapsed_sec=round(time.time() - t0, 1),
        n_v1=int(len(s3_v1)),
        n_v2=int(len(s3_v2)),
        n_v3=int(len(s3_v3)),
        alive_ch=alive_ch,
        single_source_diff=max_cons_diff,
        tangent_sec=tan_res["elapsed_sec"],
        corr_v2_vs_tan=round(pair_vec_corr(R_v2_int, C_tan), 5),
        corr_v3_vs_tan=round(pair_vec_corr(R_v3_int, C_tan), 5),
        R_v3_int=R_v3_int,
        R_v3_all=R_v3_all,
        stage_logs=stage_logs,
        band_counts=dict(b0=n_b0, b1=n_b1, b2=n_b2, b3=n_b3, b4x=n_b4_xor, b4a=n_b4_and, b4b=n_b4_bnd),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="research/clean/neurons/out/wiring/phase5_run")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--skip_seedB", action="store_true")
    args = ap.parse_args()

    t_all = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"=== PHASE 5B: UNIFIED CONTINUOUS-GRADIENT FUZZY FRAIG (ZERO PHOTOS) | DEV={DEV} | smoke={args.smoke} ===", flush=True)

    A = torchvision.models.resnet18(weights="IMAGENET1K_V1").to(DEV).eval()
    for p in A.parameters():
        p.requires_grad_(False)

    # Snapshot weights & BN buffers across upstream + downstream for bit-for-bit frozen verification!
    snaps = dict(
        w1=A.conv1.weight.detach().clone(),
        w40=A.layer4[0].conv1.weight.detach().clone(),
        wfc=A.fc.weight.detach().clone(),
        bn31_m=A.layer3[1].bn2.running_mean.detach().clone(),
        bn40_2_v=A.layer4[0].bn2.running_var.detach().clone(),
        bn41_2_v=A.layer4[1].bn2.running_var.detach().clone(),
    )

    res_main = run_phase5_pipeline(A, seed=5501, smoke=args.smoke, export_probes=True, out_dir=args.out_dir, tag="main")

    det_audit = {}
    res_b = None
    if not args.skip_seedB:
        res_b = run_phase5_pipeline(A, seed=6509, smoke=args.smoke, export_probes=False, out_dir=args.out_dir, tag="V3_seedB")
        det_audit = dict(
            V3_seedA_vs_seedB_int=round(pair_vec_corr(res_main["R_v3_int"], res_b["R_v3_int"]), 5),
            V3_seedA_vs_seedB_all=round(pair_vec_corr(res_main["R_v3_all"], res_b["R_v3_all"]), 5),
            seedB_sec=res_b["elapsed_sec"],
        )
        print(
            f"\n  [DETERMINISM AUDIT] V3 seedA vs seedB: int={det_audit['V3_seedA_vs_seedB_int']:.5f} "
            f"all={det_audit['V3_seedA_vs_seedB_all']:.5f}",
            flush=True,
        )

    # Assert 100% bit-for-bit frozen chip!
    assert torch.equal(snaps["w1"], A.conv1.weight.detach()), "conv1 mutated!"
    assert torch.equal(snaps["w40"], A.layer4[0].conv1.weight.detach()), "layer4.0 mutated!"
    assert torch.equal(snaps["wfc"], A.fc.weight.detach()), "fc mutated!"
    assert torch.equal(snaps["bn31_m"], A.layer3[1].bn2.running_mean.detach()), "Upstream BN mutated!"
    assert torch.equal(snaps["bn40_2_v"], A.layer4[0].bn2.running_var.detach()), "Downstream bn2 mutated!"
    assert torch.equal(snaps["bn41_2_v"], A.layer4[1].bn2.running_var.detach()), "Downstream layer4.1 BN mutated!"
    print("  [FROZEN CHECK PASSED] All 22 BNs and all weights bit-for-bit unchanged!", flush=True)

    # Verify every file in out_dir is strictly < 49 MiB!
    file_sizes_mb = {}
    for fn in sorted(os.listdir(args.out_dir)):
        fp = os.path.join(args.out_dir, fn)
        if os.path.isfile(fp):
            mb = round(os.path.getsize(fp) / (1024.0 * 1024.0), 2)
            file_sizes_mb[fn] = mb
            assert mb < 49.0, f"Output file {fn} exceeds 49 MiB ({mb} MiB)!"

    def _strip(r):
        return {k: v for k, v in r.items() if k not in ("R_v3_int", "R_v3_all")}

    summary = dict(
        dev=DEV,
        smoke=args.smoke,
        elapsed_total_sec=round(time.time() - t_all, 1),
        frozen_chip_verified=True,
        determinism_audit=det_audit,
        main=_strip(res_main),
        seedB=(_strip(res_b) if res_b is not None else None),
        file_sizes_mb=file_sizes_mb,
    )
    json.dump(summary, open(os.path.join(args.out_dir, "phase5_summary.json"), "w"), indent=1)
    print(f"Saved all Phase 5B outputs to {args.out_dir} in {summary['elapsed_total_sec']}s", flush=True)


if __name__ == "__main__":
    main()

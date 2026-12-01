"""Deterministic Wiring Track — Phase 5A: Continuous-Spectrum & Unified Resistance Microscope.

First-principles local CPU diagnostic (~2-3 min) run BEFORE building Phase 5B on remote GPUs:
  1. Continuous Corridor Tension Spectrum (`E_corridor`):
     Measures exact per-sample & batch-level internal-corridor tension across ALL 5 input regimes:
     ImageNet, Color-Shifted, Mixed Docs, CIFAR-100, and our brand-new 4-band `weird_gradient_512`
     stress suite (geometric step-blocks -> 16x16 scrambled jigsaw -> extreme contrast/channel perm
     -> multiscale+white-noise "blah" blends), plus ImageNet split-half ceiling (`500A vs 500B`).
  2. Exact 3x3 Outer-Neighbor Spatial-Lag Fidelity Audit:
     Measures all 8 non-center (dy, dx) != (0, 0) cross-pixel correlations (where 92%-96% of
     `s18_reading` dead-space reading lives!) across real suites and Phase-3/Phase-4 maps.
  3. Phase-4 False-Twin Hub Causal Autopsy:
     Traces the 15 worst `W1_Full22_NoHead` false-twin hubs across `FRAIG_r0_hum` (pre-miter),
     `FRAIG_s1_topo`, `FRAIG_final`, `W1_Full22`, `E1_vlsi_analytic` (valve-gated), and `weird_512`.
  4. KILLER RESISTANCE TEST (Raw Pixels `x0` vs. Frozen Internal `s1` vs. Frozen Internal `s2`):
     Evaluates ONE unified signed resistance axis `W_res = (E_split - E_join) / (E_split + E_join)`
     strictly inside 100% frozen `A.eval()` (zero auto-level BN bending!) on 72 balanced pairs:
       - 24 true universal strong twins (`Ru > 0.22`)
       - 24 false-twin hub pairs (`Ru <= 0.02` & `up_reconv > 0.60`)
       - 24 true universal strong rivals (`Ru < -0.10`)
     Proves which internal latent depth cleanly separates true twins, independent hubs, and hard
     rivals along ONE continuous axis before committing GPU time to Phase 5B!

Output:
  research/clean/neurons/out/wiring/exp5a_fuzzy_microscope.json
"""
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CLEAN = "/Users/shonusengupta/Cale_Experimentation/research/clean"
for p in ("neurons/s10", "neurons/s11", "neurons/s12", "neurons/s13", "neurons/s14",
          "neurons/s15", "neurons/s16", "neurons/s17", "neurons/wiring", "neuron/coarse", "distill"):
    full = os.path.join(CLEAN, p)
    if full not in sys.path:
        sys.path.insert(0, full)

import s4_common as S4  # noqa: E402
import r18  # noqa: E402
import wiring_io as WIO  # noqa: E402
from train_s17_cluster import apply_color_shift, cifar_u8_to_norm224, decode_doc_jpegs  # noqa: E402
from exp1_wiring_microscope import build_split_grams, corr_from_gram, forward_to_stage4  # noqa: E402
from exp2_deterministic_engines import build_engine1_vlsi_analytic_gram  # noqa: E402

torch.set_grad_enabled(True)
OUT_DIR = os.path.join(CLEAN, "neurons/out/wiring")
DEV = "cpu"


# =============================================================================
# 1. Deterministic 5th Suite: `weird_gradient_512` (4 Bands: In-Between -> Blah)
# =============================================================================
def build_weird_gradient_512(raw_img_u8, seed=5501):
    """Build deterministic 512-image stress suite spanning 4 non-natural bands (128 each):
      Band 0: Crisp synthetic geometric / barcode / step-block UI-like patterns
      Band 1: Scrambled 16x16 patch jigsaw of real photos (local ok, global broken)
      Band 2: Extreme-contrast / inverted / channel-permuted photos
      Band 3: Multi-scale + white-noise "blah" static blends
    Returns normalized (512, 3, 224, 224) float32 tensor + band labels (512,).
    """
    mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    # Band 0 (128): Crisp geometric / barcode / high-contrast step-blocks
    b0 = torch.zeros((128, 3, 224, 224), dtype=torch.float32)
    for i in range(128):
        bg = torch.rand((3, 1, 1), generator=gen)
        img = bg.expand(3, 224, 224).clone()
        if i % 3 == 0:
            # High-contrast stripes / barcode / grid lines
            freq = int(torch.randint(4, 24, (1,), generator=gen).item())
            col = torch.rand((3, 1, 1), generator=gen)
            if i % 2 == 0:
                for y in range(0, 224, freq * 2):
                    img[:, y:y + freq, :] = col
            else:
                for x in range(0, 224, freq * 2):
                    img[:, :, x:x + freq] = col
        else:
            n_rect = int(torch.randint(4, 18, (1,), generator=gen).item())
            for _ in range(n_rect):
                h = int(torch.randint(6, 72, (1,), generator=gen).item())
                w = int(torch.randint(6, 72, (1,), generator=gen).item())
                y0 = int(torch.randint(0, 224 - h, (1,), generator=gen).item())
                x0 = int(torch.randint(0, 224 - w, (1,), generator=gen).item())
                col = torch.rand((3, 1, 1), generator=gen)
                img[:, y0:y0 + h, x0:x0 + w] = col
        b0[i] = img
    b0 = (b0 - mean) / std

    # Band 1 (128): 16x16 scrambled jigsaw patches (14x14 = 196 patches permuted)
    src1 = raw_img_u8[:128].float() / 255.0
    if src1.shape[-2:] != (224, 224):
        src1 = F.interpolate(src1, size=(224, 224), mode="bilinear", align_corners=False)
    b1 = torch.zeros_like(src1)
    for i in range(128):
        patches = src1[i].unfold(1, 16, 16).unfold(2, 16, 16)  # (3, 14, 14, 16, 16)
        patches = patches.permute(1, 2, 0, 3, 4).reshape(196, 3, 16, 16)
        perm = torch.randperm(196, generator=gen)
        shuf = patches[perm].reshape(14, 14, 3, 16, 16).permute(2, 0, 3, 1, 4).reshape(3, 224, 224)
        b1[i] = shuf
    b1 = (b1 - mean) / std

    # Band 2 (128): Extreme contrast / inverted / channel-permuted / posterized
    src2 = raw_img_u8[128:256].float() / 255.0
    if src2.shape[-2:] != (224, 224):
        src2 = F.interpolate(src2, size=(224, 224), mode="bilinear", align_corners=False)
    b2 = torch.zeros_like(src2)
    perms = [[2, 0, 1], [1, 2, 0], [2, 1, 0], [0, 2, 1]]
    for i in range(128):
        im = src2[i]
        if i % 2 == 0:
            im = 1.0 - im  # inverted negative
        im = im[perms[i % len(perms)]]
        # Extreme contrast boost + clamp
        im = ((im - 0.5) * 2.4 + 0.5).clamp(0.0, 1.0)
        b2[i] = im
    b2 = (b2 - mean) / std

    # Band 3 (128): Multi-scale + pure white-noise "blah" static blends
    b3 = torch.zeros((128, 3, 224, 224), dtype=torch.float32)
    for i in range(128):
        if i < 64:
            # Pure unstructured Gaussian white noise ("blah" end of gradient!)
            im = torch.randn((3, 224, 224), generator=gen)
        else:
            # 50/50 multi-scale + white noise
            ms = torch.zeros((3, 224, 224), dtype=torch.float32)
            for s, w in [(7, 0.7), (28, 0.5), (112, 0.35)]:
                p = torch.randn((1, 3, s, s), generator=gen) * w
                ms += F.interpolate(p, size=(224, 224), mode="bilinear", align_corners=False)[0]
            im = 0.5 * ms / ms.std().clamp_min(1e-5) + 0.7 * torch.randn((3, 224, 224), generator=gen)
        b3[i] = (im / im.std().clamp_min(1e-5)).clamp(-2.5, 2.7)

    x_all = torch.cat([b0, b1, b2, b3], dim=0).contiguous()
    bands = np.repeat(np.arange(4, dtype=np.int64), 128)
    band_names = ["b0_geom_blocks", "b1_jigsaw_16x16", "b2_invert_extreme", "b3_blah_noise"]
    return x_all, bands, band_names


# =============================================================================
# 2. Exact Per-Sample + Batch Corridor Tension Monitor (Works From x0, s1, or s2!)
# =============================================================================
DOWNSTREAM_4_NAMES = ("layer4.0.bn2", "layer4.0.downsample.1", "layer4.1.bn1", "layer4.1.bn2")


class ContinuousCorridorMonitor:
    """Measures exact continuous internal-corridor tension `E_corridor` strictly inside frozen `A.eval()`.

    Supports entry at `x0` (all 22 BNs), `s1` (17 downstream BNs from layer2..layer4.1),
    or `s2` (12 downstream BNs from layer3..layer4.1).
    Tracks BOTH:
      - `batch_err`: dimensionless normalized batch (mu_b, sd_b) deviation vs saved BN running stats
      - `sample_tension`: per-sample continuous `E_corridor` (mean over layers of channel-wise
        standardized mean^2 + (std - 1)^2 + extreme-RMS hinge) so NO individual sample can hide
        behind a batch average!
    """

    def __init__(self, A, entry="x0", down_weight=2.0):
        self.entry = entry
        self.down_weight = float(down_weight)
        self.handles = []
        self.layer_names = []
        self.is_down = []
        self.batch_losses = []
        self.sample_tensions = []
        self.down_batch_ro = []

        for name, mod in A.named_modules():
            if not isinstance(mod, nn.BatchNorm2d):
                continue
            if entry == "s1" and (name == "bn1" or name.startswith("layer1")):
                continue
            if entry == "s2" and (name == "bn1" or name.startswith("layer1") or name.startswith("layer2")):
                continue
            is_d = name in DOWNSTREAM_4_NAMES
            self.layer_names.append(name)
            self.is_down.append(is_d)
            self.handles.append(mod.register_forward_pre_hook(self._make_hook(mod, is_d)))

    def _make_hook(self, bn, is_d):
        def _hook(mod, inp):
            u = inp[0]
            sd_ref = (bn.running_var + bn.eps).sqrt().clamp_min(1e-3)
            rm = bn.running_mean

            # Batch-level corridor alignment
            mu_b = u.mean(dim=(0, 2, 3))
            sd_b = (u.var(dim=(0, 2, 3), unbiased=False) + bn.eps).sqrt()
            l_b = ((mu_b - rm) / sd_ref).pow(2).mean() + ((sd_b - sd_ref) / sd_ref).pow(2).mean()
            self.batch_losses.append((l_b, is_d))
            if is_d:
                self.down_batch_ro.append(float(l_b.detach().item()))

            # Per-sample continuous corridor tension (B,)
            z = (u - rm[None, :, None, None]) / sd_ref[None, :, None, None]
            mu_s = z.mean(dim=(2, 3))                                    # (B, C)
            sd_s = (z.var(dim=(2, 3), unbiased=False) + 1e-4).sqrt()     # (B, C)
            # Note: on single images, per-channel spatial std is naturally ~0.7-1.0, so track
            # BOTH channel-level mean/rms AND overall standardized RMS!
            t_ch = mu_s.pow(2).mean(dim=1) + (sd_s - 0.85).pow(2).mean(dim=1)
            s_rms = z.pow(2).mean(dim=(1, 2, 3)).sqrt()
            t_rms = (s_rms - 1.0).pow(2)
            self.sample_tensions.append((0.5 * t_ch + 0.5 * t_rms, is_d))
        return _hook

    def reset(self):
        self.batch_losses = []
        self.sample_tensions = []
        self.down_batch_ro = []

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
        return float(np.mean(self.down_batch_ro)) if self.down_batch_ro else 0.0

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []


def forward_from_entry(A, h, entry="x0"):
    """Exact frozen forward pass from `x0`, `s1`, or `s2` through full ResNet-18 -> (s3, a40, logits)."""
    if entry == "x0":
        x0 = A.maxpool(A.relu(A.bn1(A.conv1(h))))
        s1 = A.layer1(x0)
        s2 = A.layer2(s1)
    elif entry == "s1":
        s2 = A.layer2(h)
    elif entry == "s2":
        s2 = h
    else:
        raise ValueError(entry)
    s3 = A.layer3(s2)
    b0 = A.layer4[0]
    a40 = F.relu(b0.bn1(b0.conv1(s3)))
    h40 = F.relu(b0.bn2(b0.conv2(a40)) + b0.downsample(s3))
    h41 = A.layer4[1](h40)
    logits = A.fc(A.avgpool(h41).flatten(1))
    return s3, a40, logits


@torch.no_grad()
def profile_suite_tension(A, x_t, bs=64):
    """Profile batch_err, down4_err, and per-sample tension quantiles for a tensor batch."""
    mon = ContinuousCorridorMonitor(A, entry="x0", down_weight=2.0)
    t_all, b_errs, dn_errs = [], [], []
    for i in range(0, len(x_t), bs):
        mon.reset()
        forward_from_entry(A, x_t[i:i + bs], entry="x0")
        b_errs.append(float(mon.batch_loss().item()))
        dn_errs.append(mon.down4_mean())
        t_all.append(mon.sample_tension_vec().cpu().numpy())
    mon.remove()
    tv = np.concatenate(t_all)
    return dict(
        n=int(len(x_t)),
        batch_env_mean=round(float(np.mean(b_errs)), 4),
        down4_env_mean=round(float(np.mean(dn_errs)), 4),
        sample_tension_mean=round(float(tv.mean()), 4),
        sample_tension_p10=round(float(np.percentile(tv, 10)), 4),
        sample_tension_p50=round(float(np.percentile(tv, 50)), 4),
        sample_tension_p90=round(float(np.percentile(tv, 90)), 4),
    )


# =============================================================================
# 3. 3x3 Outer-Neighbor Spatial-Lag Fidelity Audit (All 8 Non-Center Offsets!)
# =============================================================================
def spatial_3x3_lag_fidelity(G_cand, G_ref):
    """Measure cross-channel correlation accuracy on center tap (tap=4) AND all 8 outer taps (dy,dx)!

    In our 4865x4865 Master Gram, channel c's 9 unfolded 3x3 taps sit at indices `c*9 + t` (t=0..8,
    center=4). For each outer tap t != 4, we compare the 512x512 cross-lag correlation matrix
    between channel i at center (tap 4) and channel j at neighbor offset t against `G_ref`!
    """
    G1 = np.asarray(G_cand[:4608, :4608], dtype=np.float64)
    G2 = np.asarray(G_ref[:4608, :4608], dtype=np.float64)
    m1 = np.asarray(G_cand[:4608, -1], dtype=np.float64)
    m2 = np.asarray(G_ref[:4608, -1], dtype=np.float64)
    C1 = G1 - np.outer(m1, m1)
    C2 = G2 - np.outer(m2, m2)
    sd1 = np.sqrt(np.maximum(np.diag(C1), 1e-12))
    sd2 = np.sqrt(np.maximum(np.diag(C2), 1e-12))
    R1 = C1 / np.outer(sd1, sd1)
    R2 = C2 / np.outer(sd2, sd2)

    idx_c = np.arange(512) * 9 + 4
    iu = np.triu_indices(512, k=1)
    r_ctr = float(np.corrcoef(R1[np.ix_(idx_c, idx_c)][iu], R2[np.ix_(idx_c, idx_c)][iu])[0, 1])

    outer_r = []
    outer_diag_r = []
    for t in range(9):
        if t == 4:
            continue
        idx_t = np.arange(512) * 9 + t
        B1 = R1[np.ix_(idx_c, idx_t)]
        B2 = R2[np.ix_(idx_c, idx_t)]
        outer_r.append(float(np.corrcoef(B1.reshape(-1), B2.reshape(-1))[0, 1]))
        outer_diag_r.append(float(np.corrcoef(np.diag(B1), np.diag(B2))[0, 1]))

    return dict(
        center_pair_r=round(r_ctr, 4),
        outer8_all_r=round(float(np.mean(outer_r)), 4),
        outer8_self_lag_r=round(float(np.mean(outer_diag_r)), 4),
        outer8_min_r=round(float(np.min(outer_r)), 4),
    )


def auroc_binary(y_true, y_score):
    """Exact pure-NumPy Mann-Whitney AUROC (zero scipy dependency)."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    return float((diff > 0).mean() + 0.5 * (diff == 0).mean())


# =============================================================================
# 4. KILLER TEST: Unified Continuous Resistance (x0 vs. Frozen s1 vs. Frozen s2)
# =============================================================================
def init_latent_seeds(A, n, entry="s1", seed=5510):
    """Initialize zero-photo starting states calibrated strictly from the layer's own BN weights."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    if entry == "x0":
        ms = torch.zeros((n, 3, 224, 224), dtype=torch.float32)
        for s, w in [(7, 0.7), (14, 0.6), (28, 0.5), (56, 0.35), (112, 0.25)]:
            p = torch.randn((n, 3, s, s), generator=gen) * w
            ms += F.interpolate(p, size=(224, 224), mode="bilinear", align_corners=False)
        return (ms / ms.std(dim=(1, 2, 3), keepdim=True).clamp_min(1e-5)).clamp(-2.4, 2.6)

    if entry == "s1":
        C, H = 64, 56
        bn_ref = A.layer1[1].bn2
        scales = [(7, 0.7), (14, 0.6), (28, 0.5), (56, 0.4)]
    elif entry == "s2":
        C, H = 128, 28
        bn_ref = A.layer2[1].bn2
        scales = [(7, 0.7), (14, 0.6), (28, 0.5)]
    else:
        raise ValueError(entry)

    w_ch = bn_ref.weight.detach().abs().float().clamp_min(0.05)
    b_ch = bn_ref.bias.detach().float()
    h = torch.zeros((n, C, H, H), dtype=torch.float32)
    for s, w in scales:
        p = torch.randn((n, C, s, s), generator=gen) * w
        h += F.interpolate(p, size=(H, H), mode="bilinear", align_corners=False) if s != H else p
    h = h / h.std(dim=(2, 3), keepdim=True).clamp_min(1e-5)
    # Match post-residual-ReLU channel shift & scale strictly from weights!
    z_init = h * w_ch[None, :, None, None] + b_ch[None, :, None, None]
    return z_init


def measure_unified_resistance(A, pairs, ch_scale, entry="s2", steps=30, lr=0.12, w_env=3.5, seed=5510):
    """Measure (E_split, E_join, W_res) strictly inside 100% frozen `A.eval()` from `entry`!

    - Split test (both directions i->not j AND j->not i): push active >= 1.5, suppress other <= 0,
      under tight continuous internal corridor `w_env * (batch_loss + sample_tension)`.
      `E_split` = minimum total resistance (corridor tension + failure to separate) over both dirs!
    - Join test (i AND j): push `min(a_i, a_j) >= 1.5` under the EXACT same corridor penalty.
      `E_join` = corridor tension + failure to co-fire!
    - Unified Signed Resistance: `W_res = (E_split - E_join) / (E_split + E_join + 1e-4)` in [-1, +1].
    """
    t0 = time.time()
    n = len(pairs)
    ia = torch.tensor([p[0] for p in pairs], dtype=torch.long)
    ib = torch.tensor([p[1] for p in pairs], dtype=torch.long)
    idx = torch.arange(n)
    mon = ContinuousCorridorMonitor(A, entry=entry, down_weight=2.0)

    def _run_opt(mode_kind, t1, t2, s_off):
        z = init_latent_seeds(A, n, entry=entry, seed=seed + s_off).clone().requires_grad_(True)
        opt = torch.optim.Adam([z], lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.15)
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            mon.reset()
            h_in = z.clamp(-2.5, 2.7) if entry == "x0" else F.relu(z)
            _, a40, _ = forward_from_entry(A, h_in, entry=entry)
            v1 = a40[idx, t1, 1:6, 1:6] / ch_scale[t1][:, None, None]
            v2 = a40[idx, t2, 1:6, 1:6] / ch_scale[t2][:, None, None]
            m1 = v1.mean(dim=(1, 2))
            m2 = v2.mean(dim=(1, 2))

            if mode_kind == "split":
                # Want m1 >= 1.5 while m2 <= 0.0 (hinge targets -> stops pushing once achieved!)
                l_task = (F.relu(1.5 - m1).pow(2) + 2.5 * m2.pow(2)).mean()
            else:
                # Want matched-cell joint firing min(v1, v2) >= 1.2!
                jm = torch.minimum(v1, v2).mean(dim=(1, 2))
                l_task = F.relu(1.2 - jm).pow(2).mean()

            l_env = 0.6 * mon.batch_loss() + 0.4 * mon.sample_tension_vec().mean()
            loss = l_task + w_env * l_env
            if entry == "x0":
                dh = (z[:, :, 1:, :] - z[:, :, :-1, :]).abs().mean()
                dw = (z[:, :, :, 1:] - z[:, :, :, :-1]).abs().mean()
                loss = loss + 0.02 * (dh + dw)
            loss.backward()
            opt.step()
            sched.step()
            with torch.no_grad():
                if entry == "x0":
                    z.clamp_(-2.5, 2.7)

        # Clean evaluation of per-pair resistance cost!
        with torch.no_grad():
            mon.reset()
            h_in = z.clamp(-2.5, 2.7) if entry == "x0" else F.relu(z)
            _, a40, _ = forward_from_entry(A, h_in, entry=entry)
            v1 = a40[idx, t1, 1:6, 1:6] / ch_scale[t1][:, None, None]
            v2 = a40[idx, t2, 1:6, 1:6] / ch_scale[t2][:, None, None]
            m1 = v1.mean(dim=(1, 2))
            m2 = v2.mean(dim=(1, 2))
            t_vec = mon.sample_tension_vec()
            if mode_kind == "split":
                fail = F.relu(1.5 - m1).pow(2) + 2.5 * m2.pow(2)
                # Also measure pure leak ratio m2 / (m1 + 0.25)
                aux = m2 / (m1.clamp_min(0.0) + 0.25)
            else:
                jm = torch.minimum(v1, v2).mean(dim=(1, 2))
                fail = F.relu(1.2 - jm).pow(2)
                aux = jm
            # Total minimum-effort resistance = corridor tension + weighted residual task failure
            cost = (t_vec + 1.5 * fail).cpu().numpy()
            return cost, t_vec.cpu().numpy(), fail.cpu().numpy(), aux.cpu().numpy()

    c_ab, t_ab, f_ab, leak_ab = _run_opt("split", ia, ib, 1)
    c_ba, t_ba, f_ba, leak_ba = _run_opt("split", ib, ia, 2)
    c_and, t_and, f_and, j_and = _run_opt("join", ia, ib, 3)
    mon.remove()

    E_split = np.minimum(c_ab, c_ba)
    E_split_mean = 0.5 * (c_ab + c_ba)
    E_join = c_and
    W_res = (E_split - E_join) / (E_split + E_join + 1e-4)
    W_res_mean = (E_split_mean - E_join) / (E_split_mean + E_join + 1e-4)
    leak_min = np.minimum(leak_ab, leak_ba)
    return dict(
        entry=entry,
        elapsed_sec=round(time.time() - t0, 1),
        E_split=E_split,
        E_split_mean=E_split_mean,
        E_join=E_join,
        W_res=W_res,
        W_res_mean=W_res_mean,
        leak_min=leak_min,
        j_and=j_and,
        t_split=np.minimum(t_ab, t_ba),
        t_join=t_and,
    )


def main():
    t0 = time.time()
    print("=== PHASE 5A: CONTINUOUS-SPECTRUM & UNIFIED RESISTANCE MICROSCOPE (ZERO TRAINING) ===", flush=True)
    A = S4.load_A().eval()
    for p in A.parameters():
        p.requires_grad_(False)
    w_snap = A.layer4[0].conv1.weight.detach().clone()
    bn_snap = A.layer4[1].bn2.running_var.detach().clone()

    props = torch.load(os.path.join(CLEAN, "neurons/out/s15/cache_prop.pt"), map_location="cpu", weights_only=False)
    bundle = torch.load(os.path.join(CLEAN, "neurons/out/s17/s17_bundle.pt"), map_location="cpu", weights_only=False)
    vgraph = torch.load(os.path.join(OUT_DIR, "world_fraig_uva/verified_wiring_graph.pt"), map_location="cpu", weights_only=False)

    # Load 5 suites (ImageNet 512, Color-Shift 512, Mixed Docs 285, CIFAR-100 512, Weird Gradient 512)
    with torch.no_grad():
        ph = r18.net.Photos("read")
        raw_te_u8 = torch.from_numpy(ph.raw(bundle["test_rows"]).copy()).permute(0, 3, 1, 2)
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        x_img512 = (raw_te_u8[:512].float() / 255.0 - mean) / std
        x_shf512 = apply_color_shift(raw_te_u8[:512])
        x_docs = decode_doc_jpegs(bundle["ood_docs_jpegs"])

        c100 = np.load(os.path.join(CLEAN, "hf/cifar100/cifar100.npz"))
        rng = np.random.default_rng(1702)
        cif_tr_idx = np.concatenate([np.sort(rng.choice(np.where(c100["fine_train"] == c)[0], 10, replace=False))
                                     for c in range(100)])
        x_cif1k = cifar_u8_to_norm224(np.ascontiguousarray(c100["x_train"][cif_tr_idx]))
        x_cif512 = x_cif1k[:512]
        x_weird, weird_bands, weird_names = build_weird_gradient_512(raw_te_u8[512:768], seed=5501)

        # Forward suites to Stage 4
        s3_cif, a40_cif, _ = forward_to_stage4(A, x_cif1k, bs=64)
        s3_doc, a40_doc, _ = forward_to_stage4(A, x_docs, bs=64)
        s3_shf, a40_shf, _ = forward_to_stage4(A, x_shf512, bs=64)
        s3_wrd, a40_wrd, _ = forward_to_stage4(A, x_weird, bs=64)

        s3_real, a40_real = props["real"]["s3"], props["real"]["a40"]
        G_r_all, G_r_in, _ = build_split_grams(a40_real, s3_real)
        # Split-half finite-sample ceiling on ImageNet (500 vs 500)
        n_half = len(a40_real) // 2
        _, G_rA_in, _ = build_split_grams(a40_real[:n_half], s3_real[:n_half])
        _, G_rB_in, _ = build_split_grams(a40_real[n_half:2 * n_half], s3_real[n_half:2 * n_half])
        G_c_all, G_c_in, _ = build_split_grams(a40_cif, s3_cif)
        G_d_all, G_d_in, _ = build_split_grams(a40_doc, s3_doc)
        G_s_all, G_s_in, _ = build_split_grams(a40_shf, s3_shf)
        G_w_all, G_w_in, _ = build_split_grams(a40_wrd, s3_wrd)

    print(f"[{time.time()-t0:5.1f}s] Built 5 test suites + split Grams", flush=True)

    # 1. Continuous Corridor Tension Spectrum across ALL 5 suites (plus Weird 4 bands!)
    print("\n=== 1. CONTINUOUS CORRIDOR TENSION SPECTRUM (ALL 5 INPUT REGIMES) ===", flush=True)
    tension_profiles = {}
    for name, xt in [
        ("imagenet_512", x_img512),
        ("shifted_512", x_shf512),
        ("docs_285", x_docs),
        ("cifar100_512", x_cif512),
        ("weird_all_512", x_weird),
    ]:
        prof = profile_suite_tension(A, xt, bs=64)
        tension_profiles[name] = prof
        print(f"  {name:<18} | batch_env={prof['batch_env_mean']:.4f} down4={prof['down4_env_mean']:.4f} "
              f"| sample_E: p10={prof['sample_tension_p10']:.3f} med={prof['sample_tension_p50']:.3f} p90={prof['sample_tension_p90']:.3f}", flush=True)
    for bi, bname in enumerate(weird_names):
        prof = profile_suite_tension(A, x_weird[weird_bands == bi], bs=64)
        tension_profiles[f"weird_{bname}"] = prof
        print(f"    -> {bname:<18} | batch_env={prof['batch_env_mean']:.4f} down4={prof['down4_env_mean']:.4f} "
              f"| sample_E: med={prof['sample_tension_p50']:.3f} (p10..p90={prof['sample_tension_p10']:.3f}..{prof['sample_tension_p90']:.3f})", flush=True)

    # 2. Exact Split-Half Ceiling, Cross-Dataset Agreement & 3x3 Outer-Neighbor Spatial Fidelity
    print("\n=== 2. SPLIT-HALF CEILING, ZERO-TOLERANCE COUNTS & 3x3 SPATIAL FIDELITY ===", flush=True)
    iu = np.triu_indices(512, k=1)
    Rr, _, _ = corr_from_gram(G_r_in)
    RrA, _, _ = corr_from_gram(G_rA_in)
    RrB, _, _ = corr_from_gram(G_rB_in)
    Rc, _, _ = corr_from_gram(G_c_in)
    Rd, _, _ = corr_from_gram(G_d_in)
    Rs, _, _ = corr_from_gram(G_s_in)
    Rw, _, _ = corr_from_gram(G_w_in)

    same_rc = (np.sign(Rr[iu]) == np.sign(Rc[iu]))
    Ru = np.where(same_rc, np.sign(Rr[iu]) * np.sqrt(np.abs(Rr[iu] * Rc[iu])), 0.0)
    Ru_mat = np.zeros((512, 512), dtype=np.float64)
    Ru_mat[iu] = Ru
    Ru_mat[(iu[1], iu[0])] = Ru

    G_w1_in = WIO.unpack_sym_triu(torch.load(os.path.join(OUT_DIR, "world_fraig_uva/W1_Full22_NoHead_G_int.pt"), map_location="cpu", weights_only=False)["G_int"])
    G_w1_brd = WIO.unpack_sym_triu(torch.load(os.path.join(OUT_DIR, "world_fraig_uva/W1_Full22_NoHead_G_brd.pt"), map_location="cpu", weights_only=False)["G_brd"])
    G_w1_all = (25.0 / 49.0) * G_w1_in + (24.0 / 49.0) * G_w1_brd
    G_p3_in = WIO.unpack_sym_triu(torch.load(os.path.join(OUT_DIR, "fraig_uva/fraig_final_G_int.pt"), map_location="cpu", weights_only=False)["G_int"])
    G_p3_brd = WIO.unpack_sym_triu(torch.load(os.path.join(OUT_DIR, "fraig_uva/fraig_final_G_brd.pt"), map_location="cpu", weights_only=False)["G_brd"])
    G_p3_all = (25.0 / 49.0) * G_p3_in + (24.0 / 49.0) * G_p3_brd
    G_r0_all = WIO.unpack_sym_triu(torch.load(os.path.join(OUT_DIR, "fraig_uva/fraig_round0_G_all.pt"), map_location="cpu", weights_only=False)["G_all"])
    G_s1_all = WIO.unpack_sym_triu(torch.load(os.path.join(OUT_DIR, "fraig_uva/fraig_stage1_G_all.pt"), map_location="cpu", weights_only=False)["G_all"])
    G_e1_all, _ = build_engine1_vlsi_analytic_gram(A)

    Rw1, _, _ = corr_from_gram(G_w1_in)
    Rp3, _, _ = corr_from_gram(G_p3_in)
    Rr0, _, _ = corr_from_gram(G_r0_all)
    Rs1, _, _ = corr_from_gram(G_s1_all)
    Re1, _, _ = corr_from_gram(G_e1_all)

    split_half_r = round(float(np.corrcoef(RrA[iu], RrB[iu])[0, 1]), 4)
    print(f"  ImageNet split-half finite-sample ceiling (500 vs 500): r = {split_half_r:.4f}", flush=True)

    spatial_audit = {}
    for name, Ga, Rin in [
        ("CIFAR100", G_c_all, Rc),
        ("Docs285", G_d_all, Rd),
        ("Shifted512", G_s_all, Rs),
        ("Weird512", G_w_all, Rw),
        ("W1_Full22", G_w1_all, Rw1),
        ("P3_FRAIG", G_p3_all, Rp3),
        ("E1_vlsi_valve", G_e1_all, Re1),
    ]:
        sp = spatial_3x3_lag_fidelity(Ga, G_r_all)
        v = Rin[iu]
        rec = dict(
            int_vs_univ=round(float(np.corrcoef(v, Ru)[0, 1]), 4),
            int_vs_img=round(float(np.corrcoef(v, Rr[iu])[0, 1]), 4),
            fp_twins=int(((Ru <= 0.02) & (v > 0.20)).sum()),
            fn_twins=int(((Ru > 0.20) & (v < 0.05)).sum()),
            strong_riv_flips=int(((Ru < -0.08) & (v > 0.0)).sum()),
            spatial_3x3=sp,
        )
        spatial_audit[name] = rec
        print(f"  {name:<14} | intU={rec['int_vs_univ']:.4f} | FP_tw={rec['fp_twins']:3d} FN_tw={rec['fn_twins']:3d} rivFlip={rec['strong_riv_flips']:3d} "
              f"| 3x3 ctr={sp['center_pair_r']:.4f} outer8={sp['outer8_all_r']:.4f} selfLag={sp['outer8_self_lag_r']:.4f}", flush=True)

    # 3. Causal Autopsy on W1's Top-15 False-Twin Hub Errors (Pre-Miter Hum vs. Post-Miter vs. Valve-Gated E1!)
    print("\n=== 3. CAUSAL AUTOPSY OF W1'S TOP-15 FALSE-TWIN HUBS ===", flush=True)
    S_up = vgraph["S_up"]
    err_w1 = np.abs(Ru - Rw1[iu])
    worst15_idx = np.argsort(-err_w1)[:15]
    hub_trace = []
    for fi in worst15_idx:
        i, j = int(iu[0][fi]), int(iu[1][fi])
        row = dict(
            pair=[i, j],
            r_univ=round(float(Ru[fi]), 3),
            r_weird=round(float(Rw[i, j]), 3),
            S_up_diodefree=round(float(S_up[i, j]), 3),
            E1_valve_gated=round(float(Re1[i, j]), 3),
            P3_r0_hum=round(float(Rr0[i, j]), 3),
            P3_s1_topo=round(float(Rs1[i, j]), 3),
            P3_final=round(float(Rp3[i, j]), 3),
            W1_final=round(float(Rw1[i, j]), 3),
        )
        hub_trace.append(row)
        print(f"  ({i:3d},{j:3d}) univ={row['r_univ']:+.3f} weird={row['r_weird']:+.3f} | S_up={row['S_up_diodefree']:+.3f} E1_vlv={row['E1_valve_gated']:+.3f} "
              f"| hum={row['P3_r0_hum']:+.3f} topo={row['P3_s1_topo']:+.3f} P3={row['P3_final']:+.3f} W1={row['W1_final']:+.3f}", flush=True)

    # 4. KILLER RESISTANCE TEST: Raw Pixels `x0` vs. Frozen `s1` vs. Frozen `s2` on 72 Balanced Pairs!
    print("\n=== 4. KILLER RESISTANCE TEST: x0 (Pixels) vs. Frozen s1 vs. Frozen s2 (72 Pairs) ===", flush=True)
    # Use frozen natural-hum channel scale (zero photos!) from P3 probes
    p3_probes = WIO.load_best_wiring_probes(OUT_DIR)
    ch_scale = p3_probes["probe_a40_orig"].float().pow(2).mean(dim=(0, 2, 3)).sqrt().clamp_min(0.05)

    # Select 24 strongest true twins, 24 worst false-twin hubs (high S_up, low Ru), 24 strongest rivals
    tw_cand = np.where(Ru > 0.22)[0]
    tw_sel = tw_cand[np.argsort(-Ru[tw_cand])[:24]]
    hub_cand = np.where((Ru <= 0.02) & (S_up[iu] > 0.60))[0]
    hub_sel = hub_cand[np.argsort(-S_up[iu][hub_cand])[:24]]
    rv_cand = np.where(Ru < -0.10)[0]
    rv_sel = rv_cand[np.argsort(Ru[rv_cand])[:24]]

    test_idx = np.concatenate([tw_sel, hub_sel, rv_sel])
    test_pairs = [(int(iu[0][fi]), int(iu[1][fi])) for fi in test_idx]
    test_groups = np.array([0] * len(tw_sel) + [1] * len(hub_sel) + [2] * len(rv_sel))  # 0=twin, 1=false_hub, 2=rival
    test_ru = Ru[test_idx]
    test_rw = np.array([Rw[i, j] for (i, j) in test_pairs])

    res_results = {}
    for entry, steps, lr in [("s2", 35, 0.14), ("s1", 30, 0.12), ("x0", 25, 0.10)]:
        rr = measure_unified_resistance(A, test_pairs, ch_scale, entry=entry, steps=steps, lr=lr, w_env=3.5, seed=5510)
        wres = rr["W_res"]
        wres_m = rr["W_res_mean"]
        # Correlations & AUROCs!
        r_all_ru = float(np.corrcoef(wres, test_ru)[0, 1])
        r_all_ru_m = float(np.corrcoef(wres_m, test_ru)[0, 1])
        # Twins (0) vs False-Twin Hubs (1)
        m01 = (test_groups != 2)
        auc_tw_vs_hub = auroc_binary((test_groups[m01] == 0).astype(int), wres[m01])
        auc_tw_vs_hub_m = auroc_binary((test_groups[m01] == 0).astype(int), wres_m[m01])
        auc_split_only = auroc_binary((test_groups[m01] == 0).astype(int), rr["E_split"][m01])
        auc_leak_only = auroc_binary((test_groups[m01] == 0).astype(int), rr["leak_min"][m01])
        # Twins (0) vs Rivals (2)
        m02 = (test_groups != 1)
        auc_tw_vs_riv = auroc_binary((test_groups[m02] == 0).astype(int), wres[m02])
        # Hubs (1) vs Rivals (2)
        m12 = (test_groups != 0)
        auc_hub_vs_riv = auroc_binary((test_groups[m12] == 1).astype(int), wres[m12])

        # High-confidence precision check (top 12 highest W_res -> true twins? bottom 12 -> true rivals?)
        top12_prec_tw = float((test_groups[np.argsort(-wres)[:12]] == 0).mean() * 100.0)
        bot12_prec_rv = float((test_groups[np.argsort(wres)[:12]] == 2).mean() * 100.0)

        summary = dict(
            elapsed_sec=rr["elapsed_sec"],
            corr_Wres_vs_Ru=round(r_all_ru, 4),
            corr_WresMean_vs_Ru=round(r_all_ru_m, 4),
            auroc_twin_vs_falsehub=round(auc_tw_vs_hub, 4),
            auroc_twin_vs_falsehub_mean=round(auc_tw_vs_hub_m, 4),
            auroc_split_cost_only=round(auc_split_only, 4),
            auroc_leak_only=round(auc_leak_only, 4),
            auroc_twin_vs_rival=round(auc_tw_vs_riv, 4),
            auroc_falsehub_vs_rival=round(auc_hub_vs_riv, 4),
            top12_twin_precision_pct=round(top12_prec_tw, 1),
            bot12_rival_precision_pct=round(bot12_prec_rv, 1),
            group_means=dict(
                twins=dict(W_res=round(float(wres[test_groups == 0].mean()), 4),
                           E_split=round(float(rr["E_split"][test_groups == 0].mean()), 4),
                           E_join=round(float(rr["E_join"][test_groups == 0].mean()), 4),
                           leak=round(float(rr["leak_min"][test_groups == 0].mean()), 4)),
                false_hubs=dict(W_res=round(float(wres[test_groups == 1].mean()), 4),
                                E_split=round(float(rr["E_split"][test_groups == 1].mean()), 4),
                                E_join=round(float(rr["E_join"][test_groups == 1].mean()), 4),
                                leak=round(float(rr["leak_min"][test_groups == 1].mean()), 4)),
                rivals=dict(W_res=round(float(wres[test_groups == 2].mean()), 4),
                            E_split=round(float(rr["E_split"][test_groups == 2].mean()), 4),
                            E_join=round(float(rr["E_join"][test_groups == 2].mean()), 4),
                            leak=round(float(rr["leak_min"][test_groups == 2].mean()), 4)),
            ),
        )
        res_results[entry] = summary
        print(
            f"  [{entry}] ({rr['elapsed_sec']:4.1f}s) | corr(W_res,Ru)={r_all_ru:+.4f} (mean={r_all_ru_m:+.4f}) "
            f"| AUC(Tw vs Hub)={auc_tw_vs_hub:.4f} (leak={auc_leak_only:.4f}) "
            f"| AUC(Tw vs Riv)={auc_tw_vs_riv:.4f} | AUC(Hub vs Riv)={auc_hub_vs_riv:.4f} "
            f"| Top12Tw={top12_prec_tw:5.1f}% Bot12Rv={bot12_prec_rv:5.1f}%",
            flush=True,
        )
        print(
            f"        means: Twins W={summary['group_means']['twins']['W_res']:+.3f} (Es={summary['group_means']['twins']['E_split']:.3f}, Ej={summary['group_means']['twins']['E_join']:.3f}) "
            f"| Hubs W={summary['group_means']['false_hubs']['W_res']:+.3f} (Es={summary['group_means']['false_hubs']['E_split']:.3f}, Ej={summary['group_means']['false_hubs']['E_join']:.3f}) "
            f"| Rivals W={summary['group_means']['rivals']['W_res']:+.3f} (Es={summary['group_means']['rivals']['E_split']:.3f}, Ej={summary['group_means']['rivals']['E_join']:.3f})",
            flush=True,
        )

    # Assert 100% bit-for-bit frozen chip
    assert torch.equal(w_snap, A.layer4[0].conv1.weight.detach()), "Weight mutated!"
    assert torch.equal(bn_snap, A.layer4[1].bn2.running_var.detach()), "BN mutated!"

    out = dict(
        split_half_imagenet_ceiling=split_half_r,
        tension_profiles=tension_profiles,
        spatial_3x3_and_error_audit=spatial_audit,
        w1_top15_false_hub_trace=hub_trace,
        killer_resistance_test=res_results,
        elapsed_sec=round(time.time() - t0, 1),
    )
    out_path = os.path.join(OUT_DIR, "exp5a_fuzzy_microscope.json")
    json.dump(out, open(out_path, "w"), indent=1)
    print(f"\nSaved {out_path} in {out['elapsed_sec']}s (100% frozen chip verified!)", flush=True)


if __name__ == "__main__":
    main()

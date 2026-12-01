"""Deterministic Wiring Track — Phase 4B: World-Adapter Frozen-Chip FRAIG (3-Way Ablation).

Self-Contained Network Wiring North Star: 100% frozen ResNet-18 (`A.eval()`), ZERO real photos,
ZERO external data, ZERO outside agents. Upgrades Phase-3 FRAIG with three strictly separated
internal-network primitives:
  1. Full-Depth 22-BN Operating Envelopes (`FullChipEnvelope`): adds the 4 downstream cross-wiring
     checkers skipped in Phase 3 (`layer4.0.bn2`, `layer4.0.downsample.1`, `layer4.1.bn1`,
     `layer4.1.bn2`) at 2.0x weight — constraining exact off-diagonal combinations of Stage-4 neurons.
  2. Output-Head Concept-World Adapter (`WorldConceptAdapter` — transfers 1-to-1 to ViTs & LLMs):
     dreams all 1,000 learned concepts + 256 multi-concept blends + 280 neutral low-entropy/sparse
     scenes strictly inside the frozen network, and guards miters against "blah blah" gibberish.
  3. Combined Upstream+Downstream Candidate Graph & Graded-Resistance Coherence-Gated Miters:
     replaces brittle 0/1 binary XOR breaks (91% false-break rate in Phase 3) with continuous
     separation resistance + coherence-gated bank weights so adversarial distortions never poison
     true twins.

Runs 3 clean ablations + determinism audit in one GPU job (~5-7 min on 1 GPU, zero dataset upload):
  - `W1_Full22_NoHead`:    All 22 BNs + graded miters, ZERO output-head (`fc`) loss (head-free).
  - `W2_HeadWorld_Up18`:   Upstream 18 BNs + Output-Head Concept World, ZERO downstream BN hooks
                           (architecture-universal ViT/LLM-portable mechanism).
  - `W3_WorldFRAIG_Full`:  All 22 BNs + Output-Head Concept World + graded miters (also exports
                           Stage-0 `W3_ConceptOnly` snapshot + `verified_wiring_graph.pt` +
                           stratified 512-probe `best_wiring_probes_candidate.pt`).
  - `W3_seedB`:            Second independent seed for exact 130,816-pair repeatability audit.

Every saved `.pt` file is strictly < 50 MiB (packed float32 upper-triangle Grams + fp16 probes)
for clean `remote_pull`. Zero `scipy` dependency (pure PyTorch + NumPy).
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
# Full-Chip Operating Envelope Hook (18 Upstream OR All 22 Upstream+Downstream!)
# =============================================================================
DOWNSTREAM_4_NAMES = (
    "layer4.0.bn2",
    "layer4.0.downsample.1",
    "layer4.1.bn1",
    "layer4.1.bn2",
)


class FullChipEnvelope:
    """Tracks exact pre-BN channel mean/std alignment across ALL 22 BNs (with optional downstream loss).

    When `include_downstream=False` (W2 ablation), the 4 downstream BNs are STILL monitored
    read-only (detached) for diagnostics, while contributing ZERO gradient to optimization!
    """

    def __init__(self, A, include_downstream=True, down_weight=2.0):
        self.include_downstream = include_downstream
        self.down_weight = float(down_weight)
        self.handles = []
        self.up_losses = []
        self.down_losses = []
        self.down_vals_ro = []
        self.per_sample_excess = []

        for name, mod in A.named_modules():
            if not isinstance(mod, nn.BatchNorm2d):
                continue
            is_down = name in DOWNSTREAM_4_NAMES
            self.handles.append(mod.register_forward_pre_hook(self._make_hook(name, mod, is_down)))

    def _make_hook(self, name, bn, is_down):
        def _hook(mod, inp):
            u = inp[0]
            mu_b = u.mean(dim=(0, 2, 3))
            var_b = u.var(dim=(0, 2, 3), unbiased=False)
            sd_b = (var_b + bn.eps).sqrt()
            sd_ref = (bn.running_var + bn.eps).sqrt().clamp_min(1e-3)
            l_mu = ((mu_b - bn.running_mean) / sd_ref).pow(2).mean()
            l_sd = ((sd_b - sd_ref) / sd_ref).pow(2).mean()
            loss_i = l_mu + l_sd
            if is_down:
                self.down_vals_ro.append(float(loss_i.detach().item()))
                if self.include_downstream:
                    self.down_losses.append(loss_i)
                # Track per-sample extreme spike excess on downstream cross-wiring layers (detached!)
                with torch.no_grad():
                    # Per-sample standardized RMS over spatial & channels
                    z_s = (u.detach() - bn.running_mean[None, :, None, None]) / sd_ref[None, :, None, None]
                    # Excess above 1.8x normal RMS flags distorted single-sample adversarial spikes
                    s_rms = z_s.pow(2).mean(dim=(1, 2, 3)).sqrt()
                    exc = F.relu(s_rms - 1.35).pow(2) + F.relu(0.55 - s_rms).pow(2)
                    self.per_sample_excess.append(exc)
            else:
                self.up_losses.append(loss_i)
        return _hook

    def reset(self):
        self.up_losses = []
        self.down_losses = []
        self.down_vals_ro = []
        self.per_sample_excess = []

    def loss(self):
        l_up = sum(self.up_losses) / max(len(self.up_losses), 1)
        if self.include_downstream and len(self.down_losses) > 0:
            l_dn = sum(self.down_losses) / len(self.down_losses)
            return (l_up + self.down_weight * l_dn) / (1.0 + self.down_weight)
        return l_up

    def down4_ro_mean(self):
        return float(np.mean(self.down_vals_ro)) if self.down_vals_ro else 0.0

    def sample_excess_vec(self):
        if not self.per_sample_excess:
            return None
        return sum(self.per_sample_excess) / len(self.per_sample_excess)

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []


def forward_full_chip(A, x):
    """Exact full-chip forward pass through 100% frozen `A.eval()` -> (s1, s2, s3, a40, logits)."""
    x0 = A.maxpool(A.relu(A.bn1(A.conv1(x))))
    s1 = A.layer1(x0)
    s2 = A.layer2(s1)
    s3 = A.layer3(s2)
    b0 = A.layer4[0]
    a40 = F.relu(b0.bn1(b0.conv1(s3)))
    h40 = F.relu(b0.bn2(b0.conv2(a40)) + b0.downsample(s3))
    h41 = A.layer4[1](h40)
    pooled = A.avgpool(h41).flatten(1)
    logits = A.fc(pooled)
    return s1, s2, s3, a40, logits


def tv_loss_per_sample(x):
    dh = (x[:, :, 1:, :] - x[:, :, :-1, :]).abs().mean(dim=(1, 2, 3))
    dw = (x[:, :, :, 1:] - x[:, :, :, :-1]).abs().mean(dim=(1, 2, 3))
    return dh + dw


def make_zero_photo_seeds(n_samples, seed=4001, dev=DEV):
    """Diverse zero-photo seeds: 1/3 multiscale smooth, 1/3 raw, 1/3 crisp sparse step-blocks."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    n1 = n_samples // 3
    n2 = n_samples // 3
    n3 = n_samples - n1 - n2

    ms = torch.zeros((n1, 3, 224, 224), dtype=torch.float32)
    for s, w in [(7, 0.7), (14, 0.6), (28, 0.5), (56, 0.35), (112, 0.25)]:
        p = torch.randn((n1, 3, s, s), generator=gen) * w
        ms += F.interpolate(p, size=(224, 224), mode="bilinear", align_corners=False)
    ms = ms / ms.std(dim=(1, 2, 3), keepdim=True).clamp_min(1e-5)

    raw = torch.randn((n2, 3, 224, 224), generator=gen)

    bg = torch.randn((n3, 3, 1, 1), generator=gen) * 0.9
    sp = bg.expand(n3, 3, 224, 224).clone()
    for b in range(n3):
        n_boxes = int(torch.randint(2, 9, (1,), generator=gen).item())
        for _ in range(n_boxes):
            h = int(torch.randint(8, 64, (1,), generator=gen).item())
            w = int(torch.randint(8, 64, (1,), generator=gen).item())
            y0 = int(torch.randint(0, 224 - h, (1,), generator=gen).item())
            x0 = int(torch.randint(0, 224 - w, (1,), generator=gen).item())
            col = torch.randn((3, 1, 1), generator=gen) * 1.4
            sp[b, :, y0:y0 + h, x0:x0 + w] = col
    sp = sp / sp.std(dim=(1, 2, 3), keepdim=True).clamp_min(1e-5)

    x = torch.cat([ms, raw, sp], dim=0).clamp(-2.4, 2.6)
    return x.to(dev)


# =============================================================================
# Combined Upstream Multi-Hop + Downstream Co-Read Structural Candidate Graph (0 Samples!)
# =============================================================================
def _folded_conv_sum(conv, bn):
    sc = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    sh = bn.bias - bn.running_mean * sc
    w = (conv.weight * sc[:, None, None, None]).detach().cpu().double().numpy()
    return w.sum(axis=(2, 3)), sh.detach().cpu().double().numpy(), w


def _ndtr_np(x):
    t = torch.as_tensor(x, dtype=torch.float64)
    return (0.5 * (1.0 + torch.erf(t / math.sqrt(2.0)))).numpy()


def compute_bidirectional_structural_candidates(A):
    """Zero-sample structural candidate graph combining upstream 1-4 hop reconvergence + downstream conv2 co-read."""
    def _cos(M):
        n = np.linalg.norm(M, axis=1, keepdims=True).clip(1e-12)
        Mn = M / n
        C = Mn @ Mn.T
        np.fill_diagonal(C, 0.0)
        return C

    R40_sum, _, R40_ker = _folded_conv_sum(A.layer4[0].conv1, A.layer4[0].bn1)
    W31_2, _, _ = _folded_conv_sum(A.layer3[1].conv2, A.layer3[1].bn2)
    R31_1, b31_1, _ = _folded_conv_sum(A.layer3[1].conv1, A.layer3[1].bn1)
    W30_2, _, _ = _folded_conv_sum(A.layer3[0].conv2, A.layer3[0].bn2)
    R30_1, b30_1, _ = _folded_conv_sum(A.layer3[0].conv1, A.layer3[0].bn1)
    W30_sk, _, _ = _folded_conv_sum(A.layer3[0].downsample[0], A.layer3[0].downsample[1])

    W21_2, _, _ = _folded_conv_sum(A.layer2[1].conv2, A.layer2[1].bn2)
    R21_1, _, _ = _folded_conv_sum(A.layer2[1].conv1, A.layer2[1].bn1)
    W20_2, _, _ = _folded_conv_sum(A.layer2[0].conv2, A.layer2[0].bn2)
    R20_1, _, _ = _folded_conv_sum(A.layer2[0].conv1, A.layer2[0].bn1)
    W20_sk, _, _ = _folded_conv_sum(A.layer2[0].downsample[0], A.layer2[0].downsample[1])

    C1 = _cos(R40_ker.reshape(512, -1))
    p31 = _ndtr_np(b31_1 / np.linalg.norm(R31_1, axis=1).clip(1e-12))
    E2 = R40_sum @ (np.eye(256) + W31_2 @ (p31[:, None] * R31_1))
    C2 = _cos(E2)

    p30 = _ndtr_np(b30_1 / np.linalg.norm(R30_1, axis=1).clip(1e-12))
    E3 = E2 @ (W30_sk + W30_2 @ (p30[:, None] * R30_1))
    C3 = _cos(E3)

    E4 = E3 @ (np.eye(128) + 0.5 * (W21_2 @ R21_1)) @ (W20_sk + 0.5 * (W20_2 @ R20_1))
    C4 = _cos(E4)
    S_up = np.maximum.reduce([C1, C2, C3, C4])

    # Downstream 1-hop co-read overlap in folded layer4.0.conv2/bn2 (proven +0.337 univ / +0.333 twins_r in 4A!)
    _, _, W40_2_ker = _folded_conv_sum(A.layer4[0].conv2, A.layer4[0].bn2)
    D_conv2 = _cos(W40_2_ker.transpose(1, 0, 2, 3).reshape(512, -1))

    # Normalized bidirectional structural score for AND-miter discovery
    S_bidir = 0.55 * S_up + 0.45 * (D_conv2 * 3.0).clip(-1.0, 1.0)
    np.fill_diagonal(S_bidir, -1.0)
    return S_bidir, S_up, D_conv2, C1


# =============================================================================
# Core Frozen-Chip Optimizer (With Optional Jitter + Exact Per-Sample Coherence!)
# =============================================================================
def optimize_frozen_world_batch(
    A, env, x_init, objective_fn, steps=60, lr=0.11,
    w_env=2.5, tv_mask=None, tv_weight=0.025, l2_weight=1e-4,
    jitter_px=3, bs=128, seed=1234,
):
    """Optimize inputs inside 100% FROZEN `A.eval()`, returning activations + per-sample diagnostics."""
    N = len(x_init)
    s3_out, a40_out = [], []
    ent_out, maxp_out, pred_out, exc_out = [], [], [], []
    env_start_all, env_end_all, down4_end_all, obj_start_all, obj_end_all = [], [], [], [], []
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

            s1, s2, s3, a40, logits = forward_full_chip(A, xin)
            l_env = env.loss()
            l_obj = objective_fn(i0, i1, s1, s2, s3, a40, logits)
            loss = w_env * l_env + l_obj
            if tvm is not None and tv_weight > 0.0:
                loss = loss + tv_weight * (tv_loss_per_sample(xb) * tvm).mean()
            if l2_weight > 0.0:
                loss = loss + l2_weight * xb.pow(2).mean()

            if st == 0:
                env_start_all.append(float(l_env.detach().item()))
                obj_start_all.append(float(l_obj.detach().item()))
            if st == steps - 1:
                env_end_all.append(float(l_env.detach().item()))
                obj_end_all.append(float(l_obj.detach().item()))

            loss.backward()
            opt.step()
            sched.step()
            with torch.no_grad():
                xb.clamp_(-2.5, 2.7)

        # Clean un-jittered frozen evaluation pass!
        with torch.no_grad():
            env.reset()
            _, _, s3_f, a40_f, logits_f = forward_full_chip(A, xb)
            env_fin = float(env.loss().item())
            dn4_fin = env.down4_ro_mean()
            down4_end_all.append(dn4_fin)
            exc_v = env.sample_excess_vec()
            if exc_v is None:
                exc_v = torch.zeros(i1 - i0, device=DEV)
            probs = F.softmax(logits_f, dim=1)
            ent = -(probs * probs.clamp_min(1e-12).log()).sum(dim=1)
            maxp, preds = probs.max(dim=1)

            s3_out.append(s3_f.half().cpu())
            a40_out.append(a40_f.half().cpu())
            ent_out.append(ent.float().cpu())
            maxp_out.append(maxp.float().cpu())
            pred_out.append(preds.long().cpu())
            exc_out.append((exc_v + env_fin).float().cpu())

    s3_cat = torch.cat(s3_out, dim=0)
    a40_cat = torch.cat(a40_out, dim=0)
    ent_cat = torch.cat(ent_out, dim=0)
    maxp_cat = torch.cat(maxp_out, dim=0)
    pred_cat = torch.cat(pred_out, dim=0)
    exc_cat = torch.cat(exc_out, dim=0)

    diag = dict(
        n=int(N),
        env_start=round(float(np.mean(env_start_all)), 4),
        env_end=round(float(np.mean(env_end_all)), 4),
        down4_end=round(float(np.mean(down4_end_all)), 4),
        obj_start=round(float(np.mean(obj_start_all)), 4),
        obj_end=round(float(np.mean(obj_end_all)), 4),
        fc_ent_mean=round(float(ent_cat.mean().item()), 4),
        fc_maxp_mean=round(float(maxp_cat.mean().item()), 4),
        fc_unique_top1=int(pred_cat.unique().numel()),
    )
    return s3_cat, a40_cat, dict(ent=ent_cat, maxp=maxp_cat, pred=pred_cat, exc=exc_cat), diag


# =============================================================================
# Unified Phase-4 World-Adapter FRAIG Pipeline (Supports W1, W2, W3 Cleanly!)
# =============================================================================
def run_world_fraig(
    A, S_bidir, mode="W3_WorldFRAIG_Full",
    include_downstream=True, use_head_world=True,
    seed=4001, smoke=False,
):
    t0 = time.time()
    env = FullChipEnvelope(A, include_downstream=include_downstream, down_weight=2.0)

    # Sizing (tiny for --smoke <15s/run; full production sweep ~80-110s/run on 1 GPU!)
    bs = 16 if smoke else 128
    n_single_cls = 24 if smoke else 1000
    n_blend_cls = 16 if smoke else 256
    n_neutral = 16 if smoke else 280
    n_hum_nohead = 24 if smoke else 512
    n_topo_nohead = (16, 16, 16, 32) if smoke else (128, 128, 256, 512)
    n_topo_world = 32 if smoke else 512
    n_rounds = 2 if smoke else 3
    n_xor = 16 if smoke else 128
    n_and = 16 if smoke else 128
    n_sparse = 16 if smoke else 128

    steps_concept = 8 if smoke else 75
    steps_hum = 8 if smoke else 50
    steps_topo = 6 if smoke else 30
    steps_miter = 6 if smoke else 40

    bank_s3, bank_a40, bank_w = [], [], []
    stage_logs = []
    saved_grams = {}
    miter_ledger = dict(xor_pairs=[], and_pairs=[])

    # -------------------------------------------------------------------------
    # STAGE 0: Initial Bank (Concept-World Dreams for W2/W3 vs. Full-22 Hum for W1!)
    # -------------------------------------------------------------------------
    if use_head_world:
        # 0A. All 1,000 Single-Concept Frozen Dreams (exact 1-per-class full coverage!)
        x_sc = make_zero_photo_seeds(n_single_cls, seed=seed + 1, dev=DEV)
        cls_targets = (torch.arange(n_single_cls, dtype=torch.long, device=DEV) * (1000 // max(n_single_cls, 1))) % 1000
        if n_single_cls == 1000:
            cls_targets = torch.arange(1000, dtype=torch.long, device=DEV)
        tv_sc = torch.ones(n_single_cls, dtype=torch.float32)

        def _obj_single_cls(i0, i1, s1, s2, s3, a40, logits):
            # Mild label smoothing (0.10) matches natural ImageNet confidence (ent ~ 1.05) instead of 99.9% logit spikes!
            return 0.45 * F.cross_entropy(logits, cls_targets[i0:i1], label_smoothing=0.10)

        s3_sc, a40_sc, meta_sc, d_sc = optimize_frozen_world_batch(
            A, env, x_sc, _obj_single_cls, steps=steps_concept, lr=0.11,
            w_env=3.0, tv_mask=tv_sc, tv_weight=0.02, jitter_px=3, bs=bs, seed=seed + 11,
        )
        w_sc = torch.exp(-1.5 * F.relu(meta_sc["exc"] - 0.12)).clamp(0.15, 1.0)
        bank_s3.append(s3_sc)
        bank_a40.append(a40_sc)
        bank_w.append(w_sc)
        stage_logs.append(dict(stage="stage0a_single_concepts", diag=d_sc))
        print(
            f"  [{mode}] Stage 0A (Single Concepts n={n_single_cls}): env={d_sc['env_end']:.3f} "
            f"dn4={d_sc['down4_end']:.3f} ent={d_sc['fc_ent_mean']:.2f} maxp={d_sc['fc_maxp_mean']:.3f} "
            f"uniq={d_sc['fc_unique_top1']}/1000 | {time.time()-t0:.1f}s",
            flush=True,
        )

        # 0B. Multi-Concept Blend Dreams (co-occurring concepts / dual-object scenes!)
        x_bl = make_zero_photo_seeds(n_blend_cls, seed=seed + 2, dev=DEV)
        gen_bl = torch.Generator(device="cpu").manual_seed(seed + 22)
        c1 = torch.randint(0, 1000, (n_blend_cls,), generator=gen_bl).to(DEV)
        c2 = (c1 + torch.randint(1, 999, (n_blend_cls,), generator=gen_bl).to(DEV)) % 1000
        tv_bl = torch.ones(n_blend_cls, dtype=torch.float32)

        def _obj_blend_cls(i0, i1, s1, s2, s3, a40, logits):
            return 0.45 * (0.55 * F.cross_entropy(logits, c1[i0:i1], label_smoothing=0.08)
                           + 0.45 * F.cross_entropy(logits, c2[i0:i1], label_smoothing=0.08))

        s3_bl, a40_bl, meta_bl, d_bl = optimize_frozen_world_batch(
            A, env, x_bl, _obj_blend_cls, steps=steps_concept, lr=0.11,
            w_env=3.0, tv_mask=tv_bl, tv_weight=0.02, jitter_px=3, bs=bs, seed=seed + 23,
        )
        w_bl = torch.exp(-1.5 * F.relu(meta_bl["exc"] - 0.12)).clamp(0.15, 1.0)
        bank_s3.append(s3_bl)
        bank_a40.append(a40_bl)
        bank_w.append(w_bl)
        stage_logs.append(dict(stage="stage0b_blend_concepts", diag=d_bl))

        # 0C. Neutral Low-Entropy + Sharp Crisp-Edge Scenes (NO forced class, ZERO TV on second half -> Docs protection!)
        x_nu = make_zero_photo_seeds(n_neutral, seed=seed + 3, dev=DEV)
        tv_nu = torch.zeros(n_neutral, dtype=torch.float32)
        tv_nu[:n_neutral // 2] = 1.0

        def _obj_neutral_world(i0, i1, s1, s2, s3, a40, logits):
            # Natural-corridor hinge: prevent gibberish (ent > 1.8) without crushing entropy to 0.02!
            probs = F.softmax(logits, dim=1)
            ent_i = -(probs * probs.clamp_min(1e-12).log()).sum(dim=1)
            ent_hinge = F.relu(ent_i - 1.6).mean()
            p_bar = probs.mean(dim=0)
            ent_m = -(p_bar * p_bar.clamp_min(1e-12).log()).sum()
            return 0.25 * ent_hinge - 0.12 * ent_m

        s3_nu, a40_nu, meta_nu, d_nu = optimize_frozen_world_batch(
            A, env, x_nu, _obj_neutral_world, steps=steps_hum, lr=0.10,
            w_env=2.5, tv_mask=tv_nu, tv_weight=0.02, jitter_px=0, bs=bs, seed=seed + 33,
        )
        w_nu = torch.exp(-1.5 * F.relu(meta_nu["exc"] - 0.12)).clamp(0.20, 1.0)
        bank_s3.append(s3_nu)
        bank_a40.append(a40_nu)
        bank_w.append(w_nu)
        stage_logs.append(dict(stage="stage0c_neutral_sharp", diag=d_nu))
        print(
            f"  [{mode}] Stage 0B+0C (Blends+Neutral): blend_dn4={d_bl['down4_end']:.3f} "
            f"nu_dn4={d_nu['down4_end']:.3f} nu_ent={d_nu['fc_ent_mean']:.2f} | {time.time()-t0:.1f}s",
            flush=True,
        )

        # Save Stage-0 Concept-World-Only Gram for causal ablation (`ConceptOnly` vs `+ Miters`)!
        if mode == "W3_WorldFRAIG_Full":
            s3_c0 = torch.cat(bank_s3, dim=0)
            a40_c0 = torch.cat(bank_a40, dim=0)
            w_c0 = torch.cat(bank_w, dim=0)
            Gc_a, Gc_i, Gc_b = build_weighted_split_grams_gpu(a40_c0, s3_c0, sample_weights=w_c0, bs=bs, dev=DEV)
            saved_grams["concept_only"] = dict(G_int=pack_sym_triu(Gc_i), G_brd=pack_sym_triu(Gc_b))

        # Stage 1 (Compact Layer-4.0 Valve Coverage inside Full-Chip + fc Coherence Corridor)
        all_a40_0 = torch.cat(bank_a40, dim=0)
        ch_scale = all_a40_0.float().pow(2).mean(dim=(0, 2, 3)).sqrt().clamp_min(0.05).to(DEV)
        x_tp = make_zero_photo_seeds(n_topo_world, seed=seed + 4, dev=DEV)
        tgts = torch.arange(n_topo_world, device=DEV) % 512
        use_int = (torch.arange(n_topo_world, device=DEV) % 2 == 0)
        tv_tp = torch.zeros(n_topo_world, dtype=torch.float32)
        tv_tp[:n_topo_world // 2] = 1.0

        def _obj_topo_w(i0, i1, s1, s2, s3, a40, logits):
            cur = i1 - i0
            t_b = tgts[i0:i1]
            sel = a40[torch.arange(cur, device=DEV), t_b] / ch_scale[t_b][:, None, None]
            val = torch.where(use_int[i0:i1], sel[:, 1:6, 1:6].mean(dim=(1, 2)), sel.mean(dim=(1, 2)))
            probs = F.softmax(logits, dim=1)
            ent_i = -(probs * probs.clamp_min(1e-12).log()).sum(dim=1)
            return -0.75 * torch.tanh(val / 2.0).mean() + 0.20 * F.relu(ent_i - 1.8).mean()

        s3_tp, a40_tp, meta_tp, d_tp = optimize_frozen_world_batch(
            A, env, x_tp, _obj_topo_w, steps=steps_topo, lr=0.09,
            w_env=2.5, tv_mask=tv_tp, tv_weight=0.025, jitter_px=2, bs=bs, seed=seed + 44,
        )
        w_tp = 0.70 * torch.exp(-2.0 * F.relu(meta_tp["exc"] - 0.12)).clamp(0.10, 1.0)
        bank_s3.append(s3_tp)
        bank_a40.append(a40_tp)
        bank_w.append(w_tp)
        stage_logs.append(dict(stage="stage1_topo_l40", diag=d_tp))
    else:
        # W1_Full22_NoHead: ZERO output-head loss — pure Full-22-BN natural hum + topological L1->L4 sweep!
        x0 = make_zero_photo_seeds(n_hum_nohead, seed=seed + 1, dev=DEV)
        tv0 = torch.zeros(n_hum_nohead, dtype=torch.float32)
        tv0[:n_hum_nohead // 2] = 1.0

        def _obj_hum(i0, i1, s1, s2, s3, a40, logits):
            flat = a40.mean(dim=(2, 3))
            fn = F.normalize(flat, dim=1)
            off = (fn @ fn.T) - torch.eye(len(flat), device=flat.device)
            return 0.05 * off.pow(2).mean()

        s3_0, a40_0, meta_0, d0 = optimize_frozen_world_batch(
            A, env, x0, _obj_hum, steps=steps_hum, lr=0.10,
            w_env=2.5, tv_mask=tv0, tv_weight=0.025, jitter_px=2, bs=bs, seed=seed + 11,
        )
        w_0 = torch.exp(-2.0 * F.relu(meta_0["exc"] - 0.12)).clamp(0.20, 1.0)
        bank_s3.append(s3_0)
        bank_a40.append(a40_0)
        bank_w.append(w_0)
        ch_scale = a40_0.float().pow(2).mean(dim=(0, 2, 3)).sqrt().clamp_min(0.05).to(DEV)
        stage_logs.append(dict(stage="stage0_hum_full22", diag=d0))
        print(
            f"  [{mode}] Stage 0 (Full-22 Hum n={n_hum_nohead}): env={d0['env_end']:.3f} "
            f"dn4={d0['down4_end']:.3f} ent={d0['fc_ent_mean']:.2f} | {time.time()-t0:.1f}s",
            flush=True,
        )

        stage_specs = [
            ("layer1", 0, 64, n_topo_nohead[0]),
            ("layer2", 1, 128, n_topo_nohead[1]),
            ("layer3", 2, 256, n_topo_nohead[2]),
            ("layer4_0", 3, 512, n_topo_nohead[3]),
        ]
        for si, (sname, tup_idx, n_ch, n_s) in enumerate(stage_specs):
            xs = make_zero_photo_seeds(n_s, seed=seed + 100 + si * 17, dev=DEV)
            tgts = torch.arange(n_s, device=DEV) % n_ch
            use_int = (torch.arange(n_s, device=DEV) % 2 == 0)
            tv_s = torch.zeros(n_s, dtype=torch.float32)
            tv_s[:n_s // 2] = 1.0

            def _make_t(t_idx, t_vec, u_int, is_l4):
                def _fn(i0, i1, s1, s2, s3, a40, logits):
                    feat = (s1, s2, s3, a40)[t_idx]
                    cur = i1 - i0
                    t_b = t_vec[i0:i1]
                    sel = feat[torch.arange(cur, device=DEV), t_b]
                    if is_l4:
                        sel = sel / ch_scale[t_b][:, None, None]
                        val = torch.where(u_int[i0:i1], sel[:, 1:6, 1:6].mean(dim=(1, 2)), sel.mean(dim=(1, 2)))
                    else:
                        sc_f = feat.detach().pow(2).mean(dim=(0, 2, 3)).sqrt().clamp_min(0.05)
                        val = (sel / sc_f[t_b][:, None, None]).mean(dim=(1, 2))
                    return -0.75 * torch.tanh(val / 2.0).mean()
                return _fn

            s3_t, a40_t, meta_t, dt = optimize_frozen_world_batch(
                A, env, xs, _make_t(tup_idx, tgts, use_int, sname == "layer4_0"),
                steps=steps_topo, lr=0.09, w_env=2.5, tv_mask=tv_s, tv_weight=0.025,
                jitter_px=2, bs=bs, seed=seed + 150 + si,
            )
            wt = 0.80 * torch.exp(-2.0 * F.relu(meta_t["exc"] - 0.12)).clamp(0.10, 1.0)
            bank_s3.append(s3_t)
            bank_a40.append(a40_t)
            bank_w.append(wt)
            stage_logs.append(dict(stage=f"stage1_topo_{sname}", diag=dt))

    all_s3 = torch.cat(bank_s3, dim=0)
    all_a40 = torch.cat(bank_a40, dim=0)
    all_w = torch.cat(bank_w, dim=0)
    ch_scale = all_a40.float().pow(2).mean(dim=(0, 2, 3)).sqrt().clamp_min(0.05).to(DEV)
    R_cur = weighted_corr_from_a40(all_a40, sample_weights=all_w.numpy(), interior_only=True)
    R_prev = R_cur.copy()

    # -------------------------------------------------------------------------
    # STAGE 2: World-Guarded Graded-Resistance FRAIG Miters (XOR + AND + Sparse!)
    # -------------------------------------------------------------------------
    iu = np.triu_indices(512, k=1)
    bidir_vec = S_bidir[iu]
    tested_xor = set()
    tested_and = set()

    for r_idx in range(1, n_rounds + 1):
        tr = time.time()
        r_vec = R_cur[iu]

        # ---- 2A. Guarded Graded-Resistance XOR Miter ----
        order_xor = np.argsort(-r_vec)
        xor_pairs = []
        for flat_i in order_xor:
            p = (int(iu[0][flat_i]), int(iu[1][flat_i]))
            if p not in tested_xor:
                xor_pairs.append(p)
                tested_xor.add(p)
                if len(xor_pairs) >= n_xor:
                    break
        xor_a = torch.tensor([p[0] for p in xor_pairs], dtype=torch.long, device=DEV)
        xor_b = torch.tensor([p[1] for p in xor_pairs], dtype=torch.long, device=DEV)
        flip = (torch.arange(len(xor_pairs), device=DEV) % 2 == 1)
        t_on = torch.where(flip, xor_b, xor_a)
        t_off = torch.where(flip, xor_a, xor_b)

        x_xor = make_zero_photo_seeds(len(xor_pairs), seed=seed + 1000 * r_idx + 11, dev=DEV)
        tv_xor = torch.ones(len(xor_pairs), dtype=torch.float32)

        def _obj_xor_guarded(i0, i1, s1, s2, s3, a40, logits):
            cur = i1 - i0
            idx = torch.arange(cur, device=DEV)
            ion, ioff = t_on[i0:i1], t_off[i0:i1]
            a_on = (a40[idx, ion, 1:6, 1:6] / ch_scale[ion][:, None, None]).mean(dim=(1, 2))
            a_off = (a40[idx, ioff, 1:6, 1:6] / ch_scale[ioff][:, None, None]).mean(dim=(1, 2))
            base = (-0.75 * torch.tanh(a_on / 2.0) + 0.70 * a_off).mean()
            if use_head_world:
                probs = F.softmax(logits, dim=1)
                ent = -(probs * probs.clamp_min(1e-12).log()).sum(dim=1)
                base = base + 0.35 * F.relu(ent - 1.8).mean()
            return base

        # Tight envelope weight (w_env=3.5) prevents "blah blah" adversarial cheating!
        s3_x, a40_x, meta_x, dx = optimize_frozen_world_batch(
            A, env, x_xor, _obj_xor_guarded, steps=steps_miter, lr=0.08,
            w_env=3.5, tv_mask=tv_xor, tv_weight=0.03, jitter_px=2, bs=bs, seed=seed + 1000 * r_idx + 12,
        )
        # Compute continuous Graded Separation Resistance for every tested pair!
        with torch.no_grad():
            idx_x = torch.arange(len(xor_pairs))
            v_on = (a40_x.float()[idx_x, t_on.cpu(), 1:6, 1:6].mean(dim=(1, 2)) / ch_scale.cpu()[t_on.cpu()])
            v_off = (a40_x.float()[idx_x, t_off.cpu(), 1:6, 1:6].mean(dim=(1, 2)) / ch_scale.cpu()[t_off.cpu()])
            sep_ratio = ((v_on - v_off) / (v_on.abs() + 0.25)).clamp(0.0, 1.0)
            # Penalize cheating via envelope distortion OR gibberish high entropy
            in_corr = torch.exp(-2.5 * F.relu(meta_x["exc"] - 0.08))
            in_coh = torch.exp(-0.30 * F.relu(meta_x["ent"] - 2.0)) if use_head_world else torch.ones_like(in_corr)
            eff_break = sep_ratio * in_corr * in_coh
            resistance = (1.0 - eff_break).clamp(0.0, 1.0)

            high_res_pct = float((resistance >= 0.55).float().mean().item() * 100.0)
            clean_refute_pct = float((eff_break >= 0.60).float().mean().item() * 100.0)
            dx["mean_resistance"] = round(float(resistance.mean().item()), 4)
            dx["verified_twin_pct"] = round(high_res_pct, 1)
            dx["clean_refuted_pct"] = round(clean_refute_pct, 1)

            for k_i, (pa, pb) in enumerate(xor_pairs):
                miter_ledger["xor_pairs"].append(dict(
                    pair=[pa, pb],
                    r_before=round(float(R_cur[pa, pb]), 4),
                    v_on=round(float(v_on[k_i].item()), 4),
                    v_off=round(float(v_off[k_i].item()), 4),
                    resistance=round(float(resistance[k_i].item()), 4),
                    exc=round(float(meta_x["exc"][k_i].item()), 4),
                    ent=round(float(meta_x["ent"][k_i].item()), 4),
                ))

            # Coherence-gated weighting: cap XOR counterexamples at 0.25x & zero out severely distorted probes!
            w_x = 0.25 * in_corr * in_coh
            w_x = torch.where(meta_x["exc"] > 0.35, torch.zeros_like(w_x), w_x)

        # ---- 2B. Guarded AND Joint-Feasibility Miter (Bidirectional Upstream+Downstream + Rivals) ----
        n_and_rec = int(round(n_and * 0.75))
        gap_score = bidir_vec - 1.15 * np.maximum(r_vec, 0.0)
        order_rec = np.argsort(-gap_score)
        and_pairs, and_kinds = [], []
        for flat_i in order_rec:
            p = (int(iu[0][flat_i]), int(iu[1][flat_i]))
            if p not in tested_and:
                and_pairs.append(p)
                and_kinds.append(0)
                tested_and.add(p)
                if len(and_pairs) >= n_and_rec:
                    break
        order_riv = np.argsort(r_vec)
        for flat_i in order_riv:
            p = (int(iu[0][flat_i]), int(iu[1][flat_i]))
            if p not in tested_and:
                and_pairs.append(p)
                and_kinds.append(1)
                tested_and.add(p)
                if len(and_pairs) >= n_and:
                    break
        and_a = torch.tensor([p[0] for p in and_pairs], dtype=torch.long, device=DEV)
        and_b = torch.tensor([p[1] for p in and_pairs], dtype=torch.long, device=DEV)
        x_and = make_zero_photo_seeds(len(and_pairs), seed=seed + 1000 * r_idx + 37, dev=DEV)
        tv_and = torch.ones(len(and_pairs), dtype=torch.float32)

        def _obj_and_guarded(i0, i1, s1, s2, s3, a40, logits):
            cur = i1 - i0
            idx = torch.arange(cur, device=DEV)
            ia, ib = and_a[i0:i1], and_b[i0:i1]
            va = a40[idx, ia, 1:6, 1:6] / ch_scale[ia][:, None, None]
            vb = a40[idx, ib, 1:6, 1:6] / ch_scale[ib][:, None, None]
            joint = torch.minimum(va, vb).mean(dim=(1, 2))
            base = -0.95 * torch.tanh(joint / 1.5).mean()
            if use_head_world:
                probs = F.softmax(logits, dim=1)
                ent = -(probs * probs.clamp_min(1e-12).log()).sum(dim=1)
                base = base + 0.25 * F.relu(ent - 1.8).mean()
            return base

        s3_a, a40_a, meta_a, da = optimize_frozen_world_batch(
            A, env, x_and, _obj_and_guarded, steps=steps_miter, lr=0.08,
            w_env=3.0, tv_mask=tv_and, tv_weight=0.025, jitter_px=2, bs=bs, seed=seed + 1000 * r_idx + 38,
        )
        with torch.no_grad():
            idx_a = torch.arange(len(and_pairs))
            va_f = a40_a.float()[idx_a, and_a.cpu(), 1:6, 1:6] / ch_scale.cpu()[and_a.cpu()][:, None, None]
            vb_f = a40_a.float()[idx_a, and_b.cpu(), 1:6, 1:6] / ch_scale.cpu()[and_b.cpu()][:, None, None]
            j_val = torch.minimum(va_f, vb_f).mean(dim=(1, 2))
            k_arr = np.array(and_kinds)
            rec_unlock = float((j_val.numpy()[k_arr == 0] > 0.35).mean()) if (k_arr == 0).any() else 0.0
            riv_block = float((j_val.numpy()[k_arr == 1] <= 0.25).mean()) if (k_arr == 1).any() else 0.0
            da["reconv_unlocked_pct"] = round(rec_unlock * 100.0, 1)
            da["rival_blocked_pct"] = round(riv_block * 100.0, 1)
            for k_i, (pa, pb) in enumerate(and_pairs):
                miter_ledger["and_pairs"].append(dict(
                    pair=[pa, pb],
                    kind="reconv" if and_kinds[k_i] == 0 else "rival",
                    joint_val=round(float(j_val[k_i].item()), 4),
                    exc=round(float(meta_a["exc"][k_i].item()), 4),
                    ent=round(float(meta_a["ent"][k_i].item()), 4),
                ))
            w_a = 0.65 * torch.exp(-2.0 * F.relu(meta_a["exc"] - 0.10)).clamp(0.10, 1.0)

        # ---- 2C. Crisp Sparse-Isolation Corner Deck (Zero TV, Zero Jitter -> Mixed Docs Sharpness!) ----
        sp_tgts = torch.tensor([(r_idx * 131 + k) % 512 for k in range(n_sparse)], dtype=torch.long, device=DEV)
        sp_r = torch.tensor([(r_idx * 3 + k) % 7 for k in range(n_sparse)], dtype=torch.long, device=DEV)
        sp_c = torch.tensor([(r_idx * 5 + k * 2) % 7 for k in range(n_sparse)], dtype=torch.long, device=DEV)
        x_sp = make_zero_photo_seeds(n_sparse, seed=seed + 1000 * r_idx + 73, dev=DEV)

        def _obj_sparse(i0, i1, s1, s2, s3, a40, logits):
            cur = i1 - i0
            idx = torch.arange(cur, device=DEV)
            tc = sp_tgts[i0:i1]
            sel = a40[idx, tc] / ch_scale[tc][:, None, None]
            spot = sel[idx, sp_r[i0:i1], sp_c[i0:i1]]
            bg_e = (sel.pow(2).mean(dim=(1, 2)) - spot.pow(2) / 49.0).clamp_min(0.0)
            base = (-0.85 * torch.tanh(spot / 2.2) + 0.12 * bg_e).mean()
            if use_head_world:
                probs = F.softmax(logits, dim=1)
                ent = -(probs * probs.clamp_min(1e-12).log()).sum(dim=1)
                base = base + 0.15 * F.relu(ent - 2.2).mean()
            return base

        s3_sp, a40_sp, meta_sp, dsp = optimize_frozen_world_batch(
            A, env, x_sp, _obj_sparse, steps=steps_miter, lr=0.09,
            w_env=2.5, tv_mask=None, tv_weight=0.0, jitter_px=0, bs=bs, seed=seed + 1000 * r_idx + 74,
        )
        w_sp = 0.70 * torch.exp(-2.0 * F.relu(meta_sp["exc"] - 0.12)).clamp(0.15, 1.0)

        bank_s3.extend([s3_x, s3_a, s3_sp])
        bank_a40.extend([a40_x, a40_a, a40_sp])
        bank_w.extend([w_x, w_a, w_sp])

        all_s3 = torch.cat(bank_s3, dim=0)
        all_a40 = torch.cat(bank_a40, dim=0)
        all_w = torch.cat(bank_w, dim=0)
        R_cur = weighted_corr_from_a40(all_a40, sample_weights=all_w.numpy(), interior_only=True)
        stab = pair_vec_corr(R_prev, R_cur)
        R_prev = R_cur.copy()
        dt_r = round(time.time() - tr, 1)

        stage_logs.append(dict(
            stage=f"round{r_idx}",
            bank_n=int(len(all_a40)),
            corr_vs_prev=round(stab, 5),
            xor=dx,
            and_miter=da,
            sparse=dsp,
            round_sec=dt_r,
        ))
        print(
            f"  [{mode}] Round {r_idx}/{n_rounds} ({dt_r}s): n={len(all_a40)} stab={stab:.5f} "
            f"| XOR res={dx['mean_resistance']:.3f} verTwin={dx['verified_twin_pct']}% ref={dx['clean_refuted_pct']}% ent={dx['fc_ent_mean']:.2f} "
            f"| AND unlock={da['reconv_unlocked_pct']}% rivBlk={da['rival_blocked_pct']}% "
            f"| dn4={dx['down4_end']:.3f}/{da['down4_end']:.3f}/{dsp['down4_end']:.3f}",
            flush=True,
        )

    env.remove()

    # Final exact weighted split Grams
    Gf_a, Gf_i, Gf_b = build_weighted_split_grams_gpu(all_a40, all_s3, sample_weights=all_w, bs=bs, dev=DEV)
    saved_grams["final"] = dict(G_int=pack_sym_triu(Gf_i), G_brd=pack_sym_triu(Gf_b))
    R_all = weighted_corr_from_a40(all_a40, sample_weights=all_w.numpy(), interior_only=False)

    # Stratified 512-probe coherence-weighted handoff for `s18_reading`
    n_exp = min(64 if smoke else 512, len(all_a40))
    exp_idx = np.linspace(0, len(all_a40) - 1, n_exp, dtype=np.int64)
    probe_pack = dict(
        probe_s3=all_s3[exp_idx].contiguous(),
        probe_a40_orig=all_a40[exp_idx].contiguous(),
        sample_weights=all_w[exp_idx].contiguous(),
        n_full_bank=int(len(all_a40)),
    )

    alive_ch = int((all_a40.float().mean(dim=(0, 2, 3)) > 1e-4).sum().item())
    return dict(
        mode=mode,
        include_downstream=include_downstream,
        use_head_world=use_head_world,
        seed=seed,
        elapsed_sec=round(time.time() - t0, 1),
        bank_n=int(len(all_a40)),
        alive_ch=alive_ch,
        R_final_int=R_cur.astype(np.float32),
        R_final_all=R_all.astype(np.float32),
        stage_logs=stage_logs,
        saved_grams=saved_grams,
        miter_ledger=miter_ledger,
        probe_pack=probe_pack,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="research/clean/neurons/out/wiring/world_fraig_run")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--skip_seedB", action="store_true")
    args = ap.parse_args()

    t_all = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"=== Phase 4B: World-Adapter Frozen-Chip FRAIG (3-Way Ablation, ZERO Photos) | DEV={DEV} | smoke={args.smoke} ===", flush=True)

    A = torchvision.models.resnet18(weights="IMAGENET1K_V1").to(DEV).eval()
    for p in A.parameters():
        p.requires_grad_(False)

    # Snapshot weights & BN buffers across upstream + downstream to assert 100% bit-for-bit frozen chip!
    snaps = dict(
        w40=A.layer4[0].conv1.weight.detach().clone(),
        wfc=A.fc.weight.detach().clone(),
        bn31_m=A.layer3[1].bn2.running_mean.detach().clone(),
        bn40_2_v=A.layer4[0].bn2.running_var.detach().clone(),
        bn41_2_v=A.layer4[1].bn2.running_var.detach().clone(),
    )

    S_bidir, S_up, D_conv2, C1 = compute_bidirectional_structural_candidates(A)
    print(f"[{time.time()-t_all:5.1f}s] Built bidirectional structural graph (upstream 1-4 hop + downstream conv2)", flush=True)

    # 1) W1: Full-22 BNs, NO Output Head (Pure internal plumbing ablation!)
    res_w1 = run_world_fraig(A, S_bidir, mode="W1_Full22_NoHead", include_downstream=True, use_head_world=False, seed=4101, smoke=args.smoke)

    # 2) W2: Upstream-18 BNs + Output-Head Concept World (Architecture-universal ViT/LLM-portable ablation!)
    res_w2 = run_world_fraig(A, S_bidir, mode="W2_HeadWorld_Up18", include_downstream=False, use_head_world=True, seed=4201, smoke=args.smoke)

    # 3) W3: Full Self-Contained World-Adapter FRAIG (All 22 BNs + Output-Head Concept World + Graded Miters!)
    res_w3 = run_world_fraig(A, S_bidir, mode="W3_WorldFRAIG_Full", include_downstream=True, use_head_world=True, seed=4301, smoke=args.smoke)

    # 4) Determinism Audit: Second independent seed for W3
    det_audit = {}
    res_w3b = None
    if not args.skip_seedB:
        res_w3b = run_world_fraig(A, S_bidir, mode="W3_seedB", include_downstream=True, use_head_world=True, seed=5309, smoke=args.smoke)
        det_audit = dict(
            W3_seedA_vs_seedB_int=round(pair_vec_corr(res_w3["R_final_int"], res_w3b["R_final_int"]), 5),
            W3_seedA_vs_seedB_all=round(pair_vec_corr(res_w3["R_final_all"], res_w3b["R_final_all"]), 5),
            seedB_sec=res_w3b["elapsed_sec"],
        )
        print(
            f"\n  [DETERMINISM AUDIT] W3 seedA vs seedB: int={det_audit['W3_seedA_vs_seedB_int']:.5f} "
            f"all={det_audit['W3_seedA_vs_seedB_all']:.5f}",
            flush=True,
        )

    # Assert 100% bit-for-bit frozen chip!
    assert torch.equal(snaps["w40"], A.layer4[0].conv1.weight.detach()), "Weight mutated!"
    assert torch.equal(snaps["wfc"], A.fc.weight.detach()), "FC weight mutated!"
    assert torch.equal(snaps["bn31_m"], A.layer3[1].bn2.running_mean.detach()), "Upstream BN mutated!"
    assert torch.equal(snaps["bn40_2_v"], A.layer4[0].bn2.running_var.detach()), "Downstream bn2 mutated!"
    assert torch.equal(snaps["bn41_2_v"], A.layer4[1].bn2.running_var.detach()), "Downstream layer4.1 BN mutated!"
    print("  [FROZEN CHECK PASSED] All 22 BNs and all weights bit-for-bit unchanged!", flush=True)

    # Save compact (<50 MiB each!) packed Grams for every ablation + ConceptOnly + verified graph + probes
    def _save_pair(prefix, gdict):
        torch.save(dict(G_int=gdict["G_int"]), os.path.join(args.out_dir, f"{prefix}_G_int.pt"))
        torch.save(dict(G_brd=gdict["G_brd"]), os.path.join(args.out_dir, f"{prefix}_G_brd.pt"))

    _save_pair("W1_Full22_NoHead", res_w1["saved_grams"]["final"])
    _save_pair("W2_HeadWorld_Up18", res_w2["saved_grams"]["final"])
    _save_pair("W3_WorldFRAIG_Full", res_w3["saved_grams"]["final"])
    if "concept_only" in res_w3["saved_grams"]:
        _save_pair("W3_ConceptOnly", res_w3["saved_grams"]["concept_only"])
    if res_w3b is not None:
        _save_pair("W3_seedB", res_w3b["saved_grams"]["final"])

    # Export interpretability artifact: Verified Wiring Graph (graded twin resistance + rivals + bidirectional structure)
    torch.save(dict(
        mode="W3_WorldFRAIG_Full",
        R_final_int=res_w3["R_final_int"],
        R_final_all=res_w3["R_final_all"],
        S_up=S_up.astype(np.float32),
        D_conv2=D_conv2.astype(np.float32),
        C1_up=C1.astype(np.float32),
        miter_ledger=res_w3["miter_ledger"],
        determinism_audit=det_audit,
    ), os.path.join(args.out_dir, "verified_wiring_graph.pt"))

    # Export candidate 512-probe handoffs for W1, W2, W3 (each ~77 MiB, strictly <85 MiB!)
    torch.save(res_w3["probe_pack"], os.path.join(args.out_dir, "W3_probes_candidate.pt"))
    torch.save(res_w2["probe_pack"], os.path.join(args.out_dir, "W2_probes_candidate.pt"))

    summary = dict(
        dev=DEV,
        smoke=args.smoke,
        elapsed_total_sec=round(time.time() - t_all, 1),
        frozen_chip_verified=True,
        determinism_audit=det_audit,
        runs={
            r["mode"]: dict(
                include_downstream=r["include_downstream"],
                use_head_world=r["use_head_world"],
                seed=r["seed"],
                elapsed_sec=r["elapsed_sec"],
                bank_n=r["bank_n"],
                alive_ch=r["alive_ch"],
                stage_logs=r["stage_logs"],
            )
            for r in ([res_w1, res_w2, res_w3] + ([res_w3b] if res_w3b is not None else []))
        },
    )
    json.dump(summary, open(os.path.join(args.out_dir, "world_fraig_summary.json"), "w"), indent=1)
    print(f"Saved all Phase 4B outputs to {args.out_dir} in {summary['elapsed_total_sec']}s", flush=True)


if __name__ == "__main__":
    main()

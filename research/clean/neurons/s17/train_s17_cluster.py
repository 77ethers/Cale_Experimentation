"""Session 17: Un-Crippled 3-Bar Cut Ladder + Curvature-Scaled vs. Standard Optimizer Showdown + 4-Suite Eval.

Runs on BOTH Mac (`--smoke`, ~30s CPU sanity gate) AND remote GPUs (H100 / A100 / A40).

Three non-circular bars per cut (exact deleted mask D strictly zeroed after every step):
  - Bar A (Write-Only, 0.00% kept drift): conv2[:, K] + downsample[0] + bn2
      * CF_only_from_NetS1   (freeze all Stage-1 wiring; tune ONLY |D| deleted-child priority weights)
      * FreeW_from_NetS1     (Tuned AdamW vs L-BFGS strong-Wolfe vs Muon-style spectral updates)
      * FreeW_from_Z         (identical showdown from raw deleted Z)
  - Bar B (Completely Unconstrained Stage 4 + Head — NO drift lock, NO nested freezing):
      * FreeAllS4_from_NetS1, FreeAllS4_from_Z, FreeAllS4_from_RandLayer
      * Shared-batch --multi (teacher + frozen trunk run ONCE per batch!), AdamW vs Muon showdown
  - Bar C (Truly Whole-Network Unconstrained — ALL 18 layers free, pixels to logits):
      * FreeWhole_from_NetS1, FreeWhole_from_Z, FreeWhole_from_RandLayer (on n11, n192, w50p_40, n384)

Optimality Protocol:
  1. Step-0 exact Mac-reference KL assertion across all 4 suites + verify_deleted_zero == 0.0.
  2. Curvature-scaled (L-BFGS strong-Wolfe + Muon Newton-Schulz spectral updates) vs. Tuned AdamW.
  3. 15% pilot LR screening + automatic interior-bracket extension if an edge LR wins.
  4. 4,000-step base + automatic 2x-step doubling check (8,000 steps) on key cuts (>1% held win -> keep).
  5. EMA shadow copy (0.995) scored alongside raw weights; zero-leakage selection strictly on held_1k.
  6. Final evaluation on 4 suites (ImageNet 1k, CIFAR-100 1k, Docs 285, Color-Shifted 1k) + clean train
     memorization check + kept-neuron job_test (self_corr & takeover_corr on ImageNet AND CIFAR-100).
"""
import argparse
import copy
import glob
import io
import json
import math
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from PIL import Image
from torchvision.ops import roi_align

torch.set_grad_enabled(True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
USE_BF16 = (DEV == "cuda") and bool(torch.cuda.is_bf16_supported())
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


# =============================================================================
# Core Helpers: Masks, Model Builders, Augmentation, Exact Evaluation & Job Test
# =============================================================================
def kl_rows(z_ref, z):
    lr = F.log_softmax(z_ref.float(), dim=1)
    ls = F.log_softmax(z.float(), dim=1)
    return (lr.exp() * (lr - ls)).sum(dim=1)


def bn_affine(bn):
    sc = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    sh = bn.bias - bn.running_mean * sc
    return sc, sh


def apply_deleted_mask_(m, D_t):
    """Strictly enforce zero weights on deleted layer4.0 inner channels D."""
    if len(D_t) == 0:
        return
    b0 = m.layer4[0]
    with torch.no_grad():
        b0.conv1.weight[D_t] = 0.0
        b0.bn1.weight[D_t] = 0.0
        b0.bn1.bias[D_t] = 0.0
        b0.conv2.weight[:, D_t] = 0.0


def verify_deleted_zero(m, D):
    if len(D) == 0:
        return 0.0
    b0 = m.layer4[0]
    idx = torch.as_tensor(D, dtype=torch.long, device=b0.conv1.weight.device)
    vals = [
        float(b0.conv1.weight[idx].abs().max()),
        float(b0.bn1.weight[idx].abs().max()),
        float(b0.bn1.bias[idx].abs().max()),
        float(b0.conv2.weight[:, idx].abs().max()),
    ]
    return max(vals)


def make_Z(A, D):
    m = copy.deepcopy(A).to(DEV).eval()
    apply_deleted_mask_(m, torch.as_tensor(D, dtype=torch.long, device=DEV))
    return m


def make_NetS1(A, cut_pack):
    m = make_Z(A, cut_pack["D"])
    K_t = torch.as_tensor(cut_pack["K"], dtype=torch.long, device=DEV)
    b0 = m.layer4[0]
    sd, _ = bn_affine(b0.downsample[1])
    with torch.no_grad():
        b0.conv2.weight[:, K_t] += cut_pack["dW2_K"].to(DEV, dtype=b0.conv2.weight.dtype)
        dskip = cut_pack["dSKIP"].to(DEV, dtype=b0.downsample[0].weight.dtype)
        b0.downsample[0].weight[:, :, 0, 0] += dskip.T / sd[:, None]
        b0.bn2.bias += cut_pack["d_bn2_bias"].to(DEV, dtype=b0.bn2.bias.dtype)
    apply_deleted_mask_(m, torch.as_tensor(cut_pack["D"], dtype=torch.long, device=DEV))
    return m


def make_RandLayer(A, D, K, seed=1777):
    """Blank-slate surviving layer4.0 (Kaiming conv1/conv2/downsample, unit bn1/bn2) with D strictly zeroed."""
    m = make_Z(A, D)
    b0 = m.layer4[0]
    g = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        w1 = torch.empty_like(b0.conv1.weight.cpu())
        nn.init.kaiming_normal_(w1, mode="fan_out", nonlinearity="relu", generator=g)
        b0.conv1.weight.copy_(w1.to(DEV))
        b0.bn1.weight.fill_(1.0)
        b0.bn1.bias.zero_()
        b0.bn1.running_mean.zero_()
        b0.bn1.running_var.fill_(1.0)

        w2 = torch.empty_like(b0.conv2.weight.cpu())
        nn.init.kaiming_normal_(w2, mode="fan_out", nonlinearity="relu", generator=g)
        b0.conv2.weight.copy_(w2.to(DEV))
        b0.bn2.weight.fill_(1.0)
        b0.bn2.bias.zero_()
        b0.bn2.running_mean.zero_()
        b0.bn2.running_var.fill_(1.0)

        wd = torch.empty_like(b0.downsample[0].weight.cpu())
        nn.init.kaiming_normal_(wd, mode="fan_out", nonlinearity="relu", generator=g)
        b0.downsample[0].weight.copy_(wd.to(DEV))
        b0.downsample[1].weight.fill_(1.0)
        b0.downsample[1].bias.zero_()
        b0.downsample[1].running_mean.zero_()
        b0.downsample[1].running_var.fill_(1.0)
    apply_deleted_mask_(m, torch.as_tensor(D, dtype=torch.long, device=DEV))
    return m


def apply_color_shift(x_u8_nchw):
    x = x_u8_nchw[:, [1, 2, 0], :, :].float() / 255.0
    x = x.clamp(1e-6, 1.0).pow(0.65)
    return (x - MEAN) / STD


def cifar_u8_to_norm224(x_u8_nhwc):
    x = torch.from_numpy(np.ascontiguousarray(x_u8_nhwc)).permute(0, 3, 1, 2).float() / 255.0
    x = F.interpolate(x, size=(224, 224), mode="bicubic", align_corners=False, antialias=True).clamp(0.0, 1.0)
    return (x - MEAN) / STD


def decode_doc_jpegs(jpegs):
    ts = []
    for jb in jpegs:
        im = Image.open(io.BytesIO(jb)).convert("RGB")
        ts.append(torch.from_numpy(np.asarray(im, dtype=np.uint8).copy()).permute(2, 0, 1))
    x_u8 = torch.stack(ts, dim=0)
    return (x_u8.float() / 255.0 - MEAN) / STD


def crop256(raw):
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    w, h = img.size
    s = 256 / min(w, h)
    if s != 1:
        img = img.resize((max(256, round(w * s)), max(256, round(h * s))), Image.BILINEAR)
        w, h = img.size
    l, t = (w - 256) // 2, (h - 256) // 2
    return np.asarray(img.crop((l, t, l + 256, t + 256))).copy()


def _decode_extra_file(args):
    path, every = args
    z = np.load(path)
    off, data = z["off"], z["data"]
    idx = range(0, len(off) - 1, every)
    return np.stack([crop256(data[off[i]:off[i + 1]].tobytes()) for i in idx])


def load_train_pool(ph, train_rows, extra_dir=None, smoke=False):
    """Load training uint8 (N, 3, 256, 256) pool; keeps in VRAM if >=70GB else pinned CPU."""
    if smoke:
        sub = train_rows[::max(1, len(train_rows) // 512)][:512]
        raw = torch.from_numpy(ph.raw(sub).copy()).permute(0, 3, 1, 2).float()
        up = F.interpolate(raw, size=256, mode="bilinear", align_corners=False, antialias=True)
        return up.round().clamp(0, 255).to(torch.uint8)

    use_gpu_pool = False
    if DEV == "cuda":
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        use_gpu_pool = vram_gb >= 68.0
    pool_dev = DEV if use_gpu_pool else "cpu"

    # Prefer the 142,907 extra ImageNet-train photos if available on cluster
    if extra_dir and os.path.isdir(extra_dir):
        files = sorted(glob.glob(os.path.join(extra_dir, "extra_*.npz")))
        if len(files) > 0:
            n_tot = sum(len(np.load(f)["off"]) - 1 for f in files)
            print(f"Decoding {n_tot} extra ImageNet-train photos from {len(files)} shards -> {pool_dev}...", flush=True)
            t0 = time.time()
            X = torch.empty((n_tot, 3, 256, 256), dtype=torch.uint8, device=pool_dev)
            a = 0
            with Pool(min(16, os.cpu_count() or 1)) as pool:
                for chunk in pool.imap(_decode_extra_file, [(f, 1) for f in files]):
                    X[a:a + len(chunk)] = torch.from_numpy(chunk).permute(0, 3, 1, 2).to(pool_dev)
                    a += len(chunk)
            assert a == n_tot
            print(f"  Decoded {n_tot} photos in {time.time()-t0:.1f}s ({X.element_size()*X.nelement()/1e9:.1f} GB on {pool_dev})", flush=True)
            return X

    # Fallback: all 28,000 reading-train photos upsampled cleanly to 256
    print(f"Loading {len(train_rows)} reading-train photos -> {pool_dev}...", flush=True)
    X = torch.empty((len(train_rows), 3, 256, 256), dtype=torch.uint8, device=pool_dev)
    for i in range(0, len(train_rows), 1000):
        part = train_rows[i:i + 1000]
        raw = torch.from_numpy(ph.raw(part).copy()).permute(0, 3, 1, 2).float()
        up = F.interpolate(raw, size=256, mode="bilinear", align_corners=False, antialias=True)
        X[i:i + len(part)] = up.round().clamp(0, 255).to(torch.uint8).to(pool_dev)
    return X


def sample_aug_batch(X_pool, bs, g, mix=0.25):
    """Fast GPU RandomResizedCrop + HFlip + optional light mixup (matches train18c.batch)."""
    idx = torch.randint(0, len(X_pool), (bs,), generator=g)
    img = X_pool[idx.to(X_pool.device)].to(DEV, non_blocking=True).float() / 255.0
    area = torch.empty(bs).uniform_(0.35, 1.0, generator=g) * (256 * 256)
    logr = torch.empty(bs).uniform_(math.log(3 / 4), math.log(4 / 3), generator=g)
    w = (area * logr.exp()).sqrt().clamp(32, 256)
    h = (area / logr.exp()).sqrt().clamp(32, 256)
    x0 = torch.rand(bs, generator=g) * (256 - w)
    y0 = torch.rand(bs, generator=g) * (256 - h)
    boxes = torch.stack([torch.arange(bs).float(), x0, y0, x0 + w, y0 + h], 1).to(DEV)
    out = roi_align(img, boxes, output_size=224, spatial_scale=1.0, sampling_ratio=2, aligned=True)
    flip = (torch.rand(bs, generator=g) < 0.5).to(DEV)
    out = torch.where(flip.view(-1, 1, 1, 1), out.flip(3), out)
    if mix > 0 and torch.rand(1, generator=g).item() < mix:
        lam = torch.rand(bs, generator=g).to(DEV).view(-1, 1, 1, 1)
        out = lam * out + (1.0 - lam) * out[torch.randperm(bs, generator=g).to(DEV)]
    return (out - MEAN.to(DEV)) / STD.to(DEV)


@torch.no_grad()
def forward_trunk_s3(m, x):
    return m.layer3(m.layer2(m.layer1(m.maxpool(m.relu(m.bn1(m.conv1(x)))))))


@torch.no_grad()
def eval_logits_full(m, x_norm, bs=256):
    m.eval()
    zs = []
    for i in range(0, len(x_norm), bs):
        xb = x_norm[i:i + bs].to(DEV, non_blocking=True).float()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=USE_BF16):
            z = m(xb)
        zs.append(z.float().cpu())
    return torch.cat(zs)


@torch.no_grad()
def eval_logits_stage4(m, s3_t, bs=256):
    m.eval()
    zs = []
    for i in range(0, len(s3_t), bs):
        xb = s3_t[i:i + bs].to(DEV, non_blocking=True).float()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=USE_BF16):
            z = m.fc(torch.flatten(m.avgpool(m.layer4(xb)), 1))
        zs.append(z.float().cpu())
    return torch.cat(zs)


@torch.no_grad()
def compute_job_test(A, m, x_norm, D, K, bs=128):
    """Exact kept-neuron drift & job-takeover telemetry (from oc_ladder.py) on full forward pass."""
    A.eval()
    m.eval()
    K_t = torch.as_tensor(K, dtype=torch.long, device=DEV)
    D_t = torch.as_tensor(D, dtype=torch.long, device=DEV)
    acc = None
    drift_num = 0.0
    drift_den = 0.0
    for i in range(0, len(x_norm), bs):
        xb = x_norm[i:i + bs].to(DEV).float()
        s3a = forward_trunk_s3(A, xb)
        s3m = forward_trunk_s3(m, xb)
        fa = F.relu(A.layer4[0].bn1(A.layer4[0].conv1(s3a)))
        fm = F.relu(m.layer4[0].bn1(m.layer4[0].conv1(s3m)))
        P_ = fa[:, K_t].permute(0, 2, 3, 1).reshape(-1, len(K)).double()
        Q_ = fm[:, K_t].permute(0, 2, 3, 1).reshape(-1, len(K)).double()
        R_ = fa[:, D_t].permute(0, 2, 3, 1).reshape(-1, len(D)).double()
        drift_num += float((Q_ - P_).pow(2).sum())
        drift_den += float(P_.pow(2).sum())
        parts = dict(
            sP=P_.sum(0), sQ=Q_.sum(0), sR=R_.sum(0),
            PP=(P_ ** 2).sum(0), QQ=(Q_ ** 2).sum(0), RR=(R_ ** 2).sum(0),
            PQ=(P_ * Q_).sum(0), PR=P_.T @ R_, QR=Q_.T @ R_, N=P_.shape[0],
        )
        acc = parts if acc is None else {k: acc[k] + v for k, v in parts.items()}
    N = acc["N"]

    def sd(s, ss):
        return torch.sqrt((ss / N - (s / N) ** 2).clamp_min(1e-12))

    dP, dQ, dR = sd(acc["sP"], acc["PP"]), sd(acc["sQ"], acc["QQ"]), sd(acc["sR"], acc["RR"])
    self_c = ((acc["PQ"] / N - acc["sP"] * acc["sQ"] / N ** 2) / (dP * dQ)).cpu().numpy()
    cQR = ((acc["QR"] / N - torch.outer(acc["sQ"], acc["sR"]) / N ** 2) / torch.outer(dQ, dR)).cpu().numpy()
    cPR = ((acc["PR"] / N - torch.outer(acc["sP"], acc["sR"]) / N ** 2) / torch.outer(dP, dR)).cpu().numpy()
    take = cQR.max(1) - cPR.max(1)
    rel_l2_drift = float(math.sqrt(drift_num / max(drift_den, 1e-12)))
    return dict(
        kept_rel_l2_drift=round(rel_l2_drift, 5),
        self_corr_median=round(float(np.median(self_c)), 4),
        self_corr_p10=round(float(np.percentile(self_c, 10)), 4),
        self_corr_min=round(float(np.min(self_c)), 4),
        takeover_max=round(float(np.max(take)), 4),
        takeover_p95=round(float(np.percentile(take, 95)), 4),
        n_takeover_gt_01=int(np.sum(take > 0.10)),
        n_takeover_gt_02=int(np.sum(take > 0.20)),
        n_self_lt_09=int(np.sum(self_c < 0.90)),
    )


# =============================================================================
# Curvature-Scaled Optimizer: Muon-Style Spectral-Balanced Update (Newton-Schulz)
# =============================================================================
@torch.no_grad()
def newton_schulz_5(G, steps=5, eps=1e-7):
    """5-step Newton-Schulz orthogonalization (equalizes all singular/eigen-directions of 2D update)."""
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
    """Hybrid Muon (for >=2D weight matrices) + AdamW (for 1D BN/bias params).
    Equalizes step speed along steep vs. flat eigen-directions AND balances mismatched layer shapes.
    """
    def __init__(self, params, lr=1e-3, wd=1e-4, momentum=0.95, lr_1d_scale=0.3):
        self.mat_params = [p for p in params if p.ndim >= 2]
        self.vec_params = [p for p in params if p.ndim < 2]
        self.lr = lr
        self.wd = wd
        self.momentum = momentum
        self.lr_1d_scale = lr_1d_scale
        self.bufs = {id(p): torch.zeros_like(p) for p in self.mat_params}
        self.adam = torch.optim.AdamW(self.vec_params, lr=lr * lr_1d_scale, weight_decay=0.0) if self.vec_params else None
        self.param_groups = [dict(lr=lr)]

    def set_lr(self, lr):
        self.lr = lr
        self.param_groups[0]["lr"] = lr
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
            u = g.add(buf, alpha=self.momentum)  # Nesterov
            u2d = u.reshape(u.shape[0], -1)
            orth = newton_schulz_5(u2d, steps=5).reshape_as(p)
            # RMS-matched scaling across arbitrary (out, in) shapes
            scale = 0.2 * math.sqrt(max(1.0, u2d.shape[0] / max(u2d.shape[1], 1)))
            if self.wd > 0:
                p.mul_(1.0 - lr * self.wd)
            p.add_(orth, alpha=-lr * scale)
        if self.adam is not None:
            self.adam.step()


# =============================================================================
# Bar A: Write-Only Trainers (CF_only + FreeW: AdamW vs L-BFGS vs Muon)
# =============================================================================
def _apply_bn2_eval(x, w, b, rm, rv, eps):
    sc = w / torch.sqrt(rv + eps)
    return x * sc.view(1, -1, 1, 1) + (b - rm * sc).view(1, -1, 1, 1)


def _contract_bases_torch(bases_t, s_vec):
    """Exact differentiable contraction of per-child bases weighted by s_vec (|D|,) — matches cut_config.py."""
    W_scaled = (bases_t["W2_D_flat"].float() * s_vec[None, :, None]).reshape(512, bases_t["nD"] * 9)
    dW_K = (W_scaled @ bases_t["B_K_mat"].float().T).reshape(512, bases_t["nK"], 3, 3)
    dSKIP = (bases_t["B_X_mat"].float() @ W_scaled.T) * bases_t["s2_np"].float()[None, :]
    db = (s_vec[:, None] * bases_t["child_bias"].float()).sum(dim=0)
    return dW_K, dSKIP, db


@torch.no_grad()
def build_stage4_write_cache(A, X_pool, n_samples, K, bs=128, seed=1710):
    """Build GPU-resident frozen Stage-4 write cache (aK, c_base, skA, s3d, zA) for blazing Bar-A training."""
    A.eval()
    g = torch.Generator().manual_seed(seed)
    b0 = A.layer4[0]
    K_t = torch.as_tensor(K, dtype=torch.long, device=DEV)
    W2_K0 = b0.conv2.weight.detach()[:, K_t]

    aK_l, cb_l, sk_l, s3d_l, zA_l = [], [], [], [], []
    for i in range(0, n_samples, bs):
        cur = min(bs, n_samples - i)
        xb = sample_aug_batch(X_pool, cur, g, mix=0.0)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=USE_BF16):
            s3 = forward_trunk_s3(A, xb)
            a40 = F.relu(b0.bn1(b0.conv1(s3)))
            aK = a40[:, K_t]
            cb = F.conv2d(aK, W2_K0, padding=1)
            sk = b0.downsample(s3)
            zA = A.fc(torch.flatten(A.avgpool(A.layer4(s3)), 1))
        aK_l.append(aK.half().cpu())
        cb_l.append(cb.half().cpu())
        sk_l.append(sk.half().cpu())
        s3d_l.append(s3[:, :, ::2, ::2].half().cpu())
        zA_l.append(zA.float().cpu())
    return dict(
        aK=torch.cat(aK_l), c_base=torch.cat(cb_l), skA=torch.cat(sk_l),
        s3d=torch.cat(s3d_l), zA=torch.cat(zA_l),
    )


@torch.no_grad()
def precompute_write_cache_from_s3(A, s3_t, zA_t, K, bs=256):
    A.eval()
    b0 = A.layer4[0]
    K_t = torch.as_tensor(K, dtype=torch.long, device=DEV)
    W2_K0 = b0.conv2.weight.detach()[:, K_t]
    aK_l, cb_l, sk_l, s3d_l = [], [], [], []
    for i in range(0, len(s3_t), bs):
        s3 = s3_t[i:i + bs].to(DEV).float()
        a40 = F.relu(b0.bn1(b0.conv1(s3)))
        aK = a40[:, K_t]
        cb = F.conv2d(aK, W2_K0, padding=1)
        sk = b0.downsample(s3)
        aK_l.append(aK.half().cpu())
        cb_l.append(cb.half().cpu())
        sk_l.append(sk.half().cpu())
        s3d_l.append(s3[:, :, ::2, ::2].half().cpu())
    return dict(aK=torch.cat(aK_l), c_base=torch.cat(cb_l), skA=torch.cat(sk_l), s3d=torch.cat(s3d_l), zA=zA_t.float().cpu())


def fast_write_forward(b1, pool, fc, pre, idx, dW, dX, bnw, bnb, bn2_rm, bn2_rv, bn2_eps):
    aK = pre["aK"][idx].to(DEV, non_blocking=True).float()
    cb = pre["c_base"][idx].to(DEV, non_blocking=True).float()
    sk = pre["skA"][idx].to(DEV, non_blocking=True).float()
    s3d = pre["s3d"][idx].to(DEV, non_blocking=True).float()
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=USE_BF16):
        pre_bn2 = cb + F.conv2d(aK, dW, padding=1)
        r = _apply_bn2_eval(pre_bn2, bnw, bnb, bn2_rm, bn2_rv, bn2_eps)
        h1 = F.relu(r + sk + torch.einsum("bphw,po->bohw", s3d, dX))
        z = fc(torch.flatten(pool(b1(h1)), 1))
    return z.float()


@torch.no_grad()
def eval_write_pre(b1, pool, fc, pre, dW, dX, bnw, bnb, bn2_rm, bn2_rv, bn2_eps, bs=256):
    n = len(pre["zA"])
    zs = []
    for i in range(0, n, bs):
        sl = slice(i, min(i + bs, n))
        zs.append(fast_write_forward(b1, pool, fc, pre, sl, dW, dX, bnw, bnb, bn2_rm, bn2_rv, bn2_eps).cpu())
    z = torch.cat(zs)
    return float(kl_rows(pre["zA"], z).mean())


def write_pack_to_model(A, D, K, dW, dX, bnw, bnb):
    m = make_Z(A, D)
    b0 = m.layer4[0]
    K_t = torch.as_tensor(K, dtype=torch.long, device=DEV)
    sd, _ = bn_affine(b0.downsample[1])
    with torch.no_grad():
        b0.conv2.weight[:, K_t] += dW.to(DEV, dtype=b0.conv2.weight.dtype)
        b0.downsample[0].weight[:, :, 0, 0] += dX.to(DEV, dtype=b0.downsample[0].weight.dtype).T / sd[:, None]
        b0.bn2.weight.copy_(bnw.to(DEV, dtype=b0.bn2.weight.dtype))
        b0.bn2.bias.copy_(bnb.to(DEV, dtype=b0.bn2.bias.dtype))
    apply_deleted_mask_(m, torch.as_tensor(D, dtype=torch.long, device=DEV))
    return m


def run_barA_cf_only(A, cut_pack, pre_tr, pre_he, steps=1200, bs=128, smoke=False):
    """Bar A1: Freeze ALL NetS1 wiring; optimize ONLY |D| child-frequency priority weights (AdamW + L-BFGS)."""
    b0 = A.layer4[0]
    b1 = copy.deepcopy(A.layer4[1]).to(DEV).eval()
    pool = A.avgpool.to(DEV)
    fc = copy.deepcopy(A.fc).to(DEV).eval()
    for p in list(b1.parameters()) + list(fc.parameters()):
        p.requires_grad_(False)
    bn2_rm, bn2_rv, bn2_eps = b0.bn2.running_mean.to(DEV).float(), b0.bn2.running_var.to(DEV).float(), float(b0.bn2.eps)
    bn2_w0, bn2_b0 = b0.bn2.weight.detach().to(DEV).float(), b0.bn2.bias.detach().to(DEV).float()
    bases_t = {k: (v.to(DEV) if isinstance(v, torch.Tensor) else v) for k, v in cut_pack["bases"].items()}
    nD = len(cut_pack["D"])

    best = dict(held_kl=1e9, pack=None, opt_name="none", s_vec=None)

    def try_adam(lr, n_steps):
        p_s = torch.ones(nD, dtype=torch.float32, device=DEV, requires_grad=True)
        opt = torch.optim.AdamW([p_s], lr=lr, weight_decay=0.0)
        g = torch.Generator().manual_seed(1720)
        warm = max(5, n_steps // 20)
        b_he = 1e9
        b_s = p_s.detach().clone()
        ev_every = max(10, n_steps // 8)
        for st in range(1, n_steps + 1):
            f = (st / warm) if st <= warm else 0.5 * (1.0 + math.cos(math.pi * (st - warm) / max(1, n_steps - warm)))
            opt.param_groups[0]["lr"] = lr * max(f, 0.05)
            idx = torch.randint(0, len(pre_tr["zA"]), (bs,), generator=g)
            dW, dX, db = _contract_bases_torch(bases_t, p_s)
            zm = fast_write_forward(b1, pool, fc, pre_tr, idx, dW, dX, bn2_w0, bn2_b0 + db, bn2_rm, bn2_rv, bn2_eps)
            loss = kl_rows(pre_tr["zA"][idx].to(DEV), zm).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            if st % ev_every == 0 or st == n_steps:
                with torch.no_grad():
                    dW, dX, db = _contract_bases_torch(bases_t, p_s)
                    hk = eval_write_pre(b1, pool, fc, pre_he, dW, dX, bn2_w0, bn2_b0 + db, bn2_rm, bn2_rv, bn2_eps)
                    if hk < b_he:
                        b_he, b_s = hk, p_s.detach().clone()
        return b_he, b_s

    def try_lbfgs(rounds, block_n):
        p_s = torch.ones(nD, dtype=torch.float32, device=DEV, requires_grad=True)
        b_he = 1e9
        b_s = p_s.detach().clone()
        g = torch.Generator().manual_seed(1721)
        for rd in range(rounds):
            idx = torch.randint(0, len(pre_tr["zA"]), (min(block_n, len(pre_tr["zA"])),), generator=g)
            z_ref = pre_tr["zA"][idx].to(DEV)
            opt = torch.optim.LBFGS([p_s], lr=1.0, max_iter=10 if smoke else 15, history_size=20, line_search_fn="strong_wolfe")

            def closure():
                opt.zero_grad()
                dW, dX, db = _contract_bases_torch(bases_t, p_s)
                zm = fast_write_forward(b1, pool, fc, pre_tr, idx, dW, dX, bn2_w0, bn2_b0 + db, bn2_rm, bn2_rv, bn2_eps)
                loss = kl_rows(z_ref, zm).mean()
                loss.backward()
                return loss

            opt.step(closure)
            with torch.no_grad():
                dW, dX, db = _contract_bases_torch(bases_t, p_s)
                hk = eval_write_pre(b1, pool, fc, pre_he, dW, dX, bn2_w0, bn2_b0 + db, bn2_rm, bn2_rv, bn2_eps)
                if hk < b_he:
                    b_he, b_s = hk, p_s.detach().clone()
        return b_he, b_s

    lrs = (3e-2,) if smoke else (1e-2, 3e-2, 1e-1)
    opt_scores = {}
    for lr in lrs:
        hk, sv = try_adam(lr, 4 if smoke else steps)
        opt_scores[f"adamw_{lr:.0e}"] = round(hk, 6)
        if hk < best["held_kl"]:
            best.update(held_kl=hk, s_vec=sv, opt_name=f"adamw_{lr:.0e}")
    hk_lb, sv_lb = try_lbfgs(rounds=1 if smoke else 6, block_n=32 if smoke else 1024)
    opt_scores["lbfgs_strong_wolfe"] = round(hk_lb, 6)
    if hk_lb < best["held_kl"]:
        best.update(held_kl=hk_lb, s_vec=sv_lb, opt_name="lbfgs_strong_wolfe")

    with torch.no_grad():
        dW, dX, db = _contract_bases_torch(bases_t, best["s_vec"])
        m_best = write_pack_to_model(A, cut_pack["D"], cut_pack["K"], dW, dX, bn2_w0, bn2_b0 + db)
    s_np = best["s_vec"].cpu().numpy()
    info = dict(
        best_opt=best["opt_name"], held_kl=round(best["held_kl"], 6), opt_scores=opt_scores,
        s_median=round(float(np.median(s_np)), 3), s_p10=round(float(np.percentile(s_np, 10)), 3),
        s_p90=round(float(np.percentile(s_np, 90)), 3),
    )
    return m_best, info


def run_barA_free_write(A, cut_pack, pre_tr, pre_he, from_net=True, base_steps=4000, bs=128, do_double=False, smoke=False):
    """Bar A2/A3: Converged Write-Only Training (AdamW + Interior Bracket vs. L-BFGS Strong-Wolfe vs. Muon)."""
    b0 = A.layer4[0]
    b1 = copy.deepcopy(A.layer4[1]).to(DEV).eval()
    pool = A.avgpool.to(DEV)
    fc = copy.deepcopy(A.fc).to(DEV).eval()
    for p in list(b1.parameters()) + list(fc.parameters()):
        p.requires_grad_(False)
    bn2_rm, bn2_rv, bn2_eps = b0.bn2.running_mean.to(DEV).float(), b0.bn2.running_var.to(DEV).float(), float(b0.bn2.eps)
    bn2_w0 = b0.bn2.weight.detach().to(DEV).float()
    bn2_b0 = b0.bn2.bias.detach().to(DEV).float()

    init_dW = cut_pack["dW2_K"].float() if from_net else torch.zeros_like(cut_pack["dW2_K"].float())
    init_dX = cut_pack["dSKIP"].float() if from_net else torch.zeros_like(cut_pack["dSKIP"].float())
    init_bnb = (bn2_b0.cpu() + cut_pack["d_bn2_bias"].float()) if from_net else bn2_b0.cpu().clone()

    def run_single(opt_kind, lr, n_steps, seed=1730):
        p_dW = init_dW.to(DEV).clone().requires_grad_(True)
        p_dX = init_dX.to(DEV).clone().requires_grad_(True)
        p_bnw = bn2_w0.clone().requires_grad_(True)
        p_bnb = init_bnb.to(DEV).clone().requires_grad_(True)
        ema = [t.detach().clone() for t in (p_dW, p_dX, p_bnw, p_bnb)]

        hk0 = eval_write_pre(b1, pool, fc, pre_he, p_dW, p_dX, p_bnw, p_bnb, bn2_rm, bn2_rv, bn2_eps)
        b_he = hk0
        b_pack = [t.detach().cpu().clone() for t in (p_dW, p_dX, p_bnw, p_bnb)]
        b_step = 0

        if opt_kind == "lbfgs":
            g = torch.Generator().manual_seed(seed)
            rounds = 1 if smoke else 8
            block_n = 32 if smoke else 1024
            for rd in range(rounds):
                idx = torch.randint(0, len(pre_tr["zA"]), (min(block_n, len(pre_tr["zA"])),), generator=g)
                z_ref = pre_tr["zA"][idx].to(DEV)
                opt = torch.optim.LBFGS([p_dW, p_dX, p_bnw, p_bnb], lr=1.0, max_iter=3 if smoke else 15,
                                        history_size=20, line_search_fn="strong_wolfe")

                def closure():
                    opt.zero_grad()
                    zm = fast_write_forward(b1, pool, fc, pre_tr, idx, p_dW, p_dX, p_bnw, p_bnb, bn2_rm, bn2_rv, bn2_eps)
                    loss = kl_rows(z_ref, zm).mean()
                    loss.backward()
                    for pp in (p_dW, p_dX, p_bnw, p_bnb):
                        if pp.grad is not None and not pp.grad.is_contiguous():
                            pp.grad = pp.grad.contiguous()
                    return loss

                opt.step(closure)
                hk = eval_write_pre(b1, pool, fc, pre_he, p_dW, p_dX, p_bnw, p_bnb, bn2_rm, bn2_rv, bn2_eps)
                if hk < b_he:
                    b_he = hk
                    b_step = (rd + 1) * (8 if smoke else 15)
                    b_pack = [t.detach().cpu().clone() for t in (p_dW, p_dX, p_bnw, p_bnb)]
            return b_he, b_step, b_pack

        if opt_kind == "adamw":
            opt = torch.optim.AdamW([
                dict(params=[p_dW, p_bnw, p_bnb], lr=lr),
                dict(params=[p_dX], lr=lr * 0.3),
            ], weight_decay=1e-4)
        elif opt_kind == "muon":
            opt = SpectralMuonAdamW([p_dW, p_dX, p_bnw, p_bnb], lr=lr, wd=1e-4, lr_1d_scale=0.25)
        else:
            raise ValueError(opt_kind)

        g = torch.Generator().manual_seed(seed)
        warm = max(5, n_steps // 20)
        ev_every = max(10, n_steps // 8)
        for st in range(1, n_steps + 1):
            f = (st / warm) if st <= warm else 0.5 * (1.0 + math.cos(math.pi * (st - warm) / max(1, n_steps - warm)))
            cur_lr = lr * max(f, 0.05)
            if opt_kind == "adamw":
                opt.param_groups[0]["lr"] = cur_lr
                opt.param_groups[1]["lr"] = cur_lr * 0.3
            else:
                opt.set_lr(cur_lr)

            idx = torch.randint(0, len(pre_tr["zA"]), (bs,), generator=g)
            zm = fast_write_forward(b1, pool, fc, pre_tr, idx, p_dW, p_dX, p_bnw, p_bnb, bn2_rm, bn2_rv, bn2_eps)
            loss = kl_rows(pre_tr["zA"][idx].to(DEV), zm).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()

            with torch.no_grad():
                for e, p in zip(ema, (p_dW, p_dX, p_bnw, p_bnb)):
                    e.mul_(0.995).add_(p, alpha=0.005)
                if st % ev_every == 0 or st == n_steps:
                    for tag_p in ((p_dW, p_dX, p_bnw, p_bnb), ema):
                        hk = eval_write_pre(b1, pool, fc, pre_he, *tag_p, bn2_rm, bn2_rv, bn2_eps)
                        if hk < b_he:
                            b_he = hk
                            b_step = st
                            b_pack = [t.detach().cpu().clone() for t in tag_p]
        return b_he, b_step, b_pack

    # 1) Pilot screening + interior-bracket auto-extension
    pilot_steps = 3 if smoke else max(250, base_steps // 7)
    adam_grid = [1e-4] if smoke else [1e-5, 3e-5, 1e-4, 3e-4, 1e-3]
    muon_grid = [1e-3] if smoke else [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]

    pilot_log = {}
    def screen_grid(kind, grid):
        scores = {}
        for lr in grid:
            hk, _, _ = run_single(kind, lr, pilot_steps)
            scores[lr] = hk
            pilot_log[f"{kind}_{lr:.0e}"] = round(hk, 6)
        best_lr = min(scores, key=scores.get)
        # Interior-bracket rule: extend 1 rung if an edge won (non-smoke)
        if not smoke:
            if best_lr == grid[0]:
                ext = best_lr / 3.0
                hk, _, _ = run_single(kind, ext, pilot_steps)
                scores[ext] = hk
                pilot_log[f"{kind}_{ext:.0e}_ext"] = round(hk, 6)
                best_lr = min(scores, key=scores.get)
            elif best_lr == grid[-1]:
                ext = best_lr * 3.0
                hk, _, _ = run_single(kind, ext, pilot_steps)
                scores[ext] = hk
                pilot_log[f"{kind}_{ext:.0e}_ext"] = round(hk, 6)
                best_lr = min(scores, key=scores.get)
        return best_lr, scores[best_lr]

    best_adam_lr, _ = screen_grid("adamw", adam_grid)
    best_muon_lr, _ = screen_grid("muon", muon_grid)

    # 2) Full-length showdown: Best AdamW vs. Best Muon vs. L-BFGS (strong-Wolfe)
    full_steps = 4 if smoke else base_steps
    showdown = {}
    winner = dict(held_kl=1e9, pack=None, opt_name="none", step=0, steps_run=full_steps)
    for tag, kind, lr in (
        (f"adamw_{best_adam_lr:.0e}", "adamw", best_adam_lr),
        (f"muon_{best_muon_lr:.0e}", "muon", best_muon_lr),
        ("lbfgs_strong_wolfe", "lbfgs", 1.0),
    ):
        hk, st, pk = run_single(kind, lr, full_steps)
        showdown[tag] = dict(held_kl=round(hk, 6), best_step=int(st))
        if hk < winner["held_kl"]:
            winner.update(held_kl=hk, pack=pk, opt_name=tag, step=st, kind=kind, lr=lr)

    # 3) Automatic 2x-step doubling convergence gate (if requested and non-L-BFGS)
    doubled_info = None
    if do_double and not smoke and winner["kind"] in ("adamw", "muon"):
        hk2, st2, pk2 = run_single(winner["kind"], winner["lr"], full_steps * 2, seed=1735)
        rel_imp = (winner["held_kl"] - hk2) / max(winner["held_kl"], 1e-12)
        doubled_info = dict(held_kl_2x=round(hk2, 6), rel_improve_pct=round(rel_imp * 100, 2), adopted=bool(rel_imp > 0.01))
        if rel_imp > 0.01:
            winner.update(held_kl=hk2, pack=pk2, step=st2, steps_run=full_steps * 2)

    m_best = write_pack_to_model(A, cut_pack["D"], cut_pack["K"], *winner["pack"])
    info = dict(
        best_opt=winner["opt_name"], best_step=int(winner["step"]), steps_run=int(winner["steps_run"]),
        held_kl=round(winner["held_kl"], 6), pilot=pilot_log, showdown=showdown, doubling=doubled_info,
    )
    return m_best, info


# =============================================================================
# Bar B & Bar C: Shared-Batch --multi Unconstrained Training (Stage 4+Head / Whole Net)
# =============================================================================
def _unfreeze_scope(m, scope):
    """Unfreeze strictly the requested scope: 'stage4_all' or 'whole_net'."""
    for p in m.parameters():
        p.requires_grad_(False)
    if scope == "stage4_all":
        for mod in (m.layer4, m.fc):
            for p in mod.parameters():
                p.requires_grad_(True)
    elif scope == "whole_net":
        for p in m.parameters():
            p.requires_grad_(True)
    else:
        raise ValueError(scope)
    return [p for p in m.parameters() if p.requires_grad]


def run_multi_unconstrained(
    A, cut_pack, X_pool, held_x, held_s3, held_zA,
    scope, base_steps=4000, bs=128, do_double=False, smoke=False,
):
    """Run (from_NetS1, from_Z, from_RandLayer) in shared-batch --multi mode with AdamW vs. Muon showdown!
    Single teacher forward per batch; strict D-zero mask after every step; interior LR bracket + 2x doubling.
    """
    D, K = cut_pack["D"], cut_pack["K"]
    D_t = torch.as_tensor(D, dtype=torch.long, device=DEV)
    starts = dict(
        from_NetS1=lambda: make_NetS1(A, cut_pack),
        from_Z=lambda: make_Z(A, D),
        from_RandLayer=lambda: make_RandLayer(A, D, K, seed=1777),
    )

    def eval_m(m):
        if scope == "stage4_all":
            z = eval_logits_stage4(m, held_s3, bs=256)
        else:
            z = eval_logits_full(m, held_x, bs=256)
        return float(kl_rows(held_zA, z).mean())

    def run_multi_batch(cfgs, n_steps, seed=1740):
        """cfgs: dict[name -> (start_key, opt_kind, lr)] executed together on identical batches!"""
        names = list(cfgs.keys())
        models, opts, emas, bests = {}, {}, {}, {}
        for nm in names:
            sk, ok, lr = cfgs[nm]
            m = starts[sk]()
            params = _unfreeze_scope(m, scope)
            if ok == "adamw":
                opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
            elif ok == "muon":
                opt = SpectralMuonAdamW(params, lr=lr, wd=1e-4, lr_1d_scale=0.25)
            else:
                raise ValueError(ok)
            models[nm] = m
            opts[nm] = opt
            emas[nm] = {k: v.detach().clone() for k, v in m.state_dict().items()}
            hk0 = eval_m(m)
            bests[nm] = dict(held_kl=hk0, step=0, sd={k: v.detach().cpu().clone() for k, v in m.state_dict().items()})

        g = torch.Generator().manual_seed(seed)
        warm = max(5, n_steps // 20)
        ev_every = max(10, n_steps // 8)
        mix_p = 0.0 if smoke else 0.25

        for st in range(1, n_steps + 1):
            f = (st / warm) if st <= warm else 0.5 * (1.0 + math.cos(math.pi * (st - warm) / max(1, n_steps - warm)))
            xb = sample_aug_batch(X_pool, bs, g, mix=mix_p)
            with torch.no_grad():
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=USE_BF16):
                    if scope == "stage4_all":
                        s3_b = forward_trunk_s3(A, xb)
                        zA_b = A.fc(torch.flatten(A.avgpool(A.layer4(s3_b)), 1)).float()
                    else:
                        zA_b = A(xb).float()

            for nm in names:
                sk_nm, ok, lr = cfgs[nm]
                cur_lr = lr * max(f, 0.05)
                if ok == "adamw":
                    for pg in opts[nm].param_groups:
                        pg["lr"] = cur_lr
                else:
                    opts[nm].set_lr(cur_lr)

                m = models[nm]
                m.eval()  # keep pretrained BN running stats untouched
                if sk_nm == "from_RandLayer":
                    # Fairness: let freshly randomized layer4.0 BNs track live batch stats!
                    m.layer4[0].bn1.train()
                    m.layer4[0].bn2.train()
                    m.layer4[0].downsample[1].train()
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=USE_BF16):
                    if scope == "stage4_all":
                        zm = m.fc(torch.flatten(m.avgpool(m.layer4(s3_b)), 1))
                    else:
                        zm = m(xb)
                m.eval()
                loss = kl_rows(zA_b, zm).mean()
                opts[nm].zero_grad()
                loss.backward()
                opts[nm].step()
                apply_deleted_mask_(m, D_t)

                with torch.no_grad():
                    esd = emas[nm]
                    for k, v in m.state_dict().items():
                        if v.is_floating_point():
                            esd[k].mul_(0.995).add_(v, alpha=0.005)
                        else:
                            esd[k].copy_(v)

            if st % ev_every == 0 or st == n_steps:
                for nm in names:
                    m = models[nm]
                    hk_raw = eval_m(m)
                    if hk_raw < bests[nm]["held_kl"]:
                        bests[nm] = dict(held_kl=hk_raw, step=st, sd={k: v.detach().cpu().clone() for k, v in m.state_dict().items()})
                    # Also score EMA shadow copy
                    raw_backup = {k: v.detach().clone() for k, v in m.state_dict().items()}
                    m.load_state_dict(emas[nm])
                    apply_deleted_mask_(m, D_t)
                    hk_ema = eval_m(m)
                    if hk_ema < bests[nm]["held_kl"]:
                        bests[nm] = dict(held_kl=hk_ema, step=st, sd={k: v.detach().cpu().clone() for k, v in m.state_dict().items()})
                    m.load_state_dict(raw_backup)
        return bests

    # 1) Fast 15% Pilot LR Screening (parallel per start in shared-batch!)
    pilot_steps = 2 if smoke else max(300, base_steps // 7)
    if scope == "stage4_all":
        warm_adam = [1e-4] if smoke else [1e-5, 3e-5, 1e-4, 3e-4, 1e-3]
        warm_muon = [1e-3] if smoke else [1e-4, 3e-4, 1e-3, 3e-3]
        rand_adam = [1e-3] if smoke else [3e-4, 1e-3, 3e-3, 1e-2]
        rand_muon = [3e-3] if smoke else [1e-3, 3e-3, 1e-2, 3e-2]
    else:
        warm_adam = [3e-5] if smoke else [3e-6, 1e-5, 3e-5, 1e-4, 3e-4]
        warm_muon = [3e-4] if smoke else [3e-5, 1e-4, 3e-4, 1e-3]
        rand_adam = [3e-4] if smoke else [1e-4, 3e-4, 1e-3, 3e-3]
        rand_muon = [1e-3] if smoke else [3e-4, 1e-3, 3e-3, 1e-2]

    pilot_log = {}
    chosen = {}
    for sk in ("from_NetS1", "from_Z", "from_RandLayer"):
        ag = rand_adam if sk == "from_RandLayer" else warm_adam
        mg = rand_muon if sk == "from_RandLayer" else warm_muon
        cfgs = {}
        for lr in ag:
            cfgs[f"adamw_{lr:.0e}"] = (sk, "adamw", lr)
        for lr in mg:
            cfgs[f"muon_{lr:.0e}"] = (sk, "muon", lr)
        pb = run_multi_batch(cfgs, pilot_steps, seed=1740)
        pilot_log[sk] = {k: round(v["held_kl"], 6) for k, v in pb.items()}

        # Pick best AdamW and best Muon (with interior-bracket auto-extension!)
        a_scores = {lr: pb[f"adamw_{lr:.0e}"]["held_kl"] for lr in ag}
        m_scores = {lr: pb[f"muon_{lr:.0e}"]["held_kl"] for lr in mg}
        b_alr = min(a_scores, key=a_scores.get)
        b_mlr = min(m_scores, key=m_scores.get)
        if not smoke:
            ext_cfgs = {}
            if b_alr == ag[0]:
                ext_cfgs["adamw_lo"] = (sk, "adamw", b_alr / 3.0)
            elif b_alr == ag[-1]:
                ext_cfgs["adamw_hi"] = (sk, "adamw", b_alr * 3.0)
            if b_mlr == mg[0]:
                ext_cfgs["muon_lo"] = (sk, "muon", b_mlr / 3.0)
            elif b_mlr == mg[-1]:
                ext_cfgs["muon_hi"] = (sk, "muon", b_mlr * 3.0)
            if ext_cfgs:
                eb = run_multi_batch(ext_cfgs, pilot_steps, seed=1741)
                for ek, (_, ekind, elr) in ext_cfgs.items():
                    pilot_log[sk][f"{ek}_{elr:.0e}"] = round(eb[ek]["held_kl"], 6)
                    if ekind == "adamw" and eb[ek]["held_kl"] < a_scores[b_alr]:
                        b_alr = elr
                    if ekind == "muon" and eb[ek]["held_kl"] < m_scores[b_mlr]:
                        b_mlr = elr
        chosen[sk] = dict(adamw=b_alr, muon=b_mlr)

    # 2) Full-Length Shared-Batch Showdown (all 3 starts x {best AdamW, best Muon} on identical batches!)
    full_steps = 3 if smoke else base_steps
    full_cfgs = {}
    for sk in ("from_NetS1", "from_Z", "from_RandLayer"):
        full_cfgs[f"{sk}__adamw"] = (sk, "adamw", chosen[sk]["adamw"])
        full_cfgs[f"{sk}__muon"] = (sk, "muon", chosen[sk]["muon"])
    fb = run_multi_batch(full_cfgs, full_steps, seed=1750)

    winners = {}
    infos = {}
    for sk in ("from_NetS1", "from_Z", "from_RandLayer"):
        ra = fb[f"{sk}__adamw"]
        rm = fb[f"{sk}__muon"]
        if rm["held_kl"] < ra["held_kl"]:
            win_kind, win_lr, win_b = "muon", chosen[sk]["muon"], rm
        else:
            win_kind, win_lr, win_b = "adamw", chosen[sk]["adamw"], ra
        winners[sk] = dict(kind=win_kind, lr=win_lr, held_kl=win_b["held_kl"], step=win_b["step"],
                           steps_run=full_steps, sd=win_b["sd"])
        infos[sk] = dict(
            pilot=pilot_log[sk],
            showdown=dict(
                adamw=dict(lr=chosen[sk]["adamw"], held_kl=round(ra["held_kl"], 6), best_step=int(ra["step"])),
                muon=dict(lr=chosen[sk]["muon"], held_kl=round(rm["held_kl"], 6), best_step=int(rm["step"])),
            ),
            doubling=None,
        )

    # 3) Automatic 2x-Step Doubling Convergence Gate (shared-batch across all 3 starts!)
    if do_double and not smoke:
        d_cfgs = {sk: (sk, winners[sk]["kind"], winners[sk]["lr"]) for sk in ("from_NetS1", "from_Z", "from_RandLayer")}
        db = run_multi_batch(d_cfgs, full_steps * 2, seed=1755)
        for sk in ("from_NetS1", "from_Z", "from_RandLayer"):
            hk2 = db[sk]["held_kl"]
            rel_imp = (winners[sk]["held_kl"] - hk2) / max(winners[sk]["held_kl"], 1e-12)
            adopt = bool(rel_imp > 0.01)
            infos[sk]["doubling"] = dict(held_kl_2x=round(hk2, 6), rel_improve_pct=round(rel_imp * 100, 2), adopted=adopt)
            if adopt:
                winners[sk].update(held_kl=hk2, step=db[sk]["step"], steps_run=full_steps * 2, sd=db[sk]["sd"])

    out_models = {}
    for sk in ("from_NetS1", "from_Z", "from_RandLayer"):
        m = copy.deepcopy(A).to(DEV).eval()
        m.load_state_dict(winners[sk]["sd"])
        apply_deleted_mask_(m, D_t)
        assert verify_deleted_zero(m, D) == 0.0
        out_models[sk] = m
        infos[sk].update(
            best_opt=f"{winners[sk]['kind']}_{winners[sk]['lr']:.0e}",
            best_step=int(winners[sk]["step"]),
            steps_run=int(winners[sk]["steps_run"]),
            held_kl=round(winners[sk]["held_kl"], 6),
        )
    return out_models, infos


def split_fn(lab):
    tr, held, te = [], [], []
    for c in range(1000):
        w = np.where(lab == c)[0]
        fit, odd = w[0::2], w[1::2]
        held += fit[8:10].tolist()
        te += odd[:5].tolist()
        tr += [i for k, i in enumerate(fit) if k not in (8, 9)] + odd[5:].tolist()
    return dict(train=np.array(tr), held=np.array(held), test=np.array(te))


# =============================================================================
# Main Driver
# =============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cuts", default="n11,n64,n192,w50p_40,n384")
    ap.add_argument("--bundle", default="s17_bundle.pt")
    ap.add_argument("--clean_dir", default="/tmp/gpu_scratch/n6/clean")
    ap.add_argument("--extra_dir", default="/tmp/gpu_scratch/distill/extra")
    ap.add_argument("--out_dir", default="s17_out")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(os.path.join(args.out_dir, "ckpts"), exist_ok=True)

    # Locate net.py for exact reading photos (Mac or GPU cluster)
    p_net = os.path.join(args.clean_dir, "curves/map_agents/resnet18")
    if os.path.isdir(p_net) and p_net not in sys.path:
        sys.path.insert(0, p_net)
    import net  # noqa: E402

    print(f"=== Session 17 Cluster Trainer | DEV={DEV} | cuts={args.cuts} | smoke={args.smoke} ===", flush=True)
    bundle = torch.load(args.bundle, map_location="cpu", weights_only=False)
    A = torchvision.models.resnet18(weights="IMAGENET1K_V1").to(DEV).eval()
    for p in A.parameters():
        p.requires_grad_(False)

    # 1) Load exact held_1k, test_1k, clean_train_1k, and 3 foreign OOD suites
    ph = net.Photos("read")
    sp = split_fn(ph.lab)
    held_rows = bundle["held_rows"]
    test_rows = bundle["test_rows"]
    train_rows = sp["train"]

    def _load_norm_rows(rows):
        parts = [ph.tensor(rows[i:i + 500]).float() for i in range(0, len(rows), 500)]
        return torch.cat(parts)

    n_ev = 32 if args.smoke else 1000
    if args.smoke:
        args.bs = 16
    held_x = _load_norm_rows(held_rows[:n_ev])
    test_x = _load_norm_rows(test_rows[:n_ev])
    test_lab = ph.lab[test_rows[:n_ev]].astype(np.int64)
    clean_tr_rows = train_rows[::max(1, len(train_rows) // n_ev)][:n_ev]
    clean_tr_x = _load_norm_rows(clean_tr_rows)

    raw_te_u8 = torch.from_numpy(ph.raw(test_rows[:n_ev]).copy()).permute(0, 3, 1, 2)
    shift_x = apply_color_shift(raw_te_u8)
    cifar_x = cifar_u8_to_norm224(bundle["ood_cifar100_u8"][:n_ev])
    docs_x = decode_doc_jpegs(bundle["ood_docs_jpegs"][:min(n_ev, len(bundle["ood_docs_jpegs"]))])

    # Precompute teacher logits + frozen s3 once for all eval suites
    eval_suites = dict(
        imagenet_1k=dict(x=test_x, lab=test_lab),
        cifar100_1k=dict(x=cifar_x, lab=None),
        docs_285=dict(x=docs_x, lab=None),
        shifted_1k=dict(x=shift_x, lab=test_lab),
    )
    with torch.no_grad():
        held_s3 = torch.cat([forward_trunk_s3(A, held_x[i:i + 256].to(DEV)).cpu() for i in range(0, len(held_x), 256)])
        held_zA = eval_logits_full(A, held_x)
        clean_tr_zA = eval_logits_full(A, clean_tr_x)
        for sn, sd in eval_suites.items():
            sd["zA"] = eval_logits_full(A, sd["x"])
            # Identity check
            id_kl = float(kl_rows(sd["zA"], eval_logits_full(A, sd["x"])).max())
            assert id_kl < 1e-4, f"Identity failed on {sn}: {id_kl}"
    a_top1 = float((eval_suites["imagenet_1k"]["zA"].argmax(1).numpy() == test_lab).mean())
    print(f"Loaded all 4 eval suites + held/clean_tr ({time.time()-t0:.1f}s) | Teacher test top-1={a_top1*100:.1f}%", flush=True)

    # 2) Load training pool once
    X_pool = load_train_pool(ph, train_rows, extra_dir=(None if args.smoke else args.extra_dir), smoke=args.smoke)

    # 3) Loop over requested cuts
    cut_list = [c.strip() for c in args.cuts.split(",") if c.strip()]
    whole_cuts = {"n11", "n192", "w50p_40", "n384"}
    double_cuts = {"n11", "n192", "n384"}

    all_out = {}
    for cn in cut_list:
        tc = time.time()
        print(f"\n==================== CUT {cn} ====================", flush=True)
        cpack = bundle["cuts"][cn]
        D, K = cpack["D"], cpack["K"]

        # Step-0 Mac reference match verification!
        m_Z = make_Z(A, D)
        m_NetS1 = make_NetS1(A, cpack)
        assert verify_deleted_zero(m_Z, D) == 0.0 and verify_deleted_zero(m_NetS1, D) == 0.0

        z_kls = {}
        net_kls = {}
        for sn, sd in eval_suites.items():
            kz = kl_rows(sd["zA"], eval_logits_full(m_Z, sd["x"])).numpy().astype(np.float64)
            kn = kl_rows(sd["zA"], eval_logits_full(m_NetS1, sd["x"])).numpy().astype(np.float64)
            z_kls[sn] = kz
            net_kls[sn] = kn
            if not args.smoke:
                ref_n = cpack["ref_kls"][sn]["NetS1"]
                diff = abs(float(kn.mean()) - ref_n)
                assert diff < 2e-3, f"Step-0 NetS1 mismatch on {cn}/{sn}: {kn.mean():.6f} vs Mac {ref_n:.6f}"
        print(f"  Step-0 verification PASSED | ImgNet NetS1 rec={(1 - net_kls['imagenet_1k'].mean()/z_kls['imagenet_1k'].mean())*100:.2f}%", flush=True)

        def grade_build(tag, m, do_job=True):
            assert verify_deleted_zero(m, D) == 0.0
            row = dict(suites={})
            per_photo = {}
            for sn, sd in eval_suites.items():
                z = eval_logits_full(m, sd["x"])
                kl = kl_rows(sd["zA"], z).numpy().astype(np.float64)
                rec = float(1.0 - kl.mean() / max(z_kls[sn].mean(), 1e-12))
                srow = dict(kl=round(float(kl.mean()), 6), rec=round(rec, 5))
                if sd["lab"] is not None:
                    srow["top1"] = round(float((z.argmax(1).numpy() == sd["lab"]).mean()), 4)
                row["suites"][sn] = srow
                per_photo[sn] = kl.astype(np.float32)
            # Clean train memorization check
            z_ctr = eval_logits_full(m, clean_tr_x)
            row["clean_train_kl"] = round(float(kl_rows(clean_tr_zA, z_ctr).mean()), 6)
            row["held_kl_eval"] = round(float(kl_rows(held_zA, eval_logits_full(m, held_x)).mean()), 6)
            if do_job:
                # Job test on subset (256 photos for speed; exact same across all builds)
                jn = min(64 if args.smoke else 256, len(held_x))
                row["job_imagenet"] = compute_job_test(A, m, held_x[:jn], D, K)
                row["job_cifar100"] = compute_job_test(A, m, cifar_x[:jn], D, K)
            return row, per_photo

        cut_res = dict(cut=cn, n_deleted=len(D), builds={})
        kl_dump = {}

        # Grade NetS1 baseline
        cut_res["builds"]["NetS1"], kl_dump["NetS1"] = grade_build("NetS1", m_NetS1, do_job=True)

        # ---- BAR A: Write-Only (0.00% kept drift) ----
        print(f"  [Bar A] Building GPU write cache & running CF_only + FreeW showdown...", flush=True)
        n_wcache = 48 if args.smoke else 16384
        pre_tr = build_stage4_write_cache(A, X_pool, n_wcache, K, bs=args.bs)
        pre_he = precompute_write_cache_from_s3(A, held_s3, held_zA, K)

        m_cf, info_cf = run_barA_cf_only(A, cpack, pre_tr, pre_he, steps=1200, bs=args.bs, smoke=args.smoke)
        g_cf, kl_dump["CF_only_from_NetS1"] = grade_build("CF_only_from_NetS1", m_cf, do_job=True)
        g_cf["train_info"] = info_cf
        cut_res["builds"]["CF_only_from_NetS1"] = g_cf

        m_fw_net, info_fw_net = run_barA_free_write(
            A, cpack, pre_tr, pre_he, from_net=True, base_steps=args.steps, bs=args.bs,
            do_double=(cn in double_cuts), smoke=args.smoke,
        )
        g_fw_net, kl_dump["FreeW_from_NetS1"] = grade_build("FreeW_from_NetS1", m_fw_net, do_job=True)
        g_fw_net["train_info"] = info_fw_net
        cut_res["builds"]["FreeW_from_NetS1"] = g_fw_net

        m_fw_Z, info_fw_Z = run_barA_free_write(
            A, cpack, pre_tr, pre_he, from_net=False, base_steps=args.steps, bs=args.bs,
            do_double=(cn in double_cuts), smoke=args.smoke,
        )
        g_fw_Z, kl_dump["FreeW_from_Z"] = grade_build("FreeW_from_Z", m_fw_Z, do_job=True)
        g_fw_Z["train_info"] = info_fw_Z
        cut_res["builds"]["FreeW_from_Z"] = g_fw_Z
        del pre_tr, pre_he
        if DEV == "cuda":
            torch.cuda.empty_cache()

        print(
            f"    Bar A done | NetS1={cut_res['builds']['NetS1']['suites']['imagenet_1k']['rec']*100:.2f}% "
            f"| CF={g_cf['suites']['imagenet_1k']['rec']*100:.2f}% "
            f"| FreeW(NetS1)={g_fw_net['suites']['imagenet_1k']['rec']*100:.2f}% ({info_fw_net['best_opt']}) "
            f"| FreeW(Z)={g_fw_Z['suites']['imagenet_1k']['rec']*100:.2f}% ({info_fw_Z['best_opt']})",
            flush=True,
        )

        # ---- BAR B: Completely Unconstrained Stage 4 + Head ----
        print(f"  [Bar B] Running Unconstrained Stage 4 + Head (shared-batch --multi)...", flush=True)
        b_models, b_infos = run_multi_unconstrained(
            A, cpack, X_pool, held_x, held_s3, held_zA,
            scope="stage4_all", base_steps=args.steps, bs=args.bs,
            do_double=(cn in double_cuts), smoke=args.smoke,
        )
        for sk, m_b in b_models.items():
            tag = f"FreeAllS4_{sk}"
            g_b, kl_dump[tag] = grade_build(tag, m_b, do_job=True)
            g_b["train_info"] = b_infos[sk]
            cut_res["builds"][tag] = g_b
            # Save stage4+fc state dict in float16 for Mac Phase-3 component grafting autopsy!
            torch.save({k: v.half().cpu() for k, v in m_b.state_dict().items()
                        if k.startswith("layer4.") or k.startswith("fc.")},
                       os.path.join(args.out_dir, "ckpts", f"{cn}_{tag}.pt"))
        print(
            f"    Bar B done | NetS1={cut_res['builds']['FreeAllS4_from_NetS1']['suites']['imagenet_1k']['rec']*100:.2f}% "
            f"| Z={cut_res['builds']['FreeAllS4_from_Z']['suites']['imagenet_1k']['rec']*100:.2f}% "
            f"| Rand={cut_res['builds']['FreeAllS4_from_RandLayer']['suites']['imagenet_1k']['rec']*100:.2f}%",
            flush=True,
        )

        # ---- BAR C: Truly Whole-Network Unconstrained (ALL 18 Layers Free!) ----
        if cn in whole_cuts:
            print(f"  [Bar C] Running Truly Whole-Network Unconstrained (ALL 18 layers free)...", flush=True)
            c_models, c_infos = run_multi_unconstrained(
                A, cpack, X_pool, held_x, held_s3, held_zA,
                scope="whole_net", base_steps=args.steps, bs=args.bs,
                do_double=(cn in ("n11", "n384")), smoke=args.smoke,
            )
            for sk, m_c in c_models.items():
                tag = f"FreeWhole_{sk}"
                g_c, kl_dump[tag] = grade_build(tag, m_c, do_job=True)
                g_c["train_info"] = c_infos[sk]
                cut_res["builds"][tag] = g_c
                torch.save({k: v.half().cpu() for k, v in m_c.state_dict().items()},
                           os.path.join(args.out_dir, "ckpts", f"{cn}_{tag}.pt"))
            print(
                f"    Bar C done | NetS1={cut_res['builds']['FreeWhole_from_NetS1']['suites']['imagenet_1k']['rec']*100:.2f}% "
                f"| Z={cut_res['builds']['FreeWhole_from_Z']['suites']['imagenet_1k']['rec']*100:.2f}% "
                f"| Rand={cut_res['builds']['FreeWhole_from_RandLayer']['suites']['imagenet_1k']['rec']*100:.2f}%",
                flush=True,
            )

        # Save Bar-A checkpoints too (tiny — only layer4.0!)
        for tag, mm in (("CF_only_from_NetS1", m_cf), ("FreeW_from_NetS1", m_fw_net), ("FreeW_from_Z", m_fw_Z)):
            torch.save({k: v.half().cpu() for k, v in mm.state_dict().items() if k.startswith("layer4.0.")},
                       os.path.join(args.out_dir, "ckpts", f"{cn}_{tag}.pt"))

        cut_res["sec"] = round(time.time() - tc, 1)
        all_out[cn] = cut_res
        json.dump(cut_res, open(os.path.join(args.out_dir, f"res_{cn}.json"), "w"), indent=1)
        torch.save(dict(z_kls={k: v.astype(np.float32) for k, v in z_kls.items()}, builds=kl_dump),
                   os.path.join(args.out_dir, f"kls_{cn}.pt"))
        print(f"  Saved res_{cn}.json & kls_{cn}.pt ({cut_res['sec']}s)", flush=True)
        # Pack compact per-cut results JSON + per-photo KLs (lightweight <10 MB) + separate ckpts tar
        import tarfile
        res_tar = os.path.join(args.out_dir, f"res_{cn}.tar.gz")
        with tarfile.open(res_tar, "w:gz") as tf:
            tf.add(os.path.join(args.out_dir, f"res_{cn}.json"), arcname=f"res_{cn}.json")
            tf.add(os.path.join(args.out_dir, f"kls_{cn}.pt"), arcname=f"kls_{cn}.pt")
        ckpt_tar = os.path.join(args.out_dir, f"ckpts_{cn}.tar.gz")
        with tarfile.open(ckpt_tar, "w:gz") as tf:
            for fn in sorted(os.listdir(os.path.join(args.out_dir, "ckpts"))):
                if fn.startswith(f"{cn}_"):
                    tf.add(os.path.join(args.out_dir, "ckpts", fn), arcname=f"ckpts/{fn}")
        print(f"  Packed {res_tar} and {ckpt_tar}", flush=True)

    summary_path = os.path.join(args.out_dir, f"summary_{'_'.join(cut_list)}.json")
    json.dump(dict(cuts=all_out, elapsed_sec=round(time.time() - t0, 1), dev=DEV),
              open(summary_path, "w"), indent=1)
    print(f"\nALL DONE in {time.time()-t0:.1f}s -> {summary_path}", flush=True)


if __name__ == "__main__":
    main()

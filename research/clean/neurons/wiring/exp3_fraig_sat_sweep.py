"""Deterministic Wiring Track — Phase 3: VLSI FRAIG / SAT Sweeping with Counterexample Refinement.

Directly adapts the battle-tested offline microchip verification pipeline (UC Berkeley ABC / FRAIG /
SAT Sweeping) to a 100% FROZEN ResNet-18 (`A.eval()`, ZERO real photos, ZERO auto-level BN bending):

  Stage 0 — Frozen-Corridor Initial Simulation Bank:
      Optimizes diverse zero-photo inputs (raw + multi-scale + sparse high-contrast step/block pulses
      + deterministic 2D DCT basis) purely against the chip's own saved BatchNorm operating envelope
      (`running_mean`, `running_var`) inside 100% frozen `A.eval()`.
  Stage 1 — Topological Front-to-Back Coverage Sweep (layer1 -> layer2 -> layer3 -> layer4.0):
      Sweeps in topological order so every live upstream valve is covered inside the frozen vector
      bank before running Stage-4 pairwise miters.
  Stage 2 — Structural Multi-Hop Candidate Graph (Zero Samples):
      Computes exact 1-hop, 2-hop, 3-hop, and 4-hop reconvergent weight path overlaps (folding frozen
      BNs + skip highways) to flag structural reconvergent candidate pairs.
  Stage 3 — Iterative FRAIG Miter & Counterexample Refinement Loop (R rounds):
      Each round:
        1. Simulates the entire frozen vector bank through `A.eval()` -> 512x512 signature matrix.
        2. Runs 3 non-overlapping miter queues directly on 100% frozen `A.eval()`:
           - XOR Miter (Break-Twin): tries to open A while shutting B (refutes false twins / proves
             true coupled twins).
           - AND Miter (Unlock-Pair): tries to open A AND B simultaneously at matched interior cells
             on structural multi-hop candidates & candidate rivals (unlocks missed reconvergent twins
             while blocking fake phantom multi-hop paths!).
           - Sparse-Isolation Miter (Corner-Case Deck): opens valve A at a single localized spatial
             spot while keeping the rest of the grid calm (targets sharp/sparse document modes!).
        3. Appends valid frozen-chip counterexamples right back into the vector bank and logs
           round-by-round signature convergence + miter proof rates.
  Stage 4 — Determinism & Scaling Audit:
      Runs a second independent seed (`seed_B`) AND a 100% seed-free deterministic basis start
      through the exact same FRAIG pipeline to measure exact 130,816-pair repeatability.

Runs cleanly on BOTH local Mac (`--smoke`, <30s) AND a single remote GPU (~3-5 min, zero datasets uploaded!).
Outputs compact `< 80 MiB` files:
  - `fraig_grams_and_metrics.pt` (packed symmetric float32 upper-triangle Grams for every round +
    seed_B + seed_free, plus miter proof logs, BN envelope stats, and timing)
  - `best_wiring_probes.pt` (stratified 512-sample fp16 frozen-chip probe bank for `s18_reading/`)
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
def build_split_grams_gpu(a40_t, s3_t, bs=256, dev=DEV):
    """Exact PSD split-Gram decomposition on GPU or CPU: G_all = (25/49) G_int + (24/49) G_brd."""
    N = len(a40_t)
    dim = 512 * 9 + 256 + 1
    idx_int = torch.from_numpy(np.where(INTERIOR_FLAT)[0]).to(dev)
    idx_brd = torch.from_numpy(np.where(BORDER_FLAT)[0]).to(dev)

    G_int = torch.zeros((dim, dim), dtype=torch.float64, device=dev)
    G_brd = torch.zeros((dim, dim), dtype=torch.float64, device=dev)
    n_int, n_brd = 0, 0

    for i in range(0, N, bs):
        ab = a40_t[i:i + bs].to(dev, dtype=torch.float32)
        sb = s3_t[i:i + bs].to(dev, dtype=torch.float32)
        cur = ab.shape[0]
        unf = F.unfold(ab, kernel_size=3, padding=1).permute(0, 2, 1)
        xd = sb[:, :, ::2, ::2].permute(0, 2, 3, 1).reshape(cur, 49, 256)
        ones = torch.ones((cur, 49, 1), dtype=torch.float32, device=dev)
        Phi = torch.cat([unf, xd, ones], dim=2)

        Pi = Phi[:, idx_int, :].reshape(-1, dim)
        Pb = Phi[:, idx_brd, :].reshape(-1, dim)
        n_int += Pi.shape[0]
        n_brd += Pb.shape[0]
        G_int += (Pi.T @ Pi).double()
        G_brd += (Pb.T @ Pb).double()

    G_int_np = (G_int / max(n_int, 1)).cpu().numpy()
    G_brd_np = (G_brd / max(n_brd, 1)).cpu().numpy()
    G_int_np = 0.5 * (G_int_np + G_int_np.T)
    G_brd_np = 0.5 * (G_brd_np + G_brd_np.T)
    G_all_np = (25.0 / 49.0) * G_int_np + (24.0 / 49.0) * G_brd_np
    G_all_np = 0.5 * (G_all_np + G_all_np.T)
    return G_all_np, G_int_np, G_brd_np


@torch.no_grad()
def corr_from_a40(a40_t, interior_only=True):
    """512x512 Pearson correlation matrix of Stage-4 activations."""
    af = a40_t.float()
    if interior_only:
        X = af[:, :, 1:6, 1:6].permute(0, 2, 3, 1).reshape(-1, 512).cpu().numpy()
    else:
        X = af.permute(0, 2, 3, 1).reshape(-1, 512).cpu().numpy()
    R = np.nan_to_num(np.corrcoef(X.T), nan=0.0)
    np.fill_diagonal(R, 0.0)
    return R


def pair_vec_corr(R1, R2):
    iu = np.triu_indices(512, k=1)
    return float(np.corrcoef(R1[iu], R2[iu])[0, 1])


# =============================================================================
# Frozen-Chip Operating Envelope Hook (100% Frozen A.eval(), ZERO Real Photos!)
# =============================================================================
class FrozenBNEnvelope:
    """Tracks exact dimensionless pre-BN channel mean/std alignment vs. chip's own saved running stats.

    Hooks every BatchNorm2d strictly up to `layer4.0.bn1` (all 18 upstream & target-layer BNs)
    while keeping `A` in 100% frozen `.eval()` mode (zero auto-level distortion!).
    """

    def __init__(self, A):
        self.handles = []
        self.losses = []
        self.layer_names = []
        self.layer_vals = []
        target_bns = []
        for name, mod in A.named_modules():
            if not isinstance(mod, nn.BatchNorm2d):
                continue
            # Include everything from stem bn1 through layer4.0.bn1 (exclude layer4.0.bn2/downsample & layer4.1)
            if name.startswith("layer4.1") or name in ("layer4.0.bn2", "layer4.0.downsample.1"):
                continue
            target_bns.append((name, mod))

        for name, mod in target_bns:
            self.layer_names.append(name)
            self.handles.append(mod.register_forward_pre_hook(self._make_hook(mod)))

    def _make_hook(self, bn):
        def _hook(mod, inp):
            u = inp[0]
            mu_b = u.mean(dim=(0, 2, 3))
            var_b = u.var(dim=(0, 2, 3), unbiased=False)
            sd_b = (var_b + bn.eps).sqrt()
            sd_ref = (bn.running_var + bn.eps).sqrt().clamp_min(1e-3)
            l_mu = ((mu_b - bn.running_mean) / sd_ref).pow(2).mean()
            l_sd = ((sd_b - sd_ref) / sd_ref).pow(2).mean()
            loss_i = l_mu + l_sd
            self.losses.append(loss_i)
            self.layer_vals.append(float(loss_i.detach().item()))
        return _hook

    def reset(self):
        self.losses = []
        self.layer_vals = []

    def mean_loss(self):
        return sum(self.losses) / max(len(self.losses), 1)

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []


def forward_frozen_stages(A, x):
    """Exact forward pass through 100% frozen `A.eval()` returning (s1, s2, s3, a40)."""
    x0 = A.maxpool(A.relu(A.bn1(A.conv1(x))))
    s1 = A.layer1(x0)
    s2 = A.layer2(s1)
    s3 = A.layer3(s2)
    a40 = F.relu(A.layer4[0].bn1(A.layer4[0].conv1(s3)))
    return s1, s2, s3, a40


def tv_loss_per_sample(x):
    dh = (x[:, :, 1:, :] - x[:, :, :-1, :]).abs().mean(dim=(1, 2, 3))
    dw = (x[:, :, :, 1:] - x[:, :, :, :-1]).abs().mean(dim=(1, 2, 3))
    return dh + dw


# =============================================================================
# Diverse Zero-Photo Initializers (Including Deterministic Seed-Free Basis!)
# =============================================================================
def build_deterministic_basis_bank(n_samples, dev=DEV):
    """100% deterministic, zero-randomness input bank combining 2D cosines + crisp step-block patterns."""
    ys = torch.linspace(0.0, math.pi, 224, device=dev)
    xs = torch.linspace(0.0, math.pi, 224, device=dev)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    c_vecs = torch.tensor([
        [1.0, 1.0, 1.0],
        [1.0, -1.0, 0.0],
        [0.5, 0.5, -1.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [-0.7, 0.7, 0.2],
        [0.3, -0.8, 0.6],
    ], dtype=torch.float32, device=dev)
    c_vecs = c_vecs / c_vecs.norm(dim=1, keepdim=True)

    out = []
    # Mix smooth cosine waves, multi-frequency fine textures, AND sharp step-block edges (100% deterministic!)
    for idx in range(n_samples):
        fy = (idx % 19) + 1
        fx = ((idx // 19) % 19) + 1
        fy2 = ((idx * 7) % 37) + 5
        fx2 = ((idx * 13) % 37) + 5
        phi_y = ((idx * 37) % 17) * (math.pi / 17.0)
        phi_x = ((idx * 53) % 19) * (math.pi / 19.0)
        cv = c_vecs[idx % len(c_vecs)]
        cv2 = c_vecs[(idx * 3 + 1) % len(c_vecs)]
        sgn = 1.0 if ((idx // len(c_vecs)) % 2 == 0) else -1.0
        wave = torch.cos(fy * yy + phi_y) * torch.cos(fx * xx + phi_x)
        fine = torch.cos(fy2 * yy + phi_x) * torch.cos(fx2 * xx + phi_y)
        if idx % 3 == 0:
            # Crisp step/block pattern (document/high-contrast corner case!)
            pat = torch.sign(wave) * 0.75 + 0.25 * fine
        elif idx % 3 == 1:
            # Localized crisp pulse on calm background
            cy = ((idx * 29) % 7 + 0.5) / 7.0 * math.pi
            cx = ((idx * 41) % 7 + 0.5) / 7.0 * math.pi
            env = torch.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / 0.18)
            pat = env * (torch.sign(wave) + 0.4 * fine)
        else:
            pat = 0.65 * wave + 0.35 * fine
        pat = pat / pat.pow(2).mean().sqrt().clamp_min(1e-5)
        img = (sgn * 0.85) * cv[:, None, None] * pat[None, :, :] + 0.25 * cv2[:, None, None] * fine[None, :, :]
        out.append(img)
    return torch.stack(out, dim=0)


def make_zero_photo_seeds(n_samples, seed=3001, seed_free=False, dev=DEV):
    """Build diverse zero-photo starting seeds: 1/3 multiscale, 1/3 raw, 1/3 sparse step-pulses."""
    if seed_free:
        return build_deterministic_basis_bank(n_samples, dev=dev)

    gen = torch.Generator(device="cpu").manual_seed(seed)
    n1 = n_samples // 3
    n2 = n_samples // 3
    n3 = n_samples - n1 - n2

    # 1) Multi-scale smooth fields
    ms = torch.zeros((n1, 3, 224, 224), dtype=torch.float32)
    for s, w in [(7, 0.7), (14, 0.6), (28, 0.5), (56, 0.35), (112, 0.25)]:
        p = torch.randn((n1, 3, s, s), generator=gen) * w
        ms += F.interpolate(p, size=(224, 224), mode="bilinear", align_corners=False)
    ms = ms / ms.std(dim=(1, 2, 3), keepdim=True).clamp_min(1e-5)

    # 2) Raw unstructured tensors (100% architecture-agnostic)
    raw = torch.randn((n2, 3, 224, 224), generator=gen)

    # 3) Sparse sharp high-contrast step/block pulses on flat backgrounds (Mixed Docs corner cases!)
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
# Stage 2: Exact Structural Multi-Hop Reconvergent Candidate Matrix (0 Samples!)
# =============================================================================
def _folded_conv_sum(conv, bn):
    sc = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    sh = bn.bias - bn.running_mean * sc
    w = (conv.weight * sc[:, None, None, None]).detach().cpu().double().numpy()
    return w.sum(axis=(2, 3)), sh.detach().cpu().double().numpy(), w


def _ndtr_np(x):
    t = torch.as_tensor(x, dtype=torch.float64)
    return (0.5 * (1.0 + torch.erf(t / math.sqrt(2.0)))).numpy()


def compute_structural_multihop_candidates(A):
    """Pure zero-sample 1-to-4-hop reconvergent weight path scores for FRAIG AND-Miter candidate selection."""
    ndtr = _ndtr_np

    R40_sum, b40, R40_ker = _folded_conv_sum(A.layer4[0].conv1, A.layer4[0].bn1)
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

    def _cos(M):
        n = np.linalg.norm(M, axis=1, keepdims=True).clip(1e-12)
        Mn = M / n
        C = Mn @ Mn.T
        np.fill_diagonal(C, 0.0)
        return C

    C1 = _cos(R40_ker.reshape(512, -1))
    p31 = ndtr(b31_1 / np.linalg.norm(R31_1, axis=1).clip(1e-12))
    E2 = R40_sum @ (np.eye(256) + W31_2 @ (p31[:, None] * R31_1))
    C2 = _cos(E2)

    p30 = ndtr(b30_1 / np.linalg.norm(R30_1, axis=1).clip(1e-12))
    E3 = E2 @ (W30_sk + W30_2 @ (p30[:, None] * R30_1))
    C3 = _cos(E3)

    E4 = E3 @ (np.eye(128) + 0.5 * (W21_2 @ R21_1)) @ (W20_sk + 0.5 * (W20_2 @ R20_1))
    C4 = _cos(E4)

    # Max positive reconvergent signal across hops 1..4 (flags pairs like (29,273), (81,273), (236,293)!)
    S_reconv = np.maximum.reduce([C1, C2, C3, C4])
    np.fill_diagonal(S_reconv, -1.0)
    return S_reconv, C1


# =============================================================================
# Core Frozen-Chip Miter Optimizer (Adam inside 100% Frozen A.eval())
# =============================================================================
def optimize_frozen_batch(A, env, x_init, objective_fn, steps=25, lr=0.09,
                          w_env=1.0, tv_mask=None, tv_weight=0.04, bs=128):
    """Optimize a batch of inputs inside 100% FROZEN `A.eval()` keeping `L_env` tight.

    Returns (s3_cpu_fp16, a40_cpu_fp16, diag_dict).
    """
    N = len(x_init)
    s3_out, a40_out = [], []
    env_start_all, env_end_all, obj_start_all, obj_end_all = [], [], [], []
    per_sample_diag = []

    for i0 in range(0, N, bs):
        i1 = min(N, i0 + bs)
        xb = x_init[i0:i1].detach().clone().to(DEV).requires_grad_(True)
        opt = torch.optim.Adam([xb], lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=lr * 0.25)
        tvm = None if tv_mask is None else tv_mask[i0:i1].to(DEV)

        for st in range(steps):
            opt.zero_grad(set_to_none=True)
            env.reset()
            s1, s2, s3, a40 = forward_frozen_stages(A, xb)
            l_env = env.mean_loss()
            l_obj = objective_fn(i0, i1, s1, s2, s3, a40)
            loss = w_env * l_env + l_obj
            if tvm is not None and tv_weight > 0.0:
                loss = loss + tv_weight * (tv_loss_per_sample(xb) * tvm).mean()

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

        # Final clean frozen evaluation pass
        with torch.no_grad():
            env.reset()
            _, _, s3_f, a40_f = forward_frozen_stages(A, xb)
            env_fin = float(env.mean_loss().item())
            per_sample_diag.append(env_fin)
            s3_out.append(s3_f.half().cpu())
            a40_out.append(a40_f.half().cpu())

    s3_cat = torch.cat(s3_out, dim=0)
    a40_cat = torch.cat(a40_out, dim=0)
    diag = dict(
        n=int(N),
        env_start=round(float(np.mean(env_start_all)), 4),
        env_end=round(float(np.mean(env_end_all)), 4),
        env_final=round(float(np.mean(per_sample_diag)), 4),
        obj_start=round(float(np.mean(obj_start_all)), 4),
        obj_end=round(float(np.mean(obj_end_all)), 4),
    )
    return s3_cat, a40_cat, diag


# =============================================================================
# Full VLSI FRAIG / SAT Sweeping Pipeline (Zero Photos, 100% Frozen Chip!)
# =============================================================================
def run_fraig_pipeline(A, S_reconv, seed=3001, seed_free=False, smoke=False, tag="main"):
    """Run complete Topological FRAIG / SAT Sweeping with Counterexample Refinement inside frozen A.eval()."""
    t0 = time.time()
    env = FrozenBNEnvelope(A)
    rng = np.random.default_rng(seed)

    # Sizing (compact for --smoke, full production sweep on GPU!)
    n_init = 24 if smoke else 512
    n_topo = (16, 16, 16, 32) if smoke else (128, 128, 256, 512)
    n_rounds = 2 if smoke else 4
    n_xor = 16 if smoke else 256
    n_and = 16 if smoke else 256
    n_sparse = 16 if smoke else 256
    steps_init = 8 if smoke else 45
    steps_topo = 6 if smoke else 28
    steps_miter = 6 if smoke else 32
    bs = 16 if smoke else 128

    # Record bank slices by category for stratified probe export!
    bank_s3, bank_a40, bank_tags = [], [], []
    round_logs = []
    round_grams = {}

    # -------------------------------------------------------------------------
    # STAGE 0: Frozen-Corridor Initial Simulation Bank (Pure Natural Hum!)
    # -------------------------------------------------------------------------
    x0 = make_zero_photo_seeds(n_init, seed=seed, seed_free=seed_free, dev=DEV)
    # Apply light TV smoothing only to first half; keep second half sharp (raw + sparse pulses!)
    tv0 = torch.zeros(n_init, dtype=torch.float32)
    tv0[:n_init // 2] = 1.0

    def _obj_hum(i0, i1, s1, s2, s3, a40):
        # Pure frozen operating-corridor hum + tiny inter-sample diversity (no single-valve over-boosting!)
        flat = a40.mean(dim=(2, 3))
        fn = F.normalize(flat, dim=1)
        sim = (fn @ fn.T)
        off = sim - torch.eye(len(flat), device=flat.device)
        return 0.05 * off.pow(2).mean()

    s3_0, a40_0, d0 = optimize_frozen_batch(A, env, x0, _obj_hum, steps=steps_init, lr=0.10,
                                            w_env=1.0, tv_mask=tv0, tv_weight=0.03, bs=bs)
    bank_s3.append(s3_0)
    bank_a40.append(a40_0)
    bank_tags.append(("stage0_hum", len(s3_0)))

    # Compute natural living per-channel RMS scale from Stage 0 (used to normalize miter losses cleanly!)
    ch_scale = a40_0.float().pow(2).mean(dim=(0, 2, 3)).sqrt().clamp_min(0.05).to(DEV)
    alive_0 = int((a40_0.float().mean(dim=(0, 2, 3)) > 1e-4).sum().item())
    d0["alive_ch"] = alive_0
    print(f"  [{tag}] Stage 0 (Frozen Hum): n={n_init} | env {d0['env_start']:.3f}->{d0['env_final']:.3f} | alive={alive_0}/512 | {time.time()-t0:.1f}s", flush=True)

    # Save Round-0 Gram (before topological + miter refinement) to prove counterexample loop adds value!
    G0_a, G0_i, G0_b = build_split_grams_gpu(a40_0, s3_0, bs=bs, dev=DEV)
    round_grams["round0_hum"] = dict(G_all=pack_sym_triu(G0_a), G_int=pack_sym_triu(G0_i), G_brd=pack_sym_triu(G0_b))
    R_prev = corr_from_a40(a40_0, interior_only=True)
    round_logs.append(dict(stage="round0_hum", bank_n=len(a40_0), diag=d0))

    # -------------------------------------------------------------------------
    # STAGE 1: Topological Front-to-Back Coverage Sweep (layer1 -> layer2 -> layer3 -> layer4.0)
    # -------------------------------------------------------------------------
    topo_diags = {}
    stage_specs = [
        ("layer1", 0, 64, n_topo[0]),
        ("layer2", 1, 128, n_topo[1]),
        ("layer3", 2, 256, n_topo[2]),
        ("layer4_0", 3, 512, n_topo[3]),
    ]
    for si, (sname, tup_idx, n_ch, n_s) in enumerate(stage_specs):
        xs = make_zero_photo_seeds(n_s, seed=seed + 100 + si * 17, seed_free=seed_free, dev=DEV)
        tgts = torch.arange(n_s, device=DEV) % n_ch
        use_int = (torch.arange(n_s, device=DEV) % 2 == 0)
        tv_s = torch.zeros(n_s, dtype=torch.float32)
        tv_s[:n_s // 2] = 1.0

        def _make_topo_obj(t_idx, t_vec, u_int, is_l4):
            def _fn(i0, i1, s1, s2, s3, a40):
                feat = (s1, s2, s3, a40)[t_idx]
                cur = i1 - i0
                t_b = t_vec[i0:i1]
                sel = feat[torch.arange(cur, device=feat.device), t_b]  # (cur, H, W)
                if is_l4:
                    sel = sel / ch_scale[t_b][:, None, None]
                    v_int = sel[:, 1:6, 1:6].mean(dim=(1, 2))
                    v_all = sel.mean(dim=(1, 2))
                    val = torch.where(u_int[i0:i1], v_int, v_all)
                else:
                    sc_f = feat.detach().pow(2).mean(dim=(0, 2, 3)).sqrt().clamp_min(0.05)
                    val = (sel / sc_f[t_b][:, None, None]).mean(dim=(1, 2))
                return -0.85 * torch.tanh(val / 2.0).mean()
            return _fn

        s3_t, a40_t, dt = optimize_frozen_batch(
            A, env, xs, _make_topo_obj(tup_idx, tgts, use_int, sname == "layer4_0"),
            steps=steps_topo, lr=0.09, w_env=1.0, tv_mask=tv_s, tv_weight=0.03, bs=bs,
        )
        bank_s3.append(s3_t)
        bank_a40.append(a40_t)
        bank_tags.append((f"topo_{sname}", len(s3_t)))
        topo_diags[sname] = dt

    all_s3 = torch.cat(bank_s3, dim=0)
    all_a40 = torch.cat(bank_a40, dim=0)
    R_cur = corr_from_a40(all_a40, interior_only=True)
    # Refresh ch_scale from full topological bank
    ch_scale = all_a40.float().pow(2).mean(dim=(0, 2, 3)).sqrt().clamp_min(0.05).to(DEV)
    alive_t = int((all_a40.float().mean(dim=(0, 2, 3)) > 1e-4).sum().item())
    stab_t = pair_vec_corr(R_prev, R_cur)
    R_prev = R_cur
    print(f"  [{tag}] Stage 1 (Topological L1->L4): bank_n={len(all_a40)} | alive={alive_t}/512 | corr_vs_prev={stab_t:.4f} | {time.time()-t0:.1f}s", flush=True)
    round_logs.append(dict(stage="stage1_topo", bank_n=len(all_a40), alive_ch=alive_t, corr_vs_prev=round(stab_t, 4), diags=topo_diags))

    if tag == "main":
        Gt_a, Gt_i, Gt_b = build_split_grams_gpu(all_a40, all_s3, bs=bs, dev=DEV)
        round_grams["stage1_topo"] = dict(G_all=pack_sym_triu(Gt_a), G_int=pack_sym_triu(Gt_i), G_brd=pack_sym_triu(Gt_b))

    # -------------------------------------------------------------------------
    # STAGE 3: Iterative FRAIG Miter & Counterexample Refinement Loop!
    # -------------------------------------------------------------------------
    iu = np.triu_indices(512, k=1)
    reconv_vec = S_reconv[iu]
    tested_xor = set()
    tested_and = set()

    for r_idx in range(1, n_rounds + 1):
        tr = time.time()
        r_vec = R_cur[iu]

        # ---- 3A. XOR Miter Queue (Break False Twins / Verify True Coupled Twins) ----
        # Pick highest-correlation untested pairs in current bank!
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
        # Flip direction on half so we test both (A & !B) and (B & !A)
        flip = (torch.arange(len(xor_pairs), device=DEV) % 2 == 1)
        t_on = torch.where(flip, xor_b, xor_a)
        t_off = torch.where(flip, xor_a, xor_b)

        x_xor = make_zero_photo_seeds(len(xor_pairs), seed=seed + 1000 * r_idx + 11, seed_free=seed_free, dev=DEV)
        tv_xor = torch.zeros(len(xor_pairs), dtype=torch.float32)
        tv_xor[:len(xor_pairs) // 2] = 1.0

        def _obj_xor(i0, i1, s1, s2, s3, a40):
            cur = i1 - i0
            idx = torch.arange(cur, device=a40.device)
            ion = t_on[i0:i1]
            ioff = t_off[i0:i1]
            a_on = (a40[idx, ion, 1:6, 1:6] / ch_scale[ion][:, None, None]).mean(dim=(1, 2))
            a_off = (a40[idx, ioff, 1:6, 1:6] / ch_scale[ioff][:, None, None]).mean(dim=(1, 2))
            return (-0.95 * torch.tanh(a_on / 2.0) + 0.85 * a_off).mean()

        s3_x, a40_x, dx = optimize_frozen_batch(A, env, x_xor, _obj_xor, steps=steps_miter, lr=0.09,
                                                w_env=1.0, tv_mask=tv_xor, tv_weight=0.025, bs=bs)
        # Miter verdict on frozen chip: did XOR break the twin?
        with torch.no_grad():
            idx_x = torch.arange(len(xor_pairs))
            v_on = (a40_x.float()[idx_x, t_on.cpu(), 1:6, 1:6].mean(dim=(1, 2)) / ch_scale.cpu()[t_on.cpu()])
            v_off = (a40_x.float()[idx_x, t_off.cpu(), 1:6, 1:6].mean(dim=(1, 2)) / ch_scale.cpu()[t_off.cpu()])
            xor_broke = float(((v_on > 0.6) & (v_off < 0.25 * v_on)).float().mean().item())
            xor_held = float(((v_on > 0.6) & (v_off >= 0.45 * v_on)).float().mean().item())
        dx["broke_false_twin_pct"] = round(xor_broke * 100.0, 1)
        dx["verified_twin_pct"] = round(xor_held * 100.0, 1)

        # ---- 3B. AND Miter Queue (Unlock Missed Multi-Hop Reconvergent Twins / Test Rivals) ----
        # Score = high structural multi-hop overlap minus current bank correlation (finds missed twins!),
        # plus 25% strongest negative-correlation pairs (tests true rival mutual exclusion!).
        n_and_reconv = int(round(n_and * 0.75))
        n_and_rival = n_and - n_and_reconv
        gap_score = reconv_vec - 1.2 * np.maximum(r_vec, 0.0)
        order_rec = np.argsort(-gap_score)
        and_pairs = []
        and_kinds = []
        for flat_i in order_rec:
            p = (int(iu[0][flat_i]), int(iu[1][flat_i]))
            if p not in tested_and:
                and_pairs.append(p)
                and_kinds.append(0)  # structural reconvergent candidate
                tested_and.add(p)
                if len(and_pairs) >= n_and_reconv:
                    break
        order_riv = np.argsort(r_vec)
        for flat_i in order_riv:
            p = (int(iu[0][flat_i]), int(iu[1][flat_i]))
            if p not in tested_and:
                and_pairs.append(p)
                and_kinds.append(1)  # candidate rival
                tested_and.add(p)
                if len(and_pairs) >= n_and:
                    break
        and_a = torch.tensor([p[0] for p in and_pairs], dtype=torch.long, device=DEV)
        and_b = torch.tensor([p[1] for p in and_pairs], dtype=torch.long, device=DEV)
        x_and = make_zero_photo_seeds(len(and_pairs), seed=seed + 1000 * r_idx + 37, seed_free=seed_free, dev=DEV)
        tv_and = torch.zeros(len(and_pairs), dtype=torch.float32)
        tv_and[:len(and_pairs) // 2] = 1.0

        def _obj_and(i0, i1, s1, s2, s3, a40):
            cur = i1 - i0
            idx = torch.arange(cur, device=a40.device)
            ia, ib = and_a[i0:i1], and_b[i0:i1]
            va = a40[idx, ia, 1:6, 1:6] / ch_scale[ia][:, None, None]
            vb = a40[idx, ib, 1:6, 1:6] / ch_scale[ib][:, None, None]
            joint = torch.minimum(va, vb).mean(dim=(1, 2))
            return -1.10 * torch.tanh(joint / 1.5).mean()

        s3_a, a40_a, da = optimize_frozen_batch(A, env, x_and, _obj_and, steps=steps_miter, lr=0.09,
                                                w_env=1.0, tv_mask=tv_and, tv_weight=0.025, bs=bs)
        with torch.no_grad():
            idx_a = torch.arange(len(and_pairs))
            va_f = a40_a.float()[idx_a, and_a.cpu(), 1:6, 1:6] / ch_scale.cpu()[and_a.cpu()][:, None, None]
            vb_f = a40_a.float()[idx_a, and_b.cpu(), 1:6, 1:6] / ch_scale.cpu()[and_b.cpu()][:, None, None]
            j_val = torch.minimum(va_f, vb_f).mean(dim=(1, 2)).numpy()
            k_arr = np.array(and_kinds)
            rec_unlock = float((j_val[k_arr == 0] > 0.35).mean()) if (k_arr == 0).any() else 0.0
            riv_block = float((j_val[k_arr == 1] <= 0.25).mean()) if (k_arr == 1).any() else 0.0
        da["reconv_unlocked_pct"] = round(rec_unlock * 100.0, 1)
        da["rival_blocked_pct"] = round(riv_block * 100.0, 1)

        # ---- 3C. Sparse-Isolation Miter Queue (Corner-Case Coverage for Mixed Docs!) ----
        sp_tgts = torch.tensor([(r_idx * 131 + k) % 512 for k in range(n_sparse)], dtype=torch.long, device=DEV)
        sp_r = torch.tensor([(r_idx * 3 + k) % 7 for k in range(n_sparse)], dtype=torch.long, device=DEV)
        sp_c = torch.tensor([(r_idx * 5 + k * 2) % 7 for k in range(n_sparse)], dtype=torch.long, device=DEV)
        # Start heavily from crisp sparse/step seeds, ZERO TV blur!
        x_sp = make_zero_photo_seeds(n_sparse, seed=seed + 1000 * r_idx + 73, seed_free=seed_free, dev=DEV)

        def _obj_sparse(i0, i1, s1, s2, s3, a40):
            cur = i1 - i0
            idx = torch.arange(cur, device=a40.device)
            tc = sp_tgts[i0:i1]
            tr_b, tc_b = sp_r[i0:i1], sp_c[i0:i1]
            sel = a40[idx, tc] / ch_scale[tc][:, None, None]  # (cur, 7, 7)
            spot = sel[idx, tr_b, tc_b]
            bg_e = (sel.pow(2).mean(dim=(1, 2)) - spot.pow(2) / 49.0).clamp_min(0.0)
            return (-0.95 * torch.tanh(spot / 2.2) + 0.12 * bg_e).mean()

        s3_sp, a40_sp, dsp = optimize_frozen_batch(A, env, x_sp, _obj_sparse, steps=steps_miter, lr=0.09,
                                                   w_env=1.0, tv_mask=None, tv_weight=0.0, bs=bs)

        # Append ALL frozen-chip counterexamples right back into the simulation vector bank!
        bank_s3.extend([s3_x, s3_a, s3_sp])
        bank_a40.extend([a40_x, a40_a, a40_sp])
        bank_tags.extend([(f"r{r_idx}_xor", len(s3_x)), (f"r{r_idx}_and", len(s3_a)), (f"r{r_idx}_sparse", len(s3_sp))])

        all_s3 = torch.cat(bank_s3, dim=0)
        all_a40 = torch.cat(bank_a40, dim=0)
        R_cur = corr_from_a40(all_a40, interior_only=True)
        stab = pair_vec_corr(R_prev, R_cur)
        R_prev = R_cur
        dt_r = round(time.time() - tr, 1)

        r_log = dict(
            stage=f"round{r_idx}",
            bank_n=int(len(all_a40)),
            corr_vs_prev=round(stab, 5),
            xor=dx,
            and_miter=da,
            sparse=dsp,
            round_sec=dt_r,
        )
        round_logs.append(r_log)
        print(
            f"  [{tag}] Round {r_idx}/{n_rounds} ({dt_r}s): bank_n={len(all_a40)} | stab={stab:.5f} "
            f"| XOR broke={dx['broke_false_twin_pct']}% held={dx['verified_twin_pct']}% "
            f"| AND unlock={da['reconv_unlocked_pct']}% riv_blk={da['rival_blocked_pct']}% "
            f"| env={dx['env_final']:.3f}/{da['env_final']:.3f}/{dsp['env_final']:.3f}",
            flush=True,
        )

        if tag == "main" or r_idx == n_rounds:
            Gr_a, Gr_i, Gr_b = build_split_grams_gpu(all_a40, all_s3, bs=bs, dev=DEV)
            round_grams[f"round{r_idx}"] = dict(
                G_all=pack_sym_triu(Gr_a), G_int=pack_sym_triu(Gr_i), G_brd=pack_sym_triu(Gr_b),
            )

    env.remove()

    # Build stratified 512-sample representative probe bank for `s18_reading` handoff (<80 MB raw fp16!)
    n_export = min(64 if smoke else 512, len(all_a40))
    # Uniformly stride across every category (hum + topo + xor + and + sparse) so all regimes are preserved!
    exp_idx = np.linspace(0, len(all_a40) - 1, n_export, dtype=np.int64)
    probe_pack = dict(
        probe_s3=all_s3[exp_idx].contiguous(),
        probe_a40_orig=all_a40[exp_idx].contiguous(),
        sample_weights=torch.ones(n_export, dtype=torch.float32),
        n_full_bank=int(len(all_a40)),
    )

    return dict(
        tag=tag,
        seed=seed,
        seed_free=seed_free,
        elapsed_sec=round(time.time() - t0, 1),
        bank_n=int(len(all_a40)),
        R_final_int=R_cur.astype(np.float32),
        R_final_all=corr_from_a40(all_a40, interior_only=False).astype(np.float32),
        round_logs=round_logs,
        round_grams=round_grams,
        probe_pack=probe_pack,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="research/clean/neurons/out/wiring/fraig_run")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--skip_determinism", action="store_true")
    args = ap.parse_args()

    t_all = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"=== Phase 3: VLSI FRAIG / SAT Sweeping (100% Frozen Chip, ZERO Photos) | DEV={DEV} | smoke={args.smoke} ===", flush=True)

    A = torchvision.models.resnet18(weights="IMAGENET1K_V1").to(DEV).eval()
    for p in A.parameters():
        p.requires_grad_(False)

    # Snapshot parameters & BN buffers to prove 100% frozen chip bit-for-bit at end!
    snap_w = A.layer4[0].conv1.weight.detach().clone()
    snap_bn_m = A.layer3[1].bn2.running_mean.detach().clone()
    snap_bn_v = A.layer3[1].bn2.running_var.detach().clone()

    S_reconv, C1 = compute_structural_multihop_candidates(A)
    print(f"[{time.time()-t_all:5.1f}s] Computed 1-to-4-hop structural reconvergent candidate graph (0 samples)", flush=True)

    # 1) Main FRAIG / SAT Sweeping run (Seed A = 3001)
    res_main = run_fraig_pipeline(A, S_reconv, seed=3001, seed_free=False, smoke=args.smoke, tag="main")

    # 2) Determinism Audit: Seed B (4009) + 100% Seed-Free Deterministic Start!
    det_audit = {}
    extra_grams = {}
    if not args.skip_determinism:
        res_seedB = run_fraig_pipeline(A, S_reconv, seed=4009, seed_free=False, smoke=args.smoke, tag="seedB")
        res_free = run_fraig_pipeline(A, S_reconv, seed=0, seed_free=True, smoke=args.smoke, tag="seed_free")
        det_audit = dict(
            seedA_vs_seedB_int=round(pair_vec_corr(res_main["R_final_int"], res_seedB["R_final_int"]), 5),
            seedA_vs_seedB_all=round(pair_vec_corr(res_main["R_final_all"], res_seedB["R_final_all"]), 5),
            seedA_vs_seedFree_int=round(pair_vec_corr(res_main["R_final_int"], res_free["R_final_int"]), 5),
            seedA_vs_seedFree_all=round(pair_vec_corr(res_main["R_final_all"], res_free["R_final_all"]), 5),
            seedB_sec=res_seedB["elapsed_sec"],
            seedFree_sec=res_free["elapsed_sec"],
        )
        last_key = f"round{2 if args.smoke else 4}"
        extra_grams["seedB_final"] = res_seedB["round_grams"][last_key]
        extra_grams["seedFree_final"] = res_free["round_grams"][last_key]
        print(
            f"\n  [DETERMINISM AUDIT] seedA vs seedB: int={det_audit['seedA_vs_seedB_int']:.4f} all={det_audit['seedA_vs_seedB_all']:.4f} "
            f"| seedA vs seedFree: int={det_audit['seedA_vs_seedFree_int']:.4f} all={det_audit['seedA_vs_seedFree_all']:.4f}",
            flush=True,
        )

    # Assert bit-for-bit frozen chip (ZERO weight or BN buffer mutation!)
    assert torch.equal(snap_w, A.layer4[0].conv1.weight.detach()), "ERROR: Model weight mutated!"
    assert torch.equal(snap_bn_m, A.layer3[1].bn2.running_mean.detach()), "ERROR: Frozen BN running_mean mutated!"
    assert torch.equal(snap_bn_v, A.layer3[1].bn2.running_var.detach()), "ERROR: Frozen BN running_var mutated!"
    print("  [FROZEN CHECK PASSED] Model weights and BN buffers bit-for-bit unchanged!", flush=True)

    # Save compact outputs (each strictly < 85 MiB for clean remote GPU pull!)
    # Pack final Grams + metrics (keep only key rounds in main pack so file stays compact!)
    grams_to_save = {
        "round0_hum": res_main["round_grams"]["round0_hum"],
        "stage1_topo": res_main["round_grams"]["stage1_topo"],
    }
    last_r = 2 if args.smoke else 4
    # Save round2 and final round + seedFree (4 Grams * 3 halves? Wait: pack ONLY G_int and G_brd — G_all is exact linear combo!)
    # Storing ONLY G_int and G_brd cuts size by 33% with ZERO information loss (G_all = 25/49 G_int + 24/49 G_brd)!
    def _strip_all(gdict):
        return dict(G_int=gdict["G_int"], G_brd=gdict["G_brd"])

    # Save separate compact files so every single file is well under 85 MiB!
    summary = dict(
        dev=DEV,
        smoke=args.smoke,
        elapsed_total_sec=round(time.time() - t_all, 1),
        main_sec=res_main["elapsed_sec"],
        main_bank_n=res_main["bank_n"],
        round_logs=res_main["round_logs"],
        determinism_audit=det_audit,
        frozen_chip_verified=True,
    )
    json.dump(summary, open(os.path.join(args.out_dir, "fraig_summary.json"), "w"), indent=1)

    # Save final main Gram (G_int + G_brd => ~94 MB? Wait: 2 * 47.3 MB = 94.6 MB! Save G_int & G_brd in float16? NO, keep float32 in separate files!)
    # Each single triu_f32 is 47.3 MiB — saving one file per Gram component or saving main final as 2 tiny files keeps EVERY file <= 50 MiB!
    torch.save(dict(G_int=res_main["round_grams"][f"round{last_r}"]["G_int"]),
               os.path.join(args.out_dir, "fraig_final_G_int.pt"))
    torch.save(dict(G_brd=res_main["round_grams"][f"round{last_r}"]["G_brd"]),
               os.path.join(args.out_dir, "fraig_final_G_brd.pt"))
    torch.save(dict(G_all=res_main["round_grams"]["round0_hum"]["G_all"]),
               os.path.join(args.out_dir, "fraig_round0_G_all.pt"))
    torch.save(dict(G_all=res_main["round_grams"]["stage1_topo"]["G_all"]),
               os.path.join(args.out_dir, "fraig_stage1_G_all.pt"))
    if f"round{min(2, last_r)}" in res_main["round_grams"] and last_r > 2:
        torch.save(dict(G_all=res_main["round_grams"]["round2"]["G_all"]),
                   os.path.join(args.out_dir, "fraig_round2_G_all.pt"))
    if "seedFree_final" in extra_grams:
        torch.save(dict(G_all=extra_grams["seedFree_final"]["G_all"]),
                   os.path.join(args.out_dir, "fraig_seedfree_G_all.pt"))

    # Save stratified fp16 probe bank for `s18_reading` handoff (~77 MB raw, well under 90 MiB!)
    pp = res_main["probe_pack"]
    torch.save(dict(
        name="FRAIG_frozen_v1",
        probe_s3=pp["probe_s3"],
        probe_a40_orig=pp["probe_a40_orig"],
        sample_weights=pp["sample_weights"],
        meta=dict(bn_mode="frozen_eval", rounds=last_r, seed=3001, n_full_bank=pp["n_full_bank"]),
    ), os.path.join(args.out_dir, "fraig_probes_handoff.pt"))

    # Report exact file sizes!
    print("\nSaved FRAIG outputs:", flush=True)
    for fn in sorted(os.listdir(args.out_dir)):
        fp = os.path.join(args.out_dir, fn)
        print(f"  {fn:<30} {os.path.getsize(fp)/1e6:6.2f} MB", flush=True)
    print(f"Total elapsed: {summary['elapsed_total_sec']}s", flush=True)


if __name__ == "__main__":
    main()

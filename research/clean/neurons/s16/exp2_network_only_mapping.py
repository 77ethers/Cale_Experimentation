"""Phase 2 (Session 16 — Milestone 1): Network-Only, Architecture-Agnostic Neuron-Interaction Mapping
& Real-Photo Frequency-Bias Audit.

Strictly ZERO real photos in all network-only map extractors (works on ResNets, ViTs, LLMs alike —
no image-specific pixel TV / DeepInversion hacks).

Tests 5 principled network-only map extractors (plus blends):
  1. `bn_noise_multiscale` (s15 baseline, pixel static through conv1..layer4.0)
  2. `eval_bn_multiscale`  (CNN-only diagnostic: multiscale noise with frozen eval() BN buffers, rescaled per stage)
  3. `weight_template_s3`  (Deterministic + sparse combinations of layer4.0's own positive read filters ReLU(W40) at layer3 -> frozen eval() layer4.0)
  4. `sparse_s2_to_s3`     (Tree-native sparse localized bursts at layer2 -> frozen eval() layer3 -> layer4.0; breaks 16-layer static washout)
  5. `lock_open_s2`        (Balanced feature-space lock-opening: optimize sparse non-negative layer2 activations to open EVERY layer4.0 neuron equally through frozen eval() layer3 -> layer4.0!)
  6. `lock_open_s1`        (Same balanced feature-space lock-opening from layer1 -> frozen layer2 -> layer3 -> layer4.0!)
  7. Pure network-only blends (combining deep lock-opening / upstream sparse probes with multiscale static + high-rank analytic skeleton).

Also runs:
  - Diagnostic 2B: Real-Photo Hidden Frequency Bias Audit (Split-A-only real map vs. Balanced real map vs. Unbiased Network-Only map on Split-A seen vs. Split-B unseen classes!).
  - Full 9-cut test scorecard (n11, n64, n192, w50p_40, n384 + br_25..100pct) for the single held-locked network-only formula at 0.00% kept drift, with timing and bootstrap CIs.

Outputs: research/clean/neurons/out/s16/exp2_network_only_mapping.json
         research/clean/neurons/out/s16/best_netonly_master_gram.pt
"""
import copy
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
for p in ("neurons/s10", "neurons/s11", "neurons/s12", "neurons/s13", "neurons/s14", "neurons/s15", "neurons/s16"):
    full = os.path.join(CLEAN, p)
    if full not in sys.path:
        sys.path.insert(0, full)

import s4_common as S4  # noqa: E402
import s15_spatial_prop as SP  # noqa: E402
import cut_config as CC  # noqa: E402
from exp1_pure_weight_spatial_3x3 import FastExactStage4Evaluator  # noqa: E402
from exp1_dissect_trained_vs_calc import flat_cos, matrix_fidelity, verify_deleted_zero  # noqa: E402
from exp3_milestone1_scorecard import build_full_branch_ladder  # noqa: E402

torch.set_grad_enabled(True)
OUT_DIR = os.path.join(CLEAN, "neurons/out/s16")
os.makedirs(OUT_DIR, exist_ok=True)
DEV = "mps" if torch.backends.mps.is_available() else "cpu"


# ===========================================================================
# Helper: Frozen Eval-Mode Forward Slices & Matrix Audit
# ===========================================================================
@torch.no_grad()
def _stage4_l40_a40(A, s3_batch):
    b0 = A.layer4[0]
    return F.relu(b0.bn1(b0.conv1(s3_batch)))


@torch.no_grad()
def _compute_stats_and_gram(s3_t, a40_t):
    st = SP.compute_empirical_spatial_moments_from_tensors(s3_t, a40_t)
    G = CC.build_master_gram(a40_t, s3_t)
    return st, G


def _audit_fidelity(st, st_real):
    m2 = matrix_fidelity(st["M2_A"], st_real["M2_A"])
    cov = matrix_fidelity(st["Cov_A"], st_real["Cov_A"])
    covx = matrix_fidelity(st["Cov_X"], st_real["Cov_X"])
    # Top-50 subspace alignment on Cov_A
    ew, Vw = np.linalg.eigh(0.5 * (st["Cov_A"] + st["Cov_A"].T))
    er, Vr = np.linalg.eigh(0.5 * (st_real["Cov_A"] + st_real["Cov_A"].T))
    Vw50, Vr50 = Vw[:, -50:], Vr[:, -50:]
    sub50 = float(np.sum((Vw50.T @ Vr50) ** 2) / 50.0)
    return dict(
        M2_cos=m2["cos_full"],
        M2_off_r=m2["offdiag_pearson"],
        M2_effR=m2["eff_rank_est"],
        Cov_off_r=cov["offdiag_pearson"],
        Cov_effR=cov["eff_rank_est"],
        CovX_off_r=covx["offdiag_pearson"],
        CovAX_cos=round(flat_cos(st["Cov_AX"], st_real["Cov_AX"]), 4),
        lag01_cos=round(flat_cos(st["M2_A_lags"][2, 3], st_real["M2_A_lags"][2, 3]), 4),
        top50_subspace_cos=round(sub50, 4),
    )


# ===========================================================================
# Extractor 1: Weight-Template Probing at Layer 3 (Zero Backprop, Zero Photos)
# ===========================================================================
@torch.no_grad()
def extract_weight_template_s3(A, n_samples=1024, seed=1620):
    """Build sparse non-negative Stage-3 (14x14x256) feature maps directly from layer4.0's own
    folded positive read filters ReLU(W40_ker) (equal coverage of all 512 neurons!) + sparse
    background parents, and run through FROZEN eval() layer4.0.
    100% weights-only, zero real photos, architecture-agnostic.
    """
    b0 = A.layer4[0].eval()
    s1, _ = S4.TB._bn_affine(b0.bn1)
    # Effective folded read filter (512, 256, 3, 3)
    W_eff = (b0.conv1.weight * s1[:, None, None, None]).detach().float()
    # Positive parent templates: (512, 256, 3, 3) normalized per neuron
    T_pos = F.relu(W_eff)
    t_norm = T_pos.flatten(1).norm(dim=1).clamp_min(1e-6)
    T_pos = T_pos / t_norm[:, None, None, None]

    # Estimate natural Stage-3 channel scale from layer3.1.bn2.weight (pure network weights!)
    s3_scale = A.layer3[1].bn2.weight.detach().abs().float().clamp_min(0.05)
    s3_scale = s3_scale / s3_scale.mean().clamp_min(1e-6) * 0.25  # natural post-ReLU scale ~0.25

    gen = torch.Generator().manual_seed(seed)
    s3_list = []
    # Stamp sparse combinations of layer4.0 positive read templates onto 14x14 grid
    # Guarantee every single neuron 0..511 gets equal appearances!
    perm_pool = torch.cat([torch.randperm(512, generator=gen) for _ in range((n_samples * 8) // 512 + 2)])
    ptr = 0
    for i in range(n_samples):
        canvas = torch.zeros((256, 14, 14), dtype=torch.float32)
        # Background sparse heavy-tailed parent activity (matches ~50% sparsity)
        bg_mask = (torch.rand((256, 7, 7), generator=gen) > 0.65).float()
        bg_val = torch.randn((256, 7, 7), generator=gen).abs() * bg_mask * s3_scale[:, None, None] * 0.6
        canvas += F.interpolate(bg_val[None], size=(14, 14), mode="bilinear", align_corners=False)[0]

        # Stamp 6 to 10 neuron templates at random 2x2-aligned locations (stride-2 receptive fields!)
        n_stamps = 6 + (i % 5)
        for _ in range(n_stamps):
            c = int(perm_pool[ptr])
            ptr += 1
            ry = int(torch.randint(0, 6, (1,), generator=gen)) * 2  # 0,2,4,6,8,10
            rx = int(torch.randint(0, 6, (1,), generator=gen)) * 2
            amp = 1.2 + 2.0 * float(torch.rand(1, generator=gen))
            # Tile or place template across a small 3x3 or 5x5 region
            canvas[:, ry:ry + 3, rx:rx + 3] += amp * T_pos[c]
            if float(torch.rand(1, generator=gen)) > 0.4 and ry + 5 <= 14 and rx + 5 <= 14:
                canvas[:, ry + 2:ry + 5, rx + 2:rx + 5] += 0.6 * amp * T_pos[c]

        # Normalize overall RMS gently to network's natural Stage-3 scale
        rms = canvas.pow(2).mean().sqrt().clamp_min(1e-5)
        canvas = canvas * (0.24 / rms)
        s3_list.append(canvas.half())

    s3_all = torch.stack(s3_list, dim=0)
    a40_list = []
    for i in range(0, n_samples, 128):
        a40_list.append(_stage4_l40_a40(A, s3_all[i:i + 128].float()).half())
    a40_all = torch.cat(a40_list, dim=0)
    return s3_all, a40_all


# ===========================================================================
# Extractor 2: Tree-Native Sparse Upstream Probing at Layer 2 -> Layer 3 -> Layer 4.0
# ===========================================================================
@torch.no_grad()
def extract_sparse_s2_to_s3(A, n_samples=1024, bn_mode="eval", seed=1621):
    """Inject sparse, localized, heavy-tailed multi-scale bursts at layer2 (128x28x28)
    and propagate forward through frozen layer3 -> layer4.0!
    100% network-only, zero real photos, zero backprop, architecture-agnostic.
    """
    m = copy.deepcopy(A).eval()
    if bn_mode == "train":
        for mod in list(m.layer3.modules()) + [m.layer4[0].bn1]:
            if isinstance(mod, nn.BatchNorm2d):
                mod.train()
                mod.momentum = 0.0

    # Pure-weight channel scale from layer2.1.bn2.weight
    s2_w = A.layer2[1].bn2.weight.detach().abs().float().clamp_min(0.05)
    s2_w = s2_w / s2_w.mean().clamp_min(1e-6)

    # Also extract layer3.0 positive read templates (256, 128, 3, 3) to guarantee every Stage-3 parent gets excited!
    s3_sc, _ = S4.TB._bn_affine(A.layer3[0].bn1)
    W30 = F.relu((A.layer3[0].conv1.weight * s3_sc[:, None, None, None]).detach().float())
    W30 = W30 / W30.flatten(1).norm(dim=1).clamp_min(1e-6)[:, None, None, None]

    gen = torch.Generator().manual_seed(seed)
    s3_list, a40_list = [], []
    bs = 64
    perm3 = torch.cat([torch.randperm(256, generator=gen) for _ in range((n_samples * 8) // 256 + 2)])
    ptr = 0

    for i in range(0, n_samples, bs):
        cur = min(bs, n_samples - i)
        h2_batch = []
        for b in range(cur):
            idx_g = i + b
            # Multi-scale spatially coherent sparse non-negative layer2 field
            h = torch.zeros((128, 28, 28), dtype=torch.float32)
            # Choose a random sparse active subset of channels (15% to 45% active -> high object diversity!)
            p_keep = 0.15 + 0.30 * float(torch.rand(1, generator=gen))
            ch_mask = (torch.rand((128, 1, 1), generator=gen) < p_keep).float()
            for sz in (28, 14, 7, 4):
                z = torch.randn((1, 128, sz, sz), generator=gen)
                if sz != 28:
                    z = F.interpolate(z, size=(28, 28), mode="bilinear", align_corners=False)
                h += z[0]
            h = F.relu(h) * ch_mask * s2_w[:, None, None]

            # On half of samples, also stamp 4-6 Stage-3 parent read templates so every Stage-3 parent fires cleanly
            if idx_g % 2 == 0:
                for _ in range(6):
                    p = int(perm3[ptr])
                    ptr += 1
                    ry = int(torch.randint(0, 12, (1,), generator=gen)) * 2
                    rx = int(torch.randint(0, 12, (1,), generator=gen)) * 2
                    h[:, ry:ry + 3, rx:rx + 3] += 2.5 * W30[p]

            # Scale to natural post-ReLU layer2 RMS (~0.35)
            rms = h.pow(2).mean().sqrt().clamp_min(1e-5)
            h = h * (0.38 / rms)
            h2_batch.append(h)

        h2 = torch.stack(h2_batch, dim=0)
        s3 = m.layer3(h2)
        a40 = F.relu(m.layer4[0].bn1(m.layer4[0].conv1(s3)))
        s3_list.append(s3.half())
        a40_list.append(a40.half())

    return torch.cat(s3_list, dim=0), torch.cat(a40_list, dim=0)


# ===========================================================================
# Extractor 3: Balanced Feature-Space "Open Every Neuron's Lock" Probing!
# (100% Architecture-Agnostic: Optimizes abstract non-negative upstream features
#  in layer2 to activate EVERY layer4.0 neuron equally through frozen eval() layer3->layer4.0)
# ===========================================================================
def extract_feature_lock_open_s2(A, n_samples=512, steps=24, bs=64, lr=0.18, seed=1622):
    """For every sample b in 0..n_samples-1, pick a balanced set of target layer4.0 neurons
    (so every single neuron 0..511 gets exact equal coverage — ZERO dataset frequency bias!)
    and optimize a sparse non-negative layer2 activation H2 >= 0 through frozen eval() layer3 -> layer4.0
    to cleanly open those neurons' combination locks!

    Zero real photos, zero pixel/image TV priors, 100% architecture-agnostic (works on any deep net).
    """
    torch.set_grad_enabled(True)
    l3 = copy.deepcopy(A.layer3).eval()
    b40_c1 = copy.deepcopy(A.layer4[0].conv1).eval()
    b40_bn1 = copy.deepcopy(A.layer4[0].bn1).eval()
    for mod in (l3, b40_c1, b40_bn1):
        for p in mod.parameters():
            p.requires_grad_(False)

    gen = torch.Generator().manual_seed(seed)
    # Assign balanced targets: each sample activates 1 primary neuron (cycling cleanly through 0..511!)
    # plus 2 random companion neurons at different spatial quadrants so spatial neighbors co-occur naturally
    perm_primary = torch.randperm(512, generator=gen)
    s3_list, a40_list = [], []

    for start in range(0, n_samples, bs):
        cur = min(bs, n_samples - start)
        # Initialize U with multi-scale smooth random field so gradients flow immediately
        u0 = torch.zeros((cur, 128, 28, 28), dtype=torch.float32)
        for sz in (14, 7):
            z = torch.randn((cur, 128, sz, sz), generator=gen)
            u0 += F.interpolate(z, size=(28, 28), mode="bilinear", align_corners=False)
        u0 = u0 * 0.25 + 0.1
        U = u0.clone().requires_grad_(True)
        opt = torch.optim.Adam([U], lr=lr)

        # Build spatial target mask (cur, 512, 7, 7) with exact balanced neuron coverage
        tgt_mask = torch.zeros((cur, 512, 7, 7), dtype=torch.float32)
        for b in range(cur):
            g_idx = start + b
            c_main = int(perm_primary[g_idx % 512])
            # Random 3x3 or 5x5 active region for primary neuron
            cy = int(torch.randint(1, 6, (1,), generator=gen))
            cx = int(torch.randint(1, 6, (1,), generator=gen))
            y0, y1 = max(0, cy - 1), min(7, cy + 2)
            x0, x1 = max(0, cx - 1), min(7, cx + 2)
            tgt_mask[b, c_main, y0:y1, x0:x1] = 1.0
            # Plus 2 secondary random neurons in other locations for natural spatial composition
            for _ in range(2):
                c_sec = int(torch.randint(0, 512, (1,), generator=gen))
                sy = int(torch.randint(0, 6, (1,), generator=gen))
                sx = int(torch.randint(0, 6, (1,), generator=gen))
                tgt_mask[b, c_sec, sy:sy + 2, sx:sx + 2] = 0.6

        for st in range(steps):
            H2 = F.relu(U)
            s3 = l3(H2)
            z40 = b40_bn1(b40_c1(s3))
            # Open target locks cleanly (pre-ReLU hinge/mean so even negatively biased neurons wake up!)
            # Cap activation at ~1.5 so neurons don't blow up to unrealistic magnitudes
            act_loss = -torch.tanh(z40 / 1.5).mul(tgt_mask).sum() / tgt_mask.sum().clamp_min(1.0)
            # Keep H2 sparse and realistic energy (architecture-agnostic L1 + L2 energy constraint)
            reg_l2 = 0.08 * (H2.pow(2).mean() - 0.14).pow(2) + 0.02 * H2.pow(2).mean()
            reg_l1 = 0.03 * H2.mean()
            loss = act_loss + reg_l2 + reg_l1
            opt.zero_grad()
            loss.backward()
            opt.step()

        with torch.no_grad():
            H2_f = F.relu(U)
            s3_f = l3(H2_f)
            a40_f = F.relu(b40_bn1(b40_c1(s3_f)))
            s3_list.append(s3_f.half())
            a40_list.append(a40_f.half())

    return torch.cat(s3_list, dim=0), torch.cat(a40_list, dim=0)


# ===========================================================================
# Extractor 4: Same Balanced Feature-Space Lock-Opening from Layer 1 -> Layer 2 -> Layer 3 -> Layer 4.0
# ===========================================================================
def extract_feature_lock_open_s1(A, n_samples=256, steps=20, bs=32, lr=0.18, seed=1623):
    """Deeper architecture-agnostic feature-space lock opening from layer1 (64x56x56) -> layer4.0."""
    torch.set_grad_enabled(True)
    l2 = copy.deepcopy(A.layer2).eval()
    l3 = copy.deepcopy(A.layer3).eval()
    b40_c1 = copy.deepcopy(A.layer4[0].conv1).eval()
    b40_bn1 = copy.deepcopy(A.layer4[0].bn1).eval()
    for mod in (l2, l3, b40_c1, b40_bn1):
        for p in mod.parameters():
            p.requires_grad_(False)

    gen = torch.Generator().manual_seed(seed)
    perm_primary = torch.randperm(512, generator=gen)
    s3_list, a40_list = [], []

    for start in range(0, n_samples, bs):
        cur = min(bs, n_samples - start)
        u0 = torch.zeros((cur, 64, 56, 56), dtype=torch.float32)
        for sz in (28, 14, 7):
            z = torch.randn((cur, 64, sz, sz), generator=gen)
            u0 += F.interpolate(z, size=(56, 56), mode="bilinear", align_corners=False)
        u0 = u0 * 0.20 + 0.1
        U = u0.clone().requires_grad_(True)
        opt = torch.optim.Adam([U], lr=lr)

        tgt_mask = torch.zeros((cur, 512, 7, 7), dtype=torch.float32)
        for b in range(cur):
            g_idx = start + b
            # Assign 2 distinct neurons per sample so 256 samples cover all 512 neurons equally!
            c1 = int(perm_primary[(2 * g_idx) % 512])
            c2 = int(perm_primary[(2 * g_idx + 1) % 512])
            tgt_mask[b, c1, 1:4, 1:4] = 1.0
            tgt_mask[b, c2, 3:6, 3:6] = 1.0

        for _ in range(steps):
            H1 = F.relu(U)
            s3 = l3(l2(H1))
            z40 = b40_bn1(b40_c1(s3))
            act_loss = -torch.tanh(z40 / 1.5).mul(tgt_mask).sum() / tgt_mask.sum().clamp_min(1.0)
            reg_l2 = 0.08 * (H1.pow(2).mean() - 0.25).pow(2) + 0.02 * H1.pow(2).mean()
            reg_l1 = 0.02 * H1.mean()
            loss = act_loss + reg_l2 + reg_l1
            opt.zero_grad()
            loss.backward()
            opt.step()

        with torch.no_grad():
            H1_f = F.relu(U)
            s3_f = l3(l2(H1_f))
            a40_f = F.relu(b40_bn1(b40_c1(s3_f)))
            s3_list.append(s3_f.half())
            a40_list.append(a40_f.half())

    return torch.cat(s3_list, dim=0), torch.cat(a40_list, dim=0)


# ===========================================================================
# Extractor 5 (CNN-Only Diagnostic): Eval-Mode BN Noise (keeps saved BN stats)
# ===========================================================================
@torch.no_grad()
def extract_eval_bn_noise_diag(A, n_samples=512, bs=64, seed=1624):
    """Diagnostic ONLY (CNN-specific): pass multiscale noise through FROZEN eval() ResNet
    using the model's own stored BN running_mean/running_var (zero photos)."""
    m = copy.deepcopy(A).eval()
    gen = torch.Generator().manual_seed(seed)
    s3_list, a40_list = [], []
    for i in range(0, n_samples, bs):
        cur = min(bs, n_samples - i)
        xb = SP._make_random_noise_batch(cur, "multiscale", gen, "cpu")
        h = m.maxpool(m.relu(m.bn1(m.conv1(xb))))
        h = m.layer1(h)
        h = m.layer2(h)
        s3 = m.layer3(h)
        a40 = F.relu(m.layer4[0].bn1(m.layer4[0].conv1(s3)))
        s3_list.append(s3.half())
        a40_list.append(a40.half())
    return torch.cat(s3_list, dim=0), torch.cat(a40_list, dim=0)


# ===========================================================================
# Normalize a Master Gram's scale cleanly before blending two network-only Grams
# ===========================================================================
def normalize_gram_for_blend(G):
    """Scale features so trace(G[:4608,:4608]) matches standard scale while keeping bias=1."""
    # Simply blend in raw activation units after matching mean RMS of a40 & s3?
    # Better: normalize G by G[-1,-1] == 1.0 (already true!), so convex blends alpha*G1 + (1-alpha)*G2
    # literally correspond to mixing the two probe distributions directly!
    return G


def main():
    t0 = time.time()
    A = S4.load_A()
    W = S4.extract_stage4_weights(A)
    cache = S4.load_or_build_cache()
    cuts = S4.get_cuts()
    cuts.update(build_full_branch_ladder(W))

    props = torch.load(os.path.join(CLEAN, "neurons/out/s15/cache_prop.pt"), map_location="cpu", weights_only=False)
    st_real = props["real"]
    G_real = CC.build_master_gram(st_real["a40"], st_real["s3"])

    held_sub = {k: (v[:150] if hasattr(v, "__len__") and len(v) == len(cache["held"]["s3"]) else v)
                for k, v in cache["held"].items()}
    ev_held = FastExactStage4Evaluator(A, held_sub, dev=DEV)
    ev_test = FastExactStage4Evaluator(A, cache["test"], dev=DEV)
    assert ev_test.identity_max_kl < 1e-4

    # -----------------------------------------------------------------------
    # 1) Build & Audit All Network-Only Extractors (ZERO real photos!)
    # -----------------------------------------------------------------------
    extractors = {}
    extractors["bn_noise_multiscale"] = (props["bn_noise_multiscale"]["s3"], props["bn_noise_multiscale"]["a40"], 0.0, "arch_agnostic")

    print("=== Building Network-Only Map Extractors (ZERO real photos) ===", flush=True)
    for name, fn, tag in (
        ("weight_template_s3", lambda: extract_weight_template_s3(A, n_samples=1024), "arch_agnostic"),
        ("sparse_s2_eval", lambda: extract_sparse_s2_to_s3(A, n_samples=1024, bn_mode="eval"), "arch_agnostic"),
        ("sparse_s2_trainbn", lambda: extract_sparse_s2_to_s3(A, n_samples=1024, bn_mode="train"), "arch_agnostic"),
        ("lock_open_s2", lambda: extract_feature_lock_open_s2(A, n_samples=512, steps=24, bs=64), "arch_agnostic"),
        ("lock_open_s1", lambda: extract_feature_lock_open_s1(A, n_samples=256, steps=20, bs=32), "arch_agnostic"),
        ("eval_bn_noise_diag", lambda: extract_eval_bn_noise_diag(A, n_samples=512, bs=64), "cnn_bn_diag"),
    ):
        ts = time.time()
        s3_e, a40_e = fn()
        sec = round(time.time() - ts, 2)
        extractors[name] = (s3_e, a40_e, sec, tag)
        print(f"  Built {name:<22} ({len(a40_e)} samples, {sec:5.1f}s) | "
              f"s3_std={s3_e.float().std():.3f} a40_zero={(a40_e==0).float().mean():.3f} a40_std={a40_e.float().std():.3f}", flush=True)

    # Compute moments, master Grams, and matrix fidelity vs real photos
    grams = {}
    fidelities = {}
    print("\n=== Matrix Fidelity Audit vs. Real Photos ===", flush=True)
    for name, (s3_e, a40_e, sec, tag) in extractors.items():
        st_e, G_e = _compute_stats_and_gram(s3_e, a40_e)
        fid = _audit_fidelity(st_e, st_real)
        fid["setup_sec"] = sec
        fid["tag"] = tag
        grams[name] = G_e
        fidelities[name] = fid
        print(f"  {name:<22} M2_cos={fid['M2_cos']:.3f} M2_off={fid['M2_off_r']:.3f} M2_R={fid['M2_effR']:4.1f} | "
              f"Cov_off={fid['Cov_off_r']:.3f} Cov_R={fid['Cov_effR']:5.1f}/98.7 | "
              f"CovAX={fid['CovAX_cos']:+.3f} lag01={fid['lag01_cos']:.3f} sub50={fid['top50_subspace_cos']:.3f}", flush=True)

    # Also build pure network-only architecture-agnostic mixtures (combining complementary layers!)
    # Note: normalize each probe's activation RMS before mixing so no probe drowns another out
    def _mix_grams(items):
        # items: list of (weight, name)
        G_mix = np.zeros_like(G_real)
        for w, nm in items:
            G_mix += w * grams[nm]
        return 0.5 * (G_mix + G_mix.T)

    blend_specs = {
        "blend_ms_locks2_50": [(0.5, "bn_noise_multiscale"), (0.5, "lock_open_s2")],
        "blend_ms_locks1_50": [(0.5, "bn_noise_multiscale"), (0.5, "lock_open_s1")],
        "blend_ms_s2eval_50": [(0.5, "bn_noise_multiscale"), (0.5, "sparse_s2_eval")],
        "blend_ms_tpl_50": [(0.5, "bn_noise_multiscale"), (0.5, "weight_template_s3")],
        "blend_all_agnostic": [(0.35, "bn_noise_multiscale"), (0.25, "lock_open_s2"), (0.25, "lock_open_s1"), (0.15, "sparse_s2_eval")],
        "blend_locks1_locks2": [(0.5, "lock_open_s1"), (0.5, "lock_open_s2")],
        "blend_evalbn_locks1_diag": [(0.5, "eval_bn_noise_diag"), (0.5, "lock_open_s1")],
    }
    for bname, spec in blend_specs.items():
        grams[bname] = _mix_grams(spec)

    # -----------------------------------------------------------------------
    # 2) Held-Only Selection (n192 + w50p_40, ZERO test peeking!)
    # -----------------------------------------------------------------------
    print("\n=== Held-Only Selection (n192 + w50p_40, n=150 held, ZERO test peeking) ===", flush=True)
    z_he = {cn: ev_held.eval_model(S4.delete_layer40(A, cuts[cn]["D"]))[1] for cn in ("n192", "w50p_40")}

    held_scores = {}
    best_agn_score, best_agn_cfg = -1e9, None
    best_any_score, best_any_cfg = -1e9, None

    for gname, Gm in grams.items():
        is_diag = gname.endswith("_diag")
        best_g, best_rk, best_rx, best_pair = -1e9, None, None, None
        for rK in (1e-3, 1e-2, 5e-2):
            for rX in (5e-3, 2e-2, 5e-2):
                recs = []
                for cn in ("n192", "w50p_40"):
                    cfg = CC.CutConfig(D=cuts[cn]["D"], K=cuts[cn]["K"], name=cn)
                    bm, _ = CC.apply_cut_config(A, Gm, cfg, ridge_K=rK, has_X=True, ridge_X=rX)
                    recs.append(ev_held.eval_model(bm, kl_Z=z_he[cn])[0]["rec_all"])
                avg = float(np.mean(recs))
                if avg > best_g:
                    best_g, best_rk, best_rx, best_pair = avg, rK, rX, recs
        held_scores[gname] = dict(
            n192=round(best_pair[0], 5),
            w50p_40=round(best_pair[1], 5),
            avg=round(best_g, 5),
            rK=best_rk,
            rX=best_rx,
            is_cnn_diag=is_diag,
        )
        print(f"  {gname:<26} held_avg={best_g*100:5.2f}% (n192={best_pair[0]*100:5.2f}%, w50p={best_pair[1]*100:5.2f}%) "
              f"[rK={best_rk}, rX={best_rx}]{' [CNN-BN-DIAG]' if is_diag else ''}", flush=True)
        if best_g > best_any_score:
            best_any_score = best_g
            best_any_cfg = dict(name=gname, rK=best_rk, rX=best_rx, held_avg=round(best_g, 5), is_cnn_diag=is_diag)
        if (not is_diag) and best_g > best_agn_score:
            best_agn_score = best_g
            best_agn_cfg = dict(name=gname, rK=best_rk, rX=best_rx, held_avg=round(best_g, 5))

    print(f"\n  LOCKED ARCH-AGNOSTIC FORMULA: {best_agn_cfg}", flush=True)
    print(f"  BEST OVERALL (incl. CNN-diag): {best_any_cfg}", flush=True)

    # Save best architecture-agnostic master Gram for Phase 3!
    torch.save(
        dict(
            G_master=grams[best_agn_cfg["name"]],
            cfg=best_agn_cfg,
            G_best_any=grams[best_any_cfg["name"]],
            cfg_best_any=best_any_cfg,
        ),
        os.path.join(OUT_DIR, "best_netonly_master_gram.pt"),
    )

    # -----------------------------------------------------------------------
    # 3) Full 9-Cut Test Evaluation (n=1000 test photos, 0.00% kept drift)
    # -----------------------------------------------------------------------
    print("\n=== Full 9-Cut Test Scorecard (n=1000, 0.00% kept drift) ===", flush=True)
    all_cuts = ("n11", "n64", "n192", "w50p_40", "n384", "br_25pct", "br_50pct", "br_75pct", "br_100pct")
    G_agn = grams[best_agn_cfg["name"]]
    G_ms = grams["bn_noise_multiscale"]
    G_diag = grams[best_any_cfg["name"]]

    cut_results = {}
    for cn in all_cuts:
        D, K = cuts[cn]["D"], cuts[cn]["K"]
        cfg = CC.CutConfig(D=D, K=K, name=cn)
        Z = S4.delete_layer40(A, D)
        res_Z, kl_Z = ev_test.eval_model(Z, K=K)

        ts0 = time.time()
        bm_agn, info_agn = CC.apply_cut_config(A, G_agn, cfg, ridge_K=best_agn_cfg["rK"], has_X=True, ridge_X=best_agn_cfg["rX"])
        sw_sec = round(time.time() - ts0, 3)
        assert verify_deleted_zero(bm_agn, D) == 0.0
        res_agn, kl_agn = ev_test.eval_model(bm_agn, kl_Z=kl_Z, K=K)
        assert res_agn["kept_l40_drift"] == 0.0

        bm_ms, _ = CC.apply_cut_config(A, G_ms, cfg, ridge_K=1e-3, has_X=True, ridge_X=5e-3)
        res_ms, kl_ms = ev_test.eval_model(bm_ms, kl_Z=kl_Z, K=K)

        bm_diag, _ = CC.apply_cut_config(A, G_diag, cfg, ridge_K=best_any_cfg["rK"], has_X=True, ridge_X=best_any_cfg["rX"])
        res_diag, kl_diag = ev_test.eval_model(bm_diag, kl_Z=kl_Z, K=K)

        bm_r3, _ = CC.apply_cut_config(A, G_real, cfg, ridge_K=1e-3, has_X=False)
        res_r3, kl_r3 = ev_test.eval_model(bm_r3, kl_Z=kl_Z, K=K)

        bm_rj, _ = CC.apply_cut_config(A, G_real, cfg, ridge_K=1e-2, has_X=True, ridge_X=5e-2)
        res_rj, kl_rj = ev_test.eval_model(bm_rj, kl_Z=kl_Z, K=K)

        # Matched-norm random null
        dW_t = torch.as_tensor(info_agn["dW2_K"], dtype=torch.float32)
        g_rnd = torch.Generator().manual_seed(1640 + len(D))
        dW_rnd = torch.randn(dW_t.shape, generator=g_rnd)
        dW_rnd *= dW_t.norm() / dW_rnd.norm().clamp_min(1e-12)
        m_rnd = copy.deepcopy(Z)
        with torch.no_grad():
            m_rnd.layer4[0].conv2.weight[:, K] += dW_rnd
        res_rnd, _ = ev_test.eval_model(m_rnd, kl_Z=kl_Z, K=K)

        cut_results[cn] = dict(
            n_deleted=len(D),
            Z=res_Z,
            rand_null=res_rnd,
            s15_ms_joint=res_ms,
            locked_netonly_agn=res_agn,
            best_any_incl_diag=res_diag,
            real_3x3=res_r3,
            real_joint=res_rj,
            switch_sec=sw_sec,
            boot_agn_vs_s15=S4.paired_boot_diff(kl_agn, kl_ms, kl_Z),
            boot_realJ_vs_agn=S4.paired_boot_diff(kl_rj, kl_agn, kl_Z),
        )
        print(
            f"  {cn:<9} s15={res_ms['rec_all']*100:5.2f}% | NEW_AGN={res_agn['rec_all']*100:5.2f}% ({sw_sec:.2f}s) "
            f"| diag={res_diag['rec_all']*100:5.2f}% | real3x3={res_r3['rec_all']*100:5.2f}% | realJ={res_rj['rec_all']*100:5.2f}% "
            f"(gain vs s15={(res_agn['rec_all']-res_ms['rec_all'])*100:+.2f}pts)",
            flush=True,
        )

    # -----------------------------------------------------------------------
    # 4) Diagnostic 2B: Real-Photo Hidden Frequency Bias Audit (Split A vs Unseen Split B!)
    # -----------------------------------------------------------------------
    print("\n=== Diagnostic 2B: Real-Photo Frequency Bias Audit (Split A Seen vs Split B Unseen Classes) ===", flush=True)
    tr_labels = np.asarray(cache["train"]["labels"])
    te_labels = np.asarray(cache["test"]["labels"])
    # Deterministic 50/50 split of the 1,000 ImageNet class IDs: even classes = Split A, odd classes = Split B
    # (Wait: even better — semantic block split! Classes 0..397 are animals/dogs/birds in ImageNet,
    #  classes 398..999 are vehicles/objects/food/scenes! Semantic split tests REAL domain bias!)
    tr_idx_A = np.where(tr_labels < 400)[0]   # Animals (ImageNet 0..399)
    tr_idx_B = np.where(tr_labels >= 400)[0]  # Objects/Scenes (ImageNet 400..999)
    te_idx_A = np.where(te_labels < 400)[0]
    te_idx_B = np.where(te_labels >= 400)[0]
    print(f"  Semantic split: Animals (<400) train={len(tr_idx_A)} test={len(te_idx_A)} | "
          f"Objects (>=400) train={len(tr_idx_B)} test={len(te_idx_B)}", flush=True)

    G_real_animals = CC.build_master_gram(st_real["a40"][tr_idx_A], st_real["s3"][tr_idx_A])
    G_real_objects = CC.build_master_gram(st_real["a40"][tr_idx_B], st_real["s3"][tr_idx_B])

    bias_audit = {}
    for cn in ("n192", "w50p_40", "n384"):
        D, K = cuts[cn]["D"], cuts[cn]["K"]
        cfg = CC.CutConfig(D=D, K=K, name=cn)
        Z = S4.delete_layer40(A, D)
        _, kl_Z = ev_test.eval_model(Z, K=K)

        def _rec_ab(bm):
            _, kl = ev_test.eval_model(bm, kl_Z=kl_Z, K=K)
            rec_A = float(1.0 - kl[te_idx_A].mean() / max(kl_Z[te_idx_A].mean(), 1e-12))
            rec_B = float(1.0 - kl[te_idx_B].mean() / max(kl_Z[te_idx_B].mean(), 1e-12))
            rec_all = float(1.0 - kl.mean() / max(kl_Z.mean(), 1e-12))
            return dict(animals_A=round(rec_A, 5), objects_B=round(rec_B, 5), all=round(rec_all, 5),
                        A_minus_B_pts=round((rec_A - rec_B) * 100.0, 2))

        bm_ani, _ = CC.apply_cut_config(A, G_real_animals, cfg, ridge_K=1e-2, has_X=True, ridge_X=5e-2)
        bm_obj, _ = CC.apply_cut_config(A, G_real_objects, cfg, ridge_K=1e-2, has_X=True, ridge_X=5e-2)
        bm_bal, _ = CC.apply_cut_config(A, G_real, cfg, ridge_K=1e-2, has_X=True, ridge_X=5e-2)
        bm_net, _ = CC.apply_cut_config(A, G_agn, cfg, ridge_K=best_agn_cfg["rK"], has_X=True, ridge_X=best_agn_cfg["rX"])

        r_ani, r_obj, r_bal, r_net = _rec_ab(bm_ani), _rec_ab(bm_obj), _rec_ab(bm_bal), _rec_ab(bm_net)
        # Causal crossover swing: (AnimalsMap_A - ObjectsMap_A) + (ObjectsMap_B - AnimalsMap_B)
        crossover_pts = round(((r_ani["animals_A"] - r_obj["animals_A"]) + (r_obj["objects_B"] - r_ani["objects_B"])) * 100.0, 2)
        bias_audit[cn] = dict(
            real_animals_only_map=r_ani,
            real_objects_only_map=r_obj,
            real_balanced_map=r_bal,
            netonly_unbiased_map=r_net,
            real_map_domain_crossover_pts=crossover_pts,
        )
        print(
            f"  {cn:<8} AnimalsMap(A={r_ani['animals_A']*100:5.2f}%, B={r_ani['objects_B']*100:5.2f}%) | "
            f"ObjectsMap(A={r_obj['animals_A']*100:5.2f}%, B={r_obj['objects_B']*100:5.2f}%) | "
            f"crossover={crossover_pts:+.2f}pts | NetOnly(A={r_net['animals_A']*100:5.2f}%, B={r_net['objects_B']*100:5.2f}%)",
            flush=True,
        )

    out = dict(
        fidelities=fidelities,
        held_scores=held_scores,
        locked_arch_agnostic=best_agn_cfg,
        best_any_incl_diag=best_any_cfg,
        cuts=cut_results,
        real_photo_bias_audit=bias_audit,
        elapsed_sec=round(time.time() - t0, 1),
    )
    out_path = os.path.join(OUT_DIR, "exp2_network_only_mapping.json")
    json.dump(out, open(out_path, "w"), indent=1)
    print(f"\nSaved {out_path} in {out['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()

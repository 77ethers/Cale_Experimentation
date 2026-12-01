"""Session 15 shared pure-weight spatial-channel propagation and 3x3 spatial folding library.

Strictly zero real images in all pure-weight propagators.
Supports:
  1. Closed-form analytical spatial-lag covariance propagation from conv1 through layer4.0
     (2D FFT exact convolution + off-lag Mehler Hermite ReLU + BN exact scale/bias anchoring
      + Stein residual cross-covariance + spatial-lag Cov_AX).
  2. One-time BN-anchored random-noise forward propagation (white noise & multi-scale noise)
     through frozen conv1..layer3 -> layer4.0 (zero real images, zero optimization).
  3. Stage-3 rectified-Gaussian hybrid (breaks layer4.0 Gaussianity from analytical Stage-3 stats).
  4. Exact finite-grid 7x7 zero-padded 3x3 spatial-conv Gram builder & per-child decomposition
     for Part-2 scalar tilting.
  5. Clean center-tap joint [a_K(3x3), X_s3(1x1)] solver (fixing the W40_sum bypass bug).
"""
import copy
import math
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CLEAN = "/Users/shonusengupta/Cale_Experimentation/research/clean"
for p in ("neurons/s10", "neurons/s11", "neurons/s12", "neurons/s13", "neurons/s14"):
    full = os.path.join(CLEAN, p)
    if full not in sys.path:
        sys.path.insert(0, full)

import s4_common as S4  # noqa: E402
import s12_common as S12  # noqa: E402
import s13_common as S13  # noqa: E402


# ===========================================================================
# 1. Exact Off-Lag Mehler Hermite ReLU & 2D FFT Spatial-Lag Convolution
# ===========================================================================
def _lag_idx(dy, dx, grid_n):
    return dy % grid_n, dx % grid_n


def _active_lags(max_lag):
    return [(dy, dx) for dy in range(-max_lag, max_lag + 1) for dx in range(-max_lag, max_lag + 1)]


def biased_relu_spatial_hermite(G_grid, mu_z, max_lag=3, n_terms=16):
    """Exact analytical ReLU mean & spatial-lag covariance Cov(a_i(0,0), a_j(dy,dx))
    for jointly Gaussian pre-ReLU z with mean mu_z and spatial-lag covariance G_grid[dy%N, dx%N].
    """
    N = G_grid.shape[0]
    C = G_grid.shape[2]
    G0 = 0.5 * (G_grid[0, 0] + G_grid[0, 0].T)
    var_z = np.maximum(np.diag(G0), 1e-12)
    sd = np.sqrt(var_z)
    inv_sd = 1.0 / sd
    mu_z = np.asarray(mu_z, dtype=np.float64)
    t = mu_z * inv_sd

    p_fire, m1, _, var_a = S13.biased_relu_moments(mu_z, var_z)
    phi_t = S13._phi_pdf(t)

    # Precompute Hermite coefficients c_n (n = 1..n_terms) once for all lags
    coeffs = [p_fire]
    he_prev2 = None
    he_prev1 = None
    log_fact = 0.0
    for n in range(2, n_terms + 1):
        log_fact += math.log(n)
        k = n - 2
        if k == 0:
            he_k = np.ones_like(t)
        elif k == 1:
            he_k = t.copy()
        else:
            he_k = t * he_prev1 - (k - 1) * he_prev2
        he_prev2, he_prev1 = he_prev1, he_k
        sign = 1.0 if (k % 2 == 0) else -1.0
        coeffs.append(sign * he_k * phi_t / math.exp(0.5 * log_fact))

    # Precompute outer products (c_n c_n^T) * (sd sd^T)
    sd_out = np.outer(sd, sd)
    out_coeffs = [np.outer(c, c) * sd_out for c in coeffs]

    Cov_grid = np.zeros_like(G_grid)
    inv_sd_out = np.outer(inv_sd, inv_sd)

    for dy, dx in _active_lags(max_lag):
        iy, ix = dy % N, dx % N
        G_lag = G_grid[iy, ix]
        if dy == 0 and dx == 0:
            G_lag = G0
        rho = np.clip(G_lag * inv_sd_out, -0.9999, 0.9999)
        C_lag = out_coeffs[0] * rho
        rho_pow = rho
        for n_idx in range(1, len(out_coeffs)):
            rho_pow = rho_pow * rho
            C_lag += out_coeffs[n_idx] * rho_pow
        if dy == 0 and dx == 0:
            C_lag = 0.5 * (C_lag + C_lag.T)
            np.fill_diagonal(C_lag, var_a)
        Cov_grid[iy, ix] = C_lag

    # Enforce exact Hermitian lag symmetry S[-dy, -dx] = S[dy, dx]^T
    for dy, dx in _active_lags(max_lag):
        if (dy, dx) > (-dy, -dx):
            iy, ix = dy % N, dx % N
            my, mx = (-dy) % N, (-dx) % N
            avg = 0.5 * (Cov_grid[iy, ix] + Cov_grid[my, mx].T)
            Cov_grid[iy, ix] = avg
            Cov_grid[my, mx] = avg.T

    return dict(p_fire=p_fire, m1=m1, var_a=var_a, Cov_grid=Cov_grid)


def conv_spatial_cov_fft(S_in, W_ker, stride=1, max_lag_out=3):
    """Exact 2D spatial-lag covariance propagation through conv kernel W_ker (C_out, C_in, kh, kw).

    S_in has shape (N, N, C_in, C_in) with lag (dy, dx) at [dy % N, dx % N].
    Returns S_out of shape (N, N, C_out, C_out) zeroed outside [-max_lag_out..+max_lag_out].
    """
    N = S_in.shape[0]
    C_out, C_in, kh, kw = W_ker.shape
    cy, cx = kh // 2, kw // 2

    # Place centered kernel W_ker onto N x N FFT grid: kernel tap (u, v) at lag (u - cy, v - cx)
    W_grid = np.zeros((N, N, C_out, C_in), dtype=np.float64)
    for u in range(kh):
        for v in range(kw):
            W_grid[(u - cy) % N, (v - cx) % N] = W_ker[:, :, u, v]

    # Exact linear convolution via 2D rfft (requires N >= 2*max_lag_in + 2*max(kh,kw))
    # Verify: sum_d S_out[d] e^{-i w d} = W_hat(w) S_hat(w) W_hat(w)^H
    S_hat = np.fft.rfft2(S_in, axes=(0, 1))       # (N, N//2+1, C_in, C_in)
    W_hat = np.fft.rfft2(W_grid, axes=(0, 1))     # (N, N//2+1, C_out, C_in)

    # Batched matmul: W_hat @ S_hat @ W_hat^H
    WS = np.matmul(W_hat, S_hat)
    S_out_hat = np.matmul(WS, np.conj(np.swapaxes(W_hat, -1, -2)))
    S_full = np.fft.irfft2(S_out_hat, s=(N, N), axes=(0, 1))

    S_out = np.zeros((N, N, C_out, C_out), dtype=np.float64)
    for dy, dx in _active_lags(max_lag_out):
        sy, sx = (stride * dy) % N, (stride * dx) % N
        S_out[dy % N, dx % N] = S_full[sy, sx]
    # Symmetrize lag (0, 0)
    S_out[0, 0] = 0.5 * (S_out[0, 0] + S_out[0, 0].T)
    return S_out


def cross_cov_conv_fft(C_in, W_left, W_right=None, stride=1, max_lag_out=3):
    """Exact spatial-lag cross-covariance Cov( (W_left * A)(0), (W_right * B)(dy, dx) ).

    C_in[dy % N, dx % N] = Cov(A(0), B(dy, dx)).
    """
    N = C_in.shape[0]
    C_l_out, C_l_in, kh, kw = W_left.shape
    cy, cx = kh // 2, kw // 2
    Wl_grid = np.zeros((N, N, C_l_out, C_l_in), dtype=np.float64)
    for u in range(kh):
        for v in range(kw):
            Wl_grid[(u - cy) % N, (v - cx) % N] = W_left[:, :, u, v]
    Wl_hat = np.fft.rfft2(Wl_grid, axes=(0, 1))
    C_hat = np.fft.rfft2(C_in, axes=(0, 1))
    res_hat = np.matmul(Wl_hat, C_hat)

    if W_right is not None:
        C_r_out, C_r_in, rh, rw = W_right.shape
        rcy, rcx = rh // 2, rw // 2
        Wr_grid = np.zeros((N, N, C_r_out, C_r_in), dtype=np.float64)
        for u in range(rh):
            for v in range(rw):
                Wr_grid[(u - rcy) % N, (v - rcx) % N] = W_right[:, :, u, v]
        Wr_hat = np.fft.rfft2(Wr_grid, axes=(0, 1))
        res_hat = np.matmul(res_hat, np.conj(np.swapaxes(Wr_hat, -1, -2)))
        C_r_final = C_r_out
    else:
        C_r_final = C_in.shape[3]

    C_full = np.fft.irfft2(res_hat, s=(N, N), axes=(0, 1))
    C_out = np.zeros((N, N, C_l_out, C_r_final), dtype=np.float64)
    for dy, dx in _active_lags(max_lag_out):
        C_out[dy % N, dx % N] = C_full[(stride * dy) % N, (stride * dx) % N]
    return C_out


def _bn_anchor_spatial(G_raw, bn):
    """Anchor spatial-lag covariance G_raw to exact BN trained variance |bn.weight|^2."""
    g = bn.weight.detach().double().cpu().numpy()
    b = bn.bias.detach().double().cpu().numpy()
    sd_raw = np.sqrt(np.maximum(np.diag(G_raw[0, 0]), 1e-12))
    alpha = np.abs(g) / sd_raw
    G_bn = G_raw * (alpha[None, None, :, None] * alpha[None, None, None, :])
    G_bn[0, 0] = 0.5 * (G_bn[0, 0] + G_bn[0, 0].T)
    return G_bn, b, alpha


def _signed_conv_weight(conv, bn):
    """Fold BN affine scale (including sign of bn.weight) into conv weight."""
    sc, _ = S4.TB._bn_affine(bn)
    return (conv.weight * sc[:, None, None, None]).detach().double().cpu().numpy()


def _propagate_basic_block(S_in, mu_in, block, max_lag=3):
    """Propagate mean + spatial-lag covariance through one ResNet BasicBlock."""
    N = S_in.shape[0]
    stride = block.conv1.stride[0]
    W1 = _signed_conv_weight(block.conv1, block.bn1)
    W2 = _signed_conv_weight(block.conv2, block.bn2)

    # 1) conv1 + bn1 + relu
    # Keep slightly wider intermediate lag for conv2 if stride==1
    lag_mid = max_lag + 1 if stride == 1 else max_lag + 1
    G1_raw = conv_spatial_cov_fft(S_in, W1, stride=stride, max_lag_out=lag_mid)
    G1, b1, alpha1 = _bn_anchor_spatial(G1_raw, block.bn1)
    r1 = biased_relu_spatial_hermite(G1, b1, max_lag=lag_mid, n_terms=16)

    # 2) conv2 + bn2
    G2_raw = conv_spatial_cov_fft(r1["Cov_grid"], W2, stride=1, max_lag_out=max_lag)
    G2, b2, alpha2 = _bn_anchor_spatial(G2_raw, block.bn2)

    # 3) Skip branch (identity or 1x1 stride-2 downsample + bn)
    if block.downsample is not None:
        W_ds = _signed_conv_weight(block.downsample[0], block.downsample[1])
        G_sk_raw = conv_spatial_cov_fft(S_in, W_ds, stride=stride, max_lag_out=max_lag)
        G_sk, mu_sk, alpha_sk = _bn_anchor_spatial(G_sk_raw, block.downsample[1])
        W_ds_eff = W_ds * alpha_sk[:, None, None, None]
    else:
        G_sk = np.zeros((N, N, S_in.shape[2], S_in.shape[3]), dtype=np.float64)
        for dy, dx in _active_lags(max_lag):
            G_sk[dy % N, dx % N] = S_in[dy % N, dx % N]
        mu_sk = mu_in.copy()
        W_ds_eff = None

    # 4) Exact Stein/Bussgang cross-covariance between residual branch b2 and skip branch
    # Cov(a1(0), X_in(dy, dx)) = diag(p_fire_1 * alpha1) * (W1 * S_in)
    W1_eff = W1 * (r1["p_fire"] * alpha1)[:, None, None, None]
    W2_eff = W2 * alpha2[:, None, None, None]
    if W_ds_eff is not None:
        # First compute Cov(a1(0), X_sk(dy, dx)) at stride-2 grid, then convolve left by W2_eff
        C_a1_sk = cross_cov_conv_fft(S_in, W1_eff, W_right=W_ds_eff, stride=stride, max_lag_out=max_lag + 1)
        C_b2_sk = cross_cov_conv_fft(C_a1_sk, W2_eff, W_right=None, stride=1, max_lag_out=max_lag)
    else:
        C_a1_sk = cross_cov_conv_fft(S_in, W1_eff, W_right=None, stride=1, max_lag_out=max_lag + 1)
        C_b2_sk = cross_cov_conv_fft(C_a1_sk, W2_eff, W_right=None, stride=1, max_lag_out=max_lag)

    # 5) Residual sum + final ReLU
    G_sum = G_sk + G2
    for dy, dx in _active_lags(max_lag):
        iy, ix = dy % N, dx % N
        my, mx = (-dy) % N, (-dx) % N
        G_sum[iy, ix] = G_sum[iy, ix] + C_b2_sk[iy, ix] + C_b2_sk[my, mx].T
    G_sum[0, 0] = 0.5 * (G_sum[0, 0] + G_sum[0, 0].T)

    mu_sum = mu_sk + b2
    r_out = biased_relu_spatial_hermite(G_sum, mu_sum, max_lag=max_lag, n_terms=16)
    return r_out["Cov_grid"], r_out["m1"], r_out


def propagate_resnet_spatial_analytic(A, input_prior="white", smooth_rho=0.9, max_lag=3, grid_n=17):
    """Full pure-weight spatial-channel propagation from input through ResNet-18 Stages 0..3 -> layer4.0.

    Zero real images. Uses only A's weights & BN parameters.
    Returns Stage-3 (X) and layer4.0 (A40) spatial-lag moments M2_A_lags (5x5x512x512) and Cov_AX.
    """
    N = grid_n
    # Input covariance (3x3 RGB)
    S0 = np.zeros((N, N, 3, 3), dtype=np.float64)
    if input_prior == "white":
        S0[0, 0] = np.eye(3, dtype=np.float64)
    elif input_prior == "smooth_1overf":
        for dy, dx in _active_lags(min(6, N // 2 - 1)):
            dist = math.sqrt(dy * dy + dx * dx)
            S0[dy % N, dx % N] = (smooth_rho ** dist) * np.eye(3, dtype=np.float64)
    else:
        raise ValueError(f"Unknown input_prior={input_prior}")

    # Stem: conv1 (7x7 s2) -> bn1 -> relu
    W0 = _signed_conv_weight(A.conv1, A.bn1)
    G0_raw = conv_spatial_cov_fft(S0, W0, stride=2, max_lag_out=max_lag + 2)
    G0, b0, _ = _bn_anchor_spatial(G0_raw, A.bn1)
    r0 = biased_relu_spatial_hermite(G0, b0, max_lag=max_lag + 2, n_terms=16)

    # MaxPool2d(3x3, stride=2): approximate as 3x3 spatial smoothing kernel (scale preserved for layer1.0 skip)
    C0 = 64
    W_pool = np.zeros((C0, C0, 3, 3), dtype=np.float64)
    for c in range(C0):
        W_pool[c, c, :, :] = 1.0 / 9.0
    S_pool_raw = conv_spatial_cov_fft(r0["Cov_grid"], W_pool, stride=2, max_lag_out=max_lag)
    # Match pooled variance slightly above box-mean variance to reflect max-of-9 peak retention
    # (for positive ReLU with spatial corr ~0.3-0.5, var(max_9) ~ 1.5 * var(mean_9))
    var_a0 = np.maximum(np.diag(r0["Cov_grid"][0, 0]), 1e-12)
    var_box = np.maximum(np.diag(S_pool_raw[0, 0]), 1e-12)
    # Blend toward single-pixel variance (maxpool retains sharp peaks better than avgpool)
    pool_gain = np.sqrt(np.clip(var_a0 / var_box, 1.0, 2.5)) * 0.85
    S_cur = S_pool_raw * (pool_gain[None, None, :, None] * pool_gain[None, None, None, :])
    mu_cur = r0["m1"] * 1.25  # max of 9 non-negative ReLUs lifts mean moderately

    # Stages 1, 2, 3 (each has 2 BasicBlocks)
    for stage in (A.layer1, A.layer2, A.layer3):
        for blk in stage:
            S_cur, mu_cur, _ = _propagate_basic_block(S_cur, mu_cur, blk, max_lag=max_lag)

    S_X = S_cur
    mu_X = mu_cur
    Cov_X = S_X[0, 0].copy()

    # Layer 4.0: conv1 (3x3 s2) -> bn1 -> relu, computing lags in [-2..+2]^2 for 3x3 conv2!
    b40 = A.layer4[0]
    W40_1 = _signed_conv_weight(b40.conv1, b40.bn1)
    G40_raw = conv_spatial_cov_fft(S_X, W40_1, stride=2, max_lag_out=2)
    G40, b40_bias, alpha40 = _bn_anchor_spatial(G40_raw, b40.bn1)
    r40 = biased_relu_spatial_hermite(G40, b40_bias, max_lag=2, n_terms=16)

    m1_A = r40["m1"]
    Cov_A = r40["Cov_grid"][0, 0].copy()
    M2_A = 0.5 * (Cov_A + np.outer(m1_A, m1_A) + (Cov_A + np.outer(m1_A, m1_A)).T)

    # Extract dense (5, 5, 512, 512) uncentered second-moment lag tensor M2_A_lags[dy+2, dx+2]
    M2_A_lags = np.zeros((5, 5, 512, 512), dtype=np.float64)
    Cov_A_lags = np.zeros((5, 5, 512, 512), dtype=np.float64)
    m1_out = np.outer(m1_A, m1_A)
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            c_lag = r40["Cov_grid"][dy % N, dx % N]
            Cov_A_lags[dy + 2, dx + 2] = c_lag
            M2_A_lags[dy + 2, dx + 2] = c_lag + m1_out

    # Exact spatial-lag Cov_AX = Cov(a_40(y, x), X(2y, 2x)):
    # z_40(y, x) = alpha40 * sum_{u,v in {-1,0,1}} W40_1[:, :, u+1, v+1] X(2y+u, 2x+v)
    # => Cov(z_40(y, x), X(2y, 2x)) = alpha40 * sum_{u,v} W40_1[:, :, u+1, v+1] @ S_X[-u, -v]
    C_zX = np.zeros((512, 256), dtype=np.float64)
    for u in (-1, 0, 1):
        for v in (-1, 0, 1):
            C_zX += W40_1[:, :, u + 1, v + 1] @ S_X[(-u) % N, (-v) % N]
    Cov_AX = (r40["p_fire"] * alpha40)[:, None] * C_zX
    M2_AX = Cov_AX + np.outer(m1_A, mu_X)

    # Also build Stage-3 lags (5, 5, 256, 256) and pre-ReLU G40 for diagnostics
    S_X_lags = np.zeros((5, 5, 256, 256), dtype=np.float64)
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            S_X_lags[dy + 2, dx + 2] = S_X[dy % N, dx % N]

    return dict(
        Cov_X=Cov_X, m1_X=mu_X, S_X_lags=S_X_lags, S_X_grid=S_X,
        Cov_A=Cov_A, M2_A=M2_A, m1_A=m1_A, p_fire_A=r40["p_fire"],
        Cov_A_lags=Cov_A_lags, M2_A_lags=M2_A_lags,
        Cov_AX=Cov_AX, M2_AX=M2_AX,
        G40_0=G40[0, 0].copy(), b40_bias=b40_bias.copy(), alpha40=alpha40.copy(),
    )


# ===========================================================================
# 2. Pure-Weight BN-Anchored Random-Noise Forward Propagation (ZERO Images)
# ===========================================================================
@torch.no_grad()
def _make_random_noise_batch(bs, noise_type, gen, dev):
    """Generate strictly zero-image random Gaussian noise batches."""
    if noise_type == "white":
        return torch.randn((bs, 3, 224, 224), generator=gen, device="cpu").to(dev)
    elif noise_type == "multiscale":
        # Universal scale-invariant sum of octave-blurred Gaussian noise (zero real images)
        x = torch.zeros((bs, 3, 224, 224), dtype=torch.float32)
        for sz in (224, 112, 56, 28, 14):
            z = torch.randn((bs, 3, sz, sz), generator=gen, device="cpu")
            if sz != 224:
                z = F.interpolate(z, size=(224, 224), mode="bilinear", align_corners=False)
            x += z
        x = x / x.std(dim=(2, 3), keepdim=True).clamp_min(1e-6)
        return x.to(dev)
    elif noise_type == "diverse":
        # Heterogeneous zero-image random patterns (breaks stationary flat-static low-rank collapse!):
        # Each sample independently gets random channel mixing, random scale mixture, random sparsity/spikiness,
        # and random spatial spotlight masking — zero real photos, zero optimization, zero backprop.
        xs = []
        for i in range(bs):
            regime = i % 4
            # Random 3x3 channel mixing + random per-channel shift
            Cmix = torch.randn((3, 3), generator=gen) / math.sqrt(3.0)
            c_shift = torch.randn((3, 1, 1), generator=gen) * 0.5
            if regime == 0:
                # Multi-scale with random octave weights
                x = torch.zeros((3, 224, 224), dtype=torch.float32)
                for sz in (224, 112, 56, 28, 14, 7):
                    w_oct = float(torch.rand(1, generator=gen)) ** 1.5
                    z = torch.randn((1, 3, sz, sz), generator=gen)
                    if sz != 224:
                        z = F.interpolate(z, size=(224, 224), mode="bilinear", align_corners=False)
                    x += w_oct * z[0]
            elif regime == 1:
                # Heavy-tailed spiky random field (signed squared Gaussian across random scales)
                sz = int((28, 56, 112, 224)[int(torch.randint(0, 4, (1,), generator=gen))])
                z = torch.randn((1, 3, sz, sz), generator=gen)
                z = torch.sign(z) * (z * z)
                if sz != 224:
                    z = F.interpolate(z, size=(224, 224), mode="bilinear", align_corners=False)
                x = z[0]
            elif regime == 2:
                # Spatially spotlighted / masked random patches (foreground vs background contrast!)
                x = torch.zeros((3, 224, 224), dtype=torch.float32)
                for sz in (112, 56, 28, 14):
                    z = torch.randn((1, 3, sz, sz), generator=gen)
                    x += F.interpolate(z, size=(224, 224), mode="bilinear", align_corners=False)[0]
                m_sz = int((4, 7, 14)[int(torch.randint(0, 3, (1,), generator=gen))])
                mask = (torch.randn((1, 1, m_sz, m_sz), generator=gen) > 0.2).float()
                mask = F.interpolate(mask, size=(224, 224), mode="bilinear", align_corners=False)[0]
                bg = torch.randn((3, 1, 1), generator=gen) * 0.8
                x = x * mask + bg * (1.0 - mask)
            else:
                # Sharp random piecewise-constant blocks + fine texture
                b_sz = int((7, 14, 28)[int(torch.randint(0, 3, (1,), generator=gen))])
                blk = torch.randn((1, 3, b_sz, b_sz), generator=gen)
                blk = F.interpolate(blk, size=(224, 224), mode="nearest")[0]
                tex = torch.randn((3, 224, 224), generator=gen) * 0.35
                x = blk + tex
            # Apply random channel mixing + shift + random contrast
            x = torch.einsum("cd,dhw->chw", Cmix, x) + c_shift
            gain = 0.5 + 1.5 * float(torch.rand(1, generator=gen))
            x = gain * x / x.std().clamp_min(1e-5)
            xs.append(x)
        return torch.stack(xs, dim=0).to(dev)
    else:
        raise ValueError(f"Unknown noise_type={noise_type}")


@torch.no_grad()
def propagate_resnet_bn_anchored_noise(A, n_samples=512, bs=64, noise_type="white", seed=1501, dev=None):
    """Feed pure random noise forward through frozen ResNet-18 Stages 0..3 -> layer4.0.

    At every BatchNorm2d, uses batch normalization (track_running_stats=False on a copy)
    so every channel is anchored to its EXACT trained bn.weight and bn.bias with ZERO real images.
    Returns layer4.0 activations a40 (N, 512, 7, 7) and Stage-3 s3 (N, 256, 14, 14) + moments.
    """
    if dev is None:
        dev = "mps" if torch.backends.mps.is_available() else "cpu"
    m = copy.deepcopy(A).to(dev)
    # Set BN layers to use batch stats (anchored to trained weight/bias) without altering weights
    m.eval()
    for mod in m.modules():
        if isinstance(mod, nn.BatchNorm2d):
            mod.train()
            mod.momentum = 0.0  # never touch running_mean / running_var

    gen = torch.Generator().manual_seed(seed)
    a40_list, s3_list = [], []
    n_done = 0
    while n_done < n_samples:
        cur = min(bs, n_samples - n_done)
        xb = _make_random_noise_batch(cur, noise_type, gen, dev)
        h = m.maxpool(m.relu(m.bn1(m.conv1(xb))))
        h = m.layer1(h)
        h = m.layer2(h)
        s3 = m.layer3(h)
        a40 = F.relu(m.layer4[0].bn1(m.layer4[0].conv1(s3)))
        s3_list.append(s3.half().cpu())
        a40_list.append(a40.half().cpu())
        n_done += cur

    s3_all = torch.cat(s3_list, dim=0)
    a40_all = torch.cat(a40_list, dim=0)
    stats = compute_empirical_spatial_moments_from_tensors(s3_all, a40_all)
    stats["s3"] = s3_all
    stats["a40"] = a40_all
    return stats


@torch.no_grad()
def propagate_s3_rectified_mc(A, st_analytic, n_samples=512, seed=1502, dev="cpu"):
    """Draw spatial-channel Gaussian Stage-3 pre-ReLU samples from analytical S_X_lags,
    pass through ReLU -> frozen layer4.0.conv1/bn1 (BN-anchored) -> ReLU.
    Isolates Stage-3 ReLU non-Gaussianity from full Stages 0..3 propagation.
    """
    # Generate 14x14 spatially correlated Gaussian field using 2D FFT of S_X_grid
    # Notice S_X_grid is post-ReLU covariance; we sample non-negative rectified Gaussian matching Cov_X & m1_X
    # Using exact 14x14 spectral square root of S_X_grid (truncated PSD at each frequency)
    S_grid = st_analytic["S_X_grid"]
    N_src = S_grid.shape[0]
    H = 14
    S_14 = np.zeros((H, H, 256, 256), dtype=np.float64)
    for dy in range(-3, 4):
        for dx in range(-3, 4):
            S_14[dy % H, dx % H] = S_grid[dy % N_src, dx % N_src]

    S_hat = np.fft.fft2(S_14, axes=(0, 1))  # (14, 14, 256, 256)
    # Build PSD Cholesky/eigh factor at each 2D frequency
    L_hat = np.zeros_like(S_hat)
    for fy in range(H):
        for fx in range(H):
            M = 0.5 * (S_hat[fy, fx] + np.conj(S_hat[fy, fx].T))
            evals, evecs = np.linalg.eigh(M)
            evals = np.maximum(evals, 0.0)
            L_hat[fy, fx] = evecs * np.sqrt(evals)[None, :]

    rng = np.random.default_rng(seed)
    mu_X = st_analytic["m1_X"]
    s3_list = []
    bs = 64
    for i in range(0, n_samples, bs):
        cur = min(bs, n_samples - i)
        # White noise in space -> FFT -> multiply by L_hat -> IFFT -> real field with exact S_14!
        w = rng.standard_normal((cur, H, H, 256))
        w_hat = np.fft.fft2(w, axes=(1, 2))
        x_hat = np.einsum("hwcd,bhwd->bhwc", L_hat, w_hat)
        x = np.fft.ifft2(x_hat, axes=(1, 2)).real + mu_X[None, None, None, :]
        # Enforce non-negativity (Stage 3 output is post-ReLU!)
        x = np.maximum(x, 0.0)
        s3_list.append(torch.from_numpy(x.transpose(0, 3, 1, 2).astype(np.float32)))
    s3_all = torch.cat(s3_list, dim=0)

    b0 = copy.deepcopy(A.layer4[0]).to(dev).eval()
    b0.bn1.train()
    b0.bn1.momentum = 0.0
    a40_list = []
    for i in range(0, len(s3_all), bs):
        xb = s3_all[i:i + bs].to(dev).float()
        a40_list.append(F.relu(b0.bn1(b0.conv1(xb))).half().cpu())
    a40_all = torch.cat(a40_list, dim=0)
    stats = compute_empirical_spatial_moments_from_tensors(s3_all.half(), a40_all)
    stats["s3"] = s3_all.half()
    stats["a40"] = a40_all
    return stats


# ===========================================================================
# 3. Empirical Moment & 3x3 Spatial-Conv Gram Builders
# ===========================================================================
@torch.no_grad()
def compute_empirical_spatial_moments_from_tensors(s3_t, a40_t, bs=250):
    """Compute exact 1x1 + 5x5 spatial-lag moments of a40 (N, 512, 7, 7) and s3 (N, 256, 14, 14)."""
    N = len(a40_t)
    sum_A = np.zeros(512, dtype=np.float64)
    sum_X = np.zeros(256, dtype=np.float64)
    AA = np.zeros((512, 512), dtype=np.float64)
    XX = np.zeros((256, 256), dtype=np.float64)
    AX = np.zeros((512, 256), dtype=np.float64)
    n_cells = 0

    M2_lags = np.zeros((5, 5, 512, 512), dtype=np.float64)
    cnt_lags = np.zeros((5, 5), dtype=np.float64)

    for i in range(0, N, bs):
        ab = a40_t[i:i + bs].float()   # (B, 512, 7, 7)
        xb = s3_t[i:i + bs].float()    # (B, 256, 14, 14)
        af = ab.permute(0, 2, 3, 1).reshape(-1, 512)
        xd = xb[:, :, ::2, ::2].permute(0, 2, 3, 1).reshape(-1, 256)
        n_cells += af.shape[0]
        sum_A += af.sum(0).double().numpy()
        sum_X += xd.sum(0).double().numpy()
        AA += (af.T @ af).double().numpy()
        XX += (xd.T @ xd).double().numpy()
        AX += (af.T @ xd).double().numpy()

        # Spatial lags (dy, dx) in [-2..+2]^2
        for dy in range(-2, 3):
            y0_a, y1_a = max(0, -dy), min(7, 7 - dy)
            y0_b, y1_b = max(0, dy), min(7, 7 + dy)
            for dx in range(-2, 3):
                x0_a, x1_a = max(0, -dx), min(7, 7 - dx)
                x0_b, x1_b = max(0, dx), min(7, 7 + dx)
                pa = ab[:, :, y0_a:y1_a, x0_a:x1_a].permute(0, 2, 3, 1).reshape(-1, 512)
                pb = ab[:, :, y0_b:y1_b, x0_b:x1_b].permute(0, 2, 3, 1).reshape(-1, 512)
                M2_lags[dy + 2, dx + 2] += (pa.T @ pb).double().numpy()
                cnt_lags[dy + 2, dx + 2] += pa.shape[0]

    m1_A = sum_A / n_cells
    m1_X = sum_X / n_cells
    M2_A = 0.5 * ((AA / n_cells) + (AA / n_cells).T)
    M2_X = 0.5 * ((XX / n_cells) + (XX / n_cells).T)
    M2_AX = AX / n_cells
    Cov_A = M2_A - np.outer(m1_A, m1_A)
    Cov_X = M2_X - np.outer(m1_X, m1_X)
    Cov_AX = M2_AX - np.outer(m1_A, m1_X)

    for dy in range(5):
        for dx in range(5):
            M2_lags[dy, dx] /= max(cnt_lags[dy, dx], 1.0)
    Cov_A_lags = M2_lags - np.outer(m1_A, m1_A)[None, None, :, :]

    return dict(
        m1_A=m1_A, m1_X=m1_X, M2_A=M2_A, M2_X=M2_X, M2_AX=M2_AX,
        Cov_A=Cov_A, Cov_X=Cov_X, Cov_AX=Cov_AX,
        M2_A_lags=M2_lags, Cov_A_lags=Cov_A_lags, N_cells=n_cells,
    )


def build_padded_3x3_gram_from_lags(M2_lags, m1, D, K, W2_D, H=7, W=7):
    """Construct exact finite-grid HxW zero-padded 3x3 spatial-conv normal equations (G, RHS)
    purely from stationary spatial cross-moment tensor M2_lags (5, 5, 512, 512) and mean m1 (512,).

    Matches F.unfold(a[:, K], kernel_size=3, padding=1) ordering: tap idx = (u+1)*3 + (v+1),
    channel-major: Phi index = k*9 + tap_idx, plus constant bias column at the end.
    """
    nK = len(K)
    nD = len(D)
    taps = [(u, v) for u in (-1, 0, 1) for v in (-1, 0, 1)]
    dim = nK * 9 + 1

    # Overlap counts on H x W grid for zero-padded 3x3 conv
    def overlap_frac(u1, v1, u2, v2):
        # Valid y: 0 <= y+u1 < H and 0 <= y+u2 < H
        y_lo = max(0, -u1, -u2)
        y_hi = min(H, H - u1, H - u2)
        x_lo = max(0, -v1, -v2)
        x_hi = min(W, W - v1, W - v2)
        return max(0, y_hi - y_lo) * max(0, x_hi - x_lo) / float(H * W)

    # Pre-slice M2_lags[dy+2, dx+2] on (K, K) and (K, D)
    M_KK = M2_lags[:, :, :, K][:, :, K, :]  # (5, 5, nK, nK)
    M_KD = M2_lags[:, :, :, D][:, :, K, :]  # (5, 5, nK, nD)

    # Build G_tap_major of shape (9, nK, 9, nK) -> transpose to (nK, 9, nK, 9) to match F.unfold!
    G_tm = np.zeros((9, nK, 9, nK), dtype=np.float64)
    for p, (u1, v1) in enumerate(taps):
        for q, (u2, v2) in enumerate(taps):
            w_ov = overlap_frac(u1, v1, u2, v2)
            G_tm[p, :, q, :] = w_ov * M_KK[u2 - u1 + 2, v2 - v1 + 2]

    G = np.zeros((dim, dim), dtype=np.float64)
    G[:-1, :-1] = G_tm.transpose(1, 0, 3, 2).reshape(nK * 9, nK * 9)
    # Bias cross-terms: E[Phi_(k,p) * 1] = overlap_frac(u, v, u, v) * m1[K]
    m1_K = m1[K]
    b_row = np.zeros((nK, 9), dtype=np.float64)
    for p, (u1, v1) in enumerate(taps):
        b_row[:, p] = overlap_frac(u1, v1, u1, v1) * m1_K
    b_flat = b_row.reshape(-1)
    G[:-1, -1] = b_flat
    G[-1, :-1] = b_flat
    G[-1, -1] = 1.0
    G = 0.5 * (G + G.T)

    # RHS: shape (nK*9 + 1, 512)
    # Also compute per-child RHS_per_d? No, W2_D is (512, nD, 3, 3) -> RHS_tm[p, k, o]
    RHS_tm = np.zeros((9, nK, 512), dtype=np.float64)
    m1_D = m1[D]
    rhs_bias = np.zeros(512, dtype=np.float64)
    for t_idx, (ty, tx) in enumerate(taps):
        W_t = W2_D[:, :, ty + 1, tx + 1]  # (512, nD)
        w_t_bias = overlap_frac(ty, tx, ty, tx)
        rhs_bias += w_t_bias * (W_t @ m1_D)
        for p, (u1, v1) in enumerate(taps):
            w_ov = overlap_frac(u1, v1, ty, tx)
            # M_KD[ty - u1 + 2, tx - v1 + 2] is (nK, nD), W_t.T is (nD, 512)
            RHS_tm[p] += w_ov * (M_KD[ty - u1 + 2, tx - v1 + 2] @ W_t.T)

    RHS = np.zeros((dim, 512), dtype=np.float64)
    RHS[:-1] = RHS_tm.transpose(1, 0, 2).reshape(nK * 9, 512)
    RHS[-1] = rhs_bias
    return G, RHS


@torch.no_grad()
def compute_spatial_3x3_gram_from_a40(A, a40_t, D, K, bs=250, include_skip_s3=None, dev=None):
    """Fast exact 3x3 spatial-conv normal equations directly from a40 tensor (N, 512, 7, 7) on MPS/CPU.

    Optionally also accumulates joint normal equations with stride-2 s3 (X_s3, 256 dims)
    for clean joint [a_K(3x3), X_s3(1x1)] solving!
    """
    if dev is None:
        dev = "mps" if torch.backends.mps.is_available() else "cpu"
    b0 = A.layer4[0].eval()
    W2_D = b0.conv2.weight[:, D].detach().to(dev).float()  # (512, |D|, 3, 3)
    nK = len(K)
    has_X = include_skip_s3 is not None
    dim = nK * 9 + (256 if has_X else 0) + 1
    G = np.zeros((dim, dim), dtype=np.float64)
    RHS = np.zeros((dim, 512), dtype=np.float64)
    n_cells = 0

    for i in range(0, len(a40_t), bs):
        ab = a40_t[i:i + bs].to(dev).float()
        y_D = F.conv2d(ab[:, D], W2_D, padding=1)  # (B, 512, 7, 7)
        unf = F.unfold(ab[:, K], kernel_size=3, padding=1)  # (B, nK*9, 49)
        Phi_K = unf.permute(0, 2, 1).reshape(-1, nK * 9)
        ones = torch.ones((Phi_K.shape[0], 1), dtype=Phi_K.dtype, device=dev)
        if has_X:
            xd = include_skip_s3[i:i + bs, :, ::2, ::2].to(dev).float().permute(0, 2, 3, 1).reshape(-1, 256)
            Phi = torch.cat([Phi_K, xd, ones], dim=1)
        else:
            Phi = torch.cat([Phi_K, ones], dim=1)
        Y = y_D.permute(0, 2, 3, 1).reshape(-1, 512)
        n_cells += Phi.shape[0]
        G += (Phi.T @ Phi).cpu().double().numpy()
        RHS += (Phi.T @ Y).cpu().double().numpy()

    return G / n_cells, RHS / n_cells


def solve_spatial_3x3_sweep_fast(A, Z, K, G_np, RHS_np, ridges, use_bias=True):
    """Fast ridge sweep using torch float32 Cholesky (~0.1s per solve on 4509x4509!)."""
    nK = len(K)
    s2, _ = S4.TB._bn_affine(A.layer4[0].bn2)
    s2_np = s2.detach().double().numpy()

    G_use = 0.5 * (G_np + G_np.T) if use_bias else 0.5 * (G_np[:-1, :-1] + G_np[:-1, :-1].T)
    RHS_use = RHS_np if use_bias else RHS_np[:-1]
    tr_k = max(float(np.trace(G_np[:-1, :-1])) / max(nK * 9, 1), 1e-12)

    G_base = torch.from_numpy(G_use.astype(np.float32))
    R_t = torch.from_numpy(RHS_use.astype(np.float32))
    idx_k = torch.arange(nK * 9)

    out = {}
    for rg in ridges:
        G_reg = G_base.clone()
        G_reg[idx_k, idx_k] += float(rg * tr_k)
        if use_bias:
            G_reg[-1, -1] += float(1e-6 * tr_k)
        try:
            L = torch.linalg.cholesky(G_reg)
            sol = torch.cholesky_solve(R_t, L).double().numpy()
        except RuntimeError:
            sol = np.linalg.solve(G_reg.double().numpy(), RHS_use)

        dW2_K = sol[:nK * 9].T.reshape(512, nK, 3, 3)
        d_bn2_bias = (sol[-1] * s2_np) if use_bias else np.zeros(512, dtype=np.float64)
        bm = copy.deepcopy(Z)
        with torch.no_grad():
            bm.layer4[0].conv2.weight[:, K] += torch.as_tensor(dW2_K, dtype=bm.layer4[0].conv2.weight.dtype)
            if use_bias:
                bm.layer4[0].bn2.bias += torch.as_tensor(d_bn2_bias, dtype=bm.layer4[0].bn2.bias.dtype)
        out[rg] = (bm, dict(dW2_K=dW2_K, dSKIP=None, d_bn2_bias=d_bn2_bias))
    return out


def solve_spatial_3x3_model(A, Z, K, G_np, RHS_np, ridge=1e-2, has_X=False, ridge_X=None, use_bias=True):
    """Solve (G + reg) sol = RHS using fast torch float32 Cholesky and return patched model bm."""
    nK = len(K)
    if not use_bias:
        G_use = 0.5 * (G_np[:-1, :-1] + G_np[:-1, :-1].T)
        RHS_use = RHS_np[:-1]
    else:
        G_use = 0.5 * (G_np + G_np.T)
        RHS_use = RHS_np

    reg = np.zeros(G_use.shape[0], dtype=np.float64)
    tr_k = max(float(np.trace(G_use[:nK * 9, :nK * 9])) / max(nK * 9, 1), 1e-12)
    reg[:nK * 9] = ridge * tr_k
    if has_X:
        tr_x = max(float(np.trace(G_use[nK * 9:nK * 9 + 256, nK * 9:nK * 9 + 256])) / 256.0, 1e-12)
        reg[nK * 9:nK * 9 + 256] = (ridge if ridge_X is None else ridge_X) * tr_x
    if use_bias:
        reg[-1] = 1e-6 * tr_k

    G_t = torch.from_numpy((G_use + np.diag(reg)).astype(np.float32))
    R_t = torch.from_numpy(RHS_use.astype(np.float32))
    try:
        L = torch.linalg.cholesky(G_t)
        sol = torch.cholesky_solve(R_t, L).double().numpy()
    except RuntimeError:
        sol = S12.solve_spd(G_use + np.diag(reg), RHS_use)

    dW2_K = sol[:nK * 9].T.reshape(512, nK, 3, 3)

    s2, _ = S4.TB._bn_affine(A.layer4[0].bn2)
    s2_np = s2.detach().double().numpy()

    dSKIP = None
    if has_X:
        sol_X = sol[nK * 9:nK * 9 + 256]  # (256, 512)
        dSKIP = sol_X * s2_np[None, :]

    d_bn2_bias = (sol[-1] * s2_np) if use_bias else np.zeros(512, dtype=np.float64)

    bm = copy.deepcopy(Z)
    with torch.no_grad():
        bm.layer4[0].conv2.weight[:, K] += torch.as_tensor(dW2_K, dtype=bm.layer4[0].conv2.weight.dtype)
        if use_bias:
            bm.layer4[0].bn2.bias += torch.as_tensor(d_bn2_bias, dtype=bm.layer4[0].bn2.bias.dtype)
        if has_X and dSKIP is not None:
            bm = S4.add_skip_delta(bm, dSKIP)
    return bm, dict(dW2_K=dW2_K, dSKIP=dSKIP, d_bn2_bias=d_bn2_bias)


def solve_spatial_3x3_per_child_bases(A, a40_t, D, K, ridge=1e-2, bs=250):
    """Decompose the exact 3x3 spatial-conv solution linearly across deleted children d in D:
       dW2_K = sum_{d in D} s_d * dW2_K^{(d)}  (and similarly for bn2.bias).

    Instead of solving 512 outputs directly, solves for the 9*|D| tap-level projections:
       B_tap (nK*9 + 1, nD*9) = (G + reg)^{-1} E[Phi^T unfold(a_D)]
    so that contracting tap-by-tap with W2_D[:, d, :, :] recovers the EXACT same 3x3 solution
    when all s_d = 1, while exposing exact per-child |D| multipliers for Part-2 scalar tilting!
    """
    nK, nD = len(K), len(D)
    dim = nK * 9 + 1
    G = np.zeros((dim, dim), dtype=np.float64)
    C_KD = np.zeros((dim, nD * 9), dtype=np.float64)
    n_cells = 0

    with torch.no_grad():
        for i in range(0, len(a40_t), bs):
            ab = a40_t[i:i + bs].float()
            unf_K = F.unfold(ab[:, K], kernel_size=3, padding=1).permute(0, 2, 1).reshape(-1, nK * 9)
            unf_D = F.unfold(ab[:, D], kernel_size=3, padding=1).permute(0, 2, 1).reshape(-1, nD * 9)
            Phi = torch.cat([unf_K, torch.ones((unf_K.shape[0], 1), dtype=unf_K.dtype)], dim=1)
            n_cells += Phi.shape[0]
            G += (Phi.T @ Phi).double().numpy()
            C_KD += (Phi.T @ unf_D).double().numpy()

    G /= n_cells
    C_KD /= n_cells

    tr_k = max(float(np.trace(G[:-1, :-1])) / max(nK * 9, 1), 1e-12)
    G_t = torch.from_numpy((0.5 * (G + G.T)).astype(np.float32))
    idx_k = torch.arange(nK * 9)
    G_t[idx_k, idx_k] += float(ridge * tr_k)
    G_t[-1, -1] += float(1e-6 * tr_k)
    C_t = torch.from_numpy(C_KD.astype(np.float32))
    L = torch.linalg.cholesky(G_t)
    B_full = torch.cholesky_solve(C_t, L).double().numpy()
    B_K = B_full[:-1].reshape(nK, 9, nD, 9)  # (nK, tap_k, nD, tap_d)
    B_b = B_full[-1].reshape(nD, 9)          # (nD, tap_d)

    # Note: for each child d, its write contribution is:
    #   dW2_K^{(d)}[o, k, tap_k] = sum_{tap_d} B_K[k, tap_k, d, tap_d] * W2_D[o, d, tap_d]
    #   d_bias^{(d)}[o] = s2[o] * sum_{tap_d} B_b[d, tap_d] * W2_D[o, d, tap_d]
    W2_D_flat = A.layer4[0].conv2.weight[:, D].detach().double().numpy().reshape(512, nD, 9)
    s2, _ = S4.TB._bn_affine(A.layer4[0].bn2)
    s2_np = s2.detach().double().numpy()

    # Pre-contract per-child bias vector: (nD, 512)
    child_bias = np.einsum("dt,odt->do", B_b, W2_D_flat) * s2_np[None, :]
    return dict(B_K=B_K, B_b=B_b, W2_D_flat=W2_D_flat, child_bias=child_bias, G=G)


# ===========================================================================
# 4. Built-in Self-Checks (Off-Lag Hermite & Padded 7x7 Gram Sanity)
# ===========================================================================
def run_library_self_checks(A, s3_sample):
    """Verify (1) off-lag Hermite vs MC Gaussian (>0.995 cos) and (2) 7x7 padded lag Gram."""
    rng = np.random.default_rng(1500)
    # 1) Off-lag Hermite sanity check on random 64-ch correlated pair (z(0), z(1))
    C = 64
    M = rng.standard_normal((2 * C, 2 * C)) / math.sqrt(2 * C)
    Sig_joint = M @ M.T + 0.1 * np.eye(2 * C)
    G0 = 0.5 * (Sig_joint[:C, :C] + Sig_joint[C:, C:])
    G1 = Sig_joint[:C, C:]
    # Rebuild stationary joint covariance [[G0, G1], [G1^T, G0]] ensuring PSD
    Sig_stat = np.block([[G0, 0.5 * G1], [0.5 * G1.T, G0]])
    ev = np.linalg.eigvalsh(Sig_stat)
    if ev.min() < 1e-4:
        Sig_stat += (1e-3 - ev.min()) * np.eye(2 * C)
    G0_s = Sig_stat[:C, :C]
    G1_s = Sig_stat[:C, C:]
    mu = rng.normal(-0.2, 0.5, size=C)

    G_grid = np.zeros((7, 7, C, C), dtype=np.float64)
    G_grid[0, 0] = G0_s
    G_grid[0, 1] = G1_s
    G_grid[0, -1] = G1_s.T
    h_res = biased_relu_spatial_hermite(G_grid, mu, max_lag=1, n_terms=16)

    L = np.linalg.cholesky(Sig_stat)
    z_mc = np.concatenate([mu, mu])[None, :] + rng.standard_normal((80000, 2 * C)) @ L.T
    a_mc = np.maximum(z_mc, 0.0)
    a0, a1 = a_mc[:, :C], a_mc[:, C:]
    cov1_mc = (a0.T @ a1) / len(a0) - np.outer(a0.mean(0), a1.mean(0))
    cov1_h = h_res["Cov_grid"][0, 1]
    cos_offlag = float(np.sum(cov1_h * cov1_mc) / max(np.linalg.norm(cov1_h) * np.linalg.norm(cov1_mc), 1e-12))

    # 2) FFT conv vs direct sum check on tiny 3x3 kernel
    S_t = np.zeros((15, 15, 8, 8), dtype=np.float64)
    A0 = rng.standard_normal((8, 8))
    S_t[0, 0] = A0 @ A0.T
    B1 = rng.standard_normal((8, 8)) * 0.2
    S_t[0, 1] = B1
    S_t[0, -1] = B1.T
    Wk = rng.standard_normal((6, 8, 3, 3))
    S_fft = conv_spatial_cov_fft(S_t, Wk, stride=2, max_lag_out=1)
    # Direct exact sum at lag (0, 1) with stride 2
    S_dir = np.zeros((6, 6), dtype=np.float64)
    for u1 in range(3):
        for v1 in range(3):
            for u2 in range(3):
                for v2 in range(3):
                    dy = 0 + (u2 - u1)
                    dx = 2 + (v2 - v1)
                    S_dir += Wk[:, :, u1, v1] @ S_t[dy % 15, dx % 15] @ Wk[:, :, u2, v2].T
    fft_err = float(np.max(np.abs(S_fft[0, 1] - S_dir)))

    # 3) Padded 7x7 lag Gram vs direct unfold Gram on real s3_sample
    b0 = A.layer4[0].eval()
    with torch.no_grad():
        a40 = F.relu(b0.bn1(b0.conv1(s3_sample.float())))
    emp = compute_empirical_spatial_moments_from_tensors(s3_sample, a40)
    D_t, K_t = list(range(16)), list(range(16, 48))
    W2_D = b0.conv2.weight[:, D_t].detach().double().numpy()
    G_lag, RHS_lag = build_padded_3x3_gram_from_lags(emp["M2_A_lags"], emp["m1_A"], D_t, K_t, W2_D)
    G_dir, RHS_dir = compute_spatial_3x3_gram_from_a40(A, a40, D_t, K_t)
    cos_G = float(np.sum(G_lag * G_dir) / max(np.linalg.norm(G_lag) * np.linalg.norm(G_dir), 1e-12))
    cos_RHS = float(np.sum(RHS_lag * RHS_dir) / max(np.linalg.norm(RHS_lag) * np.linalg.norm(RHS_dir), 1e-12))

    return dict(
        offlag_hermite_vs_mc_cos=round(cos_offlag, 5),
        fft_conv_max_err=float(fft_err),
        padded_7x7_G_cos=round(cos_G, 5),
        padded_7x7_RHS_cos=round(cos_RHS, 5),
    )

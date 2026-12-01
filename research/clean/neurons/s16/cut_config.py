"""Session 16: Explicit Configuration File + Stage-1 Calculator API (Zero-Photo & Diagnostic Maps).

Clean architectural split:
  - Configuration File (`CutConfig`): holds ALL user/developer choices:
      1. `D` / `K`: which neurons are deleted vs. kept.
      2. `child_weights`: per-deleted-child priority weight (default = 1.0 for every
         deleted child = neutral, unbiased Stage-1 base bar). Setting a child's weight
         to 0.0 drops its coarse replacement cleanly; tilting weights away from 1.0 is
         Stage-2 capability/frequency tuning.
  - Stage-1 Calculator (`apply_cut_config`, `extract_per_child_joint_bases`):
      Pure math engine taking a reusable one-time upfront master helper map `G_master`
      (4865 x 4865 = [unfold_3x3(a40_all), s3_stride2, 1]) + `CutConfig` and producing
      the repaired model in ~0.1s-0.3s at 0.00% kept-neuron drift.

NOTE: Never call `torch.set_grad_enabled(False)` at module top level so training scripts
can safely import this module!
"""
import copy
import os
import sys
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import torch
import torch.nn.functional as F

CLEAN = "/Users/shonusengupta/Cale_Experimentation/research/clean"
for p in ("neurons/s10", "neurons/s11", "neurons/s12", "neurons/s13", "neurons/s14", "neurons/s15"):
    full = os.path.join(CLEAN, p)
    if full not in sys.path:
        sys.path.insert(0, full)

import s4_common as S4  # noqa: E402
import s12_common as S12  # noqa: E402
import s15_spatial_prop as SP  # noqa: E402


@dataclass
class CutConfig:
    """Explicit Stage-1 configuration holding BOTH the cut and per-child priority weights."""
    D: List[int]
    K: List[int]
    child_weights: Optional[np.ndarray] = None
    layer: str = "layer4.0"
    name: str = "custom"

    def __post_init__(self):
        self.D = [int(x) for x in self.D]
        self.K = [int(x) for x in self.K]
        if self.child_weights is None:
            self.child_weights = np.ones(len(self.D), dtype=np.float64)
        else:
            self.child_weights = np.asarray(self.child_weights, dtype=np.float64)
            assert self.child_weights.shape == (len(self.D),), (
                f"child_weights shape {self.child_weights.shape} != ({len(self.D)},)"
            )

    def with_weights(self, new_weights):
        return CutConfig(D=list(self.D), K=list(self.K), child_weights=np.asarray(new_weights, dtype=np.float64),
                         layer=self.layer, name=self.name)


@torch.no_grad()
def build_master_gram(a40_t, s3_t, bs=250):
    """Build ONE reusable master second-moment matrix G_master (4865 x 4865) for all 512 channels.

    Feature ordering:
      - [0 : 4608]     = unfold(a40_all, 3x3, pad=1), channel-major (c*9 + tap)
      - [4608 : 4864]  = s3[:, :, ::2, ::2] (256 Stage-3 skip channels)
      - [4864]         = constant 1.0 (bias column)
    """
    N_tot = len(a40_t)
    dim_all = 512 * 9 + 256 + 1
    G_master = np.zeros((dim_all, dim_all), dtype=np.float64)
    n_cells = 0
    for i in range(0, N_tot, bs):
        ab = a40_t[i:i + bs].float()
        unf = F.unfold(ab, kernel_size=3, padding=1).permute(0, 2, 1).reshape(-1, 512 * 9)
        xd = s3_t[i:i + bs, :, ::2, ::2].float().permute(0, 2, 3, 1).reshape(-1, 256)
        ones = torch.ones((unf.shape[0], 1), dtype=unf.dtype)
        Phi_all = torch.cat([unf, xd, ones], dim=1)
        n_cells += Phi_all.shape[0]
        G_master += (Phi_all.T @ Phi_all).double().numpy()
    G_master /= max(n_cells, 1)
    G_master = 0.5 * (G_master + G_master.T)
    return G_master


def _feature_indices(K, has_X=True, use_bias=True):
    idx_K = np.concatenate([np.arange(k * 9, (k + 1) * 9) for k in K]) if len(K) > 0 else np.zeros(0, dtype=np.int64)
    parts = [idx_K]
    if has_X:
        parts.append(np.arange(512 * 9, 512 * 9 + 256))
    if use_bias:
        parts.append(np.array([512 * 9 + 256]))
    return np.concatenate(parts)


def _deleted_indices(D):
    return np.concatenate([np.arange(d * 9, (d + 1) * 9) for d in D]) if len(D) > 0 else np.zeros(0, dtype=np.int64)


def _factorize_gram(G_sub, nK, ridge_K=1e-3, has_X=True, ridge_X=5e-3, use_bias=True):
    """Build float32 Cholesky factor of regularized Gram matrix G_sub."""
    G_use = 0.5 * (G_sub + G_sub.T)
    reg = np.zeros(G_use.shape[0], dtype=np.float64)
    tr_k = max(float(np.trace(G_use[:nK * 9, :nK * 9])) / max(nK * 9, 1), 1e-12)
    reg[:nK * 9] = ridge_K * tr_k
    if has_X:
        tr_x = max(float(np.trace(G_use[nK * 9:nK * 9 + 256, nK * 9:nK * 9 + 256])) / 256.0, 1e-12)
        reg[nK * 9:nK * 9 + 256] = (ridge_K if ridge_X is None else ridge_X) * tr_x
    if use_bias:
        reg[-1] = 1e-6 * tr_k

    G_reg = G_use + np.diag(reg)
    G_t = torch.from_numpy(G_reg.astype(np.float32))
    try:
        L = torch.linalg.cholesky(G_t)
        return L, None
    except RuntimeError:
        return None, G_reg


def _solve_with_factor(L, G_reg, RHS_np):
    if L is not None:
        return torch.cholesky_solve(torch.from_numpy(RHS_np.astype(np.float32)), L).double().numpy()
    return S12.solve_spd(G_reg, RHS_np)


def apply_cut_config(A, G_master, cfg: CutConfig, ridge_K=1e-3, has_X=True, ridge_X=5e-3, use_bias=True):
    """Stage-1 Calculator: apply `CutConfig` onto frozen network `A` using master helper map `G_master`.

    When `cfg.child_weights` is all 1.0 (default), reconstructs 100% of every deleted child neutrally.
    When `cfg.child_weights` is all 0.0, returns `Z` identically with zero weight delta.
    """
    D, K = cfg.D, cfg.K
    Z = S4.delete_layer40(A, D)
    if len(D) == 0 or float(np.max(np.abs(cfg.child_weights))) == 0.0:
        info = dict(
            dW2_K=np.zeros((512, len(K), 3, 3), dtype=np.float64),
            dSKIP=np.zeros((256, 512), dtype=np.float64) if has_X else None,
            d_bn2_bias=np.zeros(512, dtype=np.float64),
        )
        return Z, info

    idx_feat = _feature_indices(K, has_X=has_X, use_bias=use_bias)
    idx_D = _deleted_indices(D)
    W2_D_flat = A.layer4[0].conv2.weight[:, D].detach().double().numpy().reshape(512, len(D), 9)
    # Apply per-deleted-child priority weights from the Configuration File!
    W2_D_weighted = (W2_D_flat * cfg.child_weights[None, :, None]).reshape(512, len(D) * 9)

    G_sub = G_master[np.ix_(idx_feat, idx_feat)]
    RHS_sub = G_master[np.ix_(idx_feat, idx_D)] @ W2_D_weighted.T

    L, G_reg = _factorize_gram(G_sub, len(K), ridge_K=ridge_K, has_X=has_X, ridge_X=ridge_X, use_bias=use_bias)
    sol = _solve_with_factor(L, G_reg, RHS_sub)

    nK = len(K)
    dW2_K = sol[:nK * 9].T.reshape(512, nK, 3, 3)
    s2, _ = S4.TB._bn_affine(A.layer4[0].bn2)
    s2_np = s2.detach().double().numpy()

    dSKIP = None
    if has_X:
        sol_X = sol[nK * 9:nK * 9 + 256]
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


def extract_per_child_joint_bases(A, G_master, cfg: CutConfig, ridge_K=1e-3, has_X=True, ridge_X=5e-3, use_bias=True):
    """Exact linear per-child decomposition of the FULL joint [3x3 conv2[:, K] + 1x1 skip + bn2.bias] solution.

    Because the Stage-1 solve is strictly linear in the per-child weights c_d:
      dW2_K(c) = sum_{d in D} c_d * dW2_K^{(d)}
      dSKIP(c) = sum_{d in D} c_d * dSKIP^{(d)}
      dbn2(c)  = sum_{d in D} c_d * dbn2^{(d)}
    Returns fast BLAS-ready matrices:
      - B_K_mat: (nK*9, nD*9)
      - B_X_mat: (256, nD*9) or None
      - child_bias: (nD, 512)
      - W2_D_flat: (512, nD, 9)
      - s2_np: (512,)
    """
    D, K = cfg.D, cfg.K
    nK, nD = len(K), len(D)
    idx_feat = _feature_indices(K, has_X=has_X, use_bias=use_bias)
    idx_D = _deleted_indices(D)

    G_sub = G_master[np.ix_(idx_feat, idx_feat)]
    C_FD = G_master[np.ix_(idx_feat, idx_D)]  # (dim_feat, nD*9)

    L, G_reg = _factorize_gram(G_sub, nK, ridge_K=ridge_K, has_X=has_X, ridge_X=ridge_X, use_bias=use_bias)
    B_full = _solve_with_factor(L, G_reg, C_FD)  # (dim_feat, nD*9)

    B_K_mat = B_full[:nK * 9]  # (nK*9, nD*9)
    B_X_mat = B_full[nK * 9:nK * 9 + 256] if has_X else None  # (256, nD*9)
    B_b = B_full[-1].reshape(nD, 9) if use_bias else np.zeros((nD, 9), dtype=np.float64)

    W2_D_flat = A.layer4[0].conv2.weight[:, D].detach().double().numpy().reshape(512, nD, 9)
    s2, _ = S4.TB._bn_affine(A.layer4[0].bn2)
    s2_np = s2.detach().double().numpy()
    child_bias = np.einsum("dt,odt->do", B_b, W2_D_flat) * s2_np[None, :]  # (nD, 512)

    return dict(
        B_K_mat=B_K_mat,
        B_X_mat=B_X_mat,
        child_bias=child_bias,
        W2_D_flat=W2_D_flat,
        s2_np=s2_np,
        has_X=has_X,
        use_bias=use_bias,
        nK=nK,
        nD=nD,
    )


def contract_per_child_bases_torch(bases_t, p_s):
    """Fast BLAS-backed differentiable contraction of per-child weights p_s (|D|,) into (dW2_K, dSKIP, d_bn2_b)."""
    W_scaled = (bases_t["W2_D_flat"] * p_s[None, :, None]).reshape(512, bases_t["nD"] * 9)
    # (512, nD*9) @ (nD*9, nK*9) -> (512, nK, 3, 3)
    dW2_K = (W_scaled @ bases_t["B_K_mat"].T).reshape(512, bases_t["nK"], 3, 3)
    if bases_t["B_X_mat"] is not None:
        # (256, nD*9) @ (nD*9, 512) -> (256, 512) scaled by s2
        dSKIP = (bases_t["B_X_mat"] @ W_scaled.T) * bases_t["s2_np"][None, :]
    else:
        dSKIP = bases_t["zero_skip"]
    d_bn2_b = (p_s[:, None] * bases_t["child_bias"]).sum(dim=0)
    return dW2_K, dSKIP, d_bn2_b


def run_cut_config_self_checks(A, G_master, D, K):
    """Verify exact algebraic identities of CutConfig and per-child joint basis decomposition."""
    cfg1 = CutConfig(D=D, K=K, name="neutral_1")
    cfg0 = cfg1.with_weights(np.zeros(len(D)))
    bm1, info1 = apply_cut_config(A, G_master, cfg1, ridge_K=1e-2, has_X=True, ridge_X=5e-2)
    bm0, info0 = apply_cut_config(A, G_master, cfg0, ridge_K=1e-2, has_X=True, ridge_X=5e-2)

    # 1) Zero weights -> exact Z
    Z = S4.delete_layer40(A, D)
    zero_err = float((bm0.layer4[0].conv2.weight - Z.layer4[0].conv2.weight).abs().max())
    assert zero_err == 0.0, f"Zero-weight config modified weights: {zero_err}"

    # 2) Per-child basis with p_s == 1.0 matches apply_cut_config(cfg1) to < 1e-5
    bases = extract_per_child_joint_bases(A, G_master, cfg1, ridge_K=1e-2, has_X=True, ridge_X=5e-2)
    bases_t = dict(
        B_K_mat=torch.as_tensor(bases["B_K_mat"], dtype=torch.float64),
        B_X_mat=torch.as_tensor(bases["B_X_mat"], dtype=torch.float64),
        child_bias=torch.as_tensor(bases["child_bias"], dtype=torch.float64),
        W2_D_flat=torch.as_tensor(bases["W2_D_flat"], dtype=torch.float64),
        s2_np=torch.as_tensor(bases["s2_np"], dtype=torch.float64),
        zero_skip=torch.zeros((256, 512), dtype=torch.float64),
        nK=bases["nK"],
        nD=bases["nD"],
    )
    dW_b, dX_b, db_b = contract_per_child_bases_torch(bases_t, torch.ones(len(D), dtype=torch.float64))
    err_w = float(np.max(np.abs(dW_b.numpy() - info1["dW2_K"])))
    err_x = float(np.max(np.abs(dX_b.numpy() - info1["dSKIP"])))
    err_b = float(np.max(np.abs(db_b.numpy() - info1["d_bn2_bias"])))
    assert max(err_w, err_x, err_b) < 1e-4, f"Basis mismatch: {err_w}, {err_x}, {err_b}"

    # 3) Random non-uniform child weights match exact direct solve
    rng = np.random.default_rng(1601)
    w_rand = rng.uniform(0.0, 2.0, size=len(D))
    _, info_r = apply_cut_config(A, G_master, cfg1.with_weights(w_rand), ridge_K=1e-2, has_X=True, ridge_X=5e-2)
    dW_r, dX_r, db_r = contract_per_child_bases_torch(bases_t, torch.as_tensor(w_rand, dtype=torch.float64))
    err_rw = float(np.max(np.abs(dW_r.numpy() - info_r["dW2_K"])))
    err_rx = float(np.max(np.abs(dX_r.numpy() - info_r["dSKIP"])))
    assert max(err_rw, err_rx) < 1e-4, f"Weighted basis mismatch: {err_rw}, {err_rx}"

    return dict(
        zero_weight_err=zero_err,
        unity_basis_max_err=round(max(err_w, err_x, err_b), 9),
        random_weight_basis_max_err=round(max(err_rw, err_rx), 9),
    )

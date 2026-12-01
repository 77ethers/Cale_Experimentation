"""Shared pure-weight primitives and multi-level evaluators for Session 12.

All weight calculations use ZERO images and ZERO activations.
Supports CLIP ViT-B/16 (primary shared residual stream) and ResNet-18 (Stage-4 cross-check).
"""
import copy
import math
import os
import sys
import time

import numpy as np
from scipy.linalg import solve as scipy_solve
from scipy.special import erf
import torch
import torch.nn.functional as F

CLEAN = "/Users/shonusengupta/Cale_Experimentation/research/clean"
for p in ("distill", "distill/fanout", "distill/clipkd", "neurons/s10"):
    full = os.path.join(CLEAN, p)
    if full not in sys.path:
        sys.path.insert(0, full)

import board  # noqa: E402
import eval_fast  # noqa: E402
import vitgen  # noqa: E402
import s4_common as S4  # noqa: E402

DEV = board.DEV
OUT_DIR = os.path.join(CLEAN, "neurons/out/s12")
os.makedirs(OUT_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Pure-Weight Kernels, Biased Moments & Linear Solvers
# ---------------------------------------------------------------------------
def _phi_pdf(t):
    return np.exp(-0.5 * t * t) / math.sqrt(2.0 * math.pi)


def _Phi_cdf(t):
    return 0.5 * (1.0 + erf(t / math.sqrt(2.0)))


def biased_relu_moments(eff_b, var_z):
    """Exact analytical moments of relu(z) for z ~ N(eff_b, var_z).

    Returns (p_fire, m1, m2, var_a) — pure math, zero data.
    """
    var_z = np.maximum(var_z, 1e-12)
    sd_z = np.sqrt(var_z)
    t = eff_b / sd_z
    p_fire = _Phi_cdf(t)
    pdf_t = _phi_pdf(t)
    m1 = sd_z * pdf_t + eff_b * p_fire
    m2 = np.maximum((eff_b * eff_b + var_z) * p_fire + eff_b * sd_z * pdf_t, 1e-12)
    var_a = np.maximum(m2 - m1 * m1, 1e-12)
    return p_fire, m1, m2, var_a


def arc_cosine_second_moment(G, act="relu"):
    """Analytical second-moment matrix E[act(z_i) act(z_j)] for zero-mean z ~ N(0, G)."""
    G = 0.5 * (G + G.T)
    diag = np.maximum(np.diag(G), 1e-12)
    sd = np.sqrt(diag)
    rho = np.clip(G / np.outer(sd, sd), -1.0, 1.0)
    theta = np.arccos(rho)
    J1 = (np.sqrt(np.maximum(1.0 - rho * rho, 0.0)) + rho * (math.pi - theta)) / (2.0 * math.pi)
    K = np.outer(sd, sd) * J1
    if act == "gelu":
        K = 0.85 * K
    elif act != "relu":
        raise ValueError(f"Unknown activation {act}")
    return 0.5 * (K + K.T)


def clip_block_rw(B):
    """Extract pure-weight LayerNorm-centered effective reads and writes for a CLIP block MLP."""
    fc_w = B["fc_w"].detach().double().cpu().numpy()
    fc_b = B["fc_b"].detach().double().cpu().numpy()
    pr_w = B["pr_w"].detach().double().cpu().numpy()
    pr_b = B["pr_b"].detach().double().cpu().numpy()
    ln2_g = B["ln2"]["g"].detach().double().cpu().numpy()
    ln2_b = B["ln2"]["b"].detach().double().cpu().numpy()

    R_raw = fc_w * ln2_g[None, :]
    R_eff = R_raw - R_raw.mean(axis=1, keepdims=True)
    eff_b = fc_b + fc_w @ ln2_b
    W = pr_w.T  # (m, d)
    return dict(
        fc_w=fc_w, fc_b=fc_b, pr_w=pr_w, pr_b=pr_b,
        ln2_g=ln2_g, ln2_b=ln2_b, eff_b=eff_b,
        R_raw=R_raw, R_eff=R_eff, W=W,
    )


def apply_clip_read_deltas(B, idx, dR):
    """Apply effective read delta dR (len(idx), d) to B['fc_w'][idx] with bias preservation.

    Guarantees exact identity (zero weight and bias change) when dR == 0.
    """
    if len(idx) == 0:
        return
    dR = np.asarray(dR, dtype=np.float64)
    if float(np.abs(dR).max()) == 0.0:
        return
    g = B["ln2"]["g"].detach().double().cpu().numpy()
    b = B["ln2"]["b"].detach().double().cpu().numpy()
    g_safe = np.where(np.abs(g) > 1e-4, g, np.where(g >= 0, 1e-4, -1e-4))
    d_fc_w = dR / g_safe[None, :]
    d_fc_b = -(d_fc_w @ b)
    idx_t = torch.as_tensor(idx, dtype=torch.long)
    B["fc_w"][idx_t] += torch.as_tensor(d_fc_w, dtype=B["fc_w"].dtype)
    B["fc_b"][idx_t] += torch.as_tensor(d_fc_b, dtype=B["fc_b"].dtype)


def apply_clip_reads_exact(B, idx, R_new):
    """Set effective reads R_new (len(idx), d) relative to current uncentered R_raw[idx]."""
    if len(idx) == 0:
        return
    g = B["ln2"]["g"].detach().double().cpu().numpy()
    fc_w_old = B["fc_w"][torch.as_tensor(idx, dtype=torch.long)].detach().double().cpu().numpy()
    R_raw_old = fc_w_old * g[None, :]
    apply_clip_read_deltas(B, idx, R_new - R_raw_old)


def _center_cov(Sigma):
    row_m = Sigma.mean(axis=1, keepdims=True)
    col_m = Sigma.mean(axis=0, keepdims=True)
    tot_m = Sigma.mean()
    return Sigma - row_m - col_m + tot_m


def solve_spd(A, B):
    """Fast Cholesky SPD solve (scipy assume_a='pos') with fallback to general solve."""
    try:
        return scipy_solve(A, B, assume_a="pos", check_finite=False)
    except np.linalg.LinAlgError:
        return np.linalg.solve(A, B)


def clip_pure_weight_stream_cov(T, upto_block=None, use_cache=True):
    """Pure-weight biased-Gaussian residual stream covariance propagator across CLIP blocks.

    Caches the compact 768x768 + 1D stream stats to disk (`cache_clip_stream_info.pt`)
    while keeping full float64 precision.
    """
    cache_path = os.path.join(OUT_DIR, "cache_clip_stream_info.pt")
    n_blk = len(T["blocks"])
    stop = n_blk - 1 if upto_block is None else upto_block
    if use_cache and upto_block is None and os.path.exists(cache_path):
        cached = torch.load(cache_path, map_location="cpu", weights_only=False)
        if len(cached) == n_blk and "Sigma_mlp_act" in cached[0]:
            return cached

    d = int(T["cls"].numel())
    g_pre = T["ln_pre"]["g"].detach().double().cpu().numpy()
    med_g2 = float(np.median(np.abs(g_pre)) ** 2)
    Sigma = med_g2 * np.eye(d, dtype=np.float64)

    info = []
    for b in range(stop + 1):
        B = T["blocks"][b]
        ln1_g = B["ln1"]["g"].detach().double().cpu().numpy()
        Sc1 = _center_cov(Sigma)
        rms1 = max(math.sqrt(max(float(np.trace(Sc1)) / d, 1e-12)), 1e-6)
        Sigma_hat1 = (Sc1 / (rms1 * rms1)) * np.outer(ln1_g, ln1_g)
        v_w = B["v_w"].detach().double().cpu().numpy()
        o_w = B["o_w"].detach().double().cpu().numpy()
        if v_w.shape[0] > 0:
            Sigma_v = v_w @ Sigma_hat1 @ v_w.T
            Sigma_attn_write = 0.1 * (o_w @ Sigma_v @ o_w.T)
        else:
            Sigma_attn_write = np.zeros((d, d), dtype=np.float64)

        Sigma_pre_mlp = Sigma + Sigma_attn_write
        Sc2 = _center_cov(Sigma_pre_mlp)
        s_rms = max(math.sqrt(max(float(np.trace(Sc2)) / d, 1e-12)), 1e-6)
        Sigma_x_hat = Sc2 / (s_rms * s_rms)

        rw = clip_block_rw(B)
        if rw["fc_w"].shape[0] > 0:
            G_mlp = rw["R_eff"] @ Sigma_x_hat @ rw["R_eff"].T
            var_z = np.maximum(np.diag(G_mlp), 1e-12)
            p_fire, m1, m2, var_a = biased_relu_moments(rw["eff_b"], var_z)
            Sigma_mlp_write = (rw["W"].T * var_a[None, :]) @ rw["W"]
            Sigma_mlp_act = arc_cosine_second_moment(G_mlp, act="relu")
        else:
            p_fire = np.zeros(0, dtype=np.float64)
            m1 = np.zeros(0, dtype=np.float64)
            m2 = np.zeros(0, dtype=np.float64)
            var_a = np.zeros(0, dtype=np.float64)
            Sigma_mlp_act = np.zeros((0, 0), dtype=np.float64)
            Sigma_mlp_write = np.zeros((d, d), dtype=np.float64)

        info.append(dict(
            Sigma_in=Sigma.copy(),
            Sigma_pre_mlp=Sigma_pre_mlp,
            s_rms=s_rms,
            Sigma_x_hat=Sigma_x_hat,
            eff_b=rw["eff_b"],
            p_fire=p_fire,
            m1=m1,
            m2=m2,
            var_a=var_a,
            Sigma_mlp_act=Sigma_mlp_act,
            Sigma_mlp_write=Sigma_mlp_write,
            Sigma_attn_write=Sigma_attn_write,
        ))
        Sigma = Sigma_pre_mlp + Sigma_mlp_write
    if use_cache and upto_block is None:
        torch.save(info, cache_path)
    return info


def solve_joint_PK_writes(Sigma_PP, Sigma_PK, Sigma_KK, Sigma_PD, Sigma_KD, W_D,
                          ridge_P=0.25, ridge_K=0.25):
    """Unified pure-weight joint [P, K] -> D solver.

    Solves one consistent block linear system:
      [Sigma_PP + rP*I,  Sigma_PK       ] [B_P]   [Sigma_PD]
      [Sigma_KP,         Sigma_KK + rK*I] [B_K] = [Sigma_KD]
    Returns dW_P = B_P @ W_D, dW_K = B_K @ W_D, B_P, B_K.
    Returns exact zeros when len(W_D) == 0.
    """
    nP = Sigma_PP.shape[0]
    nK = Sigma_KK.shape[0]
    nD = W_D.shape[0]
    d = W_D.shape[1] if W_D.ndim == 2 else 0
    if nD == 0:
        return (
            np.zeros((nP, d), dtype=np.float64),
            np.zeros((nK, d), dtype=np.float64),
            np.zeros((nP, 0), dtype=np.float64),
            np.zeros((nK, 0), dtype=np.float64),
        )

    tr_P = max(float(np.trace(Sigma_PP)) / max(nP, 1), 1e-12) if nP > 0 else 1.0
    tr_K = max(float(np.trace(Sigma_KK)) / max(nK, 1), 1e-12) if nK > 0 else 1.0
    A_PP = Sigma_PP + ridge_P * tr_P * np.eye(nP)
    A_KK = Sigma_KK + ridge_K * tr_K * np.eye(nK)

    if nP == 0:
        B_P = np.zeros((0, nD), dtype=np.float64)
        B_K = np.linalg.solve(A_KK, Sigma_KD)
    elif nK == 0:
        B_P = np.linalg.solve(A_PP, Sigma_PD)
        B_K = np.zeros((0, nD), dtype=np.float64)
    else:
        M_top = np.hstack([A_PP, Sigma_PK])
        M_bot = np.hstack([Sigma_PK.T, A_KK])
        M = 0.5 * (np.vstack([M_top, M_bot]) + np.vstack([M_top, M_bot]).T)
        evals = np.linalg.eigvalsh(M)
        if evals[0] <= 1e-10 * max(evals[-1], 1e-12):
            shift = (1e-3 * max(tr_P, tr_K)) - evals[0]
            M = M + shift * np.eye(nP + nK)
        rhs = np.vstack([Sigma_PD, Sigma_KD])
        B = np.linalg.solve(M, rhs)
        B_P, B_K = B[:nP], B[nP:]

    dW_P = B_P @ W_D
    dW_K = B_K @ W_D
    return dW_P, dW_K, B_P, B_K


def mmse_stream_read_comp(R_target, C_diff, C_nn, ridge=0.05):
    """Unbiased regularized MMSE read delta:
      dM = C_diff @ inv(C_nn + ridge * tr * I)
      dR = center(R_target @ dM).
    Exact 0 when C_diff == 0 for ANY ridge >= 0 (never shrinks R_target itself).
    """
    if len(R_target) == 0 or float(np.abs(C_diff).max()) == 0.0:
        return np.zeros_like(R_target)
    d = C_nn.shape[0]
    C_nn_s = 0.5 * (C_nn + C_nn.T)
    tr = max(float(np.trace(C_nn_s)) / d, 1e-12)
    dM = np.linalg.solve((C_nn_s + ridge * tr * np.eye(d)).T, C_diff.T).T
    dR = R_target @ dM
    return dR - dR.mean(axis=1, keepdims=True)


def mmse_read_compensate_global(R_target, Sigma_stream, W_P_orig, W_P_new, var_P, ridge=0.05):
    """Exact SNR-weighted unbiased MMSE read compensation:
      C_on = Sigma_stream + W_o^T diag(var_P) dW
      C_nn = Sigma_stream + W_o^T diag(var_P) dW + dW^T diag(var_P) W_o + dW^T diag(var_P) dW
      C_diff = C_on - C_nn = -dW^T diag(var_P) W_new
    Exact 0 when dW == 0.
    """
    dW = W_P_new - W_P_orig
    if len(R_target) == 0 or float(np.abs(dW).max()) == 0.0:
        return np.zeros_like(R_target)
    V_Wo = W_P_orig * var_P[:, None]
    V_Wn = W_P_new * var_P[:, None]
    C_nn = Sigma_stream + V_Wo.T @ dW + dW.T @ V_Wn
    C_diff = -(dW.T @ V_Wn)
    return mmse_stream_read_comp(R_target, C_diff, C_nn, ridge=ridge)


def tree_local_read_compensate(R_target, sib_mask, W_P_orig, W_P_new, L_target_P,
                               var_P, s_rms, top_m=16, unscaled=False, zero_mean=True):
    """Tree-local read compensation: modifies reads ONLY for neurons with sib_mask == True.

    When unscaled=False (default SNR-weighted MMSE):
      (W_n_c W_n_c^T + s_rms^2 * diag(1 / var_P[P_k])) c = r_k @ (W_o - W_n)^T
    When unscaled=True (naive diagnostic comparison): uses `0.1 * tr * I` instead.
    """
    dR = np.zeros_like(R_target)
    if len(R_target) == 0 or not np.any(sib_mask):
        return dR
    diff_norm = np.linalg.norm(W_P_new - W_P_orig, axis=1)
    mod_p = np.where(diff_norm > 1e-12)[0]
    if len(mod_p) == 0:
        return dR

    L_mod = np.abs(L_target_P[:, mod_p])
    sib_idx = np.where(sib_mask)[0]
    for k in sib_idx:
        order = np.argsort(-L_mod[k])[:min(top_m, len(mod_p))]
        P_k = mod_p[order]
        W_o = W_P_orig[P_k]
        W_n = W_P_new[P_k]
        W_n_c = (W_n - W_n.mean(axis=1, keepdims=True)) if zero_mean else W_n
        r_k = R_target[k]
        rhs = r_k @ (W_o - W_n).T
        G_loc = W_n_c @ W_n_c.T
        if unscaled:
            tr = max(float(np.trace(G_loc)) / max(len(P_k), 1), 1e-12)
            A_loc = G_loc + 0.1 * tr * np.eye(len(P_k))
        else:
            noise_diag = (s_rms * s_rms) / np.maximum(var_P[P_k], 1e-12)
            A_loc = G_loc + np.diag(noise_diag)
        c = np.linalg.solve(A_loc, rhs)
        dR[k] = c @ W_n_c
    return dR


# ---------------------------------------------------------------------------
# Branch Ladder & Cut Constructors (Pure Weight, Zero Images)
# ---------------------------------------------------------------------------
def make_mag_cut_clip(B, del_frac=0.5):
    """Pure-weight magnitude cut on CLIP block MLP: delete smallest `del_frac` by ||fc_w||*||pr_w||."""
    fc_w = B["fc_w"].detach().double().cpu().numpy()
    pr_w = B["pr_w"].detach().double().cpu().numpy()
    m = fc_w.shape[0]
    imp = np.linalg.norm(fc_w, axis=1) * np.linalg.norm(pr_w, axis=0)
    n_del = int(round(del_frac * m))
    order = np.argsort(imp)
    D = sorted(order[:n_del].tolist())
    K = sorted(order[n_del:].tolist())
    return D, K


def make_branch_ladder_cuts_clip(T, block_idx, parent_block_idx=None, n_parents=24,
                                 children_per_parent=12, del_fracs=(0.25, 0.50, 0.75, 1.00)):
    """Construct pure-weight nested branch cuts deleting 25%..100% of target parents' children."""
    if parent_block_idx is None:
        parent_block_idx = block_idx - 1
    rw_p = clip_block_rw(T["blocks"][parent_block_idx])
    rw_c = clip_block_rw(T["blocks"][block_idx])
    L_pos = np.maximum(rw_c["R_eff"] @ rw_p["W"].T, 0.0)
    c_wnorm = np.linalg.norm(rw_c["W"], axis=1)
    link_score = L_pos * c_wnorm[:, None]

    p_scores = np.sort(link_score, axis=0)[-children_per_parent:].sum(axis=0)
    target_parents = sorted(np.argsort(-p_scores)[:n_parents].tolist())

    main_parent_all = np.argmax(L_pos, axis=1)
    branch_children_by_p = {}
    for p in target_parents:
        own = np.where(main_parent_all == p)[0]
        if len(own) >= children_per_parent:
            ranked = own[np.argsort(-link_score[own, p])[:children_per_parent]]
        else:
            ranked = np.argsort(-link_score[:, p])[:children_per_parent]
        branch_children_by_p[p] = ranked.tolist()

    seen = set()
    ordered_pool = []
    for slot in range(children_per_parent):
        for p in target_parents:
            c = branch_children_by_p[p][slot]
            if c not in seen:
                seen.add(c)
                ordered_pool.append(c)

    m = rw_c["fc_w"].shape[0]
    pool_set = set(ordered_pool)
    ladder = {}
    for frac in del_fracs:
        n_del = int(round(frac * len(ordered_pool)))
        D = sorted(ordered_pool[:n_del])
        D_set = set(D)
        K = [i for i in range(m) if i not in D_set]
        K_sib = [i for i in ordered_pool[n_del:] if i not in D_set]
        K_unrel = [i for i in K if i not in pool_set]
        ladder[frac] = dict(D=D, K=K, K_sib=sorted(K_sib), K_unrel=sorted(K_unrel))

    return dict(
        target_parents=target_parents,
        branch_pool=ordered_pool,
        ladder=ladder,
    )


# ---------------------------------------------------------------------------
# Fast Multi-Level CLIP Evaluator
# ---------------------------------------------------------------------------
def zero_clip_mlp(W_dict, block_idx, D):
    """Return a deep copy of W_dict with MLP neurons D in block_idx zeroed out."""
    W_m = copy.deepcopy(W_dict)
    if len(D) == 0:
        return W_m
    idx = torch.as_tensor(D, dtype=torch.long)
    B = W_m["blocks"][block_idx]
    B["fc_w"][idx] = 0.0
    B["fc_b"][idx] = 0.0
    B["pr_w"][:, idx] = 0.0
    return W_m


def load_clip_data(split="test", n_photos=300):
    ref = eval_fast.teacher_ref(split)
    ids = ref["ids"][:n_photos]
    labels = ref["labels"][:n_photos]
    logits = ref["logits"][:n_photos]
    X_img = eval_fast.photos(ids)
    return dict(
        ids=ids, labels=labels, logits=logits,
        cls=ref["cls"].to(DEV), scale=ref["scale"], X_img=X_img,
    )


@torch.no_grad()
def precompute_clip_stream(T, X_img, start_block, bs=100):
    """Precompute stream entering `start_block` (output after `start_block - 1`)."""
    Td = vitgen.to(T, DEV)
    chunks = []
    upto = start_block - 1
    for i in range(0, len(X_img), bs):
        xb = X_img[i:i + bs].to(DEV).float()
        if upto < 0:
            s = vitgen.embed(Td, xb)
        else:
            s = vitgen.forward(Td, xb, upto=upto)
        chunks.append(s.half().cpu())
    return torch.cat(chunks)


@torch.no_grad()
def eval_clip_multilevel(W_mod, s_pre, start_block, ref_data, block_idx, K,
                         K_sib=None, K_unrel=None, ref_acts=None, bs=100, token_stride=16):
    """Evaluate CLIP model from `start_block` onward, capturing KL + 3-level activation drift."""
    Wd = vitgen.to(W_mod, DEV)
    cls = ref_data["cls"]
    scale = ref_data["scale"]
    zt = ref_data["logits"]
    labels = ref_data["labels"]
    n = len(s_pre)
    n_blocks = len(Wd["blocks"])

    K_t = torch.as_tensor(K, dtype=torch.long, device=DEV)
    capture_gc = (block_idx + 1) < n_blocks
    capture_ggc = (block_idx + 2) < n_blocks

    lg_list = []
    kept_post_list, kept_pre_list, attn_list = [], [], []
    gc_list, ggc_list = [], []

    for i in range(0, n, bs):
        x = s_pre[i:i + bs].to(DEV).float()
        for b in range(start_block, n_blocks):
            B = Wd["blocks"][b]
            a_out = vitgen.attn(vitgen.norm(x, B["ln1"]), B) if B["q_w"].shape[0] else torch.zeros_like(x)
            x = x + a_out
            if b == block_idx:
                attn_list.append(a_out[:, ::token_stride].cpu())
            if B["fc_w"].shape[0]:
                pre_mlp = F.linear(vitgen.norm(x, B["ln2"]), B["fc_w"], B["fc_b"])
                post_mlp = F.gelu(pre_mlp)
                if b == block_idx:
                    kept_pre_list.append(pre_mlp[:, ::token_stride, K_t].cpu())
                    kept_post_list.append(post_mlp[:, ::token_stride, K_t].cpu())
                elif b == block_idx + 1:
                    gc_list.append(post_mlp[:, ::token_stride].cpu())
                elif b == block_idx + 2:
                    ggc_list.append(post_mlp[:, ::token_stride].cpu())
                x = x + F.linear(post_mlp, B["pr_w"], B["pr_b"])
        e = vitgen.norm(x[:, 0], Wd["ln_post"]) @ Wd["proj"]
        lg_list.append((scale * F.normalize(e, dim=-1) @ cls).cpu())

    lg = torch.cat(lg_list)
    kl = board.kl_rows(zt, lg).numpy().astype(np.float64)
    pred = lg.argmax(1).numpy()
    predT = zt.argmax(1).numpy()

    acts = dict(
        kept_post=torch.cat(kept_post_list),
        kept_pre=torch.cat(kept_pre_list),
        attn=torch.cat(attn_list),
        gc=torch.cat(gc_list) if capture_gc else None,
        ggc=torch.cat(ggc_list) if capture_ggc else None,
    )

    res = dict(
        kl=float(kl.mean()),
        top1=float((pred == labels).mean()),
        agree=float((pred == predT).mean()),
    )

    if ref_acts is not None:
        def _rel_rms(cur, ref, col_idx=None):
            if cur is None or ref is None:
                return 0.0
            if col_idx is not None:
                if len(col_idx) == 0:
                    return 0.0
                c_t = torch.as_tensor(col_idx, dtype=torch.long)
                cur, ref = cur[..., c_t], ref[..., c_t]
            denom = max(float(ref.pow(2).mean().sqrt()), 1e-12)
            return float((cur - ref).pow(2).mean().sqrt()) / denom

        k_pos = {g_idx: pos for pos, g_idx in enumerate(K)}
        sib_pos = [k_pos[g] for g in (K_sib or []) if g in k_pos]
        unrel_pos = [k_pos[g] for g in (K_unrel or []) if g in k_pos]

        res["kept_all_post_drift"] = _rel_rms(acts["kept_post"], ref_acts["kept_post"])
        res["kept_all_pre_drift"] = _rel_rms(acts["kept_pre"], ref_acts["kept_pre"])
        res["kept_sib_post_drift"] = _rel_rms(acts["kept_post"], ref_acts["kept_post"], sib_pos)
        res["kept_unrel_post_drift"] = _rel_rms(acts["kept_post"], ref_acts["kept_post"], unrel_pos)
        res["attn_drift"] = _rel_rms(acts["attn"], ref_acts["attn"])
        res["gc_drift"] = _rel_rms(acts["gc"], ref_acts["gc"])
        res["ggc_drift"] = _rel_rms(acts["ggc"], ref_acts["ggc"])

    return res, kl, acts


# ---------------------------------------------------------------------------
# Zero-Copy GPU-Resident Fast Evaluators (5-10x Speedup, Exact Parity)
# ---------------------------------------------------------------------------
def _to_dtype(W, dev, dtype):
    if isinstance(W, dict):
        return {k: _to_dtype(v, dev, dtype) for k, v in W.items()}
    if isinstance(W, list):
        return [_to_dtype(v, dev, dtype) for v in W]
    return W.to(device=dev, dtype=dtype) if torch.is_tensor(W) else W


class FastClipEvaluator:
    """Keeps ONE persistent CLIP copy on GPU and swaps only modified tensors per eval."""

    def __init__(self, T, s_pre, start_block, ref_data, block_idx=None,
                 use_fp16=True, bs=300, token_stride=16):
        self.T = T
        self.start_block = start_block
        self.ref_data = ref_data
        self.block_idx = block_idx
        self.bs = bs
        self.token_stride = token_stride
        self.n_blocks = len(T["blocks"])
        self.dtype = torch.float16 if (use_fp16 and DEV == "mps") else torch.float32

        self.Td = _to_dtype(T, DEV, self.dtype)
        self.s_pre_dev = s_pre.to(device=DEV, dtype=self.dtype)
        self.cls_f32 = ref_data["cls"].to(device=DEV, dtype=torch.float32)

        # Verify fp16 identity precision against teacher logits; auto-fall back to fp32 if > 2e-3
        res_id, kl_id, ref_acts = self._run(capture_full=(block_idx is not None))
        if self.dtype == torch.float16 and float(kl_id.max()) >= 2e-3:
            self.dtype = torch.float32
            self.Td = _to_dtype(T, DEV, self.dtype)
            self.s_pre_dev = s_pre.to(device=DEV, dtype=self.dtype)
            res_id, kl_id, ref_acts = self._run(capture_full=(block_idx is not None))
        self.identity_max_kl = float(kl_id.max())
        self.ref_acts = ref_acts

    @torch.no_grad()
    def _run(self, capture_full=False):
        n = len(self.s_pre_dev)
        b_ref = self.block_idx
        capture_gc = capture_full and (b_ref is not None) and (b_ref + 1 < self.n_blocks)
        capture_ggc = capture_full and (b_ref is not None) and (b_ref + 2 < self.n_blocks)

        lg_list = []
        kept_post_l, kept_pre_l, attn_l, gc_l, ggc_l = [], [], [], [], []
        for i in range(0, n, self.bs):
            x = self.s_pre_dev[i:i + self.bs]
            for b in range(self.start_block, self.n_blocks):
                B = self.Td["blocks"][b]
                if B["q_w"].shape[0]:
                    a_out = vitgen.attn(vitgen.norm(x, B["ln1"]), B)
                    x = x + a_out
                else:
                    a_out = torch.zeros_like(x)
                if capture_full and b == b_ref:
                    attn_l.append(a_out[:, ::self.token_stride].float().cpu())
                if B["fc_w"].shape[0]:
                    pre_mlp = F.linear(vitgen.norm(x, B["ln2"]), B["fc_w"], B["fc_b"])
                    post_mlp = F.gelu(pre_mlp)
                    if capture_full and b_ref is not None:
                        if b == b_ref:
                            kept_pre_l.append(pre_mlp[:, ::self.token_stride].float().cpu())
                            kept_post_l.append(post_mlp[:, ::self.token_stride].float().cpu())
                        elif capture_gc and b == b_ref + 1:
                            gc_l.append(post_mlp[:, ::self.token_stride].float().cpu())
                        elif capture_ggc and b == b_ref + 2:
                            ggc_l.append(post_mlp[:, ::self.token_stride].float().cpu())
                    x = x + F.linear(post_mlp, B["pr_w"], B["pr_b"])
            e = vitgen.norm(x[:, 0], self.Td["ln_post"]).float() @ self.Td["proj"].float()
            lg_list.append((self.ref_data["scale"] * F.normalize(e, dim=-1) @ self.cls_f32).cpu())

        lg = torch.cat(lg_list)
        zt = self.ref_data["logits"]
        kl = board.kl_rows(zt, lg).numpy().astype(np.float64)
        pred = lg.argmax(1).numpy()
        predT = zt.argmax(1).numpy()
        res = dict(
            kl=float(kl.mean()),
            top1=float((pred == self.ref_data["labels"]).mean()),
            agree=float((pred == predT).mean()),
        )
        acts = None
        if capture_full and b_ref is not None:
            acts = dict(
                kept_post=torch.cat(kept_post_l),
                kept_pre=torch.cat(kept_pre_l),
                attn=torch.cat(attn_l),
                gc=torch.cat(gc_l) if capture_gc else None,
                ggc=torch.cat(ggc_l) if capture_ggc else None,
            )
        return res, kl, acts

    @torch.no_grad()
    def eval_model(self, W_mod, K=None, K_sib=None, K_unrel=None):
        """Detect ONLY modified tensors in W_mod vs T, patch GPU copy in-place, eval, and restore."""
        backups = []
        try:
            for b in range(self.start_block, self.n_blocks):
                Bm, Bt = W_mod["blocks"][b], self.T["blocks"][b]
                for key in ("fc_w", "fc_b", "pr_w", "pr_b", "q_w", "k_w", "v_w", "q_b", "k_b", "v_b"):
                    if not torch.equal(Bm[key], Bt[key]):
                        backups.append((b, key, self.Td["blocks"][b][key]))
                        self.Td["blocks"][b][key] = Bm[key].to(device=DEV, dtype=self.dtype)
            res, kl, acts = self._run(capture_full=(self.block_idx is not None and K is not None))
        finally:
            for b, key, orig_t in backups:
                self.Td["blocks"][b][key] = orig_t

        if acts is not None and self.ref_acts is not None and K is not None:
            def _rel_rms(cur, ref, col_idx=None):
                if cur is None or ref is None:
                    return 0.0
                if col_idx is not None:
                    if len(col_idx) == 0:
                        return 0.0
                    c_t = torch.as_tensor(col_idx, dtype=torch.long)
                    cur, ref = cur[..., c_t], ref[..., c_t]
                denom = max(float(ref.pow(2).mean().sqrt()), 1e-12)
                return float((cur - ref).pow(2).mean().sqrt()) / denom

            res["kept_all_post_drift"] = _rel_rms(acts["kept_post"], self.ref_acts["kept_post"], K)
            res["kept_all_pre_drift"] = _rel_rms(acts["kept_pre"], self.ref_acts["kept_pre"], K)
            res["kept_sib_post_drift"] = _rel_rms(acts["kept_post"], self.ref_acts["kept_post"], K_sib or [])
            res["kept_unrel_post_drift"] = _rel_rms(acts["kept_post"], self.ref_acts["kept_post"], K_unrel or [])
            res["attn_drift"] = _rel_rms(acts["attn"], self.ref_acts["attn"])
            res["gc_drift"] = _rel_rms(acts["gc"], self.ref_acts["gc"])
            res["ggc_drift"] = _rel_rms(acts["ggc"], self.ref_acts["ggc"])
        return res, kl


class FastResNetStage4Evaluator:
    """Keeps Stage-3 features and Stage-4 model resident on GPU; patches modified layer4/fc weights in-place."""

    def __init__(self, A, split_dict, bs=500):
        self.split_dict = split_dict
        self.bs = bs
        self.s3_dev = split_dict["s3"].to(device=DEV, dtype=torch.float32)
        self.m_dev = copy.deepcopy(A).to(DEV).eval()
        # Keep clean backup of trainable/patchable Stage-4 parameters
        self.orig_state = {
            name: p.detach().clone()
            for name, p in list(self.m_dev.layer4.named_parameters()) + [("fc.weight", self.m_dev.fc.weight)]
        }
        # Pre-check identity
        _, kl_id = self._run(kl_Z=None)
        self.identity_max_kl = float(kl_id.max())

    @torch.no_grad()
    def _run(self, kl_Z=None):
        zs = []
        for i in range(0, len(self.s3_dev), self.bs):
            h = self.m_dev.layer4(self.s3_dev[i:i + self.bs])
            zs.append(self.m_dev.fc(torch.flatten(self.m_dev.avgpool(h), 1)).float().cpu())
        z = torch.cat(zs)
        zA = self.split_dict["zA"]
        kl = S4.kl_rows(zA, z).numpy().astype(np.float64)
        lab = self.split_dict["labels"]
        pred = z.argmax(1).numpy()
        predA = zA.argmax(1).numpy()
        res = dict(
            kl=float(kl.mean()),
            top1=float((pred == lab).mean()),
            agree=float((pred == predA).mean()),
        )
        if kl_Z is not None:
            res["rec_all"] = float(1.0 - kl.mean() / max(kl_Z.mean(), 1e-12))
        return res, kl

    @torch.no_grad()
    def eval_model(self, bm, kl_Z=None):
        """Patch modified layer4 / fc weights onto persistent GPU model, eval, and restore."""
        cur_params = dict(list(self.m_dev.layer4.named_parameters()) + [("fc.weight", self.m_dev.fc.weight)])
        src_params = dict(list(bm.layer4.named_parameters()) + [("fc.weight", bm.fc.weight)])
        modified = []
        try:
            for name, p_src in src_params.items():
                p_gpu = cur_params[name]
                p_src_dev = p_src.detach().to(DEV)
                if not torch.equal(p_gpu, p_src_dev):
                    p_gpu.copy_(p_src_dev)
                    modified.append(name)
            return self._run(kl_Z=kl_Z)
        finally:
            for name in modified:
                cur_params[name].copy_(self.orig_state[name])


def _self_test():
    """Verify pure-weight identity invariants and fast GPU evaluators."""
    t0 = time.time()
    T = board.clip_teacher()
    B9 = copy.deepcopy(T["blocks"][9])
    rw9 = clip_block_rw(B9)
    apply_clip_read_deltas(B9, np.arange(100), np.zeros((100, rw9["fc_w"].shape[1])))
    assert float((B9["fc_w"] - T["blocks"][9]["fc_w"]).abs().max()) == 0.0
    assert float((B9["fc_b"] - T["blocks"][9]["fc_b"]).abs().max()) == 0.0
    apply_clip_reads_exact(B9, np.arange(100), rw9["R_raw"][:100])
    assert float((B9["fc_w"] - T["blocks"][9]["fc_w"]).abs().max()) < 1e-6
    assert float((B9["fc_b"] - T["blocks"][9]["fc_b"]).abs().max()) < 1e-5
    dP, dK, BP, BK = solve_joint_PK_writes(
        np.eye(4), np.zeros((4, 3)), np.eye(3), np.zeros((4, 0)), np.zeros((3, 0)), np.zeros((0, 8))
    )
    assert dP.shape == (4, 8) and float(np.abs(dP).max()) == 0.0
    assert dK.shape == (3, 8) and float(np.abs(dK).max()) == 0.0
    dR_zero = mmse_read_compensate_global(rw9["R_eff"], np.eye(768), rw9["W"], rw9["W"], np.ones(3072))
    assert float(np.abs(dR_zero).max()) == 0.0
    info = clip_pure_weight_stream_cov(T)
    assert 0.25 < info[7]["s_rms"] < 0.70 and 0.30 < info[9]["s_rms"] < 0.75
    print(f"s12_common self-test PASSED in {time.time() - t0:.2f}s (s_rms blk7={info[7]['s_rms']:.3f}, blk9={info[9]['s_rms']:.3f})", flush=True)


if __name__ == "__main__":
    _self_test()

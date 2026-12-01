"""Shared pure-weight math primitives and full-patching evaluators for Session 13.

All weight calculations use ZERO images and ZERO activations.
cluster-portable: when S13_DATA_DIR is set, runs completely self-contained with only
torch, numpy, scipy, and vitgen.py (no Mac paths or open_clip required).
"""
import copy
import math
import os
import sys
import time

import numpy as np
from numpy.polynomial.hermite_e import hermegauss
import torch
import torch.nn.functional as F

try:
    from scipy.linalg import solve as _scipy_solve
    from scipy.special import erf as _scipy_erf
except ImportError:
    _scipy_solve = None
    _scipy_erf = None

S13_DATA_DIR = os.environ.get("S13_DATA_DIR", "").strip()
S13_OUT_DIR = os.environ.get("S13_OUT_DIR", "").strip()

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

if S13_DATA_DIR:
    if os.getcwd() not in sys.path:
        sys.path.insert(0, os.getcwd())
    try:
        import vitgen  # noqa: E402
    except ModuleNotFoundError:
        sys.path.insert(0, "/Users/shonusengupta/Cale_Experimentation/research/clean/distill/fanout")
        import vitgen  # noqa: E402
    OUT_DIR = S13_OUT_DIR or os.path.join(S13_DATA_DIR, "out")
else:
    CLEAN = "/Users/shonusengupta/Cale_Experimentation/research/clean"
    for p in ("distill", "distill/fanout", "distill/clipkd", "neurons/s10", "neurons/s12"):
        full = os.path.join(CLEAN, p)
        if full not in sys.path:
            sys.path.insert(0, full)
    import board  # noqa: E402
    import vitgen  # noqa: E402
    import eval_fast  # noqa: E402
    OUT_DIR = S13_OUT_DIR or os.path.join(CLEAN, "neurons/out/s13")

os.makedirs(OUT_DIR, exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")


# ---------------------------------------------------------------------------
# Portable CLIP & Math Primitives (Zero External Repo Dependencies)
# ---------------------------------------------------------------------------
def _phi_pdf(t):
    return np.exp(-0.5 * t * t) / math.sqrt(2.0 * math.pi)


def _Phi_cdf(t):
    t_arr = np.asarray(t, dtype=np.float64)
    if _scipy_erf is not None:
        return 0.5 * (1.0 + _scipy_erf(t_arr / math.sqrt(2.0)))
    return 0.5 * (1.0 + torch.erf(torch.as_tensor(t_arr / math.sqrt(2.0), dtype=torch.float64)).numpy())


def biased_relu_moments(eff_b, var_z):
    """Exact analytical moments of relu(z) for z ~ N(eff_b, var_z)."""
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


def _center_cov(Sigma):
    row_m = Sigma.mean(axis=1, keepdims=True)
    col_m = Sigma.mean(axis=0, keepdims=True)
    tot_m = Sigma.mean()
    return Sigma - row_m - col_m + tot_m


def solve_spd(A, B):
    """Fast Cholesky SPD solve (scipy assume_a='pos' or torch Cholesky fallback)."""
    if _scipy_solve is not None:
        try:
            return _scipy_solve(A, B, assume_a="pos", check_finite=False)
        except np.linalg.LinAlgError:
            return np.linalg.solve(A, B)
    try:
        At = torch.as_tensor(A, dtype=torch.float64)
        Bt = torch.as_tensor(B, dtype=torch.float64)
        was_1d = Bt.ndim == 1
        if was_1d:
            Bt = Bt.unsqueeze(-1)
        L = torch.linalg.cholesky(At)
        out = torch.cholesky_solve(Bt, L)
        return out.squeeze(-1).numpy() if was_1d else out.numpy()
    except RuntimeError:
        return np.linalg.solve(A, B)


def kl_rows(z_ref, z):
    lr = F.log_softmax(z_ref.float(), dim=1)
    ls = F.log_softmax(z.float(), dim=1)
    return (lr.exp() * (lr - ls)).sum(dim=1)


def paired_boot_diff(kl_a, kl_b, kl_z, idx=None, n_boot=1000, seed=0):
    """Paired bootstrap 95% CI for recovery(a) - recovery(b) = (kl_b - kl_a) / kl_z."""
    rng = np.random.default_rng(seed)
    if idx is not None:
        kl_a, kl_b, kl_z = kl_a[idx], kl_b[idx], kl_z[idx]
    n = len(kl_a)
    rec = lambda x: 1.0 - x.mean() / max(kl_z.mean(), 1e-12)
    diff = rec(kl_a) - rec(kl_b)
    samples = []
    for _ in range(n_boot):
        j = rng.integers(0, n, n)
        z_m = max(kl_z[j].mean(), 1e-12)
        samples.append((kl_b[j].mean() - kl_a[j].mean()) / z_m)
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return dict(diff=round(float(diff), 4), ci95=[round(float(lo), 4), round(float(hi), 4)])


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
    """Apply effective read delta dR (len(idx), d) to B['fc_w'][idx] with bias preservation."""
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


def mmse_stream_read_comp(R_target, C_diff, C_nn, ridge=0.05):
    """Unbiased regularized MMSE read delta: exact 0 when C_diff == 0."""
    if len(R_target) == 0 or float(np.abs(C_diff).max()) == 0.0:
        return np.zeros_like(R_target)
    d = C_nn.shape[0]
    C_nn_s = 0.5 * (C_nn + C_nn.T)
    tr = max(float(np.trace(C_nn_s)) / d, 1e-12)
    dM = solve_spd(C_nn_s + ridge * tr * np.eye(d), C_diff.T).T
    dR = R_target @ dM
    return dR - dR.mean(axis=1, keepdims=True)


def solve_sibling_and_r2(K_mat, D, K, ridge=0.15):
    """Return B_K (|K|, |D|) and dimensionless sibling coverage r2 (|D|,) in [0, 1]."""
    if len(D) == 0:
        return np.zeros((len(K), 0), dtype=np.float64), np.zeros(0, dtype=np.float64)
    if len(K) == 0:
        return np.zeros((0, len(D)), dtype=np.float64), np.zeros(len(D), dtype=np.float64)
    KK = K_mat[np.ix_(K, K)]
    KD = K_mat[np.ix_(K, D)]
    tr = max(float(np.trace(KK)) / len(K), 1e-12)
    B_K = solve_spd(KK + ridge * tr * np.eye(len(K)), KD)
    diag_D = np.maximum(np.diag(K_mat)[D], 1e-12)
    r2 = np.clip(np.sum(KD * B_K, axis=0) / diag_D, 0.0, 1.0)
    return B_K, r2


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

    return dict(target_parents=target_parents, branch_pool=ordered_pool, ladder=ladder)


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


def _to_dtype(W, dev, dtype):
    if isinstance(W, dict):
        return {k: _to_dtype(v, dev, dtype) for k, v in W.items()}
    if isinstance(W, list):
        return [_to_dtype(v, dev, dtype) for v in W]
    return W.to(device=dev, dtype=dtype) if torch.is_tensor(W) else W


def load_clip_teacher():
    """Load exact fp32 CLIP teacher dict (portable across local Mac and remote GPU S13_DATA_DIR)."""
    if not S13_DATA_DIR:
        return board.clip_teacher()
    T = torch.load(os.path.join(S13_DATA_DIR, "T_meta.pt"), map_location="cpu", weights_only=False)
    blocks = []
    for a in range(0, 12, 2):
        chunk = torch.load(os.path.join(S13_DATA_DIR, f"T_blk_{a}_{a+1}.pt"), map_location="cpu", weights_only=False)
        blocks.extend(chunk)
    T["blocks"] = blocks
    return T


def load_clip_data(split="test", n_photos=300):
    """Load held/test CLIP images and teacher refs (portable across local Mac and remote GPU S13_DATA_DIR)."""
    if not S13_DATA_DIR:
        ref = eval_fast.teacher_ref(split)
        ids = ref["ids"][:n_photos]
        return dict(
            ids=ids, labels=ref["labels"][:n_photos], logits=ref["logits"][:n_photos],
            cls=ref["cls"].to(DEV), scale=ref["scale"], X_img=eval_fast.photos(ids),
        )
    if split == "held":
        d = torch.load(os.path.join(S13_DATA_DIR, "held_n100.pt"), map_location="cpu", weights_only=False)
    elif split == "test":
        da = torch.load(os.path.join(S13_DATA_DIR, "test_n300_a.pt"), map_location="cpu", weights_only=False)
        db = torch.load(os.path.join(S13_DATA_DIR, "test_n300_b.pt"), map_location="cpu", weights_only=False)
        d = dict(
            ids=np.concatenate([da["ids"], db["ids"]]),
            labels=np.concatenate([da["labels"], db["labels"]]),
            logits=torch.cat([da["logits"], db["logits"]], dim=0),
            cls=da["cls"], scale=da["scale"],
            X_img=torch.cat([da["X_img"], db["X_img"]], dim=0),
        )
    else:
        raise ValueError(f"Unknown split {split}")
    return dict(
        ids=d["ids"][:n_photos], labels=d["labels"][:n_photos], logits=d["logits"][:n_photos],
        cls=d["cls"].to(DEV), scale=d["scale"], X_img=d["X_img"][:n_photos].float(),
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


# ---------------------------------------------------------------------------
# Biased Hermite Covariances & Mean+Cov Propagators
# ---------------------------------------------------------------------------
def biased_relu_cov_hermite(G_z, eff_b, n_terms=16, act="relu"):
    """Analytical biased-Gaussian ReLU covariance via Mehler's Hermite expansion."""
    G_z = 0.5 * (G_z + G_z.T)
    var_z = np.maximum(np.diag(G_z), 1e-12)
    sd = np.sqrt(var_z)
    eff_b = np.asarray(eff_b, dtype=np.float64)
    t = eff_b / sd
    rho = np.clip(G_z / np.outer(sd, sd), -0.9999, 0.9999)

    p_fire, m1, _, var_a = biased_relu_moments(eff_b, var_z)
    phi_t = _phi_pdf(t)

    C_unit = np.outer(p_fire, p_fire) * rho
    rho_pow = rho.copy()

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
        c_n = sign * he_k * phi_t / math.exp(0.5 * log_fact)
        rho_pow = rho_pow * rho
        C_unit += np.outer(c_n, c_n) * rho_pow

    Cov = np.outer(sd, sd) * C_unit
    if act != "relu":
        raise ValueError(f"Unknown activation {act}")

    Cov = 0.5 * (Cov + Cov.T)
    np.fill_diagonal(Cov, var_a)
    M2 = Cov + np.outer(m1, m1)
    M2 = 0.5 * (M2 + M2.T)
    return dict(p_fire=p_fire, m1=m1, var_a=var_a, Cov=Cov, M2=M2)


def biased_gelu_cov_hermite(G_z, mu_z, n_terms=10, n_quad=24):
    """Exact biased-Gaussian GELU moments & covariance via Gauss-Hermite quadrature + Mehler expansion."""
    G_z = 0.5 * (G_z + G_z.T)
    var_z = np.maximum(np.diag(G_z), 1e-12)
    sd = np.sqrt(var_z)
    mu_z = np.asarray(mu_z, dtype=np.float64)
    rho = np.clip(G_z / np.outer(sd, sd), -0.9999, 0.9999)

    u_q, w_q = hermegauss(n_quad)
    w_q = w_q / math.sqrt(2.0 * math.pi)
    z_q = mu_z[:, None] + sd[:, None] * u_q[None, :]
    g_q = z_q * _Phi_cdf(z_q)

    m1 = g_q @ w_q
    m2 = (g_q * g_q) @ w_q
    var_a = np.maximum(m2 - m1 * m1, 1e-12)

    He = np.zeros((n_terms + 1, n_quad), dtype=np.float64)
    He[0] = 1.0
    if n_terms >= 1:
        He[1] = u_q
    for n in range(2, n_terms + 1):
        He[n] = u_q * He[n - 1] - (n - 1) * He[n - 2]

    Cov = np.zeros_like(G_z)
    rho_pow = np.ones_like(rho)
    log_fact = 0.0
    stein = None
    for n in range(1, n_terms + 1):
        log_fact += math.log(n)
        c_n = (g_q @ (w_q * He[n])) / math.exp(0.5 * log_fact)
        if n == 1:
            stein = c_n / sd
        rho_pow = rho_pow * rho
        Cov += np.outer(c_n, c_n) * rho_pow

    Cov = 0.5 * (Cov + Cov.T)
    np.fill_diagonal(Cov, var_a)
    M2 = Cov + np.outer(m1, m1)
    M2 = 0.5 * (M2 + M2.T)
    return dict(m1=m1, var_a=var_a, stein=stein, Cov=Cov, M2=M2)


def clip_mean_cov_stream_prop(T, use_cache=True):
    """Pure-weight propagator of BOTH residual-stream mean vector mu (768,) AND covariance Sigma (768, 768)
    with anisotropic patch_w+pos Sigma_0 and exact 24-point Gauss-Hermite GELU moments across all 12 CLIP blocks.
    """
    cache_path = os.path.join(OUT_DIR, "cache_clip_meancov_aniso_stream.pt")
    n_blk = len(T["blocks"])
    if use_cache and os.path.exists(cache_path):
        cached = torch.load(cache_path, map_location="cpu", weights_only=False)
        if len(cached) == n_blk and "Cov_mlp_act_gelu" in cached[0] and "p_fire_pos" in cached[0]:
            return cached

    d = int(T["cls"].numel())
    g_pre = T["ln_pre"]["g"].detach().double().cpu().numpy()
    b_pre = T["ln_pre"]["b"].detach().double().cpu().numpy()
    mu = b_pre.copy()

    # Exact pure-weight anisotropic patch_w + pos covariance shape, anchored to median(g_pre)^2 scale
    pw = T["patch_w"].detach().double().cpu().numpy().reshape(d, -1)
    pos = T["pos"].detach().double().cpu().numpy()
    pos_c = pos - pos.mean(axis=0, keepdims=True)
    Cov_pos = (pos_c.T @ pos_c) / max(len(pos), 1)
    Sig_raw = (pw @ pw.T) / max(pw.shape[1], 1) + Cov_pos
    Sc0 = _center_cov(Sig_raw)
    Sig_aniso = Sc0 * np.outer(g_pre, g_pre)
    med_g2 = float(np.median(np.abs(g_pre)) ** 2)
    Sigma = Sig_aniso * (med_g2 / max(float(np.trace(Sig_aniso)) / d, 1e-12))

    info = []
    for b in range(n_blk):
        B = T["blocks"][b]
        ln1_g = B["ln1"]["g"].detach().double().cpu().numpy()
        ln1_b = B["ln1"]["b"].detach().double().cpu().numpy()
        mu_c1 = mu - mu.mean()
        Sc1 = _center_cov(Sigma)
        rms1 = math.sqrt(max(float(np.trace(Sc1) + np.dot(mu_c1, mu_c1)) / d, 1e-12))
        mu_hat1 = (mu_c1 / rms1) * ln1_g + ln1_b
        Sigma_hat1 = (Sc1 / (rms1 * rms1)) * np.outer(ln1_g, ln1_g)

        v_w = B["v_w"].detach().double().cpu().numpy()
        v_b = B["v_b"].detach().double().cpu().numpy()
        o_w = B["o_w"].detach().double().cpu().numpy()
        o_b = B["o_b"].detach().double().cpu().numpy()
        if v_w.shape[0] > 0:
            mu_attn = o_w @ (v_w @ mu_hat1 + v_b) + o_b
            Sigma_v = 0.1 * (v_w @ Sigma_hat1 @ v_w.T)
            Sigma_attn_write = o_w @ Sigma_v @ o_w.T
        else:
            mu_attn = np.zeros(d, dtype=np.float64)
            Sigma_v = np.zeros((0, 0), dtype=np.float64)
            Sigma_attn_write = np.zeros((d, d), dtype=np.float64)

        mu_pre_mlp = mu + mu_attn
        Sigma_pre_mlp = Sigma + Sigma_attn_write
        mu_c2 = mu_pre_mlp - mu_pre_mlp.mean()
        Sc2 = _center_cov(Sigma_pre_mlp)
        s_rms = math.sqrt(max(float(np.trace(Sc2) + np.dot(mu_c2, mu_c2)) / d, 1e-12))
        ln2_g = B["ln2"]["g"].detach().double().cpu().numpy()
        ln2_b = B["ln2"]["b"].detach().double().cpu().numpy()
        mu_hat2 = (mu_c2 / s_rms) * ln2_g + ln2_b
        Sigma_x_hat = Sc2 / (s_rms * s_rms)

        rw = clip_block_rw(B)
        if rw["fc_w"].shape[0] > 0:
            mu_z = rw["fc_w"] @ mu_hat2 + rw["fc_b"]
            G_mlp = rw["R_eff"] @ Sigma_x_hat @ rw["R_eff"].T
            var_z = np.maximum(np.diag(G_mlp), 1e-12)
            sd_z = np.sqrt(var_z)
            gelu_res = biased_gelu_cov_hermite(G_mlp, mu_z, n_terms=10, n_quad=24)
            m1_gelu = gelu_res["m1"]
            var_a_gelu = gelu_res["var_a"]
            stein_gelu = gelu_res["stein"]
            # Positive-pole firing probability without GELU negative-dip cancellation
            p_fire_pos = biased_relu_moments(rw["eff_b"], var_z)[0]
            Cov_mlp_act_gelu = gelu_res["Cov"]
            Sigma_mlp_act_unbiased = arc_cosine_second_moment(G_mlp, act="relu")
            Sigma_mlp_write = (rw["W"].T * var_a_gelu[None, :]) @ rw["W"]
            mu_out = mu_pre_mlp + (rw["W"].T @ m1_gelu) + rw["pr_b"]
        else:
            mu_z = sd_z = m1_gelu = var_a_gelu = stein_gelu = p_fire_pos = np.zeros(0, dtype=np.float64)
            Cov_mlp_act_gelu = Sigma_mlp_act_unbiased = np.zeros((0, 0), dtype=np.float64)
            Sigma_mlp_write = np.zeros((d, d), dtype=np.float64)
            mu_out = mu_pre_mlp.copy()

        info.append(dict(
            mu_in=mu.copy(),
            mu_pre_mlp=mu_pre_mlp.copy(),
            mu_out=mu_out.copy(),
            Sigma_in=Sigma.copy(),
            Sigma_pre_mlp=Sigma_pre_mlp.copy(),
            rms1=rms1,
            s_rms=s_rms,
            Sigma_hat1=Sigma_hat1,
            Sigma_x_hat=Sigma_x_hat,
            Sigma_v=Sigma_v,
            Sigma_attn_write=Sigma_attn_write,
            Sigma_mlp_write=Sigma_mlp_write,
            mu_z=mu_z,
            sd_z=sd_z,
            m1_gelu=m1_gelu,
            var_a_gelu=var_a_gelu,
            stein_gelu=stein_gelu,
            p_fire_pos=p_fire_pos,
            Cov_mlp_act_gelu=Cov_mlp_act_gelu,
            Sigma_mlp_act_unbiased=Sigma_mlp_act_unbiased,
        ))
        mu = mu_out
        Sigma = Sigma_pre_mlp + Sigma_mlp_write

    if use_cache:
        torch.save(info, cache_path)
    return info


def clip_biased_stream_cov(T, use_cache=True):
    """Legacy biased-ReLU stream cov (kept for backward compatibility with exp1/old callers)."""
    cache_path = os.path.join(OUT_DIR, "cache_clip_biased_stream.pt")
    n_blk = len(T["blocks"])
    if use_cache and os.path.exists(cache_path):
        cached = torch.load(cache_path, map_location="cpu", weights_only=False)
        if len(cached) == n_blk and "Cov_mlp_act" in cached[0] and "Sigma_v" in cached[0]:
            return cached

    d = int(T["cls"].numel())
    g_pre = T["ln_pre"]["g"].detach().double().cpu().numpy()
    med_g2 = float(np.median(np.abs(g_pre)) ** 2)
    Sigma = med_g2 * np.eye(d, dtype=np.float64)

    info = []
    for b in range(n_blk):
        B = T["blocks"][b]
        ln1_g = B["ln1"]["g"].detach().double().cpu().numpy()
        Sc1 = _center_cov(Sigma)
        rms1 = max(math.sqrt(max(float(np.trace(Sc1)) / d, 1e-12)), 1e-6)
        Sigma_hat1 = (Sc1 / (rms1 * rms1)) * np.outer(ln1_g, ln1_g)

        v_w = B["v_w"].detach().double().cpu().numpy()
        o_w = B["o_w"].detach().double().cpu().numpy()
        if v_w.shape[0] > 0:
            Sigma_v = 0.1 * (v_w @ Sigma_hat1 @ v_w.T)
            Sigma_attn_write = o_w @ Sigma_v @ o_w.T
        else:
            Sigma_v = np.zeros((0, 0), dtype=np.float64)
            Sigma_attn_write = np.zeros((d, d), dtype=np.float64)

        Sigma_pre_mlp = Sigma + Sigma_attn_write
        Sc2 = _center_cov(Sigma_pre_mlp)
        s_rms = max(math.sqrt(max(float(np.trace(Sc2)) / d, 1e-12)), 1e-6)
        Sigma_x_hat = Sc2 / (s_rms * s_rms)

        rw = clip_block_rw(B)
        if rw["fc_w"].shape[0] > 0:
            G_mlp = rw["R_eff"] @ Sigma_x_hat @ rw["R_eff"].T
            cov_res = biased_relu_cov_hermite(G_mlp, rw["eff_b"], n_terms=16, act="relu")
            p_fire = cov_res["p_fire"]
            m1 = cov_res["m1"]
            var_a = cov_res["var_a"]
            Cov_mlp_act = cov_res["Cov"]
            M2_mlp_act = cov_res["M2"]
            Sigma_mlp_write = rw["W"].T @ Cov_mlp_act @ rw["W"]
        else:
            p_fire = m1 = var_a = np.zeros(0, dtype=np.float64)
            Cov_mlp_act = M2_mlp_act = np.zeros((0, 0), dtype=np.float64)
            Sigma_mlp_write = np.zeros((d, d), dtype=np.float64)

        info.append(dict(
            Sigma_in=Sigma.copy(), Sigma_pre_mlp=Sigma_pre_mlp.copy(),
            rms1=rms1, s_rms=s_rms, Sigma_hat1=Sigma_hat1, Sigma_x_hat=Sigma_x_hat,
            Sigma_v=Sigma_v, Sigma_attn_write=Sigma_attn_write, eff_b=rw["eff_b"],
            p_fire=p_fire, m1=m1, var_a=var_a, Cov_mlp_act=Cov_mlp_act,
            M2_mlp_act=M2_mlp_act, Sigma_mlp_write=Sigma_mlp_write,
        ))
        Sigma = Sigma_pre_mlp + Sigma_mlp_write

    if use_cache:
        torch.save(info, cache_path)
    return info


class FastClipEvaluatorFull:
    """Keeps ONE persistent CLIP copy on GPU and swaps ALL modified tensors (incl. o_w, o_b, ln1, ln2, proj)."""

    def __init__(self, T, s_pre, start_block, ref_data, block_idx=None,
                 use_fp16=False, bs=300, token_stride=16):
        self.T = T
        self.start_block = start_block
        self.ref_data = ref_data
        self.block_idx = block_idx
        self.bs = bs
        self.token_stride = token_stride
        self.n_blocks = len(T["blocks"])
        self.dtype = torch.float16 if (use_fp16 and DEV in ("mps", "cuda")) else torch.float32

        self.Td = _to_dtype(T, DEV, self.dtype)
        self.s_pre_dev = s_pre.to(device=DEV, dtype=self.dtype)
        self.cls_f32 = ref_data["cls"].to(device=DEV, dtype=torch.float32)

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
        kl = kl_rows(zt, lg).numpy().astype(np.float64)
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
        """Detect ALL modified tensors (including o_w, o_b, ln1, ln2) vs T, patch GPU in-place, eval, restore."""
        backups = []
        norm_backups = []
        top_backups = []
        tensor_keys = (
            "q_w", "k_w", "v_w", "q_b", "k_b", "v_b", "o_w", "o_b",
            "fc_w", "fc_b", "pr_w", "pr_b",
        )
        try:
            for b in range(self.start_block, self.n_blocks):
                Bm, Bt = W_mod["blocks"][b], self.T["blocks"][b]
                for key in tensor_keys:
                    if not torch.equal(Bm[key], Bt[key]):
                        backups.append((b, key, self.Td["blocks"][b][key]))
                        self.Td["blocks"][b][key] = Bm[key].to(device=DEV, dtype=self.dtype)
                for nkey in ("ln1", "ln2"):
                    for skey in ("g", "b"):
                        if not torch.equal(Bm[nkey][skey], Bt[nkey][skey]):
                            norm_backups.append((b, nkey, skey, self.Td["blocks"][b][nkey][skey]))
                            self.Td["blocks"][b][nkey][skey] = Bm[nkey][skey].to(device=DEV, dtype=self.dtype)
            for tkey in ("proj",):
                if not torch.equal(W_mod[tkey], self.T[tkey]):
                    top_backups.append((tkey, None, self.Td[tkey]))
                    self.Td[tkey] = W_mod[tkey].to(device=DEV, dtype=self.dtype)
            for skey in ("g", "b"):
                if not torch.equal(W_mod["ln_post"][skey], self.T["ln_post"][skey]):
                    top_backups.append(("ln_post", skey, self.Td["ln_post"][skey]))
                    self.Td["ln_post"][skey] = W_mod["ln_post"][skey].to(device=DEV, dtype=self.dtype)

            res, kl, acts = self._run(capture_full=(self.block_idx is not None and K is not None))
        finally:
            for b, key, orig_t in backups:
                self.Td["blocks"][b][key] = orig_t
            for b, nkey, skey, orig_t in norm_backups:
                self.Td["blocks"][b][nkey][skey] = orig_t
            for tkey, skey, orig_t in top_backups:
                if skey is None:
                    self.Td[tkey] = orig_t
                else:
                    self.Td[tkey][skey] = orig_t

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


def _test_hermite_cov():
    """Verify biased_relu_cov_hermite against 200k-sample Monte Carlo across diverse (t, rho)."""
    rng = np.random.default_rng(42)
    t_vals = np.array([-2.0, -1.0, 0.0, 0.5, 1.5], dtype=np.float64)
    sd_vals = np.array([0.7, 1.2, 1.0, 1.5, 0.8], dtype=np.float64)
    eff_b = t_vals * sd_vals
    rhos = np.array([
        [1.0, -0.8, -0.3, 0.0, 0.5],
        [-0.8, 1.0, 0.4, -0.2, -0.5],
        [-0.3, 0.4, 1.0, 0.9, 0.1],
        [0.0, -0.2, 0.9, 1.0, 0.3],
        [0.5, -0.5, 0.1, 0.3, 1.0],
    ], dtype=np.float64)
    eigvals, eigvecs = np.linalg.eigh(rhos)
    eigvals = np.maximum(eigvals, 0.05)
    rhos_psd = (eigvecs * eigvals) @ eigvecs.T
    d_inv = 1.0 / np.sqrt(np.diag(rhos_psd))
    rhos_psd = rhos_psd * np.outer(d_inv, d_inv)
    G_z = rhos_psd * np.outer(sd_vals, sd_vals)

    res = biased_relu_cov_hermite(G_z, eff_b, n_terms=18)
    L = np.linalg.cholesky(G_z)
    u = rng.standard_normal((200000, len(t_vals)))
    z = u @ L.T + eff_b[None, :]
    a = np.maximum(z, 0.0)
    err_m1 = float(np.abs(res["m1"] - a.mean(axis=0)).max())
    err_cov = float(np.abs(res["Cov"] - np.cov(a, rowvar=False)).max())
    assert err_m1 < 5e-3 and err_cov < 5e-3
    print(f"  Hermite MC check PASSED: max |m1 err|={err_m1:.5f}, max |Cov err|={err_cov:.5f}", flush=True)


def _test_mean_cov_gelu():
    """Verify clip_mean_cov_stream_prop produces realistic negative GELU means on CLIP Block 9."""
    T = load_clip_teacher()
    st = clip_mean_cov_stream_prop(T, use_cache=True)
    mu_z_med = float(np.median(st[9]["mu_z"]))
    m1_med = float(np.median(st[9]["m1_gelu"]))
    frac_neg = float((st[9]["m1_gelu"] < 0).mean())
    assert -2.8 <= mu_z_med <= -1.7, f"Unexpected Block 9 mu_z median: {mu_z_med}"
    assert m1_med < 0.0 and frac_neg > 0.75, f"Unexpected Block 9 m1_gelu: med={m1_med}, frac_neg={frac_neg}"
    print(f"  Mean+Cov GELU prop check PASSED: blk9 s_rms={st[9]['s_rms']:.3f}, mu_z_med={mu_z_med:.3f}, m1_med={m1_med:.4f} (frac_neg={frac_neg:.3f})", flush=True)


def _test_clip_eval_full():
    """Verify FastClipEvaluatorFull identity and sensitivity to o_w / pr_b patches."""
    T = load_clip_teacher()
    held = load_clip_data("held", n_photos=30)
    s8 = precompute_clip_stream(T, held["X_img"], start_block=8)
    ev = FastClipEvaluatorFull(T, s8, start_block=8, ref_data=held, block_idx=9)
    assert ev.identity_max_kl < 1e-4, f"Identity failed: {ev.identity_max_kl}"

    res0, _ = ev.eval_model(T)
    W_prb = copy.deepcopy(T)
    W_prb["blocks"][9]["pr_b"][::2] += 0.5
    res_prb, _ = ev.eval_model(W_prb)
    assert abs(res_prb["kl"] - res0["kl"]) > 1e-3, "pr_b patch did not take effect!"

    W_ow = copy.deepcopy(T)
    W_ow["blocks"][9]["o_w"] *= 1.5
    res_ow, _ = ev.eval_model(W_ow)
    assert abs(res_ow["kl"] - res0["kl"]) > 1e-3, "o_w patch did not take effect!"

    res_post, _ = ev.eval_model(T)
    assert res_post["kl"] < 1e-4, f"Restore failed: {res_post['kl']}"
    print(f"  FastClipEvaluatorFull check PASSED (DEV={DEV}, id_max_kl={ev.identity_max_kl:.2e}, pr_b kl={res_prb['kl']:.4f}, o_w kl={res_ow['kl']:.4f})", flush=True)


if __name__ == "__main__":
    t0 = time.time()
    print(f"Running s13_common self-tests on DEV={DEV}...", flush=True)
    _test_hermite_cov()
    _test_mean_cov_gelu()
    _test_clip_eval_full()
    print(f"All s13_common checks PASSED in {time.time() - t0:.2f}s", flush=True)

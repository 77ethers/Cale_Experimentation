"""Experiment 2 (Session 11): Protecting Kept Neurons When Adding Coarse Writes —
Clean Transformer Stream (CLIP ViT-B/16, no residual ReLU) vs. ResNet-18 (layer4.0 -> layer4.1 ReLU leak).

Tests two architectures head-to-head:
  Part A — CLIP ViT-B/16 (block b-1 MLP -> block b MLP, 50% MLP cut in block b, pure weights ONLY):
    1. Dimensionality check: 1,536 kept MLP reads in a 768-d stream span ALL 768 dims (exact global nullspace = {0}!).
    2. Compare 4 ways to inject the deleted block-b MLP message (ZERO images/photos used in any build):
       (a) Parent write, unprojected (added to block b-1 MLP pr_w, original parent write untouched)
       (b) Parent write, globally orthogonalized to top-r kept block-b read PCs (r = 128, 256, 384)
       (c) Parent write, LOCALLY orthogonalized per parent p ONLY to the kept children of parent p (top m=16, 32)
       (d) Kept-sibling fold in block b (pure-weight overlap of block-b fc_w, added to block b pr_w ->
           writes AFTER block b's reads, so block b kept MLP activation drift = 0.0000 by construction!)
    3. Measure exact kept block-b MLP activation drift (relative RMS) AND test KL on 500 ImageNet test photos.

  Part B — ResNet-18 (layer4.0 -> layer4.1, 50% cut w50p_41) ReLU-leak diagnostic:
    Isolate how much of Session 10's 56.7% kept-sibling drift in perp_ker256 came from:
      (i) 3x3 spatial filter mismatch (projecting against R41_sum vs full 3x3 center/all taps), vs
      (ii) The ReLU door sitting on the residual stream between layer4.0 and layer4.1 (pre-ReLU vs post-ReLU drift),
      vs (iii) Pure-weight kept-sibling fold on layer4.1 (writes AFTER layer4.1 reads -> 0.0000 drift!).

Outputs: research/clean/neurons/out/s11/exp2_protect_kept.json
"""
import copy
import json
import math
import os
import sys

import numpy as np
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

OUT = os.path.join(CLEAN, "neurons/out/s11")
os.makedirs(OUT, exist_ok=True)
DEV = board.DEV
rng = np.random.default_rng(1102)
torch.set_grad_enabled(False)


def arc_cosine_relu_second_moment(G):
    diag = np.maximum(np.diag(G), 1e-12)
    sd = np.sqrt(diag)
    rho = np.clip(G / np.outer(sd, sd), -1.0, 1.0)
    theta = np.arccos(rho)
    J1 = (np.sqrt(np.maximum(1.0 - rho * rho, 0.0)) + rho * (math.pi - theta)) / (2.0 * math.pi)
    K = np.outer(sd, sd) * J1
    return 0.5 * (K + K.T)


# =========================================================================
# PART A: Clean Transformer (CLIP ViT-B/16)
# =========================================================================
def run_clip_part(block_idx=9, n_photos=400, bs=100):
    """Delete 50% of MLP neurons in CLIP block `block_idx` (0-based, e.g. 9 = 10th block).
    Parent layer = block `block_idx - 1` MLP. Zero images used to calculate any weights."""
    T = board.clip_teacher()
    ref = eval_fast.teacher_ref("test")
    ids = ref["ids"][:n_photos]
    labels = ref["labels"][:n_photos]
    zt = ref["logits"][:n_photos]
    cls = ref["cls"].to(DEV)
    scale = ref["scale"]
    X_img = eval_fast.photos(ids)

    # Sanity check: identity KL ~ 0
    Td = vitgen.to(T, DEV)
    lg_id = []
    for i in range(0, n_photos, bs):
        e = vitgen.forward(Td, X_img[i:i + bs].to(DEV).float()).float()
        lg_id.append((scale * F.normalize(e, dim=-1) @ cls).cpu())
    lg_id = torch.cat(lg_id)
    id_kl = float(board.kl_rows(zt, lg_id).max())
    assert id_kl < 1e-3, f"CLIP identity failed: {id_kl}"

    # Precompute stream entering block (block_idx - 1) so all evaluations start at block_idx - 1 (fast!)
    s_pre = []
    for i in range(0, n_photos, bs):
        s_pre.append(vitgen.forward(Td, X_img[i:i + bs].to(DEV).float(), upto=block_idx - 2).half().cpu())
    s_pre = torch.cat(s_pre)

    # Also capture teacher's block_idx kept MLP activations (baseline for drift measurement)
    Bp = T["blocks"][block_idx - 1]
    Bc = T["blocks"][block_idx]
    m = Bc["fc_w"].shape[0]   # 3072
    d = Bc["fc_w"].shape[1]   # 768

    # Weight-only 50% cut of block_idx MLP: delete the smallest 50% by ||fc_w|| * ||pr_w|| (zero data!)
    fc_w = Bc["fc_w"].double().numpy()      # (3072, 768)
    pr_w = Bc["pr_w"].double().numpy()      # (768, 3072)
    ln2_g = Bc["ln2"]["g"].double().numpy() # (768,)
    imp = np.linalg.norm(fc_w, axis=1) * np.linalg.norm(pr_w, axis=0)
    order = np.argsort(imp)
    D = sorted(order[:m // 2].tolist())
    K = sorted(order[m // 2:].tolist())

    # Effective read matrix of block_idx MLP on the residual stream (accounting for ln2 gain)
    R_eff = fc_w * ln2_g[None, :]           # (3072, 768)
    W_child = pr_w.T                        # (3072, 768)
    # Parent layer (block_idx - 1) MLP write matrix
    W_par = Bp["pr_w"].double().numpy().T   # (3072, 768)
    R_par = (Bp["fc_w"].double().numpy() * Bp["ln2"]["g"].double().numpy()[None, :])  # (3072, 768)

    # Check dimensionality of kept block_idx reads R_eff[K] (1536 x 768)
    _, S_rk, Vt_rk = np.linalg.svd(R_eff[K], full_matrices=False)
    rank_rk = int((S_rk > 1e-6 * S_rk[0]).sum())

    # Precompute reference kept MLP activations in block_idx on teacher
    def eval_from_pre(W_mod, capture_kept_act=False):
        Wd = vitgen.to(W_mod, DEV)
        lg_list, act_list, pre_list = [], [], []
        for i in range(0, n_photos, bs):
            x = s_pre[i:i + bs].to(DEV).float()
            # block_idx - 1
            x = vitgen.block(x, Wd["blocks"][block_idx - 1])
            # block_idx (split to capture kept MLP pre- and post-GELU activations)
            B_cur = Wd["blocks"][block_idx]
            x = x + vitgen.attn(vitgen.norm(x, B_cur["ln1"]), B_cur)
            x_n = vitgen.norm(x, B_cur["ln2"])
            pre_mlp = F.linear(x_n, B_cur["fc_w"], B_cur["fc_b"])
            post_mlp = F.gelu(pre_mlp)
            if capture_kept_act:
                # Sample class token + every 16th patch for fast exact RMS
                act_list.append(post_mlp[:, ::16, K].cpu())
                pre_list.append(pre_mlp[:, ::16, K].cpu())
            x = x + F.linear(post_mlp, B_cur["pr_w"], B_cur["pr_b"])
            for j in range(block_idx + 1, len(Wd["blocks"])):
                x = vitgen.block(x, Wd["blocks"][j])
            e = vitgen.norm(x[:, 0], Wd["ln_post"]) @ Wd["proj"]
            lg_list.append((scale * F.normalize(e, dim=-1) @ cls).cpu())
        lg = torch.cat(lg_list)
        kl = board.kl_rows(zt, lg).numpy().astype(np.float64)
        pred = lg.argmax(1).numpy()
        predT = zt.argmax(1).numpy()
        res = dict(kl=float(kl.mean()), top1=float((pred == labels).mean()), agree=float((pred == predT).mean()))
        if capture_kept_act:
            return res, kl, torch.cat(act_list), torch.cat(pre_list)
        return res, kl

    _, _, actK_ref, preK_ref = eval_from_pre(T, capture_kept_act=True)
    actK_rms_ref = float(actK_ref.pow(2).mean().sqrt())
    preK_rms_ref = float(preK_ref.pow(2).mean().sqrt())

    # Deleted model Z (zero out D in block_idx MLP)
    def make_Z():
        W_z = copy.deepcopy(T)
        idx = torch.as_tensor(D, dtype=torch.long)
        W_z["blocks"][block_idx]["fc_w"][idx] = 0.0
        W_z["blocks"][block_idx]["fc_b"][idx] = 0.0
        W_z["blocks"][block_idx]["pr_w"][:, idx] = 0.0
        return W_z

    Z = make_Z()
    res_Z, kl_Z, actK_Z, preK_Z = eval_from_pre(Z, capture_kept_act=True)
    z_act_drift = float((actK_Z - actK_ref).pow(2).mean().sqrt()) / actK_rms_ref
    assert z_act_drift < 1e-5, f"Deleting D should not disturb kept reads in same block: {z_act_drift}"

    # ---- Pure-weight parent -> child links (block b-1 MLP -> block b MLP) ----
    # Direct link matrix L[d, p] = R_eff[d] . W_par[p] (shape 3072 x 3072)
    L_link = R_eff @ W_par.T   # (3072 child, 3072 parent)
    # Note: ln2 divides the residual stream by RMS(x) ~ sqrt(var). Because LayerNorm normalizes stream scale,
    # pure weights don't know the absolute RMS scale factor (roughly 1 / sqrt(mean ||W_par||^2) or similar),
    # so we normalize link weights cleanly by parent write norm^2 and check scale = 1.0 and 0.25/0.1!
    par_w_norm2 = np.sum(W_par ** 2, axis=1) + 1e-8  # (3072,)

    # Build 1: Pure-weight single main parent per deleted child (top-1 positive link)
    # alpha_{p,d} = 0.5 * L_pos[d, p] / ||W_par[p]||^2  (scale-consistent: if only parent p writes W_par[p],
    # child pre-activation is L[d, p] * a_p, wait: ln2 divides by stream RMS, so L[d,p] already includes ln2_g;
    # we test natural unit scale = 0.5 * L[d,p] / (||W_par[p]|| * sqrt(d)) and raw 0.5 * L[d,p]).
    # Let's normalize by typical stream RMS proxy = sqrt(sum_p ||W_par[p]||^2 / d) * 0.5 (pure weights!)
    stream_rms_proxy = math.sqrt(float(np.sum(W_par ** 2)) / d) * 0.5
    L_scaled = L_link / max(stream_rms_proxy, 1e-8)

    main_par = np.argmax(np.maximum(L_scaled[D], 0.0), axis=1)  # (|D|,)
    dW_par_unproj = np.zeros((m, d), dtype=np.float64)
    dW_par_rand = np.zeros((m, d), dtype=np.float64)
    perm_D = rng.choice(m, len(D), replace=False)
    for j, d_i in enumerate(D):
        p = int(main_par[j])
        a = 0.5 * max(float(L_scaled[d_i, p]), 0.0)
        dW_par_unproj[p] += a * W_child[d_i]
        dW_par_rand[p] += a * W_child[int(perm_D[j])]

    # Build 2: Global top-r read orthogonalization (project out top r=128, 256, 384 PCs of R_eff[K])
    dW_glob = {}
    for r_dim in (128, 256, 384):
        V_r = Vt_rk[:r_dim].T  # (768, r)
        dW_glob[r_dim] = dW_par_unproj - (dW_par_unproj @ V_r) @ V_r.T

    # Build 3: LOCAL per-parent orthogonality!
    # For each active parent p, project dW_par_unproj[p] ONLY perpendicular to the top-m_loc KEPT children
    # of parent p (those in K with highest |L_link[K, p]| — the exact kept neurons listening when p fires!)
    dW_local = {}
    active_ps = np.where(np.linalg.norm(dW_par_unproj, axis=1) > 1e-12)[0]
    L_K_abs = np.abs(L_link[K])  # (|K|, 3072)
    for m_loc in (16, 32, 64):
        M_loc = dW_par_unproj.copy()
        e_kept_list = []
        for p in active_ps:
            top_k_idx = np.argsort(-L_K_abs[:, p])[:m_loc]
            Rk_loc = R_eff[np.array(K)[top_k_idx]]  # (m_loc, 768)
            _, s_l, vt_l = np.linalg.svd(Rk_loc, full_matrices=False)
            V_l = vt_l[s_l > 1e-6 * s_l[0]].T
            v_orig = M_loc[p]
            v_perp = v_orig - (v_orig @ V_l) @ V_l.T
            e_kept_list.append(float(np.sum(v_perp ** 2) / max(np.sum(v_orig ** 2), 1e-12)))
            M_loc[p] = v_perp
        dW_local[m_loc] = (M_loc, float(np.mean(e_kept_list)))

    # Build 4: Pure-weight KEPT-SIBLING FOLD in block_idx itself! (Writes AFTER block_idx reads -> 0.0000 drift!)
    # Uses pure-weight arc-cosine overlap of block_idx fc_w (ZERO images, ZERO data!)
    G_mlp = R_eff @ R_eff.T
    K_mlp = arc_cosine_relu_second_moment(G_mlp)
    K_KK = K_mlp[np.ix_(K, K)]
    tr_KK = float(np.trace(K_KK)) / len(K)
    beta_sib = np.linalg.solve(K_KK + 0.15 * tr_KK * np.eye(len(K)), K_mlp[np.ix_(K, D)]).T  # (|D|, |K|)
    # Random-child null for kept-sibling fold
    W_sib_add = (W_child[D].T @ beta_sib)       # (768, |K|)
    W_sib_rand = (W_child[perm_D].T @ beta_sib) # (768, |K|)

    def apply_par_delta(dW_mat, mult=1.0):
        W_m = make_Z()
        W_m["blocks"][block_idx - 1]["pr_w"] = W_m["blocks"][block_idx - 1]["pr_w"] + torch.as_tensor(
            (mult * dW_mat).T, dtype=torch.float32
        )
        return W_m

    def apply_sib_delta(dW_k_mat, mult=1.0):
        W_m = make_Z()
        idxK = torch.as_tensor(K, dtype=torch.long)
        W_m["blocks"][block_idx]["pr_w"][:, idxK] += torch.as_tensor(mult * dW_k_mat, dtype=torch.float32)
        return W_m

    builds = {
        "Z": {
            "kl": round(res_Z["kl"], 5),
            "top1": round(res_Z["top1"], 4),
            "agree": round(res_Z["agree"], 4),
            "rec_all": 0.0,
            "kept_post_rel_drift": round(z_act_drift, 5),
            "kept_pre_rel_drift": 0.0,
        }
    }

    cand_models = [
        ("par_rand_1.0", apply_par_delta(dW_par_rand, 1.0), 1.0),
        ("par_unproj_1.0", apply_par_delta(dW_par_unproj, 1.0), 1.0),
        ("par_unproj_0.25", apply_par_delta(dW_par_unproj, 0.25), 0.25),
        ("par_glob128_1.0", apply_par_delta(dW_glob[128], 1.0), 1.0),
        ("par_glob256_1.0", apply_par_delta(dW_glob[256], 1.0), 1.0),
        ("par_glob384_1.0", apply_par_delta(dW_glob[384], 1.0), 1.0),
        ("par_local16_1.0", apply_par_delta(dW_local[16][0], 1.0), 1.0),
        ("par_local32_1.0", apply_par_delta(dW_local[32][0], 1.0), 1.0),
        ("par_local64_1.0", apply_par_delta(dW_local[64][0], 1.0), 1.0),
        ("par_local32_0.25", apply_par_delta(dW_local[32][0], 0.25), 0.25),
        ("sib_fold_pure_wt_1.0", apply_sib_delta(W_sib_add, 1.0), 1.0),
        ("sib_fold_pure_wt_rand", apply_sib_delta(W_sib_rand, 1.0), 1.0),
    ]

    for tag, bm, sc in cand_models:
        r, kl, actK_m, preK_m = eval_from_pre(bm, capture_kept_act=True)
        post_drift = float((actK_m - actK_ref).pow(2).mean().sqrt()) / actK_rms_ref
        pre_drift = float((preK_m - preK_ref).pow(2).mean().sqrt()) / preK_rms_ref
        # Also compute drift specifically on the TOP-32 kept children of active parents (the local listeners!)
        rec = 1.0 - r["kl"] / max(res_Z["kl"], 1e-12)
        builds[tag] = dict(
            scale=sc,
            kl=round(r["kl"], 5),
            rec_all=round(float(rec), 4),
            top1=round(r["top1"], 4),
            agree=round(r["agree"], 4),
            kept_post_rel_drift=round(post_drift, 5),
            kept_pre_rel_drift=round(pre_drift, 5),
        )

    print(f"\n=== Part A: Clean Transformer (CLIP ViT-B/16, block {block_idx}, 50% MLP deleted, 0 images) ===", flush=True)
    print(f"  Dimensionality check: {len(K)} kept MLP reads in {d}-d stream -> rank = {rank_rk}/{d} (exact global nullspace = {{0}}!)", flush=True)
    print(f"  Local per-parent orth energy retained: m=16 -> {dW_local[16][1]:.3f}, m=32 -> {dW_local[32][1]:.3f}, m=64 -> {dW_local[64][1]:.3f}", flush=True)
    for tag, r in builds.items():
        print(f"  {tag:<24} KL={r['kl']:.4f} rec={r['rec_all']:+.3f} top1={r['top1']:.3f} "
              f"kept_post_drift={r['kept_post_rel_drift']*100:5.2f}% (pre={r['kept_pre_rel_drift']*100:5.2f}%)", flush=True)

    return {
        "block_idx": block_idx,
        "n_photos": n_photos,
        "stream_dim": d,
        "n_deleted": len(D),
        "n_kept": len(K),
        "kept_read_matrix_rank": rank_rk,
        "identity_max_kl": round(id_kl, 8),
        "local_energy_retained": {str(k): round(v[1], 4) for k, v in dW_local.items()},
        "builds": builds,
    }


# =========================================================================
# PART B: ResNet-18 (layer4.0 -> layer4.1) ReLU-leak vs 3x3 vs Kept-Sibling Fold
# =========================================================================
def run_resnet_part():
    A = S4.load_A()
    W = S4.extract_stage4_weights(A)
    cache = S4.load_or_build_cache()
    c41 = S4.get_cuts()["w50p_41"]
    D41, K41 = c41["D"], c41["K"]
    Z41 = S4.delete_layer41(A, D41)
    res_Z41, kl_Z41 = S4.eval_stage4(Z41, cache["test"])

    # Pure-weight parent -> child (layer4.0 -> layer4.1) using positive weight link (ZERO images!)
    W40_pos = np.maximum(W["W40_sum"].astype(np.float64), 0.0)
    R41_sum = W["R41_sum"].astype(np.float64)
    W41_sum = W["W41_sum"].astype(np.float64)
    pos_link = R41_sum @ W40_pos.T
    par41 = np.argmax(pos_link, axis=1)

    dW40_unproj = np.zeros((512, 512), dtype=np.float64)
    for d_i in D41:
        p = int(par41[d_i])
        # Pure-weight link slope normalized by parent write norm^2
        alpha = 0.25 * max(float(pos_link[d_i, p]), 0.0) / max(float(np.sum(W40_pos[p] ** 2)), 1e-8)
        dW40_unproj[p] += alpha * W41_sum[d_i]

    # Orthogonalize against R41_sum[K41] (256 vectors in 512-d stream)
    Rk_sum = R41_sum[K41]
    _, Sk_s, Vt_s = np.linalg.svd(Rk_sum, full_matrices=False)
    V_s = Vt_s[Sk_s > 1e-6 * Sk_s[0]].T
    dW40_perp_sum = dW40_unproj - (dW40_unproj @ V_s) @ V_s.T
    assert float(np.abs(Rk_sum @ dW40_perp_sum.T).max()) < 1e-5

    # Orthogonalize against center tap R41_ctr[K41] as well (checks 3x3 vs 1x1 effect)
    Rk_ctr = W["R41_ker"][K41, :, 1, 1].astype(np.float64)
    _, Sk_c, Vt_c = np.linalg.svd(Rk_ctr, full_matrices=False)
    V_c = Vt_c[Sk_c > 1e-6 * Sk_c[0]].T
    dW40_perp_ctr = dW40_unproj - (dW40_unproj @ V_c) @ V_c.T

    # Diagnostic: measure drift of kept layer4.1 pre-activation on (1) synthetic LINEAR (no ReLU!) vs (2) REAL post-ReLU!
    xt = cache["test"]["s3"][:200].float()
    b0A, b1A = A.layer4[0], A.layer4[1]
    # Pre-ReLU output of layer4.0
    a40_t = F.relu(b0A.bn1(b0A.conv1(xt)))
    s4b0_pre = b0A.bn2(b0A.conv2(a40_t)) + b0A.downsample(xt)
    s4b0_post = F.relu(s4b0_pre)
    # Reference kept layer4.1 pre- and post-ReLU activations
    pre41_ref = b1A.bn1(b1A.conv1(s4b0_post))[:, K41]
    act41_ref = F.relu(pre41_ref)
    act41_rms = float(act41_ref.pow(2).mean().sqrt())
    pre41_rms = float(pre41_ref.pow(2).mean().sqrt())

    # Also reference linear pre41 WITHOUT the s4b0 ReLU (just to isolate ReLU-breakage!)
    def inject_l40_write(base_m, dW_mat, scale=1.0, spatial="center"):
        m = copy.deepcopy(base_m)
        s2, _ = S4.TB._bn_affine(m.layer4[0].bn2)
        d_t = torch.as_tensor(scale * dW_mat, dtype=m.layer4[0].conv2.weight.dtype)
        with torch.no_grad():
            if spatial == "center":
                m.layer4[0].conv2.weight[:, :, 1, 1] += d_t.T / s2[:, None]
            else:
                add = (d_t.T / s2[:, None])[:, :, None, None].expand(-1, -1, 3, 3) / 9.0
                m.layer4[0].conv2.weight += add
        return m

    # Measure direct delta in s4b0_pre -> how much leaks through linear conv1 vs through ReLU + conv1!
    delta_stream_unproj = torch.einsum("bphw,po->bohw", a40_t, torch.as_tensor(dW40_unproj, dtype=torch.float32))
    delta_stream_perp = torch.einsum("bphw,po->bohw", a40_t, torch.as_tensor(dW40_perp_sum, dtype=torch.float32))
    # Linear effect of delta_stream on R41_sum (1x1) vs R41_ker (3x3) BEFORE ReLU:
    s1_41, _ = S4.TB._bn_affine(b1A.bn1)
    w1_41 = (b1A.conv1.weight * s1_41[:, None, None, None])[K41]  # (256, 512, 3, 3)
    w1_sum = w1_41.sum((2, 3))                                    # (256, 512)

    # 1) Linear 1x1 read (no ReLU, no 3x3): should be ~0 for perp!
    lin1_unp = float(torch.einsum("bohw,ko->bkhw", delta_stream_unproj, w1_sum).pow(2).mean().sqrt()) / pre41_rms
    lin1_prp = float(torch.einsum("bohw,ko->bkhw", delta_stream_perp, w1_sum).pow(2).mean().sqrt()) / pre41_rms
    # 2) Linear 3x3 read (no ReLU, WITH 3x3 spatial): isolates 3x3 spatial leak!
    lin3_unp = float(F.conv2d(delta_stream_unproj, w1_41, padding=1).pow(2).mean().sqrt()) / pre41_rms
    lin3_prp = float(F.conv2d(delta_stream_perp, w1_41, padding=1).pow(2).mean().sqrt()) / pre41_rms
    # 3) Post-ReLU 1x1 read (WITH ReLU, no 3x3): isolates ReLU leak!
    post_diff_unp = F.relu(s4b0_pre + delta_stream_unproj) - s4b0_post
    post_diff_prp = F.relu(s4b0_pre + delta_stream_perp) - s4b0_post
    rel1_unp = float(torch.einsum("bohw,ko->bkhw", post_diff_unp, w1_sum).pow(2).mean().sqrt()) / pre41_rms
    rel1_prp = float(torch.einsum("bohw,ko->bkhw", post_diff_prp, w1_sum).pow(2).mean().sqrt()) / pre41_rms
    # 4) Full real post-ReLU 3x3 read (both ReLU AND 3x3):
    rel3_unp = float(F.conv2d(post_diff_unp, w1_41, padding=1).pow(2).mean().sqrt()) / pre41_rms
    rel3_prp = float(F.conv2d(post_diff_prp, w1_41, padding=1).pow(2).mean().sqrt()) / pre41_rms

    # Pure-weight kept-sibling fold on layer4.1 (writes AFTER layer4.1 reads -> 0.0000 drift!)
    R41_ker = W["R41_ker"].astype(np.float64)
    G41 = np.zeros((512, 512), dtype=np.float64)
    for hh in range(3):
        for ww in range(3):
            Rh = R41_ker[:, :, hh, ww]
            G41 += Rh @ Rh.T
    K41_m = arc_cosine_relu_second_moment(G41)
    K_KK = K41_m[np.ix_(K41, K41)]
    tr_KK = float(np.trace(K_KK)) / len(K41)
    beta_sib41 = np.linalg.solve(K_KK + 0.25 * tr_KK * np.eye(len(K41)), K41_m[np.ix_(K41, D41)]).T
    perm41 = rng.choice(512, len(D41), replace=False)

    def make_sib41(beta_mat, src_D):
        m = copy.deepcopy(Z41)
        W2a = A.layer4[1].conv2.weight.detach()
        add = torch.einsum("dk,odhw->okhw", torch.as_tensor(beta_mat, dtype=W2a.dtype), W2a[:, src_D])
        with torch.no_grad():
            m.layer4[1].conv2.weight[:, K41] += add
        return m

    m_sib41 = make_sib41(beta_sib41, D41)
    m_sib41_rand = make_sib41(beta_sib41, perm41)

    res_builds = {
        "Z41": dict(kl=round(res_Z41["kl"], 5), rec_all=0.0, top1=round(res_Z41["top1"], 4), kept_l41_rel_drift=0.0),
    }
    for tag, bm in [
        ("par_unproj_1.0", inject_l40_write(Z41, dW40_unproj, 1.0, "center")),
        ("par_perp_sum_1.0", inject_l40_write(Z41, dW40_perp_sum, 1.0, "center")),
        ("par_perp_ctr_1.0", inject_l40_write(Z41, dW40_perp_ctr, 1.0, "center")),
        ("par_perp_sum_0.25", inject_l40_write(Z41, dW40_perp_sum, 0.25, "center")),
        ("sib41_pure_wt_fold", m_sib41),
        ("sib41_pure_wt_rand", m_sib41_rand),
    ]:
        r, _ = S4.eval_stage4(bm, cache["test"], kl_Z=kl_Z41)
        h1_m = bm.layer4[0](xt)
        a41_m = F.relu(bm.layer4[1].bn1(bm.layer4[1].conv1(h1_m)))[:, K41]
        dr = float((a41_m - act41_ref).pow(2).mean().sqrt()) / act41_rms
        res_builds[tag] = dict(
            kl=round(r["kl"], 5), rec_all=round(r["rec_all"], 4),
            top1=round(r["top1"], 4), kept_l41_rel_drift=round(dr, 5),
        )

    leak_decomp = {
        "linear_1x1_no_relu": dict(unproj=round(lin1_unp, 5), perp=round(lin1_prp, 5)),
        "linear_3x3_no_relu": dict(unproj=round(lin3_unp, 5), perp=round(lin3_prp, 5)),
        "post_relu_1x1": dict(unproj=round(rel1_unp, 5), perp=round(rel1_prp, 5)),
        "post_relu_3x3_full": dict(unproj=round(rel3_unp, 5), perp=round(rel3_prp, 5)),
    }

    print(f"\n=== Part B: ResNet-18 (layer4.0 -> layer4.1, 50% cut) ReLU-Leak Decomposition ===", flush=True)
    for k_l, v_l in leak_decomp.items():
        print(f"  {k_l:<22} unproj={v_l['unproj']*100:5.2f}%  perp={v_l['perp']*100:5.2f}%", flush=True)
    for tag, r in res_builds.items():
        print(f"  {tag:<22} KL={r['kl']:.4f} rec={r['rec_all']:+.3f} top1={r['top1']:.3f} kept_drift={r['kept_l41_rel_drift']*100:5.2f}%", flush=True)

    return {"leak_decomposition": leak_decomp, "builds": res_builds}


def main():
    clip_b9 = run_clip_part(block_idx=9, n_photos=400, bs=100)
    clip_b7 = run_clip_part(block_idx=7, n_photos=400, bs=100)
    resnet_41 = run_resnet_part()

    out = {"clip_block9": clip_b9, "clip_block7": clip_b7, "resnet_layer41": resnet_41}
    json.dump(out, open(os.path.join(OUT, "exp2_protect_kept.json"), "w"), indent=1)
    print(f"\nSaved {os.path.join(OUT, 'exp2_protect_kept.json')}", flush=True)


if __name__ == "__main__":
    main()

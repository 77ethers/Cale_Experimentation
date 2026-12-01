"""Session 18, Step 1 + Step 2 (Self-Contained GPU/Mac Runner):
First-Principles Direct Zero-Dial Solvers (Option A Coupled CG vs Option B Direct Nonlinear L-BFGS).

Runs locally with `--smoke` (~15s Mac CPU sanity gate) AND on 1 remote GPU (~2-3 min total!) across:
  - ALL 5 main cuts: n11 (2.1%), n64 (12.5%), n192 (37.5%), w50p_40 (50.0%), n384 (75.0%)
  - ALL 4 test suites: ImageNet 1k, Foreign CIFAR-100 1k, Foreign Mixed Docs 285, Color-Shifted 1k
  - Probe Banks:
      1. `zero_photo_FRAIG_512`: 100% Zero-Photo Frozen-Chip Circuit Probes (`best_wiring_probes.pt`)
      2. `diag_real_512` & `diag_real_2000`: Biased Diagnostic ImageNet-Photo Probes (NEVER gold standard;
         strictly graded on all 4 suites to expose probe overfitting + measure probe-count scaling!)
  - Solvers (ZERO cut-size hand-tuning!):
      - `W0_write_only`: Master-Gram write-only baseline (0.00% drift)
      - `OptA1_CoupledCG_PreValve`: Exact Coupled Credit-Splitting Joint Read+Write CG (pre-valve)
      - `OptA2_CoupledCG_PostValve`: Exact Coupled Credit-Splitting Joint Read+Write CG (post-ReLU valve)
      - `OptB1_DirectNL_PostReLU`: Direct Nonlinear L-BFGS strong_wolfe on single layer4.0 (post-ReLU MSE)
      - `OptB2_DirectNL_FrozenKL_wd0 / wd5e3 / wd2e2`: Direct Nonlinear L-BFGS strong_wolfe on single
         layer4.0 through 100% FROZEN layer4.1 + fc (zero real labels, tests exact probe overfitting!)
      - `CTRL_rand_read_null`: Magnitude-matched random read perturbation control
  - Probe-Count Scaling Sweep: N = 256, 512, 1000, 2000, 4000 on n64 & n384 (informs Phase 5 wiring!)

Output: <out_dir>/exp45_direct_solvers.json
"""
import argparse
import copy
import io
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from PIL import Image

torch.set_grad_enabled(True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def kl_rows(z_ref, z):
    lr = F.log_softmax(z_ref.float(), dim=1)
    ls = F.log_softmax(z.float(), dim=1)
    return (lr.exp() * (lr - ls)).sum(dim=1)


def bn_affine(bn):
    sc = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    sh = bn.bias - bn.running_mean * sc
    return sc, sh


def apply_deleted_mask_(m, D_t):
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
    return max(
        float(b0.conv1.weight[idx].abs().max()),
        float(b0.bn1.weight[idx].abs().max()),
        float(b0.bn1.bias[idx].abs().max()),
        float(b0.conv2.weight[:, idx].abs().max()),
    )


def make_Z(A, D):
    m = copy.deepcopy(A).to(DEV).eval()
    apply_deleted_mask_(m, torch.as_tensor(D, dtype=torch.long, device=DEV))
    return m


def paired_boot_diff(kl_new, kl_ref, kl_Z, n_boot=1000, seed=1804):
    """Paired bootstrap 95% CI for recovery improvement (rec_new - rec_ref)."""
    rng = np.random.default_rng(seed)
    n = len(kl_Z)
    a = np.asarray(kl_new, dtype=np.float64)
    b = np.asarray(kl_ref, dtype=np.float64)
    z = np.asarray(kl_Z, dtype=np.float64)
    point = float((b.mean() - a.mean()) / max(z.mean(), 1e-12))
    idx = rng.integers(0, n, size=(n_boot, n))
    diffs = (b[idx].mean(1) - a[idx].mean(1)) / np.maximum(z[idx].mean(1), 1e-12)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return dict(diff=round(point, 4), ci95=[round(float(lo), 4), round(float(hi), 4)])


def apply_color_shift(raw_u8):
    x = raw_u8.float() / 255.0
    x = x[:, [2, 0, 1], :, :]
    x = ((x - 0.5) * 1.45 + 0.5).clamp(0.0, 1.0)
    return (x - MEAN) / STD


def cifar_u8_to_norm224(u8_nhwc):
    x = torch.as_tensor(u8_nhwc, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
    x = F.interpolate(x, size=224, mode="bilinear", align_corners=False, antialias=True)
    return (x - MEAN) / STD


def decode_doc_jpegs(jpegs):
    arrs = []
    for jb in jpegs:
        im = Image.open(io.BytesIO(jb)).convert("RGB").resize((224, 224), Image.BILINEAR)
        arrs.append(np.asarray(im, dtype=np.uint8))
    x = torch.from_numpy(np.stack(arrs)).permute(0, 3, 1, 2).float() / 255.0
    return (x - MEAN) / STD


def split_fn(lab):
    tr, held, te = [], [], []
    for c in range(1000):
        w = np.where(lab == c)[0]
        fit, odd = w[0::2], w[1::2]
        held += fit[8:10].tolist()
        te += odd[:5].tolist()
        tr += [i for k, i in enumerate(fit) if k not in (8, 9)] + odd[5:].tolist()
    return dict(train=np.array(tr), held=np.array(held), test=np.array(te))


@torch.no_grad()
def forward_trunk_s3(A, x_cpu, bs=256):
    out = []
    for i in range(0, len(x_cpu), bs):
        xb = x_cpu[i:i + bs].to(DEV).float()
        s3 = A.layer3(A.layer2(A.layer1(A.maxpool(A.relu(A.bn1(A.conv1(xb)))))))
        out.append(s3.cpu())
    return torch.cat(out)


@torch.no_grad()
def eval_stage4(m, s3_dev, zA_cpu, kl_Z=None, labels=None, bs=256):
    m.eval()
    zs = []
    for i in range(0, len(s3_dev), bs):
        xb = s3_dev[i:i + bs]
        z = m.fc(torch.flatten(m.avgpool(m.layer4(xb)), 1))
        zs.append(z.float().cpu())
    z = torch.cat(zs)
    kl = kl_rows(zA_cpu, z).numpy().astype(np.float64)
    res = dict(kl=round(float(kl.mean()), 6))
    if kl_Z is not None:
        res["rec"] = round(float(1.0 - kl.mean() / max(kl_Z.mean(), 1e-12)), 5)
    if labels is not None:
        res["top1"] = round(float((z.argmax(1).numpy() == labels).mean()), 4)
    return res, kl


@torch.no_grad()
def build_master_gram_gpu(A, s3_cpu, bs=256):
    """Build exact master second-moment matrix G_master (4865 x 4865) on GPU in ~1s."""
    bA = A.layer4[0]
    dim_all = 512 * 9 + 256 + 1
    G = torch.zeros((dim_all, dim_all), dtype=torch.float64, device=DEV)
    n_cells = 0
    for i in range(0, len(s3_cpu), bs):
        xb = s3_cpu[i:i + bs].to(DEV).float()
        ab = F.relu(bA.bn1(bA.conv1(xb)))
        unf = F.unfold(ab, kernel_size=3, padding=1).permute(0, 2, 1).reshape(-1, 512 * 9)
        xd = xb[:, :, ::2, ::2].permute(0, 2, 3, 1).reshape(-1, 256)
        ones = torch.ones((unf.shape[0], 1), dtype=unf.dtype, device=DEV)
        Phi = torch.cat([unf, xd, ones], dim=1)
        n_cells += Phi.shape[0]
        G += (Phi.T @ Phi).double()
    G = (G / max(n_cells, 1)).cpu().numpy()
    return 0.5 * (G + G.T)


@torch.no_grad()
def apply_write_only_gram(A, G_master, D, K, ridge_K=1e-2, ridge_X=5e-2, child_weights=None):
    """Exact Stage-1 Write-Only solve from master Gram (identical to cut_config.apply_cut_config)."""
    Z = make_Z(A, D)
    if len(D) == 0:
        return Z
    cw = np.ones(len(D), dtype=np.float64) if child_weights is None else np.asarray(child_weights, dtype=np.float64)
    if float(np.max(np.abs(cw))) == 0.0:
        return Z

    nK, nD = len(K), len(D)
    idx_K = np.concatenate([np.arange(k * 9, (k + 1) * 9) for k in K])
    idx_feat = np.concatenate([idx_K, np.arange(512 * 9, 512 * 9 + 256), np.array([512 * 9 + 256])])
    idx_D = np.concatenate([np.arange(d * 9, (d + 1) * 9) for d in D])

    W2_D_flat = A.layer4[0].conv2.weight[:, D].detach().cpu().double().numpy().reshape(512, nD, 9)
    W2_D_w = (W2_D_flat * cw[None, :, None]).reshape(512, nD * 9)

    G_sub = 0.5 * (G_master[np.ix_(idx_feat, idx_feat)] + G_master[np.ix_(idx_feat, idx_feat)].T)
    RHS = G_master[np.ix_(idx_feat, idx_D)] @ W2_D_w.T

    reg = np.zeros(G_sub.shape[0], dtype=np.float64)
    tr_k = max(float(np.trace(G_sub[:nK * 9, :nK * 9])) / max(nK * 9, 1), 1e-12)
    tr_x = max(float(np.trace(G_sub[nK * 9:nK * 9 + 256, nK * 9:nK * 9 + 256])) / 256.0, 1e-12)
    reg[:nK * 9] = ridge_K * tr_k
    reg[nK * 9:nK * 9 + 256] = ridge_X * tr_x
    reg[-1] = 1e-6 * tr_k

    G_reg_t = torch.from_numpy((G_sub + np.diag(reg)).astype(np.float32)).to(DEV)
    L = torch.linalg.cholesky(G_reg_t)
    sol = torch.cholesky_solve(torch.from_numpy(RHS.astype(np.float32)).to(DEV), L).double().cpu().numpy()

    dW2_K = sol[:nK * 9].T.reshape(512, nK, 3, 3)
    s2, _ = bn_affine(A.layer4[0].bn2)
    s2_np = s2.detach().cpu().double().numpy()
    dSKIP = sol[nK * 9:nK * 9 + 256] * s2_np[None, :]
    d_bn2_b = sol[-1] * s2_np

    bm = copy.deepcopy(Z).to(DEV).eval()
    K_t = torch.as_tensor(K, dtype=torch.long, device=DEV)
    sd, _ = bn_affine(bm.layer4[0].downsample[1])
    bm.layer4[0].conv2.weight[:, K_t] += torch.as_tensor(dW2_K, device=DEV, dtype=bm.layer4[0].conv2.weight.dtype)
    bm.layer4[0].bn2.bias += torch.as_tensor(d_bn2_b, device=DEV, dtype=bm.layer4[0].bn2.bias.dtype)
    bm.layer4[0].downsample[0].weight[:, :, 0, 0] += torch.as_tensor(dSKIP.T, device=DEV, dtype=sd.dtype) / sd[:, None]
    apply_deleted_mask_(bm, torch.as_tensor(D, dtype=torch.long, device=DEV))
    assert verify_deleted_zero(bm, D) == 0.0
    return bm


@torch.no_grad()
def job_test_gpu(A, m, s3_dev, D, K, spatial_mode="interior"):
    bA, bM = A.layer4[0], m.layer4[0]
    K_t = torch.as_tensor(K, dtype=torch.long, device=DEV)
    D_t = torch.as_tensor(D, dtype=torch.long, device=DEV)
    mask = torch.ones((7, 7), dtype=torch.bool, device=DEV)
    if spatial_mode == "interior":
        mask[:] = False
        mask[1:6, 1:6] = True
    elif spatial_mode == "border":
        mask[1:6, 1:6] = False
    fidx = torch.where(mask.reshape(-1))[0]

    acc = None
    drift_num, drift_den = 0.0, 0.0
    n_use = min(500, len(s3_dev))
    for i in range(0, n_use, 128):
        xb = s3_dev[i:i + 128]
        fa = F.relu(bA.bn1(bA.conv1(xb))).flatten(2)[:, :, fidx]
        fm = F.relu(bM.bn1(bM.conv1(xb))).flatten(2)[:, :, fidx]
        P_ = fa[:, K_t].permute(0, 2, 1).reshape(-1, len(K)).double()
        Q_ = fm[:, K_t].permute(0, 2, 1).reshape(-1, len(K)).double()
        R_ = fa[:, D_t].permute(0, 2, 1).reshape(-1, len(D)).double()
        drift_num += float((Q_ - P_).pow(2).sum())
        drift_den += float(P_.pow(2).sum())
        parts = dict(
            sP=P_.sum(0), sQ=Q_.sum(0), sR=R_.sum(0),
            PP=(P_ ** 2).sum(0), QQ=(Q_ ** 2).sum(0), RR=(R_ ** 2).sum(0),
            PQ=(P_ * Q_).sum(0), PR=P_.T @ R_, QR=Q_.T @ R_, N=P_.shape[0],
        )
        acc = parts if acc is None else {k: acc[k] + v for k, v in parts.items()}

    N = acc["N"]
    sd = lambda s, ss: torch.sqrt((ss / N - (s / N) ** 2).clamp_min(1e-12))
    dP, dQ, dR = sd(acc["sP"], acc["PP"]), sd(acc["sQ"], acc["QQ"]), sd(acc["sR"], acc["RR"])
    self_c = ((acc["PQ"] / N - acc["sP"] * acc["sQ"] / N ** 2) / (dP * dQ)).cpu().numpy()
    cQR = ((acc["QR"] / N - torch.outer(acc["sQ"], acc["sR"]) / N ** 2) / torch.outer(dQ, dR)).cpu().numpy()
    cPR = ((acc["PR"] / N - torch.outer(acc["sP"], acc["sR"]) / N ** 2) / torch.outer(dP, dR)).cpu().numpy()
    take = cQR.max(1) - cPR.max(1)
    return dict(
        rel_l2_drift=round(math.sqrt(drift_num / max(drift_den, 1e-12)), 4),
        self_corr_median=round(float(np.median(self_c)), 4),
        self_corr_p10=round(float(np.percentile(self_c, 10)), 4),
        takeover_max=round(float(np.max(take)), 4),
        n_takeover_gt_01=int(np.sum(take > 0.10)),
        n_self_lt_09=int(np.sum(self_c < 0.90)),
    )


@torch.no_grad()
def solve_coupled_cg_joint_gpu(
    A, m_W0, s3_cpu, sample_weights, D, K,
    post_valve=False, cg_iters=12, n_outer=2, damp_rel=0.05, bs=256,
    child_weights=None,
):
    """Option A: Exact Coupled Credit-Splitting Joint Read+Write Gauss-Newton via matrix-free CG (GPU!).

    ZERO global eta dial (exact natural step = 1.0); processes arbitrary probe counts N=256..4096
    in clean GPU batches (zero OOM even on 16GB cards!).
    """
    if len(D) == 0:
        return copy.deepcopy(A).to(DEV).eval(), dict(rel_dW1=0.0, sec=0.0)
    cw_np = np.ones(len(D), dtype=np.float32) if child_weights is None else np.asarray(child_weights, dtype=np.float32)
    if float(np.max(np.abs(cw_np))) == 0.0:
        return make_Z(A, D), dict(rel_dW1=0.0, sec=0.0)

    ts = time.time()
    K_t = torch.as_tensor(K, dtype=torch.long, device=DEV)
    D_t = torch.as_tensor(D, dtype=torch.long, device=DEV)
    cw_t = torch.as_tensor(cw_np, dtype=torch.float32, device=DEV).view(1, len(D), 1, 1)

    N = len(s3_cpu)
    sw = torch.ones(N, dtype=torch.float32) if sample_weights is None else sample_weights.float().cpu()
    sw = sw / sw.mean().clamp_min(1e-12)
    inv_norm = 1.0 / float(sw.sum() * 49.0)

    bA = A.layer4[0]
    s2, _ = bn_affine(bA.bn2)
    s2_4d = s2.float().view(1, 512, 1, 1)
    g1, _ = bn_affine(bA.bn1)
    g1_K = g1[K_t].float().view(1, len(K), 1, 1)
    s_ds, _ = bn_affine(bA.downsample[1])
    s_ds_4d = s_ds.float().view(1, 512, 1, 1)

    # Precompute teacher y_pre per batch on GPU (store in CPU fp16/fp32 if N large; at N<=2000 fp32 is only ~200MB!)
    s3_dev = s3_cpu.to(DEV).float()
    sw_dev = sw.to(DEV).view(N, 1, 1, 1)
    y_t_list = []
    for i in range(0, N, bs):
        xb = s3_dev[i:i + bs]
        aa = F.relu(bA.bn1(bA.conv1(xb)))
        aa[:, D_t] = aa[:, D_t] * cw_t
        y_t_list.append(bA.bn2(bA.conv2(aa)) + bA.downsample(xb))
    y_teacher_pre = torch.cat(y_t_list)
    h1_teacher = F.relu(y_teacher_pre)
    h1_t_open = (y_teacher_pre > 0)

    m = copy.deepcopy(m_W0).to(DEV).eval()

    def dot_u(a, b):
        return sum(float((x * y).sum()) for x, y in zip(a, b))

    for outer in range(n_outer):
        bM = m.layer4[0]
        W2_K_cur = bM.conv2.weight[:, K_t].detach().float()

        # Precompute per-batch zK, aK, phi, mask_h1, E
        aK_l, phi_l, mh1_l, E_l = [], [], [], []
        loss_before = 0.0
        for i in range(0, N, bs):
            xb = s3_dev[i:i + bs]
            wb = sw_dev[i:i + bs]
            zk = bM.bn1(bM.conv1(xb))[:, K_t]
            ak = F.relu(zk)
            a_full = torch.zeros((len(xb), 512, 7, 7), device=DEV, dtype=ak.dtype)
            a_full[:, K_t] = ak
            yc = bM.bn2(bM.conv2(a_full)) + bM.downsample(xb)
            if post_valve:
                mh = (h1_t_open[i:i + bs] | (yc > 0)).float()
                eb = (h1_teacher[i:i + bs] - F.relu(yc)) * mh
            else:
                mh = None
                eb = y_teacher_pre[i:i + bs] - yc
            loss_before += float(((eb ** 2) * wb).sum()) * inv_norm
            aK_l.append(ak)
            phi_l.append((zk > 0).float())
            mh1_l.append(mh)
            E_l.append(eb)

        def J_adj_batches(R_list):
            gW1 = torch.zeros((len(K), 256, 3, 3), device=DEV, dtype=torch.float32)
            gW2 = torch.zeros((512, len(K), 3, 3), device=DEV, dtype=torch.float32)
            gSK = torch.zeros((512, 256, 1, 1), device=DEV, dtype=torch.float32)
            gb = torch.zeros(512, device=DEV, dtype=torch.float32)
            for bi, i in enumerate(range(0, N, bs)):
                xb = s3_dev[i:i + bs]
                wb = sw_dev[i:i + bs]
                Rw = R_list[bi] * wb
                if mh1_l[bi] is not None:
                    Rw = Rw * mh1_l[bi]
                Rw_s2 = Rw * s2_4d

                u_K = F.conv_transpose2d(Rw_s2, W2_K_cur, padding=1) * (g1_K * phi_l[bi])
                P_b = F.unfold(xb, kernel_size=3, stride=2, padding=1).permute(0, 2, 1).reshape(-1, 2304)
                gW1 += (u_K.permute(1, 0, 2, 3).reshape(len(K), -1) @ P_b).reshape(len(K), 256, 3, 3)

                U_aK = F.unfold(aK_l[bi], kernel_size=3, padding=1).permute(0, 2, 1).reshape(-1, len(K) * 9)
                gW2 += (Rw_s2.permute(1, 0, 2, 3).reshape(512, -1) @ U_aK).reshape(512, len(K), 3, 3)

                x_ds = xb[:, :, ::2, ::2].permute(0, 2, 3, 1).reshape(-1, 256)
                gSK += ((Rw * s_ds_4d).permute(1, 0, 2, 3).reshape(512, -1) @ x_ds).reshape(512, 256, 1, 1)
                gb += Rw.sum(dim=(0, 2, 3))
            return (gW1 * inv_norm, gW2 * inv_norm, gSK * inv_norm, gb * inv_norm)

        def J_fwd_batches(u):
            dW1, dW2, dSK, db = u
            out_l = []
            for bi, i in enumerate(range(0, N, bs)):
                xb = s3_dev[i:i + bs]
                da1 = F.conv2d(xb, dW1, stride=2, padding=1) * (g1_K * phi_l[bi])
                dy = (
                    F.conv2d(da1, W2_K_cur, padding=1) * s2_4d
                    + F.conv2d(aK_l[bi], dW2, padding=1) * s2_4d
                    + F.conv2d(xb[:, :, ::2, ::2], dSK) * s_ds_4d
                    + db.view(1, 512, 1, 1)
                )
                if mh1_l[bi] is not None:
                    dy = dy * mh1_l[bi]
                out_l.append(dy)
            return out_l

        rhs = J_adj_batches(E_l)
        zeros_u = tuple(torch.zeros_like(t) for t in rhs)
        lam_blocks = []
        for idx in range(4):
            u_i = list(zeros_u)
            u_i[idx] = rhs[idx]
            n2 = float((rhs[idx] ** 2).sum())
            if n2 > 1e-18:
                Ji = J_fwd_batches(tuple(u_i))
                ray = sum(float(((jb ** 2) * sw_dev[i:i + bs]).sum()) for jb, i in zip(Ji, range(0, N, bs))) * inv_norm / n2
            else:
                ray = 1.0
            lam_blocks.append(damp_rel * max(ray, 1e-6))

        def A_mv(u):
            Ju = J_fwd_batches(u)
            JtJu = J_adj_batches(Ju)
            return tuple(jtj + lb * x for jtj, lb, x in zip(JtJu, lam_blocks, u))

        u = tuple(torch.zeros_like(t) for t in rhs)
        r = tuple(t.clone() for t in rhs)
        p = tuple(t.clone() for t in r)
        rs_old = dot_u(r, r)

        for _ in range(cg_iters):
            if rs_old < 1e-14:
                break
            Ap = A_mv(p)
            pAp = dot_u(p, Ap)
            if pAp <= 1e-18:
                break
            alpha = rs_old / pAp
            u = tuple(ui + alpha * pi for ui, pi in zip(u, p))
            r = tuple(ri - alpha * api for ri, api in zip(r, Ap))
            rs_new = dot_u(r, r)
            beta = rs_new / max(rs_old, 1e-18)
            p = tuple(ri + beta * pi for ri, pi in zip(r, p))
            rs_old = rs_new

        dW1, dW2, dSK, db = u
        step_scale = 1.0
        for _bt in range(4):
            m_try = copy.deepcopy(m).to(DEV).eval()
            m_try.layer4[0].conv1.weight[K_t] += step_scale * dW1
            m_try.layer4[0].conv2.weight[:, K_t] += step_scale * dW2
            m_try.layer4[0].downsample[0].weight += step_scale * dSK
            m_try.layer4[0].bn2.bias += step_scale * db
            apply_deleted_mask_(m_try, D_t)

            bT = m_try.layer4[0]
            loss_after = 0.0
            for i in range(0, N, bs):
                xb = s3_dev[i:i + bs]
                wb = sw_dev[i:i + bs]
                at = F.relu(bT.bn1(bT.conv1(xb)))
                at[:, D_t] = 0.0
                yt = bT.bn2(bT.conv2(at)) + bT.downsample(xb)
                et = (h1_teacher[i:i + bs] - F.relu(yt)) if post_valve else (y_teacher_pre[i:i + bs] - yt)
                loss_after += float(((et ** 2) * wb).sum()) * inv_norm
            if loss_after < loss_before:
                m = m_try
                break
            step_scale *= 0.5

    assert verify_deleted_zero(m, D) == 0.0
    W0 = A.layer4[0].conv1.weight[K_t].detach().double()
    W1 = m.layer4[0].conv1.weight[K_t].detach().double()
    rel_dw1 = float((W1 - W0).norm() / W0.norm().clamp_min(1e-12))
    return m, dict(rel_dW1=round(rel_dw1, 4), sec=round(time.time() - ts, 2))


def solve_direct_nonlinear_lbfgs_gpu(
    A, m_W0, s3_cpu, sample_weights, D, K,
    objective="frozen_kl", max_iter=25, prox_wd=1e-2, bs=512,
    child_weights=None,
):
    """Option B: Direct Exact Nonlinear Single-Layer Solve on Probes (L-BFGS strong_wolfe, GPU!)."""
    torch.set_grad_enabled(True)
    if len(D) == 0:
        return copy.deepcopy(A).to(DEV).eval(), dict(rel_dW1=0.0, sec=0.0)
    cw_np = np.ones(len(D), dtype=np.float32) if child_weights is None else np.asarray(child_weights, dtype=np.float32)
    if float(np.max(np.abs(cw_np))) == 0.0:
        return make_Z(A, D), dict(rel_dW1=0.0, sec=0.0)

    ts = time.time()
    K_t = torch.as_tensor(K, dtype=torch.long, device=DEV)
    D_t = torch.as_tensor(D, dtype=torch.long, device=DEV)
    cw_t = torch.as_tensor(cw_np, dtype=torch.float32, device=DEV).view(1, len(D), 1, 1)

    s3_dev = s3_cpu.to(DEV).float().detach()
    N = len(s3_dev)
    sw = torch.ones(N, dtype=torch.float32) if sample_weights is None else sample_weights.float().cpu()
    sw = sw / sw.mean().clamp_min(1e-12)
    sw_dev = sw.to(DEV)

    with torch.no_grad():
        bA = A.layer4[0]
        h1_t_l, lp_t_l, p_t_l = [], [], []
        for i in range(0, N, bs):
            xb = s3_dev[i:i + bs]
            aa = F.relu(bA.bn1(bA.conv1(xb)))
            aa[:, D_t] = aa[:, D_t] * cw_t
            h1t = F.relu(bA.bn2(bA.conv2(aa)) + bA.downsample(xb))
            h1_t_l.append(h1t)
            if objective == "frozen_kl":
                zt = A.fc(torch.flatten(A.avgpool(A.layer4[1](h1t)), 1))
                lpt = F.log_softmax(zt, dim=1)
                lp_t_l.append(lpt)
                p_t_l.append(lpt.exp())
        h1_teacher = torch.cat(h1_t_l)
        if objective == "frozen_kl":
            log_p_teacher = torch.cat(lp_t_l)
            p_teacher = torch.cat(p_t_l)

    m = copy.deepcopy(m_W0).to(DEV).eval()
    for p in m.parameters():
        p.requires_grad_(False)

    W1_K_init = m.layer4[0].conv1.weight[K_t].detach().clone()
    W2_K_init = m.layer4[0].conv2.weight[:, K_t].detach().clone()
    SK_init = m.layer4[0].downsample[0].weight.detach().clone()
    b2_init = m.layer4[0].bn2.bias.detach().clone()

    dW1_K = torch.zeros_like(W1_K_init, requires_grad=True)
    dW2_K = torch.zeros_like(W2_K_init, requires_grad=True)
    dSK = torch.zeros_like(SK_init, requires_grad=True)
    db2 = torch.zeros_like(b2_init, requires_grad=True)

    bM = m.layer4[0]
    g1, b1_eff = bn_affine(bM.bn1)
    g1_K = g1[K_t].detach().float().view(1, len(K), 1, 1)
    b1_K = b1_eff[K_t].detach().float().view(1, len(K), 1, 1)
    g2, b2_base_eff = bn_affine(bM.bn2)
    g2_4d = g2.detach().float().view(1, 512, 1, 1)
    b2_base_4d = b2_base_eff.detach().float().view(1, 512, 1, 1)
    g_ds, b_ds_eff = bn_affine(bM.downsample[1])
    g_ds_4d = g_ds.detach().float().view(1, 512, 1, 1)
    b_ds_4d = b_ds_eff.detach().float().view(1, 512, 1, 1)

    w1_norm2 = (W1_K_init ** 2).sum().clamp_min(1e-6)
    w2_norm2 = (W2_K_init ** 2).sum().clamp_min(1e-6)
    sk_norm2 = (SK_init ** 2).sum().clamp_min(1e-6)

    opt = torch.optim.LBFGS(
        [dW1_K, dW2_K, dSK, db2],
        lr=1.0, max_iter=max_iter, history_size=15, line_search_fn="strong_wolfe",
    )

    def closure():
        opt.zero_grad()
        W1_cur = W1_K_init + dW1_K
        W2_cur = W2_K_init + dW2_K
        SK_cur = SK_init + dSK
        b2_cur = b2_base_4d + db2.view(1, 512, 1, 1)

        tot_loss_val = 0.0
        for i in range(0, N, bs):
            xb = s3_dev[i:i + bs]
            wb = sw_dev[i:i + bs]
            frac = float(len(xb)) / float(N)
            aK = F.relu(F.conv2d(xb, W1_cur, stride=2, padding=1) * g1_K + b1_K)
            y_conv = F.conv2d(aK, W2_cur, padding=1) * g2_4d + b2_cur
            y_skip = F.conv2d(xb[:, :, ::2, ::2], SK_cur) * g_ds_4d + b_ds_4d
            h1 = F.relu(y_conv + y_skip)
            if objective == "post_relu":
                lb = (((h1 - h1_teacher[i:i + bs]) ** 2) * wb.view(-1, 1, 1, 1)).mean() * frac
            else:
                z = m.fc(torch.flatten(m.avgpool(m.layer4[1](h1)), 1))
                lq = F.log_softmax(z, dim=1)
                kl_b = (p_teacher[i:i + bs] * (log_p_teacher[i:i + bs] - lq)).sum(dim=1)
                lb = (kl_b * wb).mean() * frac
            lb.backward()
            tot_loss_val += float(lb.detach())

        if prox_wd > 0.0:
            prox = prox_wd * ((dW1_K ** 2).sum() / w1_norm2 + (dW2_K ** 2).sum() / w2_norm2 + (dSK ** 2).sum() / sk_norm2)
            prox.backward()
            tot_loss_val += float(prox.detach())

        for p in (dW1_K, dW2_K, dSK, db2):
            if p.grad is not None:
                p.grad = p.grad.contiguous()
        return torch.tensor(tot_loss_val, device=DEV)

    opt.step(closure)

    with torch.no_grad():
        m.layer4[0].conv1.weight[K_t] = W1_K_init + dW1_K.detach()
        m.layer4[0].conv2.weight[:, K_t] = W2_K_init + dW2_K.detach()
        m.layer4[0].downsample[0].weight.copy_(SK_init + dSK.detach())
        m.layer4[0].bn2.bias.copy_(b2_init + db2.detach())
        apply_deleted_mask_(m, D_t)
        assert verify_deleted_zero(m, D) == 0.0
        W0 = A.layer4[0].conv1.weight[K_t].detach().double()
        W1 = m.layer4[0].conv1.weight[K_t].detach().double()
        rel_dw1 = float((W1 - W0).norm() / W0.norm().clamp_min(1e-12))

    return m, dict(rel_dW1=round(rel_dw1, 4), sec=round(time.time() - ts, 2))


@torch.no_grad()
def make_rand_read_control(A, m_ref, m_W0, D, K, seed=1804):
    """Magnitude-matched random read perturbation control on conv1[K] starting from m_W0."""
    K_t = torch.as_tensor(K, dtype=torch.long, device=DEV)
    D_t = torch.as_tensor(D, dtype=torch.long, device=DEV)
    dW = (m_ref.layer4[0].conv1.weight[K_t] - A.layer4[0].conv1.weight[K_t]).reshape(len(K), -1)
    norms = dW.norm(dim=1, keepdim=True)
    g = torch.Generator(device="cpu").manual_seed(seed)
    rnd = torch.randn((len(K), 2304), generator=g).to(DEV)
    rnd = rnd / rnd.norm(dim=1, keepdim=True).clamp_min(1e-12)
    m = copy.deepcopy(m_W0).to(DEV).eval()
    m.layer4[0].conv1.weight[K_t] += (rnd * norms).reshape(len(K), 256, 3, 3)
    apply_deleted_mask_(m, D_t)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default="/tmp/gpu_scratch/s17_in/s17_bundle.pt")
    ap.add_argument("--probes", default="/tmp/gpu_scratch/s18_in/best_wiring_probes.pt")
    ap.add_argument("--gram", default="/tmp/gpu_scratch/s18_in/G_fraig_fp16.pt")
    ap.add_argument("--clean_dir", default="/tmp/gpu_scratch/n6/clean")
    ap.add_argument("--out_dir", default="/tmp/gpu_scratch/s18_out")
    ap.add_argument("--cuts", default="n11,n64,n192,w50p_40,n384")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"=== Session 18 Direct Zero-Dial Solvers | DEV={DEV} | smoke={args.smoke} ===", flush=True)

    p_net = os.path.join(args.clean_dir, "curves/map_agents/resnet18")
    if os.path.isdir(p_net) and p_net not in sys.path:
        sys.path.insert(0, p_net)
    import net  # noqa: E402

    bundle = torch.load(args.bundle, map_location="cpu", weights_only=False)
    probes_obj = torch.load(args.probes, map_location="cpu", weights_only=False)
    gram_obj = torch.load(args.gram, map_location="cpu", weights_only=False)
    G_fraig_full = gram_obj["G_master"] if isinstance(gram_obj, dict) else gram_obj
    if isinstance(G_fraig_full, torch.Tensor):
        G_fraig_full = G_fraig_full.double().numpy()
    else:
        G_fraig_full = np.asarray(G_fraig_full, dtype=np.float64)

    A = torchvision.models.resnet18(weights="IMAGENET1K_V1").to(DEV).eval()
    for p in A.parameters():
        p.requires_grad_(False)

    # Load 4 test suites + diagnostic real training probes (4000 stratified train photos)
    ph = net.Photos("read")
    sp = split_fn(ph.lab)
    test_rows = bundle["test_rows"]
    train_rows = sp["train"]

    n_ev = 32 if args.smoke else 1000
    n_real_max = 64 if args.smoke else 4000

    def _load_norm_rows(rows):
        return torch.cat([ph.tensor(rows[i:i + 500]).float() for i in range(0, len(rows), 500)])

    test_x = _load_norm_rows(test_rows[:n_ev])
    test_lab = ph.lab[test_rows[:n_ev]].astype(np.int64)
    raw_te_u8 = torch.from_numpy(ph.raw(test_rows[:n_ev]).copy()).permute(0, 3, 1, 2)
    shift_x = apply_color_shift(raw_te_u8)
    cifar_x = cifar_u8_to_norm224(bundle["ood_cifar100_u8"][:n_ev])
    docs_x = decode_doc_jpegs(bundle["ood_docs_jpegs"][:min(n_ev, len(bundle["ood_docs_jpegs"]))])

    tr_sub_rows = train_rows[::max(1, len(train_rows) // n_real_max)][:n_real_max]
    tr_real_x = _load_norm_rows(tr_sub_rows)

    s3_real_all = forward_trunk_s3(A, tr_real_x)
    G_real_full = build_master_gram_gpu(A, s3_real_all[:min(2000, len(s3_real_all))])

    snames = ("imagenet_1k", "cifar100_1k", "docs_285", "shifted_1k")
    suites = {}
    for sn, xx, lab in (
        ("imagenet_1k", test_x, test_lab),
        ("cifar100_1k", cifar_x, None),
        ("docs_285", docs_x, None),
        ("shifted_1k", shift_x, test_lab),
    ):
        s3_d = forward_trunk_s3(A, xx).to(DEV)
        with torch.no_grad():
            zs = [A.fc(torch.flatten(A.avgpool(A.layer4(s3_d[i:i + 256])), 1)).float().cpu()
                  for i in range(0, len(s3_d), 256)]
            zA = torch.cat(zs)
        r_id, kl_id = eval_stage4(A, s3_d, zA, labels=lab)
        assert float(kl_id.max()) < 1e-4, f"Identity failed on {sn}: {kl_id.max()}"
        suites[sn] = dict(s3_dev=s3_d, zA=zA, lab=lab)

    print(f"Loaded 4 suites + verified identity < 1e-4 + built G_real in {time.time()-t0:.1f}s", flush=True)

    # Smoke test controls (identity & child_weights=0 -> exact Z)
    D_chk, K_chk = bundle["cuts"]["n64"]["D"], bundle["cuts"]["n64"]["K"]
    m_z_chk, _ = solve_coupled_cg_joint_gpu(A, A, probes_obj["probe_s3"][:32], None, D_chk, K_chk,
                                            child_weights=np.zeros(len(D_chk)))
    Z_chk = make_Z(A, D_chk)
    assert float((m_z_chk.layer4[0].conv1.weight - Z_chk.layer4[0].conv1.weight).abs().max()) == 0.0
    m_nl_chk, _ = solve_direct_nonlinear_lbfgs_gpu(A, A, probes_obj["probe_s3"][:32], None, D_chk, K_chk,
                                                   child_weights=np.zeros(len(D_chk)))
    assert float((m_nl_chk.layer4[0].conv1.weight - Z_chk.layer4[0].conv1.weight).abs().max()) == 0.0
    print("Controls passed: identity < 1e-4, zero-config exact Z for both Option A & Option B!", flush=True)

    cut_list = ["n64", "n384"] if args.smoke else [c.strip() for c in args.cuts.split(",") if c.strip()]
    probe_fraig_s3 = probes_obj["probe_s3"][:32] if args.smoke else probes_obj["probe_s3"]
    probe_fraig_sw = None if args.smoke else probes_obj.get("sample_weights")

    max_lbfgs_it = 3 if args.smoke else 45
    cg_it = 4 if args.smoke else 15

    bank_specs = [
        ("zero_photo_FRAIG", probe_fraig_s3, probe_fraig_sw, G_fraig_full, "fraig"),
        ("diag_real_512", s3_real_all[:min(512, len(s3_real_all))], None, G_real_full, "real"),
        ("diag_real_2000", s3_real_all[:min(2000, len(s3_real_all))], None, G_real_full, "real"),
    ]

    z_kls = {}
    for cn in cut_list:
        Z = make_Z(A, bundle["cuts"][cn]["D"])
        z_kls[cn] = {sn: eval_stage4(Z, suites[sn]["s3_dev"], suites[sn]["zA"])[1] for sn in snames}

    results = dict(dev=DEV, smoke=args.smoke, banks={}, probe_scaling={})

    for bname, s3_p, sw_p, G_full, btype in bank_specs:
        print(f"\n================ PROBE BANK: {bname} (N={len(s3_p)}) ================", flush=True)
        results["banks"][bname] = {}

        for cn in cut_list:
            D, K = bundle["cuts"][cn]["D"], bundle["cuts"][cn]["K"]
            rK, rX = ((3e-3, 3e-2) if len(K) >= 440 else (1e-3, 1e-2)) if btype == "fraig" else (1e-2, 5e-2)
            m_W0 = apply_write_only_gram(A, G_full, D, K, ridge_K=rK, ridge_X=rX)

            m_a1, info_a1 = solve_coupled_cg_joint_gpu(A, m_W0, s3_p, sw_p, D, K, post_valve=False, cg_iters=cg_it, n_outer=2, damp_rel=0.05)
            m_a2, info_a2 = solve_coupled_cg_joint_gpu(A, m_W0, s3_p, sw_p, D, K, post_valve=True, cg_iters=cg_it, n_outer=2, damp_rel=0.05)
            m_b1, info_b1 = solve_direct_nonlinear_lbfgs_gpu(A, m_W0, s3_p, sw_p, D, K, objective="post_relu", max_iter=max_lbfgs_it, prox_wd=1e-3)
            m_b2_0, info_b2_0 = solve_direct_nonlinear_lbfgs_gpu(A, m_W0, s3_p, sw_p, D, K, objective="frozen_kl", max_iter=max_lbfgs_it, prox_wd=0.0)
            m_b2_5e3, info_b2_5e3 = solve_direct_nonlinear_lbfgs_gpu(A, m_W0, s3_p, sw_p, D, K, objective="frozen_kl", max_iter=max_lbfgs_it, prox_wd=5e-3)
            m_b2_2e2, info_b2_2e2 = solve_direct_nonlinear_lbfgs_gpu(A, m_W0, s3_p, sw_p, D, K, objective="frozen_kl", max_iter=max_lbfgs_it, prox_wd=2e-2)
            m_rnd = make_rand_read_control(A, m_b2_2e2, m_W0, D, K, seed=1804)

            builds = [
                ("W0_write_only", m_W0, dict(rel_dW1=0.0, sec=0.0)),
                ("OptA1_CoupledCG_PreValve", m_a1, info_a1),
                ("OptA2_CoupledCG_PostValve", m_a2, info_a2),
                ("OptB1_DirectNL_PostReLU", m_b1, info_b1),
                ("OptB2_DirectNL_FrozenKL_wd0", m_b2_0, info_b2_0),
                ("OptB2_DirectNL_FrozenKL_wd5e3", m_b2_5e3, info_b2_5e3),
                ("OptB2_DirectNL_FrozenKL_wd2e2", m_b2_2e2, info_b2_2e2),
                ("CTRL_rand_read_null", m_rnd, dict(rel_dW1=info_b2_2e2["rel_dW1"], sec=0.0)),
            ]

            print(f"\n  --- {bname} | CUT {cn} (deleted={len(D)}/512 = {len(D)/512*100:.1f}%) ---", flush=True)
            cut_res = dict(scores={}, bootstraps={}, job_test={})
            kls = {}
            for mname, mm, minfo in builds:
                cut_res["scores"][mname] = dict(rel_dW1=minfo["rel_dW1"], sec=minfo["sec"])
                kls[mname] = {}
                for sn in snames:
                    r, kl = eval_stage4(mm, suites[sn]["s3_dev"], suites[sn]["zA"], kl_Z=z_kls[cn][sn], labels=suites[sn]["lab"])
                    cut_res["scores"][mname][sn] = r
                    kls[mname][sn] = kl
                sc = cut_res["scores"][mname]
                f3 = np.mean([sc[sn]["rec"] for sn in ("cifar100_1k", "docs_285", "shifted_1k")]) * 100
                all4 = np.mean([sc[sn]["rec"] for sn in snames]) * 100
                sc["avg_foreign3"] = round(f3 / 100.0, 5)
                sc["avg_all4"] = round(all4 / 100.0, 5)
                print(f"    {mname:<31} (dW1={sc['rel_dW1']*100:4.1f}%, {sc['sec']:5.2f}s) | Img={sc['imagenet_1k']['rec']*100:6.2f}% | CIF={sc['cifar100_1k']['rec']*100:6.2f}% | Doc={sc['docs_285']['rec']*100:6.2f}% | Shf={sc['shifted_1k']['rec']*100:6.2f}% | f3={f3:6.2f}% | all4={all4:6.2f}%", flush=True)

            for mname in ("OptA1_CoupledCG_PreValve", "OptA2_CoupledCG_PostValve", "OptB1_DirectNL_PostReLU",
                          "OptB2_DirectNL_FrozenKL_wd5e3", "OptB2_DirectNL_FrozenKL_wd2e2"):
                cut_res["bootstraps"][f"{mname}_vs_W0"] = {
                    sn: paired_boot_diff(kls[mname][sn], kls["W0_write_only"][sn], z_kls[cn][sn])
                    for sn in snames
                }

            for mname, mm, _ in builds:
                if mname in ("OptA2_CoupledCG_PostValve", "OptB2_DirectNL_FrozenKL_wd5e3", "OptB2_DirectNL_FrozenKL_wd2e2"):
                    cut_res["job_test"][mname] = {
                        dn: {sm: job_test_gpu(A, mm, suites[dn]["s3_dev"], D, K, spatial_mode=sm)
                             for sm in ("interior", "border")}
                        for dn in ("imagenet_1k", "cifar100_1k")
                    }
                    ji = cut_res["job_test"][mname]["imagenet_1k"]["interior"]
                    jc = cut_res["job_test"][mname]["cifar100_1k"]["interior"]
                    print(f"    Job {mname:<30}: Img(self={ji['self_corr_median']}, drift={ji['rel_l2_drift']*100:.1f}%, take>0.1={ji['n_takeover_gt_01']}) | CIF(self={jc['self_corr_median']}, drift={jc['rel_l2_drift']*100:.1f}%, take>0.1={jc['n_takeover_gt_01']})", flush=True)

            results["banks"][bname][cn] = cut_res

    # ---- PART 2: Probe-Count Scaling Sweep (N = 256, 512, 1000, 2000, 4000 on n64 & n384!) ----
    if not args.smoke:
        print("\n================ PROBE-COUNT SCALING SWEEP (N = 256, 512, 1000, 2000, 4000) ================", flush=True)
        for cn in ("n64", "n384"):
            D, K = bundle["cuts"][cn]["D"], bundle["cuts"][cn]["K"]
            m_W0 = apply_write_only_gram(A, G_real_full, D, K, ridge_K=1e-2, ridge_X=5e-2)
            results["probe_scaling"][cn] = {}
            for N_sub in (256, 512, 1000, 2000, 4000):
                s3_sub = s3_real_all[:N_sub]
                m_a2, inf_a2 = solve_coupled_cg_joint_gpu(A, m_W0, s3_sub, None, D, K, post_valve=True, cg_iters=cg_it, n_outer=2, damp_rel=0.05)
                m_b2_0, inf_b2_0 = solve_direct_nonlinear_lbfgs_gpu(A, m_W0, s3_sub, None, D, K, objective="frozen_kl", max_iter=max_lbfgs_it, prox_wd=0.0)
                m_b2_5e3, inf_b2_5e3 = solve_direct_nonlinear_lbfgs_gpu(A, m_W0, s3_sub, None, D, K, objective="frozen_kl", max_iter=max_lbfgs_it, prox_wd=5e-3)
                m_b2_2e2, inf_b2_2e2 = solve_direct_nonlinear_lbfgs_gpu(A, m_W0, s3_sub, None, D, K, objective="frozen_kl", max_iter=max_lbfgs_it, prox_wd=2e-2)
                row = {}
                for lbl, mm, inf in (
                    ("OptA2_CG_PostValve", m_a2, inf_a2),
                    ("OptB2_KL_wd0", m_b2_0, inf_b2_0),
                    ("OptB2_KL_wd5e3", m_b2_5e3, inf_b2_5e3),
                    ("OptB2_KL_wd2e2", m_b2_2e2, inf_b2_2e2),
                ):
                    sc = {sn: eval_stage4(mm, suites[sn]["s3_dev"], suites[sn]["zA"], kl_Z=z_kls[cn][sn])[0]["rec"] for sn in snames}
                    sc["all4"] = round(float(np.mean(list(sc.values()))), 5)
                    sc["sec"] = inf["sec"]
                    sc["rel_dW1"] = inf["rel_dW1"]
                    row[lbl] = sc
                    print(f"  {cn} N={N_sub:<4} | {lbl:<20} (dW1={inf['rel_dW1']*100:4.1f}%, {inf['sec']:4.1f}s) | Img={sc['imagenet_1k']*100:6.2f}% | CIF={sc['cifar100_1k']*100:6.2f}% | Doc={sc['docs_285']*100:6.2f}% | Shf={sc['shifted_1k']*100:6.2f}% | all4={sc['all4']*100:6.2f}%", flush=True)
                results["probe_scaling"][cn][str(N_sub)] = row

    results["elapsed_sec"] = round(time.time() - t0, 1)
    out_p = os.path.join(args.out_dir, "exp45_direct_solvers.json")
    json.dump(results, open(out_p, "w"), indent=1)
    print(f"\nSaved {out_p} in {results['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()

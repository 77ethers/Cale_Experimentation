"""Session 18, Step 1 (First-Principles Direct Solvers — Zero Global Cut-Size Dampening!):

Compares BOTH direct zero-dial approaches side-by-side against our old uncoupled Session-18
1-step solver (`Old_S18_Uncoupled_DS1`) across light (n64 12.5%), moderate (w50p_40 50%),
and heavy (n384 75%) cuts x ALL 4 test suites (ImageNet, Foreign CIFAR-100, Mixed Docs,
Color-Shifted):

  - Option A1 (`OptA1_CoupledCG_PreValve`):
      Exact Coupled Credit-Splitting Joint Read+Write Gauss-Newton via matrix-free
      Conjugate Gradient on (J_joint^T J_joint + eps I) u = J_joint^T E_pre.
      ZERO global eta dial (exact natural step = 1.0); surviving twins automatically split
      dead-space credit (sum = 1) -> directly tests killing the n64 double-counting overshoot!

  - Option A2 (`OptA2_CoupledCG_PostValve`):
      Same Exact Coupled Credit-Splitting CG, operating on the POST-ReLU next-valve residual
      E_post = ReLU(h1_teacher) - ReLU(h1_student) (active on h1_teacher > 0 | h1_student > 0),
      so zero capacity is wasted behind shut-off next-layer valves!

  - Option B1 (`OptB1_DirectNL_PostReLU`):
      Direct Exact Nonlinear single-layer solve (L-BFGS strong_wolfe, zero eta dial!) of
      layer4.0 (conv1[K], conv2[:, K], bn2.bias, downsample) minimizing exact post-ReLU
      layer4.0 output MSE on the probes (zero labels, opens closed valves directly!).

  - Option B2 (`OptB2_DirectNL_FrozenKL`):
      Direct Exact Nonlinear single-layer solve (L-BFGS strong_wolfe, zero eta dial!) of
      layer4.0 minimizing exact KL through 100% FROZEN layer4.1 + fc on the probes (zero
      labels, captures BOTH next-valve & exact downstream sensitivity!).

Tested on:
  1. 100% Zero-Photo Frozen-Chip Circuit Probes (`best_wiring_probes.pt`, N=512)
  2. Biased Diagnostic ImageNet-Photo Probes (N=512 & N=1500, NEVER treated as gold standard;
     strictly graded on all 4 suites to expose probe overfitting + measure probe-count scaling!)

Output: research/clean/neurons/out/s18_reading/exp4_direct_coupled_solver.json
"""
import copy
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

CLEAN = "/Users/shonusengupta/Cale_Experimentation/research/clean"
for p in ("neurons/s10", "neurons/s11", "neurons/s12", "neurons/s13", "neurons/s14",
          "neurons/s15", "neurons/s16", "neurons/s17", "neurons/s18_reading", "neurons/wiring",
          "neuron/coarse", "distill"):
    full = os.path.join(CLEAN, p)
    if full not in sys.path:
        sys.path.insert(0, full)

import s4_common as S4  # noqa: E402
import cut_config as CC  # noqa: E402
from wiring_io import load_best_wiring_probes  # noqa: E402
from exp1_pure_weight_spatial_3x3 import FastExactStage4Evaluator  # noqa: E402
from exp2_coadapted_read_write import precompute_probe_cache  # noqa: E402
from exp3_full_matrix_and_stacking import build_psd_deadspace_model  # noqa: E402
from exp3b_fast_barb_autopsy import job_test_from_s3  # noqa: E402
from train_s17_cluster import apply_deleted_mask_, make_Z, verify_deleted_zero  # noqa: E402

# CRITICAL: legacy modules disable grad at import time! Re-enable explicitly AFTER all imports!
torch.set_grad_enabled(True)

S17_OUT = os.path.join(CLEAN, "neurons/out/s17")
OUT_DIR = os.path.join(CLEAN, "neurons/out/s18_reading")
os.makedirs(OUT_DIR, exist_ok=True)


@torch.no_grad()
def solve_coupled_cg_joint(
    A, m_W0, s3_probe, sample_weights, cfg: CC.CutConfig,
    post_valve=False, cg_iters=10, n_outer=2, damp_rel=0.05,
):
    """Option A: Exact Coupled Credit-Splitting Joint Read+Write Gauss-Newton via matrix-free CG.

    Solves the FULL coupled linear system across ALL surviving reads + writes + shortcut:
        (J_joint^T J_joint + damp * diag_scale) u = J_joint^T E
    where u = (dW1_K, dW2_K, dSKIP_w, d_bn2_b) and exact natural step = 1.0 (ZERO global eta dial!).
    Because J_joint couples ALL nK readers + writers + shortcut simultaneously, overlapping
    surviving twins automatically split credit (sum = 1) with zero double-counting!
    """
    D, K = cfg.D, cfg.K
    if len(D) == 0 or float(np.max(np.abs(cfg.child_weights))) == 0.0:
        return make_Z(A, D), dict(rel_dW1=0.0, sec=0.0)

    ts = time.time()
    K_t = torch.as_tensor(K, dtype=torch.long)
    D_t = torch.as_tensor(D, dtype=torch.long)
    cw = torch.as_tensor(cfg.child_weights, dtype=torch.float32)

    N = len(s3_probe)
    sw = torch.ones(N, dtype=torch.float32) if sample_weights is None else sample_weights.float().cpu()
    sw = sw / sw.mean().clamp_min(1e-12)
    w_4d = sw.view(N, 1, 1, 1)
    inv_norm = 1.0 / float(sw.sum() * 49.0)

    bA = A.layer4[0]
    s2, _ = S4.TB._bn_affine(bA.bn2)
    s2_4d = s2.float().view(1, 512, 1, 1)
    g1, _ = S4.TB._bn_affine(bA.bn1)
    g1_K = g1[K_t].float().view(1, len(K), 1, 1)
    s_ds, _ = S4.TB._bn_affine(bA.downsample[1])
    s_ds_4d = s_ds.float().view(1, 512, 1, 1)

    # Precompute teacher target y_teacher_pre (post-bn2 + skip) & h1_teacher_open ONCE
    s3_f = s3_probe.float()
    aA_all = F.relu(bA.bn1(bA.conv1(s3_f)))
    # Support arbitrary CutConfig child_weights cleanly!
    aA_target = aA_all.clone()
    aA_target[:, D_t] = aA_target[:, D_t] * cw.view(1, len(D), 1, 1)
    y_teacher_pre = bA.bn2(bA.conv2(aA_target)) + bA.downsample(s3_f)
    h1_teacher = F.relu(y_teacher_pre)
    h1_teacher_open = (y_teacher_pre > 0)

    # Precompute unfolded 3x3 patches of s3 for fast adjoint conv1 matmul
    P_s3 = F.unfold(s3_f, kernel_size=3, stride=2, padding=1).permute(0, 2, 1).reshape(-1, 2304)  # (N*49, 2304)
    s3_ds = s3_f[:, :, ::2, ::2]  # (N, 256, 7, 7)

    m = copy.deepcopy(m_W0).eval()

    for outer in range(n_outer):
        bM = m.layer4[0]
        zK_cur = bM.bn1(bM.conv1(s3_f))[:, K_t]
        aK_cur = F.relu(zK_cur)
        phi_K = (zK_cur > 0).float()  # exact local ReLU derivative
        W2_K_cur = bM.conv2.weight[:, K_t].detach().float()  # (512, nK, 3, 3)

        # Current student pre-ReLU output (post-bn2 + skip)
        a_full_cur = torch.zeros_like(aA_all)
        a_full_cur[:, K_t] = aK_cur
        y_cur_pre = bM.bn2(bM.conv2(a_full_cur)) + bM.downsample(s3_f)

        if post_valve:
            h1_cur = F.relu(y_cur_pre)
            mask_h1 = (h1_teacher_open | (y_cur_pre > 0)).float()
            E = (h1_teacher - h1_cur) * mask_h1
        else:
            mask_h1 = None
            E = y_teacher_pre - y_cur_pre

        # Unfolded aK_cur for fast write adjoint
        U_aK = F.unfold(aK_cur, kernel_size=3, padding=1).permute(0, 2, 1).reshape(-1, len(K) * 9)  # (N*49, nK*9)
        X_ds_flat = s3_ds.permute(0, 2, 3, 1).reshape(-1, 256)

        # Forward linearized operator J(u) -> (N, 512, 7, 7)
        def J_fwd(u):
            dW1, dW2, dSK, db = u
            # Read path: s2 * conv2(W2_K_cur, g1_K * phi_K * conv1(dW1, s3))
            dz1 = F.conv2d(s3_f, dW1, stride=2, padding=1)
            da1 = dz1 * (g1_K * phi_K)
            dy_read = F.conv2d(da1, W2_K_cur, padding=1) * s2_4d
            # Write path: s2 * conv2(dW2, aK_cur) + s_ds * conv1x1(dSK, s3_ds) + db
            dy_write = F.conv2d(aK_cur, dW2, padding=1) * s2_4d
            dy_skip = F.conv2d(s3_ds, dSK) * s_ds_4d
            dy = dy_read + dy_write + dy_skip + db.view(1, 512, 1, 1)
            if mask_h1 is not None:
                dy = dy * mask_h1
            return dy

        # Adjoint operator J^T(R) -> (dW1, dW2, dSK, db)
        def J_adj(R):
            Rw = R * w_4d
            if mask_h1 is not None:
                Rw = Rw * mask_h1
            Rw_s2 = Rw * s2_4d

            # 1) Read adjoint
            u_K = F.conv_transpose2d(Rw_s2, W2_K_cur, padding=1) * (g1_K * phi_K)  # (N, nK, 7, 7)
            sig_K = u_K.permute(1, 0, 2, 3).reshape(len(K), -1)  # (nK, N*49)
            gW1 = ((sig_K @ P_s3) * inv_norm).reshape(len(K), 256, 3, 3)

            # 2) Write adjoint
            R_s2_flat = Rw_s2.permute(1, 0, 2, 3).reshape(512, -1)  # (512, N*49)
            gW2 = ((R_s2_flat @ U_aK) * inv_norm).reshape(512, len(K), 3, 3)

            # 3) Skip adjoint
            R_ds_flat = (Rw * s_ds_4d).permute(1, 0, 2, 3).reshape(512, -1)
            gSK = ((R_ds_flat @ X_ds_flat) * inv_norm).reshape(512, 256, 1, 1)

            # 4) Bias adjoint
            gb = Rw.sum(dim=(0, 2, 3)) * inv_norm
            return (gW1, gW2, gSK, gb)

        # Estimate natural scale of J^T J per parameter block via 1 Hutchinson probe for scale-free damping
        rhs = J_adj(E)
        # Scale-matched Tikhonov cushion per block (strictly finite-sample conditioning, NOT a step dial!)
        # Estimate average curvature per block using rhs itself: <u, J^T J u> / ||u||^2
        def dot_u(a, b):
            return sum(float((x * y).sum()) for x, y in zip(a, b))

        Jr = J_fwd(rhs)
        # Per-block Rayleigh curvature estimate
        J_blocks = []
        zeros_u = tuple(torch.zeros_like(t) for t in rhs)
        lam_blocks = []
        for idx in range(4):
            u_i = list(zeros_u)
            u_i[idx] = rhs[idx]
            n2 = float((rhs[idx] ** 2).sum())
            if n2 > 1e-18:
                Ji = J_fwd(tuple(u_i))
                ray = float(((Ji ** 2) * w_4d).sum()) * inv_norm / n2
            else:
                ray = 1.0
            lam_blocks.append(damp_rel * max(ray, 1e-6))

        def A_mv(u):
            Ju = J_fwd(u)
            JtJu = J_adj(Ju)
            return tuple(jtj + lb * x for jtj, lb, x in zip(JtJu, lam_blocks, u))

        # Matrix-free Conjugate Gradient solving (J^T J + lam) u = J^T E!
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

        # Exact natural Gauss-Newton step = 1.0 (with simple backtracking ONLY if nonlinear loss didn't drop!)
        dW1, dW2, dSK, db = u
        loss_before = float(((E ** 2) * w_4d).sum()) * inv_norm
        step_scale = 1.0
        for _bt in range(4):
            m_try = copy.deepcopy(m).eval()
            m_try.layer4[0].conv1.weight[K_t] += step_scale * dW1
            m_try.layer4[0].conv2.weight[:, K_t] += step_scale * dW2
            m_try.layer4[0].downsample[0].weight += step_scale * dSK
            m_try.layer4[0].bn2.bias += step_scale * db
            apply_deleted_mask_(m_try, D_t)

            bT = m_try.layer4[0]
            a_try = F.relu(bT.bn1(bT.conv1(s3_f)))
            a_try[:, D_t] = 0.0
            y_try = bT.bn2(bT.conv2(a_try)) + bT.downsample(s3_f)
            E_try = (h1_teacher - F.relu(y_try)) if post_valve else (y_teacher_pre - y_try)
            loss_after = float(((E_try ** 2) * w_4d).sum()) * inv_norm
            if loss_after < loss_before:
                m = m_try
                break
            step_scale *= 0.5

    assert verify_deleted_zero(m, D) == 0.0
    W0 = A.layer4[0].conv1.weight[K_t].detach().double()
    W1 = m.layer4[0].conv1.weight[K_t].detach().double()
    rel_dw1 = float((W1 - W0).norm() / W0.norm().clamp_min(1e-12))
    return m, dict(rel_dW1=round(rel_dw1, 4), sec=round(time.time() - ts, 2))


def solve_direct_nonlinear_lbfgs(
    A, m_W0, s3_probe, sample_weights, cfg: CC.CutConfig,
    objective="frozen_kl", max_iter=20, prox_wd=1e-3,
):
    """Option B: Direct Exact Nonlinear Single-Layer Solve on the Probes (L-BFGS strong_wolfe).

    Optimizes ONLY layer4.0 editable surviving weights (conv1[K], conv2[:, K], bn2.bias,
    downsample.0.weight) jointly on s3_probe — ZERO labels, ZERO cut-size dials, ZERO
    linearization error, and 100% FROZEN layer4.1 + fc!
    """
    torch.set_grad_enabled(True)
    D, K = cfg.D, cfg.K
    if len(D) == 0 or float(np.max(np.abs(cfg.child_weights))) == 0.0:
        return make_Z(A, D), dict(rel_dW1=0.0, sec=0.0)

    ts = time.time()
    K_t = torch.as_tensor(K, dtype=torch.long)
    D_t = torch.as_tensor(D, dtype=torch.long)
    cw = torch.as_tensor(cfg.child_weights, dtype=torch.float32)

    s3_f = s3_probe.float().detach()
    N = len(s3_f)
    sw = torch.ones(N, dtype=torch.float32) if sample_weights is None else sample_weights.float().cpu()
    sw = sw / sw.mean().clamp_min(1e-12)
    w_4d = sw.view(N, 1, 1, 1)

    with torch.no_grad():
        bA = A.layer4[0]
        aA_all = F.relu(bA.bn1(bA.conv1(s3_f)))
        aA_target = aA_all.clone()
        aA_target[:, D_t] = aA_target[:, D_t] * cw.view(1, len(D), 1, 1)
        h1_teacher = F.relu(bA.bn2(bA.conv2(aA_target)) + bA.downsample(s3_f))
        if objective == "frozen_kl":
            h2_t = A.layer4[1](h1_teacher)
            z_teacher = A.fc(torch.flatten(A.avgpool(h2_t), 1))
            log_p_teacher = F.log_softmax(z_teacher, dim=1)
            p_teacher = log_p_teacher.exp()

    m = copy.deepcopy(m_W0).eval()
    for p in m.parameters():
        p.requires_grad_(False)

    # Parameterize ONLY the exact surviving slices cleanly (no grad leakage into D!)
    W1_K_init = m.layer4[0].conv1.weight[K_t].detach().clone()
    W2_K_init = m.layer4[0].conv2.weight[:, K_t].detach().clone()
    SK_init = m.layer4[0].downsample[0].weight.detach().clone()
    b2_init = m.layer4[0].bn2.bias.detach().clone()

    dW1_K = torch.zeros_like(W1_K_init, requires_grad=True)
    dW2_K = torch.zeros_like(W2_K_init, requires_grad=True)
    dSK = torch.zeros_like(SK_init, requires_grad=True)
    db2 = torch.zeros_like(b2_init, requires_grad=True)

    bM = m.layer4[0]
    g1, b1_eff = S4.TB._bn_affine(bM.bn1)
    g1_K = g1[K_t].detach().float().view(1, len(K), 1, 1)
    b1_K = b1_eff[K_t].detach().float().view(1, len(K), 1, 1)
    g2, b2_base_eff = S4.TB._bn_affine(bM.bn2)
    g2_4d = g2.detach().float().view(1, 512, 1, 1)
    # b2_eff = bn2.bias - g2 * running_mean, so adding db2 shifts output directly by +db2!
    b2_base_4d = b2_base_eff.detach().float().view(1, 512, 1, 1)
    g_ds, b_ds_eff = S4.TB._bn_affine(bM.downsample[1])
    g_ds_4d = g_ds.detach().float().view(1, 512, 1, 1)
    b_ds_4d = b_ds_eff.detach().float().view(1, 512, 1, 1)
    s3_ds = s3_f[:, :, ::2, ::2]

    # Pre-scale proximal penalty by parameter counts so weight decay is naturally balanced
    n_p1 = float(dW1_K.numel())
    n_p2 = float(dW2_K.numel())
    n_psk = float(dSK.numel())

    opt = torch.optim.LBFGS(
        [dW1_K, dW2_K, dSK, db2],
        lr=1.0, max_iter=max_iter, history_size=15, line_search_fn="strong_wolfe",
    )

    def closure():
        opt.zero_grad()
        W1_cur = W1_K_init + dW1_K
        W2_cur = W2_K_init + dW2_K
        SK_cur = SK_init + dSK

        aK = F.relu(F.conv2d(s3_f, W1_cur, stride=2, padding=1) * g1_K + b1_K)
        y_conv = F.conv2d(aK, W2_cur, padding=1) * g2_4d + (b2_base_4d + db2.view(1, 512, 1, 1))
        y_skip = F.conv2d(s3_ds, SK_cur) * g_ds_4d + b_ds_4d
        h1 = F.relu(y_conv + y_skip)

        if objective == "post_relu":
            loss = (((h1 - h1_teacher) ** 2) * w_4d).mean()
        elif objective == "frozen_kl":
            h2 = m.layer4[1](h1)
            z = m.fc(torch.flatten(m.avgpool(h2), 1))
            log_q = F.log_softmax(z, dim=1)
            kl_per = (p_teacher * (log_p_teacher - log_q)).sum(dim=1)
            loss = (kl_per * sw).mean()
        else:
            raise ValueError(objective)

        if prox_wd > 0.0:
            # Relative proximal anchor around m_W0 (guards finite-probe overfitting without cut-size dials)
            prox = (
                (dW1_K ** 2).sum() / (W1_K_init ** 2).sum().clamp_min(1e-6)
                + (dW2_K ** 2).sum() / (W2_K_init ** 2).sum().clamp_min(1e-6)
                + (dSK ** 2).sum() / (SK_init ** 2).sum().clamp_min(1e-6)
            )
            loss = loss + prox_wd * prox

        loss.backward()
        for p in (dW1_K, dW2_K, dSK, db2):
            if p.grad is not None:
                p.grad = p.grad.contiguous()
        return loss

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


def main():
    t0 = time.time()
    torch.set_grad_enabled(True)
    print("=== Session 18, Step 1: First-Principles Direct Zero-Dial Solvers (Option A vs Option B) ===", flush=True)

    A = S4.load_A().eval()
    bundle = torch.load(os.path.join(S17_OUT, "s17_bundle.pt"), map_location="cpu", weights_only=False)
    props = torch.load(os.path.join(CLEAN, "neurons/out/s15/cache_prop.pt"), map_location="cpu", weights_only=False)
    G_real_full = CC.build_master_gram(props["real"]["a40"], props["real"]["s3"])

    fraig_probes = load_best_wiring_probes()
    G_fraig_obj = torch.load(os.path.join(CLEAN, "neurons/out/wiring/best_wiring_master_gram.pt"),
                             map_location="cpu", weights_only=False)
    G_fraig_full = G_fraig_obj["G_master"] if isinstance(G_fraig_obj, dict) else G_fraig_obj
    if isinstance(G_fraig_full, torch.Tensor):
        G_fraig_full = G_fraig_full.double().numpy()

    suites = torch.load(os.path.join(OUT_DIR, "suites_4_cache.pt"), map_location="cpu", weights_only=False)
    snames = ("imagenet_1k", "cifar100_1k", "docs_285", "shifted_1k")
    evs = {sn: FastExactStage4Evaluator(A, suites[sn], dev="cpu") for sn in snames}

    cuts = ("n64", "w50p_40", "n384")
    cfgs = {cn: CC.CutConfig(D=bundle["cuts"][cn]["D"], K=bundle["cuts"][cn]["K"], name=cn) for cn in cuts}
    z_test = {}
    for cn in cuts:
        Z = make_Z(A, cfgs[cn].D)
        z_test[cn] = {sn: evs[sn].eval_model(Z, K=cfgs[cn].K)[1] for sn in snames}

    # Precompute probe caches for old S18 comparison
    pc_fraig = precompute_probe_cache(A, fraig_probes["probe_s3"], G_fraig_full,
                                      sample_weights=fraig_probes.get("sample_weights"))
    pc_real512 = precompute_probe_cache(A, props["real"]["s3"][:512], G_real_full)

    # ---- PART 1: Side-by-Side Option A vs Option B on Zero-Photo Circuit Probes (N=512) & Diagnostic Real Probes (N=512 & N=1500) ----
    results = dict(banks={}, probe_scaling={})

    bank_specs = [
        ("zero_photo_FRAIG_512", fraig_probes["probe_s3"], fraig_probes.get("sample_weights"), G_fraig_full, pc_fraig, "fraig"),
        ("diag_real_512", props["real"]["s3"][:512], None, G_real_full, pc_real512, "real"),
        ("diag_real_1500", props["real"]["s3"][:1500], None, G_real_full, None, "real"),
    ]

    for bname, s3_p, sw_p, G_full, pc_old, btype in bank_specs:
        print(f"\n================ PROBE BANK: {bname} (N={len(s3_p)}) ================", flush=True)
        results["banks"][bname] = {}

        for cn in cuts:
            cfg = cfgs[cn]
            rK, rX = ((3e-3, 3e-2) if len(cfg.K) >= 440 else (1e-3, 1e-2)) if btype == "fraig" else (1e-2, 5e-2)
            m_W0, _ = CC.apply_cut_config(A, G_full, cfg, ridge_K=rK, has_X=True, ridge_X=rX)

            builds = [("W0_write_only", m_W0, dict(rel_dW1=0.0, sec=0.0))]

            # Old Session 18 uncoupled damped 1-step (for direct comparison on N=512!)
            if pc_old is not None:
                m_old, info_old = build_psd_deadspace_model(
                    A, pc_old, cfg, ridge_K_init=rK, ridge_X_init=rX, m_W0_pre=m_W0,
                    n_rounds=1, eta=0.60, lam_s3=0.80, gate_mode="hard", lam_extra=1.00,
                )
                builds.append(("Old_S18_Uncoupled_DS1", m_old, info_old))

            # Option A1: Exact Coupled Credit-Split Joint CG (Pre-Valve, zero eta dial!)
            m_a1, info_a1 = solve_coupled_cg_joint(
                A, m_W0, s3_p, sw_p, cfg, post_valve=False, cg_iters=10, n_outer=2, damp_rel=0.05
            )
            builds.append(("OptA1_CoupledCG_PreValve", m_a1, info_a1))

            # Option A2: Exact Coupled Credit-Split Joint CG (Post-Valve ReLU, zero eta dial!)
            m_a2, info_a2 = solve_coupled_cg_joint(
                A, m_W0, s3_p, sw_p, cfg, post_valve=True, cg_iters=10, n_outer=2, damp_rel=0.05
            )
            builds.append(("OptA2_CoupledCG_PostValve", m_a2, info_a2))

            # Option B1: Direct Exact Nonlinear L-BFGS on Post-ReLU layer4.0 output (zero labels, zero eta!)
            m_b1, info_b1 = solve_direct_nonlinear_lbfgs(
                A, m_W0, s3_p, sw_p, cfg, objective="post_relu", max_iter=20, prox_wd=1e-3
            )
            builds.append(("OptB1_DirectNL_PostReLU", m_b1, info_b1))

            # Option B2a & B2b: Direct Exact Nonlinear L-BFGS on FROZEN layer4.1 + fc KL (zero labels, zero eta!)
            m_b2a, info_b2a = solve_direct_nonlinear_lbfgs(
                A, m_W0, s3_p, sw_p, cfg, objective="frozen_kl", max_iter=20, prox_wd=5e-3
            )
            builds.append(("OptB2a_DirectNL_FrozenKL_wd5e3", m_b2a, info_b2a))

            m_b2b, info_b2b = solve_direct_nonlinear_lbfgs(
                A, m_W0, s3_p, sw_p, cfg, objective="frozen_kl", max_iter=20, prox_wd=2e-2
            )
            builds.append(("OptB2b_DirectNL_FrozenKL_wd2e2", m_b2b, info_b2b))

            print(f"\n  --- {bname} | CUT {cn} (deleted={len(cfg.D)}/512 = {len(cfg.D)/512*100:.1f}%) ---", flush=True)
            cut_res = dict(scores={}, bootstraps={}, job_test={})
            kls = {}
            for mname, mm, minfo in builds:
                cut_res["scores"][mname] = dict(rel_dW1=minfo["rel_dW1"], sec=minfo["sec"])
                kls[mname] = {}
                for sn in snames:
                    r, kl = evs[sn].eval_model(mm, kl_Z=z_test[cn][sn], K=cfg.K)
                    cut_res["scores"][mname][sn] = dict(rec=round(r["rec_all"], 5), kl=round(r["kl"], 6), top1=round(r["top1"], 4))
                    kls[mname][sn] = kl
                sc = cut_res["scores"][mname]
                f3 = np.mean([sc[sn]["rec"] for sn in ("cifar100_1k", "docs_285", "shifted_1k")]) * 100
                all4 = np.mean([sc[sn]["rec"] for sn in snames]) * 100
                sc["avg_foreign3"] = round(f3 / 100.0, 5)
                sc["avg_all4"] = round(all4 / 100.0, 5)
                print(f"    {mname:<31} (dW1={sc['rel_dW1']*100:4.1f}%, {sc['sec']:5.1f}s) | Img={sc['imagenet_1k']['rec']*100:6.2f}% | CIF={sc['cifar100_1k']['rec']*100:6.2f}% | Doc={sc['docs_285']['rec']*100:6.2f}% | Shf={sc['shifted_1k']['rec']*100:6.2f}% | f3={f3:6.2f}% | all4={all4:6.2f}%", flush=True)

            # Paired 95% CIs vs W0_write_only + job fidelity for OptA2 & OptB2b
            for mname in ("OptA1_CoupledCG_PreValve", "OptA2_CoupledCG_PostValve", "OptB1_DirectNL_PostReLU",
                          "OptB2a_DirectNL_FrozenKL_wd5e3", "OptB2b_DirectNL_FrozenKL_wd2e2"):
                cut_res["bootstraps"][f"{mname}_vs_W0"] = {
                    sn: S4.paired_boot_diff(kls[mname][sn], kls["W0_write_only"][sn], z_test[cn][sn])
                    for sn in snames
                }
                if pc_old is not None:
                    cut_res["bootstraps"][f"{mname}_vs_OldS18"] = {
                        sn: S4.paired_boot_diff(kls[mname][sn], kls["Old_S18_Uncoupled_DS1"][sn], z_test[cn][sn])
                        for sn in snames
                    }

            for mname, mm, _ in builds:
                if mname in ("OptA2_CoupledCG_PostValve", "OptB2b_DirectNL_FrozenKL_wd2e2"):
                    cut_res["job_test"][mname] = {
                        dn: {
                            sm: job_test_from_s3(A, mm, suites[dn]["s3"], cfg.D, cfg.K, spatial_mode=sm)
                            for sm in ("interior", "border")
                        }
                        for dn in ("imagenet_1k", "cifar100_1k")
                    }
                    ji = cut_res["job_test"][mname]["imagenet_1k"]["interior"]
                    jc = cut_res["job_test"][mname]["cifar100_1k"]["interior"]
                    print(f"    Job {mname:<30}: Img(self={ji['self_corr_median']}, drift={ji['rel_l2_drift']*100:.1f}%, take>0.1={ji['n_takeover_gt_01']}) | CIF(self={jc['self_corr_median']}, drift={jc['rel_l2_drift']*100:.1f}%, take>0.1={jc['n_takeover_gt_01']})", flush=True)

            results["banks"][bname][cn] = cut_res

    # ---- PART 2: Probe-Count Scaling Diagnostic (N = 256, 512, 1000, 2000 on n64 & n384!) ----
    print("\n================ PROBE-COUNT SCALING CHECK (N = 256, 512, 1000, 2000) ================", flush=True)
    for cn in ("n64", "n384"):
        cfg = cfgs[cn]
        m_W0, _ = CC.apply_cut_config(A, G_real_full, cfg, ridge_K=1e-2, has_X=True, ridge_X=5e-2)
        results["probe_scaling"][cn] = {}
        for N_sub in (256, 512, 1000, 2000):
            s3_sub = props["real"]["s3"][:N_sub]
            m_a2, inf_a2 = solve_coupled_cg_joint(A, m_W0, s3_sub, None, cfg, post_valve=True, cg_iters=10, n_outer=2, damp_rel=0.05)
            m_b2, inf_b2 = solve_direct_nonlinear_lbfgs(A, m_W0, s3_sub, None, cfg, objective="frozen_kl", max_iter=20, prox_wd=2e-2)
            row = {}
            for lbl, mm, inf in (("OptA2_CG_PostValve", m_a2, inf_a2), ("OptB2b_DirectNL_KL", m_b2, inf_b2)):
                sc = {sn: round(evs[sn].eval_model(mm, kl_Z=z_test[cn][sn], K=cfg.K)[0]["rec_all"], 5) for sn in snames}
                sc["all4"] = round(float(np.mean(list(sc.values()))), 5)
                sc["sec"] = inf["sec"]
                row[lbl] = sc
                print(f"  {cn} N={N_sub:<4} | {lbl:<20} ({inf['sec']:5.1f}s) | Img={sc['imagenet_1k']*100:6.2f}% | CIF={sc['cifar100_1k']*100:6.2f}% | Doc={sc['docs_285']*100:6.2f}% | Shf={sc['shifted_1k']*100:6.2f}% | all4={sc['all4']*100:6.2f}%", flush=True)
            results["probe_scaling"][cn][str(N_sub)] = row

    results["elapsed_sec"] = round(time.time() - t0, 1)
    out_p = os.path.join(OUT_DIR, "exp4_direct_coupled_solver.json")
    json.dump(results, open(out_p, "w"), indent=1)
    print(f"\nSaved {out_p} in {results['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()

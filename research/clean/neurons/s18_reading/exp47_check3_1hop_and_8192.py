"""Milestone-1 Closeout — Check 3 (Self-Contained GPU/Mac Runner):
Tests the two simplest zero-photo physical hypotheses for the last ~2-point gap:
  1. 1-Hop Downstream Head-Free Post-Valve Matching (`OptB1_PostL41`):
     Matches right after `layer4[1]`'s final ReLU valve (25,088 dense spatial targets/probe,
     ZERO avgpool, ZERO fc classifier head, ZERO real photos, ZERO labels!) under two
     strictly-separated editable-wire scopes:
       - `OptB1_PostL41_l40only`: edits ONLY `layer4.0` (exact same wires as `OptB1_PostL40` & `graft_W_plus_R`!)
       - `OptB1_PostL41_plusL41`: edits `layer4.0 + layer4.1` (zero fc, zero labels, zero photos!)
  2. Zero-Photo Probe-Count Scaling (`N = 4,096 -> 8,192`):
     Stacks a second independent seed of 4,096 frozen-chip zero-photo probes (seed=7701/7801)
     onto our canonical Phase-5 4,096 bank (`V4_Unified_Frozen_x0_s1`) to test whether the
     N=512->4096 climb keeps improving or plateaus at N=8,192!

Grades ALL 5 main cuts (n11, n64, n192, w50p_40, n384) x ALL 4 test suites (ImageNet 1k,
CIFAR-100 1k, Docs 285, Color-Shifted 1k) with paired bootstrap 95% CIs vs. `OptB1_PostL40_N4096`
and interior-vs-border kept-neuron job faithfulness, and saves clean checkpoints for Check 1/2.
"""
import argparse
import copy
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
import torchvision

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s18_direct_cluster as dc  # noqa: E402

torch.set_grad_enabled(True)


def load_phase5_bank(shard_dirs, smoke=False):
    """Load a 4,096-probe Phase-5 zero-photo bank (shards 00..15) with exact V4 weights."""
    s3_l, sw_l, band_l = [], [], []
    n_shards = 2 if smoke else 16
    for i in range(n_shards):
        fname = f"probes_shard_{i:02d}.pt"
        found = None
        for d in shard_dirs:
            p = os.path.join(d, fname)
            if os.path.exists(p):
                found = p
                break
        if found is None:
            raise FileNotFoundError(f"Missing {fname} in {shard_dirs}")
        sh = torch.load(found, map_location="cpu", weights_only=False)
        take = 16 if smoke else len(sh["probe_s3"])
        s3_l.append(sh["probe_s3"][:take])
        sw = sh["sample_weights"][:take].float().clone()
        bd = sh["probe_band"][:take]
        sw[bd == 7] = 1.35
        sw_l.append(sw)
        band_l.append(bd)
    return torch.cat(s3_l, dim=0), torch.cat(sw_l, dim=0), torch.cat(band_l, dim=0)


@torch.no_grad()
def build_weighted_master_gram_gpu(A, s3_cpu, sw_cpu, bs=256):
    bA = A.layer4[0]
    dim_all = 512 * 9 + 256 + 1
    G = torch.zeros((dim_all, dim_all), dtype=torch.float64, device=dc.DEV)
    w_tot = 0.0
    for i in range(0, len(s3_cpu), bs):
        xb = s3_cpu[i:i + bs].to(dc.DEV).float()
        wb = sw_cpu[i:i + bs].to(dc.DEV).float()
        ab = F.relu(bA.bn1(bA.conv1(xb)))
        unf = F.unfold(ab, kernel_size=3, padding=1).permute(0, 2, 1).reshape(-1, 512 * 9)
        xd = xb[:, :, ::2, ::2].permute(0, 2, 3, 1).reshape(-1, 256)
        ones = torch.ones((unf.shape[0], 1), dtype=unf.dtype, device=dc.DEV)
        Phi = torch.cat([unf, xd, ones], dim=1)
        w_cells = wb.repeat_interleave(49)
        w_tot += float(w_cells.sum())
        Phi_w = Phi * w_cells.sqrt().unsqueeze(1)
        G += (Phi_w.T @ Phi_w).double()
    G = (G / max(w_tot, 1e-12)).cpu().numpy()
    return 0.5 * (G + G.T)


def solve_post_l41_lbfgs_gpu(
    A, m_init, s3_cpu, sample_weights, D, K,
    unlock_l41=False, max_iter=60, bs=512, child_weights=None,
):
    """Head-free 1-hop downstream post-valve L-BFGS solver matching teacher `layer4[1](layer4[0](s3))`.

    ZERO real photos, ZERO labels, ZERO avgpool, ZERO fc head, ZERO global dampening dials!
    - unlock_l41=False: edits strictly `layer4.0` (conv1[K], conv2[:, K], downsample[0], bn2.bias).
    - unlock_l41=True:  edits `layer4.0` + `layer4.1` (conv1, conv2, bn1.bias, bn2.bias; BN running stats frozen).
    """
    torch.set_grad_enabled(True)
    if len(D) == 0:
        return copy.deepcopy(A).to(dc.DEV).eval(), dict(rel_dW1=0.0, rel_dL41=0.0, sec=0.0)
    cw_np = np.ones(len(D), dtype=np.float32) if child_weights is None else np.asarray(child_weights, dtype=np.float32)
    if float(np.max(np.abs(cw_np))) == 0.0:
        return dc.make_Z(A, D), dict(rel_dW1=0.0, rel_dL41=0.0, sec=0.0)

    ts = time.time()
    K_t = torch.as_tensor(K, dtype=torch.long, device=dc.DEV)
    D_t = torch.as_tensor(D, dtype=torch.long, device=dc.DEV)
    cw_t = torch.as_tensor(cw_np, dtype=torch.float32, device=dc.DEV).view(1, len(D), 1, 1)

    N = len(s3_cpu)
    sw = torch.ones(N, dtype=torch.float32) if sample_weights is None else sample_weights.float().cpu()
    sw = sw / sw.mean().clamp_min(1e-12)
    sw_dev = sw.to(dc.DEV)

    # Keep s3 on GPU if enough VRAM (>=16 GB), else stream from pinned CPU cleanly!
    keep_gpu = (dc.DEV == "cuda") and (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3) >= 15.0)
    s3_store = s3_cpu.to(dc.DEV).float().detach() if keep_gpu else s3_cpu.float().detach()

    with torch.no_grad():
        bA0, bA1 = A.layer4[0], A.layer4[1]
        h2_t_l = []
        for i in range(0, N, bs):
            xb = s3_store[i:i + bs].to(dc.DEV, non_blocking=True)
            aa = F.relu(bA0.bn1(bA0.conv1(xb)))
            aa[:, D_t] = aa[:, D_t] * cw_t
            h1t = F.relu(bA0.bn2(bA0.conv2(aa)) + bA0.downsample(xb))
            h2t = bA1(h1t)
            h2_t_l.append(h2t if keep_gpu else h2t.cpu())
        h2_teacher = torch.cat(h2_t_l, dim=0)

    m = copy.deepcopy(m_init).to(dc.DEV).eval()
    for p in m.parameters():
        p.requires_grad_(False)

    bM0, bM1 = m.layer4[0], m.layer4[1]
    W1_K_init = bM0.conv1.weight[K_t].detach().clone()
    W2_K_init = bM0.conv2.weight[:, K_t].detach().clone()
    SK_init = bM0.downsample[0].weight.detach().clone()
    b2_init = bM0.bn2.bias.detach().clone()

    dW1_K = torch.zeros_like(W1_K_init, requires_grad=True)
    dW2_K = torch.zeros_like(W2_K_init, requires_grad=True)
    dSK = torch.zeros_like(SK_init, requires_grad=True)
    db2 = torch.zeros_like(b2_init, requires_grad=True)
    opt_params = [dW1_K, dW2_K, dSK, db2]

    g1, b1_eff = dc.bn_affine(bM0.bn1)
    g1_K = g1[K_t].detach().float().view(1, len(K), 1, 1)
    b1_K = b1_eff[K_t].detach().float().view(1, len(K), 1, 1)
    g2, b2_base_eff = dc.bn_affine(bM0.bn2)
    g2_4d = g2.detach().float().view(1, 512, 1, 1)
    b2_base_4d = b2_base_eff.detach().float().view(1, 512, 1, 1)
    g_ds, b_ds_eff = dc.bn_affine(bM0.downsample[1])
    g_ds_4d = g_ds.detach().float().view(1, 512, 1, 1)
    b_ds_4d = b_ds_eff.detach().float().view(1, 512, 1, 1)

    # Layer 4.1 frozen or editable params
    L1_W1_init = bM1.conv1.weight.detach().clone()
    L1_W2_init = bM1.conv2.weight.detach().clone()
    L1_b1_init = bM1.bn1.bias.detach().clone()
    L1_b2_init = bM1.bn2.bias.detach().clone()
    g41_1, b41_1_eff = dc.bn_affine(bM1.bn1)
    g41_1_4d = g41_1.detach().float().view(1, 512, 1, 1)
    b41_1_4d = b41_1_eff.detach().float().view(1, 512, 1, 1)
    g41_2, b41_2_eff = dc.bn_affine(bM1.bn2)
    g41_2_4d = g41_2.detach().float().view(1, 512, 1, 1)
    b41_2_4d = b41_2_eff.detach().float().view(1, 512, 1, 1)

    if unlock_l41:
        dL1_W1 = torch.zeros_like(L1_W1_init, requires_grad=True)
        dL1_W2 = torch.zeros_like(L1_W2_init, requires_grad=True)
        dL1_b1 = torch.zeros_like(L1_b1_init, requires_grad=True)
        dL1_b2 = torch.zeros_like(L1_b2_init, requires_grad=True)
        opt_params.extend([dL1_W1, dL1_W2, dL1_b1, dL1_b2])
    else:
        dL1_W1 = dL1_W2 = dL1_b1 = dL1_b2 = None

    opt = torch.optim.LBFGS(
        opt_params, lr=1.0, max_iter=max_iter, history_size=15, line_search_fn="strong_wolfe",
    )

    def closure():
        opt.zero_grad()
        W1_cur = W1_K_init + dW1_K
        W2_cur = W2_K_init + dW2_K
        SK_cur = SK_init + dSK
        b2_cur = b2_base_4d + db2.view(1, 512, 1, 1)
        if unlock_l41:
            l1w1 = L1_W1_init + dL1_W1
            l1w2 = L1_W2_init + dL1_W2
            l1b1 = b41_1_4d + dL1_b1.view(1, 512, 1, 1)
            l1b2 = b41_2_4d + dL1_b2.view(1, 512, 1, 1)
        else:
            l1w1, l1w2, l1b1, l1b2 = L1_W1_init, L1_W2_init, b41_1_4d, b41_2_4d

        tot_loss_val = 0.0
        for i in range(0, N, bs):
            xb = s3_store[i:i + bs].to(dc.DEV, non_blocking=True)
            wb = sw_dev[i:i + bs]
            ht = h2_teacher[i:i + bs].to(dc.DEV, non_blocking=True)
            frac = float(len(xb)) / float(N)

            z1 = F.conv2d(xb, W1_cur, stride=2, padding=1)
            aK = F.relu(z1 * g1_K + b1_K)
            out_main = F.conv2d(aK, W2_cur, stride=1, padding=1) * g2_4d + b2_cur
            out_skip = F.conv2d(xb, SK_cur, stride=2, padding=0) * g_ds_4d + b_ds_4d
            h1_s = F.relu(out_main + out_skip)

            a41 = F.relu(F.conv2d(h1_s, l1w1, stride=1, padding=1) * g41_1_4d + l1b1)
            h2_s = F.relu(F.conv2d(a41, l1w2, stride=1, padding=1) * g41_2_4d + l1b2 + h1_s)

            per_ex = ((h2_s - ht) ** 2).mean(dim=(1, 2, 3))
            loss_b = (per_ex * wb).mean() * frac
            loss_b.backward()
            tot_loss_val += float(loss_b.detach())

        for p in opt_params:
            if p.grad is not None:
                p.grad = p.grad.contiguous()
        return torch.tensor(tot_loss_val, device=dc.DEV)

    opt.step(closure)

    with torch.no_grad():
        bM0.conv1.weight[K_t] = (W1_K_init + dW1_K).detach()
        bM0.conv2.weight[:, K_t] = (W2_K_init + dW2_K).detach()
        bM0.downsample[0].weight.copy_((SK_init + dSK).detach())
        bM0.bn2.bias.copy_((b2_init + db2).detach())
        if unlock_l41:
            bM1.conv1.weight.copy_((L1_W1_init + dL1_W1).detach())
            bM1.conv2.weight.copy_((L1_W2_init + dL1_W2).detach())
            bM1.bn1.bias.copy_((L1_b1_init + dL1_b1).detach())
            bM1.bn2.bias.copy_((L1_b2_init + dL1_b2).detach())
            rel_dl41 = float(
                (dL1_W1.pow(2).sum() + dL1_W2.pow(2).sum()).sqrt()
                / (L1_W1_init.pow(2).sum() + L1_W2_init.pow(2).sum()).sqrt().clamp_min(1e-12)
            )
        else:
            rel_dl41 = 0.0
        dc.apply_deleted_mask_(m, D_t)
        rel_dW1 = float((bM0.conv1.weight[K_t] - A.layer4[0].conv1.weight[K_t]).norm()
                        / A.layer4[0].conv1.weight[K_t].norm().clamp_min(1e-12))

    assert dc.verify_deleted_zero(m, D) == 0.0
    return m, dict(rel_dW1=round(rel_dW1, 4), rel_dL41=round(rel_dl41, 4), sec=round(time.time() - ts, 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default="/tmp/gpu_scratch/s17_in/s17_bundle.pt")
    ap.add_argument("--shard_dirs_s1", default="/tmp/gpu_scratch/phase5_wiring/out_p5_v2,/tmp/gpu_scratch/phase5_wiring/out_p5_s1")
    ap.add_argument("--shard_dirs_s2", default="")
    ap.add_argument("--clean_dir", default="/tmp/gpu_scratch/n6/clean")
    ap.add_argument("--out_dir", default="/tmp/gpu_scratch/m1_closeout")
    ap.add_argument("--cuts", default="n11,n64,n192,w50p_40,n384")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    ckpt_dir = os.path.join(args.out_dir, "ckpts_check3")
    os.makedirs(ckpt_dir, exist_ok=True)
    print(f"=== Check 3: 1-Hop Head-Free Post-L41 & N=8192 Zero-Photo Scaling | DEV={dc.DEV} | smoke={args.smoke} ===", flush=True)

    p_net = os.path.join(args.clean_dir, "curves/map_agents/resnet18")
    if os.path.isdir(p_net) and p_net not in sys.path:
        sys.path.insert(0, p_net)
    import net  # noqa: E402

    bundle = torch.load(args.bundle, map_location="cpu", weights_only=False)
    dirs_s1 = [d.strip() for d in args.shard_dirs_s1.split(",") if d.strip()]
    s3_4k, sw_4k, bd_4k = load_phase5_bank(dirs_s1, smoke=args.smoke)
    print(f"Loaded Bank 1 (zero-photo): N={len(s3_4k)}", flush=True)

    has_8k = bool(args.shard_dirs_s2.strip())
    if has_8k:
        dirs_s2 = [d.strip() for d in args.shard_dirs_s2.split(",") if d.strip()]
        s3_b2, sw_b2, _ = load_phase5_bank(dirs_s2, smoke=args.smoke)
        s3_8k = torch.cat([s3_4k, s3_b2], dim=0)
        sw_8k = torch.cat([sw_4k, sw_b2], dim=0)
        print(f"Loaded Bank 1 + Bank 2 (zero-photo): N={len(s3_8k)}", flush=True)
    else:
        s3_8k, sw_8k = None, None

    A = torchvision.models.resnet18(weights="IMAGENET1K_V1").to(dc.DEV).eval()
    for p in A.parameters():
        p.requires_grad_(False)

    G_4k = build_weighted_master_gram_gpu(A, s3_4k, sw_4k, bs=256)
    G_8k = build_weighted_master_gram_gpu(A, s3_8k, sw_8k, bs=256) if has_8k else None

    ph = net.Photos("read")
    test_rows = bundle["test_rows"]
    n_ev = 32 if args.smoke else 1000

    def _load_norm_rows(rows):
        return torch.cat([ph.tensor(rows[i:i + 500]).float() for i in range(0, len(rows), 500)])

    test_x = _load_norm_rows(test_rows[:n_ev])
    test_lab = ph.lab[test_rows[:n_ev]].astype(np.int64)
    raw_te_u8 = torch.from_numpy(ph.raw(test_rows[:n_ev]).copy()).permute(0, 3, 1, 2)
    shift_x = dc.apply_color_shift(raw_te_u8)
    cifar_x = dc.cifar_u8_to_norm224(bundle["ood_cifar100_u8"][:n_ev])
    docs_x = dc.decode_doc_jpegs(bundle["ood_docs_jpegs"][:min(n_ev, len(bundle["ood_docs_jpegs"]))])

    snames = ("imagenet_1k", "cifar100_1k", "docs_285", "shifted_1k")
    suites = {}
    for sn, xx, lab in (
        ("imagenet_1k", test_x, test_lab),
        ("cifar100_1k", cifar_x, None),
        ("docs_285", docs_x, None),
        ("shifted_1k", shift_x, test_lab),
    ):
        s3_d = dc.forward_trunk_s3(A, xx).to(dc.DEV)
        with torch.no_grad():
            zs = [A.fc(torch.flatten(A.avgpool(A.layer4(s3_d[i:i + 256])), 1)).float().cpu()
                  for i in range(0, len(s3_d), 256)]
            zA = torch.cat(zs)
        _, kl_id = dc.eval_stage4(A, s3_d, zA, labels=lab)
        assert float(kl_id.max()) < 1e-4, f"Identity failed on {sn}: {kl_id.max()}"
        suites[sn] = dict(s3_dev=s3_d, zA=zA, lab=lab)

    # Zero-config exact Z control on new PostL41 solver
    D_chk, K_chk = bundle["cuts"]["n64"]["D"], bundle["cuts"]["n64"]["K"]
    Z_chk = dc.make_Z(A, D_chk)
    m_z_l41, _ = solve_post_l41_lbfgs_gpu(A, A, s3_4k[:16], None, D_chk, K_chk, unlock_l41=True, child_weights=np.zeros(len(D_chk)))
    assert float((m_z_l41.layer4[0].conv1.weight - Z_chk.layer4[0].conv1.weight).abs().max()) == 0.0
    assert float((m_z_l41.layer4[1].conv1.weight - A.layer4[1].conv1.weight).abs().max()) == 0.0

    cut_list = ["n64", "n384"] if args.smoke else [c.strip() for c in args.cuts.split(",") if c.strip()]
    max_it = 3 if args.smoke else 60
    bs_lbfgs = 16 if args.smoke else 512

    out = dict(dev=dc.DEV, smoke=args.smoke, n_4k=len(s3_4k), n_8k=(len(s3_8k) if has_8k else 0), cuts={})

    for cn in cut_list:
        D, K = bundle["cuts"][cn]["D"], bundle["cuts"][cn]["K"]
        Z = dc.make_Z(A, D)
        z_kls = {sn: dc.eval_stage4(Z, suites[sn]["s3_dev"], suites[sn]["zA"])[1] for sn in snames}

        m_W0_4k = dc.apply_write_only_gram(A, G_4k, D, K, ridge_K=1e-4, ridge_X=1e-3)
        m_l40_4k, inf_l40_4k = dc.solve_direct_nonlinear_lbfgs_gpu(
            A, m_W0_4k, s3_4k, sw_4k, D, K, objective="post_relu", max_iter=max_it, prox_wd=0.0, bs=bs_lbfgs
        )
        m_l41_only_4k, inf_l41_only_4k = solve_post_l41_lbfgs_gpu(
            A, m_l40_4k, s3_4k, sw_4k, D, K, unlock_l41=False, max_iter=max_it, bs=bs_lbfgs
        )
        m_l41_plus_4k, inf_l41_plus_4k = solve_post_l41_lbfgs_gpu(
            A, m_l40_4k, s3_4k, sw_4k, D, K, unlock_l41=True, max_iter=max_it, bs=bs_lbfgs
        )

        builds = [
            ("W0_P5_4k", "layer4.0_write_only", m_W0_4k, dict(rel_dW1=0.0, rel_dL41=0.0, sec=0.0)),
            ("OptB1_PostL40_4k", "layer4.0_only", m_l40_4k, {**inf_l40_4k, "rel_dL41": 0.0}),
            ("OptB1_PostL41_l40only_4k", "layer4.0_only", m_l41_only_4k, inf_l41_only_4k),
            ("OptB1_PostL41_plusL41_4k", "layer4.0+layer4.1", m_l41_plus_4k, inf_l41_plus_4k),
        ]

        if has_8k:
            m_W0_8k = dc.apply_write_only_gram(A, G_8k, D, K, ridge_K=1e-4, ridge_X=1e-3)
            m_l40_8k, inf_l40_8k = dc.solve_direct_nonlinear_lbfgs_gpu(
                A, m_W0_8k, s3_8k, sw_8k, D, K, objective="post_relu", max_iter=max_it, prox_wd=0.0, bs=bs_lbfgs
            )
            m_l41_only_8k, inf_l41_only_8k = solve_post_l41_lbfgs_gpu(
                A, m_l40_8k, s3_8k, sw_8k, D, K, unlock_l41=False, max_iter=max_it, bs=bs_lbfgs
            )
            m_l41_plus_8k, inf_l41_plus_8k = solve_post_l41_lbfgs_gpu(
                A, m_l40_8k, s3_8k, sw_8k, D, K, unlock_l41=True, max_iter=max_it, bs=bs_lbfgs
            )
            builds.extend([
                ("W0_P5_8k", "layer4.0_write_only", m_W0_8k, dict(rel_dW1=0.0, rel_dL41=0.0, sec=0.0)),
                ("OptB1_PostL40_8k", "layer4.0_only", m_l40_8k, {**inf_l40_8k, "rel_dL41": 0.0}),
                ("OptB1_PostL41_l40only_8k", "layer4.0_only", m_l41_only_8k, inf_l41_only_8k),
                ("OptB1_PostL41_plusL41_8k", "layer4.0+layer4.1", m_l41_plus_8k, inf_l41_plus_8k),
            ])

        print(f"\n  --- CUT {cn} (deleted={len(D)}/512) ---", flush=True)
        cut_res = dict(scores={}, bootstraps_vs_l40_4k={}, job_test={})
        kls = {}
        for mname, scope_lbl, mm, minfo in builds:
            assert dc.verify_deleted_zero(mm, D) == 0.0
            cut_res["scores"][mname] = dict(
                wire_scope=scope_lbl, rel_dW1=minfo["rel_dW1"],
                rel_dL41=minfo.get("rel_dL41", 0.0), sec=minfo["sec"],
            )
            kls[mname] = {}
            for sn in snames:
                r, kl = dc.eval_stage4(mm, suites[sn]["s3_dev"], suites[sn]["zA"], kl_Z=z_kls[sn], labels=suites[sn]["lab"])
                cut_res["scores"][mname][sn] = r
                kls[mname][sn] = kl
            sc = cut_res["scores"][mname]
            f3 = float(np.mean([sc[sn]["rec"] for sn in ("cifar100_1k", "docs_285", "shifted_1k")]))
            all4 = float(np.mean([sc[sn]["rec"] for sn in snames]))
            sc["avg_foreign3"] = round(f3, 5)
            sc["avg_all4"] = round(all4, 5)
            print(
                f"    {mname:<27} [{scope_lbl:<17}] ({sc['sec']:5.1f}s, dW1={sc['rel_dW1']*100:4.1f}%) | "
                f"Img={sc['imagenet_1k']['rec']*100:6.2f}% CIF={sc['cifar100_1k']['rec']*100:6.2f}% "
                f"Doc={sc['docs_285']['rec']*100:6.2f}% Shf={sc['shifted_1k']['rec']*100:6.2f}% | "
                f"fgn3={f3*100:6.2f}% all4={all4*100:6.2f}%",
                flush=True,
            )

        for mname, _, mm, _ in builds:
            if mname != "OptB1_PostL40_4k" and not mname.startswith("W0_"):
                cut_res["bootstraps_vs_l40_4k"][mname] = {
                    sn: dc.paired_boot_diff(kls[mname][sn], kls["OptB1_PostL40_4k"][sn], z_kls[sn])
                    for sn in snames
                }
            if mname in ("OptB1_PostL40_4k", "OptB1_PostL41_l40only_4k", "OptB1_PostL41_plusL41_4k",
                         "OptB1_PostL40_8k", "OptB1_PostL41_l40only_8k", "OptB1_PostL41_plusL41_8k"):
                cut_res["job_test"][mname] = {
                    dn: {sm: dc.job_test_gpu(A, mm, suites[dn]["s3_dev"], D, K, spatial_mode=sm)
                         for sm in ("interior", "border")}
                    for dn in ("imagenet_1k", "cifar100_1k")
                }

        # Save lightweight layer4 state_dicts for downstream Check 1/2 reuse!
        if not args.smoke:
            for mname, _, mm, _ in builds:
                if mname in ("OptB1_PostL40_4k", "OptB1_PostL41_l40only_4k", "OptB1_PostL41_plusL41_4k",
                             "OptB1_PostL40_8k", "OptB1_PostL41_l40only_8k", "OptB1_PostL41_plusL41_8k"):
                    sd4 = {k: v.detach().cpu().half() for k, v in mm.layer4.state_dict().items()}
                    torch.save(sd4, os.path.join(ckpt_dir, f"{cn}_{mname}_l4.pt"))

        out["cuts"][cn] = cut_res

    out["elapsed_sec"] = round(time.time() - t0, 1)
    out_p = os.path.join(args.out_dir, "exp47_check3_1hop_and_8192.json")
    json.dump(out, open(out_p, "w"), indent=1)
    print(f"\nSaved {out_p} in {out['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()

"""Session 18, Phase 5 Direct Stacking (`V4_Unified_Frozen_x0_s1`, N = 4,096 ZERO-PHOTO Probes!):
Drops our zero-global-dial solvers (`OptA2_CoupledCG_PostValve` & `OptB1_DirectNL_PostReLU`)
straight onto the parallel wiring session's newly landed Phase 5 continuous-spectrum frozen-chip
probe bank (`N = 4,096`: 3,072 x0 probes + 1,024 frozen s1 probes, ZERO real photos!).

Evaluates on the EXACT same 4 test suites as `exp45_direct_solvers.json` (`s17_bundle.pt`:
imagenet_1k, cifar100_1k, docs_285, shifted_1k) for 100% apples-to-apples parity with:
  - Phase 3 FRAIG (N=512 zero-photo)
  - Biased Diagnostic Real Photos (N=512 & N=2,000)
  - Session 17 142,907-photo unconstrained training!

Also runs:
  1. Full 5-cut x 4-suite benchmark (`n11, n64, n192, w50p_40, n384`) with paired bootstrap 95% CIs
     and interior-vs-border kept-neuron job fidelity on EVERY solver (including OptB1!).
  2. Pure zero-anchor (`wd=0.0`) vs `wd=1e-3`, weighted vs uniform probe weights, and `+bn1_bias` check.
  3. 100% ZERO-PHOTO probe-count scaling sweep (`N = 512, 1024, 2048, 4096` stratified across all 8 bands)
     on `n11`, `n64`, and `n384`!

Output: <out_dir>/exp46_phase5_direct_solvers.json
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


def load_phase5_probes(shard_dirs, smoke=False):
    """Reconstruct exact best_wiring_probes.pt (N=4096) bit-for-bit from cluster shards 00..15."""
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
        sw[bd == 7] = 1.35  # exact match to best_wiring_probes.pt
        sw_l.append(sw)
        band_l.append(bd)
    return torch.cat(s3_l, dim=0), torch.cat(sw_l, dim=0), torch.cat(band_l, dim=0)


@torch.no_grad()
def build_weighted_master_gram_gpu(A, s3_cpu, sw_cpu, bs=256):
    """Build exact weighted second-moment matrix G_master (4865 x 4865) on GPU in ~2s."""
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


def stratified_subset_indices(bands_np, n_target, seed=1805):
    """Stratified subset across all 8 Phase-5 bands preserving exact band proportions."""
    N = len(bands_np)
    if n_target >= N:
        return np.arange(N, dtype=np.int64)
    rng = np.random.default_rng(seed)
    idx_all = []
    uniq = np.unique(bands_np)
    for b in uniq:
        bi = np.where(bands_np == b)[0]
        k = max(1, int(round(len(bi) * n_target / N)))
        k = min(k, len(bi))
        idx_all.append(rng.choice(bi, size=k, replace=False))
    idx = np.sort(np.concatenate(idx_all))
    if len(idx) > n_target:
        idx = np.sort(rng.choice(idx, size=n_target, replace=False))
    return idx


def solve_optb1_plus_bn1_gpu(A, m_W0, s3_cpu, sample_weights, D, K, max_iter=60, prox_wd=0.0, bs=512):
    """OptB1 Direct Post-ReLU Nonlinear Solve with surviving bn1.bias also unlocked (zero dials)."""
    torch.set_grad_enabled(True)
    if len(D) == 0:
        return copy.deepcopy(A).to(dc.DEV).eval(), dict(rel_dW1=0.0, sec=0.0)
    ts = time.time()
    K_t = torch.as_tensor(K, dtype=torch.long, device=dc.DEV)
    D_t = torch.as_tensor(D, dtype=torch.long, device=dc.DEV)

    s3_dev = s3_cpu.to(dc.DEV).float().detach()
    N = len(s3_dev)
    sw = torch.ones(N, dtype=torch.float32) if sample_weights is None else sample_weights.float().cpu()
    sw = sw / sw.mean().clamp_min(1e-12)
    sw_dev = sw.to(dc.DEV)

    with torch.no_grad():
        bA = A.layer4[0]
        h1_t_l = []
        for i in range(0, N, bs):
            xb = s3_dev[i:i + bs]
            aa = F.relu(bA.bn1(bA.conv1(xb)))
            h1_t_l.append(F.relu(bA.bn2(bA.conv2(aa)) + bA.downsample(xb)))
        h1_teacher = torch.cat(h1_t_l)

    m = copy.deepcopy(m_W0).to(dc.DEV).eval()
    for p in m.parameters():
        p.requires_grad_(False)

    W1_K_init = m.layer4[0].conv1.weight[K_t].detach().clone()
    W2_K_init = m.layer4[0].conv2.weight[:, K_t].detach().clone()
    SK_init = m.layer4[0].downsample[0].weight.detach().clone()
    b2_init = m.layer4[0].bn2.bias.detach().clone()

    dW1_K = torch.zeros_like(W1_K_init, requires_grad=True)
    db1_K = torch.zeros(len(K), dtype=torch.float32, device=dc.DEV, requires_grad=True)
    dW2_K = torch.zeros_like(W2_K_init, requires_grad=True)
    dSK = torch.zeros_like(SK_init, requires_grad=True)
    db2 = torch.zeros_like(b2_init, requires_grad=True)

    bM = m.layer4[0]
    g1, b1_eff = dc.bn_affine(bM.bn1)
    g1_K = g1[K_t].detach().float().view(1, len(K), 1, 1)
    b1_K = b1_eff[K_t].detach().float().view(1, len(K), 1, 1)
    g2, b2_base_eff = dc.bn_affine(bM.bn2)
    g2_4d = g2.detach().float().view(1, 512, 1, 1)
    b2_base_4d = b2_base_eff.detach().float().view(1, 512, 1, 1)
    g_ds, b_ds_eff = dc.bn_affine(bM.downsample[1])
    g_ds_4d = g_ds.detach().float().view(1, 512, 1, 1)
    b_ds_4d = b_ds_eff.detach().float().view(1, 512, 1, 1)

    w1_norm2 = (W1_K_init ** 2).sum().clamp_min(1e-6)
    w2_norm2 = (W2_K_init ** 2).sum().clamp_min(1e-6)
    sk_norm2 = (SK_init ** 2).sum().clamp_min(1e-6)

    opt = torch.optim.LBFGS(
        [dW1_K, db1_K, dW2_K, dSK, db2],
        lr=1.0, max_iter=max_iter, history_size=15, line_search_fn="strong_wolfe",
    )

    def closure():
        opt.zero_grad()
        W1_cur = W1_K_init + dW1_K
        b1_cur = b1_K + db1_K.view(1, len(K), 1, 1)
        W2_cur = W2_K_init + dW2_K
        SK_cur = SK_init + dSK
        b2_cur = b2_base_4d + db2.view(1, 512, 1, 1)
        tot_loss_val = 0.0
        for i in range(0, N, bs):
            xb = s3_dev[i:i + bs]
            wb = sw_dev[i:i + bs]
            frac = float(len(xb)) / float(N)
            z1 = F.conv2d(xb, W1_cur, stride=2, padding=1)
            aK = F.relu(z1 * g1_K + b1_cur)
            out_main = F.conv2d(aK, W2_cur, stride=1, padding=1) * g2_4d + b2_cur
            out_skip = F.conv2d(xb, SK_cur, stride=2, padding=0) * g_ds_4d + b_ds_4d
            h1_s = F.relu(out_main + out_skip)
            per_ex = ((h1_s - h1_teacher[i:i + bs]) ** 2).mean(dim=(1, 2, 3))
            loss_b = (per_ex * wb).mean() * frac
            loss_b.backward()
            tot_loss_val += float(loss_b.detach())
        if prox_wd > 0.0:
            reg = prox_wd * ((dW1_K ** 2).sum() / w1_norm2 + 0.1 * (dW2_K ** 2).sum() / w2_norm2 + 0.1 * (dSK ** 2).sum() / sk_norm2)
            reg.backward()
            tot_loss_val += float(reg.detach())
        for p in (dW1_K, db1_K, dW2_K, dSK, db2):
            if p.grad is not None:
                p.grad = p.grad.contiguous()
        return torch.tensor(tot_loss_val, device=dc.DEV)

    opt.step(closure)

    with torch.no_grad():
        m.layer4[0].conv1.weight[K_t] = (W1_K_init + dW1_K).detach()
        m.layer4[0].bn1.bias[K_t] = (m.layer4[0].bn1.bias[K_t] + db1_K).detach()
        m.layer4[0].conv2.weight[:, K_t] = (W2_K_init + dW2_K).detach()
        m.layer4[0].downsample[0].weight.copy_((SK_init + dSK).detach())
        m.layer4[0].bn2.bias.copy_((b2_init + db2).detach())
        dc.apply_deleted_mask_(m, D_t)
        rel_dW1 = float(dW1_K.norm() / W1_K_init.norm().clamp_min(1e-12))

    assert dc.verify_deleted_zero(m, D) == 0.0
    return m, dict(rel_dW1=round(rel_dW1, 4), sec=round(time.time() - ts, 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default="/tmp/gpu_scratch/s17_in/s17_bundle.pt")
    ap.add_argument("--shard_dirs", default="/tmp/gpu_scratch/phase5_wiring/out_p5_v2,/tmp/gpu_scratch/phase5_wiring/out_p5_s1")
    ap.add_argument("--clean_dir", default="/tmp/gpu_scratch/n6/clean")
    ap.add_argument("--out_dir", default="/tmp/gpu_scratch/s18_out")
    ap.add_argument("--cuts", default="n11,n64,n192,w50p_40,n384")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"=== Session 18 Phase 5 Direct Stacking | DEV={dc.DEV} | smoke={args.smoke} ===", flush=True)

    p_net = os.path.join(args.clean_dir, "curves/map_agents/resnet18")
    if os.path.isdir(p_net) and p_net not in sys.path:
        sys.path.insert(0, p_net)
    import net  # noqa: E402

    bundle = torch.load(args.bundle, map_location="cpu", weights_only=False)
    shard_dirs = [d.strip() for d in args.shard_dirs.split(",") if d.strip()]
    probe_s3, probe_sw, probe_band = load_phase5_probes(shard_dirs, smoke=args.smoke)
    print(f"Loaded Phase-5 zero-photo probes: N={len(probe_s3)}, bands={probe_band.unique().tolist()}, sw_range=[{float(probe_sw.min()):.2f}, {float(probe_sw.max()):.2f}]", flush=True)

    A = torchvision.models.resnet18(weights="IMAGENET1K_V1").to(dc.DEV).eval()
    for p in A.parameters():
        p.requires_grad_(False)

    G_p5 = build_weighted_master_gram_gpu(A, probe_s3, probe_sw, bs=256)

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

    # Zero-config exact Z control
    D_chk, K_chk = bundle["cuts"]["n64"]["D"], bundle["cuts"]["n64"]["K"]
    Z_chk = dc.make_Z(A, D_chk)
    m_z_a, _ = dc.solve_coupled_cg_joint_gpu(A, A, probe_s3[:32], None, D_chk, K_chk, child_weights=np.zeros(len(D_chk)))
    m_z_b, _ = dc.solve_direct_nonlinear_lbfgs_gpu(A, A, probe_s3[:32], None, D_chk, K_chk, child_weights=np.zeros(len(D_chk)))
    assert float((m_z_a.layer4[0].conv1.weight - Z_chk.layer4[0].conv1.weight).abs().max()) == 0.0
    assert float((m_z_b.layer4[0].conv1.weight - Z_chk.layer4[0].conv1.weight).abs().max()) == 0.0
    print(f"Setup + controls passed in {time.time()-t0:.1f}s!", flush=True)

    cut_list = ["n64", "n384"] if args.smoke else [c.strip() for c in args.cuts.split(",") if c.strip()]
    max_it = 3 if args.smoke else 60
    cg_it = 4 if args.smoke else 15

    z_kls = {}
    for cn in cut_list:
        Z = dc.make_Z(A, bundle["cuts"][cn]["D"])
        z_kls[cn] = {sn: dc.eval_stage4(Z, suites[sn]["s3_dev"], suites[sn]["zA"])[1] for sn in snames}

    out = dict(dev=dc.DEV, smoke=args.smoke, n_probes=len(probe_s3), cuts={}, zero_photo_scaling={})

    print(f"\n================ PHASE 5 ZERO-PHOTO FULL BENCHMARK (N={len(probe_s3)}) ================", flush=True)
    for cn in cut_list:
        D, K = bundle["cuts"][cn]["D"], bundle["cuts"][cn]["K"]
        # Use Phase-5 held-selected ridge (rK=1e-4, rX=1e-3) for W0
        m_W0 = dc.apply_write_only_gram(A, G_p5, D, K, ridge_K=1e-4, ridge_X=1e-3)
        m_W0_r3 = dc.apply_write_only_gram(A, G_p5, D, K, ridge_K=1e-3, ridge_X=1e-2)

        m_a2, inf_a2 = dc.solve_coupled_cg_joint_gpu(A, m_W0, probe_s3, probe_sw, D, K, post_valve=True, cg_iters=cg_it, n_outer=2, damp_rel=0.05)
        m_b1_wd0, inf_b1_wd0 = dc.solve_direct_nonlinear_lbfgs_gpu(A, m_W0, probe_s3, probe_sw, D, K, objective="post_relu", max_iter=max_it, prox_wd=0.0)
        m_b1_wd1e3, inf_b1_wd1e3 = dc.solve_direct_nonlinear_lbfgs_gpu(A, m_W0, probe_s3, probe_sw, D, K, objective="post_relu", max_iter=max_it, prox_wd=1e-3)
        m_b1_unw, inf_b1_unw = dc.solve_direct_nonlinear_lbfgs_gpu(A, m_W0, probe_s3, None, D, K, objective="post_relu", max_iter=max_it, prox_wd=0.0)
        m_b1_bn1, inf_b1_bn1 = solve_optb1_plus_bn1_gpu(A, m_W0, probe_s3, probe_sw, D, K, max_iter=max_it, prox_wd=0.0)
        m_rnd = dc.make_rand_read_control(A, m_b1_wd0, m_W0, D, K, seed=1805)

        builds = [
            ("W0_P5_write_only", m_W0, dict(rel_dW1=0.0, sec=0.0)),
            ("W0_P5_r1e3", m_W0_r3, dict(rel_dW1=0.0, sec=0.0)),
            ("OptA2_CoupledCG_PostValve", m_a2, inf_a2),
            ("OptB1_PostReLU_wd0", m_b1_wd0, inf_b1_wd0),
            ("OptB1_PostReLU_wd1e3", m_b1_wd1e3, inf_b1_wd1e3),
            ("OptB1_PostReLU_unweighted", m_b1_unw, inf_b1_unw),
            ("OptB1_PostReLU_plusBN1_wd0", m_b1_bn1, inf_b1_bn1),
            ("CTRL_rand_read_null", m_rnd, dict(rel_dW1=inf_b1_wd0["rel_dW1"], sec=0.0)),
        ]

        print(f"\n  --- CUT {cn} (deleted={len(D)}/512 = {len(D)/512*100:.1f}%) ---", flush=True)
        cut_res = dict(scores={}, bootstraps={}, job_test={})
        kls = {}
        for mname, mm, minfo in builds:
            cut_res["scores"][mname] = dict(rel_dW1=minfo["rel_dW1"], sec=minfo["sec"])
            kls[mname] = {}
            for sn in snames:
                r, kl = dc.eval_stage4(mm, suites[sn]["s3_dev"], suites[sn]["zA"], kl_Z=z_kls[cn][sn], labels=suites[sn]["lab"])
                cut_res["scores"][mname][sn] = r
                kls[mname][sn] = kl
            sc = cut_res["scores"][mname]
            f3 = np.mean([sc[sn]["rec"] for sn in ("cifar100_1k", "docs_285", "shifted_1k")]) * 100
            all4 = np.mean([sc[sn]["rec"] for sn in snames]) * 100
            sc["avg_foreign3"] = round(f3 / 100.0, 5)
            sc["avg_all4"] = round(all4 / 100.0, 5)
            t1_im = sc["imagenet_1k"].get("top1", 0.0) * 100
            t1_sh = sc["shifted_1k"].get("top1", 0.0) * 100
            print(
                f"    {mname:<28} (dW1={sc['rel_dW1']*100:4.1f}%, {sc['sec']:5.2f}s) | "
                f"Img={sc['imagenet_1k']['rec']*100:6.2f}% ({t1_im:4.1f}%) | "
                f"CIF={sc['cifar100_1k']['rec']*100:6.2f}% | Doc={sc['docs_285']['rec']*100:6.2f}% | "
                f"Shf={sc['shifted_1k']['rec']*100:6.2f}% ({t1_sh:4.1f}%) | avg4={all4:6.2f}%",
                flush=True,
            )

        for mname in ("OptA2_CoupledCG_PostValve", "OptB1_PostReLU_wd0", "OptB1_PostReLU_wd1e3",
                      "OptB1_PostReLU_unweighted", "OptB1_PostReLU_plusBN1_wd0"):
            cut_res["bootstraps"][f"{mname}_vs_W0"] = {
                sn: dc.paired_boot_diff(kls[mname][sn], kls["W0_P5_write_only"][sn], z_kls[cn][sn])
                for sn in snames
            }

        for mname, mm, _ in builds:
            if mname in ("OptA2_CoupledCG_PostValve", "OptB1_PostReLU_wd0", "OptB1_PostReLU_plusBN1_wd0"):
                cut_res["job_test"][mname] = {
                    dn: {sm: dc.job_test_gpu(A, mm, suites[dn]["s3_dev"], D, K, spatial_mode=sm)
                         for sm in ("interior", "border")}
                    for dn in ("imagenet_1k", "cifar100_1k")
                }
                ji = cut_res["job_test"][mname]["imagenet_1k"]["interior"]
                jb = cut_res["job_test"][mname]["imagenet_1k"]["border"]
                ci = cut_res["job_test"][mname]["cifar100_1k"]["interior"]
                cb = cut_res["job_test"][mname]["cifar100_1k"]["border"]
                print(
                    f"    Job {mname:<27}: Im i/b corr={ji['self_corr_median']:.4f}/{jb['self_corr_median']:.4f} "
                    f"dr={ji['rel_l2_drift']*100:.1f}%/{jb['rel_l2_drift']*100:.1f}% tk={ji['n_takeover_gt_01']}/{jb['n_takeover_gt_01']} | "
                    f"CF i/b corr={ci['self_corr_median']:.4f}/{cb['self_corr_median']:.4f} tk={ci['n_takeover_gt_01']}/{cb['n_takeover_gt_01']}",
                    flush=True,
                )

        out["cuts"][cn] = cut_res

    # ---- PART 2: 100% ZERO-PHOTO PROBE-COUNT SCALING SWEEP (N = 512, 1024, 2048, 4096) ----
    if not args.smoke:
        print("\n================ 100% ZERO-PHOTO PROBE-COUNT SCALING (N = 512, 1024, 2048, 4096) ================", flush=True)
        bands_np = probe_band.numpy()
        for cn in ("n11", "n64", "n384"):
            D, K = bundle["cuts"][cn]["D"], bundle["cuts"][cn]["K"]
            m_W0 = dc.apply_write_only_gram(A, G_p5, D, K, ridge_K=1e-4, ridge_X=1e-3)
            out["zero_photo_scaling"][cn] = {}
            for N_sub in (512, 1024, 2048, 4096):
                idx = stratified_subset_indices(bands_np, N_sub, seed=1805)
                s3_sub = probe_s3[idx]
                sw_sub = probe_sw[idx]
                m_a2, inf_a2 = dc.solve_coupled_cg_joint_gpu(A, m_W0, s3_sub, sw_sub, D, K, post_valve=True, cg_iters=cg_it, n_outer=2, damp_rel=0.05)
                m_b1, inf_b1 = dc.solve_direct_nonlinear_lbfgs_gpu(A, m_W0, s3_sub, sw_sub, D, K, objective="post_relu", max_iter=max_it, prox_wd=0.0)
                row = {}
                for lbl, mm, inf in (("OptA2_CG_PostValve", m_a2, inf_a2), ("OptB1_PostReLU_wd0", m_b1, inf_b1)):
                    sc = {sn: dc.eval_stage4(mm, suites[sn]["s3_dev"], suites[sn]["zA"], kl_Z=z_kls[cn][sn])[0]["rec"] for sn in snames}
                    sc["all4"] = round(float(np.mean(list(sc.values()))), 5)
                    sc["sec"] = inf["sec"]
                    sc["rel_dW1"] = inf["rel_dW1"]
                    row[lbl] = sc
                    print(
                        f"  {cn:<4} N={N_sub:<4} | {lbl:<20} (dW1={inf['rel_dW1']*100:4.1f}%, {inf['sec']:4.1f}s) | "
                        f"Img={sc['imagenet_1k']*100:6.2f}% CIF={sc['cifar100_1k']*100:6.2f}% "
                        f"Doc={sc['docs_285']*100:6.2f}% Shf={sc['shifted_1k']*100:6.2f}% | avg4={sc['all4']*100:6.2f}%",
                        flush=True,
                    )
                out["zero_photo_scaling"][cn][str(N_sub)] = row

    out["elapsed_sec"] = round(time.time() - t0, 1)
    out_p = os.path.join(args.out_dir, "exp46_phase5_direct_solvers.json")
    json.dump(out, open(out_p, "w"), indent=1)
    print(f"\nSaved {out_p} in {out['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()

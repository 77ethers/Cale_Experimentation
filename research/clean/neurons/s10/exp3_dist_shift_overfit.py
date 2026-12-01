"""Experiment 3 (Session 10): Causal Distribution-Shift Crossover & 3-Stage Overfitting Trajectory
(Z -> Calculation -> Distribution Tilting -> Overfitting).

Precomputes frozen block-0 output once per setting for fast CPU training (~3x faster).
Zero class labels are ever used to split neurons or photos.
Outputs: research/clean/neurons/out/s10/exp3_dist_shift.json
"""
import copy
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s4_common as S4  # noqa: E402
from exp1_calc_and_interference import gen_stage40_stats  # noqa: E402
from exp2_tilting import precompute_frozen_b0  # noqa: E402

torch.set_grad_enabled(True)
DEV = S4.DEV


@torch.no_grad()
def photo_child_acts(A, s3_split, D):
    b0 = A.layer4[0]
    out = []
    for i in range(0, len(s3_split), 256):
        xb = s3_split[i:i + 256].float()
        a = F.relu(b0.bn1(b0.conv1(xb)))[:, D].mean((2, 3))
        out.append(a.numpy())
    return np.concatenate(out, axis=0)


def activation_split_children(A_tr_D):
    """Split deleted children D into two activation-defined facets D1, D2 via top singular vector (NO class labels)."""
    Z = A_tr_D - A_tr_D.mean(0, keepdims=True)
    Z = Z / (Z.std(0, keepdims=True) + 1e-6)
    _, _, Vt = np.linalg.svd(Z, full_matrices=False)
    v1 = Vt[0]
    med = np.median(v1)
    idx1 = np.where(v1 > med)[0]
    idx2 = np.where(v1 <= med)[0]
    return idx1, idx2, v1


def photo_facet_masks(A_split_D, idx1, idx2, mu, sd):
    Z = (A_split_D - mu) / (sd + 1e-6)
    score = Z[:, idx1].mean(1) - Z[:, idx2].mean(1)
    tot = A_split_D.mean(1)
    return dict(
        D1_dom=np.where(score >= np.percentile(score, 75))[0],
        D2_dom=np.where(score <= np.percentile(score, 25))[0],
        quiet=np.where(tot <= np.percentile(tot, 25))[0],
        score=score,
    )


def run_skewed_experiment(Z_base, pre_tr, zA_tr, pre_te, zA_te, W, D, main_parent, alpha_gen,
                          single_parent=None, mode="shares", start="calc", mix=(0.5, 0.5),
                          tr_D1=None, tr_D2=None, te_masks=None,
                          idx1=None, idx2=None, steps=150, bs=64, lr=3e-2,
                          small_N=None, log_steps=(0, 5, 10, 20, 40, 80, 150), seed=0):
    m = copy.deepcopy(Z_base).to(DEV).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    b1, pool, fc = m.layer4[1], m.avgpool, m.fc
    base_tr, s3d_tr = pre_tr
    base_te, s3d_te = pre_te

    if single_parent is not None:
        p_idx_np = np.full(len(D), single_parent, dtype=np.int64)
    else:
        p_idx_np = np.array([int(main_parent[d]) for d in D], dtype=np.int64)
    active_parents = sorted(set(p_idx_np.tolist()))
    p_idx = torch.as_tensor(p_idx_np, dtype=torch.long, device=DEV)
    ap_t = torch.as_tensor(active_parents, dtype=torch.long, device=DEV)
    U_D = torch.as_tensor(W["W40_sum"][D], dtype=torch.float32, device=DEV)

    alpha_calc_t = torch.tensor([alpha_gen[d] for d in D], dtype=torch.float32, device=DEV)
    dSKIP_calc = torch.zeros(256, 512, dtype=torch.float32, device=DEV)
    dSKIP_calc.index_add_(0, p_idx, alpha_calc_t[:, None] * U_D)
    dSKIP_calc_np = dSKIP_calc.cpu().numpy()

    if mode == "shares":
        param = (alpha_calc_t.clone() if start == "calc" else torch.zeros_like(alpha_calc_t)).requires_grad_(True)
    else:
        init_dsk = dSKIP_calc[active_parents].clone() if start == "calc" else torch.zeros(len(active_parents), 512, device=DEV)
        param = init_dsk.requires_grad_(True)
    opt = torch.optim.AdamW([param], lr=lr, weight_decay=0.0)

    def current_dskip():
        if mode == "shares":
            dsk = torch.zeros(256, 512, dtype=torch.float32, device=DEV)
            dsk.index_add_(0, p_idx, param[:, None] * U_D)
            return dsk
        dsk = torch.zeros(256, 512, dtype=torch.float32, device=DEV)
        dsk[ap_t] = param
        return dsk

    def fwd(base_b, s3d_b, dsk):
        delta = torch.einsum("bphw,po->bohw", s3d_b, dsk)
        h1 = F.relu(base_b + delta)
        return fc(torch.flatten(pool(b1(h1)), 1))

    rng_np = np.random.default_rng(seed)
    if small_N is not None:
        n1 = max(1, int(round(small_N * mix[0])))
        n2 = max(1, small_N - n1)
        pool1 = rng_np.choice(tr_D1, min(n1, len(tr_D1)), replace=False)
        pool2 = rng_np.choice(tr_D2, min(n2, len(tr_D2)), replace=False)
        fixed_train_idx = np.concatenate([pool1, pool2])
    else:
        pool1, pool2 = tr_D1, tr_D2
        fixed_train_idx = np.concatenate([pool1, pool2])

    by_p = {}
    for loc_i, p in enumerate(p_idx_np):
        by_p.setdefault(int(p), []).append(loc_i)
    U_D_np = W["W40_sum"][D]

    @torch.no_grad()
    def snapshot(step):
        dsk = current_dskip()
        dsk_np = dsk.cpu().numpy()
        z_te = torch.cat([fwd(base_te[i:i + 250].to(DEV).float(), s3d_te[i:i + 250].to(DEV).float(), dsk).cpu()
                          for i in range(0, len(base_te), 250)])
        kl_te = S4.kl_rows(zA_te, z_te).numpy()
        tr_sub = fixed_train_idx[:min(192, len(fixed_train_idx))]
        z_tr = torch.cat([fwd(base_tr[tr_sub[i:i + 128]].to(DEV).float(), s3d_tr[tr_sub[i:i + 128]].to(DEV).float(), dsk).cpu()
                          for i in range(0, len(tr_sub), 128)])
        kl_tr = S4.kl_rows(zA_tr[tr_sub], z_tr).numpy()

        if mode == "shares":
            al = param.detach().cpu().numpy()
        else:
            al = np.zeros(len(D), dtype=np.float64)
            for p, locs in by_p.items():
                U = U_D_np[locs].T
                b, *_ = np.linalg.lstsq(U, dsk_np[p], rcond=None)
                al[locs] = b

        cos_calc = float(np.sum(dsk_np * dSKIP_calc_np) / max(np.linalg.norm(dsk_np) * np.linalg.norm(dSKIP_calc_np), 1e-12))
        return dict(
            step=int(step),
            kl_train=round(float(kl_tr.mean()), 5),
            kl_test_all=round(float(kl_te.mean()), 5),
            kl_test_D1=round(float(kl_te[te_masks["D1_dom"]].mean()), 5),
            kl_test_D2=round(float(kl_te[te_masks["D2_dom"]].mean()), 5),
            kl_test_quiet=round(float(kl_te[te_masks["quiet"]].mean()), 5),
            cos_to_calc=round(cos_calc, 4),
            mean_alpha_D1=round(float(al[idx1].mean()), 5),
            mean_alpha_D2=round(float(al[idx2].mean()), 5),
            tilt_D1_minus_D2=round(float(al[idx1].mean() - al[idx2].mean()), 5),
        )

    log_set = set(log_steps)
    traj = []
    if 0 in log_set:
        traj.append(snapshot(0))

    for step in range(1, steps + 1):
        if small_N is not None:
            batch_idx = rng_np.choice(fixed_train_idx, min(bs, len(fixed_train_idx)), replace=True)
        else:
            n1_b = int(round(bs * mix[0]))
            n2_b = bs - n1_b
            b1_i = rng_np.choice(pool1, n1_b, replace=True) if n1_b > 0 else np.array([], dtype=np.int64)
            b2_i = rng_np.choice(pool2, n2_b, replace=True) if n2_b > 0 else np.array([], dtype=np.int64)
            batch_idx = np.concatenate([b1_i, b2_i])

        dsk = current_dskip()
        zm = fwd(base_tr[batch_idx].to(DEV).float(), s3d_tr[batch_idx].to(DEV).float(), dsk)
        loss = S4.kl_rows(zA_tr[batch_idx].to(DEV).float(), zm).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

        if step in log_set:
            traj.append(snapshot(step))

    return traj


def main():
    A = S4.load_A()
    W = S4.extract_stage4_weights(A)
    cache = S4.load_or_build_cache()
    cuts = S4.get_cuts()

    X_gen, A40_gen = gen_stage40_stats(A, cache["gen"]["s3"])
    s3_std = X_gen.std(0) + 1e-8
    x2_mean = (X_gen ** 2).mean(0) + 1e-8
    XA_gen = X_gen.T @ A40_gen / len(X_gen)
    R40_pos = np.maximum(W["R40_sum"], 0.0)
    main_parent = np.argmax(R40_pos * s3_std[None, :], axis=1)

    out = {"experiments": {}}

    settings = [
        ("w50p_40_all_parents", cuts["w50p_40"]["D"], None),
        ("n192_s69_single_parent", cuts["n192"]["D"], 69),
    ]

    for sname, D, single_p in settings:
        Z_m = S4.delete_layer40(A, D)
        pre_tr = precompute_frozen_b0(Z_m, cache["train"]["s3"])
        pre_te = precompute_frozen_b0(Z_m, cache["test"]["s3"])

        alpha_gen = {}
        for d in D:
            p = single_p if single_p is not None else int(main_parent[d])
            alpha_gen[d] = float(max(XA_gen[p, d] / x2_mean[p], 0.0))

        A_tr_D = photo_child_acts(A, cache["train"]["s3"], D)
        A_te_D = photo_child_acts(A, cache["test"]["s3"], D)
        idx1, idx2, _ = activation_split_children(A_tr_D)
        mu_tr, sd_tr = A_tr_D.mean(0), A_tr_D.std(0)
        tr_masks = photo_facet_masks(A_tr_D, idx1, idx2, mu_tr, sd_tr)
        te_masks = photo_facet_masks(A_te_D, idx1, idx2, mu_tr, sd_tr)

        _, kl_Z_te = S4.eval_stage4(Z_m, cache["test"])
        z_summary = dict(
            kl_test_all=round(float(kl_Z_te.mean()), 5),
            kl_test_D1=round(float(kl_Z_te[te_masks["D1_dom"]].mean()), 5),
            kl_test_D2=round(float(kl_Z_te[te_masks["D2_dom"]].mean()), 5),
            kl_test_quiet=round(float(kl_Z_te[te_masks["quiet"]].mean()), 5),
        )

        # Part A: Causal Distribution-Shift Crossover (starting from calc)
        runs = {}
        for mode, lr in (("shares", 5e-2), ("free", 6e-3)):
            for mname, mix in (("P1_90_10", (0.9, 0.1)), ("P2_10_90", (0.1, 0.9)), ("P_bal_50_50", (0.5, 0.5))):
                traj = run_skewed_experiment(
                    Z_m, pre_tr, cache["train"]["zA"], pre_te, cache["test"]["zA"],
                    W, D, main_parent, alpha_gen, single_parent=single_p,
                    mode=mode, start="calc", mix=mix,
                    tr_D1=tr_masks["D1_dom"], tr_D2=tr_masks["D2_dom"], te_masks=te_masks,
                    idx1=idx1, idx2=idx2, steps=60, bs=32, lr=lr,
                    log_steps=(0, 15, 30, 60), seed=10,
                )
                runs[f"{mode}_{mname}"] = traj

        # Part B: 3-Stage Trajectory (Z -> Calc -> Tilt -> Overfit) on finite small-N skewed set (N=48)
        for mode, lr, start in (("free", 1e-2, "Z"), ("free", 1e-2, "calc"), ("shares", 1e-1, "Z")):
            traj = run_skewed_experiment(
                Z_m, pre_tr, cache["train"]["zA"], pre_te, cache["test"]["zA"],
                W, D, main_parent, alpha_gen, single_parent=single_p,
                mode=mode, start=start, mix=(0.85, 0.15),
                tr_D1=tr_masks["D1_dom"], tr_D2=tr_masks["D2_dom"], te_masks=te_masks,
                idx1=idx1, idx2=idx2, steps=150, bs=24, lr=lr, small_N=48,
                log_steps=(0, 2, 5, 10, 20, 40, 80, 120, 150), seed=20,
            )
            runs[f"traj3_{mode}_from{start}_smallN48"] = traj

        out["experiments"][sname] = {
            "n_deleted": len(D),
            "n_D1": int(len(idx1)),
            "n_D2": int(len(idx2)),
            "single_parent": single_p,
            "Z_test": z_summary,
            "runs": runs,
        }

        print(f"\n=== Exp 3 Distribution Shift & 3-Regime Overfit: {sname} (|D1|={len(idx1)}, |D2|={len(idx2)}) ===", flush=True)
        print(f"  Z baseline: all={z_summary['kl_test_all']:.4f}, D1={z_summary['kl_test_D1']:.4f}, D2={z_summary['kl_test_D2']:.4f}", flush=True)
        for mode in ("shares", "free"):
            c0 = runs[f"{mode}_P_bal_50_50"][0]
            p1 = runs[f"{mode}_P1_90_10"][-1]
            p2 = runs[f"{mode}_P2_10_90"][-1]
            pb = runs[f"{mode}_P_bal_50_50"][-1]
            print(f"  [{mode:>6}] calc(t=0): D1={c0['kl_test_D1']:.4f}, D2={c0['kl_test_D2']:.4f}, tilt={c0['tilt_D1_minus_D2']:+.4f}", flush=True)
            print(f"           P1(90/10): D1={p1['kl_test_D1']:.4f}, D2={p1['kl_test_D2']:.4f}, tilt={p1['tilt_D1_minus_D2']:+.4f}", flush=True)
            print(f"           P2(10/90): D1={p2['kl_test_D1']:.4f}, D2={p2['kl_test_D2']:.4f}, tilt={p2['tilt_D1_minus_D2']:+.4f}", flush=True)
            print(f"           Bal(50/50):D1={pb['kl_test_D1']:.4f}, D2={pb['kl_test_D2']:.4f}, tilt={pb['tilt_D1_minus_D2']:+.4f}", flush=True)
        tr_z = runs["traj3_free_fromZ_smallN48"]
        print("  [3-regime from Z, smallN=48, free]:", flush=True)
        for pt in tr_z:
            print(f"    step {pt['step']:>3}: cos_calc={pt['cos_to_calc']:+.3f} | train={pt['kl_train']:.4f} "
                  f"| matched(D1)={pt['kl_test_D1']:.4f} | shifted(D2)={pt['kl_test_D2']:.4f} | tilt={pt['tilt_D1_minus_D2']:+.4f}", flush=True)

    json.dump(out, open(os.path.join(S4.OUT, "exp3_dist_shift.json"), "w"), indent=1)
    print(f"\nSaved {os.path.join(S4.OUT, 'exp3_dist_shift.json')}", flush=True)


if __name__ == "__main__":
    main()

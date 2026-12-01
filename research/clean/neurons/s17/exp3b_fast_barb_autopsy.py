"""Session 17, Phase 3 (Fast Mac Autopsy on Pulled Bar-B Unconstrained Checkpoints):
Runs in ~45 seconds using cached frozen Stage-3 features across ALL 4 test suites!

Evaluates for each pulled cut (n192, w50p_40, n384):
  1. Full 4-Suite Grading (ImageNet 1k, CIFAR-100 1k, Mixed Docs 285, Color-Shifted 1k) for:
     NetS1, RealS1, CifarS1, FreeAllS4_from_NetS1, FreeAllS4_from_Z, FreeAllS4_from_RandLayer
     + Paired Bootstrap 95% CIs (Falsification Tests F1, F2, F4!).
  2. Component-Grafting Autopsy of `FreeAllS4_from_NetS1` onto `NetS1` across ALL 4 suites:
     - only_writes_skip  (conv2 + bn2 + downsample)
     - only_reads_l40    (conv1 + bn1)
     - only_downstream   (layer4.1 + fc)
     - writes_plus_reads (no downstream)
     - writes_plus_down  (no reads!)
     - full_FreeAllS4    (all 3 together)
  3. Kept-Neuron Drift & Job-Takeover Audit (`self_corr`, `takeover_corr`, `rel_l2_drift`) on BOTH
     ImageNet AND CIFAR-100, split cleanly into ALL 7x7 cells, Clean Interior 5x5, and Outer Border Ring!

Output: research/clean/neurons/out/s17/exp3b_barb_autopsy.json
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
for p in ("neurons/s10", "neurons/s11", "neurons/s12", "neurons/s13", "neurons/s14", "neurons/s15", "neurons/s16",
          "neurons/s17", "neuron/coarse", "distill"):
    full = os.path.join(CLEAN, p)
    if full not in sys.path:
        sys.path.insert(0, full)

import s4_common as S4  # noqa: E402
import cut_config as CC  # noqa: E402
from exp1_pure_weight_spatial_3x3 import FastExactStage4Evaluator  # noqa: E402
from train_s17_cluster import (  # noqa: E402
    apply_color_shift,
    apply_deleted_mask_,
    cifar_u8_to_norm224,
    decode_doc_jpegs,
    forward_trunk_s3,
    kl_rows,
    make_NetS1,
    make_Z,
    verify_deleted_zero,
)
import r18  # noqa: E402

OUT_DIR = os.path.join(CLEAN, "neurons/out/s17")
CKPT_DIR = os.path.join(OUT_DIR, "cluster/ckpts")


@torch.no_grad()
def build_cached_4suites(A, bundle):
    cache = S4.load_or_build_cache()
    ph = r18.net.Photos("read")
    test_rows = bundle["test_rows"]

    def _s3_zA(x_norm, bs=64):
        s3s, zs = [], []
        for i in range(0, len(x_norm), bs):
            xb = x_norm[i:i + bs].float()
            s3 = forward_trunk_s3(A, xb)
            z = A.fc(torch.flatten(A.avgpool(A.layer4(s3)), 1))
            s3s.append(s3.half().cpu())
            zs.append(z.float().cpu())
        return torch.cat(s3s), torch.cat(zs)

    raw_te_u8 = torch.from_numpy(ph.raw(test_rows).copy()).permute(0, 3, 1, 2)
    s3_cif, z_cif = _s3_zA(cifar_u8_to_norm224(bundle["ood_cifar100_u8"]))
    s3_doc, z_doc = _s3_zA(decode_doc_jpegs(bundle["ood_docs_jpegs"]))
    s3_shf, z_shf = _s3_zA(apply_color_shift(raw_te_u8))

    suites = dict(
        imagenet_1k=dict(s3=cache["test"]["s3"], zA=cache["test"]["zA"], labels=cache["test"]["labels"]),
        cifar100_1k=dict(s3=s3_cif, zA=z_cif, labels=np.zeros(len(z_cif), dtype=np.int64)),
        docs_285=dict(s3=s3_doc, zA=z_doc, labels=np.zeros(len(z_doc), dtype=np.int64)),
        shifted_1k=dict(s3=s3_shf, zA=z_shf, labels=cache["test"]["labels"]),
    )
    evs = {}
    for sn, sd in suites.items():
        ev = FastExactStage4Evaluator(A, sd, dev="cpu")
        assert ev.identity_max_kl < 1e-4
        evs[sn] = ev
    return suites, evs


@torch.no_grad()
def job_test_from_s3(A, m, s3_t, D, K, spatial_mode="all"):
    """Compute exact kept-neuron drift & job takeover from cached s3 (all 7x7, interior 5x5, or border ring)."""
    bA, bM = A.layer4[0], m.layer4[0]
    K_t = torch.as_tensor(K, dtype=torch.long)
    D_t = torch.as_tensor(D, dtype=torch.long)

    # Spatial mask on 7x7
    mask = torch.ones((7, 7), dtype=torch.bool)
    if spatial_mode == "interior":
        mask[:] = False
        mask[1:6, 1:6] = True
    elif spatial_mode == "border":
        mask[1:6, 1:6] = False
    flat_idx = torch.where(mask.reshape(-1))[0]

    acc = None
    drift_num, drift_den = 0.0, 0.0
    n_use = min(500, len(s3_t))
    for i in range(0, n_use, 100):
        xb = s3_t[i:i + 100].float()
        fa = F.relu(bA.bn1(bA.conv1(xb))).flatten(2)[:, :, flat_idx]  # (B, 512, M)
        fm = F.relu(bM.bn1(bM.conv1(xb))).flatten(2)[:, :, flat_idx]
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
    self_c = ((acc["PQ"] / N - acc["sP"] * acc["sQ"] / N ** 2) / (dP * dQ)).numpy()
    cQR = ((acc["QR"] / N - torch.outer(acc["sQ"], acc["sR"]) / N ** 2) / torch.outer(dQ, dR)).numpy()
    cPR = ((acc["PR"] / N - torch.outer(acc["sP"], acc["sR"]) / N ** 2) / torch.outer(dP, dR)).numpy()
    take = cQR.max(1) - cPR.max(1)
    return dict(
        rel_l2_drift=round(math.sqrt(drift_num / max(drift_den, 1e-12)), 4),
        self_corr_median=round(float(np.median(self_c)), 4),
        self_corr_p10=round(float(np.percentile(self_c, 10)), 4),
        self_corr_min=round(float(np.min(self_c)), 4),
        takeover_max=round(float(np.max(take)), 4),
        takeover_p95=round(float(np.percentile(take, 95)), 4),
        n_takeover_gt_01=int(np.sum(take > 0.10)),
        n_takeover_gt_02=int(np.sum(take > 0.20)),
        n_self_lt_09=int(np.sum(self_c < 0.90)),
        frac_self_lt_09=round(float(np.mean(self_c < 0.90)), 4),
    )


def load_graft(m_base, ckpt_sd, D, prefixes):
    m = copy.deepcopy(m_base).eval()
    sd = m.state_dict()
    for k, v in ckpt_sd.items():
        if any(k.startswith(pref) for pref in prefixes):
            sd[k] = v.to(dtype=sd[k].dtype, device=sd[k].device)
    m.load_state_dict(sd)
    apply_deleted_mask_(m, torch.as_tensor(D, dtype=torch.long))
    assert verify_deleted_zero(m, D) == 0.0
    return m


def main():
    t0 = time.time()
    torch.set_grad_enabled(False)
    A = S4.load_A().eval()
    bundle = torch.load(os.path.join(OUT_DIR, "s17_bundle.pt"), map_location="cpu", weights_only=False)
    props = torch.load(os.path.join(CLEAN, "neurons/out/s15/cache_prop.pt"), map_location="cpu", weights_only=False)
    G_real = CC.build_master_gram(props["real"]["a40"], props["real"]["s3"])
    G_cif = torch.load(os.path.join(OUT_DIR, "G_cifar.pt"), map_location="cpu", weights_only=False)["G_master"]

    print("Caching frozen Stage-3 features across all 4 suites...", flush=True)
    suites, evs = build_cached_4suites(A, bundle)
    print(f"  Cached all 4 suites in {time.time()-t0:.1f}s", flush=True)

    snames = ("imagenet_1k", "cifar100_1k", "docs_285", "shifted_1k")
    out_cuts = {}

    for cn in ("n192", "w50p_40", "n384"):
        p_net = os.path.join(CKPT_DIR, f"{cn}_FreeAllS4_from_NetS1.pt")
        if not os.path.exists(p_net):
            continue
        cpack = bundle["cuts"][cn]
        D, K = cpack["D"], cpack["K"]
        cfg = CC.CutConfig(D=D, K=K, name=cn)
        Z = make_Z(A, D)
        m_NetS1 = make_NetS1(A, cpack)
        m_RealS1, _ = CC.apply_cut_config(A, G_real, cfg, ridge_K=1e-2, has_X=True, ridge_X=5e-2)
        m_CifS1, _ = CC.apply_cut_config(A, G_cif, cfg, ridge_K=1e-2, has_X=True, ridge_X=5e-2)

        sd_net = torch.load(p_net, map_location="cpu", weights_only=False)
        sd_Z = torch.load(os.path.join(CKPT_DIR, f"{cn}_FreeAllS4_from_Z.pt"), map_location="cpu", weights_only=False)
        sd_rnd = torch.load(os.path.join(CKPT_DIR, f"{cn}_FreeAllS4_from_RandLayer.pt"), map_location="cpu", weights_only=False)

        m_bNet = load_graft(A, sd_net, D, ("layer4.", "fc."))
        m_bZ = load_graft(A, sd_Z, D, ("layer4.", "fc."))
        m_bRnd = load_graft(A, sd_rnd, D, ("layer4.", "fc."))

        # Component grafts of FreeAllS4_from_NetS1 onto NetS1!
        g_W = load_graft(m_NetS1, sd_net, D, ("layer4.0.conv2", "layer4.0.bn2", "layer4.0.downsample"))
        g_R = load_graft(m_NetS1, sd_net, D, ("layer4.0.conv1", "layer4.0.bn1"))
        g_D = load_graft(m_NetS1, sd_net, D, ("layer4.1.", "fc."))
        g_WR = load_graft(m_NetS1, sd_net, D, ("layer4.0.",))
        g_WD = load_graft(m_NetS1, sd_net, D, ("layer4.0.conv2", "layer4.0.bn2", "layer4.0.downsample", "layer4.1.", "fc."))

        models = dict(
            NetS1=m_NetS1,
            RealS1=m_RealS1,
            CifarS1=m_CifS1,
            FreeAllS4_NetS1=m_bNet,
            FreeAllS4_Z=m_bZ,
            FreeAllS4_Rand=m_bRnd,
            graft_W_only=g_W,
            graft_R_only=g_R,
            graft_Down_only=g_D,
            graft_W_plus_R=g_WR,
            graft_W_plus_Down=g_WD,
        )

        z_kls = {}
        for sn in snames:
            _, kl_z = evs[sn].eval_model(Z, K=K)
            z_kls[sn] = kl_z

        scores = {}
        kls_map = {}
        for mname, mm in models.items():
            scores[mname] = {}
            kls_map[mname] = {}
            for sn in snames:
                r, kl = evs[sn].eval_model(mm, kl_Z=z_kls[sn], K=K)
                scores[mname][sn] = dict(rec=round(r["rec_all"], 5), kl=round(r["kl"], 6), top1=round(r["top1"], 4))
                kls_map[mname][sn] = kl

        # Paired bootstraps for key falsification questions (across all 4 suites!)
        boots = {}
        for bname, ma, mb in (
            ("F2_NetS1_vs_Z", "FreeAllS4_NetS1", "FreeAllS4_Z"),
            ("F2_NetS1_vs_Rand", "FreeAllS4_NetS1", "FreeAllS4_Rand"),
            ("F4_FreeAllS4_vs_NetS1", "FreeAllS4_NetS1", "NetS1"),
            ("F4_FreeAllS4_vs_RealS1", "FreeAllS4_NetS1", "RealS1"),
            ("F1_Full_vs_W_plus_Down", "FreeAllS4_NetS1", "graft_W_plus_Down"),
            ("F1_Full_vs_W_only", "FreeAllS4_NetS1", "graft_W_only"),
        ):
            boots[bname] = {sn: S4.paired_boot_diff(kls_map[ma][sn], kls_map[mb][sn], z_kls[sn]) for sn in snames}

        # Kept-neuron drift & job takeover (ImageNet & CIFAR-100, split by All / Interior 5x5 / Border Ring!)
        jobs = {}
        for mname, mm in (("FreeAllS4_NetS1", m_bNet), ("FreeAllS4_Z", m_bZ), ("FreeAllS4_Rand", m_bRnd)):
            jobs[mname] = {}
            for dname, s3_d in (("imagenet", suites["imagenet_1k"]["s3"]), ("cifar100", suites["cifar100_1k"]["s3"])):
                jobs[mname][dname] = {
                    sm: job_test_from_s3(A, mm, s3_d, D, K, spatial_mode=sm)
                    for sm in ("all", "interior", "border")
                }

        out_cuts[cn] = dict(n_deleted=len(D), scores=scores, bootstraps=boots, job_test=jobs)
        print(f"\n=== CUT {cn} (deleted={len(D)}) ===", flush=True)
        for mname in ("NetS1", "RealS1", "CifarS1", "graft_W_only", "graft_R_only", "graft_Down_only",
                      "graft_W_plus_R", "graft_W_plus_Down", "FreeAllS4_NetS1", "FreeAllS4_Z", "FreeAllS4_Rand"):
            sc = scores[mname]
            print(
                f"  {mname:<19} | ImgNet={sc['imagenet_1k']['rec']*100:6.2f}% "
                f"| CIFAR={sc['cifar100_1k']['rec']*100:6.2f}% "
                f"| Docs={sc['docs_285']['rec']*100:6.2f}% "
                f"| Shift={sc['shifted_1k']['rec']*100:6.2f}%",
                flush=True,
            )
        j_in = jobs["FreeAllS4_NetS1"]["imagenet"]
        j_cf = jobs["FreeAllS4_NetS1"]["cifar100"]
        print(
            f"  Kept-neuron drift (FreeAllS4_NetS1): "
            f"ImgNet all(drift={j_in['all']['rel_l2_drift']*100:.1f}%, self_med={j_in['all']['self_corr_median']}, take>0.1={j_in['all']['n_takeover_gt_01']}/{len(K)}) "
            f"int(drift={j_in['interior']['rel_l2_drift']*100:.1f}%, self_med={j_in['interior']['self_corr_median']}) "
            f"brd(drift={j_in['border']['rel_l2_drift']*100:.1f}%, self_med={j_in['border']['self_corr_median']}) | "
            f"CIFAR all(drift={j_cf['all']['rel_l2_drift']*100:.1f}%, self_med={j_cf['all']['self_corr_median']}, take>0.1={j_cf['all']['n_takeover_gt_01']}/{len(K)})",
            flush=True,
        )

    out_path = os.path.join(OUT_DIR, "exp3b_barb_autopsy.json")
    json.dump(dict(cuts=out_cuts, elapsed_sec=round(time.time() - t0, 1)), open(out_path, "w"), indent=1)
    print(f"\nSaved {out_path} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

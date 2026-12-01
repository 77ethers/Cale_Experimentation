"""Session 17, Phase 2 Prep (Mac): Build 4-Suite Benchmark, Cross-Dataset CIFAR Map, & Compact Cluster Bundle.

1. Builds 3 never-trained-on external test suites + 1 disjoint CIFAR-100 train diagnostic map:
   - `test_1k`:         1,000 ImageNet test photos (exact s4_common split)
   - `ood_cifar100_1k`: 1,000 class-balanced CIFAR-100 test images (10/class, bicubic -> 224x224)
   - `ood_docs_285`:    285 mixed real-world docs/text/non-ImageNet images from `data/images/`
   - `ood_shifted_1k`:  color-channel-rotated (RGB->GBR) + gamma-0.65 stress test of `test_1k`
   - `G_cifar`:         4865x4865 master Gram built from 1,000 DISJOINT CIFAR-100 train images
2. Evaluates Z, NetS1 (zero-photo), RealS1 (ImageNet balanced), and CifarS1 (foreign CIFAR-100 map)
   across ALL 5 cuts (n11, n64, n192, w50p_40, n384) and ALL 4 test suites at 0.00% kept drift.
3. Audits co-firing map fidelity between G_net, G_real, and G_cifar (measuring the cross-dataset
   invariant wiring bar!).
4. Saves compact portable cluster bundle `s17_bundle.pt` (<45 MiB, well under 90 MiB tunnel cap)
   containing OOD suites, exact row indices, NetS1 starting deltas + per-child bases, and Mac
   reference KLs for step-0 assertion on remote GPUs.

Outputs:
  research/clean/neurons/out/s17/exp1_zero_training_4suites.json
  research/clean/neurons/out/s17/s17_bundle.pt
  research/clean/neurons/out/s17/G_cifar.pt
"""
import io
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

CLEAN = "/Users/shonusengupta/Cale_Experimentation/research/clean"
ROOT = "/Users/shonusengupta/Cale_Experimentation"
for p in ("neurons/s10", "neurons/s11", "neurons/s12", "neurons/s13", "neurons/s14", "neurons/s15", "neurons/s16",
          "neuron/coarse", "distill"):
    full = os.path.join(CLEAN, p)
    if full not in sys.path:
        sys.path.insert(0, full)

import s4_common as S4  # noqa: E402
import cut_config as CC  # noqa: E402
import s15_spatial_prop as SP  # noqa: E402
from exp1_pure_weight_spatial_3x3 import FastExactStage4Evaluator  # noqa: E402
from exp1_dissect_trained_vs_calc import verify_deleted_zero  # noqa: E402
from exp2_network_only_mapping import _audit_fidelity  # noqa: E402
import r18  # noqa: E402
from train_whole import split as split_fn  # noqa: E402

OUT_DIR = os.path.join(CLEAN, "neurons/out/s17")
os.makedirs(OUT_DIR, exist_ok=True)
DEV = "cpu"

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def apply_color_shift(x_u8_nchw):
    """Deterministic stress transform breaking ImageNet RGB/color coincidences:
    RGB -> GBR channel permutation + gamma=0.65 contrast shift -> ImageNet normalized float32.
    """
    x = x_u8_nchw[:, [1, 2, 0], :, :].float() / 255.0
    x = x.clamp(1e-6, 1.0).pow(0.65)
    return (x - MEAN) / STD


def cifar_u8_to_norm224(x_u8_nhwc):
    """(N, 32, 32, 3) uint8 -> (N, 3, 224, 224) bicubic ImageNet-normalized float32."""
    x = torch.from_numpy(np.ascontiguousarray(x_u8_nhwc)).permute(0, 3, 1, 2).float() / 255.0
    x = F.interpolate(x, size=(224, 224), mode="bicubic", align_corners=False, antialias=True).clamp(0.0, 1.0)
    return (x - MEAN) / STD


def load_docs_285():
    """Load all 285 mixed docs/text/non-ImageNet images from data/images/ -> JPEG bytes + normalized tensor."""
    img_dir = os.path.join(ROOT, "data/images")
    fnames = sorted(f for f in os.listdir(img_dir) if f.lower().endswith((".png", ".jpg", ".jpeg")))
    jpegs = []
    tensors = []
    for fn in fnames:
        im = Image.open(os.path.join(img_dir, fn)).convert("RGB")
        w, h = im.size
        s = 256.0 / min(w, h)
        im = im.resize((max(256, round(w * s)), max(256, round(h * s))), Image.BICUBIC)
        w, h = im.size
        l, t = (w - 224) // 2, (h - 224) // 2
        im = im.crop((l, t, l + 224, t + 224))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=92)
        jb = buf.getvalue()
        jpegs.append(jb)
        # Decode back from the exact stored JPEG bytes so Mac and cluster match bit-for-bit!
        im_dec = Image.open(io.BytesIO(jb)).convert("RGB")
        arr = np.asarray(im_dec, dtype=np.uint8).copy()
        tensors.append(torch.from_numpy(arr).permute(2, 0, 1))
    x_u8 = torch.stack(tensors, dim=0)
    x_norm = (x_u8.float() / 255.0 - MEAN) / STD
    return fnames, jpegs, x_norm


def pick_balanced_cifar(x_all, y_all, n_per_class=10, seed=1701):
    rng = np.random.default_rng(seed)
    idx = []
    for c in range(100):
        wc = np.where(y_all == c)[0]
        pick = rng.choice(wc, size=n_per_class, replace=False)
        idx.append(np.sort(pick))
    idx = np.concatenate(idx)
    return np.ascontiguousarray(x_all[idx]), y_all[idx].astype(np.int64)


@torch.no_grad()
def extract_s3_a40_zA(A, x_norm, bs=64):
    A.eval()
    s3_l, a40_l, z_l = [], [], []
    b0 = A.layer4[0]
    for i in range(0, len(x_norm), bs):
        xb = x_norm[i:i + bs].float()
        s3 = A.layer3(A.layer2(A.layer1(A.maxpool(A.relu(A.bn1(A.conv1(xb)))))))
        a40 = F.relu(b0.bn1(b0.conv1(s3)))
        h = A.layer4(s3)
        z = A.fc(torch.flatten(A.avgpool(h), 1))
        s3_l.append(s3.half().cpu())
        a40_l.append(a40.half().cpu())
        z_l.append(z.float().cpu())
    return torch.cat(s3_l), torch.cat(a40_l), torch.cat(z_l)


def main():
    t0 = time.time()
    torch.set_grad_enabled(False)
    A = S4.load_A().eval()
    cuts = S4.get_cuts()
    cache = S4.load_or_build_cache()

    # Load existing locked zero-photo Gram and balanced ImageNet real Gram
    net_pack = torch.load(os.path.join(CLEAN, "neurons/out/s16/best_netonly_master_gram.pt"),
                          map_location="cpu", weights_only=False)
    G_net = net_pack["G_master"]
    net_cfg = net_pack["cfg"]
    print(f"Loaded G_net ({net_cfg}) in {time.time()-t0:.1f}s", flush=True)

    props = torch.load(os.path.join(CLEAN, "neurons/out/s15/cache_prop.pt"), map_location="cpu", weights_only=False)
    G_real = CC.build_master_gram(props["real"]["a40"], props["real"]["s3"])
    st_real = SP.compute_empirical_spatial_moments_from_tensors(props["real"]["s3"], props["real"]["a40"])
    # Also load G_net stats from s16 exp2b JSON or compute quick fidelity vs G_cifar
    print(f"Built G_real in {time.time()-t0:.1f}s", flush=True)

    # 1) Build CIFAR-100 test suite (1,000) + disjoint CIFAR-100 train diagnostic map (1,000)
    c100 = np.load(os.path.join(CLEAN, "hf/cifar100/cifar100.npz"))
    cif_te_u8, cif_te_y = pick_balanced_cifar(c100["x_test"], c100["fine_test"], n_per_class=10, seed=1701)
    cif_tr_u8, _ = pick_balanced_cifar(c100["x_train"], c100["fine_train"], n_per_class=10, seed=1702)

    print("Forwarding CIFAR-100 train (1,000) for G_cifar & CIFAR-100 test (1,000)...", flush=True)
    x_cif_tr = cifar_u8_to_norm224(cif_tr_u8)
    s3_cif_tr, a40_cif_tr, _ = extract_s3_a40_zA(A, x_cif_tr)
    G_cifar = CC.build_master_gram(a40_cif_tr, s3_cif_tr)
    st_cifar = SP.compute_empirical_spatial_moments_from_tensors(s3_cif_tr, a40_cif_tr)
    torch.save(dict(G_master=G_cifar, M2_A=st_cifar["M2_A"], Cov_A=st_cifar["Cov_A"],
                    Cov_X=st_cifar["Cov_X"], Cov_AX=st_cifar["Cov_AX"]),
               os.path.join(OUT_DIR, "G_cifar.pt"))

    x_cif_te = cifar_u8_to_norm224(cif_te_u8)
    s3_cif_te, _, zA_cif_te = extract_s3_a40_zA(A, x_cif_te)
    print(f"  CIFAR-100 done ({time.time()-t0:.1f}s)", flush=True)

    # 2) Build Mixed Docs / Text / Non-ImageNet suite (285 images)
    print("Forwarding Mixed Docs/Text/Photos suite (285)...", flush=True)
    doc_names, doc_jpegs, x_docs = load_docs_285()
    s3_docs, _, zA_docs = extract_s3_a40_zA(A, x_docs)
    print(f"  Docs-285 done ({time.time()-t0:.1f}s)", flush=True)

    # 3) Build Color-Shifted / Gamma-0.65 stress test of exact test_1k rows
    print("Forwarding Color-Shifted stress suite (1,000)...", flush=True)
    ph = r18.net.Photos("read")
    test_rows = cache["test"]["rows"]
    held_rows = cache["held"]["rows"]
    raw_te_u8 = torch.from_numpy(ph.raw(test_rows).copy()).permute(0, 3, 1, 2)  # (1000, 3, 224, 224) uint8
    x_shift = apply_color_shift(raw_te_u8)
    s3_shift, _, zA_shift = extract_s3_a40_zA(A, x_shift)
    print(f"  Color-Shifted done ({time.time()-t0:.1f}s)", flush=True)

    # 4) Cross-dataset map fidelity audit: how closely does CIFAR-100 match ImageNet vs G_net?
    fid_cifar_vs_real = _audit_fidelity(st_cifar, st_real)
    # Extract M2/Cov from G_net directly for apples-to-apples fidelity against BOTH G_real and G_cifar
    def _gram_to_m2_cov(G):
        # Center-tap (tap=4) 512x512 block for M2_A and Cov_A
        idx_c = np.arange(512) * 9 + 4
        idx_x = np.arange(512 * 9, 512 * 9 + 256)
        mA = G[idx_c, -1]
        mX = G[idx_x, -1]
        M2_A = G[np.ix_(idx_c, idx_c)]
        Cov_A = M2_A - np.outer(mA, mA)
        Cov_X = G[np.ix_(idx_x, idx_x)] - np.outer(mX, mX)
        Cov_AX = G[np.ix_(idx_c, idx_x)] - np.outer(mA, mX)
        # Lag (0,1) = center tap 4 vs right tap 5
        idx_r = np.arange(512) * 9 + 5
        lag01 = G[np.ix_(idx_c, idx_r)]
        M2_lags = np.zeros((5, 5, 512, 512), dtype=np.float64)
        M2_lags[2, 3] = lag01
        return dict(M2_A=M2_A, Cov_A=Cov_A, Cov_X=Cov_X, Cov_AX=Cov_AX, M2_A_lags=M2_lags)

    st_net = _gram_to_m2_cov(G_net)
    fid_net_vs_real = _audit_fidelity(st_net, st_real)
    fid_net_vs_cifar = _audit_fidelity(st_net, st_cifar)
    print(f"\nMap Fidelity Audit:", flush=True)
    print(f"  G_cifar vs G_real : M2_cos={fid_cifar_vs_real['M2_cos']} M2_off_r={fid_cifar_vs_real['M2_off_r']} Cov_off_r={fid_cifar_vs_real['Cov_off_r']} top50={fid_cifar_vs_real['top50_subspace_cos']}", flush=True)
    print(f"  G_net   vs G_real : M2_cos={fid_net_vs_real['M2_cos']} M2_off_r={fid_net_vs_real['M2_off_r']} Cov_off_r={fid_net_vs_real['Cov_off_r']} top50={fid_net_vs_real['top50_subspace_cos']}", flush=True)
    print(f"  G_net   vs G_cifar: M2_cos={fid_net_vs_cifar['M2_cos']} M2_off_r={fid_net_vs_cifar['M2_off_r']} Cov_off_r={fid_net_vs_cifar['Cov_off_r']} top50={fid_net_vs_cifar['top50_subspace_cos']}", flush=True)

    # 5) Build exact Stage-4 evaluators for all 4 suites + identity verification!
    suites = dict(
        imagenet_1k=dict(s3=cache["test"]["s3"], zA=cache["test"]["zA"], labels=cache["test"]["labels"]),
        cifar100_1k=dict(s3=s3_cif_te, zA=zA_cif_te, labels=np.zeros(len(zA_cif_te), dtype=np.int64)),
        docs_285=dict(s3=s3_docs, zA=zA_docs, labels=np.zeros(len(zA_docs), dtype=np.int64)),
        shifted_1k=dict(s3=s3_shift, zA=zA_shift, labels=cache["test"]["labels"]),
    )
    evs = {}
    id_checks = {}
    for sname, sdict in suites.items():
        ev = FastExactStage4Evaluator(A, sdict, dev=DEV)
        assert ev.identity_max_kl < 1e-4, f"Identity failed on {sname}: {ev.identity_max_kl}"
        evs[sname] = ev
        id_checks[sname] = round(float(ev.identity_max_kl), 7)
    print(f"All 4 suite identity checks PASSED: {id_checks}", flush=True)

    # 6) Score Z, NetS1, RealS1, CifarS1 across all 5 cuts & all 4 suites + pack cluster starts!
    cut_names = ("n11", "n64", "n192", "w50p_40", "n384")
    results = {}
    bundle_cuts = {}
    for cn in cut_names:
        D, K = cuts[cn]["D"], cuts[cn]["K"]
        cfg = CC.CutConfig(D=D, K=K, name=cn)
        Z = S4.delete_layer40(A, D)

        bm_net, info_net = CC.apply_cut_config(A, G_net, cfg, ridge_K=net_cfg["rK"], has_X=True, ridge_X=net_cfg["rX"])
        bases_net = CC.extract_per_child_joint_bases(A, G_net, cfg, ridge_K=net_cfg["rK"], has_X=True, ridge_X=net_cfg["rX"])
        bm_real, _ = CC.apply_cut_config(A, G_real, cfg, ridge_K=1e-2, has_X=True, ridge_X=5e-2)
        bm_cif, _ = CC.apply_cut_config(A, G_cifar, cfg, ridge_K=1e-2, has_X=True, ridge_X=5e-2)

        for bm in (bm_net, bm_real, bm_cif):
            assert verify_deleted_zero(bm, D) == 0.0

        row = dict(n_deleted=len(D), suites={})
        ref_kls = {}
        for sname, ev in evs.items():
            rZ, kl_Z = ev.eval_model(Z, K=K)
            rN, kl_N = ev.eval_model(bm_net, kl_Z=kl_Z, K=K)
            rR, kl_R = ev.eval_model(bm_real, kl_Z=kl_Z, K=K)
            rC, kl_C = ev.eval_model(bm_cif, kl_Z=kl_Z, K=K)
            assert rN["kept_l40_drift"] == 0.0
            row["suites"][sname] = dict(
                Z_kl=round(rZ["kl"], 6),
                NetS1=dict(rec=round(rN["rec_all"], 5), kl=round(rN["kl"], 6)),
                RealS1=dict(rec=round(rR["rec_all"], 5), kl=round(rR["kl"], 6)),
                CifarS1=dict(rec=round(rC["rec_all"], 5), kl=round(rC["kl"], 6)),
                boot_Net_vs_Cifar=S4.paired_boot_diff(kl_N, kl_C, kl_Z),
                boot_Real_vs_Net=S4.paired_boot_diff(kl_R, kl_N, kl_Z),
            )
            ref_kls[sname] = dict(Z=float(rZ["kl"]), NetS1=float(rN["kl"]), RealS1=float(rR["kl"]), CifarS1=float(rC["kl"]))

        results[cn] = row
        # Store compact float32/float16 starting deltas + bases for GPU cluster (keeps bundle small!)
        bundle_cuts[cn] = dict(
            D=D,
            K=K,
            dW2_K=torch.from_numpy(info_net["dW2_K"].astype(np.float32)),
            dSKIP=torch.from_numpy(info_net["dSKIP"].astype(np.float32)),
            d_bn2_bias=torch.from_numpy(info_net["d_bn2_bias"].astype(np.float32)),
            bases=dict(
                B_K_mat=torch.from_numpy(bases_net["B_K_mat"].astype(np.float16)),
                B_X_mat=torch.from_numpy(bases_net["B_X_mat"].astype(np.float16)),
                child_bias=torch.from_numpy(bases_net["child_bias"].astype(np.float32)),
                W2_D_flat=torch.from_numpy(bases_net["W2_D_flat"].astype(np.float32)),
                s2_np=torch.from_numpy(bases_net["s2_np"].astype(np.float32)),
                nK=int(bases_net["nK"]),
                nD=int(bases_net["nD"]),
            ),
            ref_kls=ref_kls,
        )
        print(
            f"  {cn:<8} | ImgNet: Net={row['suites']['imagenet_1k']['NetS1']['rec']*100:5.1f}% Cif={row['suites']['imagenet_1k']['CifarS1']['rec']*100:5.1f}% Real={row['suites']['imagenet_1k']['RealS1']['rec']*100:5.1f}% "
            f"| CIFAR: Net={row['suites']['cifar100_1k']['NetS1']['rec']*100:5.1f}% Cif={row['suites']['cifar100_1k']['CifarS1']['rec']*100:5.1f}% Real={row['suites']['cifar100_1k']['RealS1']['rec']*100:5.1f}% "
            f"| Docs: Net={row['suites']['docs_285']['NetS1']['rec']*100:5.1f}% Cif={row['suites']['docs_285']['CifarS1']['rec']*100:5.1f}% Real={row['suites']['docs_285']['RealS1']['rec']*100:5.1f}% "
            f"| Shift: Net={row['suites']['shifted_1k']['NetS1']['rec']*100:5.1f}% Cif={row['suites']['shifted_1k']['CifarS1']['rec']*100:5.1f}% Real={row['suites']['shifted_1k']['RealS1']['rec']*100:5.1f}%",
            flush=True,
        )

    # Save portable cluster bundle (compact: <45 MiB!)
    bundle_path = os.path.join(OUT_DIR, "s17_bundle.pt")
    torch.save(dict(
        held_rows=np.asarray(held_rows, dtype=np.int64),
        test_rows=np.asarray(test_rows, dtype=np.int64),
        ood_cifar100_u8=cif_te_u8,
        ood_docs_jpegs=doc_jpegs,
        ood_docs_names=doc_names,
        cuts=bundle_cuts,
        net_cfg=net_cfg,
    ), bundle_path)
    sz_mb = os.path.getsize(bundle_path) / (1024 * 1024)
    print(f"\nSaved portable cluster bundle {bundle_path}: {sz_mb:.2f} MiB (limit 90 MiB)", flush=True)
    assert sz_mb < 85.0, f"Bundle too large for relay tunnel: {sz_mb:.2f} MiB"

    out = dict(
        identity_checks=id_checks,
        map_fidelity=dict(
            cifar_vs_imagenet=fid_cifar_vs_real,
            netonly_vs_imagenet=fid_net_vs_real,
            netonly_vs_cifar=fid_net_vs_cifar,
        ),
        cuts=results,
        bundle_mib=round(sz_mb, 2),
        elapsed_sec=round(time.time() - t0, 1),
    )
    out_path = os.path.join(OUT_DIR, "exp1_zero_training_4suites.json")
    json.dump(out, open(out_path, "w"), indent=1)
    print(f"Saved {out_path} in {out['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()

"""Session 17, Phase 3 (Mac): Unconstrained Component-Grafting Autopsy, Paired Bootstrap CIs & Pair-Error Map.

Runs locally on Mac (~2 min) after pulling `s17_out` results & checkpoints from remote GPUs into
`research/clean/neurons/out/s17/cluster/`.

Produces:
  1. Full 3-Bar x 4-Suite summary table with paired bootstrap 95% CIs for Falsification Tests F1-F4
     (including optimizer showdown summary: AdamW vs. L-BFGS vs. Muon, doubling checks, train-vs-held gap,
      and kept-neuron drift & job takeover on both ImageNet and CIFAR-100).
  2. Component-Grafting Autopsy of `FreeAllS4_from_NetS1` and `FreeWhole_from_NetS1` onto `NetS1`:
     separately grafts (a) writes+shortcut, (b) incoming reads, (c) downstream layer4.1+fc, and
     (d) early trunk layers 0-3, evaluating each graft on ALL 4 test suites (ImageNet, CIFAR-100,
     Mixed Docs/Text, Color-Shifted).
  3. Cross-Dataset Universal Pair-Error Autopsy (blueprint for Phase 4 deterministic wiring math):
     compares `G_net` vs. cross-dataset invariant co-firing (`G_real` & `G_cifar`), stratifying
     worst-error pairs by 1-hop parent overlap, 2-hop grandparent overlap, spatial coupling, and
     twin vs. rival sign.

Output: research/clean/neurons/out/s17/exp3_unconstrained_and_pair_autopsy.json
"""
import copy
import json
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
from train_s17_cluster import (  # noqa: E402
    apply_color_shift,
    apply_deleted_mask_,
    cifar_u8_to_norm224,
    decode_doc_jpegs,
    eval_logits_full,
    kl_rows,
    make_NetS1,
    make_Z,
    verify_deleted_zero,
)
import r18  # noqa: E402

OUT_DIR = os.path.join(CLEAN, "neurons/out/s17")
CLUSTER_DIR = os.path.join(OUT_DIR, "cluster")
DEV = "cpu"


def load_4_eval_suites(bundle, A):
    ph = r18.net.Photos("read")
    test_rows = bundle["test_rows"]
    test_x = torch.cat([ph.tensor(test_rows[i:i + 500]).float() for i in range(0, len(test_rows), 500)])
    raw_te_u8 = torch.from_numpy(ph.raw(test_rows).copy()).permute(0, 3, 1, 2)
    shift_x = apply_color_shift(raw_te_u8)
    cifar_x = cifar_u8_to_norm224(bundle["ood_cifar100_u8"])
    docs_x = decode_doc_jpegs(bundle["ood_docs_jpegs"])

    suites = dict(
        imagenet_1k=dict(x=test_x),
        cifar100_1k=dict(x=cifar_x),
        docs_285=dict(x=docs_x),
        shifted_1k=dict(x=shift_x),
    )
    with torch.no_grad():
        for sn, sd in suites.items():
            sd["zA"] = eval_logits_full(A, sd["x"], bs=128)
    return suites


def graft_and_eval(A, m_base, ckpt_sd, D, K, suites, z_kls, groups):
    """Graft specified parameter prefixes from ckpt_sd onto a copy of m_base and grade all 4 suites."""
    m = copy.deepcopy(m_base).eval()
    sd = m.state_dict()
    for k, v in ckpt_sd.items():
        if any(k.startswith(pref) for pref in groups):
            sd[k] = v.to(dtype=sd[k].dtype, device=sd[k].device)
    m.load_state_dict(sd)
    apply_deleted_mask_(m, torch.as_tensor(D, dtype=torch.long))
    assert verify_deleted_zero(m, D) == 0.0
    out = {}
    with torch.no_grad():
        for sn, sdict in suites.items():
            z = eval_logits_full(m, sdict["x"], bs=128)
            kl = kl_rows(sdict["zA"], z).numpy().astype(np.float64)
            rec = float(1.0 - kl.mean() / max(z_kls[sn].mean(), 1e-12))
            out[sn] = dict(rec=round(rec, 5), kl=round(float(kl.mean()), 6))
    return out


def pair_error_autopsy(A):
    """Analyze which exact cross-dataset universal neuron pairs G_net misses vs (G_real & G_cifar)."""
    net_pack = torch.load(os.path.join(CLEAN, "neurons/out/s16/best_netonly_master_gram.pt"),
                          map_location="cpu", weights_only=False)
    G_net = net_pack["G_master"]
    props = torch.load(os.path.join(CLEAN, "neurons/out/s15/cache_prop.pt"), map_location="cpu", weights_only=False)
    G_real = CC.build_master_gram(props["real"]["a40"], props["real"]["s3"])
    G_cif = torch.load(os.path.join(OUT_DIR, "G_cifar.pt"), map_location="cpu", weights_only=False)["G_master"]

    def _center_corr(G):
        idx_c = np.arange(512) * 9 + 4
        m = G[idx_c, -1]
        C = G[np.ix_(idx_c, idx_c)] - np.outer(m, m)
        sd = np.sqrt(np.maximum(np.diag(C), 1e-12))
        R = C / np.outer(sd, sd)
        np.fill_diagonal(R, 0.0)
        return R, C, m

    R_net, C_net, _ = _center_corr(G_net)
    R_real, C_real, _ = _center_corr(G_real)
    R_cif, C_cif, _ = _center_corr(G_cif)

    iu = np.triu_indices(512, k=1)
    rn, rr, rc = R_net[iu], R_real[iu], R_cif[iu]

    # Universal pairs: agree in sign across ImageNet and CIFAR-100
    same_sign = (np.sign(rr) == np.sign(rc))
    r_univ = np.where(same_sign, np.sign(rr) * np.sqrt(np.abs(rr * rc)), 0.0)
    # ImageNet-only bias magnitude
    r_dom_diff = np.abs(rr - rc)

    # Weight-based 1-hop read similarity (layer4.0.conv1 folded) and 2-hop (through layer3.1.conv2->conv1)
    W = S4.extract_stage4_weights(A)
    R40_flat = W["R40_ker"].reshape(512, -1).astype(np.float64)
    R40_norm = R40_flat / np.maximum(np.linalg.norm(R40_flat, axis=1, keepdims=True), 1e-12)
    sim_1hop_all = (R40_norm @ R40_norm.T)[iu]

    R40_pos = np.maximum(R40_flat, 0.0)
    R40_pos /= np.maximum(np.linalg.norm(R40_pos, axis=1, keepdims=True), 1e-12)
    sim_1hop_pos = (R40_pos @ R40_pos.T)[iu]

    # 2-hop upstream weight similarity: trace layer4.0 reads back through layer3.1 write->read
    b31 = A.layer3[1]
    s31_2, _ = S4.TB._bn_affine(b31.bn2)
    W31_sum = (b31.conv2.weight * s31_2[:, None, None, None]).detach().double().numpy().sum((2, 3))  # (256 out, 256 in)
    s31_1, _ = S4.TB._bn_affine(b31.bn1)
    R31_sum = (b31.conv1.weight * s31_1[:, None, None, None]).detach().double().numpy().sum((2, 3))  # (256 out, 256 in)
    # Effective 2-hop read on layer3.0 output (512, 256): R40_sum @ (I + W31_sum @ R31_sum)
    R40_s = W["R40_sum"].astype(np.float64)
    E2 = R40_s @ (W31_sum @ R31_sum)
    E2 /= np.maximum(np.linalg.norm(E2, axis=1, keepdims=True), 1e-12)
    sim_2hop = (E2 @ E2.T)[iu]

    # Stratify error on strong universal twins (r_univ > 0.15) vs strong universal rivals (r_univ < -0.05) vs weak
    err_univ = np.abs(rn - r_univ)
    strong_twins = r_univ > 0.15
    strong_rivals = r_univ < -0.05
    inet_only = (np.abs(rr) > 0.15) & (np.abs(rc) < 0.05)

    def _bucket(mask):
        n = int(mask.sum())
        if n == 0:
            return dict(count=0)
        return dict(
            count=n,
            mean_r_real=round(float(rr[mask].mean()), 4),
            mean_r_cifar=round(float(rc[mask].mean()), 4),
            mean_r_net=round(float(rn[mask].mean()), 4),
            mean_abs_err_vs_univ=round(float(err_univ[mask].mean()), 4),
            pearson_net_vs_univ=round(float(np.corrcoef(rn[mask], r_univ[mask])[0, 1]), 4) if n > 5 else None,
            mean_1hop_cos=round(float(sim_1hop_all[mask].mean()), 4),
            mean_2hop_cos=round(float(sim_2hop[mask].mean()), 4),
        )

    # Top-20 worst universal pairs that G_net misses
    order_worst = np.argsort(-err_univ * (np.abs(r_univ) > 0.10))[:20]
    worst_pairs = []
    for idx in order_worst:
        i, j = int(iu[0][idx]), int(iu[1][idx])
        worst_pairs.append(dict(
            pair=[i, j],
            r_real=round(float(rr[idx]), 4),
            r_cifar=round(float(rc[idx]), 4),
            r_univ=round(float(r_univ[idx]), 4),
            r_net=round(float(rn[idx]), 4),
            err=round(float(err_univ[idx]), 4),
            sim_1hop=round(float(sim_1hop_all[idx]), 4),
            sim_1hop_pos=round(float(sim_1hop_pos[idx]), 4),
            sim_2hop=round(float(sim_2hop[idx]), 4),
        ))

    # Global correlation of G_net with universal co-firing vs 1-hop vs 2-hop weight similarity
    return dict(
        global_corr_real_vs_cifar=round(float(np.corrcoef(rr, rc)[0, 1]), 4),
        global_corr_net_vs_real=round(float(np.corrcoef(rn, rr)[0, 1]), 4),
        global_corr_net_vs_cifar=round(float(np.corrcoef(rn, rc)[0, 1]), 4),
        global_corr_net_vs_univ=round(float(np.corrcoef(rn, r_univ)[0, 1]), 4),
        global_corr_1hop_vs_univ=round(float(np.corrcoef(sim_1hop_all, r_univ)[0, 1]), 4),
        global_corr_2hop_vs_univ=round(float(np.corrcoef(sim_2hop, r_univ)[0, 1]), 4),
        mean_abs_dom_diff_real_vs_cifar=round(float(r_dom_diff.mean()), 4),
        buckets=dict(
            strong_universal_twins=_bucket(strong_twins),
            strong_universal_rivals=_bucket(strong_rivals),
            imagenet_only_pairs=_bucket(inet_only),
        ),
        top20_worst_universal_pairs=worst_pairs,
    )


def main():
    t0 = time.time()
    torch.set_grad_enabled(False)
    A = S4.load_A().eval()
    bundle = torch.load(os.path.join(OUT_DIR, "s17_bundle.pt"), map_location="cpu", weights_only=False)

    print("=== Phase 3A: Cross-Dataset Universal Pair-Error Autopsy ===", flush=True)
    pair_audit = pair_error_autopsy(A)
    print(
        f"  Global corr: Real-vs-CIFAR={pair_audit['global_corr_real_vs_cifar']} | "
        f"Net-vs-Univ={pair_audit['global_corr_net_vs_univ']} | "
        f"1hop-vs-Univ={pair_audit['global_corr_1hop_vs_univ']} | 2hop-vs-Univ={pair_audit['global_corr_2hop_vs_univ']}",
        flush=True,
    )
    print(f"  Buckets: {json.dumps(pair_audit['buckets'])}", flush=True)

    # Check which cluster cut outputs are present
    cut_names = ("n11", "n64", "n192", "w50p_40", "n384")
    avail = [cn for cn in cut_names if os.path.exists(os.path.join(CLUSTER_DIR, f"res_{cn}.json"))]
    print(f"\n=== Phase 3B: Paired Bootstraps & Component-Grafting Autopsy (cuts={avail}) ===", flush=True)

    suites = load_4_eval_suites(bundle, A) if avail else None
    boot_summary = {}
    graft_summary = {}

    for cn in avail:
        res = json.load(open(os.path.join(CLUSTER_DIR, f"res_{cn}.json")))
        kls = torch.load(os.path.join(CLUSTER_DIR, f"kls_{cn}.pt"), map_location="cpu", weights_only=False)
        z_kls = {sn: v.astype(np.float64) for sn, v in kls["z_kls"].items()}
        b_kls = kls["builds"]

        # Paired bootstrap CIs for Falsification Tests F1-F4 across all 4 suites!
        pairs = [
            ("F3_FreeW_vs_CF", "FreeW_from_NetS1", "CF_only_from_NetS1"),
            ("F1_FreeAllS4_vs_FreeW", "FreeAllS4_from_NetS1", "FreeW_from_NetS1"),
            ("F1_FreeWhole_vs_FreeAllS4", "FreeWhole_from_NetS1", "FreeAllS4_from_NetS1"),
            ("F2_S4_NetS1_vs_Z", "FreeAllS4_from_NetS1", "FreeAllS4_from_Z"),
            ("F2_S4_NetS1_vs_Rand", "FreeAllS4_from_NetS1", "FreeAllS4_from_RandLayer"),
            ("F2_Whole_NetS1_vs_Z", "FreeWhole_from_NetS1", "FreeWhole_from_Z"),
            ("F2_Whole_NetS1_vs_Rand", "FreeWhole_from_NetS1", "FreeWhole_from_RandLayer"),
            ("F4_FreeAllS4_vs_NetS1", "FreeAllS4_from_NetS1", "NetS1"),
            ("F4_FreeW_vs_NetS1", "FreeW_from_NetS1", "NetS1"),
        ]
        b_cut = {}
        for pname, ba, bb in pairs:
            if ba in b_kls and bb in b_kls:
                b_cut[pname] = {
                    sn: S4.paired_boot_diff(b_kls[ba][sn].astype(np.float64), b_kls[bb][sn].astype(np.float64), z_kls[sn])
                    for sn in ("imagenet_1k", "cifar100_1k", "docs_285", "shifted_1k")
                }
        boot_summary[cn] = b_cut

        # Component-grafting autopsy onto NetS1 (if checkpoints pulled!)
        cpack = bundle["cuts"][cn]
        D, K = cpack["D"], cpack["K"]
        m_NetS1 = make_NetS1(A, cpack)
        g_cut = {}

        p_s4 = os.path.join(CLUSTER_DIR, "ckpts", f"{cn}_FreeAllS4_from_NetS1.pt")
        if os.path.exists(p_s4):
            sd_s4 = torch.load(p_s4, map_location="cpu", weights_only=False)
            g_cut["FreeAllS4_grafts"] = dict(
                base_NetS1=res["builds"]["NetS1"]["suites"],
                only_writes_skip=graft_and_eval(A, m_NetS1, sd_s4, D, K, suites, z_kls,
                                                ("layer4.0.conv2", "layer4.0.bn2", "layer4.0.downsample")),
                only_reads_l40=graft_and_eval(A, m_NetS1, sd_s4, D, K, suites, z_kls,
                                              ("layer4.0.conv1", "layer4.0.bn1")),
                only_downstream_l41_fc=graft_and_eval(A, m_NetS1, sd_s4, D, K, suites, z_kls,
                                                      ("layer4.1.", "fc.")),
                full_FreeAllS4=res["builds"]["FreeAllS4_from_NetS1"]["suites"],
            )
            print(
                f"  {cn:<8} FreeAllS4 grafts (ImgNet / CIFAR / Docs): "
                f"Base={g_cut['FreeAllS4_grafts']['base_NetS1']['imagenet_1k']['rec']*100:.1f}/{g_cut['FreeAllS4_grafts']['base_NetS1']['cifar100_1k']['rec']*100:.1f}/{g_cut['FreeAllS4_grafts']['base_NetS1']['docs_285']['rec']*100:.1f} | "
                f"+W={g_cut['FreeAllS4_grafts']['only_writes_skip']['imagenet_1k']['rec']*100:.1f}/{g_cut['FreeAllS4_grafts']['only_writes_skip']['cifar100_1k']['rec']*100:.1f}/{g_cut['FreeAllS4_grafts']['only_writes_skip']['docs_285']['rec']*100:.1f} | "
                f"+R={g_cut['FreeAllS4_grafts']['only_reads_l40']['imagenet_1k']['rec']*100:.1f}/{g_cut['FreeAllS4_grafts']['only_reads_l40']['cifar100_1k']['rec']*100:.1f}/{g_cut['FreeAllS4_grafts']['only_reads_l40']['docs_285']['rec']*100:.1f} | "
                f"+Down={g_cut['FreeAllS4_grafts']['only_downstream_l41_fc']['imagenet_1k']['rec']*100:.1f}/{g_cut['FreeAllS4_grafts']['only_downstream_l41_fc']['cifar100_1k']['rec']*100:.1f}/{g_cut['FreeAllS4_grafts']['only_downstream_l41_fc']['docs_285']['rec']*100:.1f} | "
                f"Full={g_cut['FreeAllS4_grafts']['full_FreeAllS4']['imagenet_1k']['rec']*100:.1f}/{g_cut['FreeAllS4_grafts']['full_FreeAllS4']['cifar100_1k']['rec']*100:.1f}/{g_cut['FreeAllS4_grafts']['full_FreeAllS4']['docs_285']['rec']*100:.1f}",
                flush=True,
            )

        p_wh = os.path.join(CLUSTER_DIR, "ckpts", f"{cn}_FreeWhole_from_NetS1.pt")
        if os.path.exists(p_wh):
            sd_wh = torch.load(p_wh, map_location="cpu", weights_only=False)
            g_cut["FreeWhole_grafts"] = dict(
                only_early_trunk=graft_and_eval(A, m_NetS1, sd_wh, D, K, suites, z_kls,
                                                ("conv1", "bn1", "layer1.", "layer2.", "layer3.")),
                only_stage4_fc=graft_and_eval(A, m_NetS1, sd_wh, D, K, suites, z_kls,
                                              ("layer4.", "fc.")),
                full_FreeWhole=res["builds"]["FreeWhole_from_NetS1"]["suites"],
            )
        graft_summary[cn] = g_cut

    out = dict(
        pair_error_autopsy=pair_audit,
        paired_bootstraps=boot_summary,
        component_grafts=graft_summary,
        cuts_available=avail,
        elapsed_sec=round(time.time() - t0, 1),
    )
    out_path = os.path.join(OUT_DIR, "exp3_unconstrained_and_pair_autopsy.json")
    json.dump(out, open(out_path, "w"), indent=1)
    print(f"\nSaved {out_path} in {out['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()

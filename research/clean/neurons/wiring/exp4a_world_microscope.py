"""Deterministic Wiring Track — Phase 4A: World-Adapter Microscope Autopsy.

Fast local CPU diagnostic (~1-2 min) answering 3 causal questions before launching Phase 4B:
  1. Downstream 5-BN & Output-Head (`fc`) Coherence Audit:
     Compare real ImageNet, CIFAR-100, Mixed Docs, Color-Shifted vs. Phase-3 frozen probes
     (`best_wiring_probes.pt`) through `A.layer4 -> avgpool -> fc` in 100% frozen `A.eval()`.
     Measures exact violations on the 4 downstream BNs skipped in Phase 3 (`layer4.0.bn2`,
     `layer4.0.downsample.1`, `layer4.1.bn1`, `layer4.1.bn2`) plus `fc` entropy, max softmax
     confidence, logit norm, and unique predicted classes (out of 1,000).
  2. Zero-Sample Downstream Co-Read Structural Overlap:
     Measures how strongly downstream weight paths (`conv2/bn2`, `layer4.1`, `fc`) predict
     true universal co-firing (`Ru_in`), strong twins (`twins_r`), strong rivals (`rivals_r`),
     and the top-15 hardest missed interior twin pairs from Phase 1.
  3. Phase-3 Adversarial XOR Impact Check:
     Summarizes the exact twin/rival trajectory across Phase-3 rounds from `exp3_fraig_audit.json`.

Output: research/clean/neurons/out/wiring/exp4a_world_microscope.json
"""
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CLEAN = "/Users/shonusengupta/Cale_Experimentation/research/clean"
for p in ("neurons/s10", "neurons/s11", "neurons/s12", "neurons/s13", "neurons/s14",
          "neurons/s15", "neurons/s16", "neurons/s17", "neurons/wiring", "neuron/coarse", "distill"):
    full = os.path.join(CLEAN, p)
    if full not in sys.path:
        sys.path.insert(0, full)

import s4_common as S4  # noqa: E402
import r18  # noqa: E402
import wiring_io as WIO  # noqa: E402
from train_s17_cluster import apply_color_shift, cifar_u8_to_norm224, decode_doc_jpegs  # noqa: E402
from exp1_wiring_microscope import build_split_grams, corr_from_gram, forward_to_stage4  # noqa: E402
from exp3_fraig_sat_sweep import compute_structural_multihop_candidates, _folded_conv_sum  # noqa: E402

torch.set_grad_enabled(True)
OUT_DIR = os.path.join(CLEAN, "neurons/out/wiring")
os.makedirs(OUT_DIR, exist_ok=True)


class Stage4DownstreamEnvelopeProbe:
    """Measures exact per-layer BN running-stat alignment on ALL 5 Stage-4 BNs + fc logits."""

    def __init__(self, A):
        self.A = A
        self.names = [
            "layer4.0.bn1",
            "layer4.0.bn2",
            "layer4.0.downsample.1",
            "layer4.1.bn1",
            "layer4.1.bn2",
        ]
        self.mods = {
            "layer4.0.bn1": A.layer4[0].bn1,
            "layer4.0.bn2": A.layer4[0].bn2,
            "layer4.0.downsample.1": A.layer4[0].downsample[1],
            "layer4.1.bn1": A.layer4[1].bn1,
            "layer4.1.bn2": A.layer4[1].bn2,
        }

    @torch.no_grad()
    def profile_from_s3(self, s3_t, bs=64):
        """Run s3 through frozen `A.layer4 -> avgpool -> fc` and collect exact pre-BN moments & logits."""
        N = len(s3_t)
        pre_sum = {k: None for k in self.names}
        pre_sq = {k: None for k in self.names}
        pre_cnt = {k: 0 for k in self.names}
        logits_l = []

        handles = []
        for k, mod in self.mods.items():
            def _mk(name):
                def _hook(m, inp):
                    u = inp[0].detach().double()
                    s = u.sum(dim=(0, 2, 3))
                    q = (u * u).sum(dim=(0, 2, 3))
                    c = u.shape[0] * u.shape[2] * u.shape[3]
                    if pre_sum[name] is None:
                        pre_sum[name] = s
                        pre_sq[name] = q
                    else:
                        pre_sum[name] += s
                        pre_sq[name] += q
                    pre_cnt[name] += c
                return _hook
            handles.append(mod.register_forward_pre_hook(_mk(k)))

        try:
            for i in range(0, N, bs):
                xb = s3_t[i:i + bs].float()
                h4 = self.A.layer4(xb)
                pooled = self.A.avgpool(h4).flatten(1)
                logits_l.append(self.A.fc(pooled).float().cpu())
        finally:
            for h in handles:
                h.remove()

        bn_errs = {}
        for k, mod in self.mods.items():
            mu_b = pre_sum[k] / max(pre_cnt[k], 1)
            var_b = (pre_sq[k] / max(pre_cnt[k], 1) - mu_b * mu_b).clamp_min(0.0)
            sd_b = (var_b + mod.eps).sqrt()
            mu_ref = mod.running_mean.detach().double()
            sd_ref = (mod.running_var.detach().double() + mod.eps).sqrt().clamp_min(1e-3)
            l_mu = float(((mu_b - mu_ref) / sd_ref).pow(2).mean().item())
            l_sd = float(((sd_b - sd_ref) / sd_ref).pow(2).mean().item())
            bn_errs[k] = dict(
                l_mu=round(l_mu, 4),
                l_sd=round(l_sd, 4),
                total=round(l_mu + l_sd, 4),
                sd_ratio_med=round(float((sd_b / sd_ref).median().item()), 4),
            )

        logits = torch.cat(logits_l, dim=0)
        probs = F.softmax(logits, dim=1)
        ent = -(probs * probs.clamp_min(1e-12).log()).sum(dim=1)
        maxp, preds = probs.max(dim=1)
        # Free energy -logsumexp(logits)
        lse = torch.logsumexp(logits, dim=1)
        # Marginal class entropy across the bank (how evenly it covers the 1,000 learned concepts)
        p_bar = probs.mean(dim=0)
        marg_ent = float(-(p_bar * p_bar.clamp_min(1e-12).log()).sum().item())

        down4_mean = float(np.mean([bn_errs[k]["total"] for k in self.names[1:]]))
        return dict(
            n=int(N),
            bn_errs=bn_errs,
            down4_mean_err=round(down4_mean, 4),
            fc_entropy_mean=round(float(ent.mean().item()), 4),
            fc_entropy_max_possible=round(math.log(1000.0), 4),
            fc_maxp_mean=round(float(maxp.mean().item()), 4),
            fc_maxp_p90=round(float(torch.quantile(maxp, 0.90).item()), 4),
            fc_lse_mean=round(float(lse.mean().item()), 4),
            fc_unique_top1=int(preds.unique().numel()),
            fc_marginal_entropy=round(marg_ent, 4),
        )


def compute_downstream_coread_matrices(A):
    """Pure zero-sample downstream co-read overlap across conv2/bn2, layer4.1, and fc."""
    def _cos(M):
        n = np.linalg.norm(M, axis=1, keepdims=True).clip(1e-12)
        Mn = M / n
        C = Mn @ Mn.T
        np.fill_diagonal(C, 0.0)
        return C

    # Folded layer4.0.conv2 + bn2: shape (512_out, 512_in, 3, 3) -> columns are Stage-4 neurons' writes
    W40_2_sum, _, W40_2_ker = _folded_conv_sum(A.layer4[0].conv2, A.layer4[0].bn2)
    # Each Stage-4 neuron i has outgoing 3x3 write tensor W40_2_ker[:, i, :, :] of shape (512, 3, 3)
    D_conv2_ker = _cos(W40_2_ker.transpose(1, 0, 2, 3).reshape(512, -1))
    D_conv2_sum = _cos(W40_2_sum.T)

    # Folded layer4.1 path + fc head
    W41_1_sum, b41_1, _ = _folded_conv_sum(A.layer4[1].conv1, A.layer4[1].bn1)
    W41_2_sum, _, _ = _folded_conv_sum(A.layer4[1].conv2, A.layer4[1].bn2)
    W_fc = A.fc.weight.detach().cpu().double().numpy()  # (1000, 512)

    p41 = 0.5 * (1.0 + torch.erf(torch.as_tensor(b41_1 / np.linalg.norm(W41_1_sum, axis=1).clip(1e-12)) / math.sqrt(2.0))).numpy()
    # Linearized transfer from layer4.0 post-relu output to layer4.1 output (before final relu)
    T_l41 = np.eye(512) + W41_2_sum @ (p41[:, None] * W41_1_sum)
    # Effective write of Stage-4 neurons into layer4.1 output
    E_l41 = T_l41 @ W40_2_sum  # (512_l41, 512_a40)
    D_l41 = _cos(E_l41.T)

    # Effective write of Stage-4 neurons into the 1,000-class fc head!
    E_fc = W_fc @ E_l41  # (1000, 512_a40)
    D_fc = _cos(E_fc.T)
    # Also positive-only class co-support (which Stage-4 neurons both positively vote for the SAME classes!)
    E_fc_pos = np.maximum(E_fc, 0.0)
    D_fc_pos = _cos(E_fc_pos.T)

    return dict(
        D_conv2_ker=D_conv2_ker,
        D_conv2_sum=D_conv2_sum,
        D_l41=D_l41,
        D_fc=D_fc,
        D_fc_pos=D_fc_pos,
    )


def main():
    t0 = time.time()
    print("=== Phase 4A: World-Adapter Microscope Autopsy (Zero GPU, Read-Only) ===", flush=True)
    A = S4.load_A().eval()
    for p in A.parameters():
        p.requires_grad_(False)

    bundle = torch.load(os.path.join(CLEAN, "neurons/out/s17/s17_bundle.pt"), map_location="cpu", weights_only=False)
    props = torch.load(os.path.join(CLEAN, "neurons/out/s15/cache_prop.pt"), map_location="cpu", weights_only=False)
    probes = WIO.load_best_wiring_probes()
    exp1 = json.load(open(os.path.join(OUT_DIR, "exp1_wiring_microscope.json")))
    exp3 = json.load(open(os.path.join(OUT_DIR, "exp3_fraig_audit.json")))

    # 1) Profile Stage-4 5-BN envelopes & fc output coherence across 4 real suites vs Phase-3 frozen probes!
    print(f"[{time.time()-t0:5.1f}s] Audit 1: Profiling Stage-4 5-BN envelopes & fc coherence...", flush=True)
    with torch.no_grad():
        s3_img = props["real"]["s3"][:512]
        x_cif_te = cifar_u8_to_norm224(bundle["ood_cifar100_u8"][:512])
        s3_cif, a40_cif, _ = forward_to_stage4(A, x_cif_te, bs=64)

        x_docs = decode_doc_jpegs(bundle["ood_docs_jpegs"])
        s3_docs, a40_docs, _ = forward_to_stage4(A, x_docs, bs=64)

        ph = r18.net.Photos("read")
        raw_te_u8 = torch.from_numpy(ph.raw(bundle["test_rows"][:512]).copy()).permute(0, 3, 1, 2)
        x_shift = apply_color_shift(raw_te_u8)
        s3_shift, _, _ = forward_to_stage4(A, x_shift, bs=64)

        s3_fraig = probes["probe_s3"]

    profiler = Stage4DownstreamEnvelopeProbe(A)
    profiles = {}
    for name, s3_src in [
        ("imagenet_real_512", s3_img),
        ("cifar100_real_512", s3_cif),
        ("docs_real_285", s3_docs),
        ("shifted_real_512", s3_shift),
        ("phase3_fraig_probes_512", s3_fraig),
    ]:
        prof = profiler.profile_from_s3(s3_src, bs=64)
        profiles[name] = prof
        b = prof["bn_errs"]
        print(
            f"  {name:<26} | bn1={b['layer4.0.bn1']['total']:.3f} | "
            f"DOWN4(bn2={b['layer4.0.bn2']['total']:.3f}, ds={b['layer4.0.downsample.1']['total']:.3f}, "
            f"l41b1={b['layer4.1.bn1']['total']:.3f}, l41b2={b['layer4.1.bn2']['total']:.3f}) "
            f"avg={prof['down4_mean_err']:.3f} | fc_ent={prof['fc_entropy_mean']:.2f} "
            f"maxp={prof['fc_maxp_mean']:.3f} uniq={prof['fc_unique_top1']}/1000",
            flush=True,
        )

    # 2) Zero-Sample Downstream Co-Read Overlap vs. Universal Wiring & Top-15 Hardest Missed Pairs
    print(f"\n[{time.time()-t0:5.1f}s] Audit 2: Zero-sample downstream co-read overlap...", flush=True)
    with torch.no_grad():
        s3_real, a40_real = props["real"]["s3"], props["real"]["a40"]
        _, G_real_int, _ = build_split_grams(a40_real, s3_real)
        c100 = np.load(os.path.join(CLEAN, "hf/cifar100/cifar100.npz"))
        rng = np.random.default_rng(1702)
        cif_tr_idx = np.concatenate([np.sort(rng.choice(np.where(c100["fine_train"] == c)[0], 10, replace=False))
                                     for c in range(100)])
        x_cif_tr = cifar_u8_to_norm224(np.ascontiguousarray(c100["x_train"][cif_tr_idx]))
        s3_ctr, a40_ctr, _ = forward_to_stage4(A, x_cif_tr, bs=64)
        _, G_cif_int, _ = build_split_grams(a40_ctr, s3_ctr)

    Rr_in, _, _ = corr_from_gram(G_real_int)
    Rc_in, _, _ = corr_from_gram(G_cif_int)
    iu = np.triu_indices(512, k=1)
    same_rc = (np.sign(Rr_in[iu]) == np.sign(Rc_in[iu]))
    Ru_in = np.where(same_rc, np.sign(Rr_in[iu]) * np.sqrt(np.abs(Rr_in[iu] * Rc_in[iu])), 0.0)
    strong_twins = (Ru_in > 0.12)
    strong_rivals = (Ru_in < -0.05)

    S_reconv, C1_up = compute_structural_multihop_candidates(A)
    down_mats = compute_downstream_coread_matrices(A)
    down_mats["up_1hop_C1"] = C1_up
    down_mats["up_reconv_1to4"] = S_reconv
    down_mats["combo_upC1_plus_Dfc"] = 0.5 * C1_up + 0.5 * down_mats["D_fc"]
    down_mats["combo_upC1_plus_Dconv2"] = 0.5 * C1_up + 0.5 * down_mats["D_conv2_ker"]
    down_mats["combo_all_struct"] = 0.45 * C1_up + 0.25 * down_mats["D_conv2_ker"] + 0.30 * down_mats["D_fc"]

    struct_scores = {}
    for k, M in down_mats.items():
        v = M[iu]
        sc = dict(
            vs_univ=round(float(np.corrcoef(v, Ru_in)[0, 1]), 4),
            vs_imgnet=round(float(np.corrcoef(v, Rr_in[iu])[0, 1]), 4),
            vs_cifar=round(float(np.corrcoef(v, Rc_in[iu])[0, 1]), 4),
            twins_r=round(float(np.corrcoef(v[strong_twins], Ru_in[strong_twins])[0, 1]), 4),
            rivals_r=round(float(np.corrcoef(v[strong_rivals], Ru_in[strong_rivals])[0, 1]), 4),
            twins_mean=round(float(v[strong_twins].mean()), 4),
            rivals_mean=round(float(v[strong_rivals].mean()), 4),
        )
        struct_scores[k] = sc
        print(
            f"  {k:<25} | vs_univ={sc['vs_univ']:+.4f} img={sc['vs_imgnet']:+.4f} cif={sc['vs_cifar']:+.4f} "
            f"| tw_r={sc['twins_r']:+.4f} rv_r={sc['rivals_r']:+.4f} (tw_mu={sc['twins_mean']:+.3f} rv_mu={sc['rivals_mean']:+.3f})",
            flush=True,
        )

    # Check top-15 hardest missed interior pairs from exp1
    top15 = exp1["d4_top15_worst_interior_pairs"]
    top15_down = []
    print("\n  Top-15 Hardest Missed Interior Pairs (Upstream Reconv vs. Downstream Co-Read):", flush=True)
    for row in top15:
        i, j = row["pair"]
        rec = dict(
            pair=[i, j],
            r_univ=row["r_univ"],
            up_reconv=round(float(S_reconv[i, j]), 4),
            D_conv2_ker=round(float(down_mats["D_conv2_ker"][i, j]), 4),
            D_l41=round(float(down_mats["D_l41"][i, j]), 4),
            D_fc=round(float(down_mats["D_fc"][i, j]), 4),
            D_fc_pos=round(float(down_mats["D_fc_pos"][i, j]), 4),
        )
        top15_down.append(rec)
        print(
            f"    ({i:3d},{j:3d}) r_univ={rec['r_univ']:.3f} | up_reconv={rec['up_reconv']:+.3f} "
            f"| D_conv2={rec['D_conv2_ker']:+.3f} D_l41={rec['D_l41']:+.3f} D_fc={rec['D_fc']:+.3f} D_fc+={rec['D_fc_pos']:+.3f}",
            flush=True,
        )

    # 3) Phase-3 Round-by-Round Summary (from exp3_fraig_audit.json)
    p3_traj = {}
    for k in ("FRAIG_r0_hum", "FRAIG_s1_topo", "FRAIG_r2_mid", "FRAIG_final_frozen", "FRAIG_plus_E6d"):
        if k in exp3["bar2_screen"]:
            f = exp3["bar2_screen"][k]["fidelity"]
            p3_traj[k] = dict(
                int_vs_univ=f["int_vs_univ"],
                twins_r=f["twins_r"],
                rivals_r=f["rivals_r"],
                held_avg=exp3["bar2_screen"][k]["held"]["avg"],
            )

    out = dict(
        audit1_downstream_profiles=profiles,
        audit2_structural_coread_scores=struct_scores,
        audit2_top15_missed_downstream=top15_down,
        audit3_phase3_trajectory=p3_traj,
        elapsed_sec=round(time.time() - t0, 1),
    )
    out_path = os.path.join(OUT_DIR, "exp4a_world_microscope.json")
    json.dump(out, open(out_path, "w"), indent=1)
    print(f"\nSaved {out_path} ({out['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()

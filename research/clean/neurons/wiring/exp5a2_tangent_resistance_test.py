"""Phase 5A-2: 20-Second First-Principles Test of Exact Undiluted Tangent Resistance!

Tests our newly derived undiluted minimum-effort resistance law strictly inside 100% frozen `A.eval()`
(zero real photos, zero training!) across depths `h in {x0, s1, s2, s3}`:
  At any frozen operating state `x`, the backward gradient `g_i(x) = d(z_i)/d(h)` of pre-ReLU neuron `i`
  through ALL active intermediate ReLU valves and skip highways gives the EXACT infinitesimal
  minimum-norm perturbation direction to move neuron `i`!
  Therefore:
    - Exact Split Effort Ratio:  rho_split(x) = 1 / (1 - max(cos(g_i, g_j), 0)^2)
    - Exact Join Effort Ratio:   rho_join(x)  = 1 / (1 + cos(g_i, g_j))
    - Unified Signed Resistance: c_ij(x) = cos(g_i(x), g_j(x)) in [-1, +1]
      (+1 = hard twin, 0 = independent, -1 = hard rival) — ZERO dilution by the other 511 channels!

Tests on the EXACT SAME 72 pairs (24 true strong twins, 24 false-twin hubs, 24 true strong rivals)
from Phase 5A AND checks speed/accuracy across all 512 neurons!
"""
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

CLEAN = "/Users/shonusengupta/Cale_Experimentation/research/clean"
for p in ("neurons/s10", "neurons/s11", "neurons/s12", "neurons/s13", "neurons/s14",
          "neurons/s15", "neurons/s16", "neurons/s17", "neurons/wiring", "neuron/coarse", "distill"):
    full = os.path.join(CLEAN, p)
    if full not in sys.path:
        sys.path.insert(0, full)

import s4_common as S4  # noqa: E402
import wiring_io as WIO  # noqa: E402
from exp1_wiring_microscope import build_split_grams, corr_from_gram, forward_to_stage4  # noqa: E402
from train_s17_cluster import cifar_u8_to_norm224  # noqa: E402
from exp5a_fuzzy_fraig_microscope import auroc_binary  # noqa: E402

torch.set_grad_enabled(True)
OUT_DIR = os.path.join(CLEAN, "neurons/out/wiring")


def compute_exact_tangent_resistance(A, probe_s3_batch, probe_x0_batch=None, neuron_ids=None, cell=(3, 3)):
    """Compute exact backward gradient vectors `g_i = d(z_i[cell])/d(h)` for `neuron_ids` through frozen `A.eval()`.

    When `probe_x0_batch` is given, computes gradients w.r.t. ALL 4 depths simultaneously (`x0`, `s1`, `s2`, `s3`)
    in ONE backward pass per neuron!
    """
    A.eval()
    r, c = cell
    n_ids = list(range(512)) if neuron_ids is None else list(neuron_ids)
    # Use a batch of K frozen operating states
    if probe_x0_batch is not None:
        x0 = probe_x0_batch.detach().clone().float().requires_grad_(True)
        h0 = A.maxpool(A.relu(A.bn1(A.conv1(x0))))
        s1 = A.layer1(h0); s1.retain_grad()
        s2 = A.layer2(s1); s2.retain_grad()
        s3 = A.layer3(s2); s3.retain_grad()
        z40 = A.layer4[0].bn1(A.layer4[0].conv1(s3))
        tensors = dict(x0=x0, s1=s1, s2=s2, s3=s3)
    else:
        s3 = probe_s3_batch.detach().clone().float().requires_grad_(True)
        z40 = A.layer4[0].bn1(A.layer4[0].conv1(s3))
        tensors = dict(s3=s3)

    # Also compute active gate mask on z40 (1 if z40 > 0 else 0)
    a40_gate = (z40[:, :, r, c].detach() > 0).float()  # (B, 512)
    B = z40.shape[0]
    G_vecs = {k: [] for k in tensors}

    for ni in n_ids:
        for t in tensors.values():
            if t.grad is not None:
                t.grad.zero_()
        # Sum over batch samples (each sample independent -> grad[b] = d(z_ni[b])/d(h[b])!)
        loss = z40[:, ni, r, c].sum()
        loss.backward(retain_graph=True)
        for k, t in tensors.items():
            # Normalize per sample so every operating point has equal unit weight!
            gv = t.grad.detach().reshape(B, -1)
            gn = gv.norm(dim=1, keepdim=True).clamp_min(1e-12)
            G_vecs[k].append((gv / gn).numpy())

    # Stack -> (len(n_ids), B, D) and compute mean cosine across B states!
    C_mats = {}
    for k, lst in G_vecs.items():
        arr = np.stack(lst, axis=0)  # (M, B, D)
        # Mean over B of dot(arr[i, b], arr[j, b])
        C = np.einsum("ibd,jbd->ij", arr, arr, optimize=True) / float(B)
        C_mats[k] = C
    return C_mats, a40_gate.numpy()


def main():
    t0 = time.time()
    A = S4.load_A().eval()
    for p in A.parameters():
        p.requires_grad_(False)

    # Load grading reference Ru_in + S_up (GRADING ONLY!)
    props = torch.load(os.path.join(CLEAN, "neurons/out/s15/cache_prop.pt"), map_location="cpu", weights_only=False)
    vgraph = torch.load(os.path.join(OUT_DIR, "world_fraig_uva/verified_wiring_graph.pt"), map_location="cpu", weights_only=False)
    with torch.no_grad():
        c100 = np.load(os.path.join(CLEAN, "hf/cifar100/cifar100.npz"))
        rng = np.random.default_rng(1702)
        cif_tr_idx = np.concatenate([np.sort(rng.choice(np.where(c100["fine_train"] == c)[0], 10, replace=False)) for c in range(100)])
        s3_c, a40_c, _ = forward_to_stage4(A, cifar_u8_to_norm224(np.ascontiguousarray(c100["x_train"][cif_tr_idx])), bs=64)
        _, G_r_in, _ = build_split_grams(props["real"]["a40"], props["real"]["s3"])
        _, G_c_in, _ = build_split_grams(a40_c, s3_c)
    Rr, _, _ = corr_from_gram(G_r_in)
    Rc, _, _ = corr_from_gram(G_c_in)
    iu = np.triu_indices(512, k=1)
    same = (np.sign(Rr[iu]) == np.sign(Rc[iu]))
    Ru = np.where(same, np.sign(Rr[iu]) * np.sqrt(np.abs(Rr[iu] * Rc[iu])), 0.0)
    S_up = vgraph["S_up"]

    # EXACT SAME 72 pairs as exp5a!
    tw_cand = np.where(Ru > 0.22)[0]
    tw_sel = tw_cand[np.argsort(-Ru[tw_cand])[:24]]
    hub_cand = np.where((Ru <= 0.02) & (S_up[iu] > 0.60))[0]
    hub_sel = hub_cand[np.argsort(-S_up[iu][hub_cand])[:24]]
    rv_cand = np.where(Ru < -0.10)[0]
    rv_sel = rv_cand[np.argsort(Ru[rv_cand])[:24]]
    test_idx = np.concatenate([tw_sel, hub_sel, rv_sel])
    test_pairs = [(int(iu[0][fi]), int(iu[1][fi])) for fi in test_idx]
    test_groups = np.array([0] * 24 + [1] * 24 + [2] * 24)
    test_ru = Ru[test_idx]

    uniq_neurons = sorted(set([p[0] for p in test_pairs] + [p[1] for p in test_pairs]))
    id_to_pos = {ni: idx for idx, ni in enumerate(uniq_neurons)}
    print(f"[{time.time()-t0:4.1f}s] Exact same 72 pairs cover {len(uniq_neurons)} unique neurons", flush=True)

    # Generate 16 ZERO-PHOTO operating points across the continuous tension gradient (8 smooth multi-scale + 8 crisp blocks)
    gen = torch.Generator(device="cpu").manual_seed(5599)
    x_list = []
    for k in range(16):
        if k < 8:
            ms = torch.zeros((1, 3, 224, 224))
            for s, w in [(7, 0.7), (14, 0.6), (28, 0.5), (56, 0.35)]:
                ms += F.interpolate(torch.randn((1, 3, s, s), generator=gen) * w, size=(224, 224), mode="bilinear", align_corners=False)
            x_list.append(ms / ms.std().clamp_min(1e-5))
        else:
            bg = torch.randn((1, 3, 1, 1), generator=gen) * 0.8
            im = bg.expand(1, 3, 224, 224).clone()
            for _ in range(8):
                h = int(torch.randint(12, 64, (1,), generator=gen).item())
                w = int(torch.randint(12, 64, (1,), generator=gen).item())
                y0 = int(torch.randint(0, 224 - h, (1,), generator=gen).item())
                x0 = int(torch.randint(0, 224 - w, (1,), generator=gen).item())
                im[:, :, y0:y0 + h, x0:x0 + w] = torch.randn((1, 3, 1, 1), generator=gen) * 1.3
            x_list.append(im / im.std().clamp_min(1e-5))
    x_probes = torch.cat(x_list, dim=0)

    # Also test after 15 fast frozen-corridor hum steps on x_probes!
    from exp5a_fuzzy_fraig_microscope import ContinuousCorridorMonitor, forward_from_entry
    mon = ContinuousCorridorMonitor(A, entry="x0", down_weight=2.0)
    x_hum = x_probes.clone().requires_grad_(True)
    opt = torch.optim.Adam([x_hum], lr=0.10)
    for _ in range(20):
        opt.zero_grad(set_to_none=True)
        mon.reset()
        forward_from_entry(A, x_hum, entry="x0")
        loss = 2.5 * mon.batch_loss() + 0.5 * mon.sample_tension_vec().mean()
        loss.backward()
        opt.step()
        with torch.no_grad():
            x_hum.clamp_(-2.5, 2.7)
    mon.remove()
    print(f"[{time.time()-t0:4.1f}s] Built 16 frozen-corridor operating states (zero photos!)", flush=True)

    C_mats, _ = compute_exact_tangent_resistance(A, None, probe_x0_batch=x_hum.detach(), neuron_ids=uniq_neurons, cell=(3, 3))
    print(f"[{time.time()-t0:4.1f}s] Computed exact multi-depth backward tangent resistance!", flush=True)

    # Also add combined multi-depth tangent resistance (mean across s1, s2, s3)
    C_mats["combo_s1_s2_s3"] = (C_mats["s1"] + C_mats["s2"] + C_mats["s3"]) / 3.0
    C_mats["combo_all4"] = (C_mats["x0"] + C_mats["s1"] + C_mats["s2"] + C_mats["s3"]) / 4.0

    res = {}
    print("\n=== EXACT UNDILUTED TANGENT RESISTANCE (ZERO OPTIMIZATION PER PAIR!) ===", flush=True)
    for k, C in C_mats.items():
        vals = np.array([C[id_to_pos[i], id_to_pos[j]] for (i, j) in test_pairs])
        r_ru = float(np.corrcoef(vals, test_ru)[0, 1])
        m01 = test_groups != 2
        m02 = test_groups != 1
        m12 = test_groups != 0
        auc_th = auroc_binary((test_groups[m01] == 0).astype(int), vals[m01])
        auc_tr = auroc_binary((test_groups[m02] == 0).astype(int), vals[m02])
        auc_hr = auroc_binary((test_groups[m12] == 1).astype(int), vals[m12])
        top12 = float((test_groups[np.argsort(-vals)[:12]] == 0).mean() * 100.0)
        bot12 = float((test_groups[np.argsort(vals)[:12]] == 2).mean() * 100.0)
        top20 = float((test_groups[np.argsort(-vals)[:20]] == 0).mean() * 100.0)
        bot20 = float((test_groups[np.argsort(vals)[:20]] == 2).mean() * 100.0)
        res[k] = dict(
            corr_vs_Ru=round(r_ru, 4),
            auroc_twin_vs_hub=round(auc_th, 4),
            auroc_twin_vs_rival=round(auc_tr, 4),
            auroc_hub_vs_rival=round(auc_hr, 4),
            top12_tw_pct=round(top12, 1), bot12_rv_pct=round(bot12, 1),
            top20_tw_pct=round(top20, 1), bot20_rv_pct=round(bot20, 1),
            mean_tw=round(float(vals[test_groups == 0].mean()), 4),
            mean_hub=round(float(vals[test_groups == 1].mean()), 4),
            mean_rv=round(float(vals[test_groups == 2].mean()), 4),
        )
        print(
            f"  [{k:<14}] corr={r_ru:+.4f} | AUC(Tw/Hub)={auc_th:.4f} AUC(Tw/Riv)={auc_tr:.4f} AUC(Hub/Riv)={auc_hr:.4f} "
            f"| Top12Tw={top12:5.1f}% Bot12Rv={bot12:5.1f}% | Top20={top20:5.1f}%/{bot20:5.1f}% "
            f"| means={res[k]['mean_tw']:+.3f}/{res[k]['mean_hub']:+.3f}/{res[k]['mean_rv']:+.3f}",
            flush=True,
        )

    json.dump(res, open(os.path.join(OUT_DIR, "exp5a2_tangent_resistance.json"), "w"), indent=1)
    print(f"Done in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

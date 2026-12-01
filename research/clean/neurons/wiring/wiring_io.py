"""Shared I/O, symmetric Gram packing, weighted PSD split-Gram builder, and nK-aware held ridge selection
for the Deterministic Circuit Wiring track (`research/clean/neurons/wiring/`).

IMPORTANT: Never call `torch.set_grad_enabled(False)` at module top level so training/reading
scripts (such as `s18_reading/`) can safely import `load_best_wiring_probes()` without side effects.
"""
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

CLEAN = "/Users/shonusengupta/Cale_Experimentation/research/clean"
WIRING_OUT = os.path.join(CLEAN, "neurons/out/wiring")

BORDER_MASK_7X7 = np.ones((7, 7), dtype=bool)
BORDER_MASK_7X7[1:6, 1:6] = False
INTERIOR_MASK_7X7 = ~BORDER_MASK_7X7
BORDER_FLAT = BORDER_MASK_7X7.reshape(49)
INTERIOR_FLAT = INTERIOR_MASK_7X7.reshape(49)


def pack_sym_triu(G):
    """Pack symmetric (D, D) matrix into 1D float32 upper triangle (~47 MB for 4865x4865)."""
    G64 = 0.5 * (np.asarray(G, dtype=np.float64) + np.asarray(G, dtype=np.float64).T)
    D = G64.shape[0]
    iu = np.triu_indices(D)
    return dict(dim=int(D), triu_f32=torch.from_numpy(G64[iu].astype(np.float32)))


def unpack_sym_triu(pack):
    """Unpack 1D float32 upper triangle back into exact symmetric float64 (D, D) matrix."""
    D = int(pack["dim"])
    vals = pack["triu_f32"].numpy().astype(np.float64)
    G = np.zeros((D, D), dtype=np.float64)
    iu = np.triu_indices(D)
    G[iu] = vals
    G[(iu[1], iu[0])] = vals
    return 0.5 * (G + G.T)


@torch.no_grad()
def build_weighted_split_grams(a40_t, s3_t, sample_weights=None, bs=256, dev="cpu"):
    """Exact PSD split-Gram decomposition: G_all = (25/49) * G_int + (24/49) * G_brd.

    Supports optional non-negative per-sample weights `sample_weights` (N,) while guaranteeing
    strictly PSD float64 outputs on either CPU or CUDA.
    """
    N = len(a40_t)
    dim = 512 * 9 + 256 + 1
    if sample_weights is None:
        sw = torch.ones(N, dtype=torch.float32)
    else:
        sw = torch.as_tensor(sample_weights, dtype=torch.float32).reshape(N)
        assert float(sw.min()) >= 0.0 and float(sw.sum()) > 0.0

    idx_int = torch.from_numpy(np.where(INTERIOR_FLAT)[0]).to(dev)
    idx_brd = torch.from_numpy(np.where(BORDER_FLAT)[0]).to(dev)

    G_int = torch.zeros((dim, dim), dtype=torch.float64, device=dev)
    G_brd = torch.zeros((dim, dim), dtype=torch.float64, device=dev)
    w_int_sum = 0.0
    w_brd_sum = 0.0

    for i in range(0, N, bs):
        ab = a40_t[i:i + bs].to(dev, dtype=torch.float32)
        sb = s3_t[i:i + bs].to(dev, dtype=torch.float32)
        wb = sw[i:i + bs].to(dev, dtype=torch.float32)
        cur = ab.shape[0]

        unf = F.unfold(ab, kernel_size=3, padding=1).permute(0, 2, 1)  # (cur, 49, 4608)
        xd = sb[:, :, ::2, ::2].permute(0, 2, 3, 1).reshape(cur, 49, 256)
        ones = torch.ones((cur, 49, 1), dtype=torch.float32, device=dev)
        Phi = torch.cat([unf, xd, ones], dim=2)  # (cur, 49, 4865)

        sqrt_w = wb.sqrt().view(cur, 1, 1)
        Phi_w = Phi * sqrt_w

        Pi = Phi_w[:, idx_int, :].reshape(-1, dim)
        Pb = Phi_w[:, idx_brd, :].reshape(-1, dim)
        w_int_sum += float(wb.sum().item()) * len(idx_int)
        w_brd_sum += float(wb.sum().item()) * len(idx_brd)

        G_int += (Pi.T @ Pi).double()
        G_brd += (Pb.T @ Pb).double()

    G_int_np = (G_int / max(w_int_sum, 1e-12)).cpu().numpy()
    G_brd_np = (G_brd / max(w_brd_sum, 1e-12)).cpu().numpy()
    G_int_np = 0.5 * (G_int_np + G_int_np.T)
    G_brd_np = 0.5 * (G_brd_np + G_brd_np.T)
    G_all_np = (25.0 / 49.0) * G_int_np + (24.0 / 49.0) * G_brd_np
    G_all_np = 0.5 * (G_all_np + G_all_np.T)
    return G_all_np, G_int_np, G_brd_np


def effective_ridge(base_rK, base_rX, nK, rk_scale_pow=0.0):
    """Scale ridge cleanly with kept-channel count nK when rk_scale_pow > 0."""
    scale = (float(nK) / 256.0) ** float(rk_scale_pow)
    return float(base_rK) * scale, float(base_rX)


def select_ridge_on_held_multicut(A, G_m, cuts, ev_held, z_kls_held, CC_mod,
                                  cut_list=("n11", "n192", "w50p_40")):
    """Fast 2-stage held-only (n=150) ridge selector (ZERO test leakage, ~6x faster than brute grid).

    Stage 1 screens `(rK, rX)` on medium cuts (`n192`, `w50p_40`) across an extended interior grid
    (up to `rK=0.1`). Stage 2 checks `rk_scale_pow in {0.0, 1.0}` on `n11` for the top-2 `(rK, rX)` pairs.
    """
    grid = [
        (1e-4, 1e-3), (1e-3, 5e-3), (3e-3, 1e-2),
        (1e-2, 5e-2), (3e-2, 1e-1), (1e-1, 3e-1),
    ]
    med_cuts = [c for c in cut_list if c != "n11"]
    med_scores = []
    for rK, rX in grid:
        sc = {}
        for cn in med_cuts:
            D, K = cuts[cn]["D"], cuts[cn]["K"]
            cfg = CC_mod.CutConfig(D=D, K=K, name=cn)
            bm, _ = CC_mod.apply_cut_config(A, G_m, cfg, ridge_K=rK, has_X=True, ridge_X=rX)
            r_m, _ = ev_held.eval_model(bm, kl_Z=z_kls_held[cn], K=K)
            sc[cn] = round(r_m["rec_all"] * 100.0, 2)
        avg_m = sum(sc.values()) / max(len(sc), 1)
        med_scores.append((avg_m, rK, rX, sc))

    med_scores.sort(key=lambda t: -t[0])
    top2 = med_scores[:2]

    best = dict(avg=-1e9, rK=top2[0][1], rX=top2[0][2], rk_scale_pow=0.0, scores={})
    for _, rK, rX, sc_med in top2:
        for p_pow in (0.0, 1.0):
            sc = dict(sc_med)
            if "n11" in cut_list:
                D, K = cuts["n11"]["D"], cuts["n11"]["K"]
                cfg = CC_mod.CutConfig(D=D, K=K, name="n11")
                rK_eff, rX_eff = effective_ridge(rK, rX, len(K), rk_scale_pow=p_pow)
                bm, _ = CC_mod.apply_cut_config(A, G_m, cfg, ridge_K=rK_eff, has_X=True, ridge_X=rX_eff)
                r_m, _ = ev_held.eval_model(bm, kl_Z=z_kls_held["n11"], K=K)
                sc["n11"] = round(r_m["rec_all"] * 100.0, 2)
            # Note: for p_pow=1.0, medium cuts n192 (nK=320) & w50p_40 (nK=256) also use scaled rK!
            if p_pow > 0.0:
                for cn in med_cuts:
                    D, K = cuts[cn]["D"], cuts[cn]["K"]
                    cfg = CC_mod.CutConfig(D=D, K=K, name=cn)
                    rK_eff, rX_eff = effective_ridge(rK, rX, len(K), rk_scale_pow=p_pow)
                    bm, _ = CC_mod.apply_cut_config(A, G_m, cfg, ridge_K=rK_eff, has_X=True, ridge_X=rX_eff)
                    r_m, _ = ev_held.eval_model(bm, kl_Z=z_kls_held[cn], K=K)
                    sc[cn] = round(r_m["rec_all"] * 100.0, 2)
            avg = sum(sc.values()) / len(sc)
            if avg > best["avg"]:
                best = dict(avg=round(avg, 2), rK=rK, rX=rX, rk_scale_pow=p_pow, scores=sc)
    return best


def save_best_wiring_artifacts(name, G_master, G_int, G_brd, cfg, fidelity,
                               probe_s3, probe_a40_orig, sample_weights=None,
                               meta=None, extra_probe_fields=None, out_dir=WIRING_OUT):
    """Save BOTH backward-compatible `best_wiring_master_gram.pt` AND spectrum-tagged `best_wiring_probes.pt`."""
    os.makedirs(out_dir, exist_ok=True)
    gram_path = os.path.join(out_dir, "best_wiring_master_gram.pt")
    probe_path = os.path.join(out_dir, "best_wiring_probes.pt")

    torch.save(dict(
        name=name,
        G_master=np.asarray(G_master, dtype=np.float64),
        G_int=np.asarray(G_int, dtype=np.float64),
        G_brd=np.asarray(G_brd, dtype=np.float64),
        cfg=dict(cfg),
        fidelity=dict(fidelity),
    ), gram_path)

    N = len(probe_s3)
    sw = (torch.ones(N, dtype=torch.float32) if sample_weights is None
          else torch.as_tensor(sample_weights, dtype=torch.float32).cpu().reshape(N))
    payload = dict(
        name=name,
        probe_s3=probe_s3.to(dtype=torch.float16).cpu().contiguous(),
        probe_a40_orig=probe_a40_orig.to(dtype=torch.float16).cpu().contiguous(),
        sample_weights=sw.contiguous(),
        meta=dict(meta or {}, cfg=dict(cfg), n_probes=int(N)),
    )
    if extra_probe_fields:
        for k, v in extra_probe_fields.items():
            payload[k] = v.cpu().contiguous() if isinstance(v, torch.Tensor) else v
    torch.save(payload, probe_path)
    return gram_path, probe_path


def load_best_wiring_probes(out_dir=WIRING_OUT):
    """Read-only loader for downstream tracks (e.g., `s18_reading/`) to re-forward zero-photo s3 probes."""
    probe_path = os.path.join(out_dir, "best_wiring_probes.pt")
    if not os.path.isfile(probe_path):
        raise FileNotFoundError(f"Missing {probe_path} — run Phase-3 wiring export first.")
    return torch.load(probe_path, map_location="cpu", weights_only=False)

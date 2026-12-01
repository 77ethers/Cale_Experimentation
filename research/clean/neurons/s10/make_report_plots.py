"""Generate 4 clean, milestone-report-ready figures from Session 10 JSON outputs.
Outputs: research/clean/neurons/out/s10/figs/fig{1,2,3,4}_*.png
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = "/Users/shonusengupta/Cale_Experimentation/research/clean/neurons/out/s10"
FIGS = os.path.join(OUT, "figs")
os.makedirs(FIGS, exist_ok=True)

plt.rcParams.update({
    "font.size": 10.5,
    "axes.titlesize": 11.5,
    "axes.labelsize": 10.5,
    "legend.fontsize": 9.0,
    "figure.dpi": 160,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

e1 = json.load(open(os.path.join(OUT, "exp1_calc.json")))
e2 = json.load(open(os.path.join(OUT, "exp2_tilting.json")))
e3 = json.load(open(os.path.join(OUT, "exp3_dist_shift.json")))

# =========================================================================
# Fig 1: Analytic Stage-4 Calculations vs Random Null vs Trained References
# =========================================================================
cuts = ["n11", "n64", "n192", "w50p_40", "n384"]
labels = ["n=11\n(2%)", "n=64\n(12.5%)", "n=192\n(37.5%)", "General 50%\n(256 cut)", "n=384\n(75%)"]
series = [
    ("calc_rand", "Random-child null", "#9aa0a6", "--", "x"),
    ("calc_wt_tree", "Pure weights, 1 parent (zero data)", "#1a73e8", "-", "o"),
    ("calc_gen_tree", "Generic input, 1 parent", "#34a853", "-", "s"),
    ("calc_gen_allpos_hedge", "Generic input, all parents + hedge", "#fbbc04", "-", "^"),
    ("calc_gen_tree_subK", "1 parent + kept-sibling subtraction", "#ea4335", "-", "D"),
]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))
x = np.arange(len(cuts))
for key, lbl, col, ls, mk in series:
    ys = [e1["cuts_layer40"][c]["builds"][key]["rec_all"] * 100 for c in cuts]
    ax1.plot(x, ys, ls, marker=mk, color=col, linewidth=2.1, markersize=6, label=lbl)
# Add trained R4 reference points where available
r4_x = [i for i, c in enumerate(cuts) if "ladder_R4" in e1["cuts_layer40"][c]["builds"]]
r4_y = [e1["cuts_layer40"][cuts[i]]["builds"]["ladder_R4"]["rec_all"] * 100 for i in r4_x]
ax1.plot(r4_x, r4_y, ":", marker="*", color="#202124", linewidth=1.8, markersize=9, label="Trained Stage 4 (oc_ladder R4)")
ax1.axhline(0, color="#5f6368", linewidth=0.8)
ax1.set_xticks(x)
ax1.set_xticklabels(labels)
ax1.set_ylabel("KL Recovery vs. Deletion (%)")
ax1.set_title("Zero-Training Stage-4 Calculation vs. Training")
ax1.legend(loc="lower right", frameon=True, framealpha=0.92)
ax1.grid(axis="y", alpha=0.25)

# Right panel: Exp 2 — How much of skip training's edge comes from tilting scalar child shares ONLY
e2_cuts = ["n192", "w50p_40", "n384"]
e2_lbls = ["n=192\n(37.5% cut)", "General 50%\n(256 cut)", "n=384\n(75% cut)"]
x2 = np.arange(len(e2_cuts))
w = 0.24
rec_calc = [e2["cuts"][c]["builds"]["calc_gen_tree"]["rec_all"] * 100 for c in e2_cuts]
rec_sh = [e2["cuts"][c]["builds"]["train_shares"]["rec_all"] * 100 for c in e2_cuts]
rec_fr = [e2["cuts"][c]["builds"]["train_skip_free"]["rec_all"] * 100 for c in e2_cuts]
ax2.bar(x2 - w, rec_calc, width=w, color="#34a853", label="Analytic calc (0 trained params)")
ax2.bar(x2, rec_sh, width=w, color="#1a73e8", label="Tilt child shares ONLY (~250 scalars)")
ax2.bar(x2 + w, rec_fr, width=w, color="#202124", label="Unconstrained skip (~50k params)")
for i, c in enumerate(e2_cuts):
    pct = e2["cuts"][c]["share_of_skip_edge_from_tilting_only"] * 100
    ax2.text(x2[i], rec_sh[i] + 1.8, f"{pct:.0f}%\nof edge", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#1a73e8")
ax2.set_xticks(x2)
ax2.set_xticklabels(e2_lbls)
ax2.set_ylim(0, 82)
ax2.set_ylabel("KL Recovery vs. Deletion (%)")
ax2.set_title("Training on Top of Calculation = Mostly Tilting Child Shares")
ax2.legend(loc="upper left", frameon=True, framealpha=0.92)
ax2.grid(axis="y", alpha=0.25)

fig.tight_layout()
fig.savefig(os.path.join(FIGS, "fig1_calc_and_tilting.png"))
plt.close(fig)

# =========================================================================
# Fig 2: Kept-Neuron Interference, Orthogonality, and Identity-Skip Check
# =========================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.5))

# Left: General 50% cut (w50p_40) — D_active vs D_quiet vs K_dom recovery across builds
b50 = e1["cuts_layer40"]["w50p_40"]["builds"]
m_keys = ["calc_rand", "calc_gen_tree_orthK", "calc_gen_tree", "calc_gen_allpos_hedge", "calc_gen_tree_subK"]
m_lbls = ["Random\nnull", "1-parent\northog. K", "1-parent\n(unproj.)", "All parents\n+ hedge", "1-parent +\nsib. subtract"]
xm = np.arange(len(m_keys))
wm = 0.25
ax1.bar(xm - wm, [b50[k]["rec_D_active"] * 100 for k in m_keys], width=wm, color="#1a73e8", label="D-active photos")
ax1.bar(xm, [b50[k]["rec_D_quiet"] * 100 for k in m_keys], width=wm, color="#34a853", label="D-quiet photos (collateral)")
ax1.bar(xm + wm, [b50[k]["rec_K_dom"] * 100 for k in m_keys], width=wm, color="#fbbc04", label="Kept-dominant photos")
ax1.axhline(0, color="#5f6368", linewidth=0.8)
ax1.set_xticks(xm)
ax1.set_xticklabels(m_lbls, fontsize=9)
ax1.set_ylabel("KL Recovery vs. Deletion (%)")
ax1.set_title("General 50% Cut: Active vs. Quiet / Kept-Dominant Photos\n(Kept layer4.0 activations: 0.0000 change)")
ax1.legend(loc="upper left", frameon=True)
ax1.grid(axis="y", alpha=0.25)

# Right: Non-downsample identity-skip check (layer4.0 -> layer4.1)
id41 = e1["identity_skip_layer41"]["builds"]
id_keys = ["unproj", "perp_top128", "perp_ker256", "unproj_hedge", "perp_ker256_hedge"]
id_lbls = ["Unproj.\n(1.0)", "Perp. top128\n(1.0)", "Perp. ker256\n(1.0)", "Unproj.\n(0.1)", "Perp. ker256\n(0.1)"]
xi = np.arange(len(id_keys))
drifts = [id41[k]["kept_l41_rel_drift"] * 100 for k in id_keys]
cols = ["#ea4335", "#fbbc04", "#34a853", "#f28b82", "#81c995"]
bars = ax2.bar(xi, drifts, color=cols, width=0.55)
for b, val in zip(bars, drifts):
    ax2.text(b.get_x() + b.get_width() / 2, val + 1.8, f"{val:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
ax2.set_xticks(xi)
ax2.set_xticklabels(id_lbls, fontsize=9)
ax2.set_ylim(0, 110)
ax2.set_ylabel("Kept layer4.1 Relative Activation Drift (%)")
ax2.set_title("Non-Downsample Check (layer4.0 → layer4.1):\nPerpendicular Write Cuts Kept-Sibling Drift Nearly in Half")
ax2.grid(axis="y", alpha=0.25)

fig.tight_layout()
fig.savefig(os.path.join(FIGS, "fig2_kept_interference.png"))
plt.close(fig)

# =========================================================================
# Fig 3: Causal Distribution-Shift Crossover (P1 vs P2 vs Calc)
# =========================================================================
fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
for ax, (sname, title) in zip(axes, [
    ("w50p_40_all_parents", "General 50% Cut (All Stage-3 Parents)"),
    ("n192_s69_single_parent", "Single-Parent Microscope (s3:69 only, n=192)"),
]):
    ex = e3["experiments"][sname]
    runs = ex["runs"]
    # Compare calc(t=0), P1(90/10), P2(10/90), Bal(50/50) for scalar shares mode
    pts = [
        ("Analytic calc\n(0 photos)", runs["shares_P_bal_50_50"][0]),
        ("Trained on P1\n(90% D1 / 10% D2)", runs["shares_P1_90_10"][-1]),
        ("Trained on P2\n(10% D1 / 90% D2)", runs["shares_P2_10_90"][-1]),
        ("Trained on Bal.\n(50% / 50%)", runs["shares_P_bal_50_50"][-1]),
    ]
    xp = np.arange(len(pts))
    wp = 0.32
    d1_kl = [p[1]["kl_test_D1"] for p in pts]
    d2_kl = [p[1]["kl_test_D2"] for p in pts]
    ax.bar(xp - wp / 2, d1_kl, width=wp, color="#1a73e8", label="Unseen D1-dominant test KL")
    ax.bar(xp + wp / 2, d2_kl, width=wp, color="#ea4335", label="Unseen D2-dominant test KL")
    ax.axhline(d1_kl[0], color="#1a73e8", linestyle=":", linewidth=1.2, alpha=0.7)
    ax.axhline(d2_kl[0], color="#ea4335", linestyle=":", linewidth=1.2, alpha=0.7)
    for i, (_, pt) in enumerate(pts):
        ax.text(xp[i], max(d1_kl[i], d2_kl[i]) * 1.03, f"tilt\n{pt['tilt_D1_minus_D2']:+.3f}",
                ha="center", va="bottom", fontsize=8.3, color="#3c4043")
    ax.set_xticks(xp)
    ax.set_xticklabels([p[0] for p in pts], fontsize=8.8)
    ax.set_ylabel("Test KL (lower is better)")
    ax.set_ylim(0, max(d1_kl + d2_kl) * 1.38)
    ax.set_title(f"{title}\n(Scalar Child-Share Tilting Only)")
    ax.legend(loc="upper right", frameon=True, fontsize=8.5)
    ax.grid(axis="y", alpha=0.25)

fig.tight_layout()
fig.savefig(os.path.join(FIGS, "fig3_dist_shift_crossover.png"))
plt.close(fig)

# =========================================================================
# Fig 4: The 3-Regime Trajectory (Z -> Calculation -> Tilting -> Overfitting)
# =========================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))

# Left: Single-parent s3:69 (n=192) — smooth 3-regime curve (from Z and from Calc, N=48 skewed photos)
ex69 = e3["experiments"]["n192_s69_single_parent"]
tr_z = ex69["runs"]["traj3_free_fromZ_smallN48"]
tr_c = ex69["runs"]["traj3_free_fromcalc_smallN48"]
steps = [p["step"] for p in tr_z]
ax1.plot(steps, [p["kl_train"] for p in tr_z], "-o", color="#34a853", linewidth=2, markersize=4.5, label="Train KL (48 skewed photos, from Z)")
ax1.plot(steps, [p["kl_test_D1"] for p in tr_z], "-s", color="#1a73e8", linewidth=2, markersize=4.5, label="Matched Test D1 (from Z)")
ax1.plot(steps, [p["kl_test_D2"] for p in tr_z], "-^", color="#ea4335", linewidth=2, markersize=4.5, label="Shifted Test D2 (from Z)")
ax1.plot(steps, [p["kl_test_D1"] for p in tr_c], "--s", color="#1a73e8", linewidth=1.6, alpha=0.75, markersize=4, label="Matched Test D1 (from Calc)")
ax1.plot(steps, [p["kl_test_D2"] for p in tr_c], "--^", color="#ea4335", linewidth=1.6, alpha=0.75, markersize=4, label="Shifted Test D2 (from Calc)")
ax1.axvspan(0, 40, color="#e8f0fe", alpha=0.45)
ax1.axvspan(40, 80, color="#fef7e0", alpha=0.45)
ax1.axvspan(80, 150, color="#fce8e6", alpha=0.40)
ax1.text(20, 0.74, "1. Approach", ha="center", fontsize=8.5, fontweight="bold", color="#1967d2")
ax1.text(60, 0.74, "2. Tilt", ha="center", fontsize=8.5, fontweight="bold", color="#b06000")
ax1.text(115, 0.74, "3. Overfit", ha="center", fontsize=8.5, fontweight="bold", color="#c5221f")
ax1.set_xlabel("Training Steps (85% D1 / 15% D2, N=48)")
ax1.set_ylabel("KL to Full Network (lower is better)")
ax1.set_title("s3:69 Microscope (n=192): Three Distillation Regimes")
ax1.legend(loc="lower left", frameon=True, fontsize=7.6)
ax1.grid(alpha=0.25)

# Right: General 50% cut (w50p_40, scalar shares from Z) — jumps straight toward Calc (cos 0.44), then tilts & overfits!
ex50 = e3["experiments"]["w50p_40_all_parents"]
tr50 = ex50["runs"]["traj3_shares_fromZ_smallN48"]
s50 = [p["step"] for p in tr50]
ax2.plot(s50, [p["kl_train"] for p in tr50], "-o", color="#34a853", linewidth=2, markersize=4.5, label="Train KL (48 skewed photos)")
ax2.plot(s50, [p["kl_test_D1"] for p in tr50], "-s", color="#1a73e8", linewidth=2, markersize=4.5, label="Matched Test D1")
ax2.plot(s50, [p["kl_test_D2"] for p in tr50], "-^", color="#ea4335", linewidth=2, markersize=4.5, label="Shifted Test D2")
ax2_t = ax2.twinx()
ax2_t.plot(s50, [p["cos_to_calc"] for p in tr50], ":D", color="#5f6368", linewidth=1.8, markersize=4.5, label="Cosine to Analytic Calc")
ax2.set_xlabel("Training Steps (from deleted Z, scalar shares, N=48)")
ax2.set_ylabel("KL to Full Network (lower is better)")
ax2_t.set_ylabel("Cosine to Analytic Calc", color="#5f6368")
ax2_t.set_ylim(0, 0.65)
ax2.set_title("General 50% Cut (w50p_40): Fast Jump Toward Calc, Then Overfit")
l1, lb1 = ax2.get_legend_handles_labels()
l2, lb2 = ax2_t.get_legend_handles_labels()
ax2.legend(l1 + l2, lb1 + lb2, loc="lower right", frameon=True, fontsize=7.8)
ax2.grid(alpha=0.25)

fig.tight_layout()
fig.savefig(os.path.join(FIGS, "fig4_three_regimes.png"))
plt.close(fig)

print("Generated all 4 figures in", FIGS)

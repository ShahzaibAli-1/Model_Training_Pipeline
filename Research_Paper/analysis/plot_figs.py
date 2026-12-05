"""Column-width (3.5 in) 400-DPI figures for the paper, drawn from analysis/out/*.csv|json.
Run after analyze.py (and again after analyze_extra.py to add the base model on S3-S5)."""
import json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

A = Path(__file__).parent; OUT = A / "out"; FIG = A.parent / "latex/figures"
plt.rcParams.update({"font.family": "serif", "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7,
                     "legend.fontsize": 6, "xtick.labelsize": 6, "ytick.labelsize": 6, "axes.linewidth": .5})
GRAY, BLUE, RED = "#9E9E9E", "#4C72B0", "#C44E52"
W = 3.45
main = pd.read_csv(OUT / "main_results.csv")
def r(smp, mdl): return main[(main["sample"].str.startswith(smp)) & (main.model == mdl)].iloc[0]
def save(fig, name): fig.tight_layout(pad=.3); fig.savefig(FIG / name, dpi=400, bbox_inches="tight"); plt.close(fig)

# ---- Fig: real speech, S1 and S2
fig, axs = plt.subplots(1, 2, figsize=(W, 1.9), sharey=True)
for ax, smp in zip(axs, ("S1", "S2")):
    models = [m for m in ("Zero-shot large-v3", "Base (replication)", "Extended") if ((main["sample"].str.startswith(smp)) & (main.model == m)).any()]
    x = np.arange(len(models)); w = .38
    for j, (col, hatch, lab) in enumerate((("exact", "", "raw"), ("exact_snap", "////", "+ correction"))):
        v = np.array([r(smp, m)[col] for m in models], float); lo = np.array([r(smp, m)[col + "_lo"] for m in models], float)
        hi = np.array([r(smp, m)[col + "_hi"] for m in models], float)
        cols = [GRAY if m.startswith("Zero") else BLUE if m.startswith("Base") else RED for m in models]
        ax.bar(x + (j - .5) * w, 100 * v, w, color=cols, alpha=1 if j == 0 else .45, hatch=hatch, edgecolor="k", lw=.3,
               yerr=[100 * (v - lo), 100 * (hi - v)], capsize=1.5, error_kw={"lw": .5}, label=lab)
        for xi, vi in zip(x + (j - .5) * w, v): ax.text(xi, 3, f"{100*vi:.0f}", ha="center", fontsize=5.5, color="white" if j == 0 else "k", fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(["Whisper" if m.startswith("Zero") else "Base" if m.startswith("Base") else "Extended" for m in models])
    ax.set_title(f"{smp} ({'real test' if smp == 'S1' else 'real validation'})"); ax.set_ylim(0, 100); ax.grid(axis="y", lw=.25)
axs[0].set_ylabel("Exact match (%)")
h = [plt.Rectangle((0, 0), 1, 1, fc="white", ec="k", lw=.3), plt.Rectangle((0, 0), 1, 1, fc="white", ec="k", lw=.3, hatch="////")]
axs[1].legend(h, ["raw", "+ correction"], frameon=False, loc="upper left")
save(fig, "fig_real_exact.png")

# ---- Fig: S3/S4/S5 (adds base replication when measured)
ex = json.load(open(OUT / "extra_summary.json")) if (OUT / "extra_summary.json").exists() else None
fig, axs = plt.subplots(1, 3, figsize=(W, 1.9))
panels = [("S3", "S3 names", "exact", "Exact match (%)"), ("S4", "S4 sentences", "exact", "Name accuracy (%)"), ("S5", "S5 general Urdu", "wer", "WER (%)")]
for ax, (smp, title, col, yl) in zip(axs, panels):
    bars = [("Urdu\nWhisper", GRAY, r(smp, "Zero-shot large-v3-urdu")[col])]
    if ex:
        bv = ex[smp]["em"] if col == "exact" else ex[smp]["wer"]
        bars.append(("Base", BLUE, bv))
    bars.append(("Ext.", RED, r(smp, "Extended")[col]))
    for i, (lab, c, v) in enumerate(bars):
        ax.bar(i, 100 * v, .65, color=c, edgecolor="k", lw=.3)
        ax.text(i, 100 * v + 1.5, f"{100*v:.0f}", ha="center", fontsize=5.5)
    ax.set_xticks(range(len(bars))); ax.set_xticklabels([b[0] for b in bars], fontsize=5.5)
    ax.set_title(title); ax.set_ylabel(yl, fontsize=6); ax.grid(axis="y", lw=.25)
    ax.set_ylim(0, max(100 * b[2] for b in bars) * 1.2 + 5)
save(fig, "fig_synth_fleurs.png")

# ---- Fig: robustness (variants + threshold sweep)
rob = pd.read_csv(OUT / "robustness.csv"); sw = pd.read_csv(OUT / "snap_threshold_sweep.csv")
fig, axs = plt.subplots(1, 2, figsize=(W, 1.9), gridspec_kw={"width_ratios": [1.1, 1]})
names = {"V0": "V0 full", "V1": "V1 no corr.", "V2": "V2 base+corr.", "V3": "V3 base", "V4": "V4 verified", "V5": "V5 clean"}
d = rob[(rob["sample"] == "S1") & rob.variant.str[:2].isin(names) & ~rob.variant.str.startswith("V5b")].reset_index(drop=True)
y = np.arange(len(d))
axs[0].errorbar(100 * d.exact, y, xerr=[100 * (d.exact - d.lo), 100 * (d.hi - d.exact)], fmt="o", ms=2.5, color=RED, capsize=1.5, lw=.6)
axs[0].set_yticks(y); axs[0].set_yticklabels([names[v[:2]] for v in d.variant]); axs[0].invert_yaxis()
axs[0].set_xlabel("Exact match, S1 (%)"); axs[0].grid(axis="x", lw=.25); axs[0].set_xlim(20, 90)
for (mdl, smp), c, ls in ((("Extended", "S1"), RED, "-"), (("Base (replication)", "S1"), BLUE, "-"), (("Extended", "S3"), RED, ":")):
    s = sw[(sw.model == mdl) & (sw["sample"] == smp)]
    axs[1].plot(s.threshold, 100 * s.exact, ls, marker="o", ms=2, lw=.8, color=c, label=f"{'Ext.' if mdl == 'Extended' else 'Base'} {smp}")
axs[1].plot(sw.threshold.unique(), [0] * sw.threshold.nunique(), "k--", lw=.6, label="wrong corr.")
axs[1].axvline(80, color="k", lw=.4, ls=":"); axs[1].set_xlabel("Correction threshold"); axs[1].set_ylabel("Exact match (%)")
axs[1].legend(frameon=False, fontsize=5); axs[1].grid(lw=.25); axs[1].set_ylim(-3, 95)
save(fig, "fig_robustness.png")
print("figures written to", FIG)

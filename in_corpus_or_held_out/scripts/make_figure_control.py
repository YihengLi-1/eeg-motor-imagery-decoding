"""Figure for the control-model section of the paper: accuracy on PhysioNet (in LaBraM's corpus) vs Cho2017.
Reads the matrix result files; uses the same splits as Table 2.
Usage: python scripts/make_figure_control.py  -> figures/figure_control.{pdf,png}
"""
import json, os, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT = os.environ.get("EEGFM_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root (EEGFM_ROOT overrides)
PHYS, CHO = f"{ROOT}/step3c_fullmatrix_results.json", f"{ROOT}/heldout/results_cho2017fix_matrix.json"   # 11/14: fixed Cho2017 loader (CHO_FIX=1)
KEYS = ["cbramodFT|broad_0.1-75", "fullFT|broad_0.1-75", "EEGNet|broad_0.1-75"]
def rows(path, key):
    d = json.load(open(path)); r = (d.get("results") or d).get(key)
    if not r: raise KeyError(f"{key} missing in {path}")   # no silent fallback to old published numbers
    return {x["seed"]: 100 * x["mean_acc"] for x in r}
# same splits as Table 2 (scripts/recompute_tables.py): only seeds every model finished on both datasets
SEEDS = sorted(set.intersection(*[set(rows(p, k)) for p in (PHYS, CHO) for k in KEYS]))
def stat(path, key, seeds=None):
    r = rows(path, key); a = np.array([r[s] for s in (seeds if seeds is not None else sorted(r))]); return a.mean(), a.std(ddof=1)
series = [  # label, colour, (physionet, cho2017)
    ("CBraMod (both held out)", "#2b6ca3", stat(PHYS, KEYS[0], SEEDS), stat(CHO, KEYS[0], SEEDS)),
    ("LaBraM (PhysioNet in corpus)", "#c0392b", stat(PHYS, KEYS[1], SEEDS), stat(CHO, KEYS[1], SEEDS)),
    ("EEGNet (from scratch)", "#7f8c8d", stat(PHYS, KEYS[2], SEEDS), stat(CHO, KEYS[2], SEEDS)),
]
rand = stat(CHO, "cbramodRand|broad_0.1-75")   # random-init CBraMod: its own splits (0-3), as in Table 2
fig, ax = plt.subplots(figsize=(6.2, 4.2))
for lab, col, (m0, s0), (m1, s1) in series:
    ax.errorbar([0, 1], [m0, m1], yerr=[s0, s1], color=col, marker="o", ms=7, lw=2.2, capsize=4,
                label=f"{lab}: {m0:.1f} → {m1:.1f}")
ax.errorbar([1.0], [rand[0]], yerr=[rand[1]], color="#2b6ca3", marker="s", ms=7, lw=0, elinewidth=1.5, capsize=4, mfc="white",
            label=f"CBraMod architecture, random init: {rand[0]:.1f}")
ax.axhline(50, ls=":", color="k", lw=1); ax.text(0.5, 50.6, "chance", ha="center", fontsize=9)
ax.set_xticks([0, 1]); ax.set_xticklabels(["PhysioNet", "Cho2017"], fontsize=12)
ax.set_xlim(-0.25, 1.25); ax.set_ylim(48, 92); ax.set_ylabel("Accuracy on held-out subjects (%)", fontsize=11)
ax.legend(fontsize=8.5, loc="upper right", frameon=False); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
os.makedirs(f"{ROOT}/figures", exist_ok=True)
for out in [f"{ROOT}/figures/figure_control.pdf", f"{ROOT}/figures/figure_control.png"]:
    fig.savefig(out, dpi=200)
print("splits:", SEEDS); print("series:", [(l, round(a[0],1), round(b[0],1)) for l,_,a,b in series], "rand", round(rand[0],1))

# -*- coding: utf-8 -*-
"""
-------------------------------------------------------------------------------
                           NeuroBED_ML – Regression
          Heatmap: targets × (grouped single-modality) mean test R²
-------------------------------------------------------------------------------
Description
- Rows: regression targets
- Cols: atomic modalities grouped as Neutral / Specific / Intrinsic
- Cell: mean test R² across single-modality models
-------------------------------------------------------------------------------
"""

# --------------------------- Imports ---------------------------
import glob
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.transforms import blended_transform_factory
from LR_Cmaps import get_continuous_cmap

# --------------------------- Paths -----------------------------
basedir = glob.glob('D:/NeuroBed_ML/analysis/* - models/')[0]
RESULTS_PKL = glob.glob(f"{basedir}/*crossModel*/*results/regression_results_allModels.pkl")[0]

outdir = Path(".")
outdir.mkdir(parents=True, exist_ok=True)

# --------------------------- Style -----------------------------
try:
    plt.style.use(f"{basedir}/../05 - utils/LR_ST2.mplstyle")
    plt.rcParams['font.family'] = 'Montserrat'
except Exception:
    pass


OUT_PNG    = "regr_heatmap_grouped.png"
OUT_SVG    = "regr_heatmap_grouped.svg"

# --------------------------- Config ----------------------------
SCORE_CANDIDATES = ["test_r2", "mean_test_r2", "r2", "score"]

GROUPS = {
    "Neutral":   ["bh_neu", "task_fMRI_neu"],
    "Specific":  ["bh_spec", "task_fMRI_spec"],
    "Intrinsic": ["MRI", "blood", "fMRI"],  # fMRI = rsfMRI
}
DISPLAY_NAME = {
    "bh_neu": "bh",
    "task_fMRI_neu": "task fMRI",
    "bh_spec": "bh",
    "task_fMRI_spec": "task fMRI",
    "MRI": "MRI",
    "blood": "blood",
    "fMRI": "rsfMRI",
}

# --------------------------- Load ------------------------------
df = pd.read_pickle(RESULTS_PKL)

score_col = next((c for c in SCORE_CANDIDATES if c in df.columns), None)
if score_col is None:
    raise ValueError(f"No score column found. Tried: {SCORE_CANDIDATES}")
df[score_col] = pd.to_numeric(df[score_col], errors="coerce")

def split_modalities(s):
    if pd.isna(s): return []
    return str(s).split("#")

# keep single-modality rows
if "model_type" in df.columns:
    sdf = df[df["model_type"].astype(str).str.lower() == "single"].copy()
else:
    df["atomic_modalities"] = df["modality"].apply(split_modalities)
    sdf = df[df["atomic_modalities"].apply(len) == 1].copy()

# ensure atomic_modalities present
if "atomic_modalities" not in sdf.columns:
    sdf["atomic_modalities"] = sdf["modality"].apply(split_modalities)

# --------------------------- Axes ------------------------------
targets = sorted(sdf["target"].dropna().unique().tolist())

present = sorted({m for lst in sdf["atomic_modalities"] for m in lst if m})
ordered_modalities = [m for g in GROUPS.values() for m in g if m in present]
ordered_modalities += [m for m in present if m not in ordered_modalities]
xlabels = [DISPLAY_NAME.get(m, m) for m in ordered_modalities]

group_names = list(GROUPS.keys())
lengths = [len([m for m in GROUPS[g] if m in ordered_modalities]) for g in group_names]
starts = np.cumsum([0] + lengths[:-1])
ends   = np.cumsum(lengths)
centers = [(s + e - 1) / 2 for s, e in zip(starts, ends)]

# --------------------------- Matrix ----------------------------
M = np.full((len(targets), len(ordered_modalities)), np.nan, dtype=float)
for i, tgt in enumerate(targets):
    sub_t = sdf[sdf["target"] == tgt]
    for j, m in enumerate(ordered_modalities):
        vals = sub_t[sub_t["atomic_modalities"].apply(lambda lst, mm=m: mm in lst)][score_col].dropna().values
        if vals.size:
            M[i, j] = float(np.mean(vals))

valid = np.isfinite(M)
vmin = float(np.nanmin(M)) if valid.any() else 0.0
vmax = float(np.nanmax(M)) if valid.any() else 0.5
if not np.isfinite(vmin): vmin = 0.0
if not np.isfinite(vmax): vmax = 0.5

# --------------------------- Plot ------------------------------
fig, ax = plt.subplots(figsize=(10, max(4.0, 0.35*len(targets)+1)))
cmap = get_continuous_cmap(['#8A9EFF','#c4ceff','#fffacd','#FFF69B'])
im = ax.imshow(M, aspect="auto", vmin=vmin, vmax=vmax, cmap=cmap)

ax.set_xticks(range(len(ordered_modalities)))
ax.set_xticklabels(xlabels, rotation=0, ha="center")
ax.xaxis.grid(False, which='both')
ax.yaxis.grid(False, which='both')

ax.set_yticks(range(len(targets)))
ax.set_yticklabels([str(t).replace("_severity","").replace("_","-").replace('history','fluctuations').title() for t in targets])

for s in ['top','bottom','left','right']:
    ax.spines[s].set_color('k')
    ax.spines[s].set_linewidth(0.5)

cbar = plt.colorbar(im, ax=ax)
cbar.set_label("Mean test R²")

for e in ends[:-1]:
    ax.axvline(e - 0.5, color="#2b2b2b", lw=1.6, alpha=0.9)

fig.subplots_adjust(bottom=0.28)
trans = blended_transform_factory(ax.transData, ax.transAxes)
y_label = -0.12
y_bar   = -0.10
tick_drop = 0.03

for name, s, e, c in zip(group_names, starts, ends, centers):
    ax.hlines(y_bar, s - 0.5, e - 0.5, transform=trans, color="k", lw=1.2, clip_on=False)
    ax.vlines([s - 0.5, e - 0.5], y_bar, y_bar - tick_drop, transform=trans, color="k", lw=1.2, clip_on=False)
    ax.text(c, y_label, name, ha="center", va="top", transform=trans, fontsize=12, fontweight="bold")

mid = (vmin + vmax) / 2.0
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        v = M[i, j]
        if np.isfinite(v):
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=10, color=("k" if v >= mid else "black"))

plt.tight_layout()
print(f"Saved → {Path(OUT_PNG).resolve()}")
# fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
# fig.savefig(OUT_SVG, bbox_inches="tight")

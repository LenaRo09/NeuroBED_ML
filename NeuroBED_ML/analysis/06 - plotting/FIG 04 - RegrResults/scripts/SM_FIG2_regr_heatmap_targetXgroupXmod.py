# -*- coding: utf-8 -*-
"""
-------------------------------------------------------------------------------
                         NeuroBED_ML Visualization
 Heatmap — (group × target) × grouped single-modality (mean test R²)
-------------------------------------------------------------------------------
Author : Lenar
Created: 2025-09-18
-------------------------------------------------------------------------------

Description
-----------
- Single-modality only; rows are (group × target), columns are grouped atomic
  modalities (Neutral / Specific / Intrinsic). Cells show mean test R².

Inputs
------
- regression_results_allModels.pkl

Outputs
-------
- SM_regr_heatmap_targetXmodXgroup.(png|svg|pdf)
-------------------------------------------------------------------------------
"""

# --------------------------- Imports ---------------------------
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.transforms import blended_transform_factory
import glob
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

# --------------------------- Config ----------------------------
SCORE_COLS_TRY = ["test_r2", "mean_test_r2", "r2", "score"]
VMIN, VMAX = -0.05, 0.50
cmap = get_continuous_cmap(['#8A9EFF','#c4ceff','#fffacd','#FFF69B'])

grouped = {
    "Neutral":  ["bh_neu", "task_fMRI_neu"],
    "Specific": ["bh_spec", "task_fMRI_spec"],
    "Intrinsic": ["MRI", "blood", "fMRI"],
}
display_name = {
    "bh_neu": "bh",
    "task_fMRI_neu": "task fMRI",
    "bh_spec": "bh",
    "task_fMRI_spec": "task fMRI",
    "MRI": "MRI",
    "blood": "blood",
    "fMRI": "rsfMRI",
}

# --------------------------- Load -----------------------------
df = pd.read_pickle(RESULTS_PKL)

score_col = next((c for c in SCORE_COLS_TRY if c in df.columns), None)
if score_col is None:
    raise ValueError(f"None of {SCORE_COLS_TRY} in columns: {list(df.columns)}")
df[score_col] = pd.to_numeric(df[score_col], errors="coerce")

def split_modalities(s):
    if pd.isna(s): return []
    return str(s).split("#")

df = df[df["model_type"].astype(str).str.lower() == "single"].copy()
df["atomic_modalities"] = df["modality"].apply(split_modalities)

def pretty_target(t):
    s = str(t).replace("_severity", "").replace("_", " ")
    if 'weight' in s: s = 'Weight fluctuations'
    return s[0].upper() + s[1:]

group_order  = ["PAT", "HC", "all", "BED", "BN"]
if "group" not in df.columns:
    df["group"] = "(all)"

targets     = sorted(df["target"].dropna().unique().tolist())
atomic_mods = sorted({m for mods in df["atomic_modalities"] for m in mods if m})

ordered_modalities = [m for grp in grouped.values() for m in grp if m in atomic_mods]
ordered_modalities += [m for m in atomic_mods if m not in ordered_modalities]

pairs = []
for t in targets:
    sub_t = df[df["target"] == t]
    if sub_t.empty: continue
    for g in group_order:
        if (sub_t["group"].astype(str) == g).any():
            pairs.append((g, t))

M = np.full((len(pairs), len(ordered_modalities)), np.nan, dtype=float)
for i, (g, tgt) in enumerate(pairs):
    sub_gt = df[(df["group"].astype(str) == g) & (df["target"] == tgt)]
    for j, m in enumerate(ordered_modalities):
        vals = sub_gt[sub_gt["atomic_modalities"].apply(lambda lst, mm=m: mm in lst)][score_col].dropna().values
        if len(vals) > 0:
            M[i, j] = float(np.mean(vals))

# --------------------------- Draw ------------------------------
fig, ax = plt.subplots(figsize=(11, max(4, 0.45*len(pairs)+2)))
im = ax.imshow(M, aspect="auto", vmin=VMIN, vmax=VMAX, cmap=cmap)

ylabels = [f"{pretty_target(t)} ({g})" for g, t in pairs]
ax.set_yticks(range(len(pairs))); ax.set_yticklabels(ylabels)

xlabels_bottom = [display_name.get(m, m) for m in ordered_modalities]
ax.set_xticks(range(len(ordered_modalities))); ax.set_xticklabels(xlabels_bottom, rotation=0, ha="center")

cbar = plt.colorbar(im, ax=ax); cbar.set_label("Mean test R²")

lengths = [len([m for m in grouped[g] if m in ordered_modalities]) for g in grouped]
starts = np.cumsum([0] + lengths[:-1]); ends = np.cumsum(lengths)
centers = [(s + e - 1) / 2 for s, e in zip(starts, ends)]; group_names = list(grouped.keys())

for e in ends[:-1]: ax.axvline(e - 0.5, color="k", lw=2, alpha=0.85)

fig.subplots_adjust(bottom=0.28)
trans = blended_transform_factory(ax.transData, ax.transAxes)
y_label = -0.03; y_bar = -0.025; tick_drop = 0.015
for name, s, e, c in zip(group_names, starts, ends, centers):
    ax.hlines(y_bar, s - 0.5, e - 0.5, transform=trans, color="k", lw=1.2, clip_on=False)
    ax.vlines([s - 0.5, e - 0.5], y_bar, y_bar - tick_drop, transform=trans, color="k", lw=1.2, clip_on=False)
    ax.text(c, y_label, name, ha="center", va="top", transform=trans, fontsize=13, fontweight="bold")

mid = (VMIN + VMAX) / 2.0
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        v = M[i, j]
        if np.isfinite(v):
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=11, color="k")

ax.set_title("Mean test R² by group × target × single modality")
fig.tight_layout()
#plt.savefig("SM_regr_heatmap_targetXmodXgroup.png", dpi=300, bbox_inches="tight")
#plt.savefig("SM_regr_heatmap_targetXmodXgroup.svg", bbox_inches="tight")
#plt.savefig("SM_regr_heatmap_targetXmodXgroup.pdf", bbox_inches="tight")
print("Saved → SM_regr_heatmap_targetXmodXgroup.(png|svg|pdf)")

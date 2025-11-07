# -*- coding: utf-8 -*-
"""
-------------------------------------------------------------------------------
                          NeuroBED_ML Visualization
             Target × Modality Presence Heatmap (Classification)
-------------------------------------------------------------------------------
Author : Lenar
Created: 2025-08-30


Description
-----------
Generates a target × modality heatmap summarizing the contribution of each
atomic modality to classification performance.

Rows  : classification targets (e.g., BEDvsBN, BNvsCON_BN, PATvsCON)
Cols  : atomic modalities (e.g., MRI, fMRI, blood, task_fMRI_spec, ...)
Cell  : mean cross-validated balanced accuracy across all models that
        include that modality.

Visual grouping:
- Neutral modalities: behavioral (bh_neu), task fMRI (neutral)
- Specific modalities: behavioral (bh_spec), task fMRI (food-specific)
- Intrinsic modalities: MRI, rsfMRI, blood

-------------------------------------------------------------------------------
"""

# ---------------------- Imports ----------------------
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.transforms import blended_transform_factory
import glob
from LR_Cmaps import get_continuous_cmap


# ---------------------- Colormap ----------------------
cmap = get_continuous_cmap(['#0000FF', '#7f7fff', '#e798a7', '#DD6D82'])


# ---------------------- Paths & Style ----------------------
basepath = "D:/NeuroBed_ML/analysis/"

plt.style.use(basepath + '05 - utils/LR_ST2.mplstyle')
fonts = ['Poppins', 'Montserrat', 'Manrope', 'Figtree', 'Helvetica',
         'Roboto', 'Quicksand', 'Arial']
plt.rcParams['font.family'] = 'Montserrat'
print('Current font:', plt.rcParams['font.family'][0])

# ---------------------- User Paths ----------------------
MODEL_DIRS  = [
    Path(f"{basepath}04 - models/02 - model1_singleModality/02 - output/result_files"),
    Path(f"{basepath}04 - models/03 - model2_combinedModalities/02 - output/result_files"),
]
OUT_DIR     = Path(".")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------- Parameters ----------------------
INPUT_PATH = glob.glob(f"{basepath}/*models/*crossModel*/*results/classification_results_allModels.pkl")[0]
SCORE_COL  = "test_balanced_accuracy"
OUT_PATH   = "heatmap_target_modality.png"
TITLE      = "Mean balanced accuracy by target × modality presence"
VMIN       = 0.50
VMAX       = None


# ---------------------- Load Data ----------------------
df = pd.read_pickle(INPUT_PATH)

if SCORE_COL not in df.columns:
    raise ValueError(f"Score column '{SCORE_COL}' not found. Available: {list(df.columns)}")

df[SCORE_COL] = pd.to_numeric(df[SCORE_COL], errors="coerce")


# ---------------------- Parse Modalities ----------------------
def split_modalities(s):
    if pd.isna(s):
        return []
    return str(s).split("#")

df["atomic_modalities"] = df["modality"].apply(split_modalities)
df = df[df['model_type'].str.lower() == 'single']  # keep single-modality models


# ---------------------- Aggregate Scores ----------------------
targets = sorted(df["target"].dropna().unique().tolist())
atomic_mods = sorted({m for mods in df["atomic_modalities"] for m in mods if m})

M = np.full((len(targets), len(atomic_mods)), np.nan, dtype=float)
for i, tgt in enumerate(targets):
    sub = df[df["target"] == tgt]
    for j, m in enumerate(atomic_mods):
        vals = sub[sub["atomic_modalities"].apply(lambda lst, mm=m: mm in lst)][SCORE_COL].dropna().values
        if len(vals) > 0:
            M[i, j] = float(np.mean(vals))

vmax = VMAX if VMAX is not None else (np.nanmax(M) if np.isfinite(np.nanmax(M)) else 0.8)


# ---------------------- Grouped Layout ----------------------
grouped = {
    "Neutral":   ["bh_neu", "task_fMRI_neu"],
    "Specific":  ["bh_spec", "task_fMRI_spec"],
    "Intrinsic": ["MRI", "blood", "fMRI"],  # fMRI = rsfMRI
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

ordered_modalities = [m for grp in grouped.values() for m in grp if m in atomic_mods]
ordered_modalities += [m for m in atomic_mods if m not in ordered_modalities]

col_idx = [atomic_mods.index(m) for m in ordered_modalities]
M_plot = M[:, col_idx]
xlabels_bottom = [display_name.get(m, m) for m in ordered_modalities]

lengths = [len([m for m in grouped[g] if m in ordered_modalities]) for g in grouped]
starts = np.cumsum([0] + lengths[:-1])
ends   = np.cumsum(lengths)
centers = [(s + e - 1) / 2 for s, e in zip(starts, ends)]
group_names = list(grouped.keys())


# ---------------------- Plot Heatmap ----------------------
fig, ax = plt.subplots(figsize=(10, 5))
im = ax.imshow(M_plot, aspect="auto", vmin=0.4, vmax=1, cmap=cmap)

ax.set_xticks(range(len(xlabels_bottom)))
ax.set_xticklabels(xlabels_bottom, rotation=0, ha="center")

ax.set_yticks(range(len(targets)))
ax.set_yticklabels(['BED vs BN', 'BED vs owHC', 'BN vs nwHC', 'Patients vs \nControls'])

cbar = plt.colorbar(im, ax=ax)
cbar.set_label("Mean balanced accuracy")

# Group dividers
for e in ends[:-1]:
    ax.axvline(e - 0.5, color="k", lw=2, alpha=0.85)

if "Specific" in group_names:
    spec_end = ends[group_names.index("Specific")]
    ax.axvline(spec_end - 0.5, color="#2b2b2b", lw=2.0, alpha=0.85)

ax.spines.top.set_visible(True)
ax.spines.right.set_visible(True)


# ---------------------- Group Labels + Brackets ----------------------
fig.subplots_adjust(bottom=0.28)
trans = blended_transform_factory(ax.transData, ax.transAxes)

y_label = -0.1
y_bar   = -0.08
tick_drop = 0.03

for name, s, e, c in zip(group_names, starts, ends, centers):
    ax.hlines(y_bar, s - 0.5, e - 0.5, transform=trans, color="k", lw=1.2, clip_on=False)
    ax.vlines([s - 0.5, e - 0.5], y_bar, y_bar - tick_drop, transform=trans, color="k", lw=1.2, clip_on=False)
    ax.text(c, y_label, name, ha="center", va="top", transform=trans,
            fontsize=13, fontweight="bold")


# ---------------------- Cell Annotations ----------------------
midpoint = (VMIN + vmax) / 2.0
for i in range(M_plot.shape[0]):
    for j in range(M_plot.shape[1]):
        val = M_plot[i, j]
        if np.isfinite(val):
            txt_color = "white" if val >= midpoint else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=12, color=txt_color)


# ---------------------- Save Figure ----------------------
fig.tight_layout()
Path(OUT_PATH).parent.mkdir(parents=True, exist_ok=True)
#fig.savefig('A_class_heatmap_targetXmod.png', dpi=300, bbox_inches="tight")
#fig.savefig('A_class_heatmap_targetXmod.svg', bbox_inches="tight")

print(f"Saved heatmap to: {Path(OUT_PATH).resolve()}")
# --------------------------------------------------------------------

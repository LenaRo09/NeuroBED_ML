# -*- coding: utf-8 -*-
"""
-------------------------------------------------------------------------------
                            NeuroBED_ML Visualization
        Confusion-matrix grid: Best SINGLE (top) vs Best MULTI (bottom)
-------------------------------------------------------------------------------
Author : Lenar
Created: 2025-09-18
-------------------------------------------------------------------------------

Description
-----------
- For each classification target, find the best single-modality model and the
  best multimodal model (by mean test bACC across CV folds).
- Build row-normalized confusion matrices from inspector fold predictions:
  top row = best SINGLE per target, bottom row = best MULTI per target.
- Titles show target and the (single / multi) modality strings (no bACC).

Inputs
------
- classification_results_allModels.pkl  (cross-model aggregation)
- Model pickle files with 'scores' DataFrame and 'inspector'.folds.predict()

Outputs
-------
- D_confusion_matrices_grid.png / D_confusion_matrices_grid.svg
-------------------------------------------------------------------------------
"""
from pathlib import Path
import pickle, glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from LR_Cmaps import get_continuous_cmap

# ------------------ USER SETTINGS ------------------
basedir = glob.glob('D:/NeuroBed_ML/analysis/* - models/')[0]

results_pkl = glob.glob(f"{basedir}/*crossModel*/*results/classification_results_allModels.pkl")[0]

model_dirs_single = [
    Path(f"{basedir}/02 - model1_singleModality/02 - output/result_files"),
]
model_dirs_multi = [
    Path(f"{basedir}/03 - model2_combinedModalities/02 - output/result_files"),
]

outdir = Path(".")
outdir.mkdir(parents=True, exist_ok=True)

SCORES_COL = "test_balanced_accuracy"  # fold-wise column in obj["scores"]

# ---- Aliases used below (so later names exist without changing logic)
RESULTS_PKL       = results_pkl
MODEL_DIRS_SINGLE = model_dirs_single
MODEL_DIRS_MULTI  = model_dirs_multi
BASE              = Path(basedir).parent  # -> D:/NeuroBed_ML/analysis

# (optional) style
try:
    plt.style.use(BASE / "05 - utils/LR_ST2.mplstyle")
    plt.rcParams['font.family'] = 'Montserrat'
except Exception:
    pass

# ---------------------------------------------------
def true_pred_from_repeats(pred_df: pd.DataFrame,
                           target_col: str = "target",
                           repeat_regex: str = r"^repeat\d+_p0$"):
    rep_df = pred_df.filter(regex=repeat_regex)
    if rep_df.shape[1] == 0:
        raise ValueError(f"No columns matched {repeat_regex}. Got: {list(pred_df.columns)}")
    vote_frac = rep_df.astype(float).mean(axis=1).to_numpy()
    y_hat0 = (vote_frac >= 0.5).astype(int)
    y_true = pd.to_numeric(pred_df[target_col], errors="coerce").astype(int).to_numpy()
    b0 = balanced_accuracy_score(y_true, y_hat0)
    b1 = balanced_accuracy_score(y_true, 1 - y_hat0)
    y_pred = y_hat0 if b0 >= b1 else (1 - y_hat0)
    return y_true, y_pred, vote_frac

def find_file(mid: int, dirs) -> Path | None:
    mid = int(mid)
    for d in dirs:
        if not d.exists():
            continue
        hits = sorted(list(d.glob(f"*{mid:03}*.pkl")) + list(d.glob(f"*{mid}*.pkl")))
        if hits:
            return hits[0]
    return None

def load_pickle(p: Path):
    with open(p, "rb") as f:
        return pickle.load(f)

def get_fold_bacc_from_model(obj, col=SCORES_COL) -> np.ndarray:
    scores = obj["scores"]
    return scores[col].astype(float).to_numpy()

# ---- Load summary results
res = pd.read_pickle(RESULTS_PKL)
target_col = "target" if "target" in res.columns else res.columns[0]
mod_col    = "modalities" if "modalities" in res.columns else "modality"
mid_col    = "model_id"
score_col  = "test_balanced_accuracy"

df = res[[target_col, mod_col, mid_col, score_col]].copy()
df.columns = ["target", "modality", "model_id", "score"]

# tag single vs multi (simple rule: '#' → multi)
df["kind"] = np.where(df["modality"].astype(str).str.contains("#"), "multi", "single")

# best single / multi per target by mean score
agg = (df.groupby(["target","model_id","modality","kind"], as_index=False)
         .agg(mean_bacc=("score","mean")))
best_single = (agg[agg.kind=="single"]
               .sort_values(["target","mean_bacc"], ascending=[True, False])
               .groupby("target", as_index=False).head(1))
best_multi  = (agg[agg.kind=="multi"]
               .sort_values(["target","mean_bacc"], ascending=[True, False])
               .groupby("target", as_index=False).head(1))

targets = sorted(set(best_single.target) | set(best_multi.target))

# ---- Human-readable class labels per target (0=neg, 1=pos) ----
# Abbreviate PATvsCON to HC/PAT to avoid overlap
pos_labels = {
    'BEDvsCON_BED': {0: 'ovHC',  1: 'BED', 'title':'BED vs ovHC'},
    'BNvsCON_BN':   {0: 'nwHC',  1: 'BN',  'title':'BN vs nwHC'},
    'BEDvsBN':      {0: 'BN',    1: 'BED', 'title':'BED vs BN'},
    'PATvsCON':     {0: 'HC',    1: 'PAT', 'title':'Patients vs\n Controls'},
}

# ---- Build CMs (row-normalized) for grid (top: single, bottom: multi) ----
cm_single, cm_multi = {}, {}
mod_single, mod_multi = {}, {}
tick_text = {}  # target -> [neg_label, pos_label]

for t in targets:
    tick_text[t] = [pos_labels.get(t, {}).get(0, "0"),
                    pos_labels.get(t, {}).get(1, "1")]

    # SINGLE
    rs = best_single[best_single["target"] == t]
    if not rs.empty:
        mp = find_file(int(rs["model_id"].iloc[0]), MODEL_DIRS_SINGLE)
        if mp is not None:
            obj = load_pickle(mp)
            pred_df = obj["inspector"].folds.predict()
            y_true, y_pred, _ = true_pred_from_repeats(pred_df)
            cm_single[t] = confusion_matrix(y_true, y_pred, labels=[0, 1], normalize="true")
            mod_single[t] = rs["modality"].iloc[0]
    else:
        mod_single[t] = None

    # MULTI
    rm = best_multi[best_multi["target"] == t]
    if not rm.empty:
        mp = find_file(int(rm["model_id"].iloc[0]), MODEL_DIRS_MULTI)
        if mp is not None:
            obj = load_pickle(mp)
            pred_df = obj["inspector"].folds.predict()
            y_true, y_pred, _ = true_pred_from_repeats(pred_df)
            cm_multi[t] = confusion_matrix(y_true, y_pred, labels=[0, 1], normalize="true")
            mod_multi[t] = rm["modality"].iloc[0]
    else:
        mod_multi[t] = None

# ---- Plot a 2 × N grid (row 0: single, row 1: multi) with shared colorbar ----
ncol = len(targets)
fig, axes = plt.subplots(2, ncol, figsize=(2.5 * max(2, ncol), 5), constrained_layout=False)
if ncol == 1:
    axes = np.array([[axes[0]], [axes[1]]])  # ensure 2×N shape

cmap = get_continuous_cmap(['#0000FF','#7f7fff','#e798a7','#DD6D82'])
last_im = None

for j, t in enumerate(targets):
    ticks = tick_text[t]

    # ----- top row: SINGLE -----
    ax = axes[0, j]
    cm = cm_single.get(t)
    if cm is not None:
        im = ax.imshow(cm, vmin=0.0, vmax=1.0, cmap=cmap)
        last_im = im
        # numbers
        for r in range(2):
            for c in range(2):
                val = cm[r, c]
                ax.text(c, r, f"{val:.2f}", ha="center", va="center",
                        color=("white" if val > 0.5 else "black"), fontsize=13)
        # title
        mod_name = (mod_single.get(t) or "N/A").replace("#", " + ")
        if 'task' in mod_name: mod_name = 'task fMRI (specific)'
        if mod_name == 'fMRI': mod_name = 'rsfMRI'
        ax.set_title(f"{pos_labels[t]['title']}\n{mod_name}", fontsize=13)
    else:
        ax.text(0.5, 0.5, "No single model", ha="center", va="center", fontsize=13)
        ax.set_title(f"{pos_labels.get(t,{}).get('title', t)}\nN/A", fontsize=13)

    # precise y tick placement & centering
    ax.set_ylim(-0.5, 1.5)
    ax.set_yticks([0, 1])
    ylabs = ax.set_yticklabels(ticks, rotation=90)
    for lab in ylabs:
        lab.set_va('center')
        lab.set_ha('center')
        lab.set_rotation_mode('anchor')
    ax.tick_params(axis='y', pad=10, length=0)

    # x ticks only on bottom row
    ax.set_xticks([0, 1])
    ax.set_xticklabels([])

    ax.spines.top.set_visible(True)
    ax.spines.right.set_visible(True)

    # ----- bottom row: MULTI -----
    ax = axes[1, j]
    cm = cm_multi.get(t)
    if cm is not None:
        im = ax.imshow(cm, vmin=0.0, vmax=1.0, cmap=cmap)
        last_im = im
        for r in range(2):
            for c in range(2):
                val = cm[r, c]
                ax.text(c, r, f"{val:.2f}", ha="center", va="center",
                        color=("white" if val > 0.5 else "black"), fontsize=15)
        mod_name = (mod_multi.get(t) or "N/A").replace("#", " + ")
        mod_name = mod_name.replace('bh_spec','bh (specific)').replace('bh_neu','bh (neutral)').replace('fMRI','rsfMRI')
        ax.set_title(f"{mod_name}", fontsize=13)
    else:
        ax.text(0.5, 0.5, "No multi model", ha="center", va="center", fontsize=15)
        ax.set_title("N/A", fontsize=13)

    ax.set_ylim(-0.5, 1.5)
    ax.set_yticks([0, 1])
    ylabs = ax.set_yticklabels(ticks, rotation=90)
    for lab in ylabs:
        lab.set_va('center')
        lab.set_ha('center')
        lab.set_rotation_mode('anchor')
    ax.tick_params(axis='y', pad=10, length=0)

    ax.set_xticks([0, 1])
    ax.set_xticklabels(ticks, rotation=0, ha="center")

    ax.spines.top.set_visible(True)
    ax.spines.right.set_visible(True)

# shared x-label for bottom row
for ax in axes[1, :]:
    ax.set_xlabel("Predicted", fontsize=17)

# Layout & colorbar
fig.subplots_adjust(left=0.20, right=0.94, top=0.90, bottom=0.12, wspace=0.25, hspace=0.35)

if last_im is not None:
    cbar = fig.colorbar(
        last_im,
        ax=axes.ravel().tolist(),
        orientation="vertical",
        location="right",
        fraction=0.015,
        pad=0.05,
        aspect=30
    )
    cbar.set_label("Row-normalized proportion", fontsize=15)

# -------- Centered row y-labels (after layout & colorbar) --------
fig.canvas.draw()
row0_boxes = [ax.get_position() for ax in axes[0, :]]
row1_boxes = [ax.get_position() for ax in axes[1, :]]
ycenter_single = 0.5 * (min(b.y0 for b in row0_boxes) + max(b.y1 for b in row0_boxes))
ycenter_multi  = 0.5 * (min(b.y0 for b in row1_boxes) + max(b.y1 for b in row1_boxes))
left_edge = min(b.x0 for b in row0_boxes + row1_boxes)
x_label = left_edge - 0.05
fig.text(x_label, ycenter_single, "True (single)", va="center", ha="center",
         rotation="vertical", fontsize=17, fontweight="normal")
fig.text(x_label, ycenter_multi,  "True (multi)",  va="center", ha="center",
         rotation="vertical", fontsize=17, fontweight="normal")

# Save
#plt.savefig("D_confusion_matrices_grid.png", dpi=300, bbox_inches="tight")
#plt.savefig("D_confusion_matrices_grid.svg", bbox_inches="tight")

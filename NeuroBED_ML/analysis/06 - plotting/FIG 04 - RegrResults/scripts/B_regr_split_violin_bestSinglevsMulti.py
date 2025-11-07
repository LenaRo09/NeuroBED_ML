# -*- coding: utf-8 -*-
"""
-------------------------------------------------------------------------------
                         NeuroBED_ML Visualization
 Split violins — best SINGLE vs best MULTI per target × group (R²)
-------------------------------------------------------------------------------
Author : Lenar
Created: 2025-09-18
-------------------------------------------------------------------------------
"""

# --------------------------- Imports ---------------------------
import glob
from pathlib import Path
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# --------------------------- Paths -----------------------------
basedir = glob.glob('D:/NeuroBed_ML/analysis/* - models/')[0]
RESULTS_PKL = glob.glob(f"{basedir}/*crossModel*/*results/regression_results_allModels.pkl")[0]

model_dirs_single = [
    Path(f"{basedir}/02 - model1_singleModality/02 - output/result_files"),
]
model_dirs_multi = [
    Path(f"{basedir}/03 - model2_combinedModalities/02 - output/result_files"),
]

outdir = Path(".")
outdir.mkdir(parents=True, exist_ok=True)

# keep your original downstream names if you used them
MODEL_DIRS_SINGLE = model_dirs_single
MODEL_DIRS_MULTI  = model_dirs_multi
SCORES_COL        = "test_r2"

# --------------------------- Style -----------------------------
try:
    plt.style.use(f"{basedir}/../05 - utils/LR_ST2.mplstyle")
    plt.rcParams['font.family'] = 'Montserrat'
except Exception:
    pass


# --------------------------- (rest unchanged) ------------------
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

def get_fold_r2_from_model(obj, col=SCORES_COL) -> np.ndarray:
    s = pd.to_numeric(obj["scores"][col], errors="coerce").dropna()
    return s.to_numpy()

res = pd.read_pickle(RESULTS_PKL)

def pick_col(cols, candidates):
    for c in candidates:
        if c in cols:
            return c
    raise KeyError(f"None of {candidates} found in columns: {list(cols)}")

target_col = pick_col(res.columns, ["target","task","task_name"])
mod_col    = pick_col(res.columns, ["modalities","modality","modality_combination","feature_set"])
mid_col    = pick_col(res.columns, ["model_id","id","modelid"])
score_col  = pick_col(res.columns, ["test_r2","mean_test_r2","r2","score"])

if "group" not in res.columns:
    raise ValueError("Results table lacks a 'group' column; needed to split by cohort on the grid.")

df = res[[target_col, "group", mod_col, mid_col, score_col]].copy()
df.columns = ["target", "group", "modality", "model_id", "score"]
df["score"] = pd.to_numeric(df["score"], errors="coerce")

if "model_type" in res.columns:
    kind_from_type = res["model_type"].astype(str).str.lower()
    df["kind"] = kind_from_type.reindex(df.index).map({"single":"single","combined":"multi","multi":"multi"})
else:
    df["kind"] = np.where(df["modality"].astype(str).str.contains("#"), "multi", "single")

agg = (df.groupby(["target","group","model_id","modality","kind"], as_index=False)
         .agg(mean_score=("score","mean")))

best_single = (agg[agg.kind=="single"]
               .sort_values(["target","group","mean_score"], ascending=[True, True, False])
               .groupby(["target","group"], as_index=False).head(1))

best_multi  = (agg[agg.kind=="multi"]
               .sort_values(["target","group","mean_score"], ascending=[True, True, False])
               .groupby(["target","group"], as_index=False).head(1))

targets = sorted(df["target"].dropna().unique().tolist())
groups  = sorted(df["group"].dropna().unique().tolist())

vals_single, vals_multi = {}, {}

for t in targets:
    for g in groups:
        rs = best_single[(best_single["target"]==t) & (best_single["group"]==g)]
        if not rs.empty:
            midS = int(rs["model_id"].iloc[0])
            fpS = find_file(midS, MODEL_DIRS_SINGLE)
            if fpS is not None:
                objS = load_pickle(fpS)
                arrS = get_fold_r2_from_model(objS, SCORES_COL)
                if arrS.size > 0:
                    vals_single[(t,g)] = arrS
        rm = best_multi[(best_multi["target"]==t) & (best_multi["group"]==g)]
        if not rm.empty:
            midM = int(rm["model_id"].iloc[0])
            fpM = find_file(midM, MODEL_DIRS_MULTI)
            if fpM is not None:
                objM = load_pickle(fpM)
                arrM = get_fold_r2_from_model(objM, SCORES_COL)
                if arrM.size > 0:
                    vals_multi[(t,g)] = arrM

all_vals = []
for v in vals_single.values(): all_vals.extend(v.tolist())
for v in vals_multi.values():  all_vals.extend(v.tolist())
if len(all_vals) == 0:
    raise SystemExit("No per-fold R² values found in any selected best models.")

ymin, ymax = -0.5, 0.5

n_rows, n_cols = len(targets), len(groups)
fig_w = max(8, 2.1 * n_cols)
fig_h = max(5, 1.8 * n_rows)
fig, axes = plt.subplots(n_rows, n_cols, figsize=(fig_w, fig_h), squeeze=False)

cSf, cSe = "#DAD5FA", "#8A9EFF"
cMf, cMe = "#eeb6c0", "#DD6D82"
width = 0.7
half_scale = 1.0
rng = np.random.default_rng(42)

def half_violin(ax, xpos, data, side="left", face="#ccc", edge="#333", w=width, scale=half_scale):
    data = np.asarray(data, float)
    data = data[np.isfinite(data)]
    if data.size == 0: return
    vp = ax.violinplot([data], positions=[xpos], widths=w,
                       showmeans=False, showmedians=False, showextrema=False)
    body = vp['bodies'][0]
    body.set_alpha(0.45); body.set_facecolor(face); body.set_edgecolor(edge); body.set_clip_on(False)
    verts = body.get_paths()[0].vertices
    if side == "left":
        verts[:,0] = np.minimum(verts[:,0], xpos); verts[:,0] = xpos - (xpos - verts[:,0]) * scale; xshift = -0.12
    else:
        verts[:,0] = np.maximum(verts[:,0], xpos); verts[:,0] = xpos + (verts[:,0] - xpos) * scale; xshift =  0.12
    jitter = (rng.random(len(data)) - 0.5) * (w * 0.35)
    ax.scatter(np.full_like(data, xpos) + xshift + jitter, data,
               s=18, color=edge, edgecolors="white", linewidths=0.4, alpha=0.9, zorder=3, clip_on=False)
    m = float(np.nanmean(data))
    se = float(np.nanstd(data, ddof=1) / max(1, np.sqrt(np.sum(np.isfinite(data)))))
    ax.errorbar(xpos + xshift, m, yerr=se, fmt="s", ms=5, color=edge, capsize=2.5, lw=1.1, zorder=5)

for i, t in enumerate(targets):
    for j, g in enumerate(groups):
        ax = axes[i, j]
        if (t,g) in vals_single:
            half_violin(ax, 0.0, vals_single[(t,g)], "left",  cSf, cSe)
        if (t,g) in vals_multi:
            half_violin(ax, 0.0, vals_multi[(t,g)],  "right", cMf, cMe)
        ax.axhline(0.0, ls="--", lw=0.9, color="#97a1aa")
        ax.set_xlim(-0.8, 0.8)
        ax.set_ylim(ymin - 0.02*(ymax-ymin), ymax + 0.02*(ymax-ymin))
        ax.set_xticks([])
        if j == 0: ax.tick_params(axis='y', labelsize=12)
        else:      ax.set_yticklabels([])
        if i == 0: ax.set_title(str(g), fontsize=14, pad=6)
        if j == 0: ax.set_ylabel(str(t).replace("_severity","").replace("_"," ").title(), fontsize=14)

handles = [
    plt.Line2D([0],[0], marker='s', color=cSe, markerfacecolor=cSf, lw=0, label="Best single"),
    plt.Line2D([0],[0], marker='s', color=cMe, markerfacecolor=cMf, lw=0, label="Best multi"),
]
fig.legend(handles=handles, loc="upper right", frameon=False, bbox_to_anchor=(0.98, 0.98))

plt.tight_layout(rect=[0.02, 0.02, 0.98, 0.95])
#fig.savefig("B_regr_split_violins_grid.png", dpi=300)
#fig.savefig("B_regr_split_violins_grid.svg")
print("Saved → B_regr_split_violins_grid.(png|svg)")

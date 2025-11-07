# -*- coding: utf-8 -*-
"""
-------------------------------------------------------------------------------
                         NeuroBED_ML Visualization
      Split-Violin (best SINGLE vs best MULTI) + Perf vs #Modalities
-------------------------------------------------------------------------------
Author : lenar
Created: 2025-09-18

Description
-----------
- Loads cross-model classification results, tags single vs multi,
  and plots performance vs number of combined modalities per target.

Inputs
------
- classification_results_allModels.pkl (cross-model aggregation output)

Outputs
-------
- perf_vs_num_modalities_by_target_2x2_p*.png / .svg
-------------------------------------------------------------------------------
"""

# --------------------------- Imports ---------------------------
from pathlib import Path
import pickle, re, glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import balanced_accuracy_score, confusion_matrix


# --------------------------- Paths -----------------------------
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

# Aliases for downstream code that referenced uppercase names
RESULTS_PKL       = results_pkl
MODEL_DIRS_SINGLE = model_dirs_single
MODEL_DIRS_MULTI  = model_dirs_multi
SCORES_COL        = "test_balanced_accuracy"  # fold-wise column in obj["scores"]

# --------------------------- Style -----------------------------
try:
    plt.style.use(f"{basedir}/../05 - utils/LR_ST2.mplstyle")
    plt.rcParams['font.family'] = 'Montserrat'
except Exception:
    pass


# ---------------------------------------------------------------
def true_pred_from_repeats(pred_df: pd.DataFrame,
                           target_col: str = "target",
                           repeat_regex: str = r"^repeat\d+_p0$"):
    """
    pred_df columns like: repeat0_p0, repeat1_p0, ..., target
    Returns y_true (int 0/1) and y_pred (int 0/1) via majority vote across repeats.
    Auto-flips mapping if 'p0' encodes the opposite class.
    """
    # grab repeat columns safely (by regex, not by integer keys)
    rep_df = pred_df.filter(regex=repeat_regex)
    if rep_df.shape[1] == 0:
        raise ValueError(f"No columns matched {repeat_regex}. Got: {list(pred_df.columns)}")

    # majority vote across repeats
    vote_frac = rep_df.astype(float).mean(axis=1).to_numpy()   # in [0,1]
    # if columns are *_p0, this is the fraction voting "class 0"
    y_hat0 = (vote_frac >= 0.5).astype(int)                    # predict 1 when majority says "0"
    # true labels
    y_true = pd.to_numeric(pred_df[target_col], errors="coerce").astype(int).to_numpy()

    # pick the mapping that yields higher bACC (handles p0 vs p1 ambiguity)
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
    scores = obj["scores"]  # assumes dict with DataFrame at 'scores'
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
pos_labels = {
    'BEDvsCON_BED': {0: 'ovHC',     1: 'BED','title':'BED vs ovHC'},
    'BNvsCON_BN':   {0: 'nwHC',     1: 'BN','title':'BN vs nwHC'},
    'BEDvsBN':      {0: 'BN',       1: 'BED','title':'BED vs BN'},
    'PATvsCON':     {0: 'Controls', 1: 'Patients','title':'Patients vs\n Controls'},
}

# ==== Performance vs #modalities =============================================
import re

def count_modalities(s: str) -> int:
    """
    Count unique atomic modalities in a 'modality' string.
    Splits on '#' or '+', removes empties, deduplicates.
    """
    if pd.isna(s):
        return np.nan
    toks = [t.strip() for t in re.split(r"[#\+]", str(s)) if t.strip()]
    return len(set(toks))

df_mod = df.copy()
df_mod["n_modalities"] = df_mod["modality"].apply(count_modalities)
df_mod = df_mod.dropna(subset=["n_modalities", "score"]).copy()
df_mod["n_modalities"] = df_mod["n_modalities"].astype(int)


# --- FIG 2 (2×2 grid): Per-target small multiples with pagination ----
targets_order = sorted(df_mod["target"].unique().tolist())
pages = [targets_order[i:i+4] for i in range(0, len(targets_order), 4)]

for page_idx, page_targets in enumerate(pages, start=1):
    fig, axes = plt.subplots(2, 2, figsize=(6, 6), sharey=True)
    axes = axes.ravel()

    for ax_i, tgt in enumerate(page_targets):
        ax = axes[ax_i]
        sub = df_mod[df_mod["target"] == tgt]
        vals_by_k_t = {k: g["score"].to_numpy() for k, g in sub.groupby("n_modalities")}
        ks_t = sorted(vals_by_k_t.keys())

        if ks_t:
            # box
            bp = ax.boxplot([vals_by_k_t[k] for k in ks_t],
                            positions=np.arange(len(ks_t)),
                            widths=0.55, patch_artist=True, manage_ticks=False,
                            showmeans=True, meanline=True)
            for b in bp['boxes']:
                b.set_facecolor("#fbf0f2"); 
                b.set_edgecolor("k"); 
                b.set_alpha(0.85)
            for m in bp['means']:
                m.set_color("k"); m.set_linewidth(1.5)

            # scatter
            rng = np.random.default_rng(11 + ax_i)
            for i, k in enumerate(ks_t):
                arr = vals_by_k_t[k]
                jit = (rng.random(len(arr)) - 0.5) * 0.35
                ax.scatter(np.full_like(arr, i, dtype=float) + jit, arr,
                           s=24, color="#DD6D82", alpha=0.85,
                           edgecolors="grey", linewidths=0.5, zorder=3)

            # n labels
            for i, k in enumerate(ks_t):
                n = len(vals_by_k_t[k])
                y = np.nanmax(vals_by_k_t[k]) if n else 0.5
                #ax.text(i, y + 0.01, f"n={n}", ha="center", va="bottom", fontsize=8)

            ax.set_xticks(np.arange(len(ks_t)))
            ax.set_xticklabels([str(k) for k in ks_t])
        else:
            ax.set_xticks([])

        ax.axhline(0.5, ls="--", color="#666666", lw=1.5)
        
        ax.set_title(pos_labels[tgt]['title'], fontsize=10)
        ax.set_xlabel("# modalities")
        #ax.set_xlim(-1,7)

    # Hide any unused panels on the last page
    for ax in axes[len(page_targets):]:
        ax.axis("off")

    # Y labels on left column
    axes[0].set_ylabel("Balanced accuracy (CV)")
    axes[2].set_ylabel("Balanced accuracy (CV)")

    plt.tight_layout()
    #plt.savefig(f"perf_vs_num_modalities_by_target_2x2_p{page_idx}.png", dpi=300)
    #plt.savefig(f"perf_vs_num_modalities_by_target_2x2_p{page_idx}.svg")
    print(f"Saved → perf_vs_num_modalities_by_target_2x2_p{page_idx}.(png|svg)")

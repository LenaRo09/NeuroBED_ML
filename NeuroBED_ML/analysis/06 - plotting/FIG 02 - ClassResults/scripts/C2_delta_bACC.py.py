# -*- coding: utf-8 -*-
"""
-------------------------------------------------------------------------------
                         NeuroBED_ML Visualization
      Δ bACC Bars — best SINGLE vs best MULTI per classification target
-------------------------------------------------------------------------------
Author : Lenar
Created: 2025-09-18
-------------------------------------------------------------------------------

Description
-----------
- Loads cross-model classification results, finds the best single- and
  multimodal model per target, then extracts fold-wise test bACC from the
  corresponding model pickles.
- Plots Δ performance (multi − single) with 95% CI (from SEM).

Inputs
------
- classification_results_allModels.pkl (cross-model aggregation output)
- Model pickle files with 'scores' DataFrame

Outputs
-------
- C2_delta_bacc.png / C2_delta_bacc.svg
-------------------------------------------------------------------------------
"""

# --------------------------- Imports ---------------------------
from pathlib import Path
import pickle, re, glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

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

# ---- Aliases used downstream (fix missing names without changing logic) ----
RESULTS_PKL      = results_pkl
MODEL_DIRS_SINGLE = model_dirs_single
MODEL_DIRS_MULTI  = model_dirs_multi
SCORES_COL        = "test_balanced_accuracy"

# --------------------------- Style -----------------------------
try:
    plt.style.use(f"{basedir}/../05 - utils/LR_ST2.mplstyle")
    plt.rcParams['font.family'] = 'Montserrat'
except Exception:
    pass

# --------------------- Target label mapping --------------------
pos_labels = {
    'BEDvsCON_BED': 'BED vs ovHC',
    'BNvsCON_BN':   'BN vs nwHC',
    'BEDvsBN':      'BED vs BN',
    'PATvsCON':     'Patients vs\n Controls'
}

# --------------------------- Helpers ---------------------------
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

# -------------------- Load summary results ---------------------
res = pd.read_pickle(RESULTS_PKL)
target_col = "target" if "target" in res.columns else res.columns[0]
mod_col    = "modalities" if "modalities" in res.columns else "modality"
mid_col    = "model_id"
score_col  = "test_balanced_accuracy"

df = res[[target_col, mod_col, mid_col, score_col]].copy()
df.columns = ["target", "modality", "model_id", "score"]

# Tag single vs multi (simple rule: '#' → multi)
df["kind"] = np.where(df["modality"].astype(str).str.contains("#"), "multi", "single")

# Best single / multi per target by mean score
agg = (df.groupby(["target", "model_id", "modality", "kind"], as_index=False)
         .agg(mean_bacc=("score", "mean")))
best_single = (agg[agg.kind == "single"]
               .sort_values(["target", "mean_bacc"], ascending=[True, False])
               .groupby("target", as_index=False).head(1))
best_multi  = (agg[agg.kind == "multi"]
               .sort_values(["target", "mean_bacc"], ascending=[True, False])
               .groupby("target", as_index=False).head(1))

targets = sorted(set(best_single.target) | set(best_multi.target))

# -------------------- Collect fold arrays ----------------------
vals_single, vals_multi = {}, {}
labs_single, labs_multi = {}, {}

for t in targets:
    rs = best_single[best_single.target == t]
    if not rs.empty:
        mid, mods = int(rs.model_id.iloc[0]), rs.modality.iloc[0]
        fp = find_file(mid, MODEL_DIRS_SINGLE)
        if fp is None:
            raise FileNotFoundError(f"SINGLE model file not found for {t} (id={mid})")
        obj = load_pickle(fp)
        vals_single[t] = get_fold_bacc_from_model(obj, SCORES_COL)
        labs_single[t] = mods

    rm = best_multi[best_multi.target == t]
    if not rm.empty:
        mid, mods = int(rm.model_id.iloc[0]), rm.modality.iloc[0]
        fp = find_file(mid, MODEL_DIRS_MULTI)
        if fp is None:
            raise FileNotFoundError(f"MULTI model file not found for {t} (id={mid})")
        obj = load_pickle(fp)
        vals_multi[t]  = get_fold_bacc_from_model(obj, SCORES_COL)
        labs_multi[t]  = mods

# ------------- Δ performance bars (multi − single) --------------
def _mean_sem(a):
    a = np.asarray(a, float)
    return a.mean(), a.std(ddof=1) / max(1, np.sqrt(len(a)))

rows = []
for t in targets:
    if t in vals_single and t in vals_multi:
        mS, sS = _mean_sem(vals_single[t])
        mM, sM = _mean_sem(vals_multi[t])
        delta = mM - mS
        # conservative 95% CI using SEMs (independent folds assumption)
        se_delta = np.sqrt(sS**2 + sM**2)
        rows.append({"target": t, "delta": delta, "ci95": 1.96 * se_delta})

dd = pd.DataFrame(rows)
dd["target"] = dd["target"].map(pos_labels)

fig, ax = plt.subplots(figsize=(5.5, 3.4))
ax.axhline(0, ls="--", color="k", lw=2)
ax.bar(dd["target"], dd["delta"], yerr=dd["ci95"], capsize=3,
       color='#7f7fff', edgecolor='#0000FF', linewidth=2, ecolor='k')
ax.set_ylabel("Δ bACC (multi − single)", fontsize=18)
ax.tick_params(which='both', labelsize=16)
plt.xticks(rotation=0, ha="right")

ax.spines.bottom.set_visible(False)
ax.spines.left.set_linewidth(1.5)
ax.set_xticklabels([])

plt.tight_layout()
#plt.savefig("C2_delta_bacc.png", dpi=300)
#plt.savefig("C2_delta_bacc.svg")
print("Saved figA_delta_bacc.(png|svg)")

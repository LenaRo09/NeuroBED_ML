# -*- coding: utf-8 -*-
"""
Created on Tue Aug 26 22:40:00 2025

@author: lenar
"""

# -*- coding: utf-8 -*-
"""
Pick best single-modality model per target and list multimodal models
that significantly (p<.05) beat that best single.

Classification: by test balanced accuracy (bACC) per target.
Regression    : by test R² per (group, target).

Also compare the best single vs each multimodal **on fold-wise scores**:
- Welch t-test (independent)
- Paired t-test (run regardless; interpret cautiously)

Inputs are auto-located under your .../* - models/* structure.
"""

from pathlib import Path
import re, glob, pickle
import numpy as np
import pandas as pd
from scipy.stats import ttest_ind, ttest_rel

# ---------------- paths ----------------
basedir     = glob.glob('D:/NeuroBed_ML/analysis/* - models/')[0]
outdir      = glob.glob(f'{basedir}/*crossModel*/*results')[0]

IN_PKL_CLS  = glob.glob(f'{basedir}/*crossModel*/*results/classification_results_allModels.pkl')[0]
IN_PKL_REGR = glob.glob(f'{basedir}/*crossModel*/*results/regression_results_allModels.pkl')[0]

OUT1  = f"{outdir}/classification_ttests.csv"
OUT2  = f"{outdir}/regression_ttests.csv"

ALPHA = 0.05  # significance threshold

# ---------------- helpers ----------------
def norm_cols(cols):
    def norm(c):
        c = re.sub(r"[^a-z0-9]+", "_", c.lower())
        c = re.sub(r"_+", "_", c).strip("_")
        return c
    return {norm(c): c for c in cols}

def pick(df, candidates):
    nmap = norm_cols(df.columns)
    for c in candidates:
        if c in nmap:
            return nmap[c]
    raise KeyError(f"None of these columns found: {candidates}")

# ---------- model file lookup & fold loaders ----------
SINGLE_MODELS_DIR = Path(glob.glob(f"{basedir}/*model1*/*output/*result_files*")[0])
MULTI_MODELS_DIR  = Path(glob.glob(f"{basedir}/*model2*/*output/*result_files*")[0])

def find_model_file(model_dir: Path, model_id: int):
    hits = list(model_dir.glob(f"*model{int(model_id):03}*.pkl"))
    if not hits:
        hits = list(model_dir.glob(f"*{int(model_id)}*.pkl"))
    return hits[0] if hits else None

def load_folds_metric(pkl_path: Path, metric_col: str) -> np.ndarray:
    with open(pkl_path, "rb") as f:
        obj = pickle.load(f)
    scores = obj["scores"] if isinstance(obj, dict) and "scores" in obj else None
    if not isinstance(scores, pd.DataFrame):
        raise ValueError(f"{pkl_path.name}: no DataFrame 'scores'")
    if metric_col not in scores.columns:
        raise ValueError(f"{pkl_path.name}: missing '{metric_col}'")
    vals = pd.to_numeric(scores[metric_col], errors="coerce").dropna().to_numpy()
    if vals.size == 0:
        raise ValueError(f"{pkl_path.name}: empty {metric_col}")
    return vals

# -------------------- CLASSIFICATION (unchanged logic) --------------------
df = pd.read_pickle(IN_PKL_CLS)

target_col = pick(df, ["target","task","task_name","comparison"])
mod_col    = pick(df, ["modality","modalities","modality_combo","modality_combination","feature_set","featureset","data"])
bacc_col   = pick(df, ["test_balanced_accuracy","balanced_accuracy","test_bacc","bacc","mean_test_balanced_accuracy","mean_test_bacc"])
pval_col   = pick(df, ["test_balanced_accuracy_p_val","test_balanced_accuracy_p","p_value","pval","p","p_balanced_accuracy"])
modelid_col= pick(df, ["model_id","id","modelid"])

df = df[[target_col, mod_col, bacc_col, pval_col, modelid_col]].copy()
df.rename(columns={target_col:"target", mod_col:"modalities",
                   bacc_col:"bacc", pval_col:"pval", modelid_col:"model_id"}, inplace=True)

df["is_single"] = ~df["modalities"].str.contains('#', na=False)

best_single = (df[df["is_single"]]
               .sort_values(["target","bacc"], ascending=[True, False])
               .groupby("target", as_index=False)
               .first()[["target","model_id","modalities","bacc","pval"]])

best_single.rename(columns={
    "model_id":"best_single_model_id",
    "modalities":"best_single_modalities",
    "bacc":"best_single_bacc",
    "pval":"best_single_pval"
}, inplace=True)

multi = df[~df["is_single"]].merge(best_single[["target","best_single_bacc","best_single_model_id","best_single_modalities"]],
                                   on="target", how="left")

winners = multi[(multi["pval"] < ALPHA) & (multi["bacc"] > multi["best_single_bacc"])].copy()
winners["delta_bacc"] = winners["bacc"] - winners["best_single_bacc"]

# ---- fold-wise tests (classification; bACC) ----
rows = []
for tgt, srow in best_single.set_index("target").iterrows():
    p_single = find_model_file(SINGLE_MODELS_DIR, int(srow["best_single_model_id"])) or \
               find_model_file(MULTI_MODELS_DIR,  int(srow["best_single_model_id"]))
    if p_single is None:
        continue
    s_scores = load_folds_metric(p_single, "test_balanced_accuracy")
    s_mean   = float(np.mean(s_scores))

    sub = winners[winners["target"] == tgt]
    for _, w in sub.iterrows():
        p_multi = find_model_file(MULTI_MODELS_DIR, int(w["model_id"])) or \
                  find_model_file(SINGLE_MODELS_DIR, int(w["model_id"]))
        if p_multi is None:
            continue
        m_scores = load_folds_metric(p_multi, "test_balanced_accuracy")
        m_mean   = float(np.mean(m_scores))

        _, p_welch = ttest_ind(m_scores, s_scores, equal_var=False, nan_policy="omit")
        # always run paired; interpret cautiously (fold identities may differ)
        n = min(len(m_scores), len(s_scores))
        p_paired = np.nan
        if n > 1:
            _, p_paired = ttest_rel(m_scores[:n], s_scores[:n], nan_policy="omit")

        rows.append({
            "family": "classification",
            "target": tgt,
            "single_id": int(srow["best_single_model_id"]),
            "single_modality": srow["best_single_modalities"],
            "multi_id": int(w["model_id"]),
            "multi_modalities": w["modalities"],
            "single_mean_bacc": s_mean,
            "multi_mean_bacc": m_mean,
            "delta_bacc": m_mean - s_mean,
            "n_single_folds": len(s_scores),
            "n_multi_folds": len(m_scores),
            "p_welch": float(p_welch),
            "p_paired": float(p_paired)
        })

tt_cls = pd.DataFrame(rows).sort_values(["target","p_welch","delta_bacc"], ascending=[True, True, False])
tt_cls.to_csv(OUT1, index=False)
print(f"Saved → {OUT1}")

# -------------------- REGRESSION (added; minimal changes) --------------------
dfR = pd.read_pickle(IN_PKL_REGR)

target_col_R = pick(dfR, ["target","task","task_name"])
group_col_R  = pick(dfR, ["group","cohort","subset"])
mod_col_R    = pick(dfR, ["modality","modalities","modality_combo","modality_combination","feature_set","featureset","data"])
r2_col       = pick(dfR, ["test_r2","r2","mean_test_r2"])
pval_col_R   = pick(dfR, ["test_r2_p_val","test_r2_p","p_value","pval","p"])
modelid_colR = pick(dfR, ["model_id","id","modelid"])

dfR = dfR[[group_col_R, target_col_R, mod_col_R, r2_col, pval_col_R, modelid_colR]].copy()
dfR.rename(columns={group_col_R:"group", target_col_R:"target", mod_col_R:"modalities",
                    r2_col:"r2", pval_col_R:"pval", modelid_colR:"model_id"}, inplace=True)

dfR["is_single"] = ~dfR["modalities"].str.contains('#', na=False)

best_single_R = (dfR[dfR["is_single"]]
                 .sort_values(["group","target","r2"], ascending=[True, True, False])
                 .groupby(["group","target"], as_index=False)
                 .first()[["group","target","model_id","modalities","r2","pval"]])

best_single_R.rename(columns={
    "model_id":"best_single_model_id",
    "modalities":"best_single_modalities",
    "r2":"best_single_r2",
    "pval":"best_single_pval"
}, inplace=True)

multi_R = dfR[~dfR["is_single"]].merge(
    best_single_R[["group","target","best_single_r2","best_single_model_id","best_single_modalities"]],
    on=["group","target"], how="left"
)

winners_R = multi_R[(multi_R["pval"] < ALPHA) & (multi_R["r2"] > multi_R["best_single_r2"])].copy()
winners_R["delta_r2"] = winners_R["r2"] - winners_R["best_single_r2"]

# ---- fold-wise tests (regression; R²) ----
rows_R = []
for (g,t), srow in best_single_R.set_index(["group","target"]).iterrows():
    p_single = find_model_file(SINGLE_MODELS_DIR, int(srow["best_single_model_id"])) or \
               find_model_file(MULTI_MODELS_DIR,  int(srow["best_single_model_id"]))
    if p_single is None:
        continue
    s_scores = load_folds_metric(p_single, "test_r2")
    s_mean   = float(np.mean(s_scores))

    sub = winners_R[(winners_R["group"]==g) & (winners_R["target"]==t)]
    for _, w in sub.iterrows():
        p_multi = find_model_file(MULTI_MODELS_DIR, int(w["model_id"])) or \
                  find_model_file(SINGLE_MODELS_DIR, int(w["model_id"]))
        if p_multi is None:
            continue
        m_scores = load_folds_metric(p_multi, "test_r2")
        m_mean   = float(np.mean(m_scores))

        _, p_welch = ttest_ind(m_scores, s_scores, equal_var=False, nan_policy="omit")
        n = min(len(m_scores), len(s_scores))
        p_paired = np.nan
        if n > 1:
            _, p_paired = ttest_rel(m_scores[:n], s_scores[:n], nan_policy="omit")

        rows_R.append({
            "family": "regression",
            "group": g,
            "target": t,
            "single_id": int(srow["best_single_model_id"]),
            "single_modality": srow["best_single_modalities"],
            "multi_id": int(w["model_id"]),
            "multi_modalities": w["modalities"],
            "single_mean_r2": s_mean,
            "multi_mean_r2": m_mean,
            "delta_r2": m_mean - s_mean,
            "n_single_folds": len(s_scores),
            "n_multi_folds": len(m_scores),
            "p_welch": float(p_welch),
            "p_paired": float(p_paired)
        })

tt_regr = pd.DataFrame(rows_R).sort_values(["group","target","p_welch","delta_r2"], ascending=[True, True, True, False])
tt_regr.to_csv(OUT2, index=False)
tt_regr.to_excel('regr_ttest.xlsx', index=False)

print(f"Saved → {OUT2}")

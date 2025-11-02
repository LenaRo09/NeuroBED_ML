# -*- coding: utf-8 -*-
"""
Created on Sun Sep  7 21:31:52 2025

@author: lenar

BMI-only baselines for all targets (classification & regression)

- Classification: LogisticRegression -> balanced accuracy
- Regression:    LinearRegression    -> R^2
- CV: 5x repeated 3-fold (15 test folds), matching your pipeline
- Saves per-model pickles with {'summary', 'scores'} to:
    02 - output/result_files_baseline_BMI/
"""

from pathlib import Path
import os, pickle, time, numpy as np, pandas as pd

# sklearn
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import balanced_accuracy_score, r2_score
from sklearn.model_selection import RepeatedStratifiedKFold, RepeatedKFold

# julearn CV for continuous stratification (optional). If unavailable, fallback to RepeatedKFold.
try:
    from julearn.model_selection import RepeatedContinuousStratifiedKFold
    HAS_JULEARN_CONT = True
except Exception:
    HAS_JULEARN_CONT = False

# ---------------- paths & data ----------------
parent_dir = Path(os.path.dirname(os.path.abspath(__file__)))
base_dir   = str(Path(parent_dir.parents[1]))
in_dir     = Path(base_dir) / "02 - preprocessing/01 - allData/Final4Analyses"
out_dir    = Path(parent_dir) / "02 - output/result_files_baseline_BMI"
out_dir.mkdir(parents=True, exist_ok=True)

df = pd.read_pickle(in_dir / "allData_precleaned_step2.2c_Final.pkl")

# ---------------- config ----------------
# Group coding in your data:
# 1: BED, 2: BN, 3: CON_BED, 4: CON_BN
GROUP_COL = "group"
BMI_COL   = "BMI"

# Classification targets (binary; map to {0,1, NaN})
CLASS_TASKS = {
    "BEDvsCON_BED": {1.0: 1.0, 2.0: np.nan, 3.0: 0.0, 4.0: np.nan},
    "BNvsCON_BN":   {1.0: np.nan, 2.0: 1.0, 3.0: np.nan, 4.0: 0.0},
    "BEDvsBN":      {1.0: 1.0, 2.0: 0.0, 3.0: np.nan, 4.0: np.nan},
    "PATvsCON":     {1.0: 1.0, 2.0: 1.0, 3.0: 0.0, 4.0: 0.0},
}

# Regression targets (columns in df)
REGR_TARGETS = [
    "Disease_unspecific_severity",
    "Weight_history_severity",
    "Eating_unspecific_severity",
    "Eating_specific_severity",
    "Binge_specific_severity",
]

# Regression sample compositions (match your prior script)
# Key -> boolean mask function
def mask_pat(d): return d[GROUP_COL].isin([1.0, 2.0])       # BED + BN
def mask_hc(d):  return d[GROUP_COL].isin([3.0, 4.0])       # controls
def mask_all(d): return d[GROUP_COL].isin([1.0, 2.0, 3.0, 4.0])
def mask_bed(d): return d[GROUP_COL].isin([1.0])
def mask_bn(d):  return d[GROUP_COL].isin([2.0])

REGR_SETS = {
    "Sev_PAT": mask_pat,
    "Sev_HC":  mask_hc,
    "Sev_all": mask_all,
    "Sev_BED": mask_bed,
    "Sev_BN":  mask_bn,
}

# CV
N_SPLITS  = 3
N_REPEATS = 5
RANDOM_SEED = int(os.environ.get("GLOBAL_RANDOM_SEED", 42))

# ---------------- helpers ----------------
def save_pickle(path: Path, payload: dict):
    with open(path, "wb") as f:
        pickle.dump(payload, f)

def bmi_pipeline_classifier():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  RobustScaler()),
        ("clf",     LogisticRegression(penalty="l2", solver="liblinear", max_iter=200))
    ])

def bmi_pipeline_regressor():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  RobustScaler()),
        ("reg",     LinearRegression())
    ])

# ---------------- run: classification ----------------
model_counter = 0
start_all = time.time()

for task_name, mapping in CLASS_TASKS.items():
    sub = df[[GROUP_COL, BMI_COL]].copy()
    sub["y"] = sub[GROUP_COL].map(mapping)
    sub = sub[sub["y"].notna()].dropna(subset=[BMI_COL])

    if sub["y"].nunique() < 2:
        print(f"[WARN] {task_name}: not enough classes after filtering; skipping.")
        continue

    X = sub[[BMI_COL]].to_numpy()
    y = sub["y"].astype(int).to_numpy()

    cv = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=RANDOM_SEED)
    pipe = bmi_pipeline_classifier()

    fold_scores = []
    for _, (tr, te) in enumerate(cv.split(X, y)):
        pipe.fit(X[tr], y[tr])
        yhat = pipe.predict(X[te])
        fold_scores.append(balanced_accuracy_score(y[te], yhat))

    scores_df = pd.DataFrame({"test_balanced_accuracy": fold_scores})
    model_counter += 1
    out_pkl = out_dir / f"model1_BMIonly_classification_{task_name}_model{model_counter:03}.pkl"

    payload = {
        "summary": {
            "model_id": model_counter,
            "modality": "BMI_only",
            "target": task_name,
            "classifier": "LogisticRegression",
            "use_PCA": False,
            "n_features": 1,
            "pca_comps": "None",
            "confound_removed": "None",
            "random_state": RANDOM_SEED,
            "time_min": None,
        },
        "scores": scores_df,
        "model": None,       # keep small; omit trained estimators per fold
        "inspector": None,   # not used for baseline
    }
    save_pickle(out_pkl, payload)
    print(f"[OK] Saved {out_pkl.name}  (mean bACC={np.mean(fold_scores):.3f})")

# ---------------- run: regression ----------------
for set_name, mask_fn in REGR_SETS.items():
    for target_col in REGR_TARGETS:
        sub = df[[GROUP_COL, BMI_COL, target_col]].copy()
        sub = sub[mask_fn(sub)].dropna(subset=[BMI_COL, target_col])

        if len(sub) < (N_SPLITS * 2):
            print(f"[WARN] {set_name}_{target_col}: too few samples; skipping.")
            continue

        X = sub[[BMI_COL]].to_numpy()
        y = sub[target_col].to_numpy().astype(float)

        if HAS_JULEARN_CONT:
            cv = RepeatedContinuousStratifiedKFold(
                n_splits=N_SPLITS, method="binning", n_bins=N_SPLITS, n_repeats=N_REPEATS,
                random_state=RANDOM_SEED
            )
            splitter = cv.split(X, y)  # yields (train_idx, test_idx)
        else:
            cv = RepeatedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=RANDOM_SEED)
            splitter = cv.split(X, y)

        pipe = bmi_pipeline_regressor()
        fold_scores = []
        for tr, te in splitter:
            pipe.fit(X[tr], y[tr])
            yhat = pipe.predict(X[te])
            fold_scores.append(r2_score(y[te], yhat))

        scores_df = pd.DataFrame({"test_r2": fold_scores})
        model_counter += 1
        task_label = f"{set_name}_{target_col}"
        out_pkl = out_dir / f"model1_BMIonly_regression_{task_label}_model{model_counter:03}.pkl"

        payload = {
            "summary": {
                "model_id": model_counter,
                "modality": "BMI_only",
                "target": task_label,
                "classifier": "LinearRegression",
                "use_PCA": False,
                "n_features": 1,
                "pca_comps": "None",
                "confound_removed": "None",
                "random_state": RANDOM_SEED,
                "time_min": None,
            },
            "scores": scores_df,
            "model": None,
            "inspector": None,
        }
        save_pickle(out_pkl, payload)
        print(f"[OK] Saved {out_pkl.name}  (mean R^2={np.mean(fold_scores):.3f})")

print(f"Done. Wrote BMI-only baselines to: {out_dir}")

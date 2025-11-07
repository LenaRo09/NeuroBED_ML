# -*- coding: utf-8 -*-
"""
-------------------------------------------------------------------------------
                                 NeuroBED_ML
                     MODEL 0 — Resting-State Pre-Analyses
-------------------------------------------------------------------------------
Author : Lenar
Created: 2025-05-11

Description
-----------
Implements the parcel-wise resting-state functional connectivity (RSFC) screen
(Weis et al., 2020 style). For each AAL3 parcel (166 total), the script builds a
row-wise connectivity feature vector (165 edges: parcel→others) per subject and
trains cross-validated models:

- Classification: SVM across case–control and case–case contrasts
- Regression   : SVR for severity dimensions (with BMI confound removal where
                 appropriate)

Pipelines include median imputation, robust scaling, optional confound removal,
and fold-safe PCA (target ~80% retained variance, bounded by pca_max_comps and
n_train-1). Each (parcel × target × problem) run yields a result bundle with
summary metadata, CV scores, and the trained estimator. Optional label-permutation
tests can be enabled for baseline comparison.

Workflow
--------
1) Load preprocessed RS matrices (AAL3) and tabular targets/covariates.
2) Construct parcel-wise feature tables (subjects × 165 edges) for all parcels.
3) Enumerate experimental configs (problem × task × PCA × estimator × parcel).
4) Build JULEARN pipelines (impute → scale → confound removal → PCA → model).
5) Run repeated outer CV; collect train/test metrics and summaries.
6) Save per-config result *.pkl files (and optional permutation baselines).

Inputs
------
- RS_dict: subject→AAL3 FC matrix (166×166), precleaned
- df     : tabular clinical/behavioral targets and covariates
- data_cats.pkl: category definitions (features/targets/etc.)

Outputs
-------
- {out_dir}/model0_RS_{classification|regression}_modelXXX.pkl
  Contains:
    - summary   : run metadata (target, parcel row, confounds, PCA comps, timing)
    - scores    : CV metrics (train/test)
    - model     : fitted pipeline
    - inspector : JULEARN inspector object
- Optional: {…}_permutations.pkl with label-shuffle baselines

Notes
-----
- CV design: Repeated (n_repeats × n_outer) for both classification and regression.
- PCA components are capped per fold by data geometry (min[pca_max, p, 0.8p, n_train-1]).
- Confound removal is applied where specified (e.g., BMI for certain severity targets).
- Supports local execution or SLURM job arrays via --job_id.
-------------------------------------------------------------------------------
"""


# ---------------------------
# Imports & global config
# ---------------------------
import multiprocessing as mp
from julearn import config
from julearn.pipeline import PipelineCreator
from julearn.api import run_cross_validation
from julearn.model_selection import ContinuousStratifiedKFold, RepeatedContinuousStratifiedKFold
from julearn.utils import configure_logging
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler
from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold
from sklearn.decomposition import PCA
from sklearn.utils import shuffle
from sklearn.metrics import roc_auc_score, make_scorer, r2_score
from concurrent.futures import ProcessPoolExecutor, as_completed
import pandas as pd
import numpy as np
from pathlib import Path
import time, os, pickle, sys, random
import warnings
warnings.filterwarnings("ignore", category=ResourceWarning)

# Disable x-checks in julearn to avoid verbosity in large grids
config.disable_x_check = True

# ---------------------------
# Paths & helper imports
# ---------------------------
parent_dir = Path(os.path.dirname(os.path.abspath(__file__)))
base_dir = str(Path(parent_dir.parents[1]))
in_dir = f"{base_dir}/03 - data4ML"
out_dir = f'{str(parent_dir)}/02 - output/result_files/'
Path(out_dir).mkdir(parents=True, exist_ok=True)
sys.path.insert(1, base_dir + "/05 - utils/")
from NeuroBED_ML_classifiers import *
from NeuroBED_ML_helpers import *

# ---------------------------
# Job/seed control
# ---------------------------
job_id = get_job_id(default=500) # allows SLURM array jobs or local runs
model_id = job_id + 1

# ---------------------------
# Load preprocessed data
# - RS_dict: dict{subj -> (n_parcels x n_parcels) FC matrix}
# - df: tabular covariates/targets
# - catCombs: category definitions (features/targets/etc.)
# ---------------------------
RS_dict = pd.read_pickle(f'{in_dir}/AAL3Matrix_precleaned_step2.2c_Final.pkl')
df      = pd.read_pickle(f'{in_dir}/allData_precleaned_step2.2c_Final.pkl')
with open(str(in_dir) + '/data_cats.pkl', 'rb') as f:
    catCombs = pickle.load(f)

# ---------------------------
# Output naming & resources
# ---------------------------
modelname = "model0_RS"
outfile_baseName = out_dir + modelname
write_header = not os.path.exists(outfile_baseName)
results = {'regression': [], 'classification': []}
max_workers = int(os.environ.get("SLURM_CPUS_PER_TASK", 1))

# ---------------------------
# Experiment setup knobs
# ---------------------------
run_problems = ['classification', 'regression']     # both problem types
usePCA_list = [True]                                # PCA on/off toggle (here: always on)
scoring_out_class = ['accuracy', 'balanced_accuracy', 'f1']
scoring_in_class = 'balanced_accuracy'              # used inside nested settings if needed

# Confound handling for regression targets (BMI removal where appropriate)
regression_confounders = {
    'Disease_unspecific_severity': None,
    'Weight_history_severity': 'BMI',
    'Eating_unspecific_severity': 'BMI',
    'Eating_specific_severity': 'BMI',
    'Binge_specific_severity': 'BMI',
}

scoring_out_regr = ['r2', 'neg_mean_squared_error', 'explained_variance', 'neg_root_mean_squared_error']
scoring_in_regr = 'neg_mean_squared_error'

# CV design: outer splits x repeats (classification & regression)
n_repeats = 5
n_outer = 3
n_inner = 3          # defined for compatibility; inner CV not used here for HPT
n_permut = 0         # set >0 to run label permutations
pca_retSignal = 0.8  # target retained variance fraction (converted to a cap on n_components)
pca_max_comps = 100  # absolute cap on PCA components

# Reproducibility
seed = int(os.environ.get("GLOBAL_RANDOM_SEED", 100))
rng = random.Random(seed)
perm_states = rng.sample(range(1, 100000), n_permut + 1)
random_state = perm_states[0]
model_counter = 0
n_jobs = max_workers

# ---------------------------
# CV objects
# ---------------------------
cv_out_class = RepeatedStratifiedKFold(n_splits=n_outer, n_repeats=n_repeats, random_state=random_state)
cv_out_regr = RepeatedContinuousStratifiedKFold(n_splits=n_outer, method='binning', n_bins=n_outer, random_state=random_state)

# ---------------------------
# Parcel-wise RSFC construction (Weis et al., 2020 style)
# For each parcel (row), use its row-wise vector to all other parcels as features (165 edges).
# This yields a dict: row_idx -> DataFrame(subjects x (n_parcels-1) features).
# ---------------------------
n = next(iter(RS_dict.values())).shape[0]
subjects = list(RS_dict.keys())
stacked = np.stack([RS_dict[subj] for subj in subjects])
RS_data = {}
for row_idx in range(n):
    row_mask = np.ones(n, dtype=bool)
    row_mask[row_idx] = False
    row_data = stacked[:, row_idx, :][:, row_mask]                   # (n_subjects x 165)
    col_labels = [f'col_{j}' for j in range(n) if j != row_idx]      # feature names for edges
    RS_df = pd.DataFrame(row_data, index=subjects, columns=col_labels)
    RS_data[row_idx] = RS_df

# ---------------------------
# Task dictionaries
# - classification: group relabeling per contrast (+ optional confound)
# - regression: severity targets with cohort filters; BMI confound picks per target
# ---------------------------
setup = {
    'classification': {
        'tasks': {
            'BEDvsCON_BED': {'y_col': 'group', 'group_labels': {1.0: 1.0, 2.0: np.nan, 3.0: 0.0, 4.0: np.nan}, 'confounder': None},
            'BNvsCON_BN':   {'y_col': 'group', 'group_labels': {1.0: np.nan, 2.0: 1.0, 3.0: np.nan, 4.0: 0.0}, 'confounder': None},
            'BEDvsBN':      {'y_col': 'group', 'group_labels': {1.0: 1.0, 2.0: 0.0, 3.0: np.nan, 4.0: np.nan}, 'confounder': 'BMI'},
            'PATvsCON':     {'y_col': 'group', 'group_labels': {1.0: 1.0, 2.0: 1.0, 3.0: 0.0, 4.0: 0.0}, 'confounder': None},
        },
        'estimators': ['SVM'],
        'scoring': {'outer': scoring_out_class},
        'CVs': {'outer': cv_out_class},
    },
    'regression': {
        'tasks': {
            'Sev_PAT':  {'y_col': list(regression_confounders.keys()), 'group_labels': {1.0: 1.0, 2.0: 1.0, 3.0: np.nan, 4.0: np.nan}},
            'Sev_HC':   {'y_col': list(regression_confounders.keys())[:-1], 'group_labels': {1.0: np.nan, 2.0: np.nan, 3.0: 1.0, 4.0: 1.0}},
            'Sev_all':  {'y_col': list(regression_confounders.keys())[:-1], 'group_labels': {1.0: 1.0, 2.0: 1.0, 3.0: 1.0, 4.0: 1.0}},
            'Sev_BED':  {'y_col': list(regression_confounders.keys()), 'group_labels': {1.0: 1.0, 2.0: np.nan, 3.0: np.nan, 4.0: np.nan}},
            'Sev_BN':   {'y_col': list(regression_confounders.keys()), 'group_labels': {1.0: np.nan, 2.0: 1.0, 3.0: np.nan, 4.0: np.nan}},
        },
        'estimators': ['SVR'],
        'scoring': {'outer': scoring_out_regr},
        'CVs': {'outer': cv_out_regr},
    },
}

# ---------------------------
# Enumerate model configs:
# - problem type × task × PCA × estimator × RS row index
# - for regression with multiple y's: expand per target with appropriate confound
# ---------------------------
model_configs = []
for problem_type in run_problems:
    for task_name, task_info in setup[problem_type]['tasks'].items():
        for use_pca in usePCA_list:
            for estimator in setup[problem_type]['estimators']:
                for rs_row_idx in RS_data.keys():
                    if problem_type == 'regression' and isinstance(task_info['y_col'], list):
                        for target_col in task_info['y_col']:
                            confounder = regression_confounders.get(target_col, None)
                            model_configs.append(((problem_type, f"{task_name}_{target_col}", {**task_info, 'y_col': target_col}), use_pca, confounder, estimator, rs_row_idx))
                    else:
                        model_configs.append(((problem_type, task_name, task_info), use_pca, task_info.get('confounder', None), estimator, rs_row_idx))

# Select the single config for this job_id (array jobs) or default index
total_runs = len(model_configs)
configs = model_configs[job_id]

(problem_info, curr_usePCA, curr_confounder, classifier, curr_row_idx) = configs
(curr_problem, curr_target, target_info) = problem_info
curr_row = RS_data[curr_row_idx]
curr_classifier = models[classifier]
curr_cv_out = setup[curr_problem]['CVs']['outer']
curr_score_out = setup[curr_problem]['scoring']['outer']
curr_y = target_info['y_col']
curr_X_only = curr_row.columns
curr_X = list(curr_X_only) + ([curr_confounder] if curr_confounder else [])
curr_df = pd.concat([curr_row, df[[curr_y] + ['group'] + ([curr_confounder] if curr_confounder else [])]], axis=1)

# Drop duplicated columns (can occur if confound overlaps)
curr_df = curr_df.loc[:, ~curr_df.T.duplicated()]

# Map/Filter groups for the current contrast; drop rows with all-NaN features or missing y
curr_df['group'] = curr_df['group'].map(target_info['group_labels'])
curr_df = curr_df[curr_df['group'].notnull()].dropna(subset=curr_X_only, how='all').dropna(subset=curr_y, how='any')

# Define feature/ confound channels for julearn
X_types = {"features": [x for x in curr_X if x != curr_confounder], "confound": ([curr_confounder] if curr_confounder else [])}

# ---------------------------
# Build pipeline (fold-safe)
# - Impute (median) + Robust scale
# - Optional confound removal (projects confound out of features)
# - Optional PCA with component bound: min(pca_max, p, 0.8*p, n_train-1)
# - Estimator (SVM/SVR) as defined in NeuroBED_ML_classifiers
# ---------------------------
pipeline_creator = PipelineCreator(problem_type=curr_problem)
pipeline_creator.add(SimpleImputer(strategy='median'), name='imputer', apply_to=["features", "confound"])
pipeline_creator.add(RobustScaler(), name='scaler', apply_to=["features", "confound"])
if curr_confounder:
    pipeline_creator.add("confound_removal", apply_to="features", confounds="confound")
if curr_usePCA:
    n_fold_samples = int(curr_df.shape[0] * (n_outer - 1) / n_outer)   # smallest training size per outer fold
    pca_nComps = min(pca_max_comps, len(curr_X_only), int(pca_retSignal * len(curr_X_only)), n_fold_samples - 1)
    pipeline_creator.add(PCA(n_components=pca_nComps), name='pca', apply_to="*")

pipeline_creator.add(curr_classifier, apply_to="*")

print(f"\n Running model {model_id} of {len(model_configs)}")
print(f'Running: Model {model_id}: row={curr_row_idx}, Target={curr_target}, Classifier={classifier}, PCA={curr_usePCA}, Confounder={curr_confounder or "None"}')

# ---------------------------
# Cross-validation run
# ---------------------------
start_time = time.time()
scores, model, inspector = run_cross_validation(
    X=curr_X,
    y=curr_y,
    data=curr_df,
    model=pipeline_creator,
    return_train_score=True,
    return_inspector=True,
    X_types=X_types,
    cv=curr_cv_out,
    scoring=curr_score_out,
    return_estimator='all',
    n_jobs=n_jobs,
)
elapsed = round((time.time() - start_time) / 60, 2)

# ---------------------------
# Persist main results (per-row model)
# ---------------------------
outfile = f"{outfile_baseName}_{curr_problem}_model{model_id:03}.pkl"
with open(outfile, "wb") as f:
    pickle.dump({
        'summary': {
            'model_id': model_id,
            'model ID': f"{model_counter}",
            'row': f"{curr_row_idx}",
            'target': curr_target,
            'classifier': classifier,
            'use_PCA': curr_usePCA,
            'n_features': len(curr_X),
            'pca_comps': pca_nComps if curr_usePCA else 'None',
            'confound_removed': curr_confounder if curr_confounder else 'None',
            'random_state': random_state,
            'time_min': elapsed,
        },
        'scores': scores,
        'model': model,
        'inspector': inspector,
    }, f)

print(f'Model {model_id}: row={curr_row_idx}, Target={curr_target}, Classifier={classifier}, PCA={curr_usePCA}, Confounder={curr_confounder or "None"} Train score={scores["train_"+curr_score_out[0]].mean():.4f}, Test score={scores["test_"+curr_score_out[0]].mean():.4f}, Time={elapsed:.2f} min')

# ---------------------------
# Optional: permutation testing (label shuffles)
# - Controlled by n_permut; each run shuffles y with its own seed
# ---------------------------
if n_permut > 0:
    def run_permutation(i):
        shuffled_df = curr_df.copy()
        shuffled_df[curr_y] = shuffle(curr_df[curr_y].values, random_state=i)
        perm_scores = run_cross_validation(
            X=curr_X,
            y=curr_y,
            data=shuffled_df,
            model=pipeline_creator,
            return_train_score=False,
            return_inspector=False,
            X_types=X_types,
            cv=curr_cv_out,
            scoring=curr_score_out,
            return_estimator='all',
            n_jobs=1,
        )
        return {'perm_state': i, 'scores': perm_scores}

    with ProcessPoolExecutor(max_workers=min(n_jobs, n_permut)) as executor:
        futures = [executor.submit(run_permutation, i) for i in perm_states[1:]]
        permutation_results = [f.result() for f in as_completed(futures)]

    perm_outfile = f"{outfile_baseName}_{curr_problem}_model{model_id:03}_permutations.pkl"
    with open(perm_outfile, "wb") as f:
        pickle.dump({
            'model_id': model_id,
            'permutation_scores': permutation_results
        }, f)

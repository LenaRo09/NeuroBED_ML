# -*- coding: utf-8 -*-
"""
-------------------------------------------------------------------------------
                                 NeuroBED_ML
                   MODEL 1 — Single-Modality ML Pipelines
-------------------------------------------------------------------------------
Author : Lenar
Created: 2025-05-11

Description
-----------
Runs cross-validated machine-learning pipelines for **single modalities**
(behavioral, task-fMRI, rsfMRI-derived features, structural MRI, blood).
For each target and modality, the script builds a fold-safe preprocessing
pipeline and trains:

- Classification: Dummy baseline, SVM
- Regression    : Dummy baseline, SVR (with BMI confound removal where defined)

Preprocessing includes median imputation, robust scaling, optional confound
removal, and fold-safe PCA (target ~80% retained variance, capped by
`pca_max_comps` and `n_train − 1`). For fMRI, the feature set can be expanded
with parcel-wise RSFC “top-10 rows” from the RS pre-analysis.

Workflow
--------
1) Load tabular dataset, category definitions, RSFC “top-10” (for fMRI), and
   full AAL3 RS matrices (if needed).
2) Enumerate configs: problem × task × PCA × estimator × modality.
3) Assemble X/y for the chosen modality (with fMRI special handling).
4) Build JULEARN pipelines (impute → scale → confound removal → PCA → model).
5) Run repeated outer CV; collect train/test metrics and inspector objects.
6) Save per-config result bundles (*.pkl) with summary + CV scores + models.

Inputs
------
- allData_precleaned_step2.2c_Final.pkl   : main subject × feature table
- data_cats.pkl                           : category mappings (features/targets)
- model0_RS_top10.pkl (optional, fMRI)    : parcel rows selected in RS pre-analysis
- AAL3Matrix_precleaned_step2.2c_Final.pkl: full AAL3 RS matrices (for fMRI case)

Outputs
-------
- {out_dir}/model1_singleModality_{classification|regression}_modelXXX.pkl
  Contains:
    - summary   : metadata (target, modality, confounds, PCA comps, timing)
    - scores    : CV metrics (train/test)
    - model     : fitted pipeline
    - inspector : JULEARN inspector

Notes
-----
- CV design: Repeated (n_repeats × n_outer) for both classification and regression.
- PCA components are bounded per fold by data geometry (min[pca_max, p, 0.8p, n_train−1]).
- Confound removal (e.g., BMI) is applied for specified regression targets.
- Optional label-permutation baselines can be enabled via `n_permut`.
-------------------------------------------------------------------------------
"""


# ---------------------------
# Imports & framework glue
# ---------------------------
# All imports unchanged
from julearn import config
from julearn.pipeline import PipelineCreator
from julearn.api import run_cross_validation
from julearn.model_selection import ContinuousStratifiedKFold,RepeatedContinuousStratifiedKFold
from julearn.utils import configure_logging
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler
from sklearn.model_selection import StratifiedKFold,RepeatedStratifiedKFold,KFold
from concurrent.futures import ProcessPoolExecutor, as_completed
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score, make_scorer
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.utils import shuffle
import time, os, pickle,sys,random

# Disable type checks in julearn (faster/less verbose)
config.disable_x_check = True

# ---------------------------
# Paths & input data
# ---------------------------
# Load paths and data
parent_dir = Path(os.path.dirname(os.path.abspath(__file__)))
base_dir = str(Path(parent_dir.parents[1]))
in_dir = f"{base_dir}/03 - data4ML"
out_dir = f'{str(parent_dir)}/02 - output/result_files/'

Path(out_dir).mkdir(parents=True, exist_ok=True)
sys.path.insert(1, base_dir+"/05 - utils/")

from NeuroBED_ML_classifiers import *
from NeuroBED_ML_helpers import *

# ---------------------------
# Job control & reproducibility
# ---------------------------
job_id = get_job_id(default=10)
model_id = job_id +1 

# Main subject/feature table
df = pd.read_pickle(f'{in_dir}/allData_precleaned_step2.2c_Final.pkl')

# Category mapping (feature groups, targets, etc.)
with open(f'{in_dir}/data_cats.pkl', 'rb') as f:
    catCombs = pickle.load(f)
    
# Prior RSFC parcel selection and full AAL3 RS matrices
RS_top10 = pd.read_pickle(f'{in_dir}/model0_RS_top10.pkl') 
RS       = pd.read_pickle(f'{in_dir}/AAL3Matrix_precleaned_step2.2c_Final.pkl') 

# ---------------------------
# Output naming, resources, CV settings
# ---------------------------
modelname          = "model1_singleModality"
outfile_baseName   = out_dir + modelname 
results            = {'regression': [], 'classification': []} 
max_workers        = int(os.environ.get("SLURM_CPUS_PER_TASK", 1))

# Problems, scorers, confound rules for regression targets
run_problems      = ['classification','regression']
usePCA_list       = [True]
scoring_out_class = ['accuracy','balanced_accuracy','f1']
scoring_in_class  = 'balanced_accuracy'
regression_confounders = {
    'Disease_unspecific_severity': None,
    'Weight_history_severity': 'BMI',
    'Eating_unspecific_severity': 'BMI',
    'Eating_specific_severity': 'BMI',
    'Binge_specific_severity': 'BMI',
}
scoring_out_regr  = ['r2','neg_mean_squared_error','explained_variance','neg_root_mean_squared_error']
scoring_in_regr   = 'neg_mean_squared_error'
n_repeats         = 5
n_outer           = 3
n_inner           = 3
n_permut          = 0
pca_retSignal     = 0.8          # 80% variance target (converted to cap on n_components)
pca_max_comps     = 100          # absolute cap on n_components

# Reproducibility seeds
seed = int(os.environ.get("GLOBAL_RANDOM_SEED", 100))
rng = random.Random(seed)
perm_states       = rng.sample(range(1, 100000), n_permut + 1)
random_state      = perm_states[0]
model_counter     = 0
n_jobs            = max_workers

# Outer CV: repeated 3-fold for both problems
cv_out_class      = RepeatedStratifiedKFold(n_splits=n_outer, n_repeats=n_repeats, random_state=random_state)
cv_out_regr       = RepeatedContinuousStratifiedKFold(n_splits=n_outer, method='binning',n_bins=n_outer,random_state=random_state)
cv_in_regr        = ContinuousStratifiedKFold(n_splits=n_inner, method='binning',n_bins=n_inner, random_state=random_state, shuffle=True)

# ---------------------------
# Modalities available
# ---------------------------
modality_list  = ['bh_neu','bh_spec', 'blood','task_fMRI_spec','task_fMRI_neu','fMRI','MRI']

# ---------------------------
# Task dictionaries
# ---------------------------
setup = {
    'classification': {
        'tasks': {
            'BEDvsCON_BED': {'y_col': 'group', 'group_labels': {1.0: 1.0, 2.0: np.nan, 3.0: 0.0, 4.0: np.nan}, 'confounder': None},
            'BNvsCON_BN':   {'y_col': 'group', 'group_labels': {1.0: np.nan, 2.0: 1.0, 3.0: np.nan, 4.0: 0.0}, 'confounder': None},
            'BEDvsBN':      {'y_col': 'group', 'group_labels': {1.0: 1.0, 2.0: 0.0, 3.0: np.nan, 4.0: np.nan}, 'confounder': 'BMI'},
            'PATvsCON':     {'y_col': 'group', 'group_labels': {1.0: 1.0, 2.0: 1.0, 3.0: 0.0, 4.0: 0.0}, 'confounder': None},
        },
        'estimators': ['DummyClassifier','SVM'],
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
        'estimators': ['DummyRegressor','SVR'],
        'scoring': {'outer': scoring_out_regr},
        'CVs': {'outer': cv_out_regr},
    },
}

# ---------------------------
# Expand to concrete model configs:
# problem × task × PCA × estimator × modality
# ---------------------------
model_configs = []
for problem_type in run_problems:
    for task_name, task_info in setup[problem_type]['tasks'].items():
        for use_pca in usePCA_list:
            for estimator in setup[problem_type]['estimators']:
                for modality_name in modality_list:
                    if task_info.get('confounder', None) == task_info.get('y_col', None):
                        continue
                    if problem_type == 'regression' and isinstance(task_info['y_col'], list):
                        for target_col in task_info['y_col']:
                            confounder = regression_confounders.get(target_col, None)
                            model_configs.append(((problem_type, f"{task_name}_{target_col}", {**task_info, 'y_col': target_col}), use_pca, confounder, estimator, modality_name))
                    else:
                        model_configs.append(((problem_type, task_name, task_info), use_pca, task_info.get('confounder', None), estimator, modality_name))

# ---------------------------
# Select config for this job_id
# ---------------------------
total_runs = len(model_configs)
configs = model_configs[job_id]
(curr_problem_info, curr_usePCA, curr_confounder, classifier, curr_mod_name) = configs
(curr_problem, curr_target, target_info) = curr_problem_info

# Pipeline pieces for this run
curr_classifier  = models[classifier]
curr_cv_out      = setup[curr_problem]['CVs']['outer']
curr_score_out   = setup[curr_problem]['scoring']['outer']
model_counter   += 1

# ---------------------------
# Assemble current X/y for chosen modality
# ---------------------------
curr_y = target_info['y_col']
curr_X_only = catCombs['features'][curr_mod_name] if curr_mod_name != 'fMRI' else []
curr_X = curr_X_only + ([curr_confounder] if curr_confounder else [])
cols_needed = list(set(curr_X + [curr_y] + ['group']))
curr_df = df[cols_needed].copy()
curr_df = curr_df.loc[:, ~curr_df.T.duplicated()]
curr_df['group'] = curr_df['group'].map(target_info['group_labels'])
curr_df = curr_df[curr_df['group'].notnull()]

# ---------------------------
# Special case: fMRI (use RS_top10 rows as features)
# - For the current target, pull top-10 predictive RS rows.
# - Build row-wise connectivity feature blocks per selected row,
#   rename with row prefix, and concatenate into a feature matrix.
# ---------------------------
if curr_mod_name == 'fMRI':
    n = next(iter(RS.values())).shape[0]
    subjects = list(curr_df.index)
    curr_rows = RS_top10.loc[RS_top10["target"] == curr_target].row.tolist()
    stacked = np.stack([RS[subj] for subj in subjects if subj in RS.keys()])
    RS_data = {}
    for row_idx in curr_rows:
        row_mask = np.ones(n, dtype=bool)
        row_mask[row_idx] = False
        row_data = stacked[:, row_idx, :][:, row_mask]
        col_labels = [f'col_{j}' for j in range(n) if j != row_idx]
        RS_df = pd.DataFrame(row_data, index=[subj for subj in subjects if subj in RS.keys()], columns=col_labels)
        RS_data[row_idx] = RS_df
    renamed_dfs = []
    for key, df in RS_data.items():
        renamed = df.copy()
        renamed.columns = [f"{key}_{col}" for col in df.columns]
        renamed_dfs.append(renamed)
    combined_df = pd.concat(renamed_dfs, axis=1)
    curr_df = pd.concat([curr_df,combined_df], axis=1)
    curr_X_only = combined_df.columns.tolist()
    curr_X = curr_X_only + ([curr_confounder] if curr_confounder else [])

# Drop rows with all-NaN features or missing target
curr_df = curr_df.dropna(subset=curr_X_only, how='all')
curr_df = curr_df.dropna(subset=[curr_y], how='any')

# ---------------------------
# Feature/Confound channel mapping for julearn
# ---------------------------
X_types = {"features": [x for x in curr_X if x != curr_confounder],
           "confound":([curr_confounder] if curr_confounder else [])}

# ---------------------------
# Build fold-safe pipeline:
# - Median impute + Robust scale (features & confound)
# - Optional confound removal (projects confound variance out of features)
# - PCA with fold-safe n_components:
#   n_PCA = min(pca_max, p, floor(0.8*p), n_train-1)
# - Estimator from NeuroBED_ML_classifiers
# ---------------------------
pipeline_creator = PipelineCreator(problem_type=curr_problem)
pipeline_creator.add(SimpleImputer(strategy='median'), name='imputer', apply_to=["features", "confound"])
pipeline_creator.add(RobustScaler(), name='scaler', apply_to=["features", "confound"])

if curr_confounder:
    pipeline_creator.add("confound_removal", apply_to="features", confounds="confound")

if curr_usePCA:
    n_fold_samples = int(curr_df.shape[0] * (n_outer - 1) / n_outer)
    pca_nComps     = min(pca_max_comps,len(curr_X_only),int(pca_retSignal * len(curr_X_only)),n_fold_samples - 1 )
    pipeline_creator.add(PCA(n_components=pca_nComps), name='pca', apply_to="*")

pipeline_creator.add(curr_classifier, apply_to="*")

print(f"\n Running model {model_id} of {len(model_configs)}")
print(f'Running: Model {model_counter}: {curr_mod_name}, Target={curr_target}, Classifier={classifier}, PCA={curr_usePCA}, Confounder={curr_confounder or "None"}') 

# ---------------------------
# Cross-validated training & scoring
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

# ---------------------------
# Persist model bundle (summary + fold-wise scores + trained folds)
# ---------------------------
elapsed = round((time.time() - start_time) / 60, 2)
outfile = f"{outfile_baseName}_{curr_problem}_model{model_id:03}.pkl"
with open(outfile, "wb") as f:
    pickle.dump({
        'summary': {
            'model_id': model_id,
            'model ID': f"{model_counter}",
            'modality': f"{curr_mod_name}",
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

# Console summary (train/test means for first outer metric)
print(f'Model {model_counter}: {curr_mod_name}, Target={curr_target}, Classifier={classifier}, PCA={curr_usePCA}, Confounder={curr_confounder or "None"} Train score={scores["train_"+curr_score_out[0]].mean  ():.4f}, Test score={scores["test_"+curr_score_out[0]].mean():.4f}, Time={elapsed:.2f} min')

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
# -*- coding: utf-8 -*-
"""
-------------------------------------------------------------------------------
                                 NeuroBED_ML
                 MODEL 2 — Multi-Modality ML Pipelines (Fusion)
-------------------------------------------------------------------------------
Author : Lenar
Created: 2025-06-15


Description
-----------
Runs cross-validated **multi-modality** machine-learning pipelines that fuse
behavioral, task-fMRI, rsfMRI-derived features, structural MRI, and blood
markers. Modality sets are organized by stimulus context (neutral, specific,
both) and exclude single-modality combos. For each target and modality set, the
script builds fold-safe preprocessing and trains:

- Classification: Dummy baseline, SVM
- Regression    : Dummy baseline, SVR (with BMI confound removal where defined)

Preprocessing includes median imputation, per-modality robust scaling, optional
confound removal, and **per-modality PCA** with a shared component count across
blocks (bounded by `pca_max_comps`, the smallest feature block size, and
`n_train − 1`). fMRI blocks are assembled from RSFC row-wise features
(top-10 parcels per target) derived in Model 0.

Workflow
--------
1) Load tabular dataset, category mappings, RSFC “top-10” rows, and full AAL3
   RS matrices (for fMRI blocks).
2) Enumerate configs: problem × task × (usePCA) × estimator × modality-set
   (with group label: neutral/specific/both).
3) Assemble features: concatenate non-fMRI sets; expand and append fMRI
   row-wise RSFC blocks for the current target.
4) Build JULEARN pipelines:
      impute → (optional) confound removal → per-modality scale → per-modality PCA
      → concatenate → estimator.
5) Run repeated outer CV; collect train/test metrics and inspector objects.
6) Save per-config result bundles (*.pkl) with summary + CV scores + models.
7) (Optional) Run label-permutation baselines when enabled.

Inputs
------
- allData_precleaned_step2.2c_Final.pkl    : subject × feature master table
- data_cats.pkl                            : feature dictionaries per modality
- model0_RS_top10.pkl                      : target-specific RSFC top parcels
- AAL3Matrix_precleaned_step2.2c_Final.pkl : full AAL3 RS connectivity

Outputs
-------
- {out_dir}/model2_combinedModels_{classification|regression}_modelXXX.pkl
  Contains:
    - summary   : modalities, group label, target, confounds, PCA comps, timing
    - scores    : CV metrics (train/test)
    - model     : fitted pipeline
    - inspector : JULEARN inspector

Notes
-----
- CV design: repeated (n_repeats × n_outer) for classification and regression.
- PCA components are **shared** across modality blocks and bounded by data
  geometry (min[pca_max, min_block_feats, 0.8·min_block_feats, n_train−1]).
- Confound removal (e.g., BMI) is applied for specified regression targets.
- Supports local execution and SLURM job arrays via `--job_id`.
-------------------------------------------------------------------------------
"""


# ---------------------------
# Library imports & julearn config
# ---------------------------
from julearn import config
config.disable_x_check = True # -- Disable type checking in julearn --

from julearn.pipeline import PipelineCreator
from julearn.api import run_cross_validation
from julearn.model_selection import ContinuousStratifiedKFold, RepeatedContinuousStratifiedKFold
from julearn.utils import configure_logging
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler,StandardScaler
from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold
from sklearn.decomposition import PCA
from sklearn.utils import shuffle
from concurrent.futures import ProcessPoolExecutor, as_completed
import pandas as pd
import numpy as np
from pathlib import Path
import time, os, sys, pickle, random
import argparse
import warnings


# -- Load paths and data --
parent_dir = Path(os.path.dirname(os.path.abspath(__file__)))
base_dir = str(Path(parent_dir.parents[1]))
in_dir = f"{base_dir}/03 - data4ML"
out_dir = f'{str(parent_dir)}/02 - output/result_files/'
Path(out_dir).mkdir(parents=True, exist_ok=True)
sys.path.insert(1, base_dir + "/05 - utils/")

from NeuroBED_ML_classifiers import *
from NeuroBED_ML_helpers import *

# -- Job ID from SLURM array or fallback default --
job_id = get_job_id(default=0)
model_id = job_id + 1

# -- Global Experimental Parameters --
modelname         = "model2_combinedModels"
outfile_baseName  = out_dir + modelname
run_problems      = ['classification', 'regression']
usePCA_list       = [True] # False
scoring_out_class = ['accuracy','balanced_accuracy','f1']
scoring_in_class  = 'balanced_accuracy'
# Confounder mapping for regression targets
regression_confounders = {
    'Disease_unspecific_severity': None,
    'Weight_history_severity': 'BMI',
    'Eating_unspecific_severity': 'BMI',
    'Eating_specific_severity': 'BMI',
    'Binge_specific_severity': 'BMI',
}
scoring_out_regr  = ['r2','neg_mean_squared_error','explained_variance','neg_root_mean_squared_error']
scoring_in_regr   = 'neg_mean_squared_error'
n_permut          = 0
pca_retSignal     = 0.8
pca_max_comps     = 100
seed              = int(os.environ.get("GLOBAL_RANDOM_SEED", 100))
rng               = random.Random(seed)
perm_states       = rng.sample(range(1, 100000), n_permut + 1)
random_state      = perm_states[0]
max_workers       = int(os.environ.get("SLURM_CPUS_PER_TASK", 1))
n_jobs            = max_workers


# -- Cross-validation settings --
# Outer CV estimates generalization; Inner CV available for grid-search/tuning (kept minimal)
n_repeats         = 5
n_outer           = 3
n_inner           = 3
cv_in_class       = StratifiedKFold(n_splits=n_inner, shuffle=True, random_state=random_state)
cv_out_class      = RepeatedStratifiedKFold(n_splits=n_outer, n_repeats=n_repeats, random_state=random_state)
cv_out_regr       = RepeatedContinuousStratifiedKFold(n_splits=n_outer, method='binning', n_bins=n_outer, random_state=random_state)
cv_in_regr        = ContinuousStratifiedKFold(n_splits=n_inner, method='binning', n_bins=n_inner, random_state=random_state, shuffle=True)

# -- Load data --
# df: master table with features/targets; catCombs: feature dictionaries per modality
# RS_top10: target-specific top parcels; RS: full AAL3 connectivity
# Main subject/feature table
df = pd.read_pickle(f'{in_dir}/allData_precleaned_step2.2c_Final.pkl')

# Category mapping (feature groups, targets, etc.)
with open(f'{in_dir}/data_cats.pkl', 'rb') as f:
    catCombs = pickle.load(f)
    
# Prior RSFC parcel selection and full AAL3 RS matrices
RS_top10 = pd.read_pickle(f'{in_dir}/model0_RS_top10.pkl') 
RS       = pd.read_pickle(f'{in_dir}/AAL3Matrix_precleaned_step2.2c_Final.pkl') 


MO_regr_cols = list(regression_confounders.keys())

# -- Modality combinations dictionary --
# Build candidate multimodal sets by stimulus context; later we skip single-modality combos
model_combinations = {
    'neutral': all_combinations(['bh_neu','blood','task_fMRI_neu','fMRI','MRI']),
    'specific': all_combinations(['bh_spec','blood','task_fMRI_spec','fMRI','MRI']),
    'both': [['bh_neu','bh_spec','blood','task_fMRI_spec','task_fMRI_neu','fMRI','MRI']]
}

# -- Flatten modality combinations into list and dictionary, skipping single-modality combos --
modality_set = set()
modality_list = []
modality_groups = {}

for group_name, combos in model_combinations.items():
    for combo in combos:
        if len(combo) > 1:
            key = tuple(sorted(combo))  # normalize ordering
            if key not in modality_set:
                modality_set.add(key)
                modality_list.append(list(key))
                modality_groups[key] = group_name

# EXPERIMENTAL SETUP
# Define tasks, estimators, scoring, and CVs for both problems
setup = {
    'classification': {
        'tasks': {
            'BEDvsCON_BED': {'y_col': 'group', 'group_labels': {1.0: 1.0, 2.0: np.nan, 3.0: 0.0, 4.0: np.nan}, 'confounder': None},
            'BNvsCON_BN':   {'y_col': 'group', 'group_labels': {1.0: np.nan, 2.0: 1.0, 3.0: np.nan, 4.0: 0.0}, 'confounder': None},
            'BEDvsBN':      {'y_col': 'group', 'group_labels': {1.0: 1.0, 2.0: 0.0, 3.0: np.nan, 4.0: np.nan}, 'confounder': 'BMI'},
            'PATvsCON':     {'y_col': 'group', 'group_labels': {1.0: 1.0, 2.0: 1.0, 3.0: 0.0, 4.0: 0.0}, 'confounder': None},
        },
        'estimators': ['DummyClassifier','SVM'],
        'scoring':    {'inner': scoring_in_class, 'outer': scoring_out_class},
        'CVs':        {'inner': cv_in_class, 'outer': cv_out_class},
    },
    'regression': {
        'tasks': {
            'Sev_PAT':    {'y_col': MO_regr_cols, 'group_labels': {1.0: 1.0, 2.0: 1.0, 3.0: np.nan, 4.0: np.nan}},
            'Sev_HC':     {'y_col': MO_regr_cols[:-1], 'group_labels': {1.0: np.nan, 2.0: np.nan, 3.0: 1.0, 4.0: 1.0}},
            'Sev_all':    {'y_col': MO_regr_cols[:-1], 'group_labels': {1.0: 1.0, 2.0: 1.0, 3.0: 1.0, 4.0: 1.0}},
            'Sev_BED':    {'y_col': MO_regr_cols, 'group_labels': {1.0: 1.0, 2.0: np.nan, 3.0: np.nan, 4.0: np.nan}},
            'Sev_BN':     {'y_col': MO_regr_cols, 'group_labels': {1.0: np.nan, 2.0: 1.0, 3.0: np.nan, 4.0: np.nan}},
        },
        'estimators': ['DummyRegressor','SVR'],
        'scoring':    {'inner': scoring_in_regr, 'outer': scoring_out_regr},
        'CVs':        {'inner': cv_in_regr, 'outer': cv_out_regr},
    },
}

# -- Build model configurations --
# Enumerate: problem × task × (usePCA) × estimator × modality-set (with group label)
model_configs = []
for problem_type in run_problems:
    for task_name, task_info in setup[problem_type]['tasks'].items():
        for use_pca in usePCA_list:
            for estimator in setup[problem_type]['estimators']:
                for curr_mods in modality_list:
                    if task_info.get('confounder') == task_info.get('y_col'):
                        continue
                    curr_modgroup = modality_groups[tuple(curr_mods)]
                    if problem_type == 'regression' and isinstance(task_info['y_col'], list):
                        for target_col in task_info['y_col']:
                            confounder = regression_confounders.get(target_col, None)
                            model_configs.append(((problem_type, f"{task_name}_{target_col}", {**task_info, 'y_col': target_col}),
                                                  use_pca,
                                                  confounder,
                                                  estimator,
                                                  curr_mods,
                                                  curr_modgroup))
                    else:
                        model_configs.append(((problem_type, task_name, task_info),
                                              use_pca,
                                              task_info.get('confounder', None),
                                              estimator,
                                              curr_mods,
                                              curr_modgroup))

# Total number of configs
total_runs = len(model_configs)
configs = model_configs[job_id]


# -- Extract model configuration for current job --
(curr_problem_info, curr_usePCA, curr_confounder, classifier, curr_mods, curr_modgroup) = configs
(curr_problem, curr_target, target_info) = curr_problem_info

# -- Feature assembly --
# Start with non-fMRI features (as listed in catCombs). fMRI handled below.
curr_X_only = []
for mod in curr_mods:
    if mod != 'fMRI':
        curr_X_only += catCombs['features'].get(mod, [])

# -- Handle fMRI separately with RS matrices --
# For the current target, load the preselected RS rows (top-10 parcels), expand row-wise edges,
# and append them to df before feature selection.
if 'fMRI' in curr_mods:
    n = next(iter(RS.values())).shape[0]
    subjects = list(df.index)
    curr_rows = RS_top10.loc[RS_top10["target"] == curr_target].row.tolist()
    stacked = np.stack([RS[subj] for subj in subjects if subj in RS])
    RS_data = {}
    for row_idx in curr_rows:
        row_mask = np.ones(n, dtype=bool)
        row_mask[row_idx] = False
        row_data = stacked[:, row_idx, :][:, row_mask]
        col_labels = [f'{row_idx}_{j}' for j in range(n) if j != row_idx]
        RS_df = pd.DataFrame(row_data, index=[subj for subj in subjects if subj in RS.keys()], columns=col_labels)
        RS_data[row_idx] = RS_df
    combined_df = pd.concat([df for df in RS_data.values()], axis=1)
    df = pd.concat([df, combined_df], axis=1)
    curr_X_only += combined_df.columns.tolist()

# -- Define target and feature columns --
curr_y = target_info['y_col']
curr_X = curr_X_only + ([curr_confounder] if curr_confounder else [])
curr_df = df.copy()
curr_df['group'] = curr_df['group'].map(target_info['group_labels'])
curr_df = curr_df[curr_df['group'].notnull()]
curr_df = curr_df.dropna(subset=curr_X_only, how='all')
curr_df = curr_df.dropna(subset=[curr_y], how='any')



# -- Model and pipeline setup --
# Retrieve estimator; wire inner/outer CV & scoring; build search params (for future tuning)
curr_classifier = models[classifier]
curr_params     = param_grid[classifier]
curr_cv_in      = setup[curr_problem]['CVs']['inner']
curr_cv_out     = setup[curr_problem]['CVs']['outer']
curr_score_in   = setup[curr_problem]['scoring']['inner']
curr_score_out  = setup[curr_problem]['scoring']['outer']

# -- Grid search config --
search_params = {
    'kind': 'grid',
    'cv': curr_cv_in,
    'scoring': curr_score_in,
    'refit': True,    
}

# X_types maps channels for preprocessing; each modality will get its own subset_*
X_types = {"confound": ([curr_confounder] if curr_confounder else [])}


if curr_usePCA:
    # --- Determine shared number of components across all modalities ---
    # Build per-modality feature lists for PCA application and scaling
    modality_features = {}
    for mod in curr_mods:
        if mod == 'fMRI':
            prefixes = tuple(f"{i}_" for i in range(166))  # ✅ tuple of strings
            modality_features[mod] = [col for col in curr_X_only if col.startswith(prefixes)]
        else:
            modality_features[mod] = catCombs['features'].get(mod, [])

    # Filter out any missing entries
    modality_features = {k: v for k, v in modality_features.items() if v}

    # Compute smallest feature count across modalities (min_m p_m)
    min_mod_feats = min(len(v) for v in modality_features.values())

    # Approximate number of training samples per fold
    n_fold_samples = int(curr_df.shape[0] * (n_outer - 1) / n_outer)

    # Shared number of PCA components (identical for each modality block)
    pca_nComps = min(pca_max_comps, min_mod_feats, int(pca_retSignal * min_mod_feats), n_fold_samples - 1)
    
    
    for mod, feat_list in modality_features.items():
        X_types[f'subset_{mod}'] = feat_list


# -- Pipeline creation --
# Per-modality: impute -> (optional) confound removal -> robust scale -> PCA -> concatenate -> estimator
pipeline_creator = PipelineCreator(problem_type=curr_problem)
pipeline_creator.add(SimpleImputer(strategy='median'), name='imputer', apply_to=[key for key in X_types.keys() if key != 'confound'])
#pipeline_creator.add(StandardScaler(), name='scaler', apply_to=[key for key in X_types.keys() if key != 'confound'])

if curr_confounder:
    pipeline_creator.add("confound_removal", apply_to=[key for key in X_types.keys() if key != 'confound'], confounds="confound")



# --- Add PCA for each modality separately ---
for mod, feat_list in modality_features.items():
    
    pipeline_creator.add(RobustScaler(), name=f'robustscaler_{mod}', apply_to=f'subset_{mod}') # use same feature set as for the pca
    
    if curr_usePCA:
      pipeline_creator.add(
          PCA(n_components=pca_nComps,whiten=False),
          name=f'subset_{mod}',
          apply_to=f'subset_{mod}'
      )
        
    
pipeline_creator.add(curr_classifier, apply_to="*")

# -- Run model --
print(f"\n Running model {model_id} of {len(model_configs)}")
print(f" Running: Modalities={curr_mods}, Group={curr_modgroup}, Target={curr_target}, Classifier={classifier}, PCA={curr_usePCA}, Confounder={curr_confounder}")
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
    n_jobs=max_workers,
)
elapsed = round((time.time() - start_time) / 60, 2)

# -- Save model --
outfile = f"{outfile_baseName}_{curr_problem}_model{model_id:03}.pkl"
with open(outfile, "wb") as f:
    pickle.dump({
        'summary': {
            'model_id': model_id,
            'modality': curr_mods,
            'modality_group': curr_modgroup,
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

# -- Permutation testing --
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
            search_params=search_params,
            n_jobs=1,
        )
        return {'perm_state': i, 'scores': perm_scores}

    with ProcessPoolExecutor(max_workers=min(max_workers, n_permut)) as executor:
        futures = [executor.submit(run_permutation, i) for i in perm_states[1:]]
        permutation_results = [future.result() for future in as_completed(futures)]

    perm_outfile = f"{outfile_baseName}_{curr_problem}_model{model_id:03}_permutations.pkl"
    with open(perm_outfile, "wb") as f:
        pickle.dump({
            'model_id': model_id,
            'permutation_scores': permutation_results
        }, f)

# -- Final report --
print(f"Model {model_id}: Modalities={curr_mods}, Group={curr_modgroup}, Target={curr_target}, Classifier={classifier}, PCA={curr_usePCA}, Confounder={curr_confounder or 'None'}\nTrain score={scores[    'train_'+curr_score_in].mean():.4f}, Test score={scores['test_'+curr_score_out[0]].mean():.4f}, Time={elapsed:.2f} min")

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
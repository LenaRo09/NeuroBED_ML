# -*- coding: utf-8 -*-
"""
-------------------------------------------------------------------------------
                             NeuroBED_ML Pipeline
                   Cross-Model Aggregation (Single + Combined)
-------------------------------------------------------------------------------
Author : Lenar
Created: 2025-07-15

Description
-----------
Aggregates and harmonizes model outputs from single-modality and combined-
modality pipelines into unified result files for cross-model comparisons.

It standardizes key columns (e.g., modality grouping, model type) and separates
classification and regression outcomes for subsequent group-level or
multimodal comparison analyses.

Workflow
--------
1. Load single-modality (model1) and combined-modality (model2) result files.
2. Annotate model origin ("single" vs "combined") and classify modalities as
   neutral, specific, or both.
3. Concatenate both datasets into a unified results DataFrame.
4. Split results by problem type (classification vs regression) and save
   separate .pkl files for downstream analyses.

Inputs
------
- model1_singleModality_results.pkl
- model2_combinedModalities_results.pkl

Outputs
-------
- classification_results_allModels.pkl
- regression_results_allModels.pkl
- results_allModels.pkl (full merged dataset)
-------------------------------------------------------------------------------
"""

import pandas as pd
import glob
import numpy as np

# -------------------------------------------------------------------------
# Define base directories and locate input result files for both pipelines
# -------------------------------------------------------------------------
basedir     = glob.glob('D:/NeuroBed_ML/analysis/* - models/')[0]
outdir      = glob.glob(f'{basedir}/*crossModel*/*results')[0]

model1_results   = glob.glob(f'{basedir}/*model1*/*results/model1_singleModality_results.pkl')[0]
model2_results   = glob.glob(f'{basedir}/*model2*/*results/model2_combinedModalities_results.pkl')[0]

# -------------------------------------------------------------------------
# Load and preprocess single-modality (model1) results
# -------------------------------------------------------------------------
df1 = pd.read_pickle(model1_results)
df1 = df1.rename(columns={'model ID': 'model_type'})   # standardize column name
df1['model_type'] = 'single'                           # flag as single-modality

# Derive modality grouping (neutral, specific, both) based on naming
df1["modality_group"] = np.select(
    [df1["modality"].str.contains("neu", case=False, na=False),
     df1["modality"].str.contains("spec", case=False, na=False)],
    ["neutral", "specific"], default="both")

# -------------------------------------------------------------------------
# Load and preprocess combined-modality (model2) results
# -------------------------------------------------------------------------
df2 = pd.read_pickle(model2_results)
df2['model_type'] = 'combined'                         # flag as combined-modality

# -------------------------------------------------------------------------
# Merge both result tables into one unified dataset
# -------------------------------------------------------------------------
df = pd.concat([df1, df2], ignore_index=True, sort=False)
df['problem'] = np.where(df['target'].str.contains('severity'),'regression','classification')

# -------------------------------------------------------------------------
# Split and export classification and regression subsets separately
# -------------------------------------------------------------------------
df_class = df.loc[(df['problem'] == 'classification') & (df['classifier'] != 'Dummy')].sort_values("target")
df_regr  = df.loc[(df['problem'] == 'regression') & (df['classifier'] != 'Dummy')].sort_values("target")

# Save outputs for downstream analyses
df_class.to_pickle(f'{outdir}/classification_results_allModels.pkl')
df_regr.to_pickle(f'{outdir}/regression_results_allModels.pkl')
df.to_pickle(f'{outdir}/results_allModels.pkl')

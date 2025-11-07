# -*- coding: utf-8 -*-
"""
-------------------------------------------------------------------------------
                             NeuroBED_ML Pipeline
                   Extract and Summarize Significant Models
-------------------------------------------------------------------------------
Author : Lenar
Created: 2025-06-24

Description
-----------
Post-processing and cleanup utility for aggregated Julearn model results within
the NeuroBED_ML framework. This script identifies and summarizes models showing
statistically significant performance improvements relative to the Dummy
baseline after corrected t-testing.

It supports both single-modality (model1) and multi-modality (model2) pipelines.

Workflow
---------
1. Load aggregated model results (*.pkl) from the result directory.
2. Split and annotate targets into group, problem type (classification/regression),
   and cleaned target names.
3. Identify all models with significant test metrics (p < 0.05) for either
   balanced accuracy (classification) or R² (regression).
4. Collect relevant metadata (target, modality, classifier, confounder, etc.)
   and summarize them in a clean output table.

Inputs
------
- Aggregated result file (e.g., model1_singleModality_noHPT_results.pkl)
- Corresponding model configuration file (e.g., model1_configs.xlsx)

Outputs
-------
- DataFrame of significant models (`sig_df`)
  Columns include: target, group, problem, model_id, classifier, modality,
  metric, t_stat, p_value, mean_score
- Optional Excel export (disabled by default; uncomment to save)

Notes
-----
- Significance threshold α = 0.05 (uncorrected, per-metric).
- Compatible with both unimodal and multimodal model variants.
- Visualization and exploratory plotting sections are provided but commented out.

-------------------------------------------------------------------------------
"""


import os,glob,pickle,warnings,random
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

basedir      = glob.glob('D:/NeuroBed_ML/analysis/* - models/')[0]

# === Plotting style ===
plt.style.use('D:/NeuroBed_ML/analysis/05 - utils/LR_ST2.mplstyle')
fonts = ['Poppins', 'Montserrat', 'Manrope', 'Figtree', 'Helvetica', 'Roboto', 'Quicksand', 'Arial']
plt.rcParams['font.family'] = fonts[random.randint(0, len(fonts) - 1)]
print('current font: ', plt.rcParams['font.family'][0])


modelname    = 'model2_combinedModalities' #'model1_singleModality'/'model2_combinedModalities'
result_file  = glob.glob(f'{basedir}*{modelname}/*results/{modelname}_results.pkl')[0]
outdir       = glob.glob(f'{basedir}*{modelname}/*results/')[0]

modellist = glob.glob(f'{basedir}*{modelname}/*info/*configs.xlsx')[0]

df = pd.read_pickle(result_file)


########################################
# 1. List Significant Models per Target
########################################

# Define significance threshold
alpha = 0.05

# Only keep p-value columns for the two metrics of interest
target_metrics = ['test_balanced_accuracy', 'test_r2']
pval_cols = [f"{metric}_p-val" for metric in target_metrics]

# Collect significant model rows
significant_models = []

for target in df['target'].unique():
    df_target = df[df['target'] == target]
    for _, row in df_target.iterrows():
        for pval_col in pval_cols:
            if pd.notna(row[pval_col]) and row[pval_col] < alpha:
                metric_name = pval_col.replace('_p-val', '')
                tstat_name  = metric_name +'_t-stat' 
                significant_models.append({
                    'target': row['target'],
                    'group': row['group'],
                    'problem': row['problem'],
                    'counfound': row['confound_removed'],
                    'model_id': row['model_id'],
                    'classifier': row['classifier'],
                    'modality': row['modality'],
                    'metric': metric_name,
                    't_stat': row[tstat_name],
                    'p_value': row[pval_col],
                    'mean_score': row.get(metric_name, np.nan)
                })

# Create summary DataFrame
sig_df = pd.DataFrame(significant_models).sort_values(by=['problem','target'])
sig_df.to_excel(outdir+modelname+'_signModels.xlsx')
sig_df.to_pickle(outdir+modelname+'_signModels.pkl')



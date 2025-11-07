# -*- coding: utf-8 -*-
"""
Script to summarize and extract top-performing MRI-based machine learning models.
Processes model output files, links results with AAL3 ROI names, and computes
performance summaries. Outputs top 10 ROIs per target, stratified by classifier
type and whether BMI was removed as a confound.

Author: lenar
Created: May 12, 2025
"""

import pandas as pd
import pickle, os, glob,sys
from pathlib import Path
import numpy as np


# Set file paths
base_dir = "D:/NeuroBed_ML/analysis"

sys.path.insert(1, f"{base_dir}/05 - utils/") # to get code from other files
from NeuroBED_ML_helpers import *

AAL3_file      = 'AAL3v1.txt'
config_file    = 'model0_configs.xlsx'
modelname      = 'model0_RS'
model_dir      = f'{base_dir}/04 - models/01 - {modelname}/'
out_dirs       = [f'{model_dir}/03 - results/',f"{base_dir}/03 - data4ML"]


files          = list(Path(f'{model_dir}/02 - output/result_files').glob("*_model*.pkl"))
df_all         = pd.DataFrame()
        

# check if files are complete
missing = find_missing_model_numbers(files, 1, 4482)
print("Missing model numbers:", missing)


# (1) Import AAL ROI names
AAL3 = pd.read_csv(f'{base_dir}/05 - utils/AAL3/{AAL3_file}', header=None)[0].str.split(' ', expand=True).drop(0, axis=1)
AAL3.columns = ['ROI_name', 'ROI_ID']
AAL3 = AAL3[~(AAL3['ROI_ID'] == '')].reset_index()


modellist               = pd.read_excel(f'{model_dir}01 - info/{config_file}')
modellist['model_num']  = modellist.index.map(lambda x: f"{x + 1:03d}" if x + 1 < 1000 else f"{x + 1:04d}")
targetlist = modellist.task_name.unique()


# Function to extract number from filename (assuming format like "model_001.pkl")
def get_file_id(f):
    name = f.name if hasattr(f, "name") else str(f)  # pathlib or string
    base = name.rsplit("_", 1)[-1].split(".")[0]    # get '001' from 'model_001.pkl'
    return base.replace('model','')
        
######################################################
# LOAD MODELS FOR EACH TARGET (to reduce memory load)
######################################################

for target in targetlist[:]:
    curr_models = modellist.loc[modellist.task_name==target]
    print (target, ': found ',len(curr_models),' models')
    
    # Load summary information from each model file: Filter and load only matching files
    summary_df = pd.DataFrame([
    {**pickle.load(open(f, "rb"))["summary"], "file": f.name}
    for f in files
    if "permutation" not in f.name and get_file_id(f) in curr_models.model_num.values
    ])
    
    summary_df = summary_df.sort_values(by='file')
    summary_df['row'] = summary_df['row'].astype(int)
    summary_df["model ID"] = modelname
    
    # (3) Load scores from each model file
    score_df = pd.DataFrame([
    {**pickle.load(open(f, "rb"))["scores"], "file": f.name}
    for f in files
    if "permutation" not in f.name and get_file_id(f) in curr_models.model_num.values
    ])
    
    score_df = score_df.sort_values(by='file')
    score_df['model_id'] = score_df['file'].str.extract(r'model(\d+)\.pkl$').astype(int)
   
    # (4) Map ROI names to each model using the 'row' index
    summary_df['ROI'] = summary_df.apply(
        lambda row: AAL3.loc[AAL3.index == row['row'], 'ROI_name'].values, axis=1)
    summary_df['ROI'] = summary_df['ROI'].apply(
        lambda x: x[0] if isinstance(x, (list, np.ndarray)) and len(x) > 0 else None)

    # (5) Average performance metrics across folds
    cols = score_df.filter(regex='test|train')
    for col in cols.columns:
        score_df[col] = score_df[col].apply(
            lambda x: np.mean(x) if isinstance(x, (list, np.ndarray, pd.Series)) and len(x) > 0 else x
        )


    # (6) Merge scores and summary information
    df = pd.merge(summary_df, score_df[list(cols.columns) + ['model_id']], on='model_id', how='inner')
    df_all = pd.concat([df_all, df], ignore_index=True)
    #df_all.to_pickle(result_dir+'/model0_fullResults.pkl')


# (9) Define performance metrics based on classifier type
metric_map = {
    'SVM': 'test_balanced_accuracy',  # Classification metric
    'ADAboostClass':'test_balanced_accuracy',
    'SVR': 'test_r2',  # Regression metric
    'ADAboostRegr': 'test_r2',
}

# Helper function to extract top N rows based on classifier-specific metric
def top_rows_by_dynamic_metric(group, top_n=10):
    classifier = group['classifier'].iloc[0]
    metric_col = metric_map.get(classifier)
    if metric_col and metric_col in group.columns:
        return group.nlargest(top_n, metric_col)
    return pd.DataFrame()

# (10) Extract top 10 ROIs per target group (BMI removed)
top10 = (
    df_all.groupby('target', group_keys=False)
    .apply(top_rows_by_dynamic_metric)
)


# Save to Pickle
for dest_dir in out_dirs:
    with open(f'{dest_dir}model0_RS_top10.pkl', 'wb') as f:
        pickle.dump(top10, f)
    # Save to Excel
    top10.to_excel(f'{dest_dir}model0_RS_top10.xlsx', index=False)








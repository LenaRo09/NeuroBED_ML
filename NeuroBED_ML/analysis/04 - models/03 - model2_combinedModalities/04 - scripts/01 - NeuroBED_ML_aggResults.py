# -*- coding: utf-8 -*-
"""
 -------------------------------------------------------------------------------
                             NeuroBED_ML Pipeline
                   Aggregate and Compare Julearn Model Results
-------------------------------------------------------------------------------
Author : Lenar
Created: 2025-06-17


Description
-----------
Aggregates, summarizes, and statistically compares performance metrics from
machine learning models trained using the Julearn framework within the 
NeuroBED_ML project. Designed for both single- and multi-modality pipelines.

For each predictive target, the script:
1. Loads all model result files (*.pkl) and configuration metadata.
2. Aggregates cross-validated train/test metrics across folds.
3. Merges model summaries and normalizes modality and classifier labels.
4. Performs corrected paired t-tests (Nadeau & Bengio) comparing each
   real classifier (e.g., SVM, AdaBoost) against the Dummy baseline.
5. Outputs merged results for all targets and modalities.

Inputs
------
- Model result files (*.pkl) from the Julearn runs.
- Corresponding model configuration file (e.g., model0_configs.xlsx).

Outputs
-------
- Combined per-target result tables (merged_summary DataFrame).
- Corrected t-test results comparing classifiers to the Dummy baseline.
- Optional: saved pickle (.pkl) and Excel (.xlsx) summaries.

"""

import sys
import glob
import pickle
import warnings
import pandas as pd
from julearn.stats.corrected_ttest import corrected_ttest

root_dir = 'D:/NeuroBed_ML/analysis/'
sys.path.insert(1, root_dir + "/05 - utils/")
from NeuroBED_ML_helpers import *


#======================================
############ CONFIGS ##################
#======================================

basedir     = glob.glob(f'{root_dir}/* - models/')[0]
modelname   = 'model2_combinedModalities' #'model1_singleModality'/'model2_combinedModalities'
result_dir  = 'result_files/'
outdir      = glob.glob(f'{basedir}*{modelname}/*results/')[0]

model_dir   = glob.glob(f'{basedir}*{modelname}/*output/*{result_dir}')[0]
configfile  = glob.glob(f'{basedir}*{modelname}/*info/{modelname.split('_')[0]}_configs.xlsx')[0]

files       = get_model_files(model_dir)
modellist   = load_model_list(configfile)
targetlist  = modellist.task_name.unique()
target_res  = [] # container to collect results per target
saveFiles   = True

#======================================
######## RUN AGGREGATION ##############
#======================================
all_missing = []
for target in targetlist[0:]:
    
    target_data = {}
    
    ### (1) get all models for the current target and check for missing ones
    curr_models = modellist[modellist.task_name == target]
    print(f"\nTarget: {target} | Models found: {len(curr_models)}")

    missing = check_missing_models(curr_models, files)
    all_missing.extend(missing)
    
    ### (2) Load each model for this target individually
    for mod in curr_models.model_num.values:
        curr_filename = [p for p in files if 'model'+mod+'.pkl' in p.name]
        if len(curr_filename) != 1:
            print (f'model num discrepency for target: {mod}')
            continue
        
        with open(curr_filename[0], "rb") as f:
            try:
                curr_model = pickle.load(f)
            except:
                print (curr_filename,': loading error!!')
        

        ### (3) Aggregate scores and append to summary
        metrics = curr_model['scores'].filter(regex='^(train|test)_').mean(axis=0).to_dict()
        # This dict will be used for t test and to get a merged summary for all models for this target
        target_data[mod] = {'summary':pd.DataFrame([{**curr_model['summary'], **metrics}]),
                            'scores':curr_model['scores']}

    ### (4) Prepare for t tests
    merged_summary = pd.concat([v['summary'] for v in target_data.values()], ignore_index=True)
    merged_summary["classifier"] = merged_summary["classifier"].apply(map_classifier_labels) # make classifier labels consistent
    merged_summary['model_id']   = merged_summary['model_id'].apply(lambda x: str(x)
                                  .zfill(3 if x < 1000 else 4)) # format id like in the filename
    merged_summary.set_index('model_id', inplace=True,drop=False)# set index for later
    
    if isinstance(merged_summary['modality'].iloc[0],list): # normalize modality column for multimodal models
        merged_summary['modality'] = merged_summary['modality'].apply(lambda x: '#'.join(sorted(x)))

    ## Create groupings (Dummy + real classifier(s) per modality)
    groupings = (
        merged_summary
        .sort_values('classifier')
        .groupby(['modality', 'classifier'])['model_id']
        .first().unstack().reset_index()
    )
    

    ### (5) Extract data for each modality and run t tests
    model_stats = []
    for group_idx in range(len(groupings)): # get all classifiers for each modality
        curr_mod   = groupings['modality'].iloc[group_idx] # modality
        print(f"Modality: {curr_mod} | running t tests")

        curr_group = groupings.iloc[group_idx].to_dict()   # all classifiers
        clfs       = [key for key in curr_group.keys() if key.lower() not in ['dummy', 'modality']]
 
        ## run ttest for each classifier against the dummy
        for clf in clfs:
            curr_clf_data   = target_data[curr_group[clf]]['scores']
            curr_dummy_data = target_data[curr_group['Dummy']]['scores']
            curr_sum_row    = merged_summary.index[merged_summary['model_id'] == curr_group[clf]][0]
            # one sided t-test
            with warnings.catch_warnings(): # ignore warnings about unequal set sizes
                warnings.filterwarnings("ignore", category=RuntimeWarning)
                curr_stats       = corrected_ttest(curr_clf_data, curr_dummy_data,
                                alternative='greater').set_index('metric').stack().to_frame().T
                
            # prepare df for merging (change index and column name)
            curr_stats.columns = ['_'.join(filter(None, col)) for col in curr_stats.columns.values]
            curr_stats.index = [curr_group[clf]]
            curr_stats.index.rename('model_id',inplace=True)
            curr_stats = curr_stats.loc[:, ~curr_stats.columns.str.contains("model")]
            model_stats.append(curr_stats)
    
    ### (5) Merge data 
    merged_summary = pd.concat([merged_summary,pd.concat(model_stats)],axis=1)
    target_res.append(merged_summary)
    print(f"\nTarget: {target} | Done!")

final_df = pd.concat(target_res, axis=0, join='outer')
final_df = split_target_info(final_df) # clean up target and create group col 4 later


if saveFiles:
    print(f"\Saving Files to: {outdir}")
    final_df.to_pickle(outdir+modelname+'_results.pkl')
    final_df.to_excel(outdir+modelname+'_results.xlsx')

print("\n=== DONE ===")




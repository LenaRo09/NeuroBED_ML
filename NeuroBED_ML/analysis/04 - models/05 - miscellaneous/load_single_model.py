# -*- coding: utf-8 -*-
"""
Aggregate Julearn Model Results

This script loads, merges, and analyzes results from multiple machine learning models
trained using Julearn. It computes performance metrics and performs corrected t-tests
against a baseline classifier (Dummy).

Author: lenar
Created: 2025-06-17

Usage:
    Adjust the file paths and configuration settings in the `main()` function.

Dependencies:
    - pandas
    - numpy
    - julearn
    - openpyxl

"""

import os,sys
import glob
import pickle
import warnings
from pathlib import Path
import numpy as np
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
suffix      = 'noHPT2_RSsep' #'noHPT'
result_dir  = f'result_files_{suffix}/'
outdir      = glob.glob(f'{basedir}*{modelname}/*results/')[0]

model_dir   = glob.glob(f'{basedir}*{modelname}/*output/*{result_dir}')[0]
configfile  = glob.glob(f'{basedir}*{modelname}/*info/{modelname.split('_')[0]}_configs.xlsx')[0]

files       = get_model_files(model_dir)
modellist   = load_model_list(configfile)
targetlist  = modellist.task_name.unique()
target_res  = [] # container to collect results per target
saveFiles   = False

#======================================
######## RUN AGGREGATION ##############
#======================================

with open('model2_combinedModels_classification_model001.pkl', "rb") as f:
    curr_model = pickle.load(f)
    
  
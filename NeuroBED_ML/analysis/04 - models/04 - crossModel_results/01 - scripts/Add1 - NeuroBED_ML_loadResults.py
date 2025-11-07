# -*- coding: utf-8 -*-
"""
Created on Sat Sep 27 19:40:02 2025

@author: lenar
"""

import pandas as pd
import glob
import numpy as np

basedir     = glob.glob('D:/NeuroBed_ML/analysis/* - models/')[0]

clas = pd.read_pickle(glob.glob(f'{basedir}/*crossModel_results/*results/classification_results_allModels.pkl')[0])
regr = pd.read_pickle(glob.glob(f'{basedir}/*crossModel_results/*results/regression_results_allModels.pkl')[0])

uni1 = clas.loc[clas.model_type!='single']
uni2 = regr.loc[regr.model_type!='single']

ttest_regr = pd.read_excel('regr_ttest.xlsx')

f = ttest_regr.loc[ttest_regr.p_paired < 0.05]


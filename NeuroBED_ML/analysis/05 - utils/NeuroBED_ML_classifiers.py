'''
NeuroBED_ML classifiers
'''
# estimators
from sklearn.svm import SVC, LinearSVC, SVR
from sklearn.dummy import DummyClassifier,DummyRegressor
from sklearn.linear_model import ElasticNet, LogisticRegression,Ridge
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.multiclass import OneVsRestClassifier
from sklearn.multioutput import MultiOutputRegressor
from sklearn.ensemble import AdaBoostClassifier,AdaBoostRegressor
import xgboost as xgb
import numpy as np

# define models
models = {
    'DummyClassifier': DummyClassifier(),

    # CLASSIFICATION
    'LogReg': LogisticRegression(),
    'SVM': SVC(),
    'RandomForest': RandomForestClassifier(),
    'MLP': MLPClassifier(),
    'KNN': KNeighborsClassifier(),
    'XGBoost': xgb.XGBClassifier(),
    'ADAboostClass':AdaBoostClassifier(algorithm='SAMME'),

    # REGRESSION
    'DummyRegressor': DummyRegressor(),
    'SVR': SVR(),
    'KNR': KNeighborsRegressor(),
    'ElasticNet': ElasticNet(),
    'ADAboostRegr':AdaBoostRegressor(),
    'MO_ADAboost': MultiOutputRegressor(AdaBoostRegressor()),
    'Ridge': Ridge(),
}
    
# define hyperparameter search space
param_grid  = { 
    'DummyClassifier': {},
    
    ##########################
    ##### CLASSIFICATION #####
    ##########################
    
    'LogReg': {
        'solver': ['newton-cg', 'lbfgs', 'liblinear', 'saga'],
        'penalty': ['l1', 'l2', 'elasticnet'],
        'C': [float(10**x) for x in range(-4, 4)],
        'l1_ratio': np.random.uniform(size=5),
        'max_iter': [10000]
    },
    'SVM': {
        'kernel': ['linear','rbf'], #'rbf', 'poly'
        'C': [float(10**x) for x in range(-3, 3)],
        'gamma': [float(10**x) for x in range(-3, 4)],
        'probability': [True],
    },
    'RandomForest': {
        'n_estimators': [10, 25, 100],
         #max_config['features']: ["auto", 3, 9, 15],
        'max_depth': [int(x) for x in np.linspace(10, 110, num = 11)]+[None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
        'bootstrap': [True, False]
    },
    'MLP': {
        'hidden_layer_sizes': [10, 50, 100],
        'solver': ['lbfgs', 'sgd', 'adam'],
        'alpha': [float(10**x) for x in range(-2,2)],
        'batch_size': [int(2**x) for x in range(3, 5)],
        'learning_rate': ['constant', 'invscaling', 'adaptive'],
        'max_iter': [2000],
        'warm_start': [False, True]
    },
    'XGBoost': {
    'booster': ['gbtree'],
    'learning_rate': [0.01, 0.1],
    'n_estimators': [25, 100],
    'max_depth': [3, 6, 10],
    'lambda': [1, 10],
    'alpha': [0, 1],
    },
    
    'KNN': {
    'n_neighbors': [3, 5, 7],               # Try small k values
    'weights': ['uniform', 'distance'],    # Weight neighbors equally or by distance
    'metric': ['euclidean', 'manhattan']   # Common distance metrics
    },
    
    'ADAboostClass': {
    "n_estimators": [10, 25, 50, 75, 100],             # Keep it low for small data
    "learning_rate": [0.01, 0.05, 0.1, 0.5, 1.0],       # Lower rates help generalize
    "base_estimator__max_depth": [1, 2],               # Stumps or shallow trees
    "base_estimator__min_samples_split": [2, 5],       # Avoid splits on few samples
    "base_estimator__min_samples_leaf": [1, 2],        # Control overfitting
    },
    ##########################
    ####### REGRESSION #######
    ##########################
    'DummyRegressor': {},
    
    'SVR':{
    "C": [0.1, 1, 10, 100],
    "epsilon": [0.01, 0.1, 0.5],
    "kernel": ["linear"],
    "gamma": ["scale", "auto"]
    },

    'ElasticNet': {
    "alpha": [0.001, 0.01, 0.1, 1.0, 10.0],
    "l1_ratio": [0.1, 0.5, 0.7, 0.9, 1.0],
    },
    'KNR': {
    "n_neighbors": [3, 5, 7, 10, 15],
    "weights": ["uniform", "distance"],
    "p": [1, 2],
    },
    'ADAboostRegr':{
    "n_estimators": [10, 25, 50, 75],              # Fewer estimators for small data
    "learning_rate": [0.01, 0.05, 0.1, 0.5, 1.0],   # Lower = more robust
    "base_estimator__max_depth": [1, 2],           # Simple regressors reduce overfitting
    "base_estimator__min_samples_split": [2, 5],   # Don't split on tiny groups
    "base_estimator__min_samples_leaf": [1, 2],    # Avoid fragile leaves
    },
    
    'MO_ADAboost' : {
    "n_estimators": [10, 25, 50, 75],              # Fewer estimators for small data
    "learning_rate": [0.01, 0.05, 0.1, 0.5, 1.0],  # Lower = more robust
    "base_estimator__max_depth": [1, 2],           # Simple regressors reduce overfitting
    "base_estimator__min_samples_split": [2, 5],   # Don't split on tiny groups
    "base_estimator__min_samples_leaf": [1, 2],    # Avoid fragile leaves
    },
    
    'ElasticNet': {
        "alpha": [0.001, 0.01, 0.1, 1.0, 10.0],
        "l1_ratio": [0.1, 0.5, 0.7, 0.9, 1.0]
    },
    'Ridge': {
        "alpha": [0.01, 0.1, 1.0, 10.0, 100.0]
    },
    
}


'''
NeuroBED_ML 
Python helper functions used for data preprocessing, 
outlier detection, correlation analysis, SHAP computation, 
ROC visualization, and model bookkeeping within the NeuroBED_ML framework.
'''
import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
import seaborn as sns
import os,re
from sklearn.metrics import roc_auc_score, make_scorer
from IPython.display import display, HTML
from pathlib import Path
from itertools import combinations

def convert_display_zScore(df,zthresh=3,numPlots=10,saveStats=False):

    df = df.apply(pd.to_numeric, errors='coerce') # convert all columns to numeric first
    
    # convert everything to (absolute) z scores. These will be all positive. Outlier threshold is 'zthresh'.
    zscore = pd.DataFrame(np.abs(stats.zscore(df.select_dtypes(include=["float"]),nan_policy='omit')),columns=df.columns)
    
    if saveStats: # save a list of features with z scores above the specified threshold for each subject
        threshlist = pd.DataFrame()
        threshlist['thresh_'+str(zthresh)] = zscore.gt(zthresh).apply(lambda x: x.index[x].tolist(), axis=1)
        Path(saveStats).parent.mkdir(parents=True, exist_ok=True) # create outdir if it does not exist already
        threshlist.to_csv(saveStats)
    
    # Do a maximum of 10 plots at once
    if len(zscore.columns) < numPlots:
        numPlots =  len(zscore.columns)
    
    # start plotting
    n_cols = list(range(0,len(zscore.columns),numPlots))
    n_cols.append(len(zscore.columns))
    for i in range(0,len(n_cols)-1):
        curr_cols = zscore.iloc[:, list(range(n_cols[i],n_cols[i+1]))]
        curr_plot = curr_cols.interpolate(method='linear').plot(subplots=True,grid=True,figsize=(8,5),layout=(5,2))
        
        for ax,col in zip(plt.gcf().axes,curr_cols.columns):
            above_thresh = curr_cols.loc[curr_cols[col]>zthresh].index.tolist()
            ax.legend(loc=1)
            ax.set_xlim(0,len(zscore))
            ax.set_ylim(-1,5)
            ax.set_xticklabels([])
            if len(above_thresh) == 0:
                ax.text(1,-0.8,str(len(above_thresh)) + ' subjects above threshold',fontsize=7,color='gray')
            else:
                s = (','.join(['%s']*len(above_thresh))) % tuple(above_thresh)
                ax.text(1,-0.8,str(len(above_thresh)) + ' subjects above threshold: '+s,fontsize=7,color='red')
        
        plt.tight_layout()
        plt.show()
        plt.clf()
        plt.close()
    return zscore
 
 


def corrMatrix(
    X,
    table=True,
    plot=False,
    cmap="RdBu_r",
    saveFile=None,
    redo=False,
    fromFile=False,
    ax=None
):
    """
    Computes and optionally displays a correlation matrix for a DataFrame X.

    Parameters
    ----------
    X : pd.DataFrame
        Input data with numerical values (non-numeric columns are ignored).
    table : bool, default=True
        If True, print a table of correlation coefficients with significance levels.
    plot : bool, default=False
        If True, plot a heatmap of the correlation matrix.
    cmap : str, default="RdBu_r"
        Color map used for heatmap.
    saveFile : str or None, default=None
        Base path (without extension) to save or load correlation matrices.
        Will write/read `<saveFile>_rho.pkl` and `<saveFile>_pval.pkl`.
    redo : bool, default=False
        If True, force re-computation even if saved files exist.
    fromFile : bool, default=False
        If True and saved matrices exist, load them directly and skip computation.
    ax : matplotlib axis, optional
        Axis to draw heatmap on. If None, a new one is created.

    Returns
    -------
    rho : pd.DataFrame
        Correlation coefficients (Pearson r).
    pval : pd.DataFrame
        Corresponding p-values.
    ax : matplotlib axis or None
        Axis containing the plot if `plot=True`, otherwise None.
    """
    # Numeric columns only
    X_num = X.select_dtypes(include="number").copy()

    rho_file = f"{saveFile}_rho.pkl" if saveFile else None
    pval_file = f"{saveFile}_pval.pkl" if saveFile else None

    # CASE 1: Explicitly load from file if requested
    if fromFile and saveFile and os.path.exists(rho_file) and os.path.exists(pval_file):
        print(f"Loading correlation matrices from disk: {saveFile}")
        rho = pd.read_pickle(rho_file)
        pval = pd.read_pickle(pval_file)

    # CASE 2: Load automatically if they exist and not forcing redo
    elif (
        saveFile
        and not redo
        and os.path.exists(rho_file)
        and os.path.exists(pval_file)
    ):
        print(f"Found existing correlation matrices; loading from disk: {saveFile}")
        rho = pd.read_pickle(rho_file)
        pval = pd.read_pickle(pval_file)

    # CASE 3: Otherwise compute new matrices
    else:
        def pval_safe(x, y):
            x = np.asarray(x, dtype=float)
            y = np.asarray(y, dtype=float)
            mask = np.isfinite(x) & np.isfinite(y)
            x, y = x[mask], y[mask]
            if x.size < 3 or np.unique(x).size < 2 or np.unique(y).size < 2:
                return np.nan
            try:
                return pearsonr(x, y)[1]
            except Exception:
                return np.nan

        # Compute correlation coefficients and p-values
        rho = X_num.corr(method="pearson")
        pval = X_num.corr(method=pval_safe)
        if pval.size > 0 and pval.shape[0] == pval.shape[1]:
            np.fill_diagonal(pval.values, 0.0)

        # Save to file if requested
        if saveFile:
            Path(saveFile).parent.mkdir(parents=True, exist_ok=True)
            rho.to_pickle(rho_file)
            pval.to_pickle(pval_file)
            print(f"Saved correlation matrices to: {saveFile}_rho.pkl / _pval.pkl")

    # Optional: significance table
    if table:
        def stars(p):
            if pd.isna(p): return ""
            s = ""
            if p <= 0.05:  s += "*"
            if p <= 0.01:  s += "*"
            if p <= 0.001: s += "*"
            return s
        significance = pval.map(stars)
        corr_table = rho.round(2).astype(str) + significance
        print(corr_table)

    # Optional: heatmap plot
    if plot:
        created_ax = False
        if ax is None:
            _, ax = plt.subplots(figsize=(8, 6))
            created_ax = True
        sns.heatmap(data=rho, vmin=-1, vmax=1, annot=False, cmap=cmap, ax=ax)
        ax.set_title("Correlation Matrix")
        plt.tight_layout()
        if created_ax:
            plt.show()

    return rho, pval, ax




def get_shap_values_across_folds(inspector, df, features, target_col, cv_strategy):
    """
    Computes SHAP values across CV folds using trained models from the inspector.

    Parameters:
    -----
        inspector   : Trained model inspector from JULEARN
        df          : DataFrame containing the dataset
        features    : List of feature column names
        target_col  : Name of the target column
        cv_strategy : Cross-validation splitter (e.g., StratifiedKFold or RepeatedStratifiedKFold)

    Returns:
    -----
        shap_values_all : numpy array of SHAP values concatenated across folds
        X_test_all      : pandas DataFrame of test data concatenated across folds
        
    Usage:
    -----
    shap_values_all, X_test_all = get_shap_values_across_folds(
    inspector=inspector,
    df=df,
    features=use_features,
    target_col='target',
    cv_strategy=cv_out_j)
    """
    import shap
    import numpy as np
    import pandas as pd

    SHAP_AVGvalues = []
    SHAP_Xtest     = []

    for i, (train_idx, test_idx) in enumerate(cv_strategy.split(df[features], df[target_col])):
        X_train, X_test = df[features].iloc[train_idx], df[features].iloc[test_idx]
        y_train, y_test = df[target_col].iloc[train_idx], df[target_col].iloc[test_idx]

        curr_model = inspector.folds[i].model._model

        # Use shap.Explainer with model prediction
        explainer = shap.Explainer(curr_model.predict, X_test)
        shap_values = explainer(X_test)

        SHAP_AVGvalues.append(shap_values.values)
        SHAP_Xtest.append(X_test)

    shap_values_all = np.vstack(SHAP_AVGvalues)
    X_test_all      = pd.concat(SHAP_Xtest)

    return shap_values_all, X_test_all


def plot_shap_summaries(SHAP_AVGvalues, SHAP_Xtest, feature_names, do_plots=['foldwise','summary','bar']):
    """
    Plots SHAP fold-wise summary plots, a global beeswarm summary,
    and a mean SHAP bar chart.

    Parameters:
    -----
        SHAP_AVGvalues : List of SHAP value arrays (1 per fold)
        SHAP_Xtest     : List of DataFrames (X_test per fold)
        feature_names  : List of feature names (used in plots)
        do_plots       : List of plot types (foldwise,summary and/or bar)

    Returns:
    -----
        figs_axes : Dictionary of figures and axes:
            - 'foldwise': List of (fig, ax) per fold
            - 'summary' : (fig, ax) for global beeswarm
            - 'bar'     : (fig, ax) for mean SHAP bar chart
    """
    figs_axes = {'foldwise': []}
    
    # Concatenate all SHAP values and test sets
    SHAP_AVGvalues_stacked = np.vstack(SHAP_AVGvalues)
    SHAP_Xtest_stacked     = pd.concat(SHAP_Xtest)
    
    # Fold-wise SHAP summary plots
    if 'foldwise' in do_plots:
        for fold in range(len(SHAP_AVGvalues)):
            fig, ax = plt.subplots()
            shap.summary_plot(SHAP_AVGvalues[fold], SHAP_Xtest[fold], feature_names=feature_names, show=False)
            ax.set_title(f"SHAP values for Fold {fold+1}")
            plt.tight_layout()
            plt.show()
            figs_axes['foldwise'].append((fig, ax))

    

    elif 'summary' in do_plots:
        # Global summary plot (beeswarm)
        fig_sum, ax_sum = plt.subplots()
        shap.summary_plot(SHAP_AVGvalues_stacked, SHAP_Xtest_stacked, feature_names=feature_names, show=False)
        plt.tight_layout()
        plt.show()
        figs_axes['summary'] = (fig_sum, ax_sum)

    elif 'bar' in do_plots:
        # Mean absolute SHAP bar plot
        abs_shap = np.abs(SHAP_AVGvalues_stacked).mean(axis=0)
        shap_df = pd.DataFrame({'Feature': feature_names, 'Mean SHAP Value': abs_shap})
        shap_df = shap_df.sort_values('Mean SHAP Value', ascending=False)

        fig_bar, ax_bar = plt.subplots(figsize=(10, 6))
        ax_bar.barh(shap_df['Feature'], shap_df['Mean SHAP Value'], color='skyblue')
        ax_bar.set_xlabel("Mean Absolute SHAP Value")
        ax_bar.set_title("Average SHAP Values Across Folds")
        ax_bar.invert_yaxis()
        plt.tight_layout()
        plt.show()
        figs_axes['bar'] = (fig_bar, ax_bar)

    return figs_axes
    

def ju_plot_ROC(yprobs,ytests,n_splits=5,chance_level=0.5,n_interp=10,pos_label=1):
    '''
    plots ROC curve for binary cross-validated classifications. Also plots 
    a mean ROC curve across cross-validation folds with SEM.

    Parameters
    ----------
    yprobs : LIST/ARRAY
        Estimated y test scores.
    ytests : LIST/ARRAY
        True y test scores.
    n_splits : FLOAT
        number of cross-validation folds (outer loop)
    chance_level : FLOAT
        n groups/2
    n_interp : FLOAT
        interpolation steps for the mean ROC curve. Set between 10 and 100.

    Returns
    -------
    fig : MATPLOTLIB FIGURE
        Figure.
    ax : MATPLOTLIB AXIS
        Axis.
        
    Usage
    -----
    cv_predictions  = inspector.folds.predict_proba()
    yprobs_foldwise = [cv_predictions.iloc[cv_out_j_idx['fold_'+str(i)]['test'], :2].to_numpy()for i in range(1,len(cv_out_j_idx)+1)]
    ytests_foldwise = [cv_predictions.iloc[cv_out_j_idx['fold_'+str(i)]['test'], 2].to_numpy()for i in range(1,len(cv_out_j_idx)+1)]
    fig,ax,mean_auc,mean_tpr,precision, recall,mean_fpr = ju_plot_ROC(yprobs_foldwise,ytests_foldwise,n_splits=3,chance_level=0.5,n_interp=10)


    '''

    mean_tpr = 0.0
    mean_fpr = np.linspace(0, 1, n_interp)
    
    fig, ax = plt.subplots(figsize=(5,5))
    print ('ran')
    for i in range(n_splits): # get fpr and tpr from each fold
            
        fpr, tpr, thresholds = roc_curve(ytests[i], yprobs[i][:,1],pos_label=pos_label)
        precision, recall, _ = precision_recall_curve(ytests[i], yprobs[i][:,1],pos_label=pos_label)

        roc_auc = auc(fpr, tpr) # auc from each fold
        ax.plot(fpr, tpr, lw=1, alpha=0.3, # plot curve for each fold
                  label='ROC fold %d (AUC = %0.2f)' % (i, roc_auc))
    
        mean_tpr += np.interp(mean_fpr, fpr, tpr) # collect data for mean curve
       
    # calculate mean tpr and auc
    mean_tpr    /= n_splits
    mean_tpr[0]  = 0.0
    mean_tpr[-1] = 1.0
    mean_auc     = auc(mean_fpr, mean_tpr)
    # calculate std for mean ROC
    std_tpr    = stats.sem(mean_tpr)
    tprs_upper = np.minimum(mean_tpr + std_tpr, 1)
    tprs_lower = np.maximum(mean_tpr - std_tpr, 0)
    
    # plot some extras
    ax.plot(mean_fpr, mean_tpr, 'k--',
              label='Mean ROC (AUC = %0.2f)' % mean_auc, lw=2)
    ax.plot(mean_fpr,mean_fpr, '--',
              label='Chance (AUC = %0.2f)' % chance_level, lw=1)
    ax.fill_between(mean_fpr, tprs_lower, tprs_upper, color='grey',alpha=0.5)
                  
    
    plt.xlim([-0.05, 1.05])
    plt.ylim([-0.05, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver operating characteristic')
    plt.legend(loc="lower right")
    plt.plot()
    return fig,ax,mean_auc,mean_tpr,precision, recall,mean_fpr
    




## USEFUL SNIPLETS #
# (1) return training and test sets for each fold
#for i, (train_index, test_index) in enumerate(cv.split(df[use_features],df['target'])):
#print(f"Fold {i}:")
#print(f"  Train: index={train_index}")
#print(f"  Test:  index={test_index}")
# (2) predictions and target class - use for calculating ROC etc.
#cv_predictions = inspector.folds.predict()
#creator.add("zscore", with_mean=[True, False])
#creator.add("pca", n_components=2)
#pipeline_creator.add("svm",apply_to="*",**{"SVC"+key:value for key,value in param_grid.items()})
#["accuracy","balanced_accuracy", "roc_auc"],
#from julearn.viz import plot_scores
# panel = plot_scores(scores)


def safe_roc_auc(y_true, y_score):
    try:
        return roc_auc_score(y_true, y_score)
    except ValueError:
        return np.nan


def get_job_id(default=1):
    """
    Retrieve the job ID from command-line arguments or default to local execution.

    This function is designed for flexible use in both high-performance computing (HPC)
    environments (e.g., SLURM job arrays) and local machines. If run with command-line
    arguments, it expects a `--job_id` argument. If no arguments are provided, it defaults
    to `job_id=0` for local testing or development.

    Returns
    -------
    job_id : int
        The job ID for the current execution context.

    Raises
    ------
    ValueError
        If the script is run with command-line arguments but without specifying --job_id.

    Examples
    --------
    Run on HPC with SLURM:
        $ python script.py --job_id=5

    Run locally (no arguments):
        $ python script.py
    """
    import argparse
    import sys

    parser = argparse.ArgumentParser()
    parser.add_argument("--job_id", type=int, default=default)

    if len(sys.argv) > 1:
        args = parser.parse_args()
        job_id = args.job_id
        if job_id is None:
            raise ValueError("Please provide --job_id when running on HPC.")
    else:
        print("No command-line arguments provided. Running locally with job_id=",default)
        job_id = default

    return job_id


def compute_weighted_severity_indices(df, severity_dict, weight_dict=None,suffix=''):
    """
    Computes domain-specific severity indices based on normalized features and optional weights.
    
    Parameters:
        df (pd.DataFrame): Input dataframe with clinical features.
        severity_dict (dict): Dictionary of the form {domain_name: [list of feature names]}.
        weight_dict (dict, optional): Dictionary of the form {domain_name: [list of weights]}.
                                      If None, equal weights are used.
    
    Returns:
        pd.DataFrame: A copy of df with new severity index columns added.
    """
    df_result = df.copy()

    for domain, features in severity_dict.items():
        available_features = [f for f in features if f in df.columns]
        if not available_features:
            print(f"Warning: No available features found for domain '{domain}'")
            continue

        # Extract feature data
        feature_data = df[available_features].astype(float)

        # Min-max normalize each feature to [0, 1]
        normed = (feature_data - feature_data.min()) / (feature_data.max() - feature_data.min())

        # Apply weights
        if weight_dict and domain in weight_dict:
            weights = np.array(weight_dict[domain])
            if len(weights) != len(available_features):
                raise ValueError(f"Weight count does not match feature count in domain '{domain}'")
            weights = weights / np.sum(weights)  # Normalize weights to sum to 1
            severity_score = (normed * weights).sum(axis=1)
        else:
            # Equal weights
            severity_score = normed.mean(axis=1)

        df_result[domain + suffix] = severity_score

    return df_result


def displayDictJupyter(myDict, val_lim=30):
    """
    Display a dictionary as an HTML table in Jupyter, truncating long list values.

    Parameters:
    ----------
    myDict : dict
        The dictionary to display. Values should be list-like (e.g., list or tuple) for truncation to apply.
    
    val_lim : int, optional (default=30)
        The maximum number of elements to display for each value. 
        If a value is a list or tuple longer than this limit, it will be truncated.

    Returns:
    -------
    None
        Displays the formatted HTML table in the Jupyter output cell.
    """
    display_dict = myDict.copy()  # Don't modify original

    for key, value in display_dict.items():
        if isinstance(value, (list, tuple)) and len(value) > val_lim:
            display_dict[key] = value[:val_lim] + ['...']

    html = "<table><tr><th>Key</th><th>Value</th></tr>"
    for k, v in display_dict.items():
        html += f"<tr><td>{k}</td><td>{v}</td></tr>"
    html += "</table>"

    display(HTML(html))

def getCatDataMapping(my_dict, keys=['features', 'targets']):
    """
    Extract specified parts of a nested dictionary by top-level keys.

    This function searches a nested dictionary for given top-level keys (e.g., 'features', 
    'confounders', 'others') and extracts their content. If the value under a key is a 
    dictionary (e.g., 'features'), the result includes all its subkeys and their values. 
    If the value is a list (e.g., 'confounders'), it is included directly.

    Parameters
    ----------
    my_dict : dict
        A nested dictionary structure containing categories like 'features', 'confounders', etc.
    
    keys : list of str, optional
        Top-level keys to extract from the dictionary. Default is ['features', 'targets'].
        Note: replace 'targets' with actual keys like 'confounders' or 'others'.

    Returns
    -------
    dict
        A flattened dictionary containing subkeys from selected categories. For nested dicts, 
        subkeys are preserved. For lists, the full list is included under its original key.

    Examples
    --------
    >>> getCatDataMapping(data_cats, keys=['features', 'confounders'])
    {
        'bh_neu': [('behavioral', 'CuedTask', 'all'), ...],
        'bh_spec': [('behavioral', 'GNG', 'spec'), ...],
        'confounders': ['sex', 'age', 'BMI']
    }
    """
    result = {}

    for main_key, value in my_dict.items():
        if main_key in keys:
            if isinstance(value, dict):  # For 'features'
                for subkey, tuples_list in value.items():
                    result[subkey] = tuples_list
            elif isinstance(value, list):  # For 'confounders', etc.
                result[main_key] = value

    return result


def find_missing_model_numbers(model_paths, start=0, end=3000):
    """
    Finds missing model numbers from the last '_model###' suffix of model names.

    Args:
        model_paths (list of Path or str): List of file paths or model name strings.
        start (int): Starting number to check (inclusive).
        end (int): Ending number to check (exclusive).

    Returns:
        list of int: Sorted list of missing model numbers.
    Usage:
        missing = find_missing_model_numbers(files, 1, 4814)
        print("Missing model numbers:", missing)
    """
    pattern = re.compile(r'_model(\d+)\b')  # match _model followed by digits
    found_nums = set()

    for path in model_paths:
        name = str(path)
        match = pattern.search(name)
        if match:
            found_nums.add(int(match.group(1)))

    expected_nums = set(range(start, end))
    missing_nums = sorted(expected_nums - found_nums)

    return missing_nums


def all_combinations(model_list):
    return [list(c) for r in range(1, len(model_list)+1) for c in combinations(model_list, r)]

####################
def find_problematic_pairs(df, min_overlap=2):
    """
    Finds column pairs with fewer than `min_overlap` non-NaN shared entries.
    
    Parameters:
    - df: DataFrame to check.
    - min_overlap: Minimum number of overlapping non-NaN entries required.

    Returns:
    - A list of (col1, col2, overlap_count) tuples that are problematic.
    
    Usage:
    problematic_pairs = find_problematic_pairs(curr_data)
    print(f"Found {len(problematic_pairs)} problematic pairs.")
    for col1, col2, count in problematic_pairs[:10]:  # preview first 10
        print(f"{col1} - {col2}: only {count} valid rows")
    """
    bad_pairs = []
    cols = df.columns
    for col1, col2 in combinations(cols, 2):
        valid = df[[col1, col2]].dropna()
        if len(valid) < min_overlap:
            bad_pairs.append((col1, col2, len(valid)))
    return bad_pairs
    
    
def get_safe_pca_grid_from_counts(
    total_samples,
    modality_feature_counts,
    candidate_comps=[5, 10, 15, 20],
    n_outer=3,
    n_inner=3,
    pca_max_comps=100
):
    """
    Compute a safe PCA component grid when feature counts per modality are known.

    Parameters:
    ----------
    total_samples : int
        Number of rows in the dataset (subjects).

    modality_feature_counts : dict[str or int, int]
        Dict mapping modality names (or IDs) to their feature counts.
        Example: {'blood': 20, 'fMRI': 300}

    candidate_comps : list[int]
        List of candidate PCA components to consider.

    n_outer : int
        Number of outer CV folds.

    n_inner : int
        Number of inner CV folds.

    pca_max_comps : int
        Absolute cap on PCA components.

    Returns:
    -------
    safe_comps : list[int]
        List of PCA component values that are safe for all folds/modalities.
    """

    if not modality_feature_counts:
        return []

    min_mod_feat_count = min(modality_feature_counts.values())

    # Estimate smallest training sample size during nested CV
    n_outer_train = int(total_samples * (n_outer - 1) / n_outer)
    n_inner_train = int(n_outer_train * (n_inner - 1) / n_inner)

    # Calculate the safe upper limit for n_components
    pca_max_valid = min(pca_max_comps, min_mod_feat_count, n_inner_train - 1)

    # Return only valid values from candidate list
    safe_comps = [c for c in candidate_comps if c <= pca_max_valid]
    return safe_comps
###################################


def load_model_list(excel_path):
    df = pd.read_excel(excel_path)
    df['model_num'] = df.index.map(lambda x: f"{x + 1:03d}" if x + 1 < 1000 else f"{x + 1:04d}")
    print(f"Loaded model list with {len(df)} entries from: {excel_path}")
    return df


def get_model_files(directory):
    files = list(Path(directory).glob("*_model*.pkl"))
    print(f"Found {len(files)} model files in: {directory}")
    return files


def get_file_id(file):
    name = file.name if hasattr(file, "name") else str(file)
    return name.rsplit("_", 1)[-1].split(".")[0].replace('model', '')


def map_classifier_labels(classifier):
    mapping = {'Dummy': 'Dummy', 'SV': 'SVM', 'ADA': 'ADABoost'}
    for key, val in mapping.items():
        if key in classifier:
            return val
    return 'Other'


def check_missing_models(curr_models, files):
    existing_ids = {get_file_id(f) for f in files if "permutation" not in f.name}
    expected_ids = set(curr_models['model_num'])
    missing_ids = expected_ids - existing_ids
    if missing_ids:
        print(f"ERROR: Missing {len(missing_ids)} model file(s): {sorted(missing_ids)}")
        #sys.exit("Halting execution due to missing model files.")
    else:
        print("All expected model files are present.")
    return list(missing_ids)



def _pick_match(entries, target, allow_files=False):
    """
    Pick the best match among entries (names) for target.
    Prefers exact (case-insensitive) match on stripped name, falls back to 'startswith'.
    """
    target_low = target.lower()
    exact = []
    starts = []
    for e in entries:
        stripped = _strip_prefix(e).lower()
        if stripped == target_low:
            exact.append(e)
        elif stripped.startswith(target_low):
            starts.append(e)
    if exact:
        return exact[0]
    if starts:
        return starts[0]
    return None

def resolve_path(subpath, basepath=None, createLastSubdir=True):
    """Resolve segments, allowing folders like '01 - Name' to match 'Name'."""
    base = Path(basepath) if basepath else Path(Path.cwd().anchor or '/') / 'NeuroBed_ML' / 'analysis'
    cur = base
    parts = [seg for seg in Path(subpath).parts if seg.strip('/\\')]

    for i, seg in enumerate(parts):
        p = cur / seg
        if p.exists():
            cur = p
        else:
            matches = sorted(cur.glob(f'* - {seg}'))
            if matches:
                cur = matches[0]
            elif createLastSubdir and i == len(parts) - 1:
                p.mkdir(exist_ok=True)
                cur = p
            else:
                raise FileNotFoundError(f"Missing: {seg} under {cur}")
    return str(cur)


def split_target_info(df):
    """
    Adds 'group', 'target_clean', and 'problem' columns to a DataFrame
    with a 'target' column.
    """
    groups = []
    targets = []
    problems = []

    for val in df['target']:
        if val.startswith("Sev_"):  # Regression-style naming
            parts = val.split("_", 2)
            group = parts[1]
            target_clean = parts[2] if len(parts) > 2 else ""
            problem = "regression"
        else:  # Classification task
            group = val.replace("vs", "+")
            target_clean = val
            problem = "classification"

        groups.append(group)
        targets.append(target_clean)
        problems.append(problem)

    df['group'] = groups
    df['target'] = targets
    df['problem'] = problems
    return df



# -*- coding: utf-8 -*-
"""
-------------------------------------------------------------------------------
                         NeuroBED_ML Visualization
  Univariate severity (by group) — violin+swarm + ANOVA/Tukey (per family)
-------------------------------------------------------------------------------
Author : Lenar
Created: 2025-09-18
-------------------------------------------------------------------------------

Description
-----------
- One panel per severity family; violins + swarm points per group.
- Prints two-way ANOVA (Group × Severity Index) across all families.
- Optional Tukey annotations inside panels when omnibus p < .05.

Inputs
------
- allData_precleaned_step2.2c_Final.pkl (wide data incl. *_severity columns)

Outputs
-------
- C_regr_univariate.png / C_regr_univariate.svg
-------------------------------------------------------------------------------
"""

# --------------------------- Imports ---------------------------
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import glob
from scipy.stats import f_oneway
from statsmodels.formula.api import ols
import statsmodels.api as sm
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from statannotations.Annotator import Annotator

# --------------------------- Paths -----------------------------
basedir = glob.glob('D:/NeuroBed_ML/analysis/* - models/')[0]
BASE = Path(basedir).parent  # -> D:/NeuroBed_ML/analysis

INPUT_PATH     = Path("allData_precleaned_step2.2c_Final.pkl")  # your file on cwd
ANNOTATE_TUKEY = True

# --------------------------- Style -----------------------------
try:
    plt.style.use(BASE / "05 - utils/LR_ST2.mplstyle")
    plt.rcParams["font.family"] = "Montserrat"
except Exception:
    pass

# --------------------------- Config ----------------------------
groupNames     = {'BED':1,'BN':2,'owHC':3,'nwHC':4}
groupNames_rev = {v:k for k,v in groupNames.items()}
group_order    = ['BED','BN','owHC','nwHC']

palette_base = {
    'BED':  "#E88C9C",
    'BN':   "#D35B6C",
    'owHC': "#FFE073",
    'nwHC': "#FFC94A",
}

severity_idx = {
    'Disease_unspecific': ['BDI'],
    'Weight_history':     ['nr_gains_plus5','nr_gains_plus6to10','nr_gains_plus11to20','nr_gains_plus21to30',
                           'nr_gains_plus31to40','nr_gains_plus40','n_weighings'],
    'Eating_unspecific':  ['DEBQ_restrained_eating','DEBQ_emotional_eating','DEBQ_external_eating','G_FCQ_state','G_FCQ_trait'],
    'Eating_specific':    ['EDEQ_total_score'],
    'Binge_specific':     ['n_binges'],
}

def lighten_color(hex_color, amount=0.55):
    hex_color = hex_color.lstrip('#')
    r = int(hex_color[0:2], 16) / 255.0
    g = int(hex_color[2:4], 16) / 255.0
    b = int(hex_color[4:6], 16) / 255.0
    r = r + (1.0 - r) * amount
    g = g + (1.0 - g) * amount
    b = b + (1.0 - b) * amount
    return (r, g, b)

# --------------------------- Load ------------------------------
df = pd.read_pickle(INPUT_PATH)
df["named_group"] = df["group"].map(groupNames_rev)

severity_features = df.filter(like="severity").columns.tolist()
df_long = (
    df.melt(id_vars=["named_group"], value_vars=severity_features,
            var_name="severity_index", value_name="value")
      .dropna()
)
if not df_long.empty:
    model = ols('value ~ C(named_group) * C(severity_index)', data=df_long).fit()
    anova_table = sm.stats.anova_lm(model, typ=2)
    print("\nTwo-way ANOVA (Group × Severity Index):\n", anova_table, "\n")
else:
    print("\n[WARN] No non-missing severity values found for the 2-way ANOVA overview.\n")

# --------------------------- Figure ----------------------------
n_panels = len(severity_idx)
fig, axes = plt.subplots(1, n_panels, figsize=(3*n_panels, 4), sharey=True)
if n_panels == 1:
    axes = np.array([axes])

for ax, (fam, cols) in zip(axes, severity_idx.items()):
    feat = f"{fam}_severity"
    if feat not in df.columns:
        ax.set_visible(False)
        continue

    df_plot = df.dropna(subset=[feat]).copy()

    panel_groups = [g for g in group_order if df_plot.loc[df_plot["named_group"] == g, feat].notna().any()]
    if len(panel_groups) < 1:
        ax.set_visible(False)
        continue

    violin_palette = {g: lighten_color(palette_base[g], amount=0.55) for g in panel_groups}
    edge_palette   = {g: palette_base[g] for g in panel_groups}
    swarm_palette  = {g: palette_base[g] for g in panel_groups}

    sns.violinplot(
        data=df_plot, x="named_group", y=feat, order=panel_groups,
        inner="box", linewidth=1.4, palette=violin_palette, ax=ax
    )

    bodies = [c for c in ax.collections if isinstance(c, mpl.collections.PolyCollection)]
    for body, g in zip(bodies[:len(panel_groups)], panel_groups):
        body.set_edgecolor(edge_palette[g]); body.set_linewidth(1.6)

    sns.swarmplot(
        data=df_plot, x="named_group", y=feat, order=panel_groups,
        hue="named_group", palette=swarm_palette, dodge=False, s=4.8, alpha=0.95,
        ax=ax, legend=False
    )

    grp_vals = [df_plot.loc[df_plot["named_group"] == g, feat].dropna().values for g in panel_groups]
    if sum(len(v) > 0 for v in grp_vals) >= 2:
        stat, p_a = f_oneway(*grp_vals); p_txt = f"ANOVA p={p_a:.3e}"
    else:
        p_a = np.nan; p_txt = "ANOVA p=n/a"

    pretty = fam.replace("_", "-").title()
    if 'weight' in pretty: pretty = 'Weight fluctuations'
    ax.set_title(f"{pretty}", fontsize=15)

    if ANNOTATE_TUKEY and len(panel_groups) >= 2 and np.isfinite(p_a) and p_a < 0.05:
        tukey = pairwise_tukeyhsd(endog=df_plot[feat], groups=df_plot["named_group"], alpha=0.05)
        res = pd.DataFrame(tukey._results_table.data[1:], columns=tukey._results_table.data[0])
        res = res[res["group1"].isin(panel_groups) & res["group2"].isin(panel_groups)]
        sig = res[res["p-adj"] <= 0.05]
        if not sig.empty:
            pairs = [(row["group1"], row["group2"]) for _, row in sig.iterrows()]
            pvals = [row["p-adj"] for _, row in sig.iterrows()]
            annot = Annotator(ax, pairs, data=df_plot, x="named_group", y=feat, order=panel_groups)
            annot.set_pvalues_and_annotate(pvalues=pvals)

    ax.set_xlabel(""); ax.set_xticklabels(panel_groups, rotation=0)
    if ax is axes[0]: ax.set_ylabel("Severity score", fontsize=14)
    else:             ax.set_ylabel("")
    ax.grid(False)

plt.tight_layout()
plt.savefig('C_regr_univariate.png', dpi=300, bbox_inches="tight")
plt.savefig('C_regr_univariate.svg', bbox_inches="tight")
print("Saved → C_regr_univariate.(png|svg)")

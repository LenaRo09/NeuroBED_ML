# -*- coding: utf-8 -*-
"""
Supplementary Methods: RSFC Top-10 Overlap & Per-Target Enrichment (Minimal)

Purpose
-------
Compute (a) Jaccard similarity of top-10 RSFC parcels across targets and
(b) per-target functional-system enrichment for the top-10 parcels.


Inputs (assumed columns, no validation):
- TOP10 PKL ............ columns: target, ROI, rank
- AAL3_groupings.csv ... columns: Region, Functional_Network

Outputs:
- jaccard_plain_cls.csv/.png, jaccard_weighted_cls.csv/.png, jaccard_groups_cls.csv/.png
- jaccard_plain_regr.csv/.png, jaccard_weighted_regr.csv/.png, jaccard_groups_regr.csv/.png
- group_enrichment_cls.csv, group_enrichment_regr.csv

Notes
-----
- “Regression” targets are identified by names starting with 'Sev'; otherwise “Classification”.
- Enrichment uses right-tail hypergeometric per target (BH FDR within target).
- Rank weighting (10..1) is used only for the weighted Jaccard (descriptive).
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import hypergeom

# -----------------------
# set Paths
# -----------------------
base_dir   = "D:/NeuroBed_ML/analysis"

AAL3_file  = 'AAL3v1.txt'                 # not used here, kept for completeness
config_file= 'model0_configs.xlsx'        # not used here, kept for completeness
modelname  = 'model0_RS'

model_dir  = Path(f"{base_dir}/04 - models/01 - {modelname}")
out_dir    = Path(f"{model_dir}/03 - results/jaccard_enrichment")
out_dir.mkdir(parents=True, exist_ok=True)

INPUT_PKL  = Path(f"{base_dir}/03 - data4ML/model0_RS_top10.pkl")
GROUP_CSV  = Path(f"{base_dir}/05 - utils/AAL3/AAL3_groupings.csv")

# -----------------------
# Load top-10 (assumed cols: target, ROI, rank)
# -----------------------
top10 = pd.read_pickle(INPUT_PKL)
top10['rank'] = top10.groupby('target').cumcount()

# Inverse-rank weights: 10 for rank=1 ... 1 for rank=10
top10["weight"] = (10 - pd.to_numeric(top10["rank"], errors="coerce")).clip(lower=1).fillna(1.0)


# seperate tests for classifications and regressions
def get_model_type(t: str) -> str:
    return "regression" if str(t).startswith("Sev") else "classification"

top10["model_type"] = top10["target"].map(get_model_type)

# -----------------------
# Load mapping (assumed cols: ROI, Functional_Network)
# -----------------------
map_df = pd.read_csv(GROUP_CSV)

# Keep only ROIs present in mapping; build universe + group sizes
top10 = top10[top10["ROI"].isin(map_df["Region"])].copy()
roi2group = dict(zip(map_df["Region"], map_df["Functional_Network"]))
top10["group"] = top10["ROI"].map(roi2group)

universe = map_df["Region"].unique().tolist()
N = len(universe)
group_sizes = map_df["Functional_Network"].value_counts()  # K per group over universe

# -----------------------
# Helpers
# -----------------------
def jaccard(A, B):
    A, B = set(A), set(B)
    return 0.0 if not (A or B) else len(A & B) / len(A | B)

def weighted_jaccard(dfA, dfB):
    wA = dict(zip(dfA["ROI"], dfA["weight"]))
    wB = dict(zip(dfB["ROI"], dfB["weight"]))
    keys = set(wA) | set(wB)
    num = sum(min(wA.get(k, 0.0), wB.get(k, 0.0)) for k in keys)
    den = sum(max(wA.get(k, 0.0), wB.get(k, 0.0)) for k in keys)
    return 0.0 if den == 0 else num / den

def heatmap(M, labels, title, out_png):
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(M, vmin=0, vmax=1, cmap="viridis")
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
    ax.set_title(title)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04); cb.set_label("similarity (0–1)")
    plt.tight_layout(); fig.savefig(out_png, dpi=150)

def bh_fdr(p):
    p = np.asarray(p, float); n = len(p)
    order = np.argsort(p); q = np.empty(n, float)
    ranks = np.arange(1, n + 1)
    q[order] = p[order] * n / ranks
    # enforce monotonicity from right-to-left
    for i in range(n - 2, -1, -1):
        q[order[i]] = min(q[order[i]], q[order[i + 1]])
    return np.clip(q, 0, 1)

def run_block(df_block: pd.DataFrame, tag: str):
    tgts = df_block["target"].unique().tolist()
    if len(tgts) == 0:
        print(f"[{tag}] No targets.")
        return

    # --- Jaccard similarities (plain, rank-weighted, and groups) ---
    T = len(tgts)
    J  = np.zeros((T, T))
    JW = np.zeros((T, T))
    JG = np.zeros((T, T))
    for i, ti in enumerate(tgts):
        Ai = df_block[df_block["target"] == ti]
        for j, tj in enumerate(tgts):
            Aj = df_block[df_block["target"] == tj]
            J[i, j]  = jaccard(Ai["ROI"], Aj["ROI"])
            JW[i, j] = weighted_jaccard(Ai[["ROI", "weight"]], Aj[["ROI", "weight"]])
            JG[i, j] = jaccard(Ai["group"].unique(), Aj["group"].unique())

    pd.DataFrame(J,  index=tgts, columns=tgts).to_csv(out_dir / f"jaccard_plain_{tag}.csv")
    pd.DataFrame(JW, index=tgts, columns=tgts).to_csv(out_dir / f"jaccard_weighted_{tag}.csv")
    pd.DataFrame(JG, index=tgts, columns=tgts).to_csv(out_dir / f"jaccard_groups_{tag}.csv")
    heatmap(J,  tgts, f"Jaccard (top-10) – {tag}", out_dir / f"jaccard_plain_{tag}.png")
    heatmap(JW, tgts, f"Weighted Jaccard – {tag}",  out_dir / f"jaccard_weighted_{tag}.png")
    heatmap(JG, tgts, f"Group Jaccard – {tag}",     out_dir / f"jaccard_groups_{tag}.png")

    # --- Per-target enrichment (right-tail hypergeometric) ---
    rows = []
    for t in tgts:
        sub = df_block[df_block["target"] == t]
        k = len(sub)  # sample size (should be 10)
        counts = sub["group"].value_counts()
        for g, x in counts.items():
            K = int(group_sizes.get(g, 0))  # group size in universe
            p = hypergeom.sf(int(x) - 1, N, K, k) if N > 0 else np.nan
            exp = k * (K / N) if N > 0 else np.nan
            enr = (x / k) / (K / N) if (k > 0 and N > 0 and K > 0) else np.nan
            rows.append(dict(target=t, group=g, x=int(x), k=k, K=K, N=N,
                             expected=exp, enrichment=enr, pval=p))
    enr = pd.DataFrame(rows)
    if not enr.empty:
        enr["qval"] = enr.groupby("target", group_keys=False)["pval"].apply(bh_fdr)
        enr = enr.sort_values(["target", "qval", "enrichment"], ascending=[True, True, False])
        enr.to_csv(out_dir / f"group_enrichment_{tag}.csv", index=False)
        print(f"[{tag}] Saved enrichment ->", out_dir / f"group_enrichment_{tag}.csv")

# -----------------------
# Run per model type 
# -----------------------
run_block(top10[top10["model_type"] == "classification"], "cls")
run_block(top10[top10["model_type"] == "regression"],     "regr")
print("Done. Outputs in:", out_dir)

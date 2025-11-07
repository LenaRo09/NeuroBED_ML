# -*- coding: utf-8 -*-
"""
-------------------------------------------------------------------------------
                            NeuroBED_ML Visualization
                        Jaccard Overlap among Top-10 ROIs
-------------------------------------------------------------------------------
Lower triangle: weighted Jaccard (counts)
Upper triangle: set Jaccard (group overlap)
-------------------------------------------------------------------------------
Author : Lenar
Created: 2025-09-18
-------------------------------------------------------------------------------
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from LR_Cmaps import get_continuous_cmap
import glob

# ---------- style ----------
basedir = glob.glob('D:/NeuroBed_ML/analysis/')[0]
plt.style.use(f"{basedir}/05 - utils/LR_ST2.mplstyle")
plt.rcParams['font.family'] = 'Montserrat'
print('Current font:', plt.rcParams['font.family'][0])

# ---------- paths (current working directory) ----------
indir   = glob.glob(f"{basedir}/* data4ML/")[0]
aal_file = glob.glob(f"{basedir}/* utils/AAL3/AAL3_groupings.csv")[0]



TOP10_PKL = glob.glob(f"{basedir}/*data4ML/model0_RS_top10.pkl")[0]
map_df   = pd.read_csv(aal_file)
OUT_WCSV  = Path("jaccard_weighted.csv")
OUT_GCSV  = Path("jaccard_group.csv")
OUT_PNG   = Path("jaccard_split.png")
OUT_SVG   = Path("jaccard_split.svg")

# width of empty band (in matrix cells) around the diagonal
GAP = 2  # try 1–2

# ---------- load ----------
df = pd.read_pickle(TOP10_PKL)
if "target" in df.columns:
    target_col = "target"
elif "comparison" in df.columns:
    target_col = "comparison"
else:
    raise ValueError("Could not find 'target' or 'comparison' in top10 pkl.")

df["ROI"] = df["ROI"].astype(str)


# pick the mapping columns automatically
roi_values = set(df["ROI"].unique())
def pick_roi_col(mapping):
    best, best_hits = None, -1
    for c in mapping.columns:
        vals = set(mapping[c].astype(str))
        hits = len(vals & roi_values)
        if hits > best_hits:
            best, best_hits = c, hits
    return best

roi_col = pick_roi_col(map_df)

# try to find a reasonable "group" column
preferred = ["Functional_Network","Network","RegionGroup","Group","System","Region","RSN",
             "functional_network","network","region_group","group","system","region","rsn"]
group_col = None
for nm in preferred:
    if nm in map_df.columns and nm != roi_col:
        group_col = nm
        break
if group_col is None:
    # fallback: any non-ROI column with moderate cardinality
    candidates = [c for c in map_df.columns if c != roi_col]
    if not candidates:
        raise ValueError("No candidate group column found in mapping.")
    # pick the one with the most distinct but not huge categories
    group_col = max(candidates, key=lambda c: (0 < map_df[c].nunique() <= 100))

mapping = map_df[[roi_col, group_col]].copy()
mapping.columns = ["roi", "group"]
mapping["roi"] = mapping["roi"].astype(str)

# attach group to each ROI
df = df.merge(mapping, left_on="ROI", right_on="roi", how="left")
df["group"] = df["group"].fillna("Other/NA")

# keep only proper pairwise targets (those that contain 'vs')
df = df[df[target_col].astype(str).str.contains('vs')].copy()

targets = sorted(df[target_col].unique())
groups  = sorted(df["group"].unique())

# ---------- per-target group counts ----------
# If your PKL already contains only the top-10 per target, the simple count is fine.
cnt = (df.groupby([target_col, "group"]).size()
         .unstack(fill_value=0)
         .reindex(index=targets, columns=groups, fill_value=0))

# ---------- jaccards ----------
def weighted_jaccard(a: np.ndarray, b: np.ndarray) -> float:
    num = np.minimum(a, b).sum()
    den = np.maximum(a, b).sum()
    return (num / den) if den > 0 else np.nan

def set_jaccard(a: np.ndarray, b: np.ndarray) -> float:
    pa, pb = (a > 0).astype(int), (b > 0).astype(int)
    inter = (pa & pb).sum()
    union = (pa | pb).sum()
    return (inter / union) if union > 0 else np.nan

n  = len(targets)

JW = pd.DataFrame(np.nan, index=targets, columns=targets)  # weighted
JG = pd.DataFrame(np.nan, index=targets, columns=targets)  # set-level

X = cnt.to_numpy(dtype=float)
for i in range(n):
    for j in range(n):
        if i == j:
            JW.iat[i, j] = 1.0
            JG.iat[i, j] = 1.0
        else:
            JW.iat[i, j] = weighted_jaccard(X[i], X[j])
            JG.iat[i, j] = set_jaccard(X[i], X[j])

JW.to_csv(OUT_WCSV)
JG.to_csv(OUT_GCSV)
print(f"saved → {OUT_WCSV}\nsaved → {OUT_GCSV}")

# ---------- plotting (lower = JW, upper = JG) ----------
JW_mat = JW.to_numpy()
JG_mat = JG.to_numpy()

# --- after n = len(targets) ---

# Use a single-cell gap for small matrices, wider for larger ones
GAP = 1 if n <= 5 else 2   # was 2

I, J = np.indices((n, n))
lower_mask = (I - J) >= GAP      # strictly below diagonal if GAP=1
upper_mask = (J - I) >= GAP      # strictly above diagonal if GAP=1
band_mask  = (np.abs(I - J) < GAP)

lower = np.where(lower_mask, JW_mat, np.nan)
upper = np.where(upper_mask, JG_mat, np.nan)


# Masks with a diagonal "gap"
I, J = np.indices((n, n))
lower_mask = (I >= J + GAP)       # strict lower with gap
upper_mask = (J >= I + GAP)       # strict upper with gap
band_mask  = (np.abs(I - J) < GAP)  # the gap band itself

lower = np.where(lower_mask, JW_mat, np.nan)
upper = np.where(upper_mask, JG_mat, np.nan)

fig, ax = plt.subplots(figsize=(1.1*n + 2, 1.1*n + 1))

# draw a light band to make the separation obvious
for i in range(n):
    for j in range(n):
        if band_mask[i, j]:
            ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1,
                                       facecolor="#f7f7f7", edgecolor="white",
                                       lw=0.6, zorder=3))


cmap1 = get_continuous_cmap(['#57c5f2','#BFEFF4','#F1C2C5','#DD6D82'])
cmap2 = get_continuous_cmap(['#DAD5FA','#b3a9f5','#F1C2C5','#DD6D82'])

# lower triangle: weighted jaccard (Blues)
im1 = ax.imshow(lower, vmin=0, vmax=1, cmap=cmap1, zorder=1)
# upper triangle: group jaccard (Oranges) on top
im2 = ax.imshow(upper, vmin=0, vmax=1, cmap=cmap2, zorder=2)

# ticks/labels
ax.set_xticks(range(n)); ax.set_yticks(range(n))
ax.set_xticklabels(['BN vs\n HC','BED vs\n HC','BN vs\n BED','   Patients vs\n controls'], rotation=0, ha="right")
ax.set_yticklabels(['BN vs\n HC','BED vs\n HC','BN vs\n BED','   Patients vs\n controls'])
ax.set_xlim(-0.5, n - 1 + 0.5); ax.set_ylim(n - 1 + 0.5, -0.5)

# grid lines
for k in range(n + 1):
    ax.axhline(k - 0.5, color="k", lw=0.6, zorder=4)
    ax.axvline(k - 0.5, color="k", lw=0.6, zorder=4)

# shorten / nudge spines so the frame doesn't visually connect the halves
#ax.spines.set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["bottom"].set_visible(False)
ax.spines["left"].set_visible(False)

#ax.spines["left"].set_linewidth(0.8)
#ax.spines["bottom"].set_linewidth(0.8)
#ax.spines["left"].set_position(("outward", 6))
#ax.spines["bottom"].set_position(("outward", 6))
#ax.spines["left"].set_bounds(0, n - 1)
#ax.spines["bottom"].set_bounds(0, n - 1)

# separate colorbars for the two halves
cax1 = fig.add_axes([0.92, 0.55, 0.02, 0.35])  # right, top
cax2 = fig.add_axes([0.92, 0.10, 0.02, 0.35])  # right, bottom
cb1 = fig.colorbar(im1, cax=cax1); cb1.set_label("Weighted Jaccard (counts)")
cb2 = fig.colorbar(im2, cax=cax2); cb2.set_label("Group Jaccard (sets)")

#ax.set_title("Overlap of functional systems among top ROIs\nLower: weighted Jaccard, Upper: set Jaccard", pad=14)

plt.tight_layout(rect=[0, 0, 0.90, 1])  # leave room for colorbars
#fig.savefig(OUT_PNG, dpi=150)
#fig.savefig(OUT_SVG)
plt.show()
print(f"saved → {OUT_PNG}\nsaved → {OUT_SVG}")

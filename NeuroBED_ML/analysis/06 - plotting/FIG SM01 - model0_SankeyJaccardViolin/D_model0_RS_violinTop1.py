# -*- coding: utf-8 -*-
"""
Plot TEST balanced accuracy for the TOP model of each classification target.

Assumptions:
- This script sits in the same folder as: model0_RS_top10_BA_PCA_SVM.pkl
- Model pickles live in: ../output/result_files_BA_PCA_SVM/
- Model files are named: model0_RS_classification_modelNNN.pkl
- Each pickle has:
    obj['summary'] with 'target', 'model_id'
    obj['scores']  as a DataFrame with column 'test_balanced_accuracy'
"""

from pathlib import Path
import pickle,glob,random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ---------------- paths ----------------
BASE = Path("E:/NeuroBed_ML/analysis")
MODEL0_DIR = Path(glob.glob(f"{BASE}/*models/*model0*")[0])

HERE = Path(__file__).parent
TOP10_PATH = HERE / "model0_RS_top10_BA_PCA_SVM.pkl"

MODELS_DIR = Path(glob.glob(f"{MODEL0_DIR}/*output/*result_files_noHPT*")[0])

OUT_CSV = HERE / "bacc_top_models.csv"
OUT_PNG = HERE / "bacc_top_models3.png"
OUT_SVG = HERE / "bacc_top_models3.svg"


plt.style.use(str(BASE) + '/05 - utils/LR_ST2.mplstyle')
fonts = ['Poppins','Montserrat','Manrope','Figtree','Helvetica','Roboto','Quicksand','Arial']
plt.rcParams['font.family'] = 'Montserrat'  #random.choice(fonts)
print('Current font:', plt.rcParams['font.family'][0])


print("Top10 file:", TOP10_PATH)
print("Models dir:", MODELS_DIR)

# ---------------- load top-10 & pick best per target ----------------
top = pd.read_pickle(TOP10_PATH)
# Expect columns like: 'target', 'model_id', maybe 'rank' or a score column
top_cols = {c.lower(): c for c in top.columns}
tgt_col = top_cols.get("target", "target")
id_col  = top_cols.get("model_id", "model_id")

if "rank" in top_cols:
    # pick rank==1 per target (or first after sorting by rank)
    rank_col = top_cols["rank"]
    top_best = (top.sort_values([tgt_col, rank_col])
                   .groupby(tgt_col, as_index=False)
                   .first())[[tgt_col, id_col]]
else:
    # just take the first row per target
    top_best = top.drop_duplicates(subset=[tgt_col], keep="first")[[tgt_col, id_col]]

top_best = top_best.rename(columns={tgt_col: "target", id_col: "model_id"})
top_best["model_id"] = pd.to_numeric(top_best["model_id"], errors="coerce").astype("Int64")
top_best = top_best.dropna(subset=["model_id"]).astype({"model_id": int})
print("\nSelected top models:")
print(top_best.to_string(index=False))

# Optional: restrict to the four main classification targets if you want a fixed order
target_order = ["BNvsCON_BN", "BEDvsCON_BED", "BEDvsBN", "PATvsCON"]
top_best = top_best[top_best["target"].isin(target_order)]
if top_best.empty:
    raise SystemExit("No matching targets found among the four main ones.")

# ---------------- collect bACC per fold for each selected model ----------------
rows = []
for _, r in top_best.iterrows():
    target = r["target"]
    mid    = r["model_id"]
    pkl = MODELS_DIR / f"model0_RS_classification_model{mid:03}.pkl"
    if not pkl.exists():
        print(f"[WARN] Missing model file: {pkl}")
        continue
    try:
        with open(pkl, "rb") as f:
            obj = pickle.load(f)
    except Exception as e:
        print(f"[WARN] Unpickle failed for {pkl.name}: {e}")
        continue

    scores = obj.get("scores", None)
    if not isinstance(scores, pd.DataFrame) or "test_balanced_accuracy" not in scores.columns:
        print(f"[WARN] No 'test_balanced_accuracy' in {pkl.name}; skipping")
        continue

    vals = pd.to_numeric(scores["test_balanced_accuracy"], errors="coerce").dropna().tolist()
    for i, v in enumerate(vals):
        rows.append({"target": target, "model_id": mid, "fold": i, "test_bacc": float(v)})

if not rows:
    raise SystemExit("No balanced-accuracy values extracted from the selected models.")

df = pd.DataFrame(rows)
df.to_csv(OUT_CSV, index=False)
print(f"\nSaved data → {OUT_CSV}")

# ---------------- violin + scatter plot ----------------
present = [t for t in target_order if t in df["target"].unique()]
if not present:
    raise SystemExit("No targets to plot.")

# collect data per target (list of arrays)
data = [df.loc[df["target"] == t, "test_bacc"].dropna().values for t in present]
positions = np.arange(len(present))

# summary stats
summary = (df[df["target"].isin(present)]
             .groupby("target")["test_bacc"]
             .agg(["count", "mean", "std"])
             .assign(sem=lambda d: d["std"] / np.sqrt(d["count"].clip(lower=1))))
means = [summary.loc[t, "mean"] for t in present]
sems  = [summary.loc[t, "sem"]  for t in present]



    
fig, ax = plt.subplots(figsize=(4.5, 4.5))

# violins (skip categories with <2 points, matplotlib can't KDE a single point well)
valid_pos  = [i for i, y in enumerate(data) if len(y) >= 2]
valid_data = [data[i] for i in valid_pos]
if valid_data:
    v = ax.violinplot(valid_data,
                      positions=valid_pos,
                      widths=0.6,
                      showmeans=False, showextrema=False, showmedians=False)
    for pc in v['bodies']:
        pc.set_facecolor('#BFEFF4')   # soft blue
        pc.set_edgecolor("#57c5f2")
        pc.set_alpha(0.5)
        pc.set_linewidth(2)

# scatter points (all categories)
rng = np.random.default_rng(42)
for i, y in enumerate(data):
    if len(y) == 0:
        continue
    x = rng.normal(loc=i, scale=0.06, size=len(y))
    ax.plot(x, y, "o", ms=5, alpha=0.70, color="#b3a9f5")
# mean ± SEM markers
ax.errorbar(positions, means, yerr=sems, fmt="s",
            color="black", ms=7, capsize=3, lw=1.2, zorder=5)

ax.text(-0.25,0.8,'Thal',rotation=0,color='#DD6D82',fontsize=12)
ax.text(0.6,0.83,'Vermis',rotation=0,color='#DD6D82',fontsize=12)
ax.text(1.4,0.79,'Precentral',rotation=0,color='#DD6D82',fontsize=12)
ax.text(2.7,0.82,'HPC',rotation=0,color='#DD6D82',fontsize=12)

for axis in ['bottom','left']:
  ax.spines[axis].set_linewidth(1.1)
# chance line
ax.axhline(0.5, ls="dashed", color="#DD6D82", lw=1.5)

ax.set_xticks(positions)

#ax.set_xticklabels(present, rotation=0)
ax.set_ylabel("Test balanced accuracy",fontsize=15)
ax.tick_params(axis=u'both', which=u'both',length=0,labelsize=15)
ax.set_xticklabels(['BN vs\n nwHC','BED vs\n ovHC','BN vs\n BED','   Patients vs\n controls'],fontsize=13)

#ax.set_xticklabels(present, rotation=0))
ax.set_ylim(0.3, 1.0)
#ax.set_title("Top model per target: test balanced accuracy (violin + scatter)")
plt.tight_layout()
plt.savefig(OUT_PNG, dpi=300)
plt.savefig(OUT_SVG)
plt.show()
print(f"Saved plot → {OUT_PNG}\nSaved plot → {OUT_SVG}")

# BN vs. BED: Thalamus
# BED: Vermis
#BN : Precentral
# Hippocampus

# -*- coding: utf-8 -*-
"""
-------------------------------------------------------------------------------
                             NeuroBED_ML Visualization
                         Sankey Plot of Top-10 ROIs by Group
-------------------------------------------------------------------------------
Author : Lenar
Created: 2025-09-18
-------------------------------------------------------------------------------
"""

import pandas as pd, numpy as np, matplotlib.pyplot as plt
from matplotlib.path import Path
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.lines import Line2D
from pathlib import Path as SysPath
import random, glob

# ---------- paths ----------
basedir = glob.glob('D:/NeuroBed_ML/analysis')[0]

INPUT_PKL = glob.glob(f"{basedir}/*data4ML/model0_RS_top10.pkl")[0]
GROUP_CSV = glob.glob(f"{basedir}/* utils/AAL3/AAL3_groupings.csv")[0]
OUT_IMG   = "./nested_sankey_grouped_controls_split"  # save to current working directory


# === Plotting style ===
plt.style.use(f'{basedir}/05 - utils/LR_ST2.mplstyle')
fonts = ['Poppins', 'Montserrat', 'Manrope', 'Figtree', 'Helvetica', 'Roboto', 'Quicksand', 'Arial']
plt.rcParams['font.family'] = fonts[random.randint(0, len(fonts) - 1)]
print('current font: ', plt.rcParams['font.family'][0])


# ---------- options ----------
MAX_ROIS              = 24         # cap ROI nodes for readability
EQUALIZE_LEFT         = True       # make Patients & Controls same height on the left
LEFT_CONTROLS_FIRST   = True       # visual order on the left column

# ---------- load data ----------
df0     = pd.read_pickle(INPUT_PKL)
map_df  = pd.read_csv(GROUP_CSV)

roi_values = set(df0["ROI"].astype(str).unique())

def pick_roi_col(mapping, candidates=None):
    if candidates is None:
        candidates = list(mapping.columns)
    best = None; best_hits = -1
    for c in candidates:
        vals = set(mapping[c].astype(str))
        hits = len(vals & roi_values)
        if hits > best_hits:
            best = c; best_hits = hits
    return best, best_hits

roi_col, _ = pick_roi_col(map_df)

preferred_group_names = ["Functional_Network","Network","RegionGroup","Group","System","Region","RSN",
                         "functional_network","network","region_group","group","system","region","rsn"]
group_col = None
for name in preferred_group_names:
    if name in map_df.columns and name != roi_col:
        group_col = name
        break
if group_col is None:
    for c in map_df.columns:
        if c == roi_col:
            continue
        nun = map_df[c].nunique()
        if 2 <= nun <= 50:
            group_col = c
            break
if group_col is None:
    group_col = roi_col

map_use = map_df[[roi_col, group_col]].copy()
map_use.columns = ["roi", "group"]

# ---------- keep the three comparisons; top-10 weighting by inverse rank ----------
keep_targets = ["BNvsCON_BN", "BEDvsCON_BED", "BEDvsBN"]
df = df0[df0["target"].isin(keep_targets)].copy()
df = df[["target","ROI"]].rename(columns={"target":"comparison","ROI":"roi"})
df["rank"] = df.groupby("comparison").cumcount() + 1
df["w"] = (11 - df["rank"]).astype(float)      # rank 1 -> 10, rank 10 -> 1

# ---------- subgroup definitions ----------
COMPARISON_GROUPS = {
    "BNvsCON_BN":   ["BN", "Control_Normal"],
    "BEDvsCON_BED": ["BED", "Control_Overweight"],
    "BEDvsBN":      ["BED", "BN"],
}
# comparison type (### NEW)
COMP_TYPE = {
    "BNvsCON_BN": "control",
    "BEDvsCON_BED": "control",
    "BEDvsBN": "disease",
}

# Force correct weight mapping irrespective of comparison names
SUBGROUP_WEIGHT = {
    "BN": "Normal",
    "BED": "Overweight",
    "Control_Normal": "Normal",
    "Control_Overweight": "Overweight",
}
SUBGROUP_DISEASE = {
    "BN": "Patients",
    "BED": "Patients",
    "Control_Normal": "Controls",
    "Control_Overweight": "Controls",
}

# ---------- build flows (carry comparison type) ----------
rows = []
for _, r in df.iterrows():
    comp, roi, w = r["comparison"], r["roi"], r["w"]
    subs = COMPARISON_GROUPS.get(comp, [])
    if not subs: 
        continue
    share = w / len(subs)
    ctype = COMP_TYPE.get(comp, "control")  # "control" or "disease"
    for sg in subs:
        rows.append({
            "disease": SUBGROUP_DISEASE[sg],        # Patients | Controls
            "weight_status": SUBGROUP_WEIGHT[sg],   # Normal | Overweight
            "subgroup": sg,                         # BN | BED | Control_*
            "roi": roi,
            "w": share,
            "comparison": comp,
            "ctype": ctype                          # ### NEW
        })

flows = pd.DataFrame(rows).merge(map_use, on="roi", how="left")
flows["group"] = flows["group"].fillna("Other/NA")

# Sanity: BN -> Normal, BED -> Overweight
assert flows.loc[flows["subgroup"]=="BN",  "weight_status"].eq("Normal").all(), "BN must be Normal"
assert flows.loc[flows["subgroup"]=="BED", "weight_status"].eq("Overweight").all(), "BED must be Overweight"

# ---------- node orders ----------
disease_order_visual = ["Controls", "Patients"] if LEFT_CONTROLS_FIRST else ["Patients", "Controls"]
disease_order_alloc  = ["Patients", "Controls"]    # keep this to reduce D2W crossings
weight_order         = ["Normal","Overweight"]     # BN first then BED

# ---------- ROI ordering (by group, then overall weight) ----------
roi_weights = flows.groupby("roi")["w"].sum()
roi_groups  = flows.drop_duplicates("roi").set_index("roi")["group"]
group_order = sorted(flows["group"].unique(), key=lambda g: (g=="Other/NA", str(g).lower()))
roi_order = []
for g in group_order:
    rois_in_g = [r for r in roi_weights.index if roi_groups.get(r, "Other/NA")==g]
    rois_in_g = sorted(rois_in_g, key=lambda r: -roi_weights[r])
    roi_order.extend(rois_in_g)

if len(roi_order) > MAX_ROIS:
    kept = []
    totalw = roi_weights[roi_order].sum()
    for g in group_order:
        rois_in_g = [r for r in roi_order if roi_groups.get(r,"Other/NA")==g]
        if not rois_in_g:
            continue
        gw = roi_weights[rois_in_g].sum()
        slots = max(1, int(round(MAX_ROIS * (gw/totalw)))) if totalw>0 else 1
        kept.extend(rois_in_g[:slots])
    roi_order = kept[:MAX_ROIS]

flows = flows[flows["roi"].isin(roi_order)].copy()

# ---------- aggregate for Sankey steps (### CHANGED: keep ctype) ----------
F2W = flows.groupby(["disease","weight_status","subgroup","ctype"])["w"].sum().reset_index()
W2R = flows.groupby(["weight_status","roi","subgroup","ctype"])["w"].sum().reset_index()

# ---------- priorities to reduce crossings ----------
PRIO_SRC = {"BN": 0, "BED": 1, "Control_Normal": 3, "Control_Overweight": 2}
def prio_dst(weight_status, subgroup):
    if weight_status == "Normal":
        return 0 if subgroup == "BN" else (1 if subgroup == "Control_Normal" else 99)
    if weight_status == "Overweight":
        return 0 if subgroup == "BED" else (1 if subgroup == "Control_Overweight" else 99)
    return 99
F2W["prio"] = F2W["subgroup"].map(PRIO_SRC).fillna(99)
W2R["prio"] = W2R.apply(lambda r: prio_dst(r["weight_status"], r["subgroup"]), axis=1)

# ---------- node heights ----------
nodeh_d = F2W.groupby("disease")["w"].sum().reindex(disease_order_visual).fillna(0.0)
if EQUALIZE_LEFT and nodeh_d.sum() > 0:
    nodeh_d[:] = nodeh_d.sum()/2.0
nodeh_w = F2W.groupby("weight_status")["w"].sum().reindex(weight_order).fillna(0.0)
nodeh_r = W2R.groupby("roi")["w"].sum().reindex(roi_order).fillna(0.0)

# ---------- layouts ----------
def layout_nodes(heights, ypad=0.02):
    total = heights.sum()
    fracs = heights/total if total>0 else heights*0.0
    n = len(fracs)
    usable = max(1e-9, 1 - ypad*(n+1))
    spans = fracs * usable
    boxes = {}
    y_top = 1 - ypad
    for name, span in spans.items():
        y0 = y_top - span
        boxes[name] = (y0, y_top)
        y_top = y0 - ypad
    return boxes

def layout_nodes_grouped(heights, order, groups_map, group_gap=0.035, ypad=0.006):
    total = heights.sum()
    fracs = heights/total if total>0 else heights*0.0
    prev=None; transitions=0
    for o in order:
        g = groups_map.get(o,"Other/NA")
        if prev is None: prev=g
        elif g!=prev: transitions+=1; prev=g
    usable = max(1e-9, 1 - ypad*(len(order)+1) - group_gap*transitions)
    boxes = {}
    y_top = 1 - ypad
    prev_group=None
    for name in order:
        g = groups_map.get(name,"Other/NA")
        if prev_group is not None and g!=prev_group:
            y_top -= group_gap
        span = fracs.get(name, 0.0) * usable
        y0 = y_top - span
        boxes[name] = (y0, y_top)
        y_top = y0 - ypad
        prev_group = g
    return boxes

boxes_d = layout_nodes(nodeh_d, ypad=0.02)
boxes_w = layout_nodes(nodeh_w, ypad=0.02)
roi_group_map = {r: roi_groups.get(r,"Other/NA") for r in nodeh_r.index}
boxes_r = layout_nodes_grouped(nodeh_r, list(nodeh_r.index), roi_group_map, group_gap=0.035, ypad=0.006)

# ---------- segment allocation (carry ctype through) ----------
def alloc_segments(flow_df, src_col, dst_col, boxes_src, boxes_dst, extra_cols, src_order=None):
    segs = []
    cur_src = {k: boxes_src[k][1] for k in boxes_src}
    cur_dst = {k: boxes_dst[k][1] for k in boxes_dst}

    if src_order is None:
        src_keys = [k for k in boxes_src.keys()]
    else:
        src_keys = [k for k in src_order if k in boxes_src]

    for src in src_keys:
        g = flow_df[flow_df[src_col] == src]
        if g.empty or src not in boxes_src:
            continue
        src_h = boxes_src[src][1] - boxes_src[src][0]
        total_w = g["w"].sum()
        if total_w <= 0 or src_h <= 0:
            continue

        g_sorted = g.sort_values(["prio","w"], ascending=[True, False])

        for _, row in g_sorted.iterrows():
            dst = row[dst_col]; w = row["w"]
            frac = w / total_w
            h = frac * src_h
            y1_top = cur_src[src]; y1_bot = y1_top - h; cur_src[src] = y1_bot

            if dst not in boxes_dst:
                continue
            dst_h = boxes_dst[dst][1] - boxes_dst[dst][0]
            total_in_dst = flow_df[flow_df[dst_col]==dst]["w"].sum()
            frac_dst = w / total_in_dst if total_in_dst > 0 else 0.0
            h2 = frac_dst * dst_h
            y2_top = cur_dst[dst]; y2_bot = y2_top - h2; cur_dst[dst] = y2_bot

            seg = dict(src=src, dst=dst, y1_bot=y1_bot, y1_top=y1_top, y2_bot=y2_bot, y2_top=y2_top)
            for col in extra_cols:
                seg[col] = row[col]
            segs.append(seg)
    return segs

segs_D2W = alloc_segments(F2W, "disease", "weight_status",
                          boxes_d, boxes_w, extra_cols=["subgroup","ctype"],
                          src_order=disease_order_alloc)

segs_W2R = alloc_segments(W2R, "weight_status", "roi",
                          boxes_w, boxes_r, extra_cols=["subgroup","ctype"],
                          src_order=weight_order)

# ---------- colors ----------

##### BEST #####
# Left column: ONLY TWO base hues (Patients vs Controls)
LEFT_BASE = {
    "Patients": "#b3a9f5",   # purple
    "Controls": "#57c5f2",   # green
}
# From middle onward: disease × weight (four shades)#DAD5FA
MID_SHADES = {
    "Patients": {"Normal": "#DAD5FA", "Overweight": "#b3a9f5"},   # light/dark purple
    "Controls": {"Normal": "#BFEFF4", "Overweight": "#57c5f2"},   # light/dark green
}

def color_left(disease):          # two colors only
    return LEFT_BASE[disease]
def color_mid(disease, weight):   # four shades
    return MID_SHADES[disease][weight]

# --- ctype styles (### NEW)
CTYPE_STYLE = {
    "control": dict(hatch=None,  edgecolor="none",  lw=0.0, alpha=0.75),
    "disease": dict(hatch="///", edgecolor="#333",  lw=0.3, alpha=0.60),
}

# ---------- drawing helpers ----------
def draw_ribbon(ax, x0, x1, y1_bot, y1_top, y2_bot, y2_top, color,
                alpha=0.65, hatch=None, edgecolor="none", lw=0.0):
    dx = (x1-x0)*0.5
    verts = [(x0,y1_top),(x0+dx,y1_top),(x1-dx,y2_top),(x1,y2_top),
             (x1,y2_bot),(x1-dx,y2_bot),(x0+dx,y1_bot),(x0,y1_bot),(x0,y1_top)]
    codes = [Path.MOVETO,Path.CURVE4,Path.CURVE4,Path.CURVE4,
             Path.LINETO,Path.CURVE4,Path.CURVE4,Path.CURVE4,Path.CLOSEPOLY]
    patch = PathPatch(Path(verts,codes), facecolor=color, edgecolor=edgecolor, linewidth=lw,
                      alpha=alpha)
    if hatch:
        patch.set_hatch(hatch)
    ax.add_patch(patch)

def draw_nodes(ax, boxes, x, width=0.02, side="left", fs=11, label_map=None,
               face_map=None, face_alpha=0.12, fw="bold"):
    for name,(y0,y1) in boxes.items():
        fc = face_map.get(name) if face_map else None
        ax.add_patch(Rectangle(
            (x-width/2, y0), width, y1-y0,
            facecolor=(fc if fc else "none"),
            edgecolor="black", linewidth=1, alpha=(face_alpha if fc else 1.0)
        ))
        label = label_map.get(name, name) if label_map else name
        if side=="left":
            ax.text(x-width/2-0.01, (y0+y1)/2, label, ha="right", va="center",rotation = 90,fontsize=fs, fontweight='bold')
        elif side=="right":
            ax.text(x+width/2+0.01, (y0+y1)/2, label, ha="left", va="center", fontsize=fs, fontweight='normal')
        else:
            ax.text(x, y1-0.3, label, ha="center", va="bottom", fontsize=fs, rotation = 90,fontweight='bold')

# --- group-span helpers for right column bands/labels (unchanged) ---
def group_spans_from_boxes(boxes, group_map):
    spans = {}
    for roi, (y0, y1) in boxes.items():
        g = group_map.get(roi, "Other/NA")
        if g not in spans:
            spans[g] = [y0, y1]
        else:
            spans[g][0] = min(spans[g][0], y0)
            spans[g][1] = min(spans[g][1], y1)#+0.035
    return {g: (y0, y1) for g, (y0, y1) in spans.items() if y1 > y0}

PALETTE_SOFT = ["#e8e8f3", "#f2e8e8", "#e8f3e8", "#f3f0e8", "#e8f0f3", "#f3e8f0"]
GROUP_COLORS = {g: PALETTE_SOFT[i % len(PALETTE_SOFT)] for i, g in enumerate(group_order)}

def draw_group_bands_and_labels(ax, spans, x, band_width=0.06, label_offset=0.04, fs=11):
    for g, (y0, y1) in spans.items():
        ax.add_patch(Rectangle(
            (x - band_width/2, y0), band_width, y1 - y0,
            facecolor=GROUP_COLORS.get(g, "#f0f0f0"), edgecolor="none", alpha=0.14
        ))
        ax.text(x + label_offset, (y0 + y1) / 2, g,
                rotation=0, ha="left", va="center", fontsize=fs, fontweight="normal")

# ---------- draw figure ----------
fig = plt.figure(figsize=(15,9))
ax = plt.gca()
ax.set_xlim(0,1); ax.set_ylim(0,1); ax.axis("off")

# column positions (left & middle closer)
x_d, x_w, x_r = 0.13, 0.32, 0.6
NODE_W = 0.02

# ribbons: Left → Middle (color by disease; style by ctype)
for s in segs_D2W:
    disease = s["src"]                      # "Patients" or "Controls"
    csty    = CTYPE_STYLE.get(s["ctype"], CTYPE_STYLE["control"])
    draw_ribbon(ax, x_d, x_w, s["y1_bot"], s["y1_top"], s["y2_bot"], s["y2_top"],
                color=color_left(disease), **csty)

# ribbons: Middle → Right (color by disease×weight; style by ctype)
for s in segs_W2R:
    disease = SUBGROUP_DISEASE[s["subgroup"]]   # infer disease from subgroup
    weight  = s["src"]                          # "Normal" | "Overweight"
    csty    = CTYPE_STYLE.get(s["ctype"], CTYPE_STYLE["control"])
    draw_ribbon(ax, x_w, x_r, s["y1_bot"], s["y1_top"], s["y2_bot"], s["y2_top"],
                color=color_mid(disease, weight), **csty)

# nodes & labels
label_map_left = {"Patients":"Patients", "Controls":"Controls"}
left_face = {"Patients": LEFT_BASE["Patients"], "Controls": LEFT_BASE["Controls"]}
draw_nodes(ax, boxes_d, x_d, width=NODE_W, side="left",  fs=15,
           label_map=label_map_left, face_map=left_face, face_alpha=0.10)
draw_nodes(ax, boxes_w, x_w, width=NODE_W, side="center", fs=16)  # middle labels bigger

# Right column: hide individual ROI labels; draw group bands/labels
roi_labels_right = {r: "" for r in boxes_r}
draw_nodes(ax, boxes_r, x_r, width=NODE_W, side="right", fs=8, label_map=roi_labels_right)
group_spans = group_spans_from_boxes(boxes_r, roi_group_map)
draw_group_bands_and_labels(ax, group_spans, x_r, band_width=0.04, label_offset=0.04, fs=14)

# ---------- ROI-level markers showing where each ROI appears (### NEW) ----------
# sets of ROIs that have contributions of each type
roi_has_control = set(flows.loc[flows["ctype"]=="control","roi"].unique())
roi_has_disease = set(flows.loc[flows["ctype"]=="disease","roi"].unique())

# marker positions (two tiny squares to the right of each ROI node)
x_ctrl = x_r + NODE_W/2 + 0.010
x_dis  = x_r + NODE_W/2 + 0.022
for roi, (y0,y1) in boxes_r.items():
    yh = (y0+y1)/2
    h  = min(0.012, 0.35*(y1-y0))
    '''
    if roi in roi_has_control:
        ax.add_patch(Rectangle((x_ctrl-0.006, yh-h/2), 0.012, h, facecolor="#444444", edgecolor="none"))
    if roi in roi_has_disease:
        ax.add_patch(Rectangle((x_dis-0.006, yh-h/2), 0.012, h, facecolor="#FF8C33", edgecolor="none"))
    '''
# BN/BED labels anchored to the middle column (weight boxes)
bn_y  = 0.5 * (boxes_w["Normal"][0]     + boxes_w["Normal"][1])     if "Normal" in boxes_w else None
bed_y = 0.5 * (boxes_w["Overweight"][0] + boxes_w["Overweight"][1]) if "Overweight" in boxes_w else None
if bn_y is not None:
    ax.text(x_w - 0.17, bn_y-0.35,  "BN",
            color=MID_SHADES["Patients"]["Normal"], ha="right", va="center",
            fontsize=14, fontweight="bold")
if bed_y is not None:
    ax.text(x_w - 0.16, bed_y-0.10, "BED",
            color=MID_SHADES["Patients"]["Overweight"], ha="right", va="center",
            fontsize=14, fontweight="bold")

# ---------- legends (### NEW) ----------
# legend A: left column hues
legA_handles = [Rectangle((0,0),1,1,color=LEFT_BASE["Patients"]),
                Rectangle((0,0),1,1,color=LEFT_BASE["Controls"])]
legA = ax.legend(legA_handles, ["Patients (left)", "Controls (left)"],
                 loc="upper left", frameon=False, fontsize=10)
#ax.add_artist(legA)

# legend B: ctype (pattern)
patch_control = Rectangle((0,0),1,1, facecolor="#bbbbbb", edgecolor="none")
patch_disease = Rectangle((0,0),1,1, facecolor="#bbbbbb", edgecolor="#333", linewidth=0.3)
patch_disease.set_hatch("///")
legB = ax.legend([patch_control, patch_disease],
                 ["Patients vs Controls", "Disease-specific (BN vs BED)"],
                 bbox_to_anchor=(0.271,0), frameon=False, fontsize=12)
#ax.add_artist(legB)

# legend C: ROI markers
marker_ctrl = Rectangle((0,0),1,1, facecolor="#444444")
marker_dis  = Rectangle((0,0),1,1, facecolor="#FF8C33")
#ax.legend([marker_ctrl, marker_dis],
          #["ROI appears in control-contrast", "ROI appears in disease-specific"],
          #loc="lower right", frameon=False, fontsize=10)

plt.tight_layout()
plt.savefig(str(OUT_IMG)+'.png', dpi=150, bbox_inches="tight")
plt.savefig(str(OUT_IMG)+'.svg', dpi=300, bbox_inches="tight")

print("Saved to", OUT_IMG)


#######################################################
# Group-level totals by comparison type
summary_group = (flows.groupby(['group','ctype'])['w']
                       .sum()
                       .unstack(fill_value=0)
                       .sort_values(['control','disease'], ascending=[False, False]))
print("\n=== Weight by functional group × type ===")
print(summary_group.round(1))

# ROI-level: which type(s) each ROI appears in
summary_roi = (flows.groupby(['roi','group','ctype'])['w']
                    .sum()
                    .unstack(fill_value=0))
summary_roi['presence'] = np.where(
    (summary_roi.get('control',0)>0) & (summary_roi.get('disease',0)>0), 'both',
    np.where(summary_roi.get('disease',0)>0, 'disease', 
             np.where(summary_roi.get('control',0)>0, 'control', 'none'))
)
print("\n=== Top ROIs by type within each group ===")
print(summary_roi.sort_values(['group','disease','control'], ascending=[True, False, False]).head(30))

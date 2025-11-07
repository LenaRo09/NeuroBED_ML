# -*- coding: utf-8 -*-
"""
Create a multi-label NIfTI from selected AAL3 ROIs
- Each ROI gets its own integer label (not just 0/1)
- Writes FSLeyes and ITK-SNAP label files
"""

import os, glob
from pathlib import Path
import numpy as np
import nibabel as nib

# ---------------- paths (adapt to setup) ----------------
base_dir = "D:/NeuroBed_ML/analysis"

AAL3_file      = 'AAL3v1.txt'
AAL3_img       = 'AAL3v1.nii'       
config_file    = 'model0_configs.xlsx'
modelname      = 'model0_RS'
model_dir      = f'{base_dir}/04 - models/01 - {modelname}'
out_dir        = f'{model_dir}/03 - results/Sankey_ROIs/'

Path(out_dir).mkdir(parents=True, exist_ok=True)


# ---------------- selection: EITHER IDs or names ----------------
# Example IDs: [42, 43, 60, 90, 91, 92]
ROI_IDS   = [129,130,133,135,147,148,149,150,51]#   115,116       # <- fill with integers if you like
ROI_NAMES = []          # <- or fill with atlas names, e.g. ["Frontal_Sup_2_L", "Thalamus_L"]

# Remap selected ROIs to 1..K labels (True = cleaner for some tools)
REMAP_TO_SEQUENTIAL = True

# Output basename (no extension)
OUT_BASENAME = 'AAL3_ThalVis'

# ---------------- helper: load AAL3 names->IDs -----------------
def load_aal3_name_to_id(txt_path: Path):
    """
    Parses AAL3v1.txt lines like 'Precentral_L 1'
    Returns dict: {name(str)->id(int)}
    """
    name2id = {}
    with open(txt_path, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split()
            # assume last token is the numeric id
            try:
                roi_id = int(parts[-1])
                name = " ".join(parts[:-1]).strip()
                if not name:
                    # sometimes the format can be 'Name_ID' -> split differently
                    continue
                name2id[name] = roi_id
            except ValueError:
                # fallback: lines already like 'Name_ID'; ignore if not parseable
                continue
    return name2id

# ---------------- load atlas ----------------
img        = nib.load(f'{base_dir}/05 - utils/AAL3/{AAL3_img}')
data       = np.asanyarray(img.get_fdata()).astype(np.int32)  # integer labels

    

# Build the set of selected IDs
selected_ids = set(int(i) for i in ROI_IDS)

if ROI_NAMES:
    name2id = load_aal3_name_to_id(f'{base_dir}/05 - utils/AAL3/{AAL3_file}')
    # warn for missing names
    missing_names = [n for n in ROI_NAMES if n not in name2id]
    if missing_names:
        print("WARNING: some ROI names not found in mapping:", missing_names)
    selected_ids.update(name2id.get(n) for n in ROI_NAMES if n in name2id)

selected_ids = {i for i in selected_ids if i is not None}

if not selected_ids:
    raise ValueError("No ROIs selected. Fill ROI_IDS or ROI_NAMES.")

# sanity: check presence in atlas
present_vals = set(np.unique(data).tolist())
missing_ids = sorted(i for i in selected_ids if i not in present_vals)
if missing_ids:
    print("WARNING: these ROI IDs are not present in the atlas:", missing_ids)

selected_ids = sorted(i for i in selected_ids if i in present_vals)
if not selected_ids:
    raise ValueError("None of the selected ROIs are present in the atlas.")

# ---------------- build multi-label volume ----------------
out = np.zeros_like(data, dtype=np.int16)

if REMAP_TO_SEQUENTIAL:
    # map each selected id -> 1..K
    id_map = {roi_id: (idx + 1) for idx, roi_id in enumerate(selected_ids)}
else:
    # keep original atlas codes
    id_map = {roi_id: roi_id for roi_id in selected_ids}

for src_id, dst_id in id_map.items():
    out[data == src_id] = dst_id

# ---------------- save NIfTI ----------------
out_img = nib.Nifti1Image(out, img.affine, img.header)
# preserve spatial transforms
try:
    out_img.set_sform(img.get_sform(), code=img.get_sform(coded=True)[1])
    out_img.set_qform(img.get_qform(), code=img.get_qform(coded=True)[1])
except Exception:
    pass

nib.save(out_img, f"out_dir/{OUT_BASENAME}.nii")
print(f"Saved multi-label NIfTI -> {out_dir}")



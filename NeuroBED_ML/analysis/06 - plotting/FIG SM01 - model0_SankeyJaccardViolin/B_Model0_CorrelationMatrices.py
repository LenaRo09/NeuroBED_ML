# -*- coding: utf-8 -*-
"""
-------------------------------------------------------------------------------
                 NeuroBED_ML Visualization — Resting-State Correlations
-------------------------------------------------------------------------------
Adds easy contrasts like: "BN<BED", "BN>CON_BN", "Patients-Controls",
"Normal<Overweight", etc.
-------------------------------------------------------------------------------
Author : Lenar
Created: 2025-06-09
-------------------------------------------------------------------------------
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import random, glob
from pathlib import Path
from scipy.stats import ttest_ind
import re, unicodedata
from LR_Cmaps import get_continuous_cmap

# ------------------------- Parameters and Setup ------------------------- #
basedir = glob.glob('D:/NeuroBed_ML/analysis')[0]
indir   = glob.glob(f"{basedir}/* data4ML/")[0]

outdir  = "./"   # save in current working directory
Path(outdir).mkdir(parents=True, exist_ok=True)

plt.style.use(f"{basedir}/05 - utils/LR_ST2.mplstyle")
plt.rcParams['font.family'] = 'Montserrat'
print('Current font:', plt.rcParams['font.family'][0])

# ------------------------- Load Data ------------------------- #
rs_matrix = pd.read_pickle(indir + 'AAL3Matrix_precleaned_step2.2c_Final.pkl')
df = pd.read_pickle(indir + 'allData_precleaned_step2.2c_Final.pkl')[['group','age']]
groupNames = {'BED':1,'CON_BED':3,'BN':2,'CON_BN':4}
groupNames_rev = {v: k for k, v in groupNames.items()}
df['names'] = df['group'].map(groupNames_rev)

aal_file = glob.glob(f"{basedir}/* utils/AAL3/AAL3_groupings.csv")[0]
AAL3_mapping = pd.read_csv(aal_file).drop([35,36,80,81])



# ------------------------- Color Scheme ------------------------- #

tol_vibrant = {
    "Motor": "#EE6677", "Frontal": "#228833", "DMN": "#4477AA", "Salience": "#CCBB44",
    "Limbic": "#66CCEE", "Visual": "#AA3377", "Attention": "#BBBBBB", "Basal Ganglia": "#BBBB22",
    "Unclassified": "#CCCCCC", "Cerebellar": "#8DD3C7", "Thalamus": "#FDB462",
    "Striatum": "#B3DE69", "Mesolimbic": "#FCCDE5", "Neuromodulatory": "#D9D9D9",
    "Brainstem": "#BC80BD", "Auditory": "#FB8072", "Temporal": "#80B1D3"
}
tol_vibrant2 = {
    "Motor": "#f2eaf4", "Frontal": "#dccedf", "DMN": "#b79fb9", "Salience": "#fdf6d9",
    "Limbic": "#f0e4b2", "Visual": "#5a6d7c", "Attention": "#6a5642", "Basal Ganglia": "#9da7b1",
    "Unclassified": "#d7d5f0", "Cerebellar": "#4d0f1f", "Thalamus": "#DD6D82",
    "Striatum": "#a0a0a0", "Mesolimbic": "#707070", "Neuromodulatory": "#cfcfcf",
    "Brainstem": "#4b3b2a", "Auditory": "#85435A", "Temporal": "#FA8072"
}

# ------------------------- Helpers: sorting & banding ------------------------- #

def _prepare_mapping(mapping):
    mapped = mapping.dropna(subset=["Index"]).sort_values(["Functional_Network", "Index"]).reset_index(drop=True)
    labels = mapped["Region"].tolist()
    networks = mapped["Functional_Network"].tolist()
    n_regions = len(mapped)

    # group boundaries
    group_bounds = []
    current_net = networks[0]
    for i, net in enumerate(networks):
        if net != current_net:
            group_bounds.append(i)
            current_net = net
    group_bounds.append(n_regions)

    # colors per region header bars
    region_colors = mapped["Functional_Network"].map(tol_vibrant2)

    # positions for big group tick labels
    group_labels, group_positions = [], []
    for i in range(len(group_bounds) - 1):
        start, end = group_bounds[i], group_bounds[i + 1]
        group_labels.append(networks[start])
        group_positions.append((start + end - 1) / 2)

    return mapped, labels, networks, n_regions, group_bounds, region_colors, group_labels, group_positions

def _plot_backdrops(ax, n_regions, group_bounds, region_colors, group_labels, group_positions, title):
    ax.grid(False)
    for i in range(n_regions):
        ax.add_patch(plt.Rectangle((i - 0.5, n_regions - 0.5), 1, 2, color=region_colors[i],
                                   transform=ax.transData, clip_on=False))
        ax.add_patch(plt.Rectangle((-1.5, i - 0.5), 3, 1, color=region_colors[i],
                                   transform=ax.transData, clip_on=False))

    for bound in group_bounds[:-1]:
        ax.plot([0, bound - 0.5], [bound - 0.5, bound - 0.5], color='k', linewidth=2, clip_on=False)
        ax.plot([bound - 0.5, bound - 0.5], [bound - 0.5, n_regions - 0.5], color='k', linewidth=2, clip_on=False)

    for i, center in enumerate(group_positions):
        group_name = group_labels[i]
        if group_name == 'Basal Ganglia':
            group_name = 'BG'
        elif group_name == 'Neuromodulatory':
            group_name = 'NM'
        ax.text(-2.6, center, group_name, ha='right', va='center', fontsize=18, color='k')#tol_vibrant[group_name]

    #ax.set_title(title, fontsize=20)
    ax.axis('off')

# ------------------------- Existing: plot a (mean) matrix ------------------------- #

def plot_rs_matrix(data, mapping, group_label, outdir):
    mapped, labels, networks, n_regions, group_bounds, region_colors, group_labels, group_positions = _prepare_mapping(mapping)

    corr_matrix = (data + data.T) / 2
    np.fill_diagonal(corr_matrix, 1)

    masked_corr = np.full_like(corr_matrix, np.nan)
    lower_indices = np.tril_indices(n_regions)
    masked_corr[lower_indices] = corr_matrix[lower_indices]

    fig, ax = plt.subplots(figsize=(10, 10))
    #cmap = plt.cm.vanimo.copy()
    

    cmap = get_continuous_cmap(['#57c5f2','#BFEFF4','#F1C2C5','#DD6D82'])
    
    cmap.set_bad(color='white')
    
    cax = ax.imshow(masked_corr, cmap=cmap, vmin=-0.4, vmax=1.4)
    cb = fig.colorbar(cax, ax=ax, fraction=0.032, pad=0.02)
    cb.ax.tick_params(labelsize=12)
    
    #cax = ax.imshow(masked_corr, cmap=cmap, vmin=-0.4, vmax=1.4)
    #cb = fig.colorbar(cax, ax=ax, location='bottom', orientation='horizontal', fraction=0.05, pad=0.10)
    #cb.ax.tick_params(labelsize=12)


    _plot_backdrops(ax, n_regions, group_bounds, region_colors, group_labels, group_positions,
                    f"Resting-State Correlation Matrix: {group_label}")

    ax.set_xticks(group_positions); ax.set_xticklabels(group_labels, rotation=90, fontsize=12)
    ax.set_yticks(group_positions); ax.set_yticklabels(group_labels, fontsize=12)
    ax.tick_params(top=False, bottom=True, labeltop=False, labelbottom=True)
    plt.tight_layout()
    plt.savefig(outdir + f'RS_CM_{group_label}.png', dpi=150)
    plt.savefig(outdir + f'RS_CM_{group_label}.svg')
    plt.show()

# ------------------------- NEW: Contrast machinery ------------------------- #

# Aliases to combine groups easily
ALIAS = {
    'BN': ['BN'],
    'BED': ['BED'],
    'CON_BN': ['CON_BN'],
    'CON_BED': ['CON_BED'],
    'Patients': ['BN','BED'],
    'Controls': ['CON_BN','CON_BED'],
    'Normal': ['BN','CON_BN'],
    'Overweight': ['BED','CON_BED'],
}

def _indices_for_groupname(name):
    """Return subject indices for a single atomic name like 'BN' or 'CON_BED'."""
    return df.index[df['names'] == name].tolist()

def _indices_for_alias(token):
    """Resolve alias (possibly composite) into a list of subject indices."""
    token = token.strip()
    groups = ALIAS.get(token, [token])  # fall back to itself
    idx = []
    for g in groups:
        idx.extend(_indices_for_groupname(g))
    return [k for k in idx if k in rs_matrix]  # only those present in rs_matrix

def _stack_group(token):
    """Stack subject matrices (subjects, ROI, ROI) for an alias token."""
    subs = _indices_for_alias(token)
    if len(subs) == 0:
        raise ValueError(f"No subjects found for '{token}'")
    arr = np.stack([rs_matrix[k] for k in subs], axis=0)  # (n, r, r)
    # Fisher z-transform before averaging / testing
    arr = np.clip(arr, -0.999999, 0.999999)
    arr = np.arctanh(arr)
    return arr

def contrast_slug(g1: str, g2: str, tag: str | None = None) -> str:
    """Return a simple ASCII-safe name like BNvsBED or BNvsBED_z."""
    s = f"{g1}vs{g2}"
    return f"{s}_{tag}" if tag else s

def compute_contrast(expr):
    """
    Parse expressions like 'BN<BED', 'Patients-Controls', 'Normal>Overweight'.
    Returns:
        diff (r,r), pval (r,r), fig_title (ASCII), slug (ASCII)
    Rules:
      A<B  -> (B − A)
      A>B  -> (A − B)
      A-B  -> (A − B)
    """
    if '<' in expr:
        left, right = [x.strip() for x in expr.split('<', 1)]
        A = _stack_group(left); B = _stack_group(right)
        diff = B.mean(axis=0) - A.mean(axis=0)
        t, p = ttest_ind(B, A, axis=0, equal_var=False, nan_policy='omit')
        slug = contrast_slug(left, right)
        title = f"Contrast {slug}"
        return diff, p, title, slug

    if '>' in expr:
        left, right = [x.strip() for x in expr.split('>', 1)]
        A = _stack_group(left); B = _stack_group(right)
        diff = A.mean(axis=0) - B.mean(axis=0)
        t, p = ttest_ind(A, B, axis=0, equal_var=False, nan_policy='omit')
        slug = contrast_slug(left, right)
        title = f"Contrast {slug}"
        return diff, p, title, slug

    if '-' in expr:
        left, right = [x.strip() for x in expr.split('-', 1)]
        A = _stack_group(left); B = _stack_group(right)
        diff = A.mean(axis=0) - B.mean(axis=0)
        t, p = ttest_ind(A, B, axis=0, equal_var=False, nan_policy='omit')
        slug = contrast_slug(left, right)
        title = f"Contrast {slug}"
        return diff, p, title, slug

    # Single group mean (not a contrast)
    A = _stack_group(expr.strip())
    diff = A.mean(axis=0)
    p = np.full_like(diff, np.nan)
    slug = expr.replace(' ', '')
    title = f"GroupMean {slug}"
    return diff, p, title, slug

def plot_rs_contrast(diff_z, pvals, mapping, fig_title, outdir,
                     alpha_sig=0.05, sig_only=False, back_to_r=False,
                     file_stub=None):
    """
    diff_z : (r,r) in z-space (arctanh(r)). We plot symmetric lower triangle.
    If back_to_r=True, we tanh() it for effect size in r units.
    file_stub : ascii-safe name used for files (e.g., BNvsBED)
    """
    mapped, labels, networks, n_regions, group_bounds, region_colors, group_labels, group_positions = _prepare_mapping(mapping)

    M = diff_z.copy()
    if back_to_r:
        M = np.tanh(M)

    M = (M + M.T) / 2
    np.fill_diagonal(M, 0.0)

    masked = np.full_like(M, np.nan)
    li = np.tril_indices(n_regions)
    masked[li] = M[li]

    sig_mask = None
    if pvals is not None and np.isfinite(pvals).any():
        sig_mask = (pvals < alpha_sig)
        sig_mask = np.tril(sig_mask, k=0)

    vmax = np.nanpercentile(np.abs(masked), 99)
    if not np.isfinite(vmax) or vmax <= 0:
        vmax = 0.1
    vmin = -vmax

    fig, ax = plt.subplots(figsize=(10, 10))
    #cmap = plt.cm.PRGn
    cmap = get_continuous_cmap(['#57c5f2','#BFEFF4','#F1C2C5','#DD6D82'])

    cmap.set_bad(color='white')

    if sig_only and sig_mask is not None:
        cax = ax.imshow(masked, cmap=cmap, vmin=vmin, vmax=vmax, alpha=0.15)
    else:
        cax = ax.imshow(masked, cmap=cmap, vmin=vmin, vmax=vmax)

    #cb = fig.colorbar(cax, ax=ax, fraction=0.032, pad=0.02)
    cb = fig.colorbar(cax, ax=ax, location='bottom', orientation='horizontal', fraction=0.025, pad=-0.1)

    cb.ax.tick_params(labelsize=16)
    cb.set_label("Δ connectivity (r)" if back_to_r else "Δ connectivity (z)", fontsize=16)

    if sig_only and sig_mask is not None:
        masked_sig = masked.copy()
        masked_sig[~sig_mask] = np.nan
        ax.imshow(masked_sig, cmap=cmap, vmin=vmin, vmax=vmax)

    _plot_backdrops(ax, n_regions, group_bounds, region_colors, group_labels, group_positions,
                    fig_title)

    ax.set_xticks(group_positions); ax.set_xticklabels(group_labels, rotation=90, fontsize=12)
    ax.set_yticks(group_positions); ax.set_yticklabels(group_labels, fontsize=14)
    ax.tick_params(top=False, bottom=True, labeltop=False, labelbottom=True)
    plt.tight_layout()

    # Use slug (ascii) for files
    stub = file_stub if file_stub else re.sub(r'[^A-Za-z0-9._-]+', '_', fig_title)
    plt.savefig(Path(outdir, f'RS_CM_CONTRAST_{stub}.png'), dpi=300)
    plt.savefig(Path(outdir, f'RS_CM_CONTRAST_{stub}.svg'))
    plt.show()

# --- add this helper next to your other helpers ---

def _add_diagonal_gap(ax, n, gap=0.4, color="white", zorder=5):
    """White band along the diagonal (gap in *cell* units)."""
    x = np.linspace(-0.5, n - 0.5, 1000)
    y1, y2 = x - gap, x + gap
    ax.fill_between(x, y1, y2, color=color, zorder=zorder, edgecolor="none")

# --- NEW: split background vs. labels ---------------------------------

def _group_background(ax, n_regions, group_bounds, region_colors, z_bg=0.0, z_lines=0.1):
    """Draw coloured header stripes & group boundary lines BEHIND the heatmap."""
    for i in range(n_regions):
        ax.add_patch(plt.Rectangle((i - 0.5, n_regions - 0.5), 1, 2,
                                   color=region_colors[i], transform=ax.transData,
                                   clip_on=False, zorder=z_bg))
        ax.add_patch(plt.Rectangle((-1.5, i - 0.5), 3, 1,
                                   color=region_colors[i], transform=ax.transData,
                                   clip_on=False, zorder=z_bg))
    # short L-shaped boundaries at group changes
    for bound in group_bounds[:-1]:
        ax.plot([0, bound - 0.5], [bound - 0.5, bound - 0.5],
                color='k', linewidth=2, clip_on=False, zorder=z_lines)
        ax.plot([bound - 0.5, bound - 0.5], [bound - 0.5, n_regions - 0.5],
                color='k', linewidth=2, clip_on=False, zorder=z_lines)

def _group_labels(ax, group_labels, group_positions, fontsize=12):
    """Write group names on axes (on TOP of the heatmap)."""
    # x/y tick labels
    ax.set_xticks(group_positions); ax.set_xticklabels(group_labels, rotation=90, fontsize=fontsize)
    ax.set_yticks(group_positions); ax.set_yticklabels(group_labels, fontsize=fontsize)
    ax.tick_params(top=False, bottom=True, labeltop=False, labelbottom=True)

# --- UPDATED: use background+labels in the split plot ------------------

# ---------- helpers used by the split plot ----------

def _mask_lower_strict(M: np.ndarray) -> np.ndarray:
    """Strictly below the diagonal -> keep, else NaN."""
    m = np.full_like(M, np.nan, float)
    i = np.tril_indices_from(M, k=-1)
    m[i] = M[i]
    return m

def _mask_upper_strict(M: np.ndarray) -> np.ndarray:
    """Strictly above the diagonal -> keep, else NaN."""
    m = np.full_like(M, np.nan, float)
    i = np.triu_indices_from(M, k=+1)
    m[i] = M[i]
    return m

def _plot_backdrops_behind(ax, n_regions, group_bounds, region_colors,
                           group_labels, group_positions,
                           z_bg=-10, z_lines=-9):
    """Coloured header stripes and group boundaries drawn *behind* heatmaps."""
    ax.grid(False)
    for i in range(n_regions):
        ax.add_patch(plt.Rectangle((i - 0.5, n_regions - 0.5), 1, 4,
                                   color=region_colors[i], transform=ax.transData,
                                   clip_on=False, zorder=z_bg))
        ax.add_patch(plt.Rectangle((-4, i - 0.5), 6, 4,
                                   color=region_colors[i], transform=ax.transData,
                                   clip_on=False, zorder=z_bg))
    for bound in group_bounds[:-1]:
        ax.plot([0, bound - 0.5], [bound - 0.5, bound - 0.5],
                color='k', linewidth=2, clip_on=False, zorder=z_lines)
        ax.plot([bound - 0.5, bound - 0.5], [bound - 0.5, n_regions - 0.5],
                color='k', linewidth=2, clip_on=False, zorder=z_lines)

# ---------- DROP-IN REPLACEMENT FUNCTION ----------
def _add_triangle_frames(ax, n, color="#555", lw=1.6, trim=0.4):
    """
    Shortened outer frames drawn in *axes* coordinates so they always
    meet the corners exactly, independent of aspect/padding.

    n     : matrix size (only used to scale trim from 'cells' to axes units)
    trim  : shortening amount expressed in 'cell' units
    """
    # convert trim-from-corner measured in cells -> axes units
    t = float(trim) / float(n)  # e.g., 0.4 cells -> small fraction of the axis

    # Axes coords: (0,0) bottom-left, (1,1) top-right
    tr = ax.transAxes
    kw = dict(transform=tr, color=color, lw=lw, solid_capstyle="butt", clip_on=False)

    # Upper triangle: top + right edges
    ax.plot([t, 1], [1, 1], **kw)   # top edge (shortened on the left by 't')
    ax.plot([1, 1], [t, 1], **kw)   # right edge (shortened at bottom by 't')

    # Lower triangle: left + bottom edges
    ax.plot([0, 0], [0, 1 - t], **kw)  # left edge (shortened at top by 't')
    ax.plot([0, 1 - t], [0, 0], **kw)  # bottom edge (shortened on the right by 't')
    
def plot_rs_contrast_with_upper(
    diff_lower_z: np.ndarray,
    diff_upper_z: np.ndarray,
    mapping: pd.DataFrame,
    title: str,
    outdir: str | Path,
    back_to_r: bool = True,
    cmap=None,
    file_stub: str = "split",
    # new/extended options:
    diagonal_gap_cells: float | None = 0,   # width of white band in *cell* units; None/0 -> no band
    draw_diagonal_line: bool = True,         # thin white line on the diagonal (if you prefer)
    draw_group_grid: bool = True,             # grid over entire square at functional boundaries
    grid_color: str = "#333333",
    grid_lw: float = 1.2,
    grid_alpha: float = 1.0,
    reorder_to_mapping: bool = False,
    # labels for the two halves (use None to hide)
    upper_label: str | None = "BED vs ovHC",
    lower_label: str | None = "BN vs nwHC",
):
    """
    Split matrix: lower triangle from diff_lower_z, upper triangle from diff_upper_z.
    Adds optional full grid at functional boundaries and a diagonal gap band.

    Parameters
    ----------
    diff_lower_z, diff_upper_z : (R,R)
        Contrasts in Fisher-z space (arctanh(r)).
    mapping : DataFrame
        AAL3 mapping with ['Index','Region','Functional_Network'].
    back_to_r : bool
        If True, tanh() so the colour bar is in r.
    diagonal_gap_cells : float | None
        Width of the diagonal white band in *cell units*. Set None or 0 for no band.
    draw_diagonal_line : bool
        Draw a thin white diagonal line (independent of the band).
    draw_group_grid : bool
        Draw full grid lines at group boundaries across the entire square.
    """
    # ----- mapping & groups -----
    mapped = mapping.dropna(subset=["Index"]).sort_values(
        ["Functional_Network", "Index"]
    ).reset_index(drop=True)

    n_regions = len(mapped)
    nets = mapped["Functional_Network"].tolist()
    group_bounds = []
    cur = nets[0]
    for i, net in enumerate(nets):
        if net != cur:
            group_bounds.append(i)
            cur = net
    group_bounds.append(n_regions)

    region_colors = mapped["Functional_Network"].map({
        "Motor": "#f2eaf4", "Frontal": "#dccedf", "DMN": "#b79fb9", "Salience": "#fdf6d9",
        "Limbic": "#f0e4b2", "Visual": "#5a6d7c", "Attention": "#6a5642", "Basal Ganglia": "#9da7b1",
        "Unclassified": "#d7d5f0", "Cerebellar": "#4d0f1f", "Thalamus": "#DD6D82",
        "Striatum": "#a0a0a0", "Mesolimbic": "#707070", "Neuromodulatory": "#cfcfcf",
        "Brainstem": "#4b3b2a", "Auditory": "#85435A", "Temporal": "#FA8072"
    })

    group_labels, group_positions = [], []
    for i in range(len(group_bounds) - 1):
        s, e = group_bounds[i], group_bounds[i + 1]
        name = nets[s]
        if name == "Basal Ganglia": name = "BG"
        if name == "Neuromodulatory": name = "NM"
        group_labels.append(name)
        group_positions.append((s + e - 1) / 2)

    # optional reorder
    if reorder_to_mapping:
        idx = mapped["Index"].astype(int).to_numpy() - 1
        diff_lower_z = diff_lower_z[np.ix_(idx, idx)]
        diff_upper_z = diff_upper_z[np.ix_(idx, idx)]

    # ----- prep matrices -----
    def _prep(D):
        M = np.asarray(D, float)
        if back_to_r:
            M = np.tanh(M)
        M = (M + M.T) / 2.0
        np.fill_diagonal(M, 0.0)
        return M

    M_lo = _prep(diff_lower_z)
    M_up = _prep(diff_upper_z)

    # shared colour scale
    vals = np.concatenate([
        np.abs(M_lo[np.tril_indices(n_regions, -1)]),
        np.abs(M_up[np.triu_indices(n_regions, +1)])
    ])
    vmax = np.nanpercentile(vals, 99) if np.isfinite(vals).any() else 0.1
    vmin = -vmax

    # colormap with transparent NaNs for masked triangles
    if cmap is None:
        cmap = get_continuous_cmap(['#57c5f2','#BFEFF4','#F1C2C5','#DD6D82'])
    cmap = cmap.copy()
    cmap.set_bad((1, 1, 1, 0))

    # strict triangles as masked arrays
    lower_ma = np.ma.masked_invalid(_mask_lower_strict(M_lo))
    upper_ma = np.ma.masked_invalid(_mask_upper_strict(M_up))

    # ----- draw -----
    fig, ax = plt.subplots(figsize=(10, 10))

    # backdrop behind
    _plot_backdrops_behind(ax, n_regions, group_bounds, region_colors,
                           group_labels, group_positions, z_bg=-10, z_lines=-9)

    # heatmaps (lower under upper)
    im_lo = ax.imshow(lower_ma, cmap=cmap, vmin=vmin, vmax=vmax,
                      origin="upper", zorder=10, interpolation='none')
    ax.imshow(upper_ma, cmap=cmap, vmin=vmin, vmax=vmax,
              origin="upper", zorder=11, interpolation='none')

    # diagonal gap band (optional)
    if diagonal_gap_cells and diagonal_gap_cells > 0:
        x = np.linspace(-0.5, n_regions - 0.5, 1000)
        y1, y2 = x - diagonal_gap_cells, x + diagonal_gap_cells
        ax.fill_between(x, y1, y2, color="white", zorder=40, edgecolor="none")
    if draw_diagonal_line:
        x = np.linspace(-0.5, n_regions - 0.5, 2)
        ax.plot(x, x, color="white", lw=10.0, zorder=40)

    # full grid at group boundaries (over the whole square)
    if draw_group_grid:
        for b in group_bounds[:-1]:
            y = b - 0.5
            x = b - 0.5
            ax.plot([-0.5, n_regions - 0.5], [y, y],
                    color=grid_color, lw=grid_lw, alpha=grid_alpha,
                    zorder=34, clip_on=False)
            ax.plot([x, x], [-0.5, n_regions - 0.5],
                    color=grid_color, lw=grid_lw, alpha=grid_alpha,
                    zorder=34, clip_on=False)

    # cosmetics & labels
    ax.set_xlim(-0.5, n_regions - 0.5)
    ax.set_ylim(n_regions - 0.5, -0.5)
    for sp in ax.spines.values(): sp.set_visible(False)

    ax.set_xticks([]); ax.set_xticklabels([])
    ax.set_yticks(group_positions); 
    ax.set_yticklabels(group_labels, fontsize=18)

    ax.text(120,-1.5,'BED vs ovHC',fontsize=20) 
    ax.text(0,176,'BN vs nwHC',fontsize=20)
    #for spine in ax.spines.values():
        #spine.set_visible(True)
    
    # shortened outer frames (no diagonal)
    _add_triangle_frames(ax, n_regions, color='k', lw=3, trim=2)

    # robust triangle captions using axes coordinates (independent of n)
    if upper_label:
        ax.text(0.985, 0.02, upper_label, ha="right", va="bottom",
                transform=ax.transAxes, fontsize=18)
    if lower_label:
        ax.text(0.015, 0.98, lower_label, ha="left", va="top",
                transform=ax.transAxes, fontsize=18)

    # single colorbar (right)
    cb = fig.colorbar(im_lo, ax=ax, location='right', orientation='vertical',
                      fraction=0.028, pad=0.05, use_gridspec=True)
    cb.ax.tick_params(labelsize=14)
    cb.set_label("Δ connectivity (r)" if back_to_r else "Δ connectivity (z)", fontsize=18)

    ax.tick_params(axis='y', which='major', pad=15)  # increase gap from the axis


    # title & save
    # plt.suptitle(title, y=0.99)   # keep off if you add your own external title
    plt.tight_layout()
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(outdir / f"RS_CM_CONTRAST_{file_stub}.png", dpi=300, bbox_inches="tight")
    fig.savefig(outdir / f"RS_CM_CONTRAST_{file_stub}.svg", bbox_inches="tight")
    plt.show()

# prepare matrices
diff_lo, _, _, _ = compute_contrast("BN<CON_BN")    # lower triangle content
diff_up, _, _, _ = compute_contrast("BED<CON_BED")  # upper triangle content

plot_rs_contrast_with_upper(
    diff_lower_z=diff_lo,
    diff_upper_z=diff_up,
    mapping=AAL3_mapping,
    title="BN vs nwHC (lower) / BED vs ovHC (upper)",
    outdir=outdir,
    back_to_r=True,
    file_stub="BNvsHC_lower__BEDvsHC_upper"
)

'''
for expr in contrasts_to_plot:
    
    diff, pvals, title, slug = compute_contrast(expr)
    # Full map
    plot_rs_contrast(diff, pvals, AAL3_mapping,
                     fig_title=title, outdir=outdir,
                     alpha_sig=0.05, sig_only=False, back_to_r=True,
                     file_stub=slug)
    
    # Compute both contrasts first
    diff_bn_hc, p_bn_hc, _, _   = compute_contrast("BN<CON_BN")    # CON_BN − BN
    diff_bed_hc, p_bed_hc, _, _ = compute_contrast("BED<CON_BED")  # CON_BED − BED
    
    # Plot split: lower = BN vs HC, upper = BED vs HC
    plot_rs_contrast_split(
        diff_lower_z=diff_bn_hc,
        p_lower=p_bn_hc,
        diff_upper_z=diff_bed_hc,
        p_upper=p_bed_hc,
        mapping=AAL3_mapping,
        title="BN vs nwHC (lower) / BED vs ovHC (upper)",
        outdir=outdir,
        back_to_r=True,
        alpha_sig=None,                  # or 0.05 if you want sig-only overlay
        file_stub="BNvsHC__BEDvsHC_split"
    )

    # If you also want a “sig-only” version, uncomment:
    # plot_rs_contrast(diff, pvals, AAL3_mapping,
    #                  fig_title=f"{title} (sig-only)", outdir=outdir,
    #                  alpha_sig=0.05, sig_only=True, back_to_r=True,
    #                  file_stub=f"{slug}_sig")
'''
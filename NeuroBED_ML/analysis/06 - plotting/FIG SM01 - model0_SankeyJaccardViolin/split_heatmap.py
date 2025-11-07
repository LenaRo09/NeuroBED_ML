import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from LR_Cmaps import get_continuous_cmap
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

basepath = "E:/NeuroBed_ML/analysis/"

plt.style.use(basepath + '05 - utils/LR_ST2.mplstyle')
fonts = ['Poppins','Montserrat','Manrope','Figtree','Helvetica','Roboto','Quicksand','Arial']
plt.rcParams['font.family'] = 'Montserrat'#random.choice(fonts)
print('Current font:', plt.rcParams['font.family'][0])



# ---------- helpers ----------

def _mask_lower(mat: np.ndarray) -> np.ndarray:
    m = mat.astype(float).copy()
    n = m.shape[0]
    iu = np.triu_indices(n, k=0)
    m[iu] = np.nan
    return m

def _mask_upper(mat: np.ndarray) -> np.ndarray:
    m = mat.astype(float).copy()
    n = m.shape[0]
    il = np.tril_indices(n, k=0)
    m[il] = np.nan
    return m

def _add_diagonal_gap(ax, n, gap=0.7, color="white", zorder=5):
    """
    Draw a white band of width `gap` (in *cell units*) along the main diagonal.
    """
    x = np.linspace(-0.5, n - 0.5, 1000)
    y1 = x - gap
    y2 = x + gap
    ax.fill_between(x, y1, y2, color=color, zorder=zorder, edgecolor="none")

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


def split_heatmap(lower_data,
                  upper_data,
                  labels=None,
                  cmap_lower="RdYlGn_r",
                  cmap_upper="PuOr",
                  vmin_lower=0, vmax_lower=1,
                  vmin_upper=0, vmax_upper=1,
                  gap=0.7,
                  frame_color="k",
                  frame_lw=1.4,
                  frame_trim=0.4,
                  figsize_scale=0.9,
                  title="Split heatmap (lower vs upper)"):
    """
    Render a split heatmap (lower vs upper triangle) with a diagonal gap.
    """
    lower_data = np.asarray(lower_data)
    upper_data = np.asarray(upper_data)
    assert lower_data.shape == upper_data.shape, "Matrices must share shape"
    assert lower_data.shape[0] == lower_data.shape[1], "Matrices must be square"
    n = lower_data.shape[0]

    if labels is None:
        labels = [f"T{i+1}" for i in range(n)]

    # defaults for color scaling
    if vmin_lower is None: vmin_lower = np.nanpercentile(lower_data, 2)
    if vmax_lower is None: vmax_lower = np.nanpercentile(lower_data, 98)
    if vmin_upper is None: vmin_upper = np.nanpercentile(upper_data, 2)
    if vmax_upper is None: vmax_upper = np.nanpercentile(upper_data, 98)

    # masked copies
    m_lower = _mask_lower(lower_data)
    m_upper = _mask_upper(upper_data)

    # figure
    fig_w = max(7.5, figsize_scale * (0.75 * n + 5))
    fig_h = max(6.5, figsize_scale * (0.75 * n + 3))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    # lower triangle
    im1 = ax.imshow(m_lower, cmap=cmap_lower, vmin=vmin_lower, vmax=vmax_lower,
                    origin="upper", interpolation="none", zorder=1)
    # upper triangle (draw second so it sits "on top" where both exist)
    im2 = ax.imshow(m_upper, cmap=cmap_upper, vmin=vmin_upper, vmax=vmax_upper,
                    origin="upper", interpolation="none", zorder=2)

    # diagonal gap band
    _add_diagonal_gap(ax, n, gap=gap, color="white", zorder=3)

    # tidy axes: no grid, custom ticks
    ax.text(-0.5,4.3,'Weighted Jaccard (counts)',fontsize=20)
    ax.text(1.2,-0.6,'Group Jaccard (sets)',fontsize=20)

    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(n - 0.5, -0.5)
    ax.set_xticks(np.arange(n)); ax.set_yticks(np.arange(n))
    ax.set_xticklabels(labels, rotation=0, ha="center",fontsize=18)
    ax.set_yticklabels(labels,fontsize=18)
    for spine in ax.spines.values():
        spine.set_visible(False)

    # shortened outer frames (no diagonal)
    _add_triangle_frames(ax, n, color=frame_color, lw=frame_lw, trim=frame_trim)
    
  
    
    # ... after you draw im2
    cb2 = fig.colorbar(im2, ax=ax, location="right", fraction=0.025, pad=0.04, ticks=[0, 1])
    cb2.set_label("Jaccard similarity", fontsize=18)

    
    #plt.tight_layout()
    return fig, ax

# ---------- demo with random data ----------
if __name__ == "__main__":
    rng = np.random.default_rng(4)
    n = 4
    import glob
    res_path = glob.glob(f"{basepath}/*models/*model0_RS\*results/")[0]
    JW = pd.read_csv(f'{res_path}jaccard_weighted.csv')
    JG = pd.read_csv(f'{res_path}jaccard_group.csv')

    # ---------- plotting (lower = JW, upper = JG) ----------
    JW_mat = JW.to_numpy()
    JG_mat = JG.to_numpy()
    
   
    A = JW_mat[:,1:]
    B = JG_mat[:,1:]
    
   
    labels = list(JW_mat[:,0])
    labels = ['BN vs\n BED','BN vs\n nwHC','BED vs\n ovHC','   Patients vs\n controls']
    cmap1 = get_continuous_cmap(['#57c5f2','#BFEFF4','#F1C2C5','#DD6D82'])
    cmap2 = get_continuous_cmap(['#DAD5FA','#b3a9f5','#F1C2C5','#DD6D82'])
    
    #labels = [f"T{i}" for i in [3,8,10,11,13,7,2,12,1,5,9,4][:n]]

    fig, ax = split_heatmap(
        lower_data=A,
        upper_data=B,
        labels=labels,
        cmap_lower=cmap1,   # green->black->red
        cmap_upper=cmap1,       # purple->white->orange
        gap=0.3,                # width of the diagonal gap (in cell units)
        frame_color="k",
        frame_lw=1.5,
        frame_trim=0.6,
        title="Group Jaccard (sets)"
    )
    # Save if you like
    fig.savefig("model0_jaccard_splitheatmap.png", dpi=300)
    fig.savefig("model0_jaccard_splitheatmap.svg")

    plt.show()
    
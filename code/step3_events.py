"""The event-extraction engine behind steps 2a / 2b / 2c.

``detect`` (2a) runs the detector and saves raw localisations. ``drift``
(2b) measures drift once and stores the table, the way s2_dft.m saves
DFT_dr_ave_all. ``filter`` (2c) loads 2a's localisations plus 2b's table,
applies the drift, and produces the event catalogue, the spatial activity
map, and the nine-panel diagnostic the group uses to judge a dataset.
``full`` chains all three in one pass.
"""
import os
import sys
import time
import hashlib
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import StepPatch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import safi_detect as sd
import safi_drift
import safi_recon
import safi_run
import safi_io as sio
import safi_matlab_export
import safi_config as cfg
import safi_store as store
import safi_progress
import safi_figures
import safi_fig2_density
import safi_mask_tone
import safi_mat
import safi_sample_mask
# MATLAB's tick choice and labels (D-055): a module of their own so a 1c
# figure can be pickled for the zoomable viewer; the same code, its old names
from safi_matlab_ticks import (MatlabFormatter, MatlabTicks,
                               matlab_exponent as _matlab_exponent,
                               matlab_ticks as _matlab_ticks,
                               nice_steps as _nice_steps,
                               ticks_within as _ticks_within)

OUT = cfg.out_dir()
START, STOP = int(cfg.get("start")), int(cfg.get("stop"))
EXP_TIME = float(cfg.get("exp_time"))
# step_size1 / step_pixel_size in the group's s3: the bin widths of the
# localisation map and of the sigma / error histograms
STEP_SIZE1 = float(cfg.get("step_size1"))
STEP_PX = float(cfg.get("step_pixel_size"))
C = sd.COL
DATASETS = cfg.get("datasets")


def fmt_dur(sec):
    if sec < 60:
        return f"{sec:.1f} 秒"
    if sec < 3600:
        return f"{int(sec // 60)} 分 {sec % 60:04.1f} 秒"
    return f"{int(sec // 3600)} 小时 {int(sec % 3600 // 60)} 分"


def _existing_dir(path):
    """``path`` or its nearest existing parent: where its disk can be asked."""
    path = os.path.abspath(path)
    while not os.path.isdir(path) and os.path.dirname(path) != path:
        path = os.path.dirname(path)
    return path


def check_projection(rows, n_thresholds, product_dir, movie_dir):
    """Stop 2a early when what it will save cannot be held (D-038).

    ``rows`` is one threshold's projected fit count. 2a keeps events_fitted
    (``sd.COLUMNS`` doubles a fit) in the output folder and the MATLAB export's
    XYZ_all_combo plus XYZ_count / XYZ_repeat_combo (22 doubles a fit, twice)
    in the movie's. At the end every threshold's fits are in memory at once,
    plus one threshold's sorted copy and its export tables: about
    (thresholds + 2.5) x the 2a product. Prints the projection; raises
    ValueError when a disk cannot take its share or that peak exceeds 90 % of
    the installed memory -- before hours of fitting, not after.
    """
    product = rows * len(sd.COLUMNS) * 8.0
    matlab = rows * 22 * 8.0 * 2
    big = max(product, matlab / 2) >= safi_mat.PART_BYTES
    print(f"  预计 1a 每个阈值拟合约 {rows / 1e4:,.0f} 万条：结果文件约 {product / 1e9:.1f} GB，"
          f"MATLAB 表约 {matlab / 1e9:.1f} GB"
          + ("（超过 2 GB 的变量分块存 / 存为 MAT v7.3）" if big else ""), flush=True)
    import shutil
    disks = {}
    for folder, size in ((product_dir, product), (movie_dir, matlab)):
        root = _existing_dir(folder)
        device = os.stat(root).st_dev
        disks[device] = (root, disks.get(device, (root, 0.0))[1] + size * n_thresholds)
    for root, size in disks.values():
        free = shutil.disk_usage(root).free
        if size * 1.05 > free:
            raise ValueError(f"磁盘空间不够：{os.path.splitdrive(root)[0] or root} 预计要写 "
                             f"{size / 1e9:.1f} GB，只剩 {free / 1e9:.1f} GB。"
                             "请腾出空间后用同样的参数重跑（已完成的分块会复用）；"
                             "缩短分析范围或改阈值后要从头算。")
    peak = product * (n_thresholds + 2.5)
    total = safi_run.physical_memory_mb()
    if total and peak > 0.9 * total * 1e6:
        raise ValueError(f"内存不够：最后汇总与写出预计要 {peak / 1e9:.1f} GB，本机共 "
                         f"{total / 1e3:.1f} GB。请缩短分析范围或减少阈值个数后重跑；"
                         "这样参数变了，已完成的分块不能复用，要从头算。")
    free_mb = safi_run.available_memory_mb()
    if free_mb and peak > free_mb * 1e6:
        print(f"  注意：最后汇总预计要 {peak / 1e9:.1f} GB 内存，当前可用 {free_mb / 1e3:.1f} GB；"
              "可关掉其他程序，否则会用到虚拟内存而变慢", flush=True)


def make_progress(log_frames: bool, dataset="", plan=None):
    """Printer for safi_run.run's chunk callback.

    Per-frame lines are emitted from the parent, not from the workers: worker
    prints would interleave mid-line across six processes and arrive out of
    frame order. Buffering them into the chunk result costs nothing and keeps
    the log readable and monotonic.

    With ``plan`` ({"thresholds", "product_dir", "movie_dir"}), once 2 % of
    the chunks (at least three) have been fitted here -- not recovered from a
    checkpoint, which carries no counts -- the fit count is projected to the
    whole run and ``check_projection`` may stop it there.
    """
    seen = {"chunks": 0, "fitted": 0, "checked": plan is None}

    def progress(i, n, bounds, per, elapsed, eta):
        lo, hi = bounds
        if log_frames and len(per):
            for row in per:
                f, cand, fit, passed, thr = (int(row[0]), int(row[1]),
                                             int(row[2]), int(row[3]), row[4])
                print(f"    帧 {f:6d}  候选 {cand:4d}  拟合 {fit:4d}  "
                      f"过筛 {passed:3d}  阈值 {thr:8.1f}", flush=True)
        tot = per[:, 1].sum() if len(per) else 0
        got = per[:, 3].sum() if len(per) else 0
        print(f"  [{i:3d}/{n}] 帧 {lo}-{hi-1}  候选 {int(tot):5d}  "
              f"过筛 {int(got):4d}  已用 {fmt_dur(elapsed)}  剩余约 {fmt_dur(eta)}",
              flush=True)
        safi_progress.emit(i, n, "分块", dataset)
        if not seen["checked"] and len(per):
            seen["chunks"] += 1
            seen["fitted"] += int(per[:, 2].sum())
            if seen["chunks"] >= max(3, int(np.ceil(0.02 * n))):
                seen["checked"] = True
                check_projection(seen["fitted"] / seen["chunks"] * n, plan["thresholds"],
                                 plan["product_dir"], plan["movie_dir"])
    return progress


def density_map(events, shape=(512, 512)):
    d = np.zeros(shape, np.int32)
    if len(events):
        r = np.clip(np.round(events[:, C["row"]]).astype(int), 0, shape[0] - 1)
        c = np.clip(np.round(events[:, C["col"]]).astype(int), 0, shape[1] - 1)
        np.add.at(d, (r, c), 1)
    return d


def _matlab_colon(lo, step, hi):
    """MATLAB's ``lo:step:hi``."""
    if not step > 0 or hi < lo:
        return np.array([lo], float)
    return lo + step * np.arange(int(np.floor((hi - lo) / step + 1e-10)) + 1)


def _matlab_edges(values, step):
    """fig_show_v7_4.m's 2D-histogram edges: [min-step, min:step:max, max+step].

    The last bin runs from the last multiple of ``step`` to max+step, so it is
    wider than the others; hist2d counts it that way and so does this.
    """
    lo, hi = float(np.min(values)), float(np.max(values))
    return np.r_[lo - step, _matlab_colon(lo, step, hi), hi + step]


def _hist2d(rows, cols, row_edges, col_edges):
    """hist2d.m's counts: rows in (lower, upper], columns in [lower, upper).

    np.histogram2d closes every bin on the left instead, so an event sitting
    exactly on a row edge -- the minimum intensity is one -- lands one row
    over, and the peak cell of rz50's panel 7 came out one count above s3's.
    """
    r = np.searchsorted(row_edges, rows, side="left") - 1
    c = np.searchsorted(col_edges, cols, side="right") - 1
    nr, nc = len(row_edges) - 1, len(col_edges) - 1
    keep = (r >= 0) & (r < nr) & (c >= 0) & (c < nc)
    return np.bincount(r[keep] * nc + c[keep],
                       minlength=nr * nc).reshape(nr, nc).astype(float)


def _pcolor_vertices(edges):
    """The vertices Plot2dHist.m hands to pcolor: the bin *centres*.

    rMin+d/2 : d : rMax-d/2, d the first bin's width. pcolor then paints the
    cell between two centres with the count of the lower one and drops the
    last row and column, so every count is drawn half a bin up and right of
    its bin; drawn the same way here, as the comparison is with s3's figure.
    """
    d = edges[1] - edges[0]
    return _matlab_colon(edges[0] + d / 2, d, edges[-1] - d / 2)


def _pcolor_span(edges):
    """The range Plot2dHist.m plus axis image / axis tight actually shows.

    The pcolor surface runs from the first to the last bin centre and
    fig_show_v7_4.m fits the axes to it. Read off s3's saved rz50 Fig.1:
    x 62.8..54362.8 nm for positions 212.8..54264 nm in 300 nm bins.
    """
    c = _pcolor_vertices(edges)
    return float(c[0]), float(c[-1])


def _tight(values):
    """``axis tight``: the data's own [min, max]."""
    lo, hi = float(np.min(values)), float(np.max(values))
    if hi <= lo:
        lo, hi = lo - 0.5, hi + 0.5
    return lo, hi


def _matlab_auto_limits(lo, hi, max_ticks=6, max_padding=1 / 3):
    """MATLAB's tick-aligned automatic limits on Fig.1's panels.

    Take the finest 1/2/5 x 10^n step whose outward-rounded range holds at
    most ``max_ticks`` ticks without padding the data by more than a third;
    round both ends out to it. Failing that, keep the data's own range and
    round out only the ends that do not add a tick past the limit -- which is
    why s3's 'spots vs time' runs 0..67577.7, ticked every 2x10^4, rather
    than to 80000. Every auto-scaled axis of s3's rz50 Fig.1 (sgm0, sgm100)
    comes out as MATLAB drew it on a ~1280-px-wide window; MATLAB picks its
    ticks from the window size, so a much larger window rounds differently.
    """
    lo, hi = float(lo), float(hi)
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return lo, hi
    if hi <= lo:
        lo, hi = lo - 0.5, hi + 0.5
    for step in _nice_steps(hi - lo):
        a = np.floor(lo / step + 1e-9) * step
        b = np.ceil(hi / step - 1e-9) * step
        if round((b - a) / step) + 1 > max_ticks:
            continue
        if (b - a) - (hi - lo) <= max_padding * (hi - lo):
            return float(a), float(b)
        break
    for step in _nice_steps(hi - lo):
        if len(_ticks_within(lo, hi, step)) <= max_ticks:
            break
    a, b = lo, hi
    down = np.floor(lo / step + 1e-9) * step
    if len(_ticks_within(down, b, step)) <= max_ticks:
        a = down
    up = np.ceil(hi / step - 1e-9) * step
    if len(_ticks_within(a, up, step)) <= max_ticks:
        b = up
    return float(a), float(b)


def _matlab_numbins_edges(values, nbins):
    """The edges ``histogram(x, nbins)`` and ``histfit`` draw (histcounts' bin
    picker).

    MATLAB does not split [min, max] evenly: the left edge sits on a round
    multiple at or below min, and the width is min..max over nbins rounded up
    at the finest decimal that still keeps max inside the last bin. For rz50's
    analysis frames 1..67577 in 68578 bins that is 0.9 + k * 0.9854, which is
    what s3's histogram has.
    """
    xmin, xmax = float(np.min(values)), float(np.max(values))
    nbins = max(int(nbins), 1)
    if xmax <= xmin:
        return xmin - 0.5 + np.arange(nbins + 1) / nbins
    raw = (xmax - xmin) / nbins
    p = 10.0 ** np.floor(np.log10(raw))
    width = p * np.floor(raw / p)
    left = min(width * np.floor(xmin / width), xmin)
    if nbins > 1:
        ll = (xmax - left) / nbins
        ul = (xmax - left) / (nbins - 1)
        p10 = 10.0 ** np.floor(np.log10(ul - ll))
        width = p10 * np.ceil(ll / p10)
    edges = left + width * np.arange(nbins + 1)
    edges[-1] = max(edges[-1], xmax)
    return edges


def _matlab_round(value):
    """MATLAB's round: halves go away from zero (Python's go to even)."""
    return float(np.sign(value) * np.floor(np.abs(value) + 0.5))


# MATLAB R2022b's defaults, read off s3's saved Fig.1
_MATLAB_BLUE = (0.0, 0.4470, 0.7410)       # first ColorOrder colour
_MATLAB_AXIS = (0.15, 0.15, 0.15)          # XColor / YColor
_MATLAB_FIGURE = (0.94, 0.94, 0.94)        # figure background
# parula, MATLAB's default colormap, rebuilt from 13 evenly spaced samples:
# MathWorks' own 256-entry table is not copied. Interpolating these stays
# within about 2/255 of it on average (19/255 at worst, in the orange bend).
_PARULA_SAMPLES = (
    (0.2422, 0.1504, 0.6603), (0.2760, 0.2395, 0.8785),
    (0.2780, 0.3556, 0.9777), (0.2021, 0.4788, 0.9911),
    (0.1540, 0.5902, 0.9218), (0.0899, 0.6837, 0.8550),
    (0.0704, 0.7457, 0.7258), (0.2380, 0.7901, 0.5658),
    (0.5044, 0.7993, 0.3480), (0.7858, 0.7573, 0.1598),
    (0.9871, 0.7348, 0.2438), (0.9700, 0.8576, 0.1673),
    (0.9769, 0.9839, 0.0805))
# Layout, in inches. s3's subplot(3,3) on a maximised wide window centres
# each square axes in a much wider slot and leaves big gaps between the
# columns; here the same nine axes are packed closer (operator request
# 2026-10-16). Box, gaps and margins: the first column's gap also holds its
# colorbar, the rows' gaps hold the tick labels, label and next title.
_FIG1_BOX = 2.3
_FIG1_GAP_X = (1.2, 0.95)
_FIG1_GAP_Y = 0.85
_FIG1_MARGIN = (0.8, 0.35, 0.55, 0.5)       # left, right, top, bottom
_FIG1_SIZE = (_FIG1_MARGIN[0] + 3 * _FIG1_BOX + sum(_FIG1_GAP_X)
              + _FIG1_MARGIN[1],
              _FIG1_MARGIN[2] + 3 * _FIG1_BOX + 2 * _FIG1_GAP_Y
              + _FIG1_MARGIN[3])
_FIG1_DPI = 144


def _parula():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("parula", _PARULA_SAMPLES, N=256)


def _matlab_formatter(colorbar=False):
    """MATLAB's tick labels: %g-style numbers under :func:`_matlab_exponent`'s
    x10^n multiplier (safi_matlab_ticks.MatlabFormatter)."""
    return MatlabFormatter(colorbar)


def _matlab_axes(fig, row, col):
    """Panel (row, col) of the 3x3 grid, styled like MATLAB's default axes."""
    w, h = _FIG1_SIZE
    left = _FIG1_MARGIN[0] + col * _FIG1_BOX + sum(_FIG1_GAP_X[:col])
    bottom = h - _FIG1_MARGIN[2] - (row + 1) * _FIG1_BOX - row * _FIG1_GAP_Y
    return _matlab_style(fig.add_axes([left / w, bottom / h,
                                       _FIG1_BOX / w, _FIG1_BOX / h]))


def _matlab_style(a):
    """MATLAB's default axes look: white box on all four sides, 0.5 pt dark
    grey lines, ticks inward on every side, 10 pt dark grey labels."""
    a.set_facecolor("white")
    for spine in a.spines.values():
        spine.set_color(_MATLAB_AXIS)
        spine.set_linewidth(0.5)
    # MATLAB sets its labels closer in than matplotlib's default padding;
    # with the default the second row's titles ran into the first row's labels
    a.tick_params(which="both", direction="in", top=True, right=True,
                  length=1.5, width=0.5, pad=2, color=_MATLAB_AXIS,
                  labelcolor=_MATLAB_AXIS, labelsize=10)
    a.xaxis.label.set_color(_MATLAB_AXIS)
    a.yaxis.label.set_color(_MATLAB_AXIS)
    return a


def _matlab_label(a, title, xlabel, ylabel, title_fs):
    # y fixed: matplotlib would otherwise lift the title clear of the y
    # axis's x10^n, into the row above; MATLAB leaves the two overlapping
    a.set_title(title, fontsize=title_fs, fontweight="normal", color="black",
                pad=3, y=1.0)
    a.set_xlabel(xlabel, fontsize=11, labelpad=1)
    a.set_ylabel(ylabel, fontsize=11, labelpad=1)


def _matlab_dots(a, x, y, matlab_size=6.0, color=_MATLAB_BLUE, alpha=None):
    """``plot(x, y, '.', 'MarkerSize', matlab_size)`` at MATLAB's physical size.

    MATLAB draws its point marker a third of MarkerSize across, and nothing
    smaller than 0.78 pt (one 96-dpi pixel): measured off R2026a's
    exportgraphics at 144 dpi, the default 6 is a 2.02 pt dot and 0.0001
    the 0.78 pt floor (2026-10-17). matplotlib's point is half its ms across
    plus a 1 pt edge by default, so the same dot is ms = twice that diameter,
    edge off. The MATLAB value rides along for the .fig rebuild. ``color``
    and ``alpha`` for the near-sample highlight (D-059); MATLAB blue, opaque,
    otherwise.
    """
    diameter = max(float(matlab_size) / 3.0, 0.78)
    line, = a.plot(x, y, ".", ms=2.0 * diameter, mew=0.0, color=color,
                   alpha=alpha, linestyle="none")
    line.matlab_markersize = float(matlab_size)
    return line


def _matlab_set_ticks(a, max_x, max_y, lift_title=True):
    """MATLAB's tick values and labels on the limits the axes already has.

    These are the counts MATLAB chose in s3's window, read off the operator's
    screen: five x ticks under the axis-image panels (1, 2, 4), four under the
    axis-square ones, and six up every y axis. They are kept fixed rather
    than derived from this figure's box size, so the ticks match s3's.

    ``lift_title`` moves the title clear of a y axis's x10^n multiplier, which
    the nine-panel grid needs. Fig.3 and Fig.4 are 560x420 windows with no
    room above the box -- lifted, their titles left the picture -- so there
    it stays put, as in MATLAB; centred, it does not reach the multiplier.
    """
    for axis, lim, most in ((a.xaxis, a.get_xlim(), max_x),
                            (a.yaxis, a.get_ylim(), max_y)):
        lo, hi = sorted(lim)
        ticks = _matlab_ticks(lo, hi, most)
        # fixed ticks as before; the budget lets the live viewer re-tick a zoom
        axis.set_major_locator(MatlabTicks(ticks, most))
        axis.set_major_formatter(_matlab_formatter())
    # A y axis with a x10^n multiplier prints it above the top-left corner,
    # where a long title would run over it; lift the title clear (MATLAB lets
    # them overlap, which in this tighter grid made panels 1, 2, 7 unreadable)
    if lift_title and _matlab_exponent(ticks):
        a.title.set_y(1.11)


def _matlab_colorbar(fig, a, mappable, clim, max_ticks=6):
    """``colorbar`` eastoutside: beside the plot box, 9 pt ticks."""
    from matplotlib.ticker import FixedLocator
    cax = a.inset_axes([1.06, 0.0, 0.08, 1.0])
    bar = fig.colorbar(mappable, cax=cax)
    bar.outline.set_edgecolor(_MATLAB_AXIS)
    bar.outline.set_linewidth(0.5)
    cax.tick_params(direction="in", length=1.5, width=0.5, color=_MATLAB_AXIS,
                    labelcolor=_MATLAB_AXIS, labelsize=9)
    cax.yaxis.set_major_locator(
        FixedLocator(_matlab_ticks(clim[0], clim[1], max_ticks)))
    cax.yaxis.set_major_formatter(_matlab_formatter(colorbar=True))
    return bar


def _histfit_gamma(ax, values, edges):
    """The red curve of ``histfit(x, nbins, 'gamma')``.

    histfit fits a two-parameter gamma (shape, scale; location 0) by maximum
    likelihood, evaluates it at 100 points between its 0.135 % and 99.865 %
    quantiles and scales the pdf by N * bin width so it sits on the counts;
    red, 2 pt. Gamma needs x > 0, and a localisation error always is, so
    anything else is left out of the fit. Drawn only when there are enough
    points for the fit to mean anything.
    """
    values = np.asarray(values, float)
    values = values[np.isfinite(values) & (values > 0)]
    if len(values) < 10:
        return
    try:
        from scipy import stats
        shape, _loc, scale = stats.gamma.fit(values, floc=0)
    except (RuntimeError, ValueError):
        return
    q0, q1 = stats.gamma.ppf([0.0013499, 0.99865], shape, scale=scale)
    xs = np.linspace(q0, q1, 100)
    ax.plot(xs, stats.gamma.pdf(xs, shape, scale=scale) * len(values)
            * (edges[1] - edges[0]), color=(1.0, 0.0, 0.0), lw=2)


def render(events, name, suffix="", k=None):
    """Super-resolution image using the configured rendering method.

    Not saved into the product: this is a picture, and its parameters
    are presentation. Changing the render pixel must not invalidate the event
    table it was drawn from. Named with the threshold, as Fig.1 is: without
    it each k of a sweep overwrote the last one's image (D-049).
    """
    px = float(cfg.get("recon_px_nm"))
    # the full camera field, so two datasets land on the same canvas
    fov = np.array([0.0, 0.0, 512.0 * sd.PIXEL_NM, 512.0 * sd.PIXEL_NM])
    err = np.hypot(events[:, C["err_x_nm"]], events[:, C["err_y_nm"]]) / np.sqrt(2)
    try:
        img, info = safi_recon.reconstruct(
            events[:, C["x_nm"]], events[:, C["y_nm"]], err, px,
            mode=str(cfg.get("recon_mode")),
            fixed_sigma_nm=float(cfg.get("recon_fixed_sigma_nm")),
            extent=tuple(fov))
    except MemoryError as e:
        print(f"  ⚠ 未出超分辨图：{e}")
        return
    threshold = "" if k is None else f"_th{k:g}"
    out = os.path.join(store.figure_dir("step3", OUT, name),
                       f"recon_{name}{suffix}{threshold}.png")
    safi_recon.plot(out, img, info, title=f"{name}  super-resolution",
                    pixel_nm=sd.PIXEL_NM, hist_img=density_map(events))
    print(f"  超分辨图 {info['shape'][0]}×{info['shape'][1]} @ {px:g} nm/px"
          f"（定位精度中位 {np.median(err):.0f} nm）→ {os.path.basename(out)}")


def _sample_std(values):
    """MATLAB normfit's sigma: the N-1 standard deviation, NaN below 2 points."""
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    return float(np.std(values, ddof=1)) if len(values) > 1 else float("nan")


def _fit_gauss1(x, y):
    """``iQ_fitGauss1.m`` -- MATLAB's gauss1 fit, bounds and fallback included.

    Model ``a*exp(-((x-b)/c)^2)``. The bounds are what matter: the centre is
    held inside ``[min(x), max(x)]``. A sigma_x histogram is usually cut at
    its mode by the sigma filter's lower limit, so it falls away from the
    first bin with no interior peak; unbounded, the fit chases the centre off
    to minus infinity and never converges (measured on pd-tio2/ar50: 5000
    evaluations, no result, no red curve), while MATLAB pins it to the edge.
    If the bounded fit still fails MATLAB draws its starting guess, and so
    does this. Returns NaNs only when there are fewer than three points.
    """
    x = np.asarray(x, float).ravel()
    y = np.asarray(y, float).ravel()
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 3:
        return float("nan"), float("nan"), float("nan")
    span = float(x.max() - x.min())
    tiny = np.finfo(float).eps
    ymax = float(y.max())
    p0 = [ymax, float(x[int(np.argmax(y))]), max(span / 4.0, tiny)]
    lower = [0.0, float(x.min()), span / 1000.0]
    upper = [10.0 * max(ymax, tiny), float(x.max()), 10.0 * span]
    # curve_fit refuses a start that sits exactly on a bound
    p0 = [min(max(p, lo), hi) for p, lo, hi in zip(p0, lower, upper)]
    try:
        from scipy.optimize import curve_fit
        p, _ = curve_fit(lambda xx, a, b, c: a * np.exp(-((xx - b) / c) ** 2),
                         x, y, p0=p0, bounds=(lower, upper), maxfev=5000)
    except (RuntimeError, ValueError):
        p = p0
    return float(p[0]), float(p[1]), float(p[2])


def nine_panel(events, name, k, suffix="", sigma_lo=None, start=None,
               n_frames=None):
    """Fig.1 of one pass, saved beside the dataset (see nine_panel_figure)."""
    fig = nine_panel_figure(events, sigma_lo=sigma_lo, start=start,
                            n_frames=n_frames)
    safi_figures.save_figure(
        fig, os.path.join(store.figure_dir("step3", OUT, name),
                          f"Fig.1_all_{name}{suffix}_th{k:g}.png"),
        dpi=_FIG1_DPI, matlab_data=True)
    plt.close(fig)


def nine_panel_figure(events, sigma_lo=None, start=None, n_frames=None):
    """The diagnostic panel set from fig_show_v7_4.m, drawn as MATLAB draws it.

    ``sigma_lo`` is the sigma lower bound of the pass being drawn -- 0 for the
    sgm0 QC pass, 100 for the sgm100 pass. It has to come from the caller: the
    global ``sigma_min`` is 100 for both, so reading it here drew the sgm0
    figure with everything below 100 nm cut off the axis.

    Operator request 2026-10-16: ranges, colours and drawing details as in
    s3's own Fig.1 (R2022b; styles and ranges read off its saved .fig, tick
    counts off its window on screen). The 2D histograms 1/4/7 are pcolor on
    bin centres in parula with a 0..max colour scale, run first to last
    centre; the scatter plots 2/8 and panel 9 are tight to the data; panel
    5's x is the pass's [sigma lower, sigma upper]; the other axes round
    outwards like MATLAB's automatic limits. Mean and std sit where s3's
    text() puts them.

    ``start`` is the first analysed frame; it turns frame numbers into s3's
    analysis-frame index for panel 3. ``n_frames`` is the movie's length, the
    num_frame_read that sets panel 3's bin count. Without them panel 3 bins
    the frames it is given, one bin per frame.

    Returns the figure; 2c saves it (nine_panel), the 2c preview shows it.
    """
    g = events
    parula = _parula()
    fig = plt.figure(figsize=_FIG1_SIZE, facecolor=_MATLAB_FIGURE)
    sigma_x = r"$\sigma_\mathrm{x}$"
    sigma_y = r"$\sigma_\mathrm{y}$"

    # 1 -- hist2d([y,x]) in step_size1 bins, Plot2dHist, axis ij / image
    a = _matlab_axes(fig, 0, 0)
    x, y = g[:, C["x_nm"]], g[:, C["y_nm"]]
    xy = np.isfinite(x) & np.isfinite(y)
    x, y = x[xy], y[xy]
    if len(x):
        xe, ye = _matlab_edges(x, STEP_SIZE1), _matlab_edges(y, STEP_SIZE1)
        h = _hist2d(y, x, ye, xe)
        xc, yc = _pcolor_vertices(xe), _pcolor_vertices(ye)
        clim = (h.min(), max(h.max(), h.min() + 1))
        mesh = a.pcolormesh(xc, yc, h[:len(yc) - 1, :len(xc) - 1],
                            cmap=parula, vmin=clim[0], vmax=clim[1])
        a.set_xlim(xc[0], xc[-1])
        a.set_ylim(yc[-1], yc[0])                       # axis ij
        a.set_aspect("equal")
        _matlab_colorbar(fig, a, mesh, clim)
    _matlab_label(a, f"2D histogram, pixel size = {STEP_SIZE1:g} nm",
                  "X (nm)", "Y (nm)", 11)
    _matlab_set_ticks(a, 5, 6)

    # 2 -- plot(x, y, '.', 'MarkerSize', 0.0001); axis ij; axis image
    a = _matlab_axes(fig, 0, 1)
    _matlab_dots(a, x, y, 0.0001)
    if len(x):
        a.set_xlim(*_tight(x))
        lo, hi = _tight(y)
        a.set_ylim(hi, lo)
        a.set_aspect("equal")
    _matlab_label(a, "2D scatter plot of spot positions", "x (nm)", "y (nm)",
                  12)
    _matlab_set_ticks(a, 5, 6)

    # 3 -- histogram(frame_in, num_frame_read - 1000); axis square. s3's
    # column 12 is the analysis frame (1 = first analysed); fig_show_v7_4.m:
    # 198-200 takes 1000 off the bin count whenever any background is
    # subtracted. Each bar is narrower than a pixel and MATLAB's black bar
    # edges are what make the profile read as solid -- so it is drawn as one
    # black step area, the same picture: ~67 000 bar patches took about two
    # minutes to build and render on rz50. Snapped to the pixel grid, as each
    # bar was: unsnapped, a one-bin spike straddles two pixel columns (rz50:
    # 0.4% of pixels differed from the bars; snapped, 0.03%). Added without
    # add_patch, which walks the outline segment by segment for the data
    # limits -- 8 s for 67 577 bins, and the limits are set explicitly below.
    # The .fig export still gets the bars as MATLAB draws them (blue at 0.6,
    # black 0.5 pt edges).
    a = _matlab_axes(fig, 0, 2)
    fr = g[:, C["frame"]].astype(float)
    fr = fr[np.isfinite(fr)]
    if start is not None:
        fr = fr - float(start) + 1.0
    if len(fr):
        if n_frames:
            nbins = int(n_frames) - (1000 if cfg.get("bkg_mode") != "none" else 0)
        else:
            nbins = int(fr.max() - fr.min()) + 1
        edges = _matlab_numbins_edges(fr, max(nbins, 1))
        counts = np.histogram(fr, bins=edges)[0].astype(float)
        area = StepPatch(counts, edges, baseline=0.0, fill=True,
                         facecolor="black", edgecolor="black", linewidth=0.5,
                         rasterized=True, snap=True)
        a.add_artist(area)
        a.update_datalim([(edges[0], 0.0), (edges[-1], counts.max())])
        area.matlab_hist = {"color": _MATLAB_BLUE, "alpha": 0.6,
                            "edge": (0.0, 0.0, 0.0), "lw": 0.5}
        a.set_xlim(*_matlab_auto_limits(edges[0], edges[-1], 4))
        a.set_ylim(*_matlab_auto_limits(0.0, counts.max(), 6))
    a.set_box_aspect(1)
    _matlab_label(a, "spots vs time", "frame index #", "event counts", 12)
    _matlab_set_ticks(a, 4, 6)

    # 4 -- separate step_pixel_size edges per axis, Plot2dHist, axis image
    a = _matlab_axes(fig, 1, 0)
    sx = g[:, C["sigma_x_nm"]]
    sy = g[:, C["sigma_y_nm"]]
    both = np.isfinite(sx) & np.isfinite(sy)
    if both.any():
        sxe = _matlab_edges(sx[both], STEP_PX)
        sye = _matlab_edges(sy[both], STEP_PX)
        h = _hist2d(sy[both], sx[both], sye, sxe)
        xc, yc = _pcolor_vertices(sxe), _pcolor_vertices(sye)
        clim = (h.min(), max(h.max(), h.min() + 1))
        mesh = a.pcolormesh(xc, yc, h[:len(yc) - 1, :len(xc) - 1],
                            cmap=parula, vmin=clim[0], vmax=clim[1])
        a.set_xlim(xc[0], xc[-1])
        a.set_ylim(yc[0], yc[-1])
        a.set_aspect("equal")
        _matlab_colorbar(fig, a, mesh, clim)
    _matlab_label(a, "2D histogram", f"{sigma_x} (nm)", f"{sigma_y} (nm)", 11)
    _matlab_set_ticks(a, 5, 6)

    # 5 -- [A,B] = hist(sigma_x, 50); bar(B, A): 50 bins over [min, max],
    # bars 0.8 of their spacing wide. Finite values only: the TS branch
    # writes NaN for a quantity it could not compute (V3.1), and one NaN
    # makes hist() raise and loses the figure.
    a = _matlab_axes(fig, 1, 1)
    sx_f = sx[np.isfinite(sx)]
    # FIL(2,1) is the *pass's* lower bound (s3 overwrites it per sgm_flt row);
    # FIL(3,1) is the global upper bound, which sgm_flt never changes
    sgm_lo = (float(cfg.get("sigma_min")) if sigma_lo is None
              else float(sigma_lo))
    sgm_hi = float(cfg.get("sigma_max"))
    if len(sx_f):
        counts, edges = np.histogram(sx_f, bins=50)
        centres = 0.5 * (edges[:-1] + edges[1:])
        a.bar(centres, counts, width=0.8 * (edges[1] - edges[0]),
              color=_MATLAB_BLUE, edgecolor="black", linewidth=0.5)
        # s3's fit_max: a Gaussian fitted to the sigma_x histogram below it,
        # red, 1.2 pt. Presentation only -- it does not feed the filter.
        fit_max = float(cfg.get("fit_max"))
        vals = sx_f[sx_f < fit_max]
        # fig_show_v7_4.m:232 -- the fit's own bin count scales the 50 bins by
        # how much of the sigma window lies below fit_max
        fit_bins = (int(round((fit_max - sgm_lo) / (sgm_hi - sgm_lo) * 50))
                    if sgm_hi > sgm_lo else 50)
        if fit_max > 0 and len(vals) > 20 and fit_bins >= 3:
            fit_counts, fit_edges = np.histogram(vals, bins=fit_bins)
            fit_centres = 0.5 * (fit_edges[:-1] + fit_edges[1:])
            ga, gb, gc = _fit_gauss1(fit_centres, fit_counts)
            if np.isfinite(ga):
                xs = np.linspace(fit_centres.min(), fit_centres.max(), 200)
                a.plot(xs, ga * np.exp(-((xs - gb) / gc) ** 2),
                       color=(1.0, 0.0, 0.0), lw=1.2)
        # xlim([FIL(2,1), FIL(3,1)]), so the sgm100 axis starts at 100. This
        # replaces the shared 0-based axis of 2026-09-26.
        if sgm_hi > sgm_lo:
            a.set_xlim(sgm_lo, sgm_hi)
        a.set_ylim(*_matlab_auto_limits(0.0, max(
            [float(counts.max())]
            + [float(np.max(line.get_ydata())) for line in a.lines]), 6))
        # normfit's sigma is the N-1 standard deviation; numpy's default is N
        a.text(centres.max() / 2, counts.max() / 1.5,
               f"Mean: {_matlab_round(sx_f.mean()):.0f} nm\n"
               f"Std dev: {_matlab_round(_sample_std(sx_f)):.0f} nm",
               fontsize=10, ha="left", va="center")
    a.set_box_aspect(1)
    _matlab_label(a, f"histogram of {sigma_x}", f"{sigma_x} (nm)",
                  "No. of molecules", 12)
    _matlab_set_ticks(a, 4, 6)

    # 6 -- histfit(Err_x, 100, 'gamma'): histcounts' round bin edges (0, 1,
    # ..., 100 nm on rz50), not hist's even split of [min, max]. The error
    # values pile up in one narrow spike, and where an edge falls decides how
    # tall that bar is (264016 in s3's figure, 347674 with an even split).
    a = _matlab_axes(fig, 1, 2)
    ex = g[:, C["err_x_nm"]]
    ex = ex[np.isfinite(ex)]
    if len(ex):
        edges = _matlab_numbins_edges(ex, 100)
        counts, _ = np.histogram(ex, bins=edges)
        a.bar(0.5 * (edges[:-1] + edges[1:]), counts, width=edges[1] - edges[0],
              color=_MATLAB_BLUE, edgecolor="black", linewidth=0.5)
        _histfit_gamma(a, ex, edges)
        a.set_xlim(*_matlab_auto_limits(edges[0], edges[-1], 4))
        a.set_ylim(*_matlab_auto_limits(0.0, max(
            [float(counts.max())]
            + [float(np.max(line.get_ydata())) for line in a.lines]), 6))
        # the text goes by hist(Err_x, 100), not by histfit's bins
        tc, te = np.histogram(ex, bins=100)
        a.text(0.5 * (te[-2] + te[-1]) / 2, tc.max() / 1.5,
               f"Mean: {_matlab_round(ex.mean()):.0f} nm\n"
               f"Std dev: {_matlab_round(_sample_std(ex)):.0f} nm",
               fontsize=10, ha="left", va="center")
    a.set_box_aspect(1)
    _matlab_label(a, "histogram of Error x", "Error x (nm)",
                  "No. of molecules", 12)
    _matlab_set_ticks(a, 4, 6)

    it = g[:, C["intensity"]]
    # finite pairs only: one NaN intensity used to make the bin range NaN,
    # hist2d then raised, and the whole nine-panel figure -- every panel, not
    # just 7 and 8 -- was lost
    pair = np.isfinite(sx) & np.isfinite(it)
    sx_p, it_p = sx[pair], it[pair]

    # 7 -- sigma in step_pixel_size bins, intensity in bins of
    # range(I) / (range(sigma)/10), i.e. about as many bins as sigma has;
    # no clipping; axis tight to the pcolor surface, then axis square
    a = _matlab_axes(fig, 2, 0)
    if len(sx_p):
        s_rng = float(sx_p.max() - sx_p.min())
        i_rng = float(it_p.max() - it_p.min())
        ibin = (i_rng / (s_rng / 10.0) if s_rng > 0 and i_rng > 0
                else max(i_rng / 50.0, 1.0))
        se, ie = _matlab_edges(sx_p, STEP_PX), _matlab_edges(it_p, ibin)
        h = _hist2d(it_p, sx_p, ie, se)
        xc, yc = _pcolor_vertices(se), _pcolor_vertices(ie)
        clim = (h.min(), max(h.max(), h.min() + 1))
        mesh = a.pcolormesh(xc, yc, h[:len(yc) - 1, :len(xc) - 1],
                            cmap=parula, vmin=clim[0], vmax=clim[1])
        a.set_xlim(xc[0], xc[-1])
        a.set_ylim(yc[0], yc[-1])
        _matlab_colorbar(fig, a, mesh, clim)
    a.set_box_aspect(1)
    _matlab_label(a, f"2D histogram of intensity vs {sigma_x}",
                  f"{sigma_x} (nm)", "intensity (counts)", 11)
    _matlab_set_ticks(a, 4, 6)

    # 8 -- plot(sigma_x, intensity, '.'); axis tight (overrides its ylim)
    a = _matlab_axes(fig, 2, 1)
    _matlab_dots(a, sx_p, it_p)
    if len(sx_p):
        a.set_xlim(*_tight(sx_p))
        a.set_ylim(*_tight(it_p))
    a.set_box_aspect(1)
    _matlab_label(a, f"intensity v.s. {sigma_x}", f"{sigma_x} (nm)",
                  "intensity (counts)", 12)
    _matlab_set_ticks(a, 4, 6)

    # 9 -- hist(intensity, 100): full range, no clipping (clipping at the
    # 99.5th percentile used to move the tail into the last bin and draw a
    # spike the data does not contain). hist's bars take the colormap's first
    # colour; axis tight: x is the data's range, y runs to the tallest bar.
    a = _matlab_axes(fig, 2, 2)
    it_f = it[np.isfinite(it)]
    if len(it_f):
        counts, edges, _ = a.hist(it_f, bins=100, facecolor=parula(0.0),
                                  edgecolor=_MATLAB_AXIS, linewidth=0.5)
        a.set_xlim(*_tight(it_f))
        a.set_ylim(0.0, max(float(counts.max()), 1.0))
        a.text(0.5 * (edges[-2] + edges[-1]) / 2.5, counts.max() / 1.5,
               f"Mean: {_matlab_round(it_f.mean()):.0f} \n"
               f"Std dev: {_matlab_round(_sample_std(it_f)):.0f}",
               fontsize=10, ha="left", va="center")
    a.set_box_aspect(1)
    _matlab_label(a, "histogram of intensity", "intensity (counts)",
                  "No.of molecules", 12)
    _matlab_set_ticks(a, 4, 6)
    return fig


def save_drift_diagnostic(dataset, movie, detail, status, message=""):
    arrays = {
        "status": np.array(status),
        "message": np.array(message),
        "roi_centres_px": np.asarray(detail.get("roi_centres", []), float),
        "sample_frames": np.asarray(detail.get("samples", []), float),
        "per_roi_drift_px": np.asarray(detail.get("per_roi", []), float),
        "final_sampled_drift_px": np.asarray(detail.get("measured", []), float),
        "roi_valid": np.asarray(detail.get("roi_valid", []), bool),
        "roi_reasons": np.asarray(detail.get("roi_reasons", []), dtype="U128"),
        "roi_residual_px": np.asarray(detail.get("roi_residual_px", []), float),
        "max_disagreement_px": np.array(
            detail.get("max_disagreement_px", np.nan)),
    }
    return store.save("step3b", f"drift_diagnostic_{dataset}", arrays,
                      movie=movie, dataset=dataset)


def _drift_range(ds, movie):
    """The drift pass covers the analysis window, clamped like the detector."""
    lo, hi = sio.frame_range(int(movie["n_frames"]), START, STOP)
    if cfg.get("bkg_mode") == "insitu":
        available = (int(movie["n_frames"]) - safi_run.BKG_FWD
                     - safi_run.BKG_BACK)
        if available < 2:
            raise ValueError(f"{ds}: 扣掉背景窗口后没有可分析的帧")
        lo = max(lo, safi_run.BKG_BACK)
        hi = min(hi, int(movie["n_frames"]) - safi_run.BKG_FWD)
        if hi <= lo:
            raise ValueError(f"{ds}: 扣掉背景窗口后没有可分析的帧")
    return lo, hi


def _drift_members(detail):
    detail = detail or {}
    return {
        "drift_roi_centres_px": np.asarray(detail.get("roi_centres", []), float),
        "drift_roi_valid": np.asarray(detail.get("roi_valid", []), bool),
        "drift_max_disagreement_px": np.array(
            detail.get("max_disagreement_px", np.nan)),
    }


def _empty_drift_members():
    return {
        "drift_roi_centres_px": np.empty((0, 2), float),
        "drift_roi_valid": np.empty((0,), bool),
        "drift_max_disagreement_px": np.array(np.nan),
    }


def save_drift_product(ds, movie, drift, detail, markers, start, stop):
    """2b's one output: the drift table, standalone like s2's DFT_dr_ave_all."""
    arrays = {
        "drift": np.asarray(drift, float),
        "start": int(start), "stop": int(stop),
        "method": np.array(str(cfg.get("drift_method"))),
        "markers": (np.asarray(markers, float).reshape(-1, 2)
                    if markers is not None else np.empty((0, 2))),
    }
    arrays.update(_drift_members(detail))
    return store.save("step3b", f"drift_{ds}", arrays, movie=movie, dataset=ds)


def measure_drift(ds, folder, movie):
    """Measure once and persist. Returns the table dict, or None when rejected."""
    safi_drift.preflight_marker_config(folder, ds)
    lo, hi = _drift_range(ds, movie)
    drift_path = os.path.join(store.figure_dir("step3b", OUT, ds),
                              f"drift_{ds}.png")
    try:
        drift, markers, detail = safi_drift.measure(
            folder, lo, hi, sd.PIXEL_NM, fig_path=drift_path, dataset=ds)
    except safi_drift.DriftConsensusError as exc:
        p = save_drift_diagnostic(ds, movie, exc.detail, "rejected", str(exc))
        try:
            safi_drift.plot_drift(
                drift_path, None, lo, sd.PIXEL_NM,
                str(cfg.get("drift_method")), detail=exc.detail,
                image=exc.detail.get("reference_image"))
        except Exception as plot_exc:
            print(f"  ⚠ 漂移诊断图无法保存：{plot_exc}")
        print(f"  漂移一致性未通过：{exc}")
        for index, (valid, reason) in enumerate(zip(
                exc.detail.get("roi_valid", []),
                exc.detail.get("roi_reasons", [])), 1):
            if not valid:
                print(f"    ROI {index}: {reason or '未通过一致性检查'}")
        print(f"  → {os.path.basename(p)}")
        return None
    save_drift_diagnostic(ds, movie, detail, "ok")
    path = save_drift_product(ds, movie, drift, detail, markers, lo, hi)
    print(f"  → 漂移表 {os.path.basename(path)}（帧 {lo}-{hi}）")
    return {"drift": drift, "start": lo, "stop": hi,
            "markers": markers, "detail": detail}


def load_drift_table(ds, movie, span):
    """2c applies 2b's table. The table must cover the fitted frame range."""
    z, _meta = store.load("step3b", f"drift_{ds}", movie=movie, dataset=ds)
    with z:
        drift = np.asarray(z["drift"], float)
        lo, hi = int(z["start"]), int(z["stop"])
        members = {key: np.asarray(z[key]) for key in
                   ("drift_roi_centres_px", "drift_roi_valid",
                    "drift_max_disagreement_px")}
    if lo > span[0] or hi < span[1]:
        raise ValueError(
            f"{ds}: 1b 漂移表只覆盖帧 {lo}-{hi}，小于 1a 定位范围 "
            f"{span[0]}-{span[1]}；请用当前帧范围重跑 1b")
    return drift, lo, members


def reference_image(ds):
    """The mask Fig.2 of ``ds`` is drawn over, checked: ``(path, how)``.

    mask.tif is the optical image MATLAB s3 and 2c draw Fig.2 over; it is
    never a filter. It is the one chosen on the data page, else mask.tif /
    mask.tiff / mask.png in the movie folder (safi_store.reference_image).
    With neither, 2c stops before loading anything and says so -- unless the
    operator chose at launch to go without (``no_mask_datasets``, D-039):
    then ``("", "")``, and Fig.2 is drawn over a blank field. Until 2026-10-25
    it averaged the first 100 frames into a mask.tif of its own, which the
    operator did not want (D-035).
    """
    path, how = store.reference_image(ds)
    if not how and ds in (cfg.get("no_mask_datasets") or []):
        return "", ""
    problem = store.reference_image_problem(ds)
    if problem:
        fix = ("在数据页「一键选择 mask」换一张，或清除全局 mask" if how == "global" else
               "请把 mask.tif 放进影片文件夹后在数据页重新扫描，或在数据页「编辑所选」里"
               "选择一张、用「一键选择 mask」给全部数据集选一张")
        raise ValueError(problem + "。1c 的图 2 要叠在它上面：" + fix
                         + ("" if how else "；在面板运行 1c 时也可以选择不用 mask"))
    return path, how


def blank_reference(folder):
    """What Fig.2 is drawn over without a mask (D-039): a flat field the
    movie's size -- white under the dots, nothing under the density map."""
    return np.ones(sio.open_source(folder).shape[1:])


def load_reference_image(mask_path, folder):
    """The mask as Fig.2 draws it, and the first 12 hex digits of its SHA-256.

    ``folder`` is the movie the image has to match. Raises ValueError when
    the file is missing or of another size.
    """
    import io
    from PIL import Image
    if not os.path.isfile(mask_path):
        raise ValueError(f"1c 需要光学参考图：{mask_path}；与 MATLAB 一样用于叠加显示，不作为二值筛选。")
    # Read once, into memory. Pillow memory-maps an uncompressed TIFF, and the
    # map outlived this call once the figures were drawn (freed only by the
    # garbage collector) -- on Windows that kept mask.tif from being replaced
    # or deleted for as long.
    with open(mask_path, "rb") as stream:
        mask_bytes = stream.read()
    with Image.open(io.BytesIO(mask_bytes)) as image:
        reference = np.asarray(image).copy()
    expected_shape = sio.open_source(folder).shape[1:]
    if reference.shape[:2] != expected_shape:
        raise ValueError(f"光学参考图 {os.path.basename(mask_path)} 尺寸 {reference.shape[:2]} "
                         f"与影片 {expected_shape} 不同；不能正确叠加坐标。")
    mask_hash = hashlib.sha256(mask_bytes).hexdigest()[:12]
    # imshow takes one or three planes, as s3_v9_filter.m makes sure of too
    if reference.ndim == 3 and reference.shape[2] == 2:
        reference = reference[:, :, 0]
    elif reference.ndim == 3 and reference.shape[2] > 3:
        reference = reference[:, :, :3]
    return reference, mask_hash


def mask_shown(reference, brightness=None, contrast=None):
    """The mask as Fig.2 shows it: ``(image, black, white)`` for a grey imshow.

    MATLAB's imshow scales a grey image by its class range: 11-04's 16-bit
    bright-field mask, about 20000 counts, showed as 31 % grey with the rods
    barely there. The display range now comes from the mask itself, with
    ``fig2_mask_brightness`` and ``fig2_mask_contrast`` (D-045, D-046; see
    safi_mask_tone), so it is still a plain grey window -- the .fig rebuild
    reads the same one. Colour comes back scaled, 0..1; a flat field, such as
    the blank plate of a run without a mask (D-039), is shown as MATLAB shows it.
    """
    if brightness is None:
        brightness = float(cfg.get("fig2_mask_brightness"))
    if contrast is None:
        contrast = float(cfg.get("fig2_mask_contrast"))
    window = safi_mask_tone.display_range(reference, brightness, contrast)
    if window is None:
        top = (float(np.iinfo(reference.dtype).max)
               if np.issubdtype(reference.dtype, np.integer) else 1.0)
        return reference, 0.0, top
    if reference.ndim == 3:
        return safi_mask_tone.grey(reference, brightness, contrast), 0.0, 1.0
    return (reference, *window)


def fig2_overlay(reference, x_px, y_px, rois=None, marker_size=None,
                 brightness=None, contrast=None, outline=None, highlight=None):
    """Fig.2 -- imshow(im1); axis ij; hold on; plot(x/Pixel_x, y/Pixel_y, '.')

    ``x_px``/``y_px`` are flt_new's 1-based pixel columns 1 and 2. The
    analysis ROIs, when there are any, are outlined (outline only).
    ``marker_size`` is MATLAB's MarkerSize, ``fig2_marker_size`` by default;
    ``brightness`` and ``contrast`` the mask's, from the settings by default.
    ``outline`` is the near-sample region's edge, ``(x, y)`` from
    safi_sample_mask.outline, drawn in cyan (D-058/D-059). ``highlight`` is
    that region when only the picture picks the near events out
    (``sample_mode`` highlight): they are drawn red over the rest, which
    stay MATLAB blue but faint, and the two counts are written above.
    """
    if marker_size is None:
        marker_size = float(cfg.get("fig2_marker_size"))
    h_px, w_px = reference.shape[:2]
    fig = plt.figure(figsize=(488 / 96, 431 / 96), facecolor=_MATLAB_FIGURE)
    a = fig.add_axes([0.15, 0.1515, 0.6995, 0.7913])
    shown, black, white = mask_shown(reference, brightness, contrast)
    a.imshow(shown, cmap="gray", vmin=black, vmax=white, interpolation="nearest",
             extent=(0.5, w_px + 0.5, h_px + 0.5, 0.5))
    # at MATLAB's physical size for its MarkerSize. MATLAB's default 6 (2 pt)
    # covered 42 % of rz50's image -- the dots merged where events gather, the
    # very thing the figure is for -- so the default is smaller (D-036)
    if highlight is None:
        _matlab_dots(a, x_px, y_px, marker_size)
    else:
        x_px, y_px = np.asarray(x_px, float), np.asarray(y_px, float)
        near = safi_run.region_contains(highlight, y_px - 1.0, x_px - 1.0)
        _matlab_dots(a, x_px[~near], y_px[~near], marker_size,
                     alpha=safi_sample_mask.FAR_ALPHA)
        _matlab_dots(a, x_px[near], y_px[near], marker_size,
                     color=safi_sample_mask.NEAR_COLOUR)
        fig.text(0.15, 0.955, f"near sample (red): {int(near.sum()):,}    "
                              f"elsewhere: {int((~near).sum()):,}",
                 fontsize=7, ha="left", va="bottom", color=_MATLAB_AXIS)
    if rois:
        import safi_regional
        for roi in rois:
            corners = safi_regional.roi_polygon(roi)
            ring = np.vstack([corners, corners[:1]]) + 1.0     # 1-based like the dots
            a.plot(ring[:, 1], ring[:, 0], "-", color="yellow", lw=1.0)
    if outline is not None and len(outline[0]):
        a.plot(outline[0], outline[1], "-", color=safi_sample_mask.COLOUR,
               lw=safi_sample_mask.LINE_WIDTH)
    a.set_xlim(0.5, w_px + 0.5)
    a.set_ylim(h_px + 0.5, 0.5)
    a.set_axis_off()
    return fig


def _matlab_num2str(value):
    """MATLAB's ``num2str`` of a scalar: integers in full, otherwise
    max(ceil(log10|x|), 1) + 4 significant digits -- 41263.0203, -27.8202,
    0.035945 and 225874223.4364 as in s3's own Fig.4 text."""
    value = float(value)
    if not np.isfinite(value):
        return "NaN" if np.isnan(value) else ("Inf" if value > 0 else "-Inf")
    if value == int(value) and abs(value) < 1e15:
        return f"{int(value)}"
    digits = max(int(np.ceil(np.log10(abs(value)))), 1) + 4
    return f"{value:.{digits}g}"


def _matlab_hist_centres(values, centres):
    """``hist(x, centres)``: bins split halfway between the given centres, the
    first and last open-ended, each bin closed on the left."""
    centres = np.asarray(centres, float)
    if len(centres) < 2:
        return np.array([float(len(values))])
    mids = 0.5 * (centres[:-1] + centres[1:])
    index = np.searchsorted(mids, np.asarray(values, float), side="right")
    return np.bincount(index, minlength=len(centres)).astype(float)


def _fit_exp1(x, y):
    """iQ_fitExp1.m: y = a*exp(b*x), seeded by a straight line through
    log(y) and refined by least squares in y itself. (a, b), NaN if fewer
    than two positive counts."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y) & (y > 0)
    if ok.sum() < 2:
        return float("nan"), float("nan")
    xs, ys = x[ok], y[ok]
    slope, intercept = np.polyfit(xs, np.log(ys), 1)
    p0 = [float(np.exp(intercept)), float(slope)]
    try:
        from scipy.optimize import curve_fit
        p, _ = curve_fit(lambda t, a, b: a * np.exp(b * t), xs, ys, p0=p0,
                         maxfev=20000)
    except (RuntimeError, ValueError):
        p = p0
    return float(p[0]), float(p[1])


def site_region(shape, rois, near=None):
    """Where 1c's events can lie: what the density Fig.2 spreads its chance count over (D-061).

    The analysis ROIs when there are any -- a ROI run holds only their events, and spread
    over the whole frame a site's chance count came out about 20 times too low on a ROI of
    4 % of the field (RZ100-405, 2026-11-12) -- and, when 1c keeps only the events near the
    sample, the part near it. None: the whole frame, as before.
    """
    region = sd.analysis_region(shape, rois)
    if near is None:
        return region
    near = np.asarray(near, bool)
    return near if region is None else region & near


def matlab_reference_figures(dataset, folder, mask_path, matlab_folder, k,
                             sigma_min, near=None):
    """MATLAB Fig.2/3/4, drawn as fig_show_v7_4.m draws them.

    All three are made of the MATLAB export's flt_new -- the retained burst
    first events -- in MATLAB's 1-based pixel / nm frame. Sizes, fonts,
    colours, binning, the exponential fit and its text were read off s3's
    saved figures (rz50, 2026-10-17): Fig.2 is imshow(mask) with the events
    as MATLAB-blue dots and no axes; Fig.3 the step_size1 2D histogram in
    parula; Fig.4 hist(residence time, centres every exp_time) with
    iQ_fitExp1's a*exp(b*x) in red and its y = ..., -1/b and mean in 14 pt.
    The analysis ROIs, when there are any, are outlined in Fig.2 (outline
    only; nothing is filtered here) -- that one is Python's addition. So is
    the density Fig.2 saved beside it (D-037): the same events drawn as a
    density map, with the sites where they gather numbered and enlarged.
    A blank ``mask_path`` -- the operator chose to go without one (D-039) --
    draws both Fig.2s over a blank field and names them ``nomask``.
    ``near``: 1c's near-sample region (D-058/D-059), outlined on both
    Fig.2s. Kept only, the density Fig.2's sites are judged against an
    even spread over it; highlighted, the dot Fig.2 draws its events red
    over the rest and the density Fig.2 dims everything outside it.
    """
    outline = None if near is None else near["outline"]
    near_px = None if near is None else kept_region(near)
    keep = near is not None and sample_mode() == "keep"
    region = near_px if keep else None
    highlight = near_px if near is not None and not keep else None
    if mask_path:
        reference, mask_hash = load_reference_image(mask_path, folder)
        mark = f"mask{mask_hash}"
    else:
        reference, mark = blank_reference(folder), "nomask"
    region = site_region(np.asarray(reference).shape[:2],
                         cfg.analysis_rois_for_dataset(dataset), region)
    sigma = f"{float(sigma_min):g}"
    tag = f"sgm{sigma}_th{k:g}"
    table = safi_mat.load_matlab(os.path.join(matlab_folder, f"flt_new_{tag}.mat"))["flt_new"]
    table = np.asarray(table, float).reshape(-1, 22) if np.size(table) else np.zeros((0, 22))
    out = store.figure_dir("step3", OUT, dataset)
    parula = _parula()

    fig = fig2_overlay(reference, table[:, 0], table[:, 1],
                       cfg.analysis_rois_for_dataset(dataset), outline=outline,
                       highlight=highlight)
    safi_figures.save_figure(fig, os.path.join(
        out, f"Fig.2_Par_events_overlay_{dataset}_{tag}_{mark}.png"),
        dpi=_FIG1_DPI, matlab_data=True)
    plt.close(fig)
    # an image plate, so no MATLAB rebuild: it would only re-show the picture
    fig, sites = safi_fig2_density.figure(
        reference, table[:, 0], table[:, 1], sd.PIXEL_NM,
        cfg.analysis_rois_for_dataset(dataset), label=f"{dataset} · {tag}",
        brightness=float(cfg.get("fig2_mask_brightness")),
        contrast=float(cfg.get("fig2_mask_contrast")), outline=outline,
        region=region, dim=highlight)
    safi_figures.save_figure(fig, os.path.join(
        out, f"Fig.2_Par_events_density_{dataset}_{tag}_{mark}.png"),
        dpi=safi_fig2_density.DPI)
    plt.close(fig)
    if sites:
        print(f"  图 2 密度版 {tag}：活性位点（x, y 像素；300 nm 内事件 / 均匀分布的期望）"
              + "；".join(f"{i} ({s['x_px']:.0f}, {s['y_px']:.0f}) "
                         f"{s['events_within_300nm']} / {s['expected_by_chance']:.1f}"
                         for i, s in enumerate(sites, 1)))
    else:
        print(f"  图 2 密度版 {tag}：没有 300 nm 内 ≥ {safi_fig2_density.SITE_MIN_EVENTS} 个"
              f"且 ≥ 均匀期望 {safi_fig2_density.SITE_MIN_FOLD:g} 倍的位点")

    # Fig.3 -- hist2d([y,x]) in step_size1 bins, Plot2dHist, colorbar,
    # axis ij / image, in MATLAB's default 560x420 window
    fig = plt.figure(figsize=(560 / 96, 420 / 96), facecolor=_MATLAB_FIGURE)
    a = _matlab_style(fig.add_axes([0.1164, 0.11, 0.6938, 0.815]))
    if len(table):
        x, y = table[:, 2], table[:, 3]
        xe, ye = _matlab_edges(x, STEP_SIZE1), _matlab_edges(y, STEP_SIZE1)
        h = _hist2d(y, x, ye, xe)
        xc, yc = _pcolor_vertices(xe), _pcolor_vertices(ye)
        clim = (h.min(), max(h.max(), h.min() + 1))
        mesh = a.pcolormesh(xc, yc, h[:len(yc) - 1, :len(xc) - 1],
                            cmap=parula, vmin=clim[0], vmax=clim[1])
        a.set_xlim(xc[0], xc[-1])
        a.set_ylim(yc[-1], yc[0])                         # axis ij
        a.set_aspect("equal")
        _matlab_colorbar(fig, a, mesh, clim, max_ticks=11)
    _matlab_label(a, f"2D histogram, pixel size = {STEP_SIZE1:g} nm",
                  "X (nm)", "Y (nm)", 11)
    _matlab_set_ticks(a, 5, 10, lift_title=False)
    safi_figures.save_figure(fig, os.path.join(
        out, f"Fig.3_2D_histogram_{dataset}_{tag}.png"),
        dpi=_FIG1_DPI, matlab_data=True)
    plt.close(fig)

    # Fig.4 -- hist(resid, min:exp_time:max+exp_time); xlim([0 20*exp_time]);
    # iQ_fitExp1 on the counts without the last centre; axis square
    fig = plt.figure(figsize=(560 / 96, 420 / 96), facecolor=_MATLAB_FIGURE)
    a = _matlab_style(fig.add_axes([0.13, 0.1148, 0.775, 0.8102]))
    exp_time = cfg.exp_time_for(dataset)        # this movie's own (D-052)
    xmax = 20 * exp_time
    if len(table):
        dwell = table[:, 17]
        centres = _matlab_colon(dwell.min(), exp_time, dwell.max() + exp_time)
        counts = _matlab_hist_centres(dwell, centres)
        width = centres[1] - centres[0] if len(centres) > 1 else exp_time
        a.bar(centres, counts, width=width, color=parula(0.0),
              edgecolor=_MATLAB_AXIS, linewidth=0.5)
        y4 = counts
        if len(centres) > 2 and len(counts) > 2:
            x4 = centres[:-1]
            y4 = _matlab_hist_centres(dwell, x4)
            fa, fb = _fit_exp1(x4, y4)
            if np.isfinite(fa) and np.isfinite(fb):
                xx = _matlab_colon(x4[0], 0.01, xmax)
                a.plot(xx, fa * np.exp(fb * xx), color=(1.0, 0.0, 0.0), lw=0.5)
            text = (f"y = {_matlab_num2str(fa)}*exp({_matlab_num2str(fb)}*x)\n"
                    f"-1/b = {_matlab_num2str(-1 / fb)} s\n"
                    f"Mean = {_matlab_num2str(dwell.mean())} s")
            a.text(exp_time * 2.5, y4.max() * 0.9, text, fontsize=14,
                   ha="left", va="center")
        else:
            a.text(exp_time * 7, y4.max() * 0.9,
                   f"Insufficient data for fitting\nMean = {_matlab_num2str(dwell.mean())} s",
                   fontsize=14, ha="left", va="center")
        a.set_ylim(*_matlab_auto_limits(0.0, max(
            [float(counts.max())]
            + [float(np.max(line.get_ydata())) for line in a.lines]), 7))
    a.set_xlim(0.0, xmax)
    a.set_box_aspect(1)
    _matlab_label(a, "Distribution of Residence Time", "Time (s)",
                  "Number of Molecules", 14)
    a.xaxis.label.set_fontsize(14)
    a.yaxis.label.set_fontsize(14)
    _matlab_set_ticks(a, 6, 7, lift_title=False)
    safi_figures.save_figure(fig, os.path.join(
        out, f"Fig.4_Residence_time_{dataset}_{tag}.png"),
        dpi=_FIG1_DPI, matlab_data=True)
    plt.close(fig)


def _rois_text(rois):
    """The analysis ROIs as canonical text; "[]" is the whole field."""
    return json.dumps(list(rois or []), sort_keys=True, ensure_ascii=False)


def _rois_label(text):
    rois = json.loads(text)
    return f"{len(rois)} 个 ROI" if rois else "全图"


def record_roi_folder(ds, step):
    """Leave rois.json in the ROI folder ``step`` writes ``ds`` into.

    The folder name is a count and eight hex digits; this says which
    rectangles those are, so a folder can be identified without SAFI.
    """
    tag = store.roi_variant(ds)
    if not tag:
        return ""
    folder = store.result_dir(step, OUT, ds)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, "rois.json")
    mapping = cfg.get("analysis_rois_by_dataset") or {}
    if isinstance(mapping, str):
        mapping = json.loads(mapping)
    record = {"dataset": ds, "folder": tag,
              "source": "单独设置" if mapping.get(ds) else "本批默认",
              "rois": cfg.analysis_rois_for_dataset(ds)}
    with open(path, "w", encoding="utf-8") as stream:
        json.dump(record, stream, ensure_ascii=False, indent=1)
    return folder


def discover_thresholds(ds, out=None, variant=None):
    """Which thresholds have a saved 2a product for this dataset.

    Products are found by name now, so the threshold set 2c works through is
    whatever 2a actually wrote -- not what the current configuration says.
    ``variant`` picks the ROI folder (None = the one the current ROI selects,
    "" = the whole-field one).
    """
    folder = store.result_dir("step3a", out or OUT, ds, variant=variant)
    prefix, suffix = f"fitted_{ds}_th", ".mat"
    found = []
    if os.path.isdir(folder):
        for name in os.listdir(folder):
            if name.startswith(prefix) and name.endswith(suffix):
                text = name[len(prefix):-len(suffix)]
                try:
                    found.append(float(text))
                except ValueError:
                    continue
    return sorted(found)


def _no_1a_message(ds):
    """Why 1c has nothing to filter for ``ds``, in words the operator can act on.

    The old text, 「没有可用的 1a 定位产物（影片文件夹及其 ROI 子文件夹里没有
    …）」, read like a ROI problem (2026-11-08): with a ROI drawn, the operator
    took it to mean the whole-field 1a could not serve the ROI -- which 1c does
    (D-027). It meant there was no 1a at all. Now it says that, where it
    looked, and what to do; and when the only 1a is one detected inside some
    other ROI (an old or non-panel 1a, 13.2 of the guide), it says that
    instead, since "no 1a yet" would be wrong there.
    """
    pattern = f"fitted_{ds}_th*.mat"
    whole = store.result_dir("step3a", OUT, ds, variant="")
    roi = store.roi_variant(ds)
    others = []
    if os.path.isdir(whole):
        for name in sorted(os.listdir(whole)):
            if (name != roi and name.startswith("ROI")
                    and os.path.isdir(os.path.join(whole, name))
                    and discover_thresholds(ds, variant=name)):
                others.append(name)
    looked = (f"全图 {whole}、当前 ROI 的子文件夹 {roi}，都没有 {pattern}" if roi
              else f"{whole} 里没有 {pattern}")
    if others:
        return (f"{ds} 没有当前设置能用的 1a 结果，1c 没有可筛的定位。\n"
                f"  找过：{looked}；只有 {'、'.join(others)} 里有按那个 ROI 检测的"
                "旧 1a 结果，1c 补不出那个 ROI 以外的点。\n"
                f"  怎么办：在面板上对 {ds} 重跑 1a（面板上 1a 总按全图检测），"
                "之后 1c 可以按任意 ROI 提取。")
    how = (f"先对 {ds} 运行 1a。面板上 1a 总按全图检测，1c 再从中按 ROI 提取。"
           if roi else f"先对 {ds} 运行 1a。")
    return (f"{ds} 还没有 1a 结果，1c 没有可筛的定位。\n"
            f"  找过：{looked}。\n"
            f"  怎么办：{how}")


def filter_sources(ds):
    """The 2a thresholds 2c can filter for ``ds``, and the ROI folder of them.

    2a's own ROI folder first; without one, the whole-field 2a, from which 2c
    extracts the ROI (D-027). Returns ``(thresholds, source_variant)``.
    """
    thresholds = discover_thresholds(ds)
    source_variant = None
    if not thresholds and store.roi_variant(ds):
        thresholds = discover_thresholds(ds, variant="")
        source_variant = ""
    if not thresholds:
        raise ValueError(_no_1a_message(ds))
    return thresholds, source_variant


_CONFIGURED = object()


def extract_rois(saved, movie, folder, rois, region=None):
    """Cut ``rois`` out of a whole-field 1a product, as 1c does.

    A whole-field 2a holds every candidate a ROI run would have fitted -- the
    threshold is the whole frame's, the peak cap is applied before the ROI,
    each fit is its own window -- so selecting by the same peak-pixel rule 2a
    uses gives the same localisations without re-detecting. Returns
    ``(saved, region, kept, total)``; the 1c preview uses it to try a ROI
    without reading the product again (D-057).
    """
    if region is None:
        region = sd.analysis_region(
            movie.get("shape") or sio.open_source(folder).shape, rois)
    ev = saved["events_fitted"]
    inside = safi_run.region_contains(
        region, ev[:, sd.COL["peak_row"]], ev[:, sd.COL["peak_col"]])
    out = dict(saved, events_fitted=ev[inside], roi_source="2c")
    return out, region, int(inside.sum()), len(ev)


def load_fitted(ds, kk, movie, folder, source_variant=None, region=None,
                rois=_CONFIGURED):
    """2a's localisations at threshold ``kk``, as 2c filters them.

    Refuses a product detected in another ROI, or one with the drift folded
    in, and cuts the current ROI out of a whole-field product. Returns
    ``(saved, stamp, region)``: the arrays 2c reads, the file's provenance
    stamp, and the ROI mask, built once and handed back for the next k.
    ``rois`` overrides the configured ROIs (None: the whole field).
    """
    current_rois = (cfg.analysis_rois_for_dataset(ds) if rois is _CONFIGURED
                    else rois)
    wanted_rois = _rois_text(current_rois)
    source, meta = store.load("step3a", f"fitted_{ds}_th{kk:g}",
                              movie=movie, dataset=ds,
                              variant=source_variant)
    with source:
        # Which region 2a detected in. A product from before the ROI was
        # recorded is whole-field: until 2026-10-08 a ROI run on a TIFF
        # folder crashed before detecting anything.
        had_rois = (str(np.asarray(source["analysis_rois"]).ravel()[0])
                    if "analysis_rois" in source else _rois_text(None))
        extract = False
        if had_rois != wanted_rois:
            if had_rois != _rois_text(None):
                # 2a never fitted outside its own ROI, so a different ROI
                # cannot be recovered from it
                raise ValueError(
                    f"{ds}: 1a 产物 th{kk:g} 是在"
                    f"「{_rois_label(had_rois)}」内检测的，当前设置是"
                    f"「{_rois_label(wanted_rois)}」。区域外的点 1a "
                    f"没有检测，1c 补不出来——请先重跑 1a"
                    f"（或用全图跑 1a，之后 1c 可按任意 ROI 提取）")
            extract = True
        if "drift_applied" not in source:
            raise ValueError(
                f"{ds}: 旧版 1a 产物已把漂移校正内联进坐标，与独立的 "
                "1b/1c 步骤不兼容；请重跑 1a（新产物不含漂移）")
        saved = {key: source[key] for key in
                 ("events_fitted", "bkstats", "start", "stop",
                  "frames", "raw_candidates")}
    saved["roi_source"] = "2a" if current_rois else ""
    if extract:
        saved, region, kept, total = extract_rois(
            saved, movie, folder, current_rois, region)
        print(f"  th{kk:g}：1a 是全图结果，按当前 {len(current_rois)} 个"
              f" ROI 提取 {kept}/{total} 条"
              f"（按峰值像素，与 1a 内 ROI 同一规则）", flush=True)
    return saved, store.artifact_stamp(meta["_path"]), region


def filter_events(saved, drift=None, drift_lo=None):
    """The event table and run record 2c filters, from a load_fitted product.

    2b's drift table, when there is one, is applied here, the way s3 applies
    DFT_dr_ave_all when its drift_corr(3) is set.
    """
    ev = saved["events_fitted"]
    info = {key: int(saved[key]) for key in
            ("start", "stop", "frames", "raw_candidates")}
    info.update(bkstats=saved["bkstats"], seconds=0)
    if drift is not None:
        ev = safi_drift.apply_to_events(ev, drift, drift_lo, C, sd.PIXEL_NM)
    return ev, info


def sample_region(reference, rois=None):
    """safi_sample_mask.near_samples at the configured distance and threshold,
    with the region's ``outline`` and the analysis ROIs' pixels (``field``,
    None = the whole frame) that the split and the check count within."""
    near = safi_sample_mask.near_samples(reference, cfg.get("sample_near_nm"),
                                         sd.PIXEL_NM, cfg.get("sample_k_mad"))
    near["outline"] = safi_sample_mask.outline(near["region"])
    near["field"] = (None if not rois else
                     sd.analysis_region(np.shape(reference)[:2], rois))
    return near


def kept_region(near):
    """Where events count as near the sample: near it, inside the analysis
    ROIs when there are any."""
    field = near.get("field")
    return near["region"] if field is None else near["region"] & field


def sample_mode():
    """``sample_mode``, checked: off, highlight or keep (D-059)."""
    mode = str(cfg.get("sample_mode") or "off")
    if mode not in safi_sample_mask.MODES:
        raise ValueError(f"sample_mode 只能是 off、highlight 或 keep，现在是 {mode!r}")
    return mode


def near_sample(ds, folder, mask_path):
    """1c's near-sample region for ``ds``, from its mask (D-058/D-059).

    The sample is found in the mask, so a dataset without one -- the operator
    chose at launch to go without (D-039) -- cannot be highlighted or kept to
    it: refused, as is a mask without a sample in it. Returns sample_region's
    dict plus the mask's path and the first 12 hex digits of its SHA-256.
    """
    if not mask_path:
        raise ValueError(
            f"{ds}: 选了「样品附近的事件」（D-059），但运行时选了不用 mask。"
            "样品是在 mask 里找的：请在数据页给它选一张，或改回「不区分」")
    reference, mask_hash = load_reference_image(mask_path, folder)
    try:
        near = sample_region(reference, cfg.analysis_rois_for_dataset(ds))
    except ValueError as exc:
        raise ValueError(f"{ds}: {exc}") from None
    near.update(mask=mask_path, mask_hash=mask_hash)
    return near


def record_near_sample(ds, near, label=None, numbers=None, scan=None):
    """Leave near_sample.json in the folder 1c writes ``ds`` into (D-059).

    The mode and settings, the mask by path and content, the objects found in
    it, and each pass's split and alignment check -- so a near-sample folder
    can be read without SAFI, as rois.json does for a ROI folder.
    """
    folder = store.result_dir("step3", OUT, ds)
    os.makedirs(folder, exist_ok=True)
    passes = near.setdefault("passes", {})
    if label is not None:
        passes[label] = {**numbers,
                         "alignment": safi_sample_mask.scan_summary(scan)}
    record = {"dataset": ds, "decision": "D-059", "mode": sample_mode(),
              "folder": store.sample_variant(),
              "near_nm": near["distance_nm"], "near_px": near["distance_px"],
              "pixel_nm": near["pixel_nm"], "k_mad": near["k_mad"],
              "mask": near.get("mask", ""),
              "mask_sha256_12": near.get("mask_hash", ""),
              "region_px": near["area_px"], "region_share": near["share"],
              "objects": near["pieces"], "passes": passes}
    path = os.path.join(folder, "near_sample.json")
    with open(path, "w", encoding="utf-8") as stream:
        json.dump(record, stream, ensure_ascii=False, indent=1)
    return path


def filter_pass(ev, row, linking=None, exp_time=None, near=None):
    """One pass of s3's sgm_flt loop: keep mask, rejection bits, flt_new.

    ``row`` is the parsed sgm_flt row whose sigma lower bounds this pass
    uses; None is the single pass on the plain sigma window. ``linking`` is
    an earlier pass's flt_new selection over the same events, whose bursts
    are reused (see safi_matlab_export.flt_new_selection). ``exp_time`` is
    the dataset's own exposure (``cfg.exp_time_for``); None: the panel's.

    ``near`` is the near-sample region when only those events are kept
    (``sample_mode`` keep; None otherwise). An event whose fitted position --
    drift-corrected when 1c applies drift, the point Fig.2 draws -- lies
    outside it is rejected like an event failing a cut, with its own bit, so
    a burst whose first detection lies outside is not in flt_new.
    """
    flt = cfg.event_filter() if row is None else cfg.event_filter(sigma_row=row)
    keep, why = sd.apply_filter(ev, flt, reasons=True)
    if near is not None:
        outside = ~safi_run.region_contains(near, ev[:, C["row"]], ev[:, C["col"]])
        why[outside] |= sd.FILTER_BITS["near_sample"]
        keep &= ~outside
    selection = safi_matlab_export.flt_new_selection(
        ev, keep, float(cfg.get("delta_nm")), float(cfg.get("sm_flt")),
        EXP_TIME if exp_time is None else exp_time, linking=linking)
    return keep, why, selection


def near_sample_numbers(ev, why, selection, near, exp_time=None):
    """Where flt_new lies without the near-sample rule: ``(split, scan)``.

    The flt_new of every rule but that one -- what 1c keeps when it does not
    keep only the near events -- split into near the sample and off it
    (counts, areas, densities, their ratio), and the alignment check on the
    same events (safi_sample_mask.alignment_scan). Kept only, the near count
    is close to the pass's own flt_new but need not equal it: flt_new's
    diffuse-burst cut compares with the mean intensity of what is kept.
    """
    others = (np.asarray(why, np.uint16)
              & np.uint16(0xFFFF ^ sd.FILTER_BITS["near_sample"])) == 0
    unfiltered = safi_matlab_export.flt_new_selection(
        ev, others, float(cfg.get("delta_nm")), float(cfg.get("sm_flt")),
        EXP_TIME if exp_time is None else exp_time, linking=selection)
    chosen = ev[unfiltered["index"]]
    rows, cols = chosen[:, C["row"]], chosen[:, C["col"]]
    inside = safi_run.region_contains(near["region"], rows, cols)
    numbers = safi_sample_mask.split(inside, near["region"], near.get("field"),
                                     sd.PIXEL_NM)
    scan = safi_sample_mask.alignment_scan(rows, cols, near["region"],
                                           near.get("field"))
    return numbers, scan


def main(stage="full"):
    os.makedirs(OUT, exist_ok=True)
    if stage == "drift" and not cfg.get("use_drift"):
        # off by default, and ticked with every other step by 「全选」: 1b used
        # to raise here, which stopped the whole run before 1c (D-049)
        print("未启用漂移校正（「漂移校正」页「启用漂移校正」未勾）：1b 跳过，"
              "1c 不施加漂移。", flush=True)
        return 0
    store.warn_legacy(OUT)
    summary = {}
    prepared = []
    for ds in DATASETS:
        k = cfg.k_for_dataset(ds)
        rng = f"{START}-到最后" if STOP <= 0 else f"{START}-{STOP}"
        print(f"\n=== {ds}  frames {rng}  k={k} ===", flush=True)
        movie = store.movie_id(ds)
        folder = store.dataset_path(ds)
        if stage == "filter":
            # checked before anything is loaded; its size is checked where
            # Fig.2 is drawn (and by the panel before it starts a run)
            mask_path, how = reference_image(ds)
            if how:
                which = {"global": "全局 mask", "manual": "手动选择",
                         "parent": "实验目录的光学图（尺寸与像元相同，D-070）"}.get(how, "影片文件夹里")
                print(f"  光学参考图（{which}）：{mask_path}", flush=True)
            else:
                print("  光学参考图：没有（运行时选择不用 mask），图 2 画在空白底上",
                      flush=True)
            mode = sample_mode()
            near = None if mode == "off" else near_sample(ds, folder, mask_path)
            if near is not None:
                what = (f"只保留样品附近的事件，结果写进 {store.sample_variant()} "
                        "子文件夹，不覆盖其它结果" if mode == "keep" else
                        "突出显示样品附近的事件：只改图 2，结果不变")
                print(f"  {what}（D-059）：mask 里找到 {len(near['pieces'])} 个样品，"
                      f"距样品 ≤ {near['distance_nm']:g} nm（{near['distance_px']:.2f} px）"
                      f"的区域 {near['area_px']:,} px，占视野 {100 * near['share']:.2f}%",
                      flush=True)
            try:
                thresholds, source_variant = filter_sources(ds)
            except ValueError as exc:
                # every dataset is prepared before any is filtered, so one
                # without 1a stops the step with nothing filtered; say so,
                # and how to go on without re-running everyone's 1a
                others = [str(d) for d in DATASETS if d != ds]
                if not others:
                    raise
                raise ValueError(
                    f"{exc}\n  1c 还没开始筛任何数据集：只给 {ds} 跑 1a，就在数据页"
                    f"只启用 {ds}（否则其它数据集的 1a 也会重跑）；只想先跑 "
                    f"{'、'.join(others)} 的 1c，就取消 {ds} 的「启用」。") from None
            # k is a DETECTION parameter: 2c cannot produce a threshold 2a
            # never detected at. Reusing whatever 2a left is the point of the
            # split -- but only for the filter parameters. Silently filtering
            # at th6 while the panel says k=7, and then labelling the summary
            # "k=6", makes the run look like it honoured a setting it never
            # saw, so the mismatch is named and refused instead.
            wanted = cfg.thresholds_for_dataset(ds)
            missing = [x for x in wanted
                       if not any(abs(x - have) < 1e-9 for have in thresholds)]
            if missing:
                raise ValueError(
                    f"{ds}: 配置要求阈值 k="
                    f"{', '.join(f'{x:g}' for x in missing)}，"
                    f"但 1a 只产出了 "
                    f"{', '.join(f'{x:g}' for x in thresholds)}。"
                    f"k 是检测参数，1c 只能筛 1a 已经检测过的阈值——"
                    f"请先用新的 k 重跑 1a，或把 k 改回已有的值")
            print(f"  发现 1a 阈值集合：{', '.join(f'{x:g}' for x in thresholds)}",
                  flush=True)
            saved_items = []
            region = None
            for kk in thresholds:
                saved, stamp, region = load_fitted(ds, kk, movie, folder,
                                                   source_variant, region)
                saved_items.append((kk, saved, stamp))
            item = {"dataset": ds, "movie": movie, "folder": folder,
                    "mask": mask_path, "near": near,
                    "thresholds": thresholds, "saved_items": saved_items,
                    "gate_seconds": 0}
            if cfg.get("use_drift"):
                span = (min(int(s[1]["start"]) for s in saved_items),
                        max(int(s[1]["stop"]) for s in saved_items))
                drift, drift_lo, members = load_drift_table(ds, movie, span)
                item.update(drift=drift, drift_lo=drift_lo,
                            drift_members=members)
                print(f"  载入 1b 漂移表：{len(drift)} 帧", flush=True)
            prepared.append(item)
            continue
        if stage == "drift":
            if measure_drift(ds, folder, movie) is None:
                return 2
            continue
        # detect / full. The detector is drift-free; the full pipeline measures
        # drift first so a rejected consensus stops before the expensive pass.
        # Drift stays outside the detection checkpoint key either way.
        thresholds = cfg.thresholds_for_dataset(ds)
        if len(thresholds) > 1:
            print(f"  1a 单遍阈值集合（th_all）："
                  f"{', '.join(f'{x:g}' for x in thresholds)}", flush=True)
        rois = cfg.analysis_rois_for_dataset(ds)
        # Only a .npy identity carries the frame shape; a TIFF folder's does
        # not (and adding one would change every folder movie's fingerprint),
        # so read it off the movie. movie.get("shape") alone crashed every
        # TIFF dataset with analysis ROIs before the first frame.
        region = (None if rois is None
                  else sd.analysis_region(
                      movie.get("shape") or sio.open_source(folder).shape,
                      rois))
        if region is not None:
            print(f"  分析区域：{len(rois)} 个 ROI（mask_whole_im=0），"
                  f"覆盖 {int(region.sum())} px", flush=True)
        item = {"dataset": ds, "movie": movie, "folder": folder,
                "thresholds": thresholds, "region": region, "rois": rois,
                "checkpoint_key": cfg.detection_fingerprint(movie),
                "gate_seconds": 0}
        if stage == "full" and sample_mode() != "off":
            # checked before the detector runs, as 1c checks it
            item["near"] = near_sample(ds, folder, reference_image(ds)[0])
        if stage == "full" and cfg.get("use_drift"):
            gate_start = time.time()
            measured = measure_drift(ds, folder, movie)
            if measured is None:
                return 2
            item.update(drift=measured["drift"], drift_lo=measured["start"],
                        drift_members=_drift_members(measured["detail"]),
                        gate_seconds=time.time() - gate_start)
        prepared.append(item)

    if stage == "drift":
        print("\n--- 1b 完成：漂移表已保存；1c 载入时施加，不再重复测量 ---")
        return 0

    for item in prepared:
        ds = item["dataset"]
        movie, folder = item["movie"], item["folder"]
        exp_time = cfg.exp_time_for(ds)         # this movie's own (D-052)
        print(f"  {ds}：曝光 {exp_time * 1000:g} ms", flush=True)
        drift, drift_lo = item.get("drift"), item.get("drift_lo")
        near = item.get("near")              # D-059; None while sample_mode is off
        kept_only = near is not None and sample_mode() == "keep"
        # Each worker holds its chunk plus the two background margins in memory,
        # so chunk x workers is what sets the peak footprint. One run_multi
        # call reads the movie once for the whole threshold set, the way s1
        # loops th_all over a single background-subtracted segment.
        results = (None if stage == "filter" else
                   safi_run.run_multi(ds, item["thresholds"], START, STOP,
                                      n_workers=int(cfg.get("workers")),
                                      chunk=(None if cfg.get("chunk_auto")
                                             else int(cfg.get("chunk"))),
                                      progress=make_progress(
                                          bool(cfg.get("log_frames")), ds,
                                          plan={"thresholds": len(item["thresholds"]),
                                                "product_dir": store.result_dir(
                                                    "step3a", OUT, ds),
                                                "movie_dir": folder}),
                                      checkpoint_key=item["checkpoint_key"],
                                      checkpoint_root=OUT,
                                      region=item.get("region")))
        for index, k in enumerate(item["thresholds"]):
            t0 = time.time()
            if stage == "filter":
                _saved_k, saved, stamp = item["saved_items"][index]
                ev, info = filter_events(saved, drift, drift_lo)
                print(f"  复用 1a 定位结果 th{k:g}：{len(ev)} 条"
                      + ("；已施加 1b 漂移表" if drift is not None else "")
                      + "；不重新检测或测量漂移", flush=True)
                members = item.get("drift_members") or _empty_drift_members()
                roi_source = saved["roi_source"]
            else:
                ev, info = results[float(k)]
                roi_source = "2a" if item.get("rois") else ""
                # run_multi resolves stop=-1 against this movie's own length,
                # so use what it actually analysed, not the requested range
                lo, hi = info["start"], info["stop"]
                # 2a saves RAW localisations: drift is 2b's table, applied by 2c
                if index == 0 and record_roi_folder(ds, "step3a"):
                    print(f"  ROI 结果单独存放（不覆盖全图结果）："
                          f"{store.result_dir('step3a', OUT, ds)}", flush=True)
                fitted_path = store.save("step3a", f"fitted_{ds}_th{k:g}", {
                    "events_fitted": ev, "columns": np.array(sd.COLUMNS),
                    "bkstats": info["bkstats"], "k": k, "start": lo,
                    "stop": hi, "frames": info["frames"],
                    "raw_candidates": info["raw_candidates"],
                    "drift_applied": np.array(False),
                    # what 2c checks the current ROI setting against
                    "analysis_rois": np.array(_rois_text(item.get("rois"))),
                }, movie=movie, columns=sd.COLUMNS, schema=3, dataset=ds, k=k)
                print(f"  → 1a 完整定位文件 th{k:g}（未施加漂移）：{fitted_path}",
                      flush=True)
                matlab_folder = safi_matlab_export.export_fitted(
                    fitted_path, ev, info["bkstats"], start=lo,
                    pixel_nm=sd.PIXEL_NM,
                    delta_nm=float(cfg.get("delta_nm")), exp_time=exp_time,
                    # s3 loops its own th_all and reads cell2mat(X(:, th_idx)),
                    # so a multi-threshold run has to fill real threshold
                    # columns, not one 1x1 cell per folder
                    th_index=index, th_num=len(item["thresholds"]))
                safi_matlab_export.export_background(
                    matlab_folder, folder, start=lo, stop=hi,
                    pixel_nm=sd.PIXEL_NM,
                    mode=cfg.get("mode"), bkg_mode=cfg.get("bkg_mode"),
                    before=int(cfg.get("bkg_back")),
                    after=int(cfg.get("bkg_fwd")),
                    ref_n=int(cfg.get("bkg_ref_n")))
                if stage == "detect":
                    continue
                if drift is not None:
                    ev = safi_drift.apply_to_events(ev, drift, drift_lo, C,
                                                    sd.PIXEL_NM)
                members = item.get("drift_members") or _empty_drift_members()
                stamp = ""
            dt = item["gate_seconds"] + time.time() - t0
            timing = (f"（检测 {fmt_dur(info['seconds'])}，"
                      f"{info['frames']/max(info['seconds'],1e-9):.0f} 帧/秒）"
                      if stage != "filter" else "")
            print(f"  {ds} th{k:g} 用时 {fmt_dur(dt)}{timing}", flush=True)

            # s3's threshold x sgm_flt double loop: each row re-runs the whole
            # filter with its own sigma lower bounds. The last row also writes
            # the plain events_th{k} name, which is what every downstream step
            # reads; with the default rows the last row IS the real 100 nm cut
            # and the first row is the unfiltered QC pass.
            rows = cfg.parse_sgm_flt()
            passes = rows if rows else [None]
            linking = None
            for row in passes:
                is_last_row = row is passes[-1]
                suffix = "" if row is None else f"_sgm{row[0]:g}"
                sigma_used = (float(cfg.get("sigma_min")) if row is None
                              else float(row[0]))
                # s3's flt_new -- burst first events whose first detection
                # passed, without the diffuse ones -- is what MATLAB's Fig.1
                # and the MATLAB export are made of. The bursts are linked
                # once per threshold: only which first events passed differs
                # between the rows.
                keep, why, selection = filter_pass(
                    ev, row, linking, exp_time,
                    near=near["region"] if kept_only else None)
                linking = selection
                g = ev[keep]
                stems = ([f"events_{ds}_th{k:g}"] if row is None else
                         [f"events_{ds}{suffix}_th{k:g}"]
                         + ([f"events_{ds}_th{k:g}"] if is_last_row else []))
                matlab_folder = ""
                if (index == 0 and row is passes[0]
                        and record_roi_folder(ds, "step3")):
                    print(f"  ROI 结果单独存放（不覆盖全图结果）："
                          f"{store.result_dir('step3', OUT, ds)}", flush=True)
                for stem in stems:
                    # events_fitted + filter_pass, not just the survivors:
                    # step 4 links bursts across frames, and a middle frame
                    # that fails a shape cut would otherwise split one burst
                    # into two. Measured on 1200 frames, saving only the
                    # survivors invented 145 spurious bursts (+18%) and cut
                    # the >=2-frame fraction from 17.5% to 5.8%.
                    p = store.save(
                        "step3", stem,
                        {"events_fitted": ev, "filter_pass": keep,
                         # which cuts rejected each event, one bit per
                         # criterion. Without it "9 of 10 candidates were
                         # discarded" is unactionable. See
                         # safi_detect.FILTER_BITS.
                         "filter_reasons": why,
                         "source_step3a": stamp,
                         # the region these events come from, and where it was
                         # applied: "2a" detected only inside it, "2c" selected
                         # it from a whole-field 2a; "" = whole field
                         "analysis_rois": np.array(_rois_text(
                             cfg.analysis_rois_for_dataset(ds))),
                         "roi_source": np.array(roi_source),
                         "sgm_flt_row": np.array(
                             row if row is not None else [np.nan, np.nan]),
                         "events": g,                # kept for step5 / step6
                         "columns": np.array(sd.COLUMNS),
                         "k": k, "start": info["start"], "stop": info["stop"],
                         "frames": info["frames"], "exp_time": exp_time,
                         "density": density_map(g),
                         "drift": (drift if drift is not None
                                   else np.empty((0, 2))),
                         "drift_applied": np.array(drift is not None),
                         **members},
                        movie=movie, columns=sd.COLUMNS, schema=3, dataset=ds,
                        k=k)
                    print(f"  → {os.path.basename(p)}"
                          + ("（规范名，供下游步骤读取）"
                             if stem == f"events_{ds}_th{k:g}" and row is not None
                             else ""))
                matlab_paths = safi_matlab_export.export(
                    p, ev, keep, info["bkstats"], start=info["start"],
                    pixel_nm=sd.PIXEL_NM, exp_time=exp_time,
                    delta_nm=float(cfg.get("delta_nm")), k=k,
                    sigma_min=sigma_used,
                    sm_flt=float(cfg.get("sm_flt")), linking=selection)
                matlab_folder = os.path.dirname(matlab_paths[0])
                # s3 loads DFT_dr_ave_all by bare name, from data_output, when
                # its drift_corr(3) flag is set, and subtracts it from the
                # XYZ_*_combo tables there. It belongs beside 1a's combos,
                # which carry no drift -- not in this folder, whose tables 1c
                # has already corrected: s3 run here would have subtracted the
                # drift a second time (D-050).
                if drift is not None:
                    raw_folder = store.result_dir("step3a", OUT, ds, variant="")
                    safi_matlab_export.export_drift(
                        raw_folder, drift, start=info["start"],
                        stop=info["stop"], drift_lo=drift_lo,
                        pixel_nm=sd.PIXEL_NM)
                    print("  → DFT_dr_ave_all.mat（与 1a 未校正的 XYZ_*_combo 同在影片文件夹，"
                          "供 s3 的 drift_corr(3)）")
                if os.path.isfile(os.path.join(matlab_folder, "DFT_dr_ave_all.mat")):
                    print(f"  ⚠ {matlab_folder} 里还有旧版写的 DFT_dr_ave_all.mat：这个文件夹的表"
                          "已施加漂移，在这里跑 MATLAB s3 会再扣一次。请删掉它，或在这里跑 s3 时"
                          "关掉 drift_corr(3)", flush=True)
                print(f"  → MATLAB .mat 兼容目录：{matlab_folder}")
                if stage == "filter":
                    matlab_reference_figures(
                        ds, folder, item["mask"], matlab_folder, k, sigma_used,
                        near=near)
                tally = sd.reason_tally(why, keep)
                if tally:
                    print(f"  th{k:g}{suffix} 筛掉 {int((~keep).sum())}/{len(ev)}，"
                          f"各判据的贡献（独占 = 只有它一条否决）:")
                    for name, n, alone in tally:
                        print(f"    {name:<12s} 否决 {n:6d} "
                              f"({100*n/len(ev):4.1f}%)   独占 {alone:6d}")
                if near is not None:
                    numbers, scan = near_sample_numbers(ev, why, selection,
                                                        near, exp_time)
                    first, second = safi_sample_mask.describe(numbers, scan)
                    print(f"  th{k:g}{suffix} 不按样品筛时的 flt_new 里：{first}",
                          flush=True)
                    print(f"    {second}", flush=True)
                    path = record_near_sample(ds, near, f"th{k:g}{suffix}",
                                              numbers, scan)
                    print(f"  → {path}", flush=True)
                if is_last_row or row is None:
                    summary[f"{ds} k={k:g}"] = {
                        "frames": info["frames"],
                        "raw": info["raw_candidates"],
                        "fitted": len(ev), "passed": int(keep.sum()),
                        "per_frame": keep.sum() / info["frames"],
                        "sigma_x": (float(np.median(g[:, C["sigma_x_nm"]]))
                                    if len(g) else np.nan),
                        "err_x": (float(np.median(g[:, C["err_x_nm"]]))
                                  if len(g) else np.nan),
                    }
                # any non-empty pass gets its nine-panel: the old >100-event
                # gate silently skipped Fig.1 for sparse thresholds (a 60-event
                # th6 pass read as "the figure is missing", not "too few")
                if len(selection["index"]) > 0:
                    flt_new_events = ev[selection["index"]]
                    nine_panel(flt_new_events, ds, k, suffix, sigma_lo=sigma_used,
                               start=info["start"], n_frames=movie["n_frames"])
                    if row is not None and is_last_row:
                        nine_panel(flt_new_events, ds, k, "", sigma_lo=sigma_used,
                                   start=info["start"], n_frames=movie["n_frames"])
                if len(g) > 0:
                    if cfg.get("use_recon"):
                        render(g, ds, suffix, k)
                        if row is not None and is_last_row:
                            render(g, ds, "", k)

    # Auto-rebuild every figure written this run into real .fig files by
    # invoking the local MATLAB once for the whole batch. Machines without
    # MATLAB degrade to the data packages (safi_figures warns). 1a draws no
    # figure: it used to land here too and rebuild the old 1c ones (D-049).
    if cfg.get("auto_matlab_fig") and stage != "detect":
        import safi_figures
        roots = {store.figure_dir("step3", OUT, ds) for ds in DATASETS}
        roots.add(OUT)
        scripts = sorted({os.path.join(root, name)
                          for root in roots if os.path.isdir(root)
                          for name in os.listdir(root)
                          if name.endswith("_matlab_rebuild.m")})
        if scripts:
            built = safi_figures.rebuild_figs_with_matlab(scripts)
            print(f"  MATLAB .fig 自动重建：{len(built)}/{len(scripts)} 张",
                  flush=True)

    print("\n--- summary ---")
    for name, s in summary.items():
        print(f"{name:18s} {s['passed']:7d} events over {s['frames']} frames "
              f"= {s['per_frame']:.3f}/frame | sigma_x {s['sigma_x']:0.0f} nm | "
              f"err_x {s['err_x']:0.0f} nm")
    sig, ctl = cfg.get("signal"), cfg.get("control")
    key_s = key_c = ""
    if sig and ctl:
        try:
            key_s = f"{sig} k={cfg.k_for_dataset(sig):g}"
            key_c = f"{ctl} k={cfg.k_for_dataset(ctl):g}"
        except ValueError:
            key_s = key_c = ""
    if key_s in summary and key_c in summary:
        a, b = summary[key_s]["per_frame"], summary[key_c]["per_frame"]
        print(f"\n{sig} / {ctl} event rate = {a/max(b,1e-9):.1f}x")


def entry(stage="full"):
    try:
        sys.exit(main(stage) or 0)
    except safi_drift.DriftMarkerError as e:
        print(f"\n漂移校正无法执行：{e}")
        print("检测检查点不会删除。请改用 xcorr，或选择距图像边界足够远的稳定标记点后重跑。")
        sys.exit(2)
    except (store.MissingProduct, store.MissingMovie) as e:
        store.report(e)
        sys.exit(2)
    except ValueError as e:
        print(f"参数或输入数据错误：{e}", flush=True)
        sys.exit(2)


if __name__ == "__main__":
    entry()

"""1c's events near the sample in the mask: highlighted, or the only ones kept.

D-058 kept the events near the TiO2 rods of the mask; D-059 widened that to
the whole sample the operator sees in it -- rods, round particles, clumps --
and added a second use: show every event, with those near the sample picked
out on Fig.2, instead of dropping the rest.

The mask under Fig.2 is an optical image of the field (bright-field: OM.tif,
mask.tif). Its sample objects are found much as the 10-27 diagnosis found the
rods of 10-24's mask1.tif (output/2026-10-27_aggregation_sim/diagnostics/
diagnose_rods.py), without asking them to be rods or to be dark:

  * the slow shading is taken out -- the image minus its BACKGROUND_PX median
    -- and what is left smoothed by SMOOTH_PX. A median, not the 10-27
    Gaussian: a rod or a particle covers too little of the window to pull it,
    so it leaves no bright halo beside a dark rod for the next rule to take
    for sample (a 3 px dark line under the Gaussian came with a 6 px bright
    band either side; under the median, none);
  * a pixel belongs to the sample when it lies more than ``k_mad`` robust
    noise sigmas from zero, darker or brighter (sigma = 1.4826 x the median
    absolute deviation): a rod in bright field has dark edges and a bright
    core, a particle a dark ring round a bright centre;
  * those pixels are joined into objects (8-connected); an object smaller than
    MIN_AREA_PX pixels is noise, and the holes in the rest are filled, so a
    ring counts with its centre.

"Near" is within ``sample_near_nm`` of a sample pixel, centre to centre, in
the movie's pixels. An event is near when the pixel of its fitted position
is: the point Fig.2 draws it at, after 1b's drift when 1c applies it.

Nothing here can tell whether mask and movie are aligned: the mask is taken
on its own, the sample does not show in the fluorescence, and the operator
warns the OM image may have drifted from the molecules (2026-11-07).
``alignment_scan`` is the check the events allow -- the sample moved by up to
SCAN_PX pixels and the near/off density ratio measured at each shift: aligned,
with the events gathering on the sample, the best shift is (0, 0); a clear
best elsewhere says the mask is off by about that much. Reported only:
nothing is ever shifted.
"""
from __future__ import annotations

import os
import sys

import numpy as np
from safi_lazy import lazy

ndi = lazy("scipy.ndimage")           # imported on first use (D-071)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import safi_console  # noqa: E402

# its log lines carry µm²; 1c and the preview set the console up already, a
# test importing this module alone does not
safi_console.setup()

#: what 1c does with the events near the sample (``sample_mode``)
MODES = ("off", "highlight", "keep")
BACKGROUND_PX = 15     # the median window that takes the slow shading out
SMOOTH_PX = 0.8        # pixel noise, smoothed before the threshold
MIN_AREA_PX = 12       # a smaller object is noise
SCAN_PX = 10           # the alignment check moves the sample this far each way
#: a shift at least this long moves the sample off itself: the ratios out
#: there are what a sample put down at random would give
NULL_MIN_PX = 6.0
#: the outline on both Fig.2s: cyan, apart from the ROIs' yellow
COLOUR = "#00e5ff"
LINE_WIDTH = 0.6
#: ``highlight``: the events near the sample on the dot Fig.2, and how faint
#: the others are drawn; on the density Fig.2, how dark the rest is left
NEAR_COLOUR = "#ff3b30"
FAR_ALPHA = 0.25
DIM = 0.3


def grey(reference):
    """A mask as one float plane; an RGB one averaged, as plate_lines does."""
    image = np.asarray(reference, float)
    if image.ndim == 3:
        image = image[:, :, :3].mean(axis=2)
    return image


def find_samples(reference, k_mad=4.0):
    """``(objects, pieces)``: the sample in an optical image, and one dict each.

    ``objects`` is a boolean image; each piece has its 1-based centre
    (``x_px``, ``y_px``, Fig.2's frame), ``area_px``, and ``length_px`` /
    ``width_px`` (four standard deviations of its pixels along their principal
    axes). A flat field -- the blank plate of a run without a mask -- has none.
    """
    image = grey(reference)
    resid = image - ndi.median_filter(image, size=BACKGROUND_PX, mode="nearest")
    smooth = ndi.gaussian_filter(resid, SMOOTH_PX)
    noise = float(np.median(np.abs(smooth - np.median(smooth)))) * 1.4826
    objects = np.zeros(image.shape, bool)
    pieces = []
    if not noise > 0:
        return objects, pieces
    labels, _count = ndi.label(np.abs(smooth) > float(k_mad) * noise,
                               structure=np.ones((3, 3), bool))
    for index, box in enumerate(ndi.find_objects(labels), 1):
        if box is None:
            continue
        part = ndi.binary_fill_holes(labels[box] == index)
        rr, cc = np.nonzero(part)
        if len(rr) < MIN_AREA_PX:
            continue
        rr = rr + box[0].start
        cc = cc + box[1].start
        objects[rr, cc] = True
        spread = np.sort(np.linalg.eigvalsh(np.cov(np.vstack([cc, rr]))))[::-1]
        pieces.append({"x_px": float(cc.mean() + 1), "y_px": float(rr.mean() + 1),
                       "area_px": int(len(rr)),
                       "length_px": float(4.0 * np.sqrt(max(float(spread[0]), 0.0))),
                       "width_px": float(4.0 * np.sqrt(max(float(spread[1]), 0.0)))})
    return objects, pieces


def near_region(objects, distance_px):
    """The pixels within ``distance_px`` of an object pixel, centre to centre."""
    objects = np.asarray(objects, bool)
    if not objects.any():
        return np.zeros(objects.shape, bool)
    return ndi.distance_transform_edt(~objects) <= float(distance_px)


def near_samples(reference, distance_nm, pixel_nm, k_mad):
    """The sample of ``reference`` and the region near it, as 1c uses them.

    Raises ValueError when the mask shows no sample at this ``k_mad``: an
    empty region would keep, or pick out, no event at all.
    """
    distance_nm, pixel_nm, k_mad = float(distance_nm), float(pixel_nm), float(k_mad)
    if not (np.isfinite(distance_nm) and distance_nm > 0):
        raise ValueError(f"「样品附近」的距离必须大于 0 nm，现在是 {distance_nm:g}")
    if not (np.isfinite(k_mad) and k_mad > 0):
        raise ValueError(f"找样品阈值必须大于 0，现在是 {k_mad:g}")
    objects, pieces = find_samples(reference, k_mad)
    if not pieces:
        raise ValueError(f"在 mask 里没找到样品（找样品阈值 {k_mad:g} 倍噪声）："
                         "调低阈值，或检查这张 mask 是不是样品的光学图")
    distance_px = distance_nm / pixel_nm
    region = near_region(objects, distance_px)
    return {"objects": objects, "pieces": pieces, "region": region,
            "distance_nm": distance_nm, "distance_px": distance_px,
            "pixel_nm": pixel_nm, "k_mad": k_mad,
            "area_px": int(region.sum()), "share": float(region.mean())}


def _runs(values):
    """(first, last) of each run of consecutive integers in sorted ``values``."""
    if not len(values):
        return []
    breaks = np.nonzero(np.diff(values) > 1)[0]
    return list(zip(np.r_[values[0], values[breaks + 1]],
                    np.r_[values[breaks], values[-1]]))


def outline(region):
    """The region's pixel edges as one line for ``plot``: ``(x, y)``.

    1-based like Fig.2's events (pixel i spans i + 0.5 .. i + 1.5), each
    straight run of edge one segment, NaN between segments. Drawn along the
    pixel edges, so a dot is inside the line exactly when it counts as near.
    """
    padded = np.pad(np.asarray(region, bool), 1)
    xs, ys = [], []
    # padded column j | j+1 is the frame's x = j + 0.5; padded row i spans
    # y = i - 0.5 .. i + 0.5 (and the other way round for the rows)
    vertical = padded[:, 1:] != padded[:, :-1]
    for j in np.nonzero(vertical.any(axis=0))[0]:
        for first, last in _runs(np.nonzero(vertical[:, j])[0]):
            xs += [j + 0.5, j + 0.5, np.nan]
            ys += [first - 0.5, last + 0.5, np.nan]
    horizontal = padded[1:, :] != padded[:-1, :]
    for i in np.nonzero(horizontal.any(axis=1))[0]:
        for first, last in _runs(np.nonzero(horizontal[i])[0]):
            xs += [first - 0.5, last + 0.5, np.nan]
            ys += [i + 0.5, i + 0.5, np.nan]
    return np.asarray(xs, float), np.asarray(ys, float)


def _pixels(rows, cols, shape):
    """Each 0-based (row, col) rounded to its pixel, and whether it is one.

    The rule safi_run.region_contains uses, so the counts here are of the
    events 1c keeps and drops.
    """
    rows = np.asarray(rows, float).ravel()
    cols = np.asarray(cols, float).ravel()
    ok = np.isfinite(rows) & np.isfinite(cols)
    r = np.where(ok, np.round(rows), -1).astype(int)
    c = np.where(ok, np.round(cols), -1).astype(int)
    ok &= (r >= 0) & (r < shape[0]) & (c >= 0) & (c < shape[1])
    return r, c, ok


def split(inside, region, field, pixel_nm):
    """Events near the sample and off it: counts, areas, densities, ratio.

    ``inside`` says which events are near; ``field`` is where events could
    land at all (the analysis ROIs; None: the frame). Areas in µm², densities
    per µm², ``ratio`` = near density / off density (None when undefined).
    """
    inside = np.asarray(inside, bool)
    region = np.asarray(region, bool)
    field = np.ones(region.shape, bool) if field is None else np.asarray(field, bool)
    um2 = (float(pixel_nm) / 1000.0) ** 2
    near_px = int((region & field).sum())
    off_px = int(field.sum()) - near_px
    near_n, off_n = int(inside.sum()), int((~inside).sum())
    near_d = near_n / (near_px * um2) if near_px else None
    off_d = off_n / (off_px * um2) if off_px else None
    return {"near": near_n, "off": off_n,
            "near_area_um2": near_px * um2, "off_area_um2": off_px * um2,
            "near_density": near_d, "off_density": off_d,
            "ratio": (near_d / off_d) if near_d is not None and off_d else None}


def alignment_scan(rows, cols, region, field=None, max_shift=SCAN_PX):
    """The near/off density ratio with the sample moved by up to ``max_shift``.

    ``rows``/``cols`` are the events' 0-based positions. Returns the ratio
    unmoved (``at0``), the best one and its shift (``best_shift`` =
    (down, right) in pixels: the sample fits the events best moved that far),
    and the median and maximum over shifts of at least NULL_MIN_PX -- the
    sample moved off itself, i.e. put down at random -- plus the ``grid``.
    """
    region = np.asarray(region, bool)
    shape = region.shape
    field = np.ones(shape, bool) if field is None else np.asarray(field, bool)
    r, c, ok = _pixels(rows, cols, shape)
    counts = np.zeros(shape)
    np.add.at(counts, (r[ok], c[ok]), 1.0)
    total = float(counts[field].sum())
    area = int(field.sum())
    rr, cc = np.nonzero(region)
    span = np.arange(-int(max_shift), int(max_shift) + 1)
    grid = np.full((len(span), len(span)), np.nan)
    for i, dy in enumerate(span):
        y = rr + dy
        for j, dx in enumerate(span):
            x = cc + dx
            on = (y >= 0) & (y < shape[0]) & (x >= 0) & (x < shape[1])
            ys, xs = y[on], x[on]
            on = field[ys, xs]
            ys, xs = ys[on], xs[on]
            near_px = len(ys)
            near = float(counts[ys, xs].sum())
            off_px = area - near_px
            if near_px and off_px > 0 and total > near:
                grid[i, j] = (near / near_px) / ((total - near) / off_px)
    centre = len(span) // 2
    out = {"max_shift": int(max_shift), "grid": grid,
           "at0": _number(grid[centre, centre]), "best": None,
           "best_shift": None, "random_median": None, "random_max": None}
    finite = np.isfinite(grid)
    if finite.any():
        best = np.unravel_index(np.argmax(np.where(finite, grid, -np.inf)),
                                grid.shape)
        out["best"] = _number(grid[best])
        out["best_shift"] = (int(span[best[0]]), int(span[best[1]]))
        far = np.hypot(*np.meshgrid(span, span, indexing="ij")) >= NULL_MIN_PX
        null = grid[far & finite]
        if null.size:
            out["random_median"] = float(np.median(null))
            out["random_max"] = float(null.max())
    return out


def _number(value):
    value = float(value)
    return value if np.isfinite(value) else None


def scan_summary(scan):
    """The scan without its grid, for a log line or a JSON record."""
    return {key: value for key, value in scan.items() if key != "grid"}


def describe(numbers, scan):
    """Two lines for 1c's log and the preview: the split and the check."""
    def density(value):
        return "—" if value is None else f"{value:.3g} 个/µm²"

    def ratio(value):
        return "—" if value is None else f"{value:.2f}"

    first = (f"样品附近 {numbers['near']:,} 个（{density(numbers['near_density'])}）"
             f"，样品外 {numbers['off']:,} 个（{density(numbers['off_density'])}）"
             f"，比值 {ratio(numbers['ratio'])}")
    if scan["best_shift"] is None:
        second = "对齐检查：事件太少，算不出"
    else:
        down, right = scan["best_shift"]
        second = (f"对齐检查（样品平移 ±{scan['max_shift']} px）：不平移 {ratio(scan['at0'])}，"
                  f"最高 {ratio(scan['best'])} 在下移 {down}、右移 {right} px；"
                  f"平移 ≥ {NULL_MIN_PX:g} px（相当于随机放样品）中位 "
                  f"{ratio(scan['random_median'])}、最高 {ratio(scan['random_max'])}")
    return first, second

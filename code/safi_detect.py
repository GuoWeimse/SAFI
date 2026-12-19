"""Detecting single-molecule bursts and localising them to sub-pixel accuracy.

This is a port of the group's MATLAB pipeline (iQ_pkfnd_* + iQ_ProtnCount_v9_v2 +
iQ_autoGaussianSurfML), with the parts that are dead code in the original left out
and the parts that are load-bearing kept faithful:

* band-pass pre-filter: selectable ``a-c`` or the shipped MATLAB main-path
  raw-minus-box form ``b-c``; the latter is the compatibility default.
* threshold: mean plus k times the sample std of the lowest 90% of pixels,
  applied per 10x50-pixel block by default as in ``iQ_pkfnd_th_seg``.
* candidates: strict local maxima over a punctured mask_sz x mask_sz window.
* fit: 6-parameter axis-aligned 2D Gaussian on a mask_sz x mask_sz window.

Shape-based quality cuts are deliberately kept out of detection -- as in the
original, they belong to the filtering stage so a threshold sweep can see the
unfiltered counts.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.optimize import least_squares

# camera / optics defaults, from the group's filter script
import safi_config as cfg

# CAM_set and EM_wave_FP in the group's s3; they only enter the Thompson
# localisation error, but that cut is doing most of the filtering, so they
# belong on the panel rather than buried here
CAM_GAIN = float(cfg.get("cam_gain"))
CAM_SENS = float(cfg.get("cam_sens"))
CAM_QE = float(cfg.get("cam_qe"))
EM_WAVE_NM = float(cfg.get("em_wave_nm"))    # 580 = resorufin emission
PIXEL_NM = float(cfg.get("pixel_nm"))


#: iQ_pkfnd_th(_seg).m smooth with fspecial('gaussian', 11, 100/Pixel_x): an
#: 11 x 11 kernel, 5 px each side, whatever sigma is (D-054)
GAUSS_RADIUS = 5


def bandpass(frame: np.ndarray, pixel_nm: float = PIXEL_NM, mode: str = "b-c"):
    """Band-pass the frame and return (detection_image, fit_image).

    ``mode='a-c'`` compares the smoothed image against its own local mean, so the
    two terms share the same noise and the residual floor is low. ``mode='b-c'``
    reproduces the shipped main path, which subtracts the same local mean from the
    *unsmoothed* frame.

    The Gaussian keeps MATLAB's fixed 11 x 11 support (D-054). Until 2026-11-05
    it was cut at 5 sigma, int(5*sigma + 0.5) px a side: also 5 between 90.9 and
    111.1 nm/px (106.4, 106.7 -- the same numbers bit for bit), but 3 at 160 nm,
    where the detection image then differed from MATLAB's by up to 3e-5 counts
    (3.5e-9 relative on a-c, measured on 11-04 rz100-405).
    """
    a = ndimage.gaussian_filter(frame, sigma=100.0 / pixel_nm, mode="nearest",
                                radius=GAUSS_RADIUS)
    c = ndimage.uniform_filter(a, size=15, mode="nearest")
    detect = (a - c) if mode == "a-c" else (frame - c)
    return detect, frame - c


def _level(mu, sd, k, mode, abs_offset):
    """Threshold from a background mean/std pair.

    ``kstd`` is mean + k*std, the usual iQ_pkfnd. ``abs`` is mean + a fixed
    count offset, which is what iQ_pkfnd_th_std does: with k*std the bar rises
    on a noisier frame, so the detection rate is coupled to the noise. A fixed
    offset decouples them, which matters when comparing conditions whose noise
    differs.
    """
    return mu + (k * sd if mode != "abs" else abs_offset)


def global_threshold(detect: np.ndarray, k: float, keep_frac: float = 0.90,
                     mode: str = "kstd", abs_offset: float = 0.0):
    """One threshold for the whole frame, from its lowest ``keep_frac`` pixels.

    Excluding the brightest decile keeps the molecules themselves from inflating
    the level they are judged against. Returns (threshold, mean, std).
    """
    flat = detect.ravel()
    n = int(round(flat.size * keep_frac)) + 1
    low = np.partition(flat, n - 1)[:n]
    mu = low.mean()
    sd = low.std(ddof=1)
    return _level(mu, sd, k, mode, abs_offset), mu, sd


def _block_stats(blk, keep_frac):
    """Mean/std of a block's lowest ``keep_frac`` pixels, as subview_mean_std."""
    n = min(blk.size, int(round(blk.size * keep_frac)) + 1)
    low = np.partition(blk, n - 1)[:n]
    return low.mean(), (low.std(ddof=1) if n > 1 else 0.0)


def segment_threshold(detect: np.ndarray, k: float, seg_sz, keep_frac=0.90,
                      mode: str = "kstd", abs_offset: float = 0.0,
                      compat: str = "matlab"):
    """Local ``mean + k*std``, one level per block -- subview_mean_std.m.

    Returns a threshold *image* plus the mean/std images, so the caller can use
    them exactly like the scalars from global_threshold. Every block is judged
    against the lowest ``keep_frac`` of its own pixels, so a corner sitting
    outside the bright centre of the laser spot is not held to the whole
    frame's level.

    ``compat="matlab"`` reproduces subview_mean_std.m and iQ_pkfnd_th_seg.m
    exactly, including two things that are almost certainly accidents in the
    original but decide which pixels pass:

    * the block a candidate is *judged against* is
      ``floor(row_1based / row_sz) + 1``, while the block its statistics were
      *computed from* is ``1 + row_sz*(i-1) .. row_sz*i``. Those differ by one
      row, so 1-based row 10 is measured with segment 1's pixels and compared
      against segment 2's level.
    * subview_mean_std.m extends its last row block to the frame edge only for
      non-last columns, and never extends the last column block.

    ``compat="fixed"`` is the self-consistent version: each block is judged
    against its own statistics and both last blocks absorb the remainder.

    On 99 real frames of pd-tio2/pbs2 at th=7 and th=8 the matlab path
    reproduces s1's candidate list exactly (895/895 and 234/234); the fixed
    path differs for about 3% of candidates, two thirds of them sitting on a
    block boundary. See tests/test_matlab_detect_compat.py.
    """
    nr, nc = detect.shape
    row_sz, col_sz = max(1, int(seg_sz[0])), max(1, int(seg_sz[1]))
    n_r, n_c = max(1, nr // row_sz), max(1, nc // col_sz)
    mu_blk = np.zeros((n_r, n_c))
    sd_blk = np.zeros((n_r, n_c))

    if compat == "matlab":
        # three loops, as the .m file has them
        for i in range(n_r - 1):
            for j in range(n_c - 1):
                mu_blk[i, j], sd_blk[i, j] = _block_stats(
                    detect[row_sz * i:row_sz * (i + 1),
                           col_sz * j:col_sz * (j + 1)].ravel(), keep_frac)
        i = n_r - 1                      # last row, extended to the edge
        for j in range(n_c - 1):
            mu_blk[i, j], sd_blk[i, j] = _block_stats(
                detect[row_sz * i:nr,
                       col_sz * j:col_sz * (j + 1)].ravel(), keep_frac)
        j = n_c - 1                      # last column, never extended
        for i in range(n_r):
            mu_blk[i, j], sd_blk[i, j] = _block_stats(
                detect[row_sz * i:row_sz * (i + 1),
                       col_sz * j:col_sz * (j + 1)].ravel(), keep_frac)
        # ... and the off-by-one lookup: 1-based coordinate over block size
        rows = np.minimum((np.arange(nr) + 1) // row_sz, n_r - 1)
        cols = np.minimum((np.arange(nc) + 1) // col_sz, n_c - 1)
        mu_im = mu_blk[np.ix_(rows, cols)]
        sd_im = sd_blk[np.ix_(rows, cols)]
        return _level(mu_im, sd_im, k, mode, abs_offset), mu_im, sd_im

    r_edges = [i * row_sz for i in range(n_r)] + [nr]
    c_edges = [j * col_sz for j in range(n_c)] + [nc]
    th = np.empty(detect.shape, float)
    mu_im = np.empty(detect.shape, float)
    sd_im = np.empty(detect.shape, float)
    for i in range(n_r):
        r0, r1 = r_edges[i], r_edges[i + 1]
        for j in range(n_c):
            c0, c1 = c_edges[j], c_edges[j + 1]
            mu, sd = _block_stats(detect[r0:r1, c0:c1].ravel(), keep_frac)
            th[r0:r1, c0:c1] = _level(mu, sd, k, mode, abs_offset)
            mu_im[r0:r1, c0:c1] = mu
            sd_im[r0:r1, c0:c1] = sd
    return th, mu_im, sd_im


def candidate_peaks(detect: np.ndarray, thresh, mask_sz: int = 13,
                    compat: str = "matlab"):
    """Local maxima above ``thresh``, far enough from the edge to fit.

    ``thresh`` is a scalar for the global threshold, or an image of the same
    shape for the per-segment one -- the comparison broadcasts either way.

    Returns integer (row, col) pairs, brightest first.

    Threshold first, then test local maximality only at the pixels that survived.
    Running a 13x13 maximum filter over all 262 144 pixels to locate the handful
    that clear the threshold is the wrong way round: at k=7 about seven pixels
    per frame qualify, so the filter does ~37 000x more work than needed. Same
    output, an order of magnitude faster.

    ``compat="matlab"`` follows iQ_pkfnd_th_seg.m on two points:

    * the usable band is 1-based ``ceil(sz/2) < x < nc - ceil(sz/2)``, i.e.
      0-based ``half+1 .. nc-half-3`` for an odd sz -- one pixel narrower at
      the far edge than the window alone requires.
    * ``im_bk > imdilate(im_bk, mask)`` with the centre removed from the mask,
      so a pixel must be *strictly* greater than every neighbour; two equal
      adjacent pixels both lose.

    ``compat="fixed"`` keeps every pixel a full window fits around and lets a
    plateau's pixels through on ``>=``.
    """
    half = mask_sz // 2
    hot = detect > thresh
    # MATLAB drops one more pixel at the high edge than the window needs
    top = half + 1 if compat == "matlab" else half
    hot[:half + 1, :] = False
    hot[-top - 1:, :] = False
    hot[:, :half + 1] = False
    hot[:, -top - 1:] = False

    rr, cc = np.nonzero(hot)
    if rr.size == 0:
        return np.empty((0, 2), int)

    strict = compat == "matlab"
    if rr.size > detect.size // (4 * mask_sz * mask_sz):
        # so many candidates that the per-pixel window scan would cost more than
        # one pass of the separable filter -- fall back to it
        if strict:
            foot = np.ones((mask_sz, mask_sz), bool)
            foot[half, half] = False
            neigh_max = ndimage.maximum_filter(detect, footprint=foot,
                                               mode="constant", cval=-np.inf)
            keep = detect[rr, cc] > neigh_max[rr, cc]
        else:
            neigh_max = ndimage.maximum_filter(detect, size=mask_sz,
                                               mode="nearest")
            keep = detect[rr, cc] >= neigh_max[rr, cc]
    else:
        keep = np.empty(rr.size, bool)
        for i in range(rr.size):
            r, c = rr[i], cc[i]
            win = detect[r - half:r + half + 1, c - half:c + half + 1]
            if strict:
                centre = win[half, half]
                # max of the window with the centre excluded
                neigh = max(win[:half, :].max(initial=-np.inf),
                            win[half + 1:, :].max(initial=-np.inf),
                            win[half, :half].max(initial=-np.inf),
                            win[half, half + 1:].max(initial=-np.inf))
                keep[i] = centre > neigh
            else:
                keep[i] = detect[r, c] >= win.max()
    rr, cc = rr[keep], cc[keep]
    if rr.size == 0:
        return np.empty((0, 2), int)
    order = np.argsort(detect[rr, cc])[::-1]
    return np.stack([rr[order], cc[order]], axis=1)


def _residual(p, x, y, z):
    amp, off, x0, y0, sx, sy = p
    model = off + amp * np.exp(-0.5 * (((x - x0) / sx) ** 2 + ((y - y0) / sy) ** 2))
    return model - z


def _jacobian(p, x, y, z):
    amp, off, x0, y0, sx, sy = p
    dx, dy = x - x0, y - y0
    e = np.exp(-0.5 * ((dx / sx) ** 2 + (dy / sy) ** 2))
    ae = amp * e
    return np.column_stack([
        e,                          # d/d amp
        np.ones_like(e),            # d/d offset
        ae * dx / sx ** 2,          # d/d x0
        ae * dy / sy ** 2,          # d/d y0
        ae * dx ** 2 / sx ** 3,     # d/d sigma_x
        ae * dy ** 2 / sy ** 3,     # d/d sigma_y
    ])


def fit_spot(image: np.ndarray, row: int, col: int, mask_sz: int = 13,
             pixel_nm: float = PIXEL_NM):
    """Fit one 2D Gaussian on a ``mask_sz`` window centred on (row, col).

    Coordinates come back in absolute image pixels. ``intensity`` is the discrete
    sum of the fitted Gaussian above its own baseline over the window, matching
    ``Int = sum(G - b)`` in the MATLAB.
    """
    half = mask_sz // 2
    r0, r1 = row - half, row + half + 1
    c0, c1 = col - half, col + half + 1
    if r0 < 0 or c0 < 0 or r1 > image.shape[0] or c1 > image.shape[1]:
        return None

    win = image[r0:r1, c0:c1].astype(np.float64)
    ys, xs = np.mgrid[r0:r1, c0:c1]
    x, y, z = xs.ravel().astype(float), ys.ravel().astype(float), win.ravel()

    off0 = np.median(z)
    amp0 = z.max() - off0
    if amp0 <= 0:
        return None
    p0 = [amp0, off0, float(col), float(row), 1.0, 1.0]
    lo = [-np.inf, -np.inf, col - half, row - half, 0.05, 0.05]
    hi = [np.inf, np.inf, col + half, row + half, float(mask_sz), float(mask_sz)]
    try:
        sol = least_squares(_residual, p0, jac=_jacobian, bounds=(lo, hi),
                            args=(x, y, z), max_nfev=60, xtol=1e-6, ftol=1e-6,
                            gtol=1e-6)
    except Exception:
        return None
    if not sol.success:
        return None

    amp, off, x0, y0, sx, sy = sol.x
    if amp <= 0:
        return None

    model = off + amp * np.exp(-0.5 * (((x - x0) / sx) ** 2 + ((y - y0) / sy) ** 2))
    resid = z - model
    ss_tot = float(np.sum((z - z.mean()) ** 2))
    intensity = float(np.sum(model - off))
    # per-column std of the residual, then averaged -- the MATLAB std_b
    std_b = float(np.mean(resid.reshape(win.shape).std(axis=0, ddof=1)))

    return {
        "row": y0, "col": x0,
        "x_nm": x0 * pixel_nm, "y_nm": y0 * pixel_nm,
        "amp": amp, "offset": off,
        "sigma_x_px": sx, "sigma_y_px": sy,
        "sigma_x_nm": sx * pixel_nm, "sigma_y_nm": sy * pixel_nm,
        "ellipticity": 2 * abs(sx - sy) / (sx + sy),
        "intensity": intensity,
        "std_b": std_b,
        "r2": 1 - float(np.sum(resid ** 2)) / ss_tot if ss_tot > 0 else np.nan,
        "peak_row": row, "peak_col": col,
    }


def localisation_error(sigma_nm, counts_signal, counts_bkg, pixel_nm=PIXEL_NM,
                       gain=CAM_GAIN, sens=CAM_SENS, qe=CAM_QE,
                       em_wave_nm=EM_WAVE_NM):
    """Thompson-style localisation precision in nm, as the group computes it.

    Counts are converted to detected photons through the EM gain, the camera
    sensitivity and the 3.65 eV electron-hole pair energy of silicon before the
    standard sigma^2/N + a^2/12N + 8*pi*sigma^4*b^2/(a*N)^2 expression.
    """
    h, c_light, ev = 6.626e-34, 299792458.0, 1.602e-19
    e_photon = h * (c_light / (em_wave_nm * 1e-9))
    n_e = (np.asarray(counts_signal, float) / gain) * (sens / qe) * 3.65
    n_p = np.maximum(n_e * ev / e_photon, 1e-9)
    b_e = (np.asarray(counts_bkg, float) / gain) * (sens / qe) * 3.65
    b_p = b_e * ev / e_photon
    s = np.asarray(sigma_nm, float)
    return np.sqrt(s ** 2 / n_p
                   + pixel_nm ** 2 / (12 * n_p)
                   + (8 * np.pi * s ** 4 * b_p ** 2) / (pixel_nm * n_p) ** 2)


COLUMNS = ["frame", "row", "col", "x_nm", "y_nm", "amp", "offset", "intensity",
           "sigma_x_px", "sigma_y_px", "sigma_x_nm", "sigma_y_nm", "ellipticity",
           "std_b", "r2", "snr", "peak_row", "peak_col", "err_x_nm", "err_y_nm",
           "ring_ratio"]
COL = {n: i for i, n in enumerate(COLUMNS)}


def analysis_region(shape, rois, select=(0, 0)):
    """Boolean union of the analysis ROIs; None when ``rois`` is empty.

    ``rois`` are the rotated-rect dicts the ROI editor produces;
    ``select`` is Par_frame_select already applied by the caller (kept in the
    signature so direct users get the same MATLAB default of "every ROI").
    """
    if not rois:
        return None
    import safi_regional as regional
    h, w = int(shape[-2]), int(shape[-1])
    rr, cc = np.mgrid[0:h, 0:w]
    points = np.column_stack([rr.ravel().astype(float), cc.ravel().astype(float)])
    flat = np.zeros(h * w, bool)
    for roi in rois:
        inside, _lx, _ly = regional.select_roi_points(
            points, regional.validate_roi(roi))
        flat |= inside.ravel()
    if not flat.any():
        raise ValueError("分析 ROI 不包含任何像素")
    return flat.reshape(h, w)


def detect_frame(frame, k, mask_sz=13, pixel_nm=PIXEL_NM, mode="b-c",
                 max_peaks=2000, seg_sz=None, th_mode="kstd", th_abs=0.0,
                 fit_method="matlab", region=None, compat=None,
                 fit_max_iter=None, fit_tol=None, fit_sigma_step=None,
                 fit_sigma_range=None):
    """Detect and fit every burst in one background-subtracted frame.

    ``seg_sz=(row_sz, col_sz)`` switches to the per-segment threshold of
    iQ_pkfnd_th_seg; None keeps the single global level. ``th_mode`` picks
    mean+k*std against mean+fixed offset, orthogonally to that. ``region`` is
    a boolean image: candidates outside it are dropped before fitting, the
    analysis-ROI masks of s1's create_mask.

    ``compat`` is "matlab" (reproduce s1's candidate selection exactly,
    off-by-ones included) or "fixed" (the self-consistent version); None reads
    ``detect_compat`` from the config, which ships as "matlab".

    Returns (records, n_candidates, (threshold, mean, std)). All spots in the
    frame are fitted in one batched solve.
    """
    import safi_fit as sf

    if compat is None:
        compat = cfg.get("detect_compat")
    detect, fitim = bandpass(frame, pixel_nm, mode)
    if seg_sz is None:
        thresh, mu, sd = global_threshold(detect, k, mode=th_mode,
                                          abs_offset=th_abs)
    else:
        thresh, mu, sd = segment_threshold(detect, k, seg_sz, mode=th_mode,
                                           abs_offset=th_abs, compat=compat)
    # the caller stores these per frame, so summarise the segmented case
    stats = (float(np.mean(thresh)), float(np.mean(mu)), float(np.mean(sd)))
    peaks = candidate_peaks(detect, thresh, mask_sz,
                            compat=compat)[:max_peaks]
    if region is not None and len(peaks):
        peaks = peaks[region[peaks[:, 0], peaks[:, 1]]]
    if len(peaks) == 0:
        return [], 0, stats

    half = mask_sz // 2
    windows = np.stack([fitim[r - half:r + half + 1, c - half:c + half + 1]
                        for r, c in peaks])
    p, cost, ok = sf.fit_batch_method(windows, peaks, mask_sz, fit_method,
                                      max_iter=fit_max_iter, tol=fit_tol,
                                      sigma_step=fit_sigma_step,
                                      sigma_range=fit_sigma_range)
    d = sf.derived(p, cost, windows, mask_sz, pixel_nm, peaks)
    d["ring_ratio"] = ring_ratio(windows, mask_sz)
    pr, pc = peaks[:, 0], peaks[:, 1]
    mu_p = mu[pr, pc] if np.ndim(mu) else mu
    sd_p = sd[pr, pc] if np.ndim(sd) else sd
    snr = (detect[pr, pc] - mu_p) / np.maximum(sd_p, 1e-9)

    rows = []
    for i in np.flatnonzero(ok):
        rec = {key: float(val[i]) for key, val in d.items()}
        rec["peak_row"] = float(peaks[i, 0])
        rec["peak_col"] = float(peaks[i, 1])
        rec["snr"] = float(snr[i])
        rows.append(rec)
    return rows, len(peaks), stats


def ring_ratio(windows: np.ndarray, mask_sz: int):
    """Mean of the eight nearest neighbours divided by the centre pixel.

    A diffraction-limited spot spreads over several pixels, so its immediate
    neighbours sit well above background and this lands near 0.5-0.7. A single
    hot pixel leaves its neighbours at background and scores near zero. This
    separates the two far more sharply than the fitted width does, because a
    six-parameter Gaussian fitted to a one-pixel spike simply collapses onto it
    and reports a plausible-looking width.
    """
    c = mask_sz // 2
    centre = windows[:, c, c]
    ring = (windows[:, c - 1:c + 2, c - 1:c + 2].sum(axis=(1, 2)) - centre) / 8.0
    edge = np.median(np.concatenate([windows[:, 0, :], windows[:, -1, :],
                                     windows[:, :, 0], windows[:, :, -1]], axis=1),
                     axis=1)
    denom = centre - edge
    return np.where(np.abs(denom) > 1e-9, (ring - edge) / denom, np.nan)


def to_array(rows, frames=None):
    """Pack fit dicts into a float array with the COLUMNS layout."""
    if not rows:
        return np.empty((0, len(COLUMNS)), np.float64)
    out = np.empty((len(rows), len(COLUMNS)), np.float64)
    for i, r in enumerate(rows):
        for name, j in COL.items():
            if name in ("err_x_nm", "err_y_nm"):
                continue
            out[i, j] = r.get(name, np.nan)
    out[:, COL["err_x_nm"]] = localisation_error(
        out[:, COL["sigma_x_nm"]], out[:, COL["intensity"]], out[:, COL["std_b"]],
        pixel_nm=PIXEL_NM)
    out[:, COL["err_y_nm"]] = localisation_error(
        out[:, COL["sigma_y_nm"]], out[:, COL["intensity"]], out[:, COL["std_b"]],
        pixel_nm=PIXEL_NM)
    return out


# Accept windows from the group's FIL matrix in iQpalm_..._filter.m, plus a
# neighbour test.
#
# The sigma window is the group's, but on this dataset it does not do the job on
# its own: a fit to a single hot pixel collapses and reports sigma ~ 106 nm, which
# clears their 100 nm floor. min_ring_ratio is the added cut -- see ring_ratio().
# No goodness-of-fit cut: the PSF covers few enough pixels that r^2 stays near 0.1
# even for clean events, so it carries no signal here.
DEFAULT_FILTER = cfg.event_filter()


# Which bit of ``filter_reasons`` each criterion owns. Persisted in the event
# catalogue, so the numbers are frozen: append new criteria at the top end and
# never renumber, or an old product's reasons decode as the wrong cuts.
FILTER_BITS = {
    "sigma": 1 << 0,
    "intensity": 1 << 1,
    "err": 1 << 2,
    "sgmxy": 1 << 3,
    "ellipticity": 1 << 4,
    "sm": 1 << 5,
    "r2": 1 << 6,
    "ring_ratio": 1 << 7,
    "sgm_or_int": 1 << 8,
    "frame_n": 1 << 9,     # FIL_N in s3; its MATLAB body was commented out
    # 1c's near-sample rule when it keeps only those (D-058/D-059), set by
    # step3_events.filter_pass, not by apply_filter: it needs the dataset's
    # mask. No MATLAB counterpart
    "near_sample": 1 << 10,
}


def apply_filter(arr: np.ndarray, flt: dict = None, reasons: bool = False):
    """Boolean mask of events passing the shape/quality cuts.

    ``flt["enabled"]`` switches individual criteria off, the way row 1 of the
    MATLAB FIL matrix does. A disabled criterion is skipped outright rather than
    having its bounds widened to +-inf: ring_ratio and r2 can be NaN, and
    ``NaN >= -inf`` is False, so widening would still discard those rows.
    A filter dict with no "enabled" key behaves as it always did.

    With ``reasons=True`` also returns a uint16 array with one bit per criterion
    that rejected each event (see ``FILTER_BITS``). Bits, not a single code,
    because an event usually fails several cuts at once and the question worth
    answering is "which cut is doing the work" -- a first-failure code would
    credit whichever criterion happened to be tested first.
    """
    f = DEFAULT_FILTER if flt is None else flt
    if len(arr) == 0:
        empty = np.zeros(0, bool)
        return (empty, np.zeros(0, np.uint16)) if reasons else empty
    on = f.get("enabled", {})
    keep = np.ones(len(arr), bool)
    why = np.zeros(len(arr), np.uint16)
    sx, sy = arr[:, COL["sigma_x_nm"]], arr[:, COL["sigma_y_nm"]]
    it = arr[:, COL["intensity"]]
    slo, shi = f["sigma_nm"]
    # a parsed sgm_flt row carries its own per-axis lower bounds (FIL(2,1/2))
    xlo, xhi = f.get("sigma_x_nm", (slo, shi))
    ylo, yhi = f.get("sigma_y_nm", (slo, shi))
    ilo, ihi = f["intensity"]

    def cut(name, ok):
        """AND one criterion into the verdict and record who rejected what."""
        nonlocal keep
        why[~ok] |= FILTER_BITS[name]
        keep &= ok

    if on.get("frame_n"):
        # FIL_N: keep only events whose frame index lies in [min, max]
        nlo, nhi = f.get("frame_n", (0.0, float("inf")))
        cut("frame_n", (arr[:, COL["frame"]] >= nlo)
            & (arr[:, COL["frame"]] <= nhi))
    if on.get("sgm_or_int"):
        # FIL(1,10). sigma and intensity stop being two independent AND cuts and
        # become a union: a dim but well-formed spot and a bright but marginal
        # one both survive, where the AND form would drop both.
        s_min, i_min = f["sgm_or_int"]
        shape_first = ((sx > xlo) & (sy > ylo) & (sx < xhi) & (sy < yhi)
                       & (it > i_min) & (it < ihi))
        bright_first = ((it > ilo) & (it < ihi) & (sx > s_min) & (sy > s_min)
                        & (sx < xhi) & (sy < yhi))
        cut("sgm_or_int", shape_first | bright_first)
    else:
        if on.get("sigma", True):
            cut("sigma", (sx >= xlo) & (sx <= xhi) & (sy >= ylo) & (sy <= yhi))
        if on.get("intensity", True):
            cut("intensity", (it >= ilo) & (it <= ihi))

    if on.get("err", True):
        elo, ehi = f["err_nm"]
        cut("err", ((arr[:, COL["err_x_nm"]] >= elo)
                    & (arr[:, COL["err_x_nm"]] <= ehi)
                    & (arr[:, COL["err_y_nm"]] >= elo)
                    & (arr[:, COL["err_y_nm"]] <= ehi)))
    if on.get("sgmxy"):
        # FIL(1,9): a window on the sigma_x * sigma_y product
        lo, hi = f["sgmxy"]
        cut("sgmxy", (sx * sy > lo) & (sx * sy < hi))
    if on.get("ellipticity", True):
        cut("ellipticity", arr[:, COL["ellipticity"]] <= f["max_ellipticity"])
    if on.get("sm"):
        # SM_flt: the ceiling that defines a single-molecule event, ~400 nm.
        # Narrower than the sigma window and applied on top of it.
        cut("sm", (sx < f["sm_flt"]) & (sy < f["sm_flt"]))
    if on.get("r2", True):
        cut("r2", arr[:, COL["r2"]] >= f["min_r2"])
    if on.get("ring_ratio", True):
        cut("ring_ratio",
            arr[:, COL["ring_ratio"]] >= f.get("min_ring_ratio", -np.inf))
    return (keep, why) if reasons else keep


def reason_tally(why, keep, bits=None):
    """[(criterion, rejected, sole_reason)] sorted by how much each cut removed.

    ``sole_reason`` is the count this criterion rejected *alone*. It is the
    number that matters when deciding whether a cut is earning its place: a
    criterion that only ever fires alongside others can be loosened without
    changing the outcome.
    """
    bits = bits or FILTER_BITS
    why = np.asarray(why, np.uint16)
    out = []
    for name, bit in bits.items():
        hit = (why & bit) != 0
        if not hit.any():
            continue
        alone = hit & (why == bit)
        out.append((name, int(hit.sum()), int(alone.sum())))
    return sorted(out, key=lambda r: -r[1])

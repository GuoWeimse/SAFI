"""Two representations of one fit, and the explicit conversion between them.

A ThunderSTORM fit and a MATLAB ``iQ_ProtnCount`` fit report different
physical quantities. Making the two file formats line up does **not** make the
numbers interchangeable, so nothing here averages, borrows or silently reuses a
quantity across the two definitions:

* **TS native** keeps the plugin's own meanings -- ``intensity`` is the
  analytically integrated photon count of the PSF model, coordinates are
  0-based with pixel centres at half-integers, ``uncertainty`` is Thompson on
  photon-domain inputs.
* **MATLAB native** keeps ``iQ_ProtnCount_v9.m:74-75``'s meanings -- ``amp`` is
  the model's *peak amplitude*, ``Int`` is the **finite-window** sum of the
  fitted surface minus its offset, ``std_b`` is the residual's per-column std
  averaged, everything in ADU, coordinates 1-based with pixel centres at
  integers.

The one quantity both sides genuinely share is the Thompson expression itself
(``fig_show_v7_4.m:27-32`` and ``MoleculeDescriptor.java:312-313`` are the same
equation); they disagree only on what N, b and sigma to put into it. So this
module computes each side's inputs by that side's rules and evaluates the
shared formula twice, rather than copying one result into the other.

Anything that cannot be computed is reported as NaN and listed in the
conversion record. It is never filled with 0, which reads downstream as a
measured zero.
"""
from __future__ import annotations

import numpy as np

TWO_PI = 2.0 * np.pi


# ------------------------------------------------------------------ TS native
def peak_amplitude(intensity, sigma):
    """The model's peak height from its integrated intensity.

    ``SymmetricGaussianPSF.get_value`` is
    ``offset + intensity / (2*pi*sigma^2) * exp(-r^2 / 2*sigma^2)``, so the
    value at the centre above the offset is ``intensity / (2*pi*sigma^2)``.

    This is the quantity MATLAB calls ``amp`` (``results.a``). The bridge used
    to write ``amp = intensity``, i.e. the total photon count in the amplitude
    column -- and since it also wrote ``Int = intensity``, MATLAB columns 13
    and 15 came out as the same number, both wrong.
    """
    sigma = np.asarray(sigma, float)
    intensity = np.asarray(intensity, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        amp = intensity / (TWO_PI * sigma * sigma)
    return np.where(np.isfinite(amp), amp, np.nan)


def thompson_xy(sigma_nm, photons, bkgstd_photons, pixel_nm, em_gain=False):
    """Thompson localisation precision, the CCD and EMCCD forms.

    ``MoleculeDescriptor.java:312-313`` (CCD)::

        xyVar = (sigma^2 + a^2/12)/N + 8*pi*sigma^4*b^2 / (a^2 * N^2)

    and :313 with ``2*sigma^2`` in the first term when EM gain is on (the
    excess-noise factor). ``fig_show_v7_4.m:27-32`` is the same expression with
    the first two terms written separately. Returns NaN where an input is
    missing or non-positive rather than a number that looks measured.
    """
    sigma2 = np.asarray(sigma_nm, float) ** 2
    n = np.asarray(photons, float)
    b = np.asarray(bkgstd_photons, float)
    a = float(pixel_nm)
    first = (2.0 * sigma2 if em_gain else sigma2) + a * a / 12.0
    with np.errstate(divide="ignore", invalid="ignore"):
        var = first / n + (8.0 * np.pi * sigma2 * sigma2 * b * b) / (a * a * n * n)
        out = np.sqrt(var)
    bad = ~np.isfinite(out) | (n <= 0)
    return np.where(bad, np.nan, out)


# -------------------------------------------------------------- window sums
def window_integral(values, model, offset):
    """MATLAB's ``Int = sum(sum(results.G - results.b))``.

    A **finite-window** sum of the fitted surface minus the fitted offset, over
    exactly the pixels that were fitted. Not the analytic 2*pi*sigma^2*A: for a
    sigma of 1.6 px in a 7x7 window the two differ by several percent, and the
    gap grows with sigma, so substituting one for the other biases every
    intensity-based cut and every Thompson N.

    ``values`` is unused here and accepted only to keep the call sites of the
    two window quantities symmetric.
    """
    del values
    model = np.asarray(model, float)
    return float(np.sum(model - float(offset)))


def residual_column_std(values, model, size):
    """MATLAB's ``std_b = mean(std(zi - results.G))``.

    ``std`` of a matrix in MATLAB is the **per-column** standard deviation, so
    this is the mean of the per-column stds of the residual over the fit
    window -- not ``std`` of every residual pixel at once, which is what
    ThunderSTORM's ``residuals_std`` (and therefore its ``bkgstd``) computes.
    The two agree only when the residual is homoscedastic across columns.

    MATLAB's ``std`` normalises by N-1; numpy's default is N, so ``ddof=1``
    is explicit here.
    """
    residual = np.asarray(values, float) - np.asarray(model, float)
    n = int(size)
    if residual.size != n * n or n < 2:
        return float("nan")
    # the window is stored row-major (Java order), so MATLAB's columns are
    # this array's columns once reshaped
    grid = residual.reshape(n, n)
    return float(np.mean(np.std(grid, axis=0, ddof=1)))


# --------------------------------------------------------- origin convention
#: Offsets between the three pixel-coordinate conventions, in pixels.
#:
#: Verified by :func:`calibrate_origin`, not assumed. The three are
#:
#: * ``python`` -- 0-based, pixel centre at integer (SAFI's events array),
#: * ``matlab`` -- 1-based, pixel centre at integer (``meshgrid(peak-sz : ...)``
#:   indexes ``im_bk``, so index k *is* pixel k's centre),
#: * ``ts``     -- 0-based, pixel centre at half-integer
#:   (``MultipleLocationsImageFitting.java:93`` adds ``xInt + 0.5``).
ORIGIN_OFFSETS = {("python", "matlab"): 1.0,
                  ("python", "ts"): 0.5,
                  ("ts", "matlab"): 0.5}


def convert_origin(coordinate, source, target):
    """Move a pixel coordinate between two conventions.

    The +0.5 is applied through this table, from a calibrated offset, rather
    than added at whichever call site happened to need it. Two call sites that
    each "just add 0.5" cannot be checked against one another.
    """
    if source == target:
        return np.asarray(coordinate, float)
    delta = ORIGIN_OFFSETS.get((source, target))
    if delta is None:
        delta = ORIGIN_OFFSETS.get((target, source))
        if delta is None:
            raise ValueError(f"没有 {source} → {target} 的坐标原点换算")
        delta = -delta
    return np.asarray(coordinate, float) + delta


def synthetic_spot(shape, x_true, y_true, sigma, amplitude, offset,
                   convention="python"):
    """One noiseless Gaussian spot at a known sub-pixel position.

    ``x_true``/``y_true`` are given in ``convention``; the spot is rendered by
    sampling the Gaussian at each pixel's **centre**, which is what defines
    the origin convention in the first place. This is the ground truth
    :func:`calibrate_origin` regresses against, so it deliberately does not
    use any of the fitters' own code.
    """
    height, width = shape
    x0 = float(convert_origin(x_true, convention, "python"))
    y0 = float(convert_origin(y_true, convention, "python"))
    ys, xs = np.mgrid[0:height, 0:width]
    r2 = (xs - x0) ** 2 + (ys - y0) ** 2
    return offset + amplitude * np.exp(-r2 / (2.0 * sigma * sigma))


#: Measured origin offsets, from :func:`calibrate_origin` on synthetic spots
#: at known sub-pixel positions (see ``tests/test_representation.py``).
#:
#: ``python`` is the reference because both fitters in this port report in it:
#: ``_fit_candidates`` builds its sub-image grid in **full-image** integer
#: coordinates and ``fit_batch_matlab`` takes 0-based array ``centres``, so
#: both return a 0-based index whose integer value is that pixel's centre.
#: Measured slope 1.000000, offset 0.000000 px, residual < 4e-15 px.
#:
#: The plugin's own ``+0.5`` (``MultipleLocationsImageFitting.java:93``) is a
#: real half-pixel shift, not a re-basing: its grid is **local**
#: (``initializeGrid``: ``-subimageSize..+subimageSize``), so the fit returns a
#: window-relative x and ``+ xInt + 0.5`` puts the origin on the pixel's
#: corner. This port drops that step, which is why a SAFI-written TS CSV sat
#: half a pixel (53.2 nm at 106.4 nm/px) from the plugin's own.
ORIGIN_CALIBRATION = {
    "reference": "python",
    "python": {"offset_px": 0.0, "slope": 1.0, "source": "合成点回归"},
    "ts": {"offset_px": 0.5, "slope": 1.0,
           "source": "Java 局部网格 + xInt + 0.5"},
    "matlab": {"offset_px": 1.0, "slope": 1.0,
               "source": "meshgrid(peak±sz) 的 1-based 索引"},
}


def ts_native(molecule, *, pixel_nm, em_gain=False):
    """One fitted molecule in the plugin's own terms.

    Coordinates are moved to the plugin's convention, ``intensity`` stays the
    analytically integrated photon count, and ``uncertainty`` is Thompson on
    photon-domain inputs. ``chi2`` is passed through when the fitter produced
    one and left NaN otherwise -- the plugin computes it only for the LSQ
    family (``MultipleLocationsImageFitting.java:159-165`` returns early for
    anything else), so a NaN here means "this fitter does not define it", not
    "we failed to compute it".
    """
    sigma = molecule.get("sigma", molecule.get("sigma1", np.nan))
    sigma2 = molecule.get("sigma2", sigma)
    x = float(convert_origin(molecule.get("x", np.nan), "python", "ts"))
    y = float(convert_origin(molecule.get("y", np.nan), "python", "ts"))
    intensity = float(molecule.get("intensity", np.nan))
    bkgstd = float(molecule.get("bkgstd", np.nan))
    sigma_nm = float(np.sqrt(abs(sigma * sigma2))) * float(pixel_nm)
    return {
        "x_nm": x * float(pixel_nm), "y_nm": y * float(pixel_nm),
        "x_px": x, "y_px": y,
        "sigma_nm": sigma_nm,
        "intensity_photon": intensity,
        "offset_photon": float(molecule.get("offset", np.nan)),
        "bkgstd_photon": bkgstd,
        "chi2": float(molecule.get("chi2", np.nan)),
        "uncertainty_nm": float(thompson_xy(sigma_nm, intensity, bkgstd,
                                            pixel_nm, em_gain=em_gain)),
    }


def matlab_native(molecule, *, pixel_nm, camera=None, cam_set=None):
    """One fitted molecule in ``iQ_ProtnCount_v9``'s terms, in ADU.

    Needs the fit window (``molecule["_window"]``, attached by the fitters when
    ``keep_window`` is on) because two of MATLAB's four intensity quantities
    are defined over it. Without it the two are NaN and listed as missing --
    substituting the analytic integral or the plugin's ``bkgstd`` would put a
    different physical quantity in a column that names MATLAB's.

    ``camera`` converts the molecule's photon-domain values back to the ADU the
    MATLAB columns are in; without one the fit's own units are passed through.
    ``cam_set`` is MATLAB's ``[CCD_gain, CCD_sens, CCD_QE]`` plus the photon
    energy terms, used only for its own Thompson N -- see
    :func:`matlab_photons`.
    """
    sigma_x = float(molecule.get("sigma", molecule.get("sigma1", np.nan)))
    sigma_y = float(molecule.get("sigma2", sigma_x))
    counts = dict(molecule)
    if camera is not None:
        counts["intensity"] = camera.photons_to_counts(
            molecule.get("intensity", np.nan))
        counts["offset"] = camera.photons_to_counts(
            molecule.get("offset", np.nan))
        counts["bkgstd"] = camera.photons_to_counts(
            molecule.get("bkgstd", np.nan))
    amp = float(peak_amplitude(counts.get("intensity", np.nan), sigma_x))
    offset = float(counts.get("offset", np.nan))

    window = molecule.get("_window")
    integral, column_std = np.nan, np.nan
    missing = []
    if window is not None:
        values = np.asarray(window["values"], float)
        model = np.asarray(window["model"], float)
        # the fit itself runs in ADU (AnalysisPlugIn.java filters and fits the
        # count image; only the finished molecule is converted), so the window
        # is already in MATLAB's units unless a caller says otherwise
        if camera is not None and window.get("units") == "PHOTON":
            values = camera.photons_to_counts(values)
            model = camera.photons_to_counts(model)
        integral = window_integral(values, model, offset)
        column_std = residual_column_std(values, model, window["size"])
    else:
        missing = ["Int", "std_b"]

    # MATLAB's own Thompson, on its own inputs: N from Int, b from std_b,
    # per-axis sigma in nm (fig_show_v7_4.m:27-32)
    photons = matlab_photons(integral, cam_set)
    bkg_photons = matlab_photons(column_std, cam_set)
    err_x = float(thompson_xy(sigma_x * float(pixel_nm), photons,
                              bkg_photons, pixel_nm))
    err_y = float(thompson_xy(sigma_y * float(pixel_nm), photons,
                              bkg_photons, pixel_nm))
    x = float(convert_origin(molecule.get("x", np.nan), "python", "matlab"))
    y = float(convert_origin(molecule.get("y", np.nan), "python", "matlab"))
    return {
        "mu_x_px": x, "mu_y_px": y,
        "mu_x_nm": x * float(pixel_nm), "mu_y_nm": y * float(pixel_nm),
        "sigma_x_px": sigma_x, "sigma_y_px": sigma_y,
        # column 9 uses Pixel_x for sigma_y too (iQ_ProtnCount_v9.m:86);
        # reproduced rather than corrected -- the target is a table MATLAB
        # consumes, not a better MATLAB
        "sigma_x_nm": sigma_x * float(pixel_nm),
        "sigma_y_nm": sigma_y * float(pixel_nm),
        "amp_counts": amp, "background_counts": offset,
        "int_counts": integral, "std_b_counts": column_std,
        "err_x_nm": err_x, "err_y_nm": err_y,
        "missing": missing,
    }


#: MATLAB's camera conversion, ``fig_show_v7_4.m:21-26``:
#: ``N_e = (counts/g)*(S/QE)*3.65``, ``N_p = N_e*ev/E_ph``.
#: ``ev``/``E_ph`` come from the emission wavelength, so the defaults here are
#: the reference script's own (EM_wave_FP = 580 nm).
MATLAB_CAM_SET = {"gain": 300.0, "sensitivity": 67.12, "qe": 0.97,
                  "eh_pair_eV": 3.65, "emission_nm": 580.0}


def matlab_photons(counts, cam_set=None):
    """MATLAB's counts -> photons, for its own Thompson inputs.

    This is a different chain from ThunderSTORM's ``photons2ADU``/``gainEM``,
    which is the whole point of keeping two representations: the same number of
    ADU becomes a different photon count on each side, so neither side's N may
    be reused for the other's precision formula.
    """
    cs = dict(MATLAB_CAM_SET, **(cam_set or {}))
    counts = np.asarray(counts, float)
    # ev / E_ph: photon energy in eV for the emission wavelength
    e_photon_ev = 1239.841984 / float(cs["emission_nm"])
    with np.errstate(divide="ignore", invalid="ignore"):
        electrons = (counts / float(cs["gain"])) * \
            (float(cs["sensitivity"]) / float(cs["qe"])) * float(cs["eh_pair_eV"])
        photons = electrons / e_photon_ev
    return np.where(np.isfinite(photons), photons, np.nan)


def conversion_record(*, pixel_nm, pixel_nm_source, camera=None,
                      cam_set=None, missing=(), extra=None):
    """What a pair of representations was converted with.

    Camera calibration, unit conversion and field provenance in one record,
    so that a column can be traced back to the definition it was computed
    under months later.
    """
    record = {
        "pixel_nm": float(pixel_nm), "pixel_nm_source": str(pixel_nm_source),
        "origin_calibration": ORIGIN_CALIBRATION,
        "camera_ts": (None if camera is None else {
            "photons2adu": getattr(camera, "photons2adu", None),
            "offset": getattr(camera, "offset", None),
            "em_gain": getattr(camera, "em_gain", None),
            "gain_em": getattr(camera, "gain_em", None)}),
        "camera_matlab": dict(MATLAB_CAM_SET, **(cam_set or {})),
        "field_provenance": FIELD_PROVENANCE,
        "missing": [dict(item) if isinstance(item, dict) else {"field": item}
                    for item in missing],
    }
    record.update(extra or {})
    return record


#: Which definition each written column was computed under.
FIELD_PROVENANCE = {
    "XYZ_all[1:2] mu_x/mu_y": "1-based 像素索引，整数=像素中心（+1 于 Python）",
    "XYZ_all[13] amp": "拟合峰值振幅 intensity/(2*pi*sigma^2)，ADU",
    "XYZ_all[14] background": "拟合偏置 b，ADU",
    "XYZ_all[15] Int": "sum(G - b)，仅拟合窗口内，ADU",
    "XYZ_all[16] std_b": "mean(std(zi - G))，逐列 std 再取均值，ADU",
    "XYZ_all[21:22] Err_x/Err_y": "Thompson，N 由 Int 经 MATLAB 相机链换算、"
                                  "b 用 std_b，逐轴 sigma",
    "TS x/y [nm]": "0-based、像素中心在半整数（+0.5 于 Python）",
    "TS intensity [photon]": "PSF 模型解析总光子数",
    "TS bkgstd [photon]": "拟合残差 std（全窗口一次 std）",
    "TS chi2": "psfModel.getChiSquared，仅 LSQ 族；MLE 路径插件不计算",
    "TS uncertainty [nm]": "Thompson，N 用 intensity、b 用 bkgstd，"
                           "EM 开时第一项换成 2*sigma^2",
}


def calibrate_origin(fit_positions, true_positions):
    """Regress reported position against known position.

    Returns ``{"slope", "offset_px", "residual_px", "n"}``. A slope that is not
    1 means the reported coordinate is not a shifted copy of the true one and
    no constant offset can reconcile them -- which is why this is a regression
    and not a mean difference. ``offset_px`` is then the origin offset to put
    in the conversion record.
    """
    fit = np.asarray(fit_positions, float).ravel()
    true = np.asarray(true_positions, float).ravel()
    good = np.isfinite(fit) & np.isfinite(true)
    fit, true = fit[good], true[good]
    if len(fit) < 2:
        return {"slope": float("nan"), "offset_px": float("nan"),
                "residual_px": float("nan"), "n": int(len(fit))}
    slope, offset = np.polyfit(true, fit, 1)
    residual = float(np.max(np.abs(fit - (slope * true + offset))))
    return {"slope": float(slope), "offset_px": float(offset),
            "residual_px": residual, "n": int(len(fit))}

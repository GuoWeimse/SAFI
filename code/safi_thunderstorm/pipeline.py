"""End-to-end ThunderSTORM pipeline: one call from raw frames to localizations.

Uses the exact ImageJ plugin defaults (see defaults.py); every parameter
can be overridden to match a user's saved ImageJ configuration.

Output: a list of molecule dicts that can be exported as ThunderSTORM CSV
(bridge.export_csv) or converted to the MATLAB 22-column format
(bridge.events_to_matlab_22) — both from the same molecules.
"""
from __future__ import annotations

import numpy as np

from . import defaults
from . import filters as tf_filters
from . import detectors as tf_detectors
from . import fitting as tf_fitting
from . import psf as tf_psf
from . import psf_extra as tf_psf_extra
from . import fitting_extra as tf_fitting_extra


def build_filter(name=None, config=None, **overrides):
    """Build a filter from config keys (ts_*) or ImageJ defaults.

    ``config`` is a dict with the ts_filter_* keys from safi_config.DEFAULTS.
    When None, the ImageJ factory defaults from defaults.py are used.
    ``overrides`` wins over both.
    """
    if name is None:
        name = config.get("ts_filter", defaults.ANALYSIS["filter"]) if config \
            else defaults.ANALYSIS["filter"]
    params = defaults.FILTERS.get(name, {}).copy()
    params.pop("label", None)
    # override with config values (flat ts_ keys → per-filter param names)
    if config:
        _cfg_map = {
            "compound_wavelet": {"ts_wavelet_order": "order",
                                 "ts_wavelet_scale": "scale"},
            "gaussian": {"ts_gauss_sigma": "sigma"},
            "lowered_gaussian": {"ts_gauss_sigma": "sigma"},
            "difference_of_gaussians": {"ts_dog_sigma1": "sigma_g1",
                                        "ts_dog_sigma2": "sigma_g2"},
            "difference_of_box": {"ts_dob_size1": "size1",
                                  "ts_dob_size2": "size2"},
            "box": {"ts_box_size": "size"},
            "median": {"ts_median_size": "size",
                       "ts_median_pattern": "pattern"},
        }
        for cfg_key, param_name in _cfg_map.get(name, {}).items():
            if cfg_key in config:
                params[param_name] = config[cfg_key]
    params.update(overrides)
    if name == "compound_wavelet":
        import math
        n = 2 * int(math.ceil(params["order"] * params["scale"] / 2)) - 1
        return tf_filters.CompoundWaveletFilter(params["order"],
                                                params["scale"], n)
    if name == "gaussian":
        return tf_filters.GaussianFilter(sigma=params["sigma"])
    if name == "median":
        pattern = (tf_filters.MedianFilter.BOX if params["pattern"] == "box"
                   else tf_filters.MedianFilter.CROSS)
        return tf_filters.MedianFilter(pattern, params["size"])
    if name == "lowered_gaussian":
        return tf_filters.LoweredGaussianFilter(sigma=params["sigma"])
    if name == "difference_of_gaussians":
        return tf_filters.DifferenceOfGaussiansFilter(
            sigma_g1=params["sigma_g1"], sigma_g2=params["sigma_g2"])
    if name == "difference_of_box":
        return tf_filters.DifferenceOfBoxFilters(
            size1=params["size1"], size2=params["size2"])
    if name == "box":
        return tf_filters.BoxFilter(params["size"])
    if name == "empty":
        return tf_filters.EmptyFilter()
    raise ValueError(f"未知滤波器: {name}；可选: {list(defaults.FILTERS)}")


def build_detector(name=None, config=None, **overrides):
    if name is None:
        name = config.get("ts_detector", defaults.ANALYSIS["detector"]) \
            if config else defaults.ANALYSIS["detector"]
    params = defaults.DETECTORS.get(name, {}).copy()
    params.pop("label", None)
    if config:
        if "ts_threshold" in config:
            params["threshold"] = config["ts_threshold"]
        if name == "local_maximum" and "ts_connectivity" in config:
            params["connectivity"] = int(config["ts_connectivity"])
        if name == "non_max_suppression" and "ts_nms_radius" in config:
            params["radius"] = int(config["ts_nms_radius"])
        if name == "centroid_connected_components" and "ts_watershed" in config:
            params["watershed"] = bool(config["ts_watershed"])
        # SAFI per-tile extension: the shared use_seg / seg_row / seg_col keys
        # (the ones the matlab engine's 分块阈值 uses) localise the formula's
        # statistic per tile. The plugin has no such option; off by default.
        if config.get("use_seg"):
            params["seg_sz"] = (int(config.get("seg_row", 10)),
                                int(config.get("seg_col", 50)))
    params.update(overrides)
    if name == "local_maximum":
        return tf_detectors.LocalMaximaDetector(
            connectivity=params["connectivity"],
            threshold=params["threshold"],
            seg_sz=params.get("seg_sz"))
    if name == "non_max_suppression":
        return tf_detectors.NonMaxSuppressionDetector(
            radius=params["radius"], threshold=params["threshold"],
            seg_sz=params.get("seg_sz"))
    if name == "centroid_connected_components":
        return tf_detectors.CentroidOfConnectedComponentsDetector(
            threshold=params["threshold"],
            use_watershed=params.get("watershed", False),
            seg_sz=params.get("seg_sz"))
    raise ValueError(f"未知检测器: {name}")


def build_estimator(name=None, config=None, method=None, sigma=None,
                    fitting_radius=None, keep_window=False, **overrides):
    if name is None:
        name = config.get("ts_estimator", defaults.ANALYSIS["estimator"]) \
            if config else defaults.ANALYSIS["estimator"]
    params = defaults.ESTIMATORS.get(name, {}).copy()
    params.pop("label", None)
    if config:
        for cfg_key, param_name in [("ts_method", "method"),
                                    ("ts_sigma", "sigma"),
                                    ("ts_fitting_radius", "fitting_radius")]:
            if cfg_key in config:
                params[param_name] = config[cfg_key]
    if method is not None:
        params["method"] = method
    if sigma is not None:
        params["sigma"] = sigma
    if fitting_radius is not None:
        params["fitting_radius"] = fitting_radius
    method_str = params.get("method", "Weighted Least squares")
    sigma_val = params.get("sigma", 1.6)
    fit_radius = params.get("fitting_radius", 3)
    mfa = _mfa_settings(config)

    if name in ("symmetric_gaussian", "integrated_symmetric_gaussian"):
        if name == "integrated_symmetric_gaussian":
            psf_model = tf_psf.IntegratedSymmetricGaussianPSF(sigma_val)
        else:
            psf_model = tf_psf.SymmetricGaussianPSF(sigma_val)
        return fit_radius, _fitter_for(psf_model, sigma_val, method_str, mfa,
                                    keep_window=keep_window)
    if name == "center_of_mass":
        return fit_radius, tf_fitting_extra.CentroidFitter()
    if name == "radial_symmetry":
        return fit_radius, tf_fitting_extra.RadialSymmetryFitter()
    if name == "elliptic_gaussian":
        psf_model = tf_psf_extra.EllipticGaussianPSF(sigma_val)
        return fit_radius, _fitter_for(psf_model, sigma_val, method_str, mfa,
                                    keep_window=keep_window)
    raise ValueError(f"未知估计器: {name}")


def prepare_frame(frame, camera=None):
    """The one image-level preprocessing step, shared by every caller.

    ``AnalysisPlugIn.java:238-242`` removes the camera base level from the
    frame before filtering and then, if the result went negative, shifts the
    whole image back up rather than letting the fitter see negative counts.

    It lives in its own function because it was previously done only inside
    ``run_analysis``: the preview and any direct caller got the offset removed
    while ``safi_run._ts_worker`` -- the actual step 2a run -- never called it.
    The preview therefore showed a different image than the run analysed,
    which is the one thing a preview must not do.
    """
    frame = np.asarray(frame, float)
    if camera is None:
        return frame
    return camera.subtract_offset(frame)


def _fitter_for(psf_model, sigma_val, method_str, mfa, keep_window=False):
    """The fitter one PSF model plus one method calls for.

    SymmetricGaussianEstimatorUI.java:80-98 is a three-way choice, and the
    crowded-field switch sits inside each arm::

        WLSQ -> LSQFitter(psf, weighted=true)
        LSQ  -> LSQFitter(psf, weighted=false)
        MLE  -> MLEFitter(psf, Params.BACKGROUND)

    This used to be written out twice -- once for the symmetric Gaussians and
    once for the elliptic one -- and *both* copies handled only the crowded
    field, falling through to an unconditional LSQFitter otherwise. So picking
    "Maximum likelihood" with the crowded field off silently ran least
    squares: the panel named one algorithm and the run used another, while
    MLEFitter sat in fitting.py unreferenced. One function now, so a method
    can only be missed in one place.
    """
    if mfa:
        return _build_mfa(psf_model, sigma_val, method_str, mfa)
    if "likelihood" in method_str.lower():
        return tf_fitting.MLEFitter(psf_model, keep_window=keep_window)
    return tf_fitting.LSQFitter(psf_model, "Weighted" in method_str,
                                keep_window=keep_window)


def _truthy(value):
    """A flat-config flag's truth, for bools *and* for "0"/"1" strings.

    ``Model.collect()`` coerces every flag to a real bool, so the GUI's run
    and preview paths were fine -- but ``bool("0")`` is True, so any caller
    handing the config's raw string values (a settings file read directly, a
    script, a test) turned an unticked crowded-field box into MFA fitting.
    The same trap is why the Qt model has ``Model.flag()`` instead of
    ``bool(get())``.
    """
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return bool(value)


def _mfa_settings(config):
    """Crowded-field settings from the flat ts_* keys, or None when off.

    MFA_LSQFitter and MFA_MLEFitter have been in fitting_extra.py all along
    but nothing ever reached them: the GUI's checkbox and its max/p-value
    fields were wired to config keys that no builder read. Defaults come from
    defaults.CROWDED_FIELD, whose ``enabled`` is False, so a caller that
    passes no config -- or leaves the box unticked -- fits one molecule per
    window exactly as before.
    """
    if not config:
        return None
    cf = defaults.CROWDED_FIELD
    if not _truthy(config.get("ts_mfa_enabled", cf["enabled"])):
        return None
    fixed = _truthy(config.get("ts_mfa_fixed_intensity", cf["fixed_intensity"]))
    return {
        "max_n": int(config.get("ts_mfa_max", cf["max_molecules"])),
        "p_value_thr": float(config.get("ts_mfa_pvalue", cf["p_value"])),
        "same_i": _truthy(config.get("ts_mfa_same_intensity",
                                     cf["keep_same_intensity"])),
        # CrowdedFieldEstimatorUI.java:146 -- the range is passed only when
        # fixed intensity is ticked, and null otherwise
        "expected_intensity": (
            parse_intensity_range(config.get("ts_mfa_intensity_range"))
            if fixed else None),
    }


def parse_intensity_range(text):
    """``Range.parseFromTo`` for the crowded-field expected intensity.

    The plugin's field is a ``from:to`` string defaulting to "500:2500".
    Returns a (lo, hi) tuple, or None for blank/unparseable input, which is
    what the plugin's own null means: leave the intensity free.
    """
    if text is None:
        return None
    parts = str(text).replace("：", ":").split(":")
    if len(parts) != 2:
        return None
    try:
        lo, hi = float(parts[0]), float(parts[1])
    except ValueError:
        return None
    return (lo, hi) if hi > lo else (hi, lo)


def _build_mfa(psf_model, sigma_val, method_str, mfa):
    """Wrap a PSF model in the crowded-field fitter its method calls for."""
    # CrowdedFieldEstimatorUI.java:146/153 -- the MLE variant is used for the
    # maximum-likelihood method, the F-test variant for both least-squares
    # methods.
    cls = (tf_fitting_extra.MFA_MLEFitter if "likelihood" in method_str.lower()
           else tf_fitting_extra.MFA_LSQFitter)
    return cls(psf_model, sigma_val, max_n=mfa["max_n"],
               p_value_thr=mfa["p_value_thr"], same_i=mfa["same_i"],
               expected_intensity=mfa["expected_intensity"])


def run_analysis(frame, frame_index=0, *, config=None, filter_name=None,
                 detector_name=None, estimator_name=None,
                 filter_params=None, detector_params=None,
                 estimator_params=None, camera=None, return_stages=False):
    """One frame → filter → detect → fit → molecules.

    All parameters default to the ImageJ plugin factory settings
    (defaults.py). Override with the `*_params` dicts or the `*_name`
    selectors to match a user's saved configuration.

    ``config`` is the flat ``ts_*`` dict from safi_config. Passing it hands
    every key straight to build_filter / build_detector / build_estimator,
    which already know the full key→parameter mapping -- including ones the
    GUI's hand-written extraction used to drop on the floor (ts_box_size,
    ts_watershed and the whole MFA group). Explicit ``*_params`` still win.

    ``camera`` is a camera.Camera. When given, the frame has the camera offset
    removed before filtering and the fitted molecules' photometric fields are
    converted to photons afterwards -- which is where the plugin does each of
    those (AnalysisPlugIn.java:238 and MoleculeDescriptor respectively). The
    fit itself runs in ADU. Left None, nothing is converted, which is what
    every existing caller gets.

    ``return_stages=True`` returns ``(molecules, stages)`` instead, where
    ``stages`` carries the filtered image and the pre-fit candidate list. The
    plugin's own Run Analysis Preview draws the detector's candidates, not just
    the surviving fits, so the preview dialog needs them; the default stays a
    plain molecule list so no existing caller changes.
    """
    filter_params = filter_params or {}
    detector_params = detector_params or {}
    estimator_params = estimator_params or {}
    frame = prepare_frame(frame, camera)
    filt = build_filter(filter_name, config=config, **filter_params)
    filtered = filt.filter_image(frame)
    var_name = _filter_var_name(filt)
    planes = {var_name: filt.export_variables()}
    # auto-fix the threshold formula when the filter changed but the
    # threshold still references "Wave.*" (the compound-wavelet default);
    # ThunderSTORM's GUI does this implicitly when the user switches filters.
    # If the new filter doesn't export F1, fall back to its main output F.
    det_params = dict(detector_params)
    det_name = detector_name or (config or {}).get(
        "ts_detector", defaults.ANALYSIS["detector"])
    threshold = det_params.get(
        "threshold",
        (config or {}).get("ts_threshold")
        or defaults.DETECTORS.get(det_name, {}).get("threshold",
                                                    "std(Wave.F1)"))
    if "Wave." in threshold and var_name != "Wave":
        new_formula = threshold.replace("Wave.", var_name + ".")
        names = filter_variable_names(filt)
        if "F1" in threshold and "F1" not in names and "F" in names:
            new_formula = new_formula.replace(".F1", ".F")
        threshold = new_formula
    det_params["threshold"] = threshold
    det = build_detector(detector_name, config=config, **det_params)
    candidates = det.detect_molecule_candidates(filtered, planes)
    est_name = estimator_name or (config or {}).get(
        "ts_estimator", defaults.ANALYSIS["estimator"])
    sigma_default = estimator_params.get(
        "sigma",
        (config or {}).get("ts_sigma")
        or defaults.ESTIMATORS.get(est_name, {}).get("sigma", 1.6))
    fit_radius, fitter = build_estimator(estimator_name, config=config,
                                         **estimator_params)
    molecules = _fit_candidates(fitter, fit_radius, frame, candidates,
                                frame_index, default_sigma=sigma_default,
                                camera=camera)
    if return_stages:
        return molecules, {"filtered": filtered, "candidates": candidates,
                           "threshold": threshold, "filter_var": var_name}
    return molecules


def filter_variable_names(filt):
    """Re-export of filters.exported_names for the ts_* callers."""
    return tf_filters.exported_names(filt)


def _filter_var_name(filt):
    """The threshold-formula prefix for this filter's exported variables.

    Specific first: ``DifferenceOfGaussiansFilter`` contains the substring
    "Gaussian", so the plain-Gaussian test used to win and a DoG run exposed
    its planes as ``Gauss.*`` -- a formula written as ``std(DoG.F)`` then
    failed with "未导出的变量", while ``std(Gauss.F)`` silently evaluated a
    DoG result. Same trap for DifferenceOfBox vs Box.
    """
    cls = filt.__class__.__name__
    if "Compound" in cls or "Wavelet" in cls:
        return "Wave"
    if "DifferenceOfGaussians" in cls:
        return "DoG"
    if "DifferenceOfBox" in cls:
        return "DoB"
    if "Gaussian" in cls and "Lowered" not in cls:
        return "Gauss"
    if "Median" in cls:
        return "Med"
    if "Lowered" in cls:
        return "LowGauss"
    if "Box" in cls:
        return "Box"
    if "Empty" in cls:
        return "empty"
    return "Wave"


def _sane(mol, frame_shape, default_sigma):
    """Basic sanity check: fitted parameters must be physically plausible."""
    h, w = frame_shape
    x, y = mol.get("x", -1), mol.get("y", -1)
    if not (np.isfinite(x) and np.isfinite(y)):
        return False
    if x < -default_sigma or y < -default_sigma:
        return False
    if x > w + default_sigma or y > h + default_sigma:
        return False
    sigma = mol.get("sigma", mol.get("sigma1", default_sigma))
    if not np.isfinite(sigma) or sigma <= 0 or sigma > w:
        return False
    intensity = mol.get("intensity", 0)
    if not np.isfinite(intensity) or intensity < 0:
        return False
    return True


def _fit_candidates(fitter, fit_radius, frame, candidates, frame_index,
                    default_sigma=1.6, camera=None):
    """Fit each candidate peak in a square window of half-width fit_radius.

    The sub-image grid uses **full-image coordinates** (like the Java
    ``MultipleLocationsImageFitting.extractSubImage``), so the fitted x/y
    are already in the full-image frame and need no post-offset.

    ``camera`` converts each window from counts to photons first, as the Java
    ``MoleculeDescriptor``/Camera Setup path does; SubImage has carried a
    ``units`` field for this since it was written. Without it the fit runs on
    raw counts and the reported intensity is in ADU even though the CSV column
    is labelled ``[photon]``.
    """
    molecules = []
    if len(candidates) == 0:
        return molecules
    h, w = frame.shape
    r = fit_radius
    size = 2 * r + 1
    # full-image coordinate grids, row-major (Java order)
    cols, rows = np.meshgrid(np.arange(size), np.arange(size))
    for row, col, _val in candidates:
        r0, c0 = int(round(row)), int(round(col))
        if r0 - r < 0 or c0 - r < 0 or r0 + r + 1 > h or c0 + r + 1 > w:
            continue
        window = frame[r0 - r:r0 + r + 1, c0 - r:c0 + r + 1].ravel()
        # sub-image grids in full-image coordinates (x=col, y=row)
        xg = (cols + c0 - r).ravel()
        yg = (rows + r0 - r).ravel()
        sub = tf_fitting.SubImage(xg, yg, window, c0, r0)
        try:
            mol = fitter.fit(sub)
            found = [mol] if isinstance(mol, dict) else (
                mol if isinstance(mol, list) else [])
            for m in found:
                m["frame"] = frame_index
                if not _sane(m, frame.shape, default_sigma):
                    continue
                if camera is not None:
                    # after the fit, on the molecule -- MoleculeDescriptor's
                    # DIGITAL -> PHOTON, which is what makes the exported
                    # column "intensity [photon]" true
                    camera.molecule_to_photons(m)
                molecules.append(m)
        except (RuntimeError, ValueError, np.linalg.LinAlgError):
            # ValueError belongs here too: scipy raises it for a non-finite
            # residual at the initial point, and letting that escape lost
            # every remaining candidate in the frame -- in _ts_worker, the
            # whole chunk -- over one pathological window.
            continue
    return molecules

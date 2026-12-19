"""Headless ImageJ macro driver for the ThunderSTORM 对拍.

Generates a TIFF, writes an ImageJ macro that drives the real plugin with
explicit parameters, launches the local ImageJ, and reads back the exported
CSV. Used only by the 对拍 harness; the Python pipeline never calls ImageJ.

The macro command names and option keys are taken from the plugin itself, not
guessed:

* ``plugins.config`` inside Thunder_STORM.jar declares the menu commands, which
  are what ``run()`` takes -- ``"Run analysis"``, ``"Camera setup"``,
  ``"Export results"``. The previous version called
  ``run("ThunderSTORM", "run_analysis ...")``, which is not a command the
  plugin registers, so nothing it passed could ever have been read.
* Module labels come from each UI class's ``name`` field, e.g.
  ``"Wavelet filter (B-Spline)"`` (CompoundWaveletFilterUI.java:16) and
  ``"PSF: Integrated Gaussian"`` (IntSymmetricGaussianEstimatorUI.java:17).
* Option keys come from the ``params.createXField("key", ...)`` calls:
  ``scale``, ``order``, ``sigma``, ``sigma1``, ``sigma2``, ``size``,
  ``size1``, ``size2``, ``pattern``, ``threshold``, ``method``, ``fitradius``,
  ``full_image_fitting``, ``mfaenabled``, ``nmax``, ``pvalue``,
  ``keep_same_intensity``, ``fixed_intensity``, ``expected_intensity``, and
  for the camera ``pixelSize``, ``photons2ADU``, ``offset``, ``isEmGain``,
  ``gainEM`` (CameraSetupPlugIn.java:27-41).

Any value containing a space or a bracket has to be wrapped in ``[...]`` or
ImageJ's option parser stops at the space -- ``detector=Local maximum`` reads
as ``detector=Local`` plus a stray ``maximum``. The old template interpolated
``"Local maximum"`` and ``"Weighted Least Squares"`` unbracketed.

This runs ImageJ with ``-macro`` rather than ``-batch``. Under ``-batch`` the
analysis completes and then ``AnalysisPlugIn.storeFits`` throws
``NullPointerException`` at ``GenericTableWindow.java:56``: v1.3 stores its
fits by constructing a real results *window*, and batch mode leaves it without
a GUI context, so no CSV is ever written. With ``-macro`` the window
constructs, the export succeeds, and the macro's own ``System.exit(0)`` closes
ImageJ. The consequence is that the 对拍 needs a desktop session -- which is
fine, because it is a comparison harness and not part of the pipeline.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile

import numpy as np

IMAGEJ_EXE = r"D:\ij154-win-java8\ImageJ\ImageJ.exe"
THUNDERSTORM_JAR = r"D:\ij154-win-java8\ImageJ\plugins\Thunder_STORM.jar"

# plugins.config, verbatim
CMD_CAMERA = "Camera setup"
CMD_ANALYSIS = "Run analysis"
CMD_EXPORT = "Export results"

# ts_* config value -> the plugin's own module label
FILTER_LABELS = {
    "compound_wavelet": "Wavelet filter (B-Spline)",
    "gaussian": "Gaussian filter",
    "lowered_gaussian": "Lowered Gaussian filter",
    "difference_of_gaussians": "Difference-of-Gaussians filter",
    "difference_of_box": "Difference of averaging filters",
    "box": "Averaging (Box) filter",
    "median": "Median filter",
    "empty": "No filter",
}
DETECTOR_LABELS = {
    "local_maximum": "Local maximum",
    "non_max_suppression": "Non-maximum suppression",
    "centroid_connected_components": "Centroid of local neighborhood",
}
ESTIMATOR_LABELS = {
    "integrated_symmetric_gaussian": "PSF: Integrated Gaussian",
    "symmetric_gaussian": "PSF: Gaussian",
    "elliptic_gaussian": "PSF: Elliptical Gaussian (3D astigmatism)",
    "center_of_mass": "Centroid of local neighborhood",
    "radial_symmetry": "Radial symmetry",
}
CONNECTIVITY_LABELS = {4: "4-neighbourhood", 8: "8-neighbourhood"}


def imagej_available():
    return os.path.isfile(IMAGEJ_EXE) and os.path.isfile(THUNDERSTORM_JAR)


def write_tiff_stack(path, frames):
    """Write a list of 2D arrays as an ImageJ-compatible multi-frame TIFF."""
    from PIL import Image
    images = [Image.fromarray(np.asarray(frame, np.uint16)) for frame in frames]
    images[0].save(path, save_all=True, append_images=images[1:])


def _opt(value):
    """One option value, bracketed when ImageJ's parser would split it.

    Spaces, brackets and parentheses all need it; a bare number or token does
    not, and bracketing those would be harmless but noisy in the recorded
    macro, which is the thing a human compares against.
    """
    if isinstance(value, bool):
        return "true" if value else "false"
    text = str(value)
    if text == "":
        return "[]"
    if any(ch in text for ch in " \t()[]"):
        return "[" + text.replace("]", "") + "]"
    return text


def _options(pairs):
    return " ".join(f"{key}={_opt(value)}" for key, value in pairs
                    if value is not None)


def _effective_pixel_nm(cfg):
    """The experiment calibration the macro must measure in, in nm.

    Not ``ts_camera_pixel_size`` -- that stays at the plugin's factory 80.0.
    The macro has to use the same nanometres the Python chain does, or a
    Python/ImageJ comparison is off by 106.4/80 = 1.33x in every coordinate
    before either side has done any science. ``pixel_nm`` in the passed dict
    wins, then the project configuration, and only then the factory value.
    """
    if cfg and cfg.get("pixel_nm"):
        return float(cfg["pixel_nm"])
    try:
        import safi_config
        return safi_config.ts_camera_pixel_nm()
    except Exception:                                 # noqa: BLE001
        return float((cfg or {}).get("ts_camera_pixel_size", 80.0))


def _filter_options(cfg):
    """The filter label plus only the keys that filter actually takes."""
    name = cfg.get("ts_filter", "compound_wavelet")
    pairs = [("filter", FILTER_LABELS.get(name, name))]
    if name == "compound_wavelet":
        pairs += [("scale", cfg.get("ts_wavelet_scale", 2.0)),
                  ("order", cfg.get("ts_wavelet_order", 3))]
    elif name in ("gaussian", "lowered_gaussian"):
        pairs += [("sigma", cfg.get("ts_gauss_sigma", 1.6))]
    elif name == "difference_of_gaussians":
        pairs += [("sigma1", cfg.get("ts_dog_sigma1", 1.0)),
                  ("sigma2", cfg.get("ts_dog_sigma2", 1.6))]
    elif name == "difference_of_box":
        pairs += [("size1", cfg.get("ts_dob_size1", 3)),
                  ("size2", cfg.get("ts_dob_size2", 5))]
    elif name == "box":
        pairs += [("size", cfg.get("ts_box_size", 3))]
    elif name == "median":
        pairs += [("size", cfg.get("ts_median_size", 3)),
                  ("pattern", cfg.get("ts_median_pattern", "box"))]
    return pairs


def _detector_options(cfg):
    name = cfg.get("ts_detector", "local_maximum")
    pairs = [("detector", DETECTOR_LABELS.get(name, name))]
    if name == "local_maximum":
        conn = int(cfg.get("ts_connectivity", 8))
        pairs += [("connectivity", CONNECTIVITY_LABELS.get(conn, conn))]
    elif name == "non_max_suppression":
        pairs += [("radius", cfg.get("ts_nms_radius", 1))]
    elif name == "centroid_connected_components":
        pairs += [("watershed", bool(cfg.get("ts_watershed", False)))]
    pairs += [("threshold", cfg.get("ts_threshold", "std(Wave.F1)"))]
    return pairs


def _estimator_options(cfg):
    name = cfg.get("ts_estimator", "integrated_symmetric_gaussian")
    pairs = [("estimator", ESTIMATOR_LABELS.get(name, name))]
    if name in ("integrated_symmetric_gaussian", "symmetric_gaussian",
                "elliptic_gaussian"):
        pairs += [("sigma", cfg.get("ts_sigma", 1.6)),
                  ("fitradius", cfg.get("ts_fitting_radius", 3)),
                  ("method", cfg.get("ts_method", "Weighted Least squares")),
                  ("full_image_fitting",
                   bool(cfg.get("ts_full_image_fitting", False)))]
    mfa = bool(cfg.get("ts_mfa_enabled", False))
    pairs += [("mfaenabled", mfa)]
    if mfa:
        pairs += [("nmax", cfg.get("ts_mfa_max", 5)),
                  ("pvalue", cfg.get("ts_mfa_pvalue", 1e-6)),
                  ("keep_same_intensity",
                   bool(cfg.get("ts_mfa_same_intensity", True))),
                  ("fixed_intensity",
                   bool(cfg.get("ts_mfa_fixed_intensity", False)))]
        if cfg.get("ts_mfa_fixed_intensity"):
            pairs += [("expected_intensity",
                       cfg.get("ts_mfa_intensity_range", "500:2500"))]
    return pairs


def macro_for_config(tif_path, csv_path, cfg=None):
    """The ImageJ macro text for one analysis, from flat ts_* config keys.

    Returned as text so it can be inspected, diffed against a macro recorded
    by the plugin itself, or handed to an interactive ImageJ when the headless
    dialog gets in the way.
    """
    cfg = dict(cfg or {})
    tif = os.path.abspath(tif_path).replace("\\", "/")
    csv = os.path.abspath(csv_path).replace("\\", "/")
    camera = _options([
        ("offset", cfg.get("ts_camera_offset", 414.0)),
        ("isemgain", bool(cfg.get("ts_camera_em_gain", False))),
        ("photons2adu", cfg.get("ts_camera_photons_2_adu", 3.6)),
        ("gainem", cfg.get("ts_camera_em_gain_value", 100.0)),
        ("pixelsize", _effective_pixel_nm(cfg)),
    ])
    analysis = _options(_filter_options(cfg) + _detector_options(cfg)
                        + _estimator_options(cfg)
                        # no renderer: the 对拍 wants the table, and building
                        # a super-resolution image is the slow part
                        + [("renderer", "No Renderer")])
    export = _options([
        ("filepath", csv),
        ("fileformat", "CSV (comma separated)"),
        ("id", True), ("frame", True), ("x", True), ("y", True),
        ("sigma", True), ("intensity", True), ("offset", True),
        ("bkgstd", True), ("uncertainty_xy", True), ("chi2", True),
        ("saveprotocol", False),
    ])
    # No setBatchMode: AnalysisPlugIn.storeFits builds a real results *window*
    # (IJResultsTable -> ResultsTableWindow -> GenericTableWindow), and batch
    # mode leaves it without a GUI context, which is the NullPointerException
    # at GenericTableWindow.java:56. See run_thunderstorm_analysis.
    return (
        "// ThunderSTORM 对拍 — generated by safi_thunderstorm.imagej_runner\n"
        f'run("{CMD_CAMERA}", "{camera}");\n'
        f'open("{tif}");\n'
        f'run("{CMD_ANALYSIS}", "{analysis}");\n'
        f'run("{CMD_EXPORT}", "{export}");\n'
        "close();\n"
        "eval(\"script\", \"System.exit(0);\");\n"
    )


def run_thunderstorm_analysis(tif_path, csv_path, cfg=None, timeout=180):
    """Run the real plugin on a TIFF and export the results as CSV.

    Returns the CompletedProcess. Raises RuntimeError on a non-zero exit, on a
    timeout (the known Swing-dialog hang), or if no CSV was produced -- the
    last one matters because ImageJ can exit 0 having done nothing.
    """
    if not imagej_available():
        raise RuntimeError("找不到 ImageJ 或 ThunderSTORM 插件；"
                           f"期望位置 {IMAGEJ_EXE}")
    macro = macro_for_config(tif_path, csv_path, cfg)
    with tempfile.NamedTemporaryFile(suffix=".ijm", mode="w",
                                     delete=False, encoding="utf-8") as fh:
        fh.write(macro)
        macro_path = fh.name
    try:
        try:
            # -macro, not -batch. Under -batch the analysis itself completes,
            # but AnalysisPlugIn.storeFits then throws
            # NullPointerException at GenericTableWindow.java:56 while
            # constructing the results window, and no CSV is written. -macro
            # starts the normal GUI, the window constructs, and the macro's
            # own System.exit(0) closes ImageJ again. So this needs a desktop
            # session; it is a 对拍 harness, not part of the pipeline.
            result = subprocess.run(
                [IMAGEJ_EXE, "-macro", macro_path],
                capture_output=True, text=True, encoding="utf-8",
                errors="replace", timeout=timeout,
                cwd=os.path.dirname(IMAGEJ_EXE))
        except subprocess.TimeoutExpired as exc:
            subprocess.run(["taskkill", "/F", "/IM", "ImageJ.exe"],
                           capture_output=True)
            raise RuntimeError(
                f"ImageJ 在 {timeout}s 内没有退出。宏可以用 macro_for_config "
                "取出，在交互式 ImageJ 里手动运行以查看卡在哪一步"
            ) from exc
        if result.returncode != 0:
            raise RuntimeError(
                f"ImageJ 退出码 {result.returncode}: "
                f"{(result.stderr or '')[-500:]}")
        if not os.path.isfile(csv_path):
            raise RuntimeError(
                "ImageJ 正常退出但没有生成 CSV，说明宏里的命令名或参数没有被"
                f"插件接受。stdout: {(result.stdout or '')[-500:]}")
        return result
    finally:
        os.unlink(macro_path)


def read_thunderstorm_csv(path):
    """Read a ThunderSTORM results CSV into float arrays keyed by column."""
    import csv
    with open(path, encoding="utf-8") as fh:
        sample = fh.read(4096)
        fh.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters="\t,;")
        except csv.Error:
            dialect = csv.excel        # TS exports comma-separated
        reader = csv.DictReader(fh, dialect=dialect)
        columns = {name: [] for name in reader.fieldnames or []}
        for row in reader:
            for name in columns:
                try:
                    columns[name].append(float(row[name]))
                except (ValueError, TypeError):
                    columns[name].append(np.nan)
    return {name: np.array(values) for name, values in columns.items()}


def default_comparison_test(tmp_dir=None, cfg=None):
    """End-to-end 对拍: synthetic image → real plugin → CSV.

    Returns the parsed CSV columns, or raises if ImageJ is unavailable or the
    headless run does not complete.
    """
    if not imagej_available():
        raise RuntimeError("ImageJ 不可用，无法对拍")
    tmp = tmp_dir or tempfile.mkdtemp(prefix="safi_ts_cmp_")
    try:
        size = 64
        rng = np.random.default_rng(42)
        yy, xx = np.mgrid[:size, :size]
        frame = rng.normal(100, 3, (size, size))
        for cy, cx, intensity in ((20, 18, 5000), (42, 45, 4000)):
            frame = frame + intensity * np.exp(
                -.5 * (((yy - cy) / 1.4) ** 2 + ((xx - cx) / 1.4) ** 2))
        tif = os.path.join(tmp, "synthetic.tif")
        write_tiff_stack(tif, [np.clip(frame, 0, 65535)])
        csv_path = os.path.join(tmp, "ts_results.csv")
        run_thunderstorm_analysis(tif, csv_path, cfg)
        return read_thunderstorm_csv(csv_path)
    finally:
        if tmp_dir is None:
            shutil.rmtree(tmp, ignore_errors=True)

"""Data bridge: ThunderSTORM ↔ Python ↔ MATLAB, the three-way interop.

- :func:`export_csv` / :func:`import_csv` — ThunderSTORM Results CSV
- :func:`molecules_to_events` — TS molecule dicts → safi_detect.COLUMNS array
  (the unified event format every SAFI downstream step reads)
- :func:`events_to_matlab_22` — safi_detect events → MATLAB 22-column rows
  (reuses safi_matlab_export's layout; see MAPPING_22 for column semantics)
- :func:`import_matlab_combo` — MATLAB s1's XYZ_all_combo.mat → Python events

Units: ThunderSTORM exports positions in nanometres or pixels depending on
the camera setup; the bridge always works in the SAFI internal convention
(zero-based pixel coordinates + nm columns, like safi_detect).
"""
from __future__ import annotations

import os
import sys

import numpy as np

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

from safi_lazy import lazy  # noqa: E402

sd = lazy("safi_detect")  # imported on first use (D-071)
import safi_console  # noqa: F401  GBK console bootstrap

from . import representation as rep  # noqa: E402


# ---------------------------------------------------------------- TS CSV
# Exactly what the v1.3 plugin's "Export results" writes, in its order, as
# captured from a real run of Thunder_STORM.jar via imagej_runner:
#   "id","frame","x [nm]","y [nm]","sigma [nm]","intensity [photon]",
#   "offset [photon]","bkgstd [photon]","chi2","uncertainty [nm]"
# The previous list left out id and chi2 and put uncertainty last with no
# chi2 at all, so a file written here did not line up with one the plugin
# wrote -- which is the whole point of having a compatible CSV.
TS_CSV_COLUMNS = [
    "id", "frame", "x [nm]", "y [nm]", "sigma [nm]",
    "intensity [photon]", "offset [photon]", "bkgstd [photon]",
    "chi2", "uncertainty [nm]",
]
# An elliptical-Gaussian fit reports two widths instead of one; the rest of
# the row is unchanged.
TS_CSV_COLUMNS_ELLIPTIC = [
    "id", "frame", "x [nm]", "y [nm]", "sigma1 [nm]", "sigma2 [nm]",
    "intensity [photon]", "offset [photon]", "bkgstd [photon]",
    "chi2", "uncertainty [nm]",
]


def export_csv(path, molecules, pixel_nm=106.4, frame_offset=0):
    """Write a CSV the plugin's own importer accepts, in the plugin's layout.

    ``molecules`` items have keys matching ``psf.PSFModel.molecule_from_params``
    output: x, y (zero-based pixel), sigma/sigma1/sigma2 (px),
    intensity, offset, bkgstd, plus optional frame.

    The header is quoted and the values are written as doubles, both because
    that is what Export results produces. ``id`` is a 1-based running index,
    as the plugin's results table assigns it, unless a molecule carries its
    own. Rows with two widths get the elliptical layout.
    """
    import csv
    molecules = list(molecules)
    elliptic = any("sigma2" in mol and "sigma" not in mol
                   for mol in molecules)
    header = TS_CSV_COLUMNS_ELLIPTIC if elliptic else TS_CSV_COLUMNS
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, quoting=csv.QUOTE_ALL)
        writer.writerow(header)
        writer = csv.writer(fh, quoting=csv.QUOTE_MINIMAL)
        for i, mol in enumerate(molecules, start=1):
            width = [mol.get("sigma1", mol.get("sigma", np.nan)) * pixel_nm,
                     mol.get("sigma2", mol.get("sigma", np.nan)) * pixel_nm] \
                if elliptic else \
                [mol.get("sigma", mol.get("sigma1", np.nan)) * pixel_nm]
            native = rep.ts_native(mol, pixel_nm=pixel_nm)
            writer.writerow([
                float(mol.get("id", i)),
                float(mol.get("frame", frame_offset)),
                # the plugin's own convention: 0-based with pixel centres at
                # half-integers, because
                # MultipleLocationsImageFitting.java:93 adds ``xInt + 0.5`` to
                # a fit done on a **window-local** grid
                # (``initializeGrid``: -subimageSize..+subimageSize). This port
                # fits on a full-image grid and reported the
                # centre-at-integer value, so every exported coordinate sat
                # half a pixel -- 53.2 nm at 106.4 nm/px -- from what the
                # plugin writes for the same molecule. Measured on synthetic
                # spots, not assumed: representation.ORIGIN_CALIBRATION.
                native["x_nm"],
                native["y_nm"],
                *width,
                # missing stays missing: get(..., 0) wrote "not measured" as a
                # measured zero, which passes an intensity cut and then
                # divides into a Thompson uncertainty
                mol.get("intensity", np.nan),
                mol.get("offset", np.nan),
                mol.get("bkgstd", np.nan),
                mol.get("chi2", np.nan),
                mol.get("uncertainty", mol.get("err_x_nm",
                                               native["uncertainty_nm"])),
            ])
    return path


def import_csv(path, pixel_nm=106.4):
    """Read a ThunderSTORM Results CSV into a list of molecule dicts.

    Returns molecules in SAFI's internal convention: x/y in zero-based
    pixel coordinates (TS exports in nm unless camera is in px mode).
    """
    import csv
    molecules = []
    with open(path, encoding="utf-8") as fh:
        sample = fh.read(4096)
        fh.seek(0)
        dialect = csv.Sniffer().sniff(sample, delimiters="\t,;")
        reader = csv.DictReader(fh, dialect=dialect)
        for row in reader:
            mol = {}
            for key in reader.fieldnames:
                clean = key.strip().lower()
                try:
                    mol[clean] = float(row[key])
                except (ValueError, TypeError):
                    mol[clean] = np.nan
            molecules.append(_normalize_ts_molecule(mol, pixel_nm))
    return molecules


def _normalize_ts_molecule(raw, pixel_nm):
    """Convert one TS CSV row (nm-based) into SAFI pixel-based molecule.

    The coordinate columns come back through the same calibrated origin table
    ``export_csv`` writes through: a CSV -- this port's or the plugin's own --
    holds 0-based coordinates with pixel centres at half-integers, and SAFI's
    events array wants centres at integers. Reading one without that step put
    imported plugin results half a pixel (53.2 nm at 106.4 nm/px) off every
    SAFI localisation, in the same direction for every row, which is exactly
    the kind of shift a registration step then absorbs and hides.
    """
    mol = {}
    mol["frame"] = int(raw.get("frame", 0))
    for nm_key, px_key in (("x [nm]", "x"), ("y [nm]", "y"),
                           ("sigma1 [nm]", "sigma1"),
                           ("sigma2 [nm]", "sigma2"),
                           ("sigma [nm]", "sigma")):
        if nm_key in raw and np.isfinite(raw[nm_key]):
            mol[px_key] = raw[nm_key] / pixel_nm
        elif px_key in raw and np.isfinite(raw.get(px_key, np.nan)):
            mol[px_key] = raw[px_key]
    # widths are lengths, not positions: only x/y carry an origin
    for px_key in ("x", "y"):
        if px_key in mol:
            mol[px_key] = float(rep.convert_origin(mol[px_key], "ts", "python"))
    for key in ("intensity [photon]", "offset [photon]",
                "bkgstd [photon]", "uncertainty [nm]"):
        short = key.split("[")[0].strip()
        if key in raw:
            mol[short] = raw[key]
        elif short in raw:
            mol[short] = raw[short]
    # id and chi2 carry no units, so they were dropped by the loop above and
    # a round trip through export_csv lost them
    for key in ("id", "chi2"):
        if key in raw and np.isfinite(raw[key]):
            mol[key] = raw[key]
    return mol


# ---------------------------------------------------- molecules → events
def molecules_to_events(molecules, pixel_nm=106.4, frame_offset=0,
                        camera=None):
    """Convert TS molecule dicts into a safi_detect.COLUMNS event array.

    This is the entry point for both the TS CSV importer and the eventual
    TS branch detection pipeline: once molecules are in this array format,
    every SAFI downstream step (2b drift, 2c filter, 4/5/8/9) works unchanged.

    The array's own definitions are MATLAB's, because that is what every other
    producer and consumer of it means (see the note on the intensity columns
    below), so the intensity quantities are converted through
    :mod:`representation` instead of being copied across. ``camera`` is the
    one the molecules were converted to photons with, needed to put those
    columns back in the ADU the definitions are stated in. The plugin's own
    quantities are not lost: they are what the TS CSV carries.

    A molecule with no retained fit window -- one imported from a CSV --
    cannot have MATLAB's window sum or per-column std recomputed, so those
    two columns come back NaN rather than holding the plugin's near-neighbours
    of them.
    """
    columns = len(sd.COLUMNS)
    # zeros, not NaN: the columns this function does not fill (r2, snr, event
    # number, residence time) are filled by later stages, and a NaN there
    # makes every comparison in apply_filter false, i.e. drops the row
    out = np.zeros((len(molecules), columns))
    for i, mol in enumerate(molecules):
        out[i, sd.COL["frame"]] = mol.get("frame", frame_offset)
        out[i, sd.COL["row"]] = mol.get("y", 0)
        out[i, sd.COL["col"]] = mol.get("x", 0)
        sigma = mol.get("sigma", mol.get("sigma1", 0))
        sigma2 = mol.get("sigma2", sigma)
        out[i, sd.COL["sigma_x_px"]] = sigma
        out[i, sd.COL["sigma_y_px"]] = sigma2
        out[i, sd.COL["sigma_x_nm"]] = sigma * pixel_nm
        out[i, sd.COL["sigma_y_nm"]] = sigma2 * pixel_nm
        out[i, sd.COL["x_nm"]] = mol.get("x", 0) * pixel_nm
        out[i, sd.COL["y_nm"]] = mol.get("y", 0) * pixel_nm
        # These four columns are defined by iQ_ProtnCount_v9, not by the
        # plugin: safi_detect's own fitter fills amp with the fitted peak
        # amplitude, intensity with sum(model - offset) over the FIT WINDOW
        # and std_b with the per-column residual std. The TS engine wrote the
        # plugin's quantities into the same columns -- amp and intensity both
        # got the analytic photon total, so they were equal to each other and
        # neither was what its name says -- and every consumer
        # (apply_filter's intensity cut, localisation_error, the MATLAB
        # sidecar) then read them as MATLAB's.
        native = rep.matlab_native(mol, pixel_nm=pixel_nm, camera=camera)
        out[i, sd.COL["amp"]] = native["amp_counts"]
        out[i, sd.COL["offset"]] = native["background_counts"]
        out[i, sd.COL["intensity"]] = native["int_counts"]
        out[i, sd.COL["std_b"]] = native["std_b_counts"]
        out[i, sd.COL["err_x_nm"]] = native["err_x_nm"]
        out[i, sd.COL["err_y_nm"]] = native["err_y_nm"]
        if np.isfinite(mol.get("uncertainty", np.nan)):
            # an imported CSV carries the plugin's own Thompson value and no
            # fit window, so there is nothing to recompute from
            out[i, sd.COL["err_x_nm"]] = mol["uncertainty"]
            out[i, sd.COL["err_y_nm"]] = mol["uncertainty"]
        # peak positions = the detector positions (best available)
        out[i, sd.COL["peak_row"]] = np.round(mol.get("y", 0))
        out[i, sd.COL["peak_col"]] = np.round(mol.get("x", 0))
        # ellipticity only when both sigmas available
        if sigma > 0 and sigma2 > 0:
            out[i, sd.COL["ellipticity"]] = abs(sigma - sigma2) / (sigma + sigma2)
    return out


# ------------------------------------------------- events → MATLAB 22 col
MATLAB_22_COLUMNS = (
    "x_px_1based", "y_px_1based", "x_nm_1based", "y_nm_1based", "z_nm",
    "sigma_x_px", "sigma_y_px", "sigma_x_nm", "sigma_y_nm", "ellipticity",
    "psf_width_minus_height_px", "analysis_frame_1based", "amplitude_counts",
    "background_counts", "intensity_counts", "background_noise_counts",
    "event_number", "residence_time_s", "peak_x_px_1based",
    "peak_y_px_1based", "error_x_nm", "error_y_nm",
)

MAPPING_22 = {
    # MATLAB column index (0-based) → (source field, notes)
    0: ("col + 1", "zero-based px → one-based px"),
    1: ("row + 1", "zero-based px → one-based px"),
    2: ("col * pixel_nm + pixel_nm", "one-based nm (MATLAB origin = pixel 1)"),
    3: ("row * pixel_nm + pixel_nm", "one-based nm"),
    4: ("0", "z not measured (2D); always 0"),
    5: ("sigma_x_px", "symmetric model: sigma1 = sigma2 = sigma"),
    6: ("sigma_y_px", ""),
    7: ("sigma_x_nm", ""),
    8: ("sigma_y_nm", ""),
    9: ("ellipticity", "symmetric model: always 0; elliptic: |s1-s2|/(s1+s2)"),
    10: ("sigma_x_px - sigma_y_px", ""),
    11: ("frame - start + 1", "zero-based analysis frame → one-based"),
    12: ("amp", "peak amplitude intensity/(2*pi*sigma^2), MATLAB's results.a."
         "  Was written from `intensity`, i.e. the integrated photon count,"
         "  which also made columns 13 and 15 identical."),
    13: ("offset", "fitted background offset b; TS reports it in photons,"
         "  MATLAB in ADU -- representation.matlab_native converts."),
    14: ("intensity", "MATLAB's Int = sum(G - b) over the FIT WINDOW, ADU."
         "  TS's `intensity` is the analytic all-space integral, ~1% larger"
         "  in a 9x9 window at sigma=1.6 and more as sigma grows."),
    15: ("std_b", "MATLAB: mean(std(zi - G)), per-COLUMN std averaged."
         "  TS's bkgstd is one std over the whole window; equal only for a"
         "  residual that is homoscedastic across columns."),
    16: ("0", "event multiplicity: filled by burst linker, not the detector"),
    17: ("0", "residence time: filled by burst linker"),
    18: ("peak_col + 1", ""),
    19: ("peak_row + 1", ""),
    20: ("err_x_nm", "BOTH sides are Thompson -- MoleculeDescriptor.java:312"
         "  and fig_show_v7_4.m:27 are the same equation. (The earlier note"
         "  here said TS used Fisher/CRB; that was wrong.) They differ in"
         "  what goes in: MATLAB's N comes from Int through"
         "  (cts/g)*(S/QE)*3.65, TS's from intensity[photon]; MATLAB's b is"
         "  std_b, TS's is bkgstd; MATLAB is per-axis, TS is one value."),
    21: ("err_y_nm", ""),
}


def events_to_matlab_22(events, start, pixel_nm):
    """safi_detect events array → MATLAB 22-column rows (zero-based px in)."""
    e = np.asarray(events, float).reshape(-1, len(sd.COLUMNS))
    out = np.zeros((len(e), 22))
    if not len(e):
        return out
    c = sd.COL
    out[:, 0] = e[:, c["col"]] + 1
    out[:, 1] = e[:, c["row"]] + 1
    out[:, 2] = out[:, 0] * pixel_nm
    out[:, 3] = out[:, 1] * pixel_nm
    out[:, 5] = e[:, c["sigma_x_px"]]
    out[:, 6] = e[:, c["sigma_y_px"]]
    out[:, 7] = e[:, c["sigma_x_nm"]]
    out[:, 8] = e[:, c["sigma_y_nm"]]
    out[:, 9] = e[:, c["ellipticity"]]
    out[:, 10] = out[:, 5] - out[:, 6]
    out[:, 11] = e[:, c["frame"]] - int(start) + 1
    out[:, 12] = e[:, c["amp"]]
    out[:, 13] = e[:, c["offset"]]
    out[:, 14] = e[:, c["intensity"]]
    out[:, 15] = e[:, c["std_b"]]
    out[:, 18] = e[:, c["peak_col"]] + 1
    out[:, 19] = e[:, c["peak_row"]] + 1
    out[:, 20] = e[:, c["err_x_nm"]]
    out[:, 21] = e[:, c["err_y_nm"]]
    return out


# ---------------------------------------------- MATLAB combo → Python
def import_matlab_combo(mat_path, pixel_nm=106.4, start=0):
    """Load MATLAB s1's XYZ_all_combo.mat and return Python events.

    ``XYZ_all_combo`` is a seg_num × th_num cell of N×22 matrices. This
    importer stacks all cells and converts the 22-column layout back into
    a safi_detect events array (zero-based coordinates, frame = global).
    """
    from safi_mat import load_matlab     # v5, or v7.3 since D-038
    data = load_matlab(mat_path)
    if "XYZ_all_combo" not in data:
        raise ValueError(f"{mat_path} 中没有 XYZ_all_combo 变量")
    combo = data["XYZ_all_combo"]
    matrices = []
    combo = np.atleast_2d(combo)
    for i in range(combo.shape[0]):
        for j in range(combo.shape[1]):
            cell = combo[i, j]
            if cell is not None and len(cell) > 0:
                matrices.append(np.asarray(cell, float))
    if not matrices:
        return np.zeros((0, len(sd.COLUMNS)))
    all_rows = np.vstack(matrices)
    return _matlab_22_to_events(all_rows, pixel_nm, start)


def _matlab_22_to_events(rows, pixel_nm, start):
    """MATLAB event rows → safi_detect events array.

    s1 writes **20** columns, not 22: iQ_ProtnCount_v9 fills 1..16 plus 19..20
    (the integer peak pixel), and columns 17/18 (event number, residence time)
    and 21/22 (the localisation errors) are added later by fig_show_v7_4. So a
    real XYZ_all_combo.mat is N x 20 and reading rows[:, 20] off it raises
    IndexError -- this only ever passed its tests because they built synthetic
    22-column input. Anything past column 20 is read when present and left NaN
    when not, so both an s1 product and a post-fig_show one load.
    """
    rows = np.atleast_2d(np.asarray(rows, float))
    width = rows.shape[1]
    if width < 20:
        raise ValueError(
            f"MATLAB 事件表只有 {width} 列，至少需要 20 列"
            "（iQ_ProtnCount_v9 的 1..16 加峰位 19..20）")
    c = sd.COL
    n = len(rows)
    events = np.zeros((n, len(sd.COLUMNS)))
    events[:, c["col"]] = rows[:, 0] - 1               # 1-based → 0-based
    events[:, c["row"]] = rows[:, 1] - 1
    events[:, c["x_nm"]] = rows[:, 2] - pixel_nm       # 1-based nm → 0-based
    events[:, c["y_nm"]] = rows[:, 3] - pixel_nm
    events[:, c["sigma_x_px"]] = rows[:, 5]
    events[:, c["sigma_y_px"]] = rows[:, 6]
    events[:, c["sigma_x_nm"]] = rows[:, 7]
    events[:, c["sigma_y_nm"]] = rows[:, 8]
    events[:, c["ellipticity"]] = rows[:, 9]
    events[:, c["frame"]] = rows[:, 11] + start - 1     # 1-based → 0-based + start
    events[:, c["amp"]] = rows[:, 12]
    events[:, c["offset"]] = rows[:, 13]
    events[:, c["intensity"]] = rows[:, 14]
    events[:, c["std_b"]] = rows[:, 15]
    events[:, c["peak_col"]] = rows[:, 18] - 1
    events[:, c["peak_row"]] = rows[:, 19] - 1
    # 21/22 exist only after fig_show has run
    events[:, c["err_x_nm"]] = rows[:, 20] if width > 20 else np.nan
    events[:, c["err_y_nm"]] = rows[:, 21] if width > 21 else np.nan
    return events

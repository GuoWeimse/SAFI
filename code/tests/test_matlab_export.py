"""Step 3 MATLAB v5 bridge: source columns, one-based coordinates and cells."""
from __future__ import annotations

import os
import sys
import tempfile
from contextlib import nullcontext

import numpy as np
from scipy.io import loadmat

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

import safi_detect as sd  # noqa: E402
import safi_matlab_export as bridge  # noqa: E402


def event(frame, x, y, *, passed=True):
    row = np.zeros(len(sd.COLUMNS), float)
    row[sd.COL["frame"]] = frame
    row[sd.COL["col"]] = x
    row[sd.COL["row"]] = y
    row[sd.COL["x_nm"]] = 106.4 * x
    row[sd.COL["y_nm"]] = 106.4 * y
    row[sd.COL["peak_col"]] = round(x)
    row[sd.COL["peak_row"]] = round(y)
    row[sd.COL["amp"]] = 250
    row[sd.COL["offset"]] = 12
    row[sd.COL["intensity"]] = 1200
    row[sd.COL["sigma_x_px"]] = 1.2
    row[sd.COL["sigma_y_px"]] = 1.4
    row[sd.COL["sigma_x_nm"]] = 127.68
    row[sd.COL["sigma_y_nm"]] = 148.96
    row[sd.COL["ellipticity"]] = 2 * .2 / 2.6
    row[sd.COL["std_b"]] = 8
    row[sd.COL["err_x_nm"]] = 32
    row[sd.COL["err_y_nm"]] = 35
    return row, passed


items = [event(1000, 10.25, 20.5), event(1001, 10.3, 20.55, passed=False),
         event(1003, 30.1, 40.2)]
events = np.vstack([value for value, _ in items])
passed = np.asarray([flag for _, flag in items], bool)
bk = np.array([[1000, 2, 1, 1, 50, 3, 4],
               [1001, 1, 1, 0, 52, 3, 4],
               [1002, 0, 0, 0, 49, 3, 4],
               [1003, 1, 1, 1, 51, 3, 4]], float)

smoke_dir = os.environ.get("SAFI_MATLAB_SMOKE_DIR")
folder_context = (nullcontext(smoke_dir) if smoke_dir
                  else tempfile.TemporaryDirectory())
with folder_context as tmp:
    os.makedirs(tmp, exist_ok=True)
    source = os.path.join(tmp, "events_Cy5_th7_a1b2c3.npz")
    paths = bridge.export(source, events, passed, bk, start=1000,
                          pixel_nm=106.4, exp_time=.05, delta_nm=100, k=7)
    expected = {"XYZ_all_combo.mat", "XYZ_count_combo.mat",
                "XYZ_repeat_combo.mat", "BKinfo_combo.mat",
                "flt_new_sgm100_th7.mat", "SAFI_bridge_info.mat"}
    assert expected.issubset({os.path.basename(path) for path in paths})
    folder = os.path.dirname(paths[0])
    all_cell = loadmat(os.path.join(folder, "XYZ_all_combo.mat"))["XYZ_all_combo"]
    count_cell = loadmat(os.path.join(folder, "XYZ_count_combo.mat"))["XYZ_count_combo"]
    repeat_cell = loadmat(os.path.join(folder, "XYZ_repeat_combo.mat"))["XYZ_repeat_combo"]
    bk_cell = loadmat(os.path.join(folder, "BKinfo_combo.mat"))["BKinfo_combo"]
    assert all_cell.shape == count_cell.shape == repeat_cell.shape == bk_cell.shape == (1, 1)
    all_rows = all_cell[0, 0]
    count = count_cell[0, 0]
    repeat = repeat_cell[0, 0]
    assert all_rows.shape == (3, 22)
    assert count.shape == (2, 22)
    assert repeat.shape == (1, 22)
    assert np.array_equal(all_rows[:, 11], [1, 2, 4])
    assert np.allclose(all_rows[0, [0, 1, 2, 3, 18, 19]],
                       [11.25, 21.5, 1197.0, 2287.6, 11, 21])
    assert np.isclose(count[0, 17], .1)
    assert np.array_equal(count[:, 11], [1, 4])
    assert np.array_equal(repeat[:, 11], [2])
    assert bk_cell[0, 0].shape == (4, 4)
    filtered = loadmat(os.path.join(folder, "flt_new_sgm100_th7.mat"))["flt_new"]
    assert filtered.shape == (2, 22)
    assert np.array_equal(filtered[:, 11], [1, 4])
    assert np.array_equal(filtered[:, 16], [1, 1])

    empty_source = os.path.join(tmp, "events_empty_th7_000000.npz")
    empty_paths = bridge.export(
        empty_source, np.empty((0, len(sd.COLUMNS))), np.empty(0, bool),
        np.empty((0, 7)), start=1000, pixel_nm=106.4, exp_time=.05,
        delta_nm=100, k=7)
    empty_cell = loadmat(os.path.join(os.path.dirname(empty_paths[0]),
                                      "XYZ_count_combo.mat"))["XYZ_count_combo"]
    assert empty_cell[0, 0].shape == (0, 22)
    assert os.path.dirname(empty_paths[0]) != folder

    # fig_show_v7_4's single-molecule split: rows wider than SM_flt and dimmer
    # than the mean single-molecule intensity are "diffuse" and leave flt_new;
    # wide but bright ones stay and count round(I / mean) molecules, rounded
    # the MATLAB way (2.5 -> 3)
    wide = []
    for i, (frame, inten, sx) in enumerate(((2000, 1200, 127.68), (2002, 1200, 127.68),
                                            (2004, 1200, 127.68), (2006, 800, 450.0),
                                            (2008, 3000, 450.0))):
        row, _ = event(frame, 50 + 10 * i, 60)
        row[sd.COL["intensity"]] = inten
        row[sd.COL["sigma_x_nm"]] = sx
        wide.append(row)
    wide = np.vstack(wide)
    wide_pass = np.ones(len(wide), bool)
    wide_source = os.path.join(tmp, "events_wide_th7_111111.npz")
    selection = bridge.flt_new_selection(wide, wide_pass, 100.0, 400.0, .05)
    wide_paths = bridge.export(wide_source, wide, wide_pass, np.empty((0, 7)),
                               start=2000, pixel_nm=106.4, exp_time=.05,
                               delta_nm=100, k=7, linking=selection)
    wide_folder = os.path.dirname(wide_paths[0])
    flt = loadmat(os.path.join(wide_folder, "flt_new_sgm100_th7.mat"))["flt_new"]
    diff = loadmat(os.path.join(wide_folder, "flt_new_diff_sgm100_th7.mat"))["flt_new_diff"]
    assert flt.shape[0] == 4, flt.shape
    assert diff.shape[0] == 1 and np.isclose(diff[0, 14], 800)
    assert np.array_equal(np.sort(flt[:, 14]), [1200, 1200, 1200, 3000])
    assert flt[np.argmax(flt[:, 14]), 16] == 3
    assert len(selection["index"]) == 4
    assert np.array_equal(np.sort(wide[selection["index"], sd.COL["intensity"]]),
                          [1200, 1200, 1200, 3000])
    print("MATLAB bridge matrices, cell names, units, frames, dwell and filtering: ok")

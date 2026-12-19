"""Carry analysis ROIs from one dataset to another (D-063, review 5.5).

The same pixel coordinates are not the same place once the stage has moved
between two movies, so a ROI drawn on one sample can be carried over two
ways: as it is, or moved by the translation between the two images. The
translation comes from phase correlation of the images the ROI editor shows
(the mean of NN frames after the background window), whole-pixel peak plus a
parabolic sub-pixel step. Only a translation: no rotation or scale, which
movies of one batch on one stage do not have.

Pure functions, no Qt: the window (safi_qt.dialogs.roi_map) draws and asks.
"""
from __future__ import annotations

import numpy as np

import safi_regional


def _prepared(image):
    image = np.asarray(image, float)
    image = image - np.median(image)
    rows, cols = image.shape
    window = np.outer(np.hanning(rows), np.hanning(cols))
    return image * window


def phase_shift(reference, moving):
    """``(d_row, d_col, peak)``: ``moving`` is ``reference`` moved by
    (d_row, d_col) pixels; ``peak`` is the correlation peak (0-1), how much
    of the two images that one translation explains."""
    a, b = _prepared(reference), _prepared(moving)
    if a.shape != b.shape:
        raise ValueError(f"两幅图大小不同（{a.shape[0]}×{a.shape[1]} 与 "
                         f"{b.shape[0]}×{b.shape[1]}），不能直接配准")
    fa, fb = np.fft.fft2(a), np.fft.fft2(b)
    cross = fb * np.conj(fa)
    magnitude = np.abs(cross)
    cross /= np.where(magnitude > 0, magnitude, 1.0)
    surface = np.real(np.fft.ifft2(cross))
    peak_index = np.unravel_index(int(np.argmax(surface)), surface.shape)
    peak = float(surface[peak_index])
    shift = []
    for axis, size in enumerate(surface.shape):
        i = peak_index[axis]
        before = list(peak_index)
        after = list(peak_index)
        before[axis] = (i - 1) % size
        after[axis] = (i + 1) % size
        lo, mid, hi = surface[tuple(before)], surface[peak_index], surface[tuple(after)]
        denom = lo - 2 * mid + hi
        step = 0.5 * (lo - hi) / denom if denom else 0.0
        value = i + float(np.clip(step, -0.5, 0.5))
        if value > size / 2:
            value -= size
        shift.append(value)
    return shift[0], shift[1], peak


def moved(rois, d_row, d_col):
    """The ROIs moved by (d_row, d_col); ids, names, sizes, angles kept."""
    out = []
    for roi in rois:
        roi = safi_regional.validate_roi(roi)
        roi["center"] = [roi["center"][0] + d_row, roi["center"][1] + d_col]
        out.append(roi)
    return out


def outside(rois, shape):
    """Names of the ROIs with a corner outside an image of ``shape``."""
    rows, cols = shape[:2]
    names = []
    for roi in rois:
        corners = safi_regional.roi_polygon(roi)
        if ((corners[:, 0] < -0.5).any() or (corners[:, 0] > rows - 0.5).any()
                or (corners[:, 1] < -0.5).any() or (corners[:, 1] > cols - 0.5).any()):
            names.append(safi_regional.validate_roi(roi)["name"])
    return names


def consistency(source, target):
    """What differs between two datasets that the ROIs care about. Each of
    ``source``/``target``: {"name", "shape", "pixel_nm"}. A list of lines."""
    lines = []
    if tuple(source["shape"][:2]) != tuple(target["shape"][:2]):
        lines.append(f"图像大小不同：{source['name']} {source['shape'][0]}×{source['shape'][1]}，"
                     f"{target['name']} {target['shape'][0]}×{target['shape'][1]}")
    a, b = source.get("pixel_nm"), target.get("pixel_nm")
    if a and b and abs(a - b) > 0.01 * max(a, b):
        lines.append(f"影片记录的像元不同：{source['name']} {a:g} nm，{target['name']} {b:g} nm"
                     "——同样的像素框对应不同的实际尺寸，这两组不能一起跑")
    return lines

"""detectors.* from ThunderSTORM v1.3: candidate peak detection.

All three families take the filtered image plus a threshold (a number or a
:class:`~safi_thunderstorm.threshold.ThresholdFormula` evaluated against the
filter's exported planes) and return ``(N, 3)`` arrays of ``(row, col,
value)`` in the Java traversal order.

- LocalMaximaDetector: strict ``>`` neighbour comparison (plateaus survive),
  border pixels compared only against existing neighbours, scanned interior
  -> edges -> corners exactly like the Java loops.
- NonMaxSuppressionDetector: pixel equals its (2r+1)-box dilation maximum and
  clears the threshold; the outer ``radius`` ring is never scanned.
- CentroidOfConnectedComponentsDetector: 8-connected components of the pixels
  at or above the threshold; each component reports its sub-pixel centroid
  and the image value at the rounded centroid. The optional ImageJ watershed
  pre-split is not ported yet and raises instead of silently differing.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from .threshold import ThresholdFormula

CONNECTIVITY_4 = 4
CONNECTIVITY_8 = 8


_FORMULA_CACHE = {}


def _threshold_value(threshold, planes, seg_sz=None):
    """A number passes through; a string parses (once) as a TS formula.

    With ``seg_sz`` (SAFI's per-tile extension, off by default) a formula is
    evaluated tile-by-tile into a threshold **map** instead of one global
    number; a plain numeric threshold has no statistic to localise and is
    returned unchanged.
    """
    if isinstance(threshold, ThresholdFormula):
        if seg_sz is not None:
            return threshold.evaluate_tiled(planes, seg_sz)
        return threshold.evaluate(planes)
    if isinstance(threshold, str):
        tree = _FORMULA_CACHE.get(threshold)
        if tree is None:
            tree = _FORMULA_CACHE[threshold] = ThresholdFormula(threshold)
        if seg_sz is not None:
            return tree.evaluate_tiled(planes, seg_sz)
        return tree.evaluate(planes)
    return float(threshold)


def _thr_at(thr, row, col):
    """Scalar comparison helper: a threshold map indexes, a scalar passes."""
    if isinstance(thr, np.ndarray):
        return thr[row, col]
    return thr


class LocalMaximaDetector:
    DEFAULT_THRESHOLD = "std(Wave.F1)"

    def __init__(self, connectivity=CONNECTIVITY_8, threshold=DEFAULT_THRESHOLD,
                 seg_sz=None):
        if connectivity not in (CONNECTIVITY_4, CONNECTIVITY_8):
            raise ValueError("connectivity must be 4 or 8")
        self.connectivity = int(connectivity)
        self.threshold = threshold
        self.seg_sz = seg_sz

    def detect_molecule_candidates(self, image, planes=None):
        img = np.asarray(image, float)
        thr = _threshold_value(self.threshold, planes, self.seg_sz)
        self.threshold_value = thr
        height, width = img.shape
        out = []

        def is_max(row, col):
            value = img[row, col]
            if value < _thr_at(thr, row, col):
                return False
            for dr, dc in ((0, -1), (0, 1), (-1, 0), (1, 0)):
                r, c = row + dr, col + dc
                if 0 <= r < height and 0 <= c < width and img[r, c] > value:
                    return False
            if self.connectivity == CONNECTIVITY_8:
                for dr, dc in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
                    r, c = row + dr, col + dc
                    if 0 <= r < height and 0 <= c < width and img[r, c] > value:
                        return False
            return True

        # the Java loops: x (column) outer, y (row) inner, interior first
        for col in range(1, width - 1):
            for row in range(1, height - 1):
                if is_max(row, col):
                    out.append((row, col, img[row, col]))
        for row in range(1, height - 1):              # left edge, then right
            if is_max(row, 0):
                out.append((row, 0, img[row, 0]))
            if is_max(row, width - 1):
                out.append((row, width - 1, img[row, width - 1]))
        for col in range(1, width - 1):               # top edge, then bottom
            if is_max(0, col):
                out.append((0, col, img[0, col]))
            if is_max(height - 1, col):
                out.append((height - 1, col, img[height - 1, col]))
        for row, col in ((0, 0), (0, width - 1), (height - 1, 0),
                         (height - 1, width - 1)):
            if is_max(row, col):
                out.append((row, col, img[row, col]))
        return np.asarray(out, float).reshape(-1, 3)


class NonMaxSuppressionDetector:
    DEFAULT_THRESHOLD = "std(Wave.F1)"

    def __init__(self, radius=1, threshold=DEFAULT_THRESHOLD, seg_sz=None):
        if int(radius) < 1:
            raise ValueError("radius must be >= 1")
        self.radius = int(radius)
        self.threshold = threshold
        self.seg_sz = seg_sz

    def detect_molecule_candidates(self, image, planes=None):
        img = np.asarray(image, float)
        thr = _threshold_value(self.threshold, planes, self.seg_sz)
        self.threshold_value = thr
        r = self.radius
        dilated = ndimage.maximum_filter(img, size=2 * r + 1, mode="nearest")
        out = []
        for row in range(r, img.shape[0] - r):
            for col in range(r, img.shape[1] - r):
                value = img[row, col]
                if dilated[row, col] == value and value >= _thr_at(thr, row, col):
                    out.append((row, col, value))
        return np.asarray(out, float).reshape(-1, 3)


class CentroidOfConnectedComponentsDetector:
    DEFAULT_THRESHOLD = "std(Wave.F1)"

    def __init__(self, threshold=DEFAULT_THRESHOLD, use_watershed=False,
                 seg_sz=None):
        if use_watershed:
            raise NotImplementedError(
                "CentroidOfConnectedComponentsDetector 的 watershed 选项尚未移植"
                "（ImageJ findMaxima SEGMENTED）；当前版本请保持默认关闭")
        self.threshold = threshold
        self.use_watershed = bool(use_watershed)
        self.seg_sz = seg_sz

    def detect_molecule_candidates(self, image, planes=None):
        img = np.asarray(image, float)
        thr = _threshold_value(self.threshold, planes, self.seg_sz)
        self.threshold_value = thr
        mask = img >= thr
        labels, _n = ndimage.label(mask, structure=np.ones((3, 3), int))
        out = []
        for index in range(1, _n + 1):
            rows, cols = np.nonzero(labels == index)
            cy, cx = rows.mean(), cols.mean()
            value = img[int(round(cy)), int(round(cx))]
            out.append((cy, cx, value))
        return np.asarray(out, float).reshape(-1, 3)

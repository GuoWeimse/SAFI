"""Detectors and threshold formulas ported from ThunderSTORM v1.3."""
from __future__ import annotations

import os
import sys

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

from safi_thunderstorm import filters as tf  # noqa: E402
from safi_thunderstorm.detectors import (  # noqa: E402
    CentroidOfConnectedComponentsDetector, LocalMaximaDetector,
    NonMaxSuppressionDetector)
from safi_thunderstorm.threshold import FormulaError, ThresholdFormula  # noqa: E402

count = 0


def check(label, condition, detail=""):
    global count
    count += 1
    if not condition:
        raise AssertionError(label + (f": {detail}" if detail else ""))
    print("  ok  " + label)


print("阈值公式引擎")
rng = np.random.default_rng(7)
plane_f1 = rng.normal(0, 3, (20, 24))
plane_f2 = rng.normal(5, 2, (20, 24))
planes = {"Wave": {"I": np.zeros((20, 24)), "F": plane_f1.copy(),
                   "F1": plane_f1, "F2": plane_f2}}
check("std(Wave.F1) is the population std",
      abs(ThresholdFormula("std(Wave.F1)").evaluate(planes)
          - plane_f1.std()) < 1e-12)
check("arithmetic combines plane statistics",
      abs(ThresholdFormula("6*std(Wave.F1) + mean(Wave.F2)").evaluate(planes)
          - (6 * plane_f1.std() + plane_f2.mean())) < 1e-12)
check("unary minus and parentheses",
      abs(ThresholdFormula("-(std(Wave.F1) - 2) / 2").evaluate(planes)
          - (-(plane_f1.std() - 2) / 2)) < 1e-12)
check("median of an even count averages the middle pair",
      abs(ThresholdFormula("median(Wave.F1)").evaluate(planes)
          - np.median(plane_f1)) < 1e-12)
check("abs and max/min/sum work",
      abs(ThresholdFormula("abs(-max(Wave.F1))").evaluate(planes)
          - plane_f1.max()) < 1e-12
      and abs(ThresholdFormula("sum(Wave.F1) - min(Wave.F1)").evaluate(planes)
              - (plane_f1.sum() - plane_f1.min())) < 1e-6)
for bad in ("std(Unknown.F1)", "cos(Wave.F1)", "std(Wave.F9)",
            "1 +", "std Wave", "1 & 2"):
    try:
        ThresholdFormula(bad).evaluate(planes)
    except (FormulaError, ZeroDivisionError):
        pass
    else:
        raise AssertionError(f"公式 {bad!r} 应当被拒绝")
print("  ok  malformed formulas are rejected")

print("LocalMaximaDetector")
image = rng.normal(0, 1, (30, 32))
yy, xx = np.mgrid[:30, :32]
for centre in ((10, 12), (18, 25)):
    image += 50 * np.exp(-.5 * (((yy - centre[0]) / 1.3) ** 2
                                + ((xx - centre[1]) / 1.3) ** 2))
image[3, 3] = 4.0                       # a sub-threshold blip
det = LocalMaximaDetector(8, threshold=5.0)
pts = det.detect_molecule_candidates(image)
check("both gaussian peaks found, blip below threshold not",
      len(pts) == 2 and {tuple(p[:2].astype(int)) for p in pts}
      == {(10, 12), (18, 25)}, str(pts))
plateau = np.zeros((9, 9))
plateau[4, 3:6] = 10.0                  # an equal-value plateau
pts = LocalMaximaDetector(8, threshold=1.0).detect_molecule_candidates(plateau)
check("plateau survives (strict > comparison only)",
      len(pts) == 3, str(pts))
pts4 = LocalMaximaDetector(4, threshold=1.0).detect_molecule_candidates(plateau)
check("4-connectivity also keeps the plateau", len(pts4) == 3)
edge = np.zeros((7, 40))
edge[0, 5] = 9.0                        # maximum on the top edge
edge[6, 30] = 8.0                       # maximum on the bottom edge
pts = LocalMaximaDetector(8, threshold=1.0).detect_molecule_candidates(edge)
check("edge maxima are detected (missing neighbours are skipped)",
      len(pts) == 2 and {(int(p[0]), int(p[1])) for p in pts}
      == {(0, 5), (6, 30)}, str(pts))
diag = np.zeros((5, 5))
diag[2, 2] = 5.0
diag[1, 1] = 3.0
diag[3, 3] = 3.0
pts8 = LocalMaximaDetector(8, threshold=1.0).detect_molecule_candidates(diag)
pts4 = LocalMaximaDetector(4, threshold=1.0).detect_molecule_candidates(diag)
check("8-connectivity drops diagonal shoulders, 4 keeps them",
      len(pts8) == 1 and len(pts4) == 3)

print("NonMaxSuppressionDetector")
pts = NonMaxSuppressionDetector(1, threshold=5.0).detect_molecule_candidates(
    image)
check("NMS finds the two peaks",
      len(pts) == 2 and {tuple(p[:2].astype(int)) for p in pts}
      == {(10, 12), (18, 25)})
pts = NonMaxSuppressionDetector(3, threshold=5.0).detect_molecule_candidates(
    image)
check("radius 3 still finds the separated peaks", len(pts) == 2)
edge_pts = NonMaxSuppressionDetector(1, threshold=1.0) \
    .detect_molecule_candidates(edge)
check("NMS never scans the border ring", len(edge_pts) == 0)
two_close = np.zeros((11, 11))
two_close[5, 4] = 10.0
two_close[5, 6] = 9.0
pts = NonMaxSuppressionDetector(1, threshold=1.0) \
    .detect_molecule_candidates(two_close)
check("two adjacent peaks both survive radius-1 NMS", len(pts) == 2)

print("CentroidOfConnectedComponentsDetector")
blob = np.zeros((21, 21))
blob += 30 * np.exp(-.5 * (((yy[:21, :21] - 8) / 2.0) ** 2
                           + ((xx[:21, :21] - 6) / 2.0) ** 2))
pts = CentroidOfConnectedComponentsDetector(threshold=6.0) \
    .detect_molecule_candidates(blob)
check("one component with sub-pixel centroid near the blob centre",
      len(pts) == 1 and abs(pts[0, 0] - 8) < 0.5 and abs(pts[0, 1] - 6) < 0.5,
      str(pts))
two = blob.copy()
two += 30 * np.exp(-.5 * (((yy[:21, :21] - 8) / 2.0) ** 2
                          + ((xx[:21, :21] - 16) / 2.0) ** 2))
pts = CentroidOfConnectedComponentsDetector(threshold=6.0) \
    .detect_molecule_candidates(two)
check("two separated blobs give two components", len(pts) == 2)
try:
    CentroidOfConnectedComponentsDetector(threshold="std(Wave.F1)",
                                          use_watershed=True)
except NotImplementedError:
    print("  ok  watershed option refuses instead of silently differing")
else:
    raise AssertionError("watershed 应当显式拒绝")

print("滤波 + 阈值 + 检测的组合（复合小波 → NMS，v1.3 默认链）")
cwf = tf.ui_compound_wavelet()
filtered = cwf.filter_image(image)
exports = cwf.export_variables()
det = NonMaxSuppressionDetector(1, "std(Wave.F1)")
pts = det.detect_molecule_candidates(filtered, {"Wave": exports})
check("the default chain finds both peaks through the wavelet filter",
      {tuple(p[:2].astype(int)) for p in pts} == {(10, 12), (18, 25)},
      str(pts))
check("the formula used the exported F1 plane",
      abs(det.threshold_value - exports["F1"].std()) < 1e-12)

# ---- SAFI per-tile threshold extension (seg_sz → threshold map) ----------

_plane = np.concatenate([np.random.default_rng(3).normal(0, 10, (60, 50)),
                         np.random.default_rng(4).normal(0, 20, (60, 50))],
                        axis=1)
_tmap = ThresholdFormula("std(Wave.F1)").evaluate_tiled({"Wave": {"F1": _plane}}, (10, 50))
check("evaluate_tiled 出阈值图且逐块取值",
      _tmap.shape == _plane.shape
      and 8 < _tmap[:, :50].mean() < 12
      and 18 < _tmap[:, 50:].mean() < 22)

_F = np.random.default_rng(1).normal(0, 1, (60, 120))
_F[2:58:4, 1:6] += 500.0                      # structured edge-artifact band
_F[30, 90] += 2000.0                          # one true peak
_planes = {"Wave": {"F": _F, "F1": _F.copy()}}
_g = LocalMaximaDetector(threshold="6*std(Wave.F1)")
_cg = _g.detect_molecule_candidates(_F, _planes)
_s = LocalMaximaDetector(threshold="6*std(Wave.F1)",
                                   seg_sz=(10, 30))
_cs = _s.detect_molecule_candidates(_F, _planes)
check("全局阈值放行边带伪影、分块阈值压制",
      int((_cg[:, 1] < 8).sum()) > 0
      and int((_cs[:, 1] < 8).sum()) < int((_cg[:, 1] < 8).sum())
      and (np.abs(_cs[:, 1] - 90) < 3).sum() == 1
      and (np.abs(_cg[:, 1] - 90) < 3).sum() == 1)
check("阈值图作为 threshold_value 暴露",
      isinstance(_s.threshold_value, np.ndarray)
      and _s.threshold_value.shape == _F.shape)

print(f"\nall {count} thunderstorm detector checks passed")

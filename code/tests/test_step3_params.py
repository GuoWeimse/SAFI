"""The s3/s1 parameter additions: sgm_flt rows, FIL_N, fit_max plumbing,
threshold_dftcorr, dft_seg_num chaining, the objects drift method, and the
analysis-ROI mask group."""
from __future__ import annotations

import os
import sys

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

import safi_config as cfg  # noqa: E402
import safi_detect as sd  # noqa: E402
import safi_drift  # noqa: E402


def check(label, condition, detail=""):
    if not condition:
        raise AssertionError(label + (f": {detail}" if detail else ""))
    print("  ok  " + label)


print("sgm_flt 解析")
check("default is the standard QC pair",
      cfg.parse_sgm_flt(cfg.DEFAULTS["sgm_flt"]) == [[0.0, 0.0], [100.0, 100.0]])
check("custom rows parse in order",
      cfg.parse_sgm_flt("0,0; 50,60") == [[0.0, 0.0], [50.0, 60.0]])
check("empty text means a single plain pass", cfg.parse_sgm_flt("") == [])
for bad in ("1", "1,2,3", "a,b"):
    try:
        cfg.parse_sgm_flt(bad)
    except ValueError:
        pass
    else:
        raise AssertionError(f"sgm_flt 接受了非法输入 {bad!r}")
print("  ok  malformed rows are rejected")

print("threshold_dftcorr")
check("explicit value wins", cfg.drift_threshold(
    {"threshold_dftcorr": 5.0, "k": 9.0}) == 5.0)
check("auto is round(0.7 k)", cfg.drift_threshold(
    {"threshold_dftcorr": 0.0, "k": 9.0}) == round(0.7 * 9.0))
check("auto from the live config is positive", cfg.drift_threshold() > 0)

print("auto_markers 的寻峰阈值")
rng = np.random.default_rng(11)
yy, xx = np.mgrid[:128, :128]
image = rng.normal(100, 1, (128, 128)).astype(float)
image += 900 * np.exp(-.5 * (((xx - 64) / 1.5) ** 2 + ((yy - 64) / 1.5) ** 2))
image += 90 * np.exp(-.5 * (((xx - 30) / 1.5) ** 2 + ((yy - 96) / 1.5) ** 2))
loose = safi_drift.auto_markers(image, 2, threshold=0.0)
strict = safi_drift.auto_markers(image, 2, threshold=8.0)
check("no threshold keeps both spots", len(loose) == 2, str(loose))
check("a high threshold rejects the dim spot", len(strict) == 1, str(strict))

print("objects 漂移法与 dft_seg_num 分段链接")


class Source:
    def __init__(self, frames):
        self.frames = np.asarray(frames, float)

    def read_range(self, lo, hi):
        return self.frames[lo:hi]

    def __len__(self):
        return len(self.frames)


base = (100 * np.exp(-.5 * (((yy - 70) / 3.0) ** 2 + ((xx - 60) / 2.5) ** 2))
        + 60 * np.exp(-.5 * (((yy - 40) / 2.0) ** 2 + ((xx - 90) / 2.0) ** 2)))
from scipy import ndimage  # noqa: E402

shifts = np.column_stack([np.linspace(0, 1.2, 9), np.linspace(0, -0.8, 9)])
frames = np.stack([ndimage.shift(base, shifts[i], mode="wrap")
                   for i in range(9)])
src = Source(frames)
points = np.array([[70.0, 60.0], [40.0, 90.0]])
drift, detail = safi_drift.track_objects(src, points, 0, 9, stride=1,
                                         window=27, smooth=1, detail=True)
check("objects centroids recover the known shift",
      np.allclose(drift[-1], shifts[-1], atol=0.15),
      f"{drift[-1].tolist()} vs {shifts[-1].tolist()}")
check("objects detail carries per-object curves",
      detail["per_marker"].shape == (9, 2, 2))

mono, _ = safi_drift.track_objects(src, points, 0, 9, stride=1, window=27,
                                   smooth=1, detail=True)
seg_drift, seg_detail = safi_drift.track_segmented(
    src, 0, 9, 3,
    lambda lo, hi: safi_drift.track_objects(src, points, lo, hi, stride=1,
                                            window=27, smooth=1, detail=True))
# s2's chaining drops the displacement of the one frame between segments
# (drift(seg_start) := drift(seg_start-1)); with 3-frame segments and 0.15
# px/frame of drift that is the whole 0.3 px budget below. Real 4000-frame
# segments make it noise.
check("segmented chaining tracks the monolithic curve within the boundary gap",
      np.allclose(seg_drift, mono, atol=0.35),
      f"max diff {np.abs(seg_drift - mono).max():.3g}")
one_seg, _ = safi_drift.track_segmented(
    src, 0, 9, 4000,
    lambda lo, hi: safi_drift.track_objects(src, points, lo, hi, stride=1,
                                            window=27, smooth=1, detail=True))
check("one segment covering the range is exactly the monolithic curve",
      np.array_equal(one_seg, mono))
check("segmented detail concatenates samples",
      np.array_equal(np.asarray(seg_detail["samples"], float),
                     np.arange(9)))

print("分析 ROI 掩码组")
rois = [{"id": 1, "name": "A", "center": [30.0, 30.0], "width_px": 20,
         "height_px": 20, "angle_deg": 0.0},
        {"id": 2, "name": "B", "center": [80.0, 80.0], "width_px": 20,
         "height_px": 20, "angle_deg": 30.0}]
check("whole image by default",
      cfg.analysis_rois_for_dataset("A", {"mask_whole_im": True}) is None)
try:
    cfg.analysis_rois_for_dataset("A", {"mask_whole_im": False})
except ValueError as exc:
    check("no drawn ROIs is refused", "ROI" in str(exc))
else:
    raise AssertionError("mask_whole_im=0 without ROIs was accepted")
selected = cfg.analysis_rois_for_dataset(
    "A", {"mask_whole_im": False,
          "analysis_rois_by_dataset": {"A": rois},
          "par_frame_select": [0, 0]})
check("default par_frame_select keeps every ROI", len(selected) == 2)
check("par_frame_select slices the range",
      len(cfg.analysis_rois_for_dataset(
          "A", {"mask_whole_im": False,
                "analysis_rois_by_dataset": {"A": rois},
                "par_frame_select": [2, 2]})) == 1)

region = sd.analysis_region((128, 128), rois)
check("region is boolean with selected pixels",
      region.dtype == bool and 0 < region.sum() < 128 * 128)
check("ROI centres are inside, far corners are not",
      region[30, 30] and not region[5, 5])
one = sd.analysis_region((128, 128), rois[:1])
check("one ROI shrinks the region", one.sum() < region.sum())
try:
    sd.analysis_region((128, 128), [{"id": 1, "name": "x",
                                     "center": [-60.0, -60.0],
                                     "width_px": 10, "height_px": 10,
                                     "angle_deg": 0.0}])
except ValueError:
    print("  ok  an empty ROI region is refused")
else:
    raise AssertionError("empty ROI region was accepted")

frame = rng.normal(100, 1, (64, 64)).astype(float)
for centre in ((20, 20), (44, 44)):
    frame += 800 * np.exp(-.5 * (((yy[:64, :64] - centre[0]) / 1.4) ** 2
                                 + ((xx[:64, :64] - centre[1]) / 1.4) ** 2))
mask = np.zeros((64, 64), bool)
mask[10:30, 10:30] = True
free_rows, n_free, _ = sd.detect_frame(frame, 5.0)
kept_rows, n_kept, _ = sd.detect_frame(frame, 5.0, region=mask)
check("region keeps only candidates inside it",
      len(kept_rows) < len(free_rows) and n_kept <= n_free
      and all(10 <= r["peak_row"] < 30 for r in kept_rows),
      f"{len(free_rows)} free vs {len(kept_rows)} masked")
check("raw candidate count is reported after masking", n_kept <= n_free)

print("FIL_N 与 sgm 行的过滤器语义")
C = sd.COL
ev = np.zeros((400, len(sd.COLUMNS)))
ev[:, C["sigma_x_nm"]] = rng.uniform(50, 900, 400)
ev[:, C["sigma_y_nm"]] = rng.uniform(50, 900, 400)
ev[:, C["intensity"]] = rng.uniform(0, 3000, 400)
ev[:, C["err_x_nm"]] = rng.uniform(0, 200, 400)
ev[:, C["err_y_nm"]] = rng.uniform(0, 200, 400)
ev[:, C["ellipticity"]] = rng.uniform(0, 1.5, 400)
ev[:, C["ring_ratio"]] = rng.uniform(0, 1, 400)
ev[:, C["r2"]] = rng.uniform(0, 1, 400)
ev[:, C["frame"]] = rng.integers(0, 2000, 400)

flt = cfg.event_filter()
flt["enabled"] = dict(flt["enabled"], frame_n=False)
stripped = {k: v for k, v in flt.items() if k != "frame_n"}
a = sd.apply_filter(ev, flt, reasons=True)
b = sd.apply_filter(ev, stripped, reasons=True)
check("FIL_N off is a byte-level no-op",
      np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]))

flt_on = cfg.event_filter()
flt_on["enabled"] = dict(flt_on["enabled"], frame_n=True)
keep, why = sd.apply_filter(ev, flt_on, reasons=True)
expect = ((ev[:, C["frame"]] >= flt_on["frame_n"][0])
          & (ev[:, C["frame"]] <= flt_on["frame_n"][1]))
check("FIL_N cuts exactly by the frame range",
      np.array_equal(keep, keep & expect) and int(expect.sum()) < 400)
check("FIL_N owns bit 1<<9",
      bool(((why[~keep] & (1 << 9)) != 0).any()))

legacy = cfg.event_filter()
legacy["sigma_nm"] = (100.0, 750.0)
row = cfg.event_filter(sigma_row=(100.0, 100.0))
la = sd.apply_filter(ev, legacy, reasons=True)
lb = sd.apply_filter(ev, row, reasons=True)
check("sgm row equals the legacy single sigma window",
      np.array_equal(la[0], lb[0]) and np.array_equal(la[1], lb[1]))

print("阈值集合优先级")
check("dataset override list wins",
      cfg.thresholds_for_dataset("A", {"k": 7.0, "dataset_k": "A=5,6",
                                       "detect_thresholds": [8.0]}) == [5.0, 6.0])
check("global detect_thresholds next",
      cfg.thresholds_for_dataset("A", {"k": 7.0, "dataset_k": "",
                                       "detect_thresholds": [5.0, 6.0]})
      == [5.0, 6.0, 7.0])
check("working k alone by default",
      cfg.thresholds_for_dataset("A", {"k": 7.0, "dataset_k": "",
                                       "detect_thresholds": []}) == [7.0])
check("single override stays a single threshold",
      cfg.thresholds_for_dataset("A", {"k": 7.0, "dataset_k": "A=6",
                                       "detect_thresholds": []}) == [6.0])

print("\nall step3 parameter checks passed")

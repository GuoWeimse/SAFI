"""P2 pipeline: end-to-end analysis with ImageJ defaults + dual-format export."""
from __future__ import annotations

import os
import sys
import tempfile

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

from safi_thunderstorm import bridge, defaults, pipeline  # noqa: E402

count = 0


def check(label, condition, detail=""):
    global count
    count += 1
    if not condition:
        raise AssertionError(label + (f": {detail}" if detail else ""))
    print("  ok  " + label)


PIXEL_NM = defaults.CAMERA["pixel_size_nm"]

# one synthetic frame with two well-separated gaussian peaks
rng = np.random.default_rng(42)
size = 64
yy, xx = np.mgrid[:size, :size]
frame = rng.normal(414 + 3.6 * 100, 3.6 * 5, (size, size))  # camera-like noise
frame += (5000 * np.exp(-.5 * (((yy - 20) / 1.4) ** 2
                               + ((xx - 18) / 1.4) ** 2)))
frame += (4000 * np.exp(-.5 * (((yy - 42) / 1.4) ** 2
                               + ((xx - 45) / 1.4) ** 2)))

print("ImageJ 默认参数验证")
check("compound wavelet default order=3 scale=2",
      defaults.FILTERS["compound_wavelet"]["order"] == 3
      and defaults.FILTERS["compound_wavelet"]["scale"] == 2.0)
check("local maximum default connectivity=8 threshold=std(Wave.F1)",
      defaults.DETECTORS["local_maximum"]["connectivity"] == 8
      and defaults.DETECTORS["local_maximum"]["threshold"] == "std(Wave.F1)")
check("integrated gaussian default sigma=1.6 radius=3 WLSQ",
      defaults.ESTIMATORS["integrated_symmetric_gaussian"]["sigma"] == 1.6
      and defaults.ESTIMATORS["integrated_symmetric_gaussian"]
      ["fitting_radius"] == 3)
check("camera default offset=414 photons2ADU=3.6 pixelSize=80",
      defaults.CAMERA["offset"] == 414.0
      and defaults.CAMERA["photons_2_adu"] == 3.6
      and defaults.CAMERA["pixel_size_nm"] == 80.0)
check("crowded field default off, nmax=5, p=1e-6",
      not defaults.CROWDED_FIELD["enabled"]
      and defaults.CROWDED_FIELD["max_molecules"] == 5
      and defaults.CROWDED_FIELD["p_value"] == 1e-6)

print("端到端管线（ImageJ 默认配置）")
molecules = pipeline.run_analysis(frame, frame_index=0)
check("pipeline returns molecules", len(molecules) >= 1,
      f"got {len(molecules)}")
check("both peaks detected and fitted",
      len(molecules) >= 2,
      f"{len(molecules)} molecules: " + str([(round(m['x']), round(m['y'])) for m in molecules]))
if len(molecules) >= 2:
    positions = sorted((m["x"] for m in molecules))
    check("peak positions near the truth",
          abs(positions[0] - 18) < 4 and abs(positions[-1] - 45) < 4,
          str(positions))

print("双格式导出：同一组分子 → TS CSV + MATLAB 22 列")
with tempfile.TemporaryDirectory() as tmp:
    # TS CSV format
    csv_path = os.path.join(tmp, "ts_results.csv")
    bridge.export_csv(csv_path, molecules, pixel_nm=PIXEL_NM)
    loaded = bridge.import_csv(csv_path, pixel_nm=PIXEL_NM)
    check("TS CSV round-trip preserves positions",
          len(loaded) == len(molecules)
          and abs(loaded[0]["x"] - molecules[0]["x"]) < 0.01)

    # MATLAB 22-column format
    events = bridge.molecules_to_events(molecules, pixel_nm=PIXEL_NM)
    mat22 = bridge.events_to_matlab_22(events, start=0, pixel_nm=PIXEL_NM)
    check("MATLAB 22-col from same molecules",
          mat22.shape == (len(molecules), 22))
    check("MATLAB x_px is one-based",
          mat22[0, 0] == molecules[0]["x"] + 1)

    # both formats coexist from the same source data
    # TS CSV is zero-based nm; MATLAB x_nm is one-based (col+1)*pixel_nm.
# The one-pixel offset (= PIXEL_NM) is the documented convention difference.
check("TS CSV x[nm] and MATLAB x_nm differ by exactly one pixel",
          abs(loaded[0]["x"] * PIXEL_NM + PIXEL_NM - mat22[0, 2]) < 1.0,
          f"TS {loaded[0]['x']*PIXEL_NM:.1f} MAT {mat22[0,2]:.1f}"
          f" (diff should be ~{PIXEL_NM})")

print("参数覆盖（模拟用户 ImageJ 保存的配置）")
molecules_dog = pipeline.run_analysis(
    frame, filter_name="difference_of_gaussians",
    filter_params={"sigma_g1": 1.0, "sigma_g2": 1.6})
check("DoG filter variant also works",
      len(molecules_dog) >= 1, f"got {len(molecules_dog)}")

molecules_nms = pipeline.run_analysis(
    frame, detector_name="non_max_suppression",
    detector_params={"radius": 2})
check("NMS detector variant also works",
      len(molecules_nms) >= 1)

molecules_lsq = pipeline.run_analysis(
    frame, estimator_name="symmetric_gaussian",
    estimator_params={"method": "Least squares"})
check("LSQ (unweighted) variant also works",
      len(molecules_lsq) >= 1)

molecules_mle = pipeline.run_analysis(
    frame, estimator_name="integrated_symmetric_gaussian",
    estimator_params={"method": "Maximum likelihood"})
check("MLE variant also works",
      len(molecules_mle) >= 1)

print("帧循环（模拟多帧分析）")
frame2 = np.roll(frame, (5, 3), axis=(0, 1))
all_molecules = []
for idx, img in enumerate((frame, frame2)):
    all_molecules.extend(
        pipeline.run_analysis(img, frame_index=idx))
check("multi-frame analysis accumulates molecules",
      all(m["frame"] in (0, 1) for m in all_molecules))
frames_seen = {int(m["frame"]) for m in all_molecules}
check("both frames produced molecules", frames_seen == {0, 1})


# ---- threshold rewrite must not need a filtered frame -------------------
# safi_run's chunk prelude rewrites "std(Wave.F1)" for a non-wavelet filter
# BEFORE the first filter_image call; export_variables() reads attributes
# that only exist afterwards, so selecting the Gaussian filter crashed the
# whole 2a worker (AttributeError: no attribute 'input').
from safi_thunderstorm import filters as tf_filters
from safi_thunderstorm import pipeline as tf_pipeline

_expected_names = {
    "gaussian": ("I", "F"),
    "difference_of_gaussians": ("I", "F", "G1", "G2"),
    "compound_wavelet": ("I", "F", "F1", "F2"),
    "difference_of_box": ("I", "F", "B1", "B2"),
    "median": ("I", "F"),
    "empty": ("I", "F"),
}
for _name, _expect in _expected_names.items():
    _built = tf_pipeline.build_filter(config={"ts_filter": _name})
    check(f"exported_names({_name}) is static and matches its planes",
          tf_filters.exported_names(_built) == _expect)

_gf = tf_pipeline.build_filter(config={"ts_filter": "gaussian"})
_names = tf_pipeline.filter_variable_names(_gf)      # crashed here before
_th = "std(Wave.F1)"
_var = tf_pipeline._filter_var_name(_gf)
if "Wave." in _th and _var != "Wave":
    _th = _th.replace("Wave.", _var + ".")
    if "F1" in _th and "F1" not in _names and "F" in _names:
        _th = _th.replace(".F1", ".F")
check("gaussian + default threshold rewrites to std(Gauss.F)",
      _th == "std(Gauss.F)")

_gmols = tf_pipeline.run_analysis(
    frame, config={"ts_filter": "gaussian", "ts_threshold": "std(Wave.F1)"})
check("gaussian filter end-to-end produces events", len(_gmols) >= 1)

print(f"\nall {count} pipeline checks passed")

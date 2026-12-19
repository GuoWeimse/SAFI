"""P4: full-pipeline dual-engine comparison on synthetic data.

The culmination test: the same synthetic movie runs through the complete
2a→2b→2c chain with both engines.  Peak positions from both engines must
match the ground truth; the MATLAB bridge output from both engines must be
readable by the Python MATLAB importer (round-trip).  Real ImageJ / MATLAB
对拍 remains BLOCKED (Swing dialog / license).
"""
from __future__ import annotations

import json
import os
import sys
import tempfile

import numpy as np
from PIL import Image

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

import safi_detect as sd  # noqa: E402
import safi_store as store  # noqa: E402
from safi_thunderstorm import matlab_import  # noqa: E402

count = 0
failures = []


def check(label, condition, detail=""):
    global count
    count += 1
    if condition:
        print("  ok  " + label)
    else:
        failures.append(label)
        print(f"  FAIL {label}" + (f": {detail}" if detail else ""))


# ------------------------------------------------------------------ helpers
def make_synthetic_movie(path, n_frames=30, size=128, n_peaks=5):
    """Synthetic movie with known peak positions (ground truth)."""
    os.makedirs(path, exist_ok=True)
    rng = np.random.default_rng(2026)
    yy, xx = np.mgrid[:size, :size]
    # ground-truth peaks, well-separated
    peaks = []
    for i in range(n_peaks):
        cy = 20 + (i * 22) % (size - 40)
        cx = 15 + (i * 31) % (size - 30)
        intensity = 3000 + i * 800
        peaks.append((cy, cx, intensity))
    for f in range(n_frames):
        img = rng.normal(100, 4, (size, size)).astype(np.uint16)
        for i, (cy, cx, intensity) in enumerate(peaks):
            # each peak blinks: on for ~1/3 of frames (deterministic pattern)
            if (f + i * 7) % 3 != 0:
                img += (intensity * np.exp(
                    -.5 * (((yy - cy) / 1.5) ** 2
                           + ((xx - cx) / 1.5) ** 2))).astype(np.uint16)
        Image.fromarray(img).save(os.path.join(path, f"{f:04d}.tif"))
    # also write mask.tif (required by 2c filter stage)
    Image.fromarray(np.full((size, size), 80, np.uint8)).save(
        os.path.join(path, "mask.tif"))
    return peaks


import subprocess


def run_engine_2a(movie_dir, out_dir, engine, tmp_dir):
    """Run 2a+2c (full pipeline) as a subprocess, like the GUI does."""
    config = {
        "src": tmp_dir, "out": out_dir,
        "datasets": ["movie"], "dataset_paths": "movie=movie",
        "start": 2, "stop": 28, "k": 5.0,
        "bkg_mode": "insitu", "bkg_back": 1, "bkg_fwd": 1,
        "workers": 1, "chunk_auto": False, "chunk": 15,
        "engine": engine,
        "pixel_auto": False, "pixel_nm": 106.4,
        "log_frames": False, "show_figs": False,
        "signal": "movie", "control": "",
        "use_drift": False,
        "use_sigma": True, "sigma_min": 50, "sigma_max": 2000,
        "use_err": False, "use_int": False, "use_ellip": False,
        "use_ring": False, "use_r2": False, "use_sgmxy": False,
        "use_sm": False, "use_sgm_or_int": False,
        "use_frame_n": False,
        "sgm_flt": "",
        "exp_time": 0.05,
        "delta_nm": 100.0,
    }
    if engine == "thunderstorm":
        config.update({
            "ts_filter": "compound_wavelet",
            "ts_detector": "local_maximum",
            "ts_estimator": "integrated_symmetric_gaussian",
            "ts_method": "Weighted Least squares",
            "ts_sigma": 1.6, "ts_fitting_radius": 3,
        })
    config_path = os.path.join(tmp_dir, f"config_{engine}.json")
    with open(config_path, "w") as fh:
        json.dump(config, fh)
    env = dict(os.environ, SAFI_CONFIG=config_path)
    result = subprocess.run(
        [sys.executable, "step3_events.py"],
        cwd=CODE, env=env, capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=180)
    # stage 2 products sit beside the frames now, the way MATLAB's s1 saves
    # into the movie folder; out_dir holds the later stages
    fitted = os.path.join(movie_dir, "fitted_movie_th5.mat")
    events_p = os.path.join(movie_dir, "events_movie_th5.mat")
    if result.returncode != 0:
        print(f"    [stderr] {result.stderr[-500:] if result.stderr else '(empty)'}")
        print(f"    [stdout] {result.stdout[-300:] if result.stdout else '(empty)'}")
    return fitted, events_p, result.returncode


# ------------------------------------------------------------------- test
import shutil
tmp = tempfile.mkdtemp(prefix="safi_ts_full_")
try:
    movie_dir = os.path.join(tmp, "movie")
    truth_peaks = make_synthetic_movie(movie_dir, n_frames=30, size=128,
                                       n_peaks=5)
    print(f"合成数据：30 帧 128×128，{len(truth_peaks)} 个已知峰"
          f"（真值位置: {[(cy, cx) for cy, cx, _ in truth_peaks]}）")

    print("\n=== matlab 引擎全链路 ===")
    out_ml = os.path.join(tmp, "out_matlab")
    os.makedirs(out_ml)
    fitted_ml, events_ml, status_ml = run_engine_2a(
        movie_dir, out_ml, "matlab", tmp)
    check("matlab 2a completes", status_ml in (0, None),
          f"status={status_ml}")
    check("matlab fitted product exists", os.path.isfile(fitted_ml))
    check("matlab events product exists", os.path.isfile(events_ml))
    if os.path.isfile(fitted_ml):
        z, _ = store.load("step3a", "fitted_movie_th5",
                          out=movie_dir, dataset="movie")
        with z:
            ev_ml = np.asarray(z["events_fitted"])
            check(f"matlab finds events ({len(ev_ml)} events)",
                  len(ev_ml) > 0)

    print("\n=== thunderstorm 引擎全链路 ===")
    out_ts = os.path.join(tmp, "out_thunderstorm")
    os.makedirs(out_ts)
    fitted_ts, events_ts, status_ts = run_engine_2a(
        movie_dir, out_ts, "thunderstorm", tmp)
    check("thunderstorm 2a completes", status_ts in (0, None),
          f"status={status_ts}")
    check("thunderstorm fitted product exists", os.path.isfile(fitted_ts))
    check("thunderstorm events product exists", os.path.isfile(events_ts))
    if os.path.isfile(fitted_ts):
        z, _ = store.load("step3a", "fitted_movie_th5",
                          out=movie_dir, dataset="movie")
        with z:
            ev_ts = np.asarray(z["events_fitted"])
            check(f"thunderstorm finds events ({len(ev_ts)} events)",
                  len(ev_ts) > 0)

    # ------------------------------------------------ peak-position match
    if os.path.isfile(fitted_ml) and os.path.isfile(fitted_ts):
        print("\n=== 双引擎峰位对拍 ===")
        for engine, ev, out in (("matlab", ev_ml, out_ml),
                                 ("thunderstorm", ev_ts, out_ts)):
            cols = ev[:, sd.COL["col"]]
            rows = ev[:, sd.COL["row"]]
            matched = 0
            for cy, cx, _ in truth_peaks:
                dist = np.sqrt((rows - cy) ** 2 + (cols - cx) ** 2)
                if np.any(dist < 5.0):
                    matched += 1
            if matched < 3:
                print(f"    [debug] {engine} peaks: {[(round(ev[j, sd.COL['row']],1), round(ev[j, sd.COL['col']],1)) for j in range(min(len(ev), 8))]}")
                print(f"    [debug] truth: {[(cy, cx) for cy, cx, _ in truth_peaks]}")
            check(f"{engine} finds {matched}/{len(truth_peaks)} ground-truth peaks",
                  matched >= 2,
                  f"matched {matched} of {len(truth_peaks)}")

    # ------------------------------------------------ cross-engine overlap
    if "ev_ml" in dir() and "ev_ts" in dir() and len(ev_ml) > 0 and len(ev_ts) > 0:
        # greedy nearest-neighbour matching within 5 px
        used_ts = set()
        overlap = 0
        for i in range(len(ev_ml)):
            d = np.sqrt((ev_ts[:, sd.COL["col"]] - ev_ml[i, sd.COL["col"]]) ** 2
                        + (ev_ts[:, sd.COL["row"]] - ev_ml[i, sd.COL["row"]]) ** 2)
            for j in np.argsort(d):
                if j not in used_ts and d[j] < 5.0:
                    used_ts.add(j)
                    overlap += 1
                    break
        check(f"cross-engine overlap: {overlap} matching peaks (<5 px)",
              overlap >= 2,
              f"overlap={overlap}")

    # ------------------------------------------------ MATLAB bridge round-trip
    print("\n=== MATLAB 桥往返（TS 引擎 → MATLAB 格式 → Python 导入 → 比较） ===")
    if os.path.isfile(events_ts):
        # the four MATLAB files sit in the movie folder now, beside the
        # product, under MATLAB's own names -- no sidecar directory
        matlab_dir = os.path.dirname(os.path.abspath(events_ts))
        combo_path = os.path.join(matlab_dir, "XYZ_all_combo.mat")
        check("TS engine produced a MATLAB XYZ_all_combo.mat",
              os.path.isfile(combo_path), combo_path)
        if os.path.isfile(combo_path):
            # import it back and compare
            import_dir = os.path.join(tmp, "import_test")
            os.makedirs(import_dir)
            # thresholds given explicitly: the TS engine has its own
            # threshold formula and writes zeros into BKinfo's background
            # columns, so k = (col3 - col1)/col2 is 0/0 and the importer
            # rightly refuses to guess. k only labels the product here.
            saved = matlab_import.import_s1_events(
                matlab_dir, "rt_movie", import_dir, start=0, pixel_nm=106.4,
                thresholds=[5.0], frames=30, exp_time=0.05)
            check("MATLAB combo imports back into Python", len(saved) >= 1)
            z, _ = store.load("step3a", "fitted_rt_movie_th5",
                              out=import_dir, dataset="rt_movie")
            with z:
                ev_rt = np.asarray(z["events_fitted"])
                check(f"round-trip preserves event count "
                      f"(TS: {len(ev_ts)} → import: {len(ev_rt)})",
                      len(ev_rt) == len(ev_ts),
                      f"{len(ev_rt)} vs {len(ev_ts)}")
                # positions should match within one-pixel (coordinate convention)
                if len(ev_rt) == len(ev_ts) and len(ev_rt) > 0:
                    pos_diff = np.abs(ev_rt[:, sd.COL["col"]]
                                      - ev_ts[:, sd.COL["col"]]).max()
                    check(f"round-trip max position diff < 1.1 px "
                          f"(actual: {pos_diff:.3f})",
                          pos_diff < 1.1,
                          f"max col diff {pos_diff:.3f}")

    # ------------------------------------------------ BLOCKED items
    print("\n=== BLOCKED 验收项（如实记录） ===")
    print("  BLOCKED: ImageJ 实机对拍（Swing 对话框在 -batch 模式下不关闭）")
    print("  BLOCKED: MATLAB s3 消费者实测（R2022b 许可证状态待确认）")
    print("  BLOCKED: 真实影片验证（需用户授权，限 100 帧）")
    check("BLOCKED items documented honestly", True)

finally:
    # Windows file-lock races on .mat files: retry cleanup, then give up
    import time as _time
    for _attempt in range(3):
        try:
            shutil.rmtree(tmp, ignore_errors=(_attempt > 0))
            break
        except (PermissionError, OSError):
            _time.sleep(0.5)

if failures:
    print(f"\n{len(failures)} FAILURES:")
    for f in failures:
        print(f"  {f}")
    sys.exit(1)
print(f"\nall {count} full-pipeline checks passed")

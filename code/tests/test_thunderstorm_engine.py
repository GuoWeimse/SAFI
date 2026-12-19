"""P3: engine branch wiring — run_multi dispatches to the TS pipeline.

The matlab engine is literally unchanged (same _worker, same jobs tuple,
same ProcessPoolExecutor path) — its regression is covered by the existing
test_multi_threshold / test_checkpoint / test_drift_step suites (all green).
Here we verify the TS engine: it runs in the main process (Windows spawn
cannot reliably re-import safi_thunderstorm in child processes), produces
the same output format, and gets its own checkpoint keys.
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

import safi_config as cfg  # noqa: E402
import safi_detect as sd  # noqa: E402
import safi_run  # noqa: E402

count = 0


def check(label, condition, detail=""):
    global count
    count += 1
    if not condition:
        raise AssertionError(label + (f": {detail}" if detail else ""))
    print("  ok  " + label)


def make_movie(path, n_frames=10, size=64):
    os.makedirs(path, exist_ok=True)
    rng = np.random.default_rng(42)
    yy, xx = np.mgrid[:size, :size]
    for f in range(n_frames):
        img = rng.normal(100, 5, (size, size)).astype(np.uint16)
        img += (5000 * np.exp(-.5 * (((yy - 20) / 1.4) ** 2
                                     + ((xx - 18) / 1.4) ** 2))).astype(np.uint16)
        img += (4000 * np.exp(-.5 * (((yy - 42) / 1.4) ** 2
                                     + ((xx - 45) / 1.4) ** 2))).astype(np.uint16)
        Image.fromarray(img).save(os.path.join(path, f"{f:04d}.tif"))
    return path


with tempfile.TemporaryDirectory() as tmp:
    movie = make_movie(os.path.join(tmp, "movie"))
    out_dir = os.path.join(tmp, "output")
    os.makedirs(out_dir)
    config = {
        "src": tmp, "out": out_dir,
        "datasets": ["movie"], "dataset_paths": "movie=movie",
        "start": 0, "stop": 10, "k": 7.0,
        "bkg_mode": "none",
        "workers": 1, "chunk_auto": False, "chunk": 10,
        "engine": "thunderstorm",
        "ts_filter": "compound_wavelet",
        "ts_detector": "local_maximum",
        "ts_estimator": "integrated_symmetric_gaussian",
        "ts_method": "Weighted Least squares",
        "ts_sigma": 1.6,
        "ts_fitting_radius": 3,
        "pixel_auto": False, "pixel_nm": 106.4,
        "log_frames": False, "show_figs": False,
    }
    config_path = os.path.join(tmp, "config.json")
    with open(config_path, "w") as fh:
        json.dump(config, fh)
    os.environ["SAFI_CONFIG"] = config_path
    cfg._loaded = None

    print("TS 引擎 via run_multi（主进程，无进程池）")
    result = safi_run.run_multi("movie", [7.0], 0, 10, quiet=True,
                                checkpoint_root=out_dir)
    events = result[7.0][0]
    info = result[7.0][1]
    check("TS engine produces events via run_multi", len(events) > 0,
          f"got {len(events)}")
    check("events have the safi_detect column count",
          events.shape[1] == len(sd.COLUMNS))
    check("info dict has all required keys",
          all(k in info for k in ("start", "stop", "frames",
                                  "raw_candidates", "bkstats", "seconds")))
    check("events found peaks near the truth",
          any(abs(events[j, sd.COL["col"]] - 18) < 5 for j in range(len(events)))
          and any(abs(events[j, sd.COL["col"]] - 45) < 5
                  for j in range(len(events))))

    print("checkpoint 键隔离")
    from safi_config import detection_fingerprint
    movie_id = {"kind": "tiff", "n_frames": 10, "shape": [64, 64]}
    config["engine"] = "matlab"
    with open(config_path, "w") as fh:
        json.dump(config, fh)
    cfg._loaded = None
    fp_ml = detection_fingerprint(movie_id)
    config["engine"] = "thunderstorm"
    with open(config_path, "w") as fh:
        json.dump(config, fh)
    cfg._loaded = None
    fp_ts = detection_fingerprint(movie_id)
    check("matlab and TS engines get different checkpoint keys",
          fp_ml != fp_ts)

    print("多阈值（同一 TS 检测结果，多个标签阈值）")
    config["engine"] = "thunderstorm"
    with open(config_path, "w") as fh:
        json.dump(config, fh)
    cfg._loaded = None
    result_multi = safi_run.run_multi("movie", [6.0, 7.0], 0, 10, quiet=True)
    check("multi-threshold TS returns both keys",
          6.0 in result_multi and 7.0 in result_multi)
    check("TS events identical across thresholds (same pipeline output)",
          np.array_equal(result_multi[6.0][0], result_multi[7.0][0]))

    print("step3a 产物生成（step3_events detect 阶段）")
    config["signal"] = "movie"
    config["control"] = ""
    config["bkg_mode"] = "none"
    config["use_drift"] = False
    with open(config_path, "w") as fh:
        json.dump(config, fh)
    cfg._loaded = None
    import shutil
    if os.path.isdir(out_dir):
        shutil.rmtree(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    import importlib
    import step3_events
    importlib.reload(step3_events)
    try:
        status = step3_events.main("detect")
        check("step3a detect with TS engine completes",
              status in (0, None), f"status={status}")
        # stage 2 products live beside the frames now, as MATLAB's do
        fitted = os.path.join(movie, "fitted_movie_th7.mat")
        check("TS engine 的 step3a 产物落在影片文件夹里",
              os.path.isfile(fitted),
              f"影片夹 {sorted(n for n in os.listdir(movie) if not n.endswith(chr(46) + chr(116) + chr(105) + chr(102)))}; "
              f"输出根 {sorted(os.listdir(out_dir))}")
        if os.path.isfile(fitted):
            import safi_store as store
            z, meta = store.load("step3a", "fitted_movie_th7",
                                 out=out_dir, dataset="movie")
            with z:
                loaded = np.asarray(z["events_fitted"])
                check("fitted product has events", len(loaded) > 0)
                check("fitted product records the engine",
                      "engine" in str(meta.get("config", {})))
    except Exception as exc:
        import traceback
        traceback.print_exc()
        check("step3a detect with TS engine completes", False, str(exc))

    print("按样品 TS 阈值公式（dataset_ts_threshold）")
    check("ts_threshold_for_dataset 解析覆盖与回退",
          cfg.ts_threshold_for_dataset(
              "movie", {"dataset_ts_threshold": "movie=5*std(Wave.F1)"})
          == "5*std(Wave.F1)"
          and cfg.ts_threshold_for_dataset("movie", {}) is None)
    config["dataset_ts_threshold"] = "movie=50*std(Wave.F1)"
    with open(config_path, "w") as fh:
        json.dump(config, fh)
    cfg._loaded = None
    _n_strict = safi_run.run_multi("movie", [7.0], 0, 10, quiet=True)
    config["dataset_ts_threshold"] = ""
    with open(config_path, "w") as fh:
        json.dump(config, fh)
    cfg._loaded = None
    _n_default = safi_run.run_multi("movie", [7.0], 0, 10, quiet=True)
    check("按样品公式确实改变 TS 检测结果",
          len(_n_strict[7.0][0]) < len(_n_default[7.0][0]),
          f"50σ={len(_n_strict[7.0][0])} vs 默认={len(_n_default[7.0][0])}")

    print("按样品小波阶/尺度（dataset_ts_wavelet_*）")
    _o, _s = cfg.ts_wavelet_for_dataset(
        "movie", {"dataset_ts_wavelet_order": "movie=5",
                  "dataset_ts_wavelet_scale": "movie=1"})
    check("ts_wavelet_for_dataset 解析", (_o, _s) == (5, 1.0))
    check("无覆盖时返回 None",
          cfg.ts_wavelet_for_dataset("movie", {}) == (None, None))
    # deterministic engine-level proof: the override must change the filter
    # output itself (this fixture's bright peaks survive any order/scale, so
    # fitted-event counts can come out equal and prove nothing)
    import safi_io as sio3
    from safi_thunderstorm import pipeline as tsp3
    _frame = sio3.open_source(movie).read_range(1, 2)[0].astype(float)
    _f_default = tsp3.build_filter(config={
        "ts_filter": "compound_wavelet", "ts_wavelet_order": 3,
        "ts_wavelet_scale": 2.0})
    _f_override = tsp3.build_filter(config={
        "ts_filter": "compound_wavelet", "ts_wavelet_order": 5,
        "ts_wavelet_scale": 1.0})
    check("按样品阶/尺度改变滤波输出本身",
          not np.allclose(_f_default.filter_image(_frame),
                          _f_override.filter_image(_frame)))



print(f"\nall {count} engine wiring checks passed")

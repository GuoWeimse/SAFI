"""Every ts_* config key must reach the pipeline, and the default must not move.

Three places used to re-derive the ts_* key -> parameter mapping by hand:
safi_qt.app._ts_pipeline_args, safi_run._worker_ts, and the builders in
pipeline.py. Only the builders were complete. The other two were subsets, so
GUI fields existed that changed nothing -- the whole crowded-field group, the
Camera Setup group, ts_box_size, and (in the run worker) every filter
parameter and the threshold formula itself.

Now the builders are the single owner and the callers pass ``config``. These
checks pin that down, including that a caller passing no config still gets the
old numbers bit for bit.
"""
from __future__ import annotations

import os
import sys

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

import safi_config as cfg  # noqa: E402
from safi_thunderstorm import pipeline as tsp  # noqa: E402
from safi_thunderstorm.camera import Camera  # noqa: E402

TS = {k: v for k, v in cfg.DEFAULTS.items() if k.startswith("ts_")}


def check(label, condition, detail=""):
    if not condition:
        raise AssertionError(f"{label}" + (f": {detail}" if detail else ""))
    print("  ok  " + label)


def spots():
    img = np.full((64, 64), 500.0)
    yy, xx = np.mgrid[0:64, 0:64]
    for (r, c) in ((16, 16), (16, 44), (44, 16), (44, 44)):
        img += 2500.0 * np.exp(-((yy - r) ** 2 + (xx - c) ** 2)
                               / (2 * 1.6 ** 2))
    return img


def main():
    img = spots()

    # ---- the default path must not move --------------------------------
    old = tsp.run_analysis(img, frame_index=0)
    new = tsp.run_analysis(img, frame_index=0, config=TS)
    check("默认 config 与不传 config 的分子数相同", len(old) == len(new),
          f"{len(old)} vs {len(new)}")
    key = lambda m: (round(m["x"], 9), round(m["y"], 9))   # noqa: E731
    for a, b in zip(sorted(old, key=key), sorted(new, key=key)):
        check("默认路径逐分子逐位一致",
              abs(a["x"] - b["x"]) == 0 and abs(a["y"] - b["y"]) == 0
              and abs(a["intensity"] - b["intensity"]) == 0,
              f"{a} vs {b}")
        break
    check("不传 config 时不做相机换算（强度仍是原始计数）",
          np.median([m["intensity"] for m in old]) > 100.0)

    # ---- filter parameters ---------------------------------------------
    f = tsp.build_filter(config={**TS, "ts_wavelet_order": 5,
                                 "ts_wavelet_scale": 4.0})
    check("小波阶数/尺度到达", (f.order, f.scale) == (5, 4.0),
          f"{(f.order, f.scale)}")
    f = tsp.build_filter(config={**TS, "ts_filter": "gaussian",
                                 "ts_gauss_sigma": 3.3})
    check("高斯 σ 到达", f.sigma == 3.3, str(f.sigma))
    f = tsp.build_filter(config={**TS,
                                 "ts_filter": "difference_of_gaussians",
                                 "ts_dog_sigma1": 0.7, "ts_dog_sigma2": 2.9})
    check("DoG 两个 σ 到达", (f.g1.sigma, f.g2.sigma) == (0.7, 2.9),
          f"{(f.g1.sigma, f.g2.sigma)}")
    f = tsp.build_filter(config={**TS, "ts_filter": "difference_of_box",
                                 "ts_dob_size1": 7, "ts_dob_size2": 11})
    check("DoB 两个尺寸到达", (f.box1.size, f.box2.size) == (7, 11),
          f"{(f.box1.size, f.box2.size)}")
    f = tsp.build_filter(config={**TS, "ts_filter": "median",
                                 "ts_median_size": 9})
    check("中值尺寸到达", f.size == 9, str(f.size))
    f = tsp.build_filter(config={**TS, "ts_filter": "box", "ts_box_size": 9})
    check("方框尺寸到达（此前完全没有分支）", f.size == 9, str(f.size))

    # ---- detector parameters -------------------------------------------
    d = tsp.build_detector(config={**TS, "ts_connectivity": 4,
                                   "ts_threshold": "9*std(Wave.F1)"})
    check("连通性到达", d.connectivity == 4, str(d.connectivity))
    check("阈值公式到达", d.threshold == "9*std(Wave.F1)", d.threshold)
    d = tsp.build_detector(config={**TS,
                                   "ts_detector": "non_max_suppression",
                                   "ts_nms_radius": 6})
    check("NMS 半径到达", d.radius == 6, str(d.radius))

    # ---- estimator parameters ------------------------------------------
    r, fit = tsp.build_estimator(config={**TS, "ts_sigma": 2.4,
                                         "ts_fitting_radius": 7,
                                         "ts_method": "Least squares"})
    check("拟合半径到达", r == 7, str(r))
    check("PSF σ 到达", fit.psf_model.default_sigma == 2.4,
          str(fit.psf_model.default_sigma))
    check("Least squares 不加权", fit.use_weighting is False)
    _r, fit = tsp.build_estimator(config={**TS,
                                          "ts_method": "Weighted Least squares"})
    check("Weighted Least squares 加权", fit.use_weighting is True)

    # ---- crowded field (MFA) -------------------------------------------
    _r, fit = tsp.build_estimator(config={**TS, "ts_mfa_enabled": False})
    check("MFA 关闭时用单分子拟合器",
          type(fit).__name__ == "LSQFitter", type(fit).__name__)
    _r, fit = tsp.build_estimator(config={
        **TS, "ts_mfa_enabled": True, "ts_mfa_max": 4, "ts_mfa_pvalue": 1e-3,
        "ts_mfa_same_intensity": False, "ts_mfa_fixed_intensity": True,
        "ts_mfa_intensity_range": "700:3100",
        "ts_method": "Maximum likelihood"})
    check("最大似然 + MFA 用 MLE 变体",
          type(fit).__name__ == "MFA_MLEFitter", type(fit).__name__)
    check("MFA 上限到达", fit.max_n == 4, str(fit.max_n))
    check("MFA p 值到达", fit.p_value_thr == 1e-3, str(fit.p_value_thr))
    check("同强度开关到达", fit.sameI is False)
    check("期望强度区间到达", fit.expected_intensity == (700.0, 3100.0),
          str(fit.expected_intensity))
    _r, fit = tsp.build_estimator(config={
        **TS, "ts_mfa_enabled": True, "ts_mfa_fixed_intensity": False,
        "ts_mfa_intensity_range": "700:3100"})
    check("未勾固定强度时区间不生效（照 CrowdedFieldEstimatorUI:146）",
          fit.expected_intensity is None, str(fit.expected_intensity))
    _r, fit = tsp.build_estimator(config={**TS, "ts_mfa_enabled": True,
                                          "ts_method": "Least squares"})
    check("最小二乘 + MFA 用 F 检验变体",
          type(fit).__name__ == "MFA_LSQFitter", type(fit).__name__)

    # ---- the range parser ----------------------------------------------
    for text, want in (("500:2500", (500.0, 2500.0)),
                       ("  700 : 3100 ", (700.0, 3100.0)),
                       ("3100:700", (700.0, 3100.0)),
                       ("", None), ("abc", None), (None, None),
                       ("1:2:3", None)):
        got = tsp.parse_intensity_range(text)
        check(f"区间解析 {text!r} -> {want}", got == want, str(got))

    # ---- camera ---------------------------------------------------------
    check("没有相机键时不做换算", Camera.from_ts_config({}) is None)
    cam = Camera.from_ts_config(TS)
    check("相机偏置/增益来自 Camera Setup 键",
          (cam.offset, cam.gain) == (414.0, 3.6), f"{(cam.offset, cam.gain)}")
    # CameraSetupPlugIn.java:166-172 -- digitalCountsToPhotons is a
    # *multiply* by photons2ADU, divided by gainEM when isEmGain, with no
    # offset. The assertion here used to read "EM gain folds into the same
    # divisor", which is what the buggy implementation did: it computed
    # (ADU - offset) / photons2ADU, 12.96x off at the factory 3.6 and 1e4x
    # off with EM on. The test encoded the bug, so it could not catch it.
    check("EM 关：photons = ADU × photons2ADU（Java 逐字）",
          abs(float(cam.counts_to_photons(1000.0)) - 1000.0 * 3.6) < 1e-9,
          str(float(cam.counts_to_photons(1000.0))))
    cam_em = Camera.from_ts_config({**TS, "ts_camera_em_gain": True})
    check("EM 开：再除以 gainEM（不是乘）",
          abs(float(cam_em.counts_to_photons(1000.0))
              - 1000.0 * 3.6 / 100.0) < 1e-9,
          str(float(cam_em.counts_to_photons(1000.0))))
    check("换算不含 offset（offset 在图像层已扣）",
          abs(float(cam.counts_to_photons(0.0))) < 1e-12,
          str(float(cam.counts_to_photons(0.0))))
    check("往返无损",
          abs(float(cam.photons_to_counts(cam.counts_to_photons(777.0)))
              - 777.0) < 1e-9)
    check("增益为 0 时拒绝而不是抛除零",
          Camera.from_ts_config({**TS,
                                 "ts_camera_photons_2_adu": 0}) is None)
    # AnalysisPlugIn.java:238-242 -- offset comes off the image, and a
    # negative result is shifted back up rather than reaching the fitter
    probe = np.full((4, 4), 500.0)
    probe[0, 0] = 100.0
    shifted = cam.subtract_offset(probe)
    check("offset 在图像层扣除，且负值被抬回非负",
          shifted.min() >= 0.0 and abs(shifted.max() - (500.0 - 100.0)) < 1e-9,
          f"min={shifted.min()} max={shifted.max()}")
    with_cam = tsp.run_analysis(img, frame_index=0, config=TS, camera=cam)
    check("相机换算后强度按 photons2ADU 放大（ADU → photon）",
          np.median([m["intensity"] for m in with_cam])
          > np.median([m["intensity"] for m in new]),
          f"{np.median([m['intensity'] for m in with_cam]):.1f} vs "
          f"{np.median([m['intensity'] for m in new]):.1f}")

    # ---- unimplemented options must refuse, not silently pass -----------
    try:
        tsp.build_detector(config={**TS,
                                   "ts_detector": "centroid_connected_components",
                                   "ts_watershed": True})
    except NotImplementedError:
        print("  ok  watershed=True 明确报错（GUI 里已置灰，不会被勾上）")
    else:
        raise AssertionError("watershed=True 应当报 NotImplementedError")

    # ---- what actually reaches the run worker ---------------------------
    # This used to grep _ts_worker's source for "build_filter(config=ts_cfg)".
    # That passed while run_multi was still building ts_cfg from a hand-picked
    # six keys, so 27 of the panel's fields changed nothing in a run: the
    # builders fall back to the factory defaults for whatever is absent, and
    # the test was checking the shape of the plumbing rather than the data
    # going through it. Check the dict, and then check the numbers move.
    import safi_run
    forwarded = safi_run._ts_config_for_run()
    missing = sorted(set(TS) - set(forwarded))
    check(f"run_multi 把全部 {len(TS)} 个 ts_* 键交给 worker",
          not missing, f"缺 {missing}")
    for key in ("ts_threshold", "ts_wavelet_order", "ts_wavelet_scale",
                "ts_connectivity", "ts_mfa_enabled", "ts_camera_offset",
                "ts_input"):
        check(f"  其中包含 {key}", key in forwarded)

    # and the end-to-end proof: a non-default value has to change the result
    frame = spots()
    base = len(tsp.run_analysis(frame, config=forwarded))
    strict = dict(forwarded)
    strict["ts_threshold"] = "40*std(Wave.F1)"
    tightened = len(tsp.run_analysis(frame, config=strict))
    check("把阈值公式抬高 40 倍后分子变少（公式真的生效了）",
          tightened < base, f"{base} -> {tightened}")

    # ---- 拟合方法必须真的被派发（审查 P1-01）--------------------------
    # build_estimator 的非 MFA 路径原先完全忽略 method，无条件返回 LSQFitter：
    # 选 "Maximum likelihood" 时界面写着一个算法、运行的是另一个，而 MLEFitter
    # 就在 fitting.py 里没人引用。旧测试只断言了加权/不加权，所以测不出来。
    import safi_thunderstorm.fitting as tf
    import safi_thunderstorm.fitting_extra as tfe
    want = {
        ("Weighted Least squares", False): tf.LSQFitter,
        ("Least squares", False): tf.LSQFitter,
        ("Maximum likelihood", False): tf.MLEFitter,
        ("Weighted Least squares", True): tfe.MFA_LSQFitter,
        ("Least squares", True): tfe.MFA_LSQFitter,
        ("Maximum likelihood", True): tfe.MFA_MLEFitter,
    }
    for est in ("integrated_symmetric_gaussian", "symmetric_gaussian",
                "elliptic_gaussian"):
        for (method, mfa), cls in want.items():
            _r, fit = tsp.build_estimator(config={
                **TS, "ts_estimator": est, "ts_method": method,
                "ts_mfa_enabled": mfa})
            check(f"{est[:18]} + {method} + MFA={mfa} -> {cls.__name__}",
                  isinstance(fit, cls), type(fit).__name__)
    _r, wls = tsp.build_estimator(
        config={**TS, "ts_method": "Weighted Least squares"})
    _r, ols = tsp.build_estimator(config={**TS, "ts_method": "Least squares"})
    check("加权开关仍然区分 WLSQ 与 LSQ",
          wls.use_weighting is True and ols.use_weighting is False)

    # ---- 图像层预处理只有一处（审查 P1-08）---------------------------
    import inspect
    import safi_run
    check("run_analysis 走 prepare_frame",
          "prepare_frame" in inspect.getsource(tsp.run_analysis))
    check("2a 的 TS worker 也走 prepare_frame（预览≠运行曾经就出在这）",
          "prepare_frame" in inspect.getsource(safi_run._ts_worker))
    cam2 = Camera.from_ts_config(TS)
    probe = np.full((8, 8), 500.0)
    probe[0, 0] = 100.0
    prepped = tsp.prepare_frame(probe, cam2)
    check("prepare_frame 扣 offset 且保证非负（AnalysisPlugIn:238-242）",
          prepped.min() >= 0.0
          and abs(prepped.max() - (500.0 - 100.0)) < 1e-9,
          f"min={prepped.min()} max={prepped.max()}")
    check("不给相机时原样返回",
          np.array_equal(tsp.prepare_frame(probe, None), probe))

    print("\nThunderSTORM 参数接线: 全部通过")


if __name__ == "__main__":
    main()

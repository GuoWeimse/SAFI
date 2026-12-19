"""两套表示各按自己的定义算，坐标原点用合成点标定而不是硬加 0.5。

审查第 5 条。这里验的是**定义**，不是格式：格式对齐不代表数值可以互换，所以
每个量都拿一个能独立算出真值的合成点去核。
"""
from __future__ import annotations

import os
import sys

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

import safi_fit as sf  # noqa: E402
from safi_thunderstorm import fitting as tf  # noqa: E402
from safi_thunderstorm import pipeline as tsp  # noqa: E402
from safi_thunderstorm import psf as tp  # noqa: E402
from safi_thunderstorm import representation as rep  # noqa: E402

count = 0


def check(label, condition, detail=""):
    global count
    count += 1
    if not condition:
        raise AssertionError(label + (f": {detail}" if detail else ""))
    print("  ok  " + label)


SIGMA, AMP, OFFSET, PIXEL_NM = 1.6, 500.0, 100.0, 106.4
TRUTHS = (10.0, 10.25, 10.5, 10.75, 11.0, 11.5)


def _fit_ts(x_true, keep_window=True, method="Least squares"):
    img = rep.synthetic_spot((24, 24), x_true, 12.0, SIGMA, AMP, OFFSET)
    radius, fitter = tsp.build_estimator(
        "symmetric_gaussian", keep_window=keep_window,
        config={"ts_method": method, "ts_mfa_enabled": "0",
                "ts_sigma": SIGMA, "ts_fitting_radius": 4})
    peak = (12.0, float(round(x_true)), img[12, int(round(x_true))])
    mols = tsp._fit_candidates(fitter, radius, img, [peak], 0,
                               default_sigma=SIGMA)
    return mols[0] if mols else None


def test_origin_is_calibrated_not_assumed():
    """+0.5 不能统一硬加：先用已知位置的合成点回归出斜率和截距。"""
    got = [_fit_ts(t)["x"] for t in TRUTHS]
    cal = rep.calibrate_origin(got, TRUTHS)
    # 斜率必须是 1：否则"报出值"不是"真值"的平移，任何常数偏移都补不回来
    check("TS 侧回归斜率为 1", abs(cal["slope"] - 1.0) < 1e-6,
          f"{cal['slope']:.9f}")
    check("TS 侧截距为 0（本移植报的是 python 约定）",
          abs(cal["offset_px"]) < 1e-4, f"{cal['offset_px']:+.9f}")
    check("回归残差可忽略", cal["residual_px"] < 1e-6,
          f"{cal['residual_px']:.3e}")

    # MATLAB 版拟合器（iQ_autoGaussianSurfML 的转写）同一批点
    half = 4
    matlab_got = []
    for t in TRUTHS:
        img = rep.synthetic_spot((28, 28), t, 12.0, SIGMA, AMP, OFFSET)
        cr, cc = 12, int(round(t))
        win = img[cr - half:cr + half + 1, cc - half:cc + half + 1][None]
        params, _res, ok = sf.fit_batch_matlab(win, np.array([[cr, cc]]),
                                               2 * half + 1)
        matlab_got.append(params[0, sf.P_X0] if ok[0] else np.nan)
    cal_m = rep.calibrate_origin(matlab_got, TRUTHS)
    check("MATLAB 版拟合器回归斜率为 1", abs(cal_m["slope"] - 1.0) < 1e-6,
          f"{cal_m['slope']:.9f}")
    check("MATLAB 版拟合器截距为 0", abs(cal_m["offset_px"]) < 1e-4,
          f"{cal_m['offset_px']:+.9f}")

    # 标定结论进表，转换只走这张表
    check("标定记录与实测一致",
          rep.ORIGIN_CALIBRATION["python"]["offset_px"] == 0.0
          and rep.ORIGIN_CALIBRATION["ts"]["offset_px"] == 0.5
          and rep.ORIGIN_CALIBRATION["matlab"]["offset_px"] == 1.0)


def test_three_conventions_convert_consistently():
    """python / matlab / ts 三套约定互转后回到同一个物理位置。"""
    x = 10.4
    ts = rep.convert_origin(x, "python", "ts")
    ml = rep.convert_origin(x, "python", "matlab")
    check("python → ts 是 +0.5", abs(ts - 10.9) < 1e-12, str(ts))
    check("python → matlab 是 +1", abs(ml - 11.4) < 1e-12, str(ml))
    check("ts → matlab 是 +0.5",
          abs(rep.convert_origin(ts, "ts", "matlab") - ml) < 1e-12)
    for source, target in (("python", "ts"), ("python", "matlab"),
                           ("ts", "matlab")):
        there = rep.convert_origin(x, source, target)
        back = rep.convert_origin(there, target, source)
        check(f"{source} ↔ {target} 往返回到原值", abs(back - x) < 1e-12)
    try:
        rep.convert_origin(x, "python", "imagej")
    except ValueError:
        check("未知约定明确报错，而不是默默不转", True)
    else:
        check("未知约定明确报错，而不是默默不转", False)


def test_matlab_quantities_match_their_own_definitions():
    """amp / Int / std_b 各自对上 MATLAB 的定义，且彼此不相等。"""
    mol = _fit_ts(10.4)
    native = rep.matlab_native(mol, pixel_nm=PIXEL_NM)

    check("amp 等于已知真实峰值振幅 500",
          abs(native["amp_counts"] - AMP) < 0.5,
          f"{native['amp_counts']:.3f}")
    analytic = mol["intensity"]
    check("解析总强度等于 2*pi*sigma^2*A",
          abs(analytic - 2 * np.pi * SIGMA ** 2 * AMP) < 1.0,
          f"{analytic:.2f}")

    # Int 是窗口内求和：拿模型自己在窗口上求一遍和作为独立真值
    window = mol["_window"]
    expected = float(np.sum(np.asarray(window["model"], float)
                            - native["background_counts"]))
    check("Int 等于窗口内 sum(G - b)",
          abs(native["int_counts"] - expected) < 1e-9,
          f"{native['int_counts']:.4f} vs {expected:.4f}")
    check("Int 严格小于解析总强度（9x9 窗口、sigma=1.6 差约 1%）",
          native["int_counts"] < analytic
          and (analytic - native["int_counts"]) / analytic > 0.005,
          f"窗口 {native['int_counts']:.1f} vs 解析 {analytic:.1f}")
    check("amp 与 Int 不是同一个数（相差约 2*pi*sigma^2）",
          abs(native["int_counts"] / native["amp_counts"]
              - 2 * np.pi * SIGMA ** 2) < 1.0,
          f"比值 {native['int_counts'] / native['amp_counts']:.3f}")

    # std_b 是逐列 std 再取均值，和 TS 的一次性 std 不是一回事
    residual = (np.asarray(window["values"], float)
                - np.asarray(window["model"], float))
    n = window["size"]
    by_column = float(np.mean(np.std(residual.reshape(n, n), axis=0, ddof=1)))
    check("std_b 等于逐列 std 的均值",
          abs(native["std_b_counts"] - by_column) < 1e-12,
          f"{native['std_b_counts']:.6g} vs {by_column:.6g}")


def test_missing_window_is_reported_not_substituted():
    """没有窗口就显式缺失，不拿 TS 的量顶替，也不填 0。"""
    mol = _fit_ts(10.4, keep_window=False)
    check("关掉 keep_window 时分子不带窗口", "_window" not in mol)
    native = rep.matlab_native(mol, pixel_nm=PIXEL_NM)
    check("Int 与 std_b 为 NaN",
          np.isnan(native["int_counts"]) and np.isnan(native["std_b_counts"]))
    check("缺失项被列出来", native["missing"] == ["Int", "std_b"],
          str(native["missing"]))
    check("能算的量照常给出（amp 只需要参数）",
          abs(native["amp_counts"] - AMP) < 0.5)
    check("Err_x 也随之缺失，而不是用 0 当光子数",
          np.isnan(native["err_x_nm"]))


def test_two_precisions_are_computed_separately():
    """同一个 Thompson 公式，两侧各喂自己的 N / b / sigma，结果本就不同。"""
    mol = _fit_ts(10.4)
    ts = rep.ts_native(mol, pixel_nm=PIXEL_NM)
    ml = rep.matlab_native(mol, pixel_nm=PIXEL_NM)
    check("两侧都给出有限的定位精度",
          np.isfinite(ts["uncertainty_nm"]) and np.isfinite(ml["err_x_nm"]),
          f"TS {ts['uncertainty_nm']}, MATLAB {ml['err_x_nm']}")
    check("两个值不相等——输入不同，本来就不该相等",
          abs(ts["uncertainty_nm"] - ml["err_x_nm"]) > 0.1,
          f"TS {ts['uncertainty_nm']:.3f} nm vs MATLAB {ml['err_x_nm']:.3f} nm")

    # 公式本身是同一个：同样的输入必须给出同样的输出
    same = rep.thompson_xy(200.0, 5000.0, 10.0, PIXEL_NM)
    sigma2 = 200.0 ** 2
    by_hand = np.sqrt((sigma2 + PIXEL_NM ** 2 / 12) / 5000.0
                      + 8 * np.pi * sigma2 ** 2 * 100.0
                      / (PIXEL_NM ** 2 * 5000.0 ** 2))
    check("Thompson CCD 式逐项对上手算", abs(same - by_hand) < 1e-9,
          f"{same:.9f} vs {by_hand:.9f}")
    em = rep.thompson_xy(200.0, 5000.0, 10.0, PIXEL_NM, em_gain=True)
    check("EM 开时第一项换成 2*sigma^2（精度变差）", em > same,
          f"EM {em:.4f} vs CCD {same:.4f}")
    check("光子数为 0 时给 NaN 而不是 inf",
          np.isnan(rep.thompson_xy(200.0, 0.0, 10.0, PIXEL_NM)))


def test_chi2_follows_the_plugin():
    """chi2 只在 LSQ 族有定义，MLE 路径显式缺失。"""
    lsq = _fit_ts(10.4, method="Least squares")
    wlsq = _fit_ts(10.4, method="Weighted Least squares")
    mle = _fit_ts(10.4, method="Maximum likelihood")
    check("LSQ 有 chi2", np.isfinite(lsq["chi2"]))
    check("WLSQ 有 chi2", np.isfinite(wlsq["chi2"]))
    check("MLE 的 chi2 是 NaN（插件本身不算，不能编一个）",
          np.isnan(mle["chi2"]))
    # 无噪声合成点上 chi2 应当近零，加噪后必须变大
    noisy = rep.synthetic_spot((24, 24), 10.4, 12.0, SIGMA, AMP, OFFSET)
    rng = np.random.default_rng(3)
    noisy = noisy + rng.normal(0, 8.0, noisy.shape)
    radius = 4
    cols, rows = np.meshgrid(np.arange(2 * radius + 1),
                             np.arange(2 * radius + 1))
    sub = tf.SubImage((cols + 10 - radius).ravel(),
                      (rows + 12 - radius).ravel(),
                      noisy[12 - radius:12 + radius + 1,
                            10 - radius:10 + radius + 1].ravel(), 10, 12)
    noisy_chi2 = tf.LSQFitter(tp.SymmetricGaussianPSF(SIGMA), False).fit(sub)
    check("加噪后 chi2 明显变大", noisy_chi2["chi2"] > lsq["chi2"] + 1.0,
          f"{noisy_chi2['chi2']:.4g} vs {lsq['chi2']:.4g}")


def test_conversion_record_names_its_sources():
    """转换记录要能说清相机标定、单位换算、字段来源和缺失项。"""
    mol = _fit_ts(10.4, keep_window=False)
    native = rep.matlab_native(mol, pixel_nm=PIXEL_NM)
    record = rep.conversion_record(
        pixel_nm=PIXEL_NM, pixel_nm_source="实验有效像元（safi_config）",
        missing=[{"field": name, "reason": "没有保留拟合窗口"}
                 for name in native["missing"]])
    check("记录写明像元及其来源",
          record["pixel_nm"] == PIXEL_NM and "实验" in record["pixel_nm_source"])
    check("记录带坐标原点标定", "origin_calibration" in record
          and record["origin_calibration"]["reference"] == "python")
    check("记录带两套相机标定",
          "camera_matlab" in record and "camera_ts" in record)
    check("记录逐字段写明用的是哪套定义",
          any("窗口" in text for text in record["field_provenance"].values()))
    check("缺失项带原因", record["missing"]
          and record["missing"][0]["reason"])
    import json
    check("记录可序列化为 JSON（要落盘）",
          isinstance(json.dumps(record, ensure_ascii=False), str))


def main():
    for test in (test_origin_is_calibrated_not_assumed,
                 test_three_conventions_convert_consistently,
                 test_matlab_quantities_match_their_own_definitions,
                 test_missing_window_is_reported_not_substituted,
                 test_two_precisions_are_computed_separately,
                 test_chi2_follows_the_plugin,
                 test_conversion_record_names_its_sources):
        print(test.__doc__.strip().splitlines()[0])
        test()
    print(f"\nall {count} representation checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())

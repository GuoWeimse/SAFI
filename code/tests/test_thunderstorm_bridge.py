"""P2: data bridge — TS CSV, molecules↔events, MATLAB 22-column, combo import."""
from __future__ import annotations

import os
import sys
import tempfile

import numpy as np
from scipy.io import savemat

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

import safi_detect as sd  # noqa: E402
from safi_thunderstorm import bridge  # noqa: E402

count = 0


def check(label, condition, detail=""):
    global count
    count += 1
    if not condition:
        raise AssertionError(label + (f": {detail}" if detail else ""))
    print("  ok  " + label)


PIXEL_NM = 106.4


def make_molecule(x, y, sigma=1.5, intensity=5000, offset=90, frame=0, **extra):
    mol = {"model": "symmetric-gaussian", "x": x, "y": y,
           "sigma": sigma, "intensity": intensity, "offset": offset,
           "bkgstd": 12, "frame": frame}
    mol.update(extra)
    return mol


print("TS CSV 导出/导入")
molecules = [make_molecule(10.5, 12.3, sigma=1.4, intensity=4800, frame=0),
             make_molecule(20.1, 8.7, sigma=1.6, intensity=5200, frame=1)]
with tempfile.TemporaryDirectory() as tmp:
    csv_path = os.path.join(tmp, "test_results.csv")
    bridge.export_csv(csv_path, molecules, pixel_nm=PIXEL_NM)
    check("CSV file written", os.path.isfile(csv_path))
    loaded = bridge.import_csv(csv_path, pixel_nm=PIXEL_NM)
    check("import recovers both molecules", len(loaded) == 2)
    check("x round-trips within 0.01 px",
          abs(loaded[0]["x"] - 10.5) < 0.01
          and abs(loaded[1]["x"] - 20.1) < 0.01, str(loaded))
    check("intensity round-trips",
          abs(loaded[0]["intensity"] - 4800) < 1
          and abs(loaded[1]["intensity"] - 5200) < 1)

print("分子 → safi_detect 事件数组")
events = bridge.molecules_to_events(molecules, pixel_nm=PIXEL_NM)
check("events array has the right shape",
      events.shape == (2, len(sd.COLUMNS)))
c = sd.COL
check("frame column populated", events[0, c["frame"]] == 0
      and events[1, c["frame"]] == 1)
check("row/col from y/x",
      events[0, c["row"]] == 12.3 and events[0, c["col"]] == 10.5)
check("nm columns = px * pixel_nm",
      abs(events[0, c["x_nm"]] - 10.5 * PIXEL_NM) < 0.01)
check("sigma_px and sigma_nm populated",
      events[0, c["sigma_x_px"]] == 1.4
      and abs(events[0, c["sigma_x_nm"]] - 1.4 * PIXEL_NM) < 0.01)
check("offset 直接过（两侧同一个量，只差单位）",
      events[0, c["offset"]] == 90)
# The events array's intensity columns are iQ_ProtnCount_v9's definitions:
# amp = 拟合峰值振幅，intensity = sum(G - b) 且只在拟合窗口内。TS 的
# intensity 是解析总光子数——旧断言要求它原样出现在 intensity 列，也就是把
# 另一个物理量写进了这一列，而 amp 列又写了同一个数，两列同时错。
check("amp 是峰值振幅 intensity/(2*pi*sigma^2)，不是总光子数",
      abs(events[0, c["amp"]] - 4800 / (2 * np.pi * 1.4 ** 2)) < 1e-9,
      str(events[0, c["amp"]]))
check("没有拟合窗口时 Int / std_b 为 NaN，不拿 TS 的量顶替",
      np.isnan(events[0, c["intensity"]])
      and np.isnan(events[0, c["std_b"]]),
      f"intensity={events[0, c['intensity']]}, "
      f"std_b={events[0, c['std_b']]}")

# 有窗口时按 MATLAB 的定义算出来
from safi_thunderstorm import fitting as _tf, psf as _tp  # noqa: E402
from safi_thunderstorm import representation as _rep  # noqa: E402
_img = _rep.synthetic_spot((24, 24), 10.4, 12.0, 1.6, 500.0, 100.0)
_r = 4
_cols, _rows = np.meshgrid(np.arange(2 * _r + 1), np.arange(2 * _r + 1))
_sub = _tf.SubImage((_cols + 10 - _r).ravel(), (_rows + 12 - _r).ravel(),
                    _img[12 - _r:12 + _r + 1, 10 - _r:10 + _r + 1].ravel(),
                    10, 12)
_mol = _tf.LSQFitter(_tp.SymmetricGaussianPSF(1.6), True,
                     keep_window=True).fit(_sub)
_ev = bridge.molecules_to_events([_mol], pixel_nm=PIXEL_NM)
_analytic = _mol["intensity"]
_window_sum = _ev[0, c["intensity"]]
check("有窗口时 Int 是窗口内求和，小于解析总强度",
      np.isfinite(_window_sum) and _window_sum < _analytic,
      f"窗口内 {_window_sum:.1f} vs 解析 {_analytic:.1f}")
check("amp 对上已知的真实振幅 500",
      abs(_ev[0, c["amp"]] - 500.0) < 0.5, str(_ev[0, c["amp"]]))
check("chi2 只在 LSQ 族有值", np.isfinite(_mol["chi2"]))
check("MLE 路径的 chi2 显式缺失（插件本身不算）",
      np.isnan(_tf.MLEFitter(_tp.SymmetricGaussianPSF(1.6)).fit(_sub)["chi2"]))

# elliptic molecule
ell_mol = make_molecule(15, 15, sigma1=1.8, sigma2=1.1)
ell_mol.pop("sigma", None)
events_ell = bridge.molecules_to_events([ell_mol], pixel_nm=PIXEL_NM)
check("elliptic: sigma_x ≠ sigma_y",
      events_ell[0, c["sigma_x_px"]] == 1.8
      and events_ell[0, c["sigma_y_px"]] == 1.1)
check("elliptic: ellipticity computed",
      events_ell[0, c["ellipticity"]] > 0)

print("事件 → MATLAB 22 列")
mat22 = bridge.events_to_matlab_22(events, start=5, pixel_nm=PIXEL_NM)
check("22-column output shape", mat22.shape == (2, 22))
check("x_px is one-based (col + 1)", mat22[0, 0] == 11.5)
check("y_nm is one-based nm", abs(mat22[0, 3] - 13.3 * PIXEL_NM) < 0.01)
check("analysis frame is one-based",
      mat22[0, 11] == events[0, c["frame"]] - 5 + 1)
check("sigma columns pass through",
      mat22[0, 5] == 1.4 and abs(mat22[0, 7] - 1.4 * PIXEL_NM) < 0.01)
# 第 15 列是 MATLAB 的 Int（窗口内求和）。这两个合成分子没有拟合窗口，
# 所以它显式缺失——旧断言要求它等于 TS 的解析总光子数 4800，正是"把另一个
# 物理量填进以 MATLAB 命名的列"。有窗口的情况在上面已单独验证。
check("无窗口的分子：第 15 列（Int）显式 NaN",
      np.isnan(mat22[0, 14]), str(mat22[0, 14]))
check("第 13 列（amp）是峰值振幅而不是与第 15 列同值",
      abs(mat22[0, 12] - 4800 / (2 * np.pi * 1.4 ** 2)) < 1e-9
      and not np.array_equal(mat22[0, 12], mat22[0, 14]),
      f"amp={mat22[0, 12]}, Int={mat22[0, 14]}")
check("z is always 0", np.all(mat22[:, 4] == 0))
check("event_number and residence are 0 (filled by burst linker)",
      np.all(mat22[:, 16] == 0) and np.all(mat22[:, 17] == 0))

print("MATLAB combo 导入器")
with tempfile.TemporaryDirectory() as tmp:
    # create a fake XYZ_all_combo.mat: 1 segment × 1 threshold
    mat_path = os.path.join(tmp, "XYZ_all_combo.mat")
    combo = np.empty((1, 1), dtype=object)
    combo[0, 0] = mat22
    savemat(mat_path, {"XYZ_all_combo": combo}, do_compression=True)
    imported = bridge.import_matlab_combo(mat_path, pixel_nm=PIXEL_NM,
                                          start=5)
    check("combo import recovers the right number of events",
          len(imported) == 2)
    check("x round-trips back to zero-based px",
          abs(imported[0, c["col"]] - 10.5) < 0.01,
          f"got {imported[0, c['col']]:.4f}")
    check("y round-trips",
          abs(imported[0, c["row"]] - 12.3) < 0.01)
    check("frame round-trips",
          imported[0, c["frame"]] == events[0, c["frame"]])
    # the written Int was NaN (no fit window), so the round trip has to bring
    # back NaN too -- turning it into a number here would be the importer
    # inventing a measurement
    check("Int 的缺失状态也能往返（NaN 进 NaN 出）",
          np.isnan(imported[0, c["intensity"]]),
          str(imported[0, c["intensity"]]))
    check("amp 往返保持峰值振幅",
          abs(imported[0, c["amp"]] - 4800 / (2 * np.pi * 1.4 ** 2)) < 1e-9,
          str(imported[0, c["amp"]]))

    # multi-cell combo (2 segments)
    combo2 = np.empty((2, 1), dtype=object)
    combo2[0, 0] = mat22
    combo2[1, 0] = mat22  # duplicate for stacking test
    mat_path2 = os.path.join(tmp, "XYZ_all_combo_2seg.mat")
    savemat(mat_path2, {"XYZ_all_combo": combo2}, do_compression=True)
    imported2 = bridge.import_matlab_combo(mat_path2, pixel_nm=PIXEL_NM,
                                           start=5)
    check("multi-segment combo stacks all cells", len(imported2) == 4)

print("往返一致性（molecules → events → MATLAB22 → import → events）")
round_trip = bridge.import_matlab_combo.__wrapped__ if hasattr(
    bridge.import_matlab_combo, "__wrapped__") else None
with tempfile.TemporaryDirectory() as tmp:
    mat_path = os.path.join(tmp, "round_trip.mat")
    combo = np.empty((1, 1), dtype=object)
    combo[0, 0] = mat22
    savemat(mat_path, {"XYZ_all_combo": combo}, do_compression=True)
    back = bridge.import_matlab_combo(mat_path, pixel_nm=PIXEL_NM, start=5)
    for col_name in ("col", "row", "sigma_x_px", "sigma_y_px",
                     "intensity", "offset", "std_b", "err_x_nm"):
        there = events[:, c[col_name]]
        here = back[:, c[col_name]]
        # a column that is NaN going in must be NaN coming back: comparing it
        # with < 0.01 would pass a genuine round-trip and also pass "both
        # sides happen to be nan", so the two cases are separated
        missing = np.isnan(there)
        if missing.all():
            check(f"round-trip {col_name} 保持缺失状态",
                  bool(np.isnan(here).all()), str(here))
            continue
        diff = np.abs(here[~missing] - there[~missing]).max()
        check(f"round-trip {col_name} within 0.01", diff < 0.01,
              f"max diff {diff:.4g}")
        check(f"round-trip {col_name} 没有把缺失变成数字",
              bool(np.isnan(here[missing]).all()) if missing.any() else True)

print(f"\nall {count} bridge checks passed")

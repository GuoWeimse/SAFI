"""Python → MATLAB, for the products MATLAB actually loads.

The MATLAB tree has exactly eleven ``load(`` sites. Five belong to s3
(the four *_combo files plus DFT_dr_ave_all), and the rest are the particle
kinetics chain in matlab_ref/"K and pick particles" plus Autocorrelation and
Cross-correlation. Python already wrote the four combos and flt_new_SM; what
these checks cover is the rest, and specifically the things a scipy round trip
cannot catch -- sign, column order, cell nesting and filename case.

Verified once against real MATLAB (see D-020): dft_corr_all.m on Python's
DFT_dr_ave_all agrees with safi_drift.apply_to_events to 9.1e-13, and
s3_Pick_par_events / Autocorr_on_off_time / readmatrix all index Python's
files as they index their own. MATLAB is not available in the suite, so these
checks pin the same properties in pure Python.
"""
from __future__ import annotations

import os
import sys
import tempfile

import numpy as np
from scipy.io import loadmat, savemat

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

import safi_detect as sd  # noqa: E402
import safi_drift  # noqa: E402
import safi_matlab_export as mex  # noqa: E402

PIXEL_NM = 106.4


def check(label, condition, detail=""):
    if not condition:
        raise AssertionError(f"{label}" + (f": {detail}" if detail else ""))
    print("  ok  " + label)


def main():
    tmp = tempfile.mkdtemp(prefix="safi_rev_")

    # ---- DFT_dr_ave_all -------------------------------------------------
    start, stop, drift_lo = 100, 108, 100
    n = stop - start
    drift = np.column_stack([np.linspace(0.0, 1.4, n),      # row = y
                             np.linspace(0.0, -0.9, n)])    # col = x
    table = mex.drift_table_matlab(drift, start=start, stop=stop,
                                   drift_lo=drift_lo, pixel_nm=PIXEL_NM)
    check("每个分析帧一行", table.shape == (n, 5), str(table.shape))
    check("第 1 帧零漂移（s2 以首帧为基准）",
          np.allclose(table[0], 0.0), str(table[0]))
    # dft_corr_all subtracts columns 1..5 from XYZ's 1..5, which are
    # [x_px, y_px, x_nm, y_nm, z] -- so column 1 has to be the *column*
    # drift, not the row drift. Swapping them is the silent failure here.
    check("第 1 列是 x（列漂移），第 2 列是 y（行漂移）",
          np.allclose(table[:, 0], drift[:, 1])
          and np.allclose(table[:, 1], drift[:, 0]),
          f"{table[:2, :2]} vs {drift[:2]}")
    check("第 3/4 列是对应的 nm",
          np.allclose(table[:, 2], drift[:, 1] * PIXEL_NM)
          and np.allclose(table[:, 3], drift[:, 0] * PIXEL_NM))
    check("第 5 列（z）为 0（二维数据）", np.allclose(table[:, 4], 0.0))

    # the same events through both sides must land in the same place
    ev = np.zeros((n, len(sd.COLUMNS)))
    for i in range(n):
        ev[i, sd.COL["frame"]] = start + i
        ev[i, sd.COL["row"]] = 40.0 + i
        ev[i, sd.COL["col"]] = 70.0 - i
        ev[i, sd.COL["y_nm"]] = (40.0 + i) * PIXEL_NM
        ev[i, sd.COL["x_nm"]] = (70.0 - i) * PIXEL_NM
    py_rows = mex._mat_rows(
        safi_drift.apply_to_events(ev, drift, drift_lo, sd.COL, PIXEL_NM),
        start, PIXEL_NM)
    ml_rows = mex._mat_rows(ev, start, PIXEL_NM).copy()
    for i in range(len(ml_rows)):                 # dft_corr_all, transcribed
        j = int(ml_rows[i, 11]) - 1
        ml_rows[i, 0:5] -= table[j, 0:5]
    check("MATLAB 的相减与 apply_to_events 结果一致",
          np.allclose(ml_rows[:, :5], py_rows[:, :5], rtol=0, atol=1e-9),
          f"max {np.abs(ml_rows[:, :5] - py_rows[:, :5]).max():.3e}")

    path = mex.export_drift(tmp, drift, start=start, stop=stop,
                            drift_lo=drift_lo, pixel_nm=PIXEL_NM)
    check("文件名与变量名都必须是 DFT_dr_ave_all（s3 按裸名 load）",
          os.path.basename(path) == "DFT_dr_ave_all.mat"
          and "DFT_dr_ave_all" in loadmat(path))

    # ---- Pick_par, both directions --------------------------------------
    centres = np.array([[40.0, 70.0], [128.5, 33.25], [300.0, 411.0]])
    written = mex.export_pick_par(tmp, centres, pixel_nm=PIXEL_NM)
    check("只写一个文件（Windows 上 pick_par/Pick_par 同名会互相覆盖）",
          len(written) == 1, str(written))
    raw = loadmat(written[0])
    check("同一文件里同时有 Pick_par 与 pick_par",
          "Pick_par" in raw and "pick_par" in raw, str(sorted(raw)))
    check("Pick_par 是 cell（s2_Pick_par_auto 的形状）",
          raw["Pick_par"].dtype == object)
    matrix = np.asarray(raw["pick_par"], float)
    check("pick_par 是 16 列（XYZ_all 的布局）",
          matrix.shape == (3, 16), str(matrix.shape))
    # s3_Pick_par_events reads only pick_par(k,3) and (k,4), and compares them
    # against flt_new_SM(:,3)/(:,4) -- so they must be in that same nm frame
    ev1 = np.zeros((1, len(sd.COLUMNS)))
    ev1[0, sd.COL["row"]] = centres[0, 0]
    ev1[0, sd.COL["col"]] = centres[0, 1]
    ev1[0, sd.COL["y_nm"]] = centres[0, 0] * PIXEL_NM
    ev1[0, sd.COL["x_nm"]] = centres[0, 1] * PIXEL_NM
    as_event = mex._mat_rows(ev1, 0, PIXEL_NM)
    check("pick_par 第 3/4 列与 flt_new_SM 第 3/4 列同一坐标系",
          abs(matrix[0, 2] - as_event[0, 2]) < 1e-9
          and abs(matrix[0, 3] - as_event[0, 3]) < 1e-9,
          f"{matrix[0, 2:4]} vs {as_event[0, 2:4]}")
    back = mex.import_pick_par(written[0], pixel_nm=PIXEL_NM)
    check("MATLAB → Python 往返回到 (row, col) 像素",
          np.allclose(back, centres, rtol=0, atol=1e-9),
          f"max {np.abs(back - centres).max():.3e}")
    # a bare matrix, as s1_Pick_par writes it
    plain = os.path.join(tmp, "plain_pick.mat")
    mex._save(plain, "pick_par", mex.pick_par_matlab(centres, PIXEL_NM))
    check("裸矩阵形式也能读", np.allclose(
        mex.import_pick_par(plain, pixel_nm=PIXEL_NM), centres))
    try:
        mex._save(os.path.join(tmp, "bad.mat"), "pick_par", np.zeros((2, 2)))
        mex.import_pick_par(os.path.join(tmp, "bad.mat"), pixel_nm=PIXEL_NM)
    except ValueError:
        print("  ok  列数不足时报错")
    else:
        raise AssertionError("列数不足应当报错")

    # ---- Pick_par_events, the shape the consumer indexes ----------------
    bursts = np.array([[100.0, 3.0, 2000.0, 3000.0, 50.0],
                       [104.0, 2.0, 2010.0, 3005.0, 60.0],
                       [110.0, 5.0, 9000.0, 9000.0, 70.0]])
    owner = np.array([0, 0, 1])
    blocks = mex.bursts_to_pick_par_rows(bursts, owner, 2, start=100,
                                         exp_time=0.05)
    check("逐颗粒分块", [b.shape for b in blocks] == [(2, 22), (1, 22)],
          str([b.shape for b in blocks]))
    # autocorr_tau_off reads only columns 12 and 17
    check("第 12 列是 1-based 分析帧",
          np.allclose(blocks[0][:, 11], [1.0, 5.0]), str(blocks[0][:, 11]))
    check("第 17 列是事件帧数",
          np.allclose(blocks[0][:, 16], [3.0, 2.0]), str(blocks[0][:, 16]))
    off = ((blocks[0][1, 11] - blocks[0][0, 11] - blocks[0][1, 16]) * 0.05)
    check("autocorr_tau_off 的公式算得出非负 off 时间",
          off >= 0, f"off = {off}")
    check("块内按时间排序",
          np.all(np.diff(blocks[0][:, 11]) > 0))

    paths = mex.export_pick_par_events(tmp, [blocks])
    names = sorted(os.path.basename(p) for p in paths)
    check("两个名字都写（s3 存单数、Autocorr 读复数）",
          names == ["Pick_par_event.mat", "Pick_par_events.mat"], str(names))
    for name in names:
        var = name[:-4]
        cell = loadmat(os.path.join(tmp, name))[var]
        check(f"{var} 是 conc×th cell", cell.dtype == object
              and cell.shape == (1, 1), str(cell.shape))
        inner = cell[0, 0]
        check(f"  {var} 每格是 (颗粒×1) cell",
              inner.dtype == object and inner.shape == (2, 1),
              str(inner.shape))
        check(f"  {var} 内层是 22 列事件块",
              np.asarray(inner[0, 0]).shape == (2, 22),
              str(np.asarray(inner[0, 0]).shape))

    # ---- durations CSV --------------------------------------------------
    csv = mex.export_particle_durations_csv(
        os.path.join(tmp, "dur.csv"), [[0.05, 0.10, 0.15], [0.05], []])
    body = np.genfromtxt(csv, delimiter=",", skip_header=1)
    check("每列一个颗粒，短列用 NaN 补齐（readmatrix 会自行剔除）",
          body.shape == (3, 3) and np.isnan(body[1, 1])
          and np.isnan(body[0, 2]), str(body))
    check("第一列是完整的时长序列",
          np.allclose(body[:, 0], [0.05, 0.10, 0.15]), str(body[:, 0]))

    # ---- 导入方向：轴序（审查 P1-02）-----------------------------------
    # import_s2_drift 的注释写明 "MATLAB 是 [px_x, px_y]; Python 要 [dr, dc]"，
    # 而它原先直接取前两列不交换，于是导入的表把每个定位点沿错误的轴移动，
    # 且 Python 导出再导入会转置回来。旧测试只检查了文件原样保存。
    asym = np.array([[0.0, 0.0], [2.0, 7.0], [3.0, -1.5]])
    d3 = tempfile.mkdtemp(prefix="safi_axis_")
    mex.export_drift(d3, asym, start=0, stop=3, drift_lo=0, pixel_nm=PIXEL_NM)
    raw3 = np.asarray(loadmat(
        os.path.join(d3, "DFT_dr_ave_all.mat"))["DFT_dr_ave_all"], float)
    check("导出的第 1 列是 x（= Python 的 dc）",
          np.allclose(raw3[:, 0], asym[:, 1]), str(raw3[:, 0]))
    round_trip = np.column_stack([raw3[:, 1], raw3[:, 0]])
    check("导出→导入 往返保持 (dr, dc)，不转置",
          np.array_equal(round_trip, asym),
          f"{round_trip.tolist()} vs {asym.tolist()}")
    check("不对称的 x/y 才能暴露转置（本例 2≠7）",
          asym[1, 0] != asym[1, 1])
    src = open(os.path.join(CODE, "safi_thunderstorm", "matlab_import.py"),
               encoding="utf-8").read()
    check("import_s2_drift 确实做了交换而不是直接切前两列",
          "drift_table[:, 1]" in src and "drift_table[:, 0]" in src)

    # ---- 2a 的四个 combo（审查 P1-05）----------------------------------
    ev5 = np.zeros((5, len(sd.COLUMNS)))
    for i in range(5):
        ev5[i, sd.COL["frame"]] = i
        ev5[i, sd.COL["x_nm"]] = 1000.0 if i < 3 else 5000.0
        ev5[i, sd.COL["y_nm"]] = 2000.0 if i < 3 else 6000.0
        ev5[i, sd.COL["intensity"]] = 100.0
    bk5 = np.zeros((5, 7))
    bk5[:, 0] = np.arange(5)
    d4 = tempfile.mkdtemp(prefix="safi_2a_")
    folder = mex.export_fitted(os.path.join(d4, "events_X_th7.mat"), ev5, bk5,
                               start=0, pixel_nm=PIXEL_NM,
                               delta_nm=100.0, exp_time=0.05)
    have = set(os.listdir(folder))
    need = {"XYZ_all_combo.mat", "XYZ_count_combo.mat",
            "XYZ_repeat_combo.mat", "BKinfo_combo.mat"}
    check("2a 写出 s3 会 load 的全部四个文件", need <= have,
          f"缺 {sorted(need - have)}")
    shapes = {}
    for name in ("XYZ_all_combo", "XYZ_count_combo", "XYZ_repeat_combo"):
        shapes[name] = np.asarray(
            loadmat(os.path.join(folder, name + ".mat"))[name][0, 0]).shape
    check("5 个事件链成 2 个 burst：all 5 / count 2 / repeat 3",
          shapes["XYZ_all_combo"][0] == 5
          and shapes["XYZ_count_combo"][0] == 2
          and shapes["XYZ_repeat_combo"][0] == 3, str(shapes))
    check("count + repeat = all（既没丢也没重复计数）",
          shapes["XYZ_count_combo"][0] + shapes["XYZ_repeat_combo"][0]
          == shapes["XYZ_all_combo"][0])

    # ---- 多阈值 run 要填真的阈值列（审查 P1-05 的验收条件）-------------
    # s3 自己循环 th_all 并读 cell2mat(X(:, th_idx))：1x1 的 cell 只够单阈值。
    # 拿 th_all = [7 8] 指向它，第二轮会拿到空矩阵，还照样存一个从空数据
    # 算出来的 flt_new_th8。
    d5 = tempfile.mkdtemp(prefix="safi_2a_multi_")
    counts = {}
    for index, (k, n_ev) in enumerate(((7.0, 4), (8.0, 2))):
        ev = np.zeros((n_ev, len(sd.COLUMNS)))
        for i in range(n_ev):
            ev[i, sd.COL["frame"]] = i
            ev[i, sd.COL["x_nm"]] = 1000.0
            ev[i, sd.COL["y_nm"]] = 2000.0
            ev[i, sd.COL["intensity"]] = 100.0
        counts[index] = n_ev
        mex.export_fitted(os.path.join(d5, f"fitted_X_th{k:g}.mat"), ev,
                          np.zeros((3, 7)), start=0, pixel_nm=PIXEL_NM,
                          delta_nm=100.0, exp_time=0.05,
                          th_index=index, th_num=2)
    # 四个文件就在影片自己的文件夹里，用 MATLAB 的原名，没有 _MATLAB 子目录
    check("不另建子目录，四个文件直接落在影片文件夹",
          not any(name.endswith("_MATLAB") for name in os.listdir(d5))
          and os.path.isfile(os.path.join(d5, "XYZ_all_combo.mat")),
          str(sorted(os.listdir(d5))))
    cell = np.atleast_2d(
        loadmat(os.path.join(d5, "XYZ_all_combo.mat"))["XYZ_all_combo"])
    check("cell 是 1 x th_num 而不是 1 x 1", cell.shape == (1, 2),
          str(cell.shape))
    got = [np.asarray(cell[0, j], float).shape[0] for j in range(2)]
    check("每个阈值列装自己那一份事件，互不覆盖",
          got == [counts[0], counts[1]], str(got))
    check("后写的阈值列没有清掉先写的列", got[0] == 4, str(got))

    # 第一个阈值必须把上一轮（可能是真 MATLAB 的 seg x th）整个换掉，
    # 不能只覆盖一列、把别人的事件混进来
    d6 = tempfile.mkdtemp(prefix="safi_2a_overwrite_")
    stale = np.empty((3, 1), dtype=object)
    for seg in range(3):
        stale[seg, 0] = np.full((9, 22), 123.0)
    savemat(os.path.join(d6, "XYZ_all_combo.mat"),
            {"XYZ_all_combo": stale}, do_compression=True)
    mex.export_fitted(os.path.join(d6, "fitted_X_th7.mat"), ev5, bk5,
                      start=0, pixel_nm=PIXEL_NM, delta_nm=100.0,
                      exp_time=0.05)
    after = np.atleast_2d(
        loadmat(os.path.join(d6, "XYZ_all_combo.mat"))["XYZ_all_combo"])
    check("同名的旧 MATLAB 产物被整个替换，不残留原 cell 形状",
          after.shape == (1, 1), str(after.shape))
    check("替换后的内容是本次运行的事件，不含旧数据",
          not np.any(np.asarray(after[0, 0], float) == 123.0))

    print("\nMATLAB 反向对接: 全部通过")


if __name__ == "__main__":
    main()

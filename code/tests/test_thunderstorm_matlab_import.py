"""MATLAB→Python pipeline continuation: import s1/s2/s3 outputs, run downstream."""
from __future__ import annotations

import os
import sys
import tempfile

import numpy as np
from scipy.io import savemat

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

import safi_detect as sd  # noqa: E402
import safi_store as store  # noqa: E402
from safi_thunderstorm import matlab_import  # noqa: E402
from safi_thunderstorm.bridge import events_to_matlab_22  # noqa: E402

count = 0


def check(label, condition, detail=""):
    global count
    count += 1
    if not condition:
        raise AssertionError(label + (f": {detail}" if detail else ""))
    print("  ok  " + label)


PIXEL_NM = 106.4
START = 200


N_ANALYSED = 100


def make_fake_matlab_s1_output(matlab_dir, events, start, pixel_nm, k=7.0,
                               n_analysed=N_ANALYSED):
    """Write a MATLAB-like XYZ_all_combo.mat from Python events."""
    mat22 = events_to_matlab_22(events, start, pixel_nm)
    combo = np.empty((1, 1), dtype=object)
    combo[0, 0] = mat22
    savemat(os.path.join(matlab_dir, "XYZ_all_combo.mat"),
            {"XYZ_all_combo": combo}, do_compression=True)
    # BKinfo: s1 fills one row per **analysed frame**, which is the only
    # in-file record of the real observation window. The old fixture wrote a
    # single row, so the importer's frame count was never exercised -- on the
    # verified pd-tio2 product this block is 100x4 for 100 frames while only
    # 99 frames carry an event.
    # Real layout, from iQ_pkfnd_th_seg + iQ_ProtnCount_v9's cell2mat:
    # [bk_mean, bk_std, bk_mean + k*bk_std, n_peaks]
    mean = np.full(n_analysed, -51.5)
    std = np.full(n_analysed, 199.8)
    bkinfo = np.column_stack([mean, std, mean + k * std,
                              np.full(n_analysed, 20.0)])
    bk_combo = np.empty((1, 1), dtype=object)
    bk_combo[0, 0] = bkinfo
    savemat(os.path.join(matlab_dir, "BKinfo_combo.mat"),
            {"BKinfo_combo": bk_combo}, do_compression=True)


def make_fake_matlab_s2_output(matlab_dir, n_frames):
    """Write a MATLAB-like DFT_dr_ave_all.mat."""
    drift = np.column_stack([np.linspace(0, 1.5, n_frames),
                             np.linspace(0, -0.8, n_frames)])
    savemat(os.path.join(matlab_dir, "DFT_dr_ave_all.mat"),
            {"DFT_dr_ave_all": drift}, do_compression=True)


def make_fake_matlab_s3_output(matlab_dir, events, start, pixel_nm,
                               sigma_min=100.0, k=7.0):
    """Write a MATLAB-like flt_new_sgm{S}_th{T}.mat."""
    mat22 = events_to_matlab_22(events, start, pixel_nm)
    savemat(os.path.join(matlab_dir, f"flt_new_sgm{sigma_min:g}_th{k:g}.mat"),
            {"flt_new": mat22}, do_compression=True)


# create synthetic events in the Python format
rng = np.random.default_rng(42)
n_events = 50
events = np.zeros((n_events, len(sd.COLUMNS)))
c = sd.COL
events[:, c["col"]] = rng.uniform(10, 500, n_events)
events[:, c["row"]] = rng.uniform(10, 500, n_events)
events[:, c["frame"]] = rng.integers(START, START + 100, n_events)
events[:, c["sigma_x_px"]] = rng.uniform(1.0, 2.0, n_events)
events[:, c["sigma_y_px"]] = events[:, c["sigma_x_px"]]
events[:, c["sigma_x_nm"]] = events[:, c["sigma_x_px"]] * PIXEL_NM
events[:, c["sigma_y_nm"]] = events[:, c["sigma_y_px"]] * PIXEL_NM
events[:, c["x_nm"]] = events[:, c["col"]] * PIXEL_NM
events[:, c["y_nm"]] = events[:, c["row"]] * PIXEL_NM
events[:, c["intensity"]] = rng.uniform(500, 5000, n_events)
events[:, c["amp"]] = events[:, c["intensity"]]
events[:, c["offset"]] = rng.uniform(50, 150, n_events)
events[:, c["std_b"]] = rng.uniform(5, 20, n_events)
events[:, c["peak_col"]] = np.round(events[:, c["col"]])
events[:, c["peak_row"]] = np.round(events[:, c["row"]])

print("MATLAB s1 → Python step3a 产物")
with tempfile.TemporaryDirectory() as tmp:
    matlab_dir = os.path.join(tmp, "matlab_output")
    out_dir = os.path.join(tmp, "python_out")
    os.makedirs(matlab_dir)
    os.makedirs(out_dir)
    make_fake_matlab_s1_output(matlab_dir, events, START, PIXEL_NM)

    saved = matlab_import.import_s1_events(
        matlab_dir, "test_ds", out_dir, start=START, pixel_nm=PIXEL_NM)
    check("s1 import saves one fitted product", len(saved) >= 1)
    fitted_path = saved[0]
    check("fitted product file exists", os.path.isfile(fitted_path))
    check("分析帧数按 BKinfo 行数（每分析帧一行）读出",
          matlab_import.read_analysed_frames(matlab_dir) == N_ANALYSED,
          str(matlab_import.read_analysed_frames(matlab_dir)))
    check("阈值 k 由 BKinfo 的 (abs-mean)/std 反推",
          matlab_import.read_recorded_thresholds(matlab_dir) == [7.0],
          str(matlab_import.read_recorded_thresholds(matlab_dir)))

    # verify the imported product can be loaded by the normal pipeline
    os.environ["SAFI_CONFIG"] = ""
    source, meta = store.load("step3a", "fitted_test_ds_th7",
                              out=out_dir, dataset="test_ds")
    with source:
        loaded = np.asarray(source["events_fitted"])
        check("imported events match the original count",
              len(loaded) == n_events,
              f"{len(loaded)} vs {n_events}")
        check("imported x round-trips",
              np.abs(loaded[:, c["col"]] - events[:, c["col"]]).max() < 0.01)
        check("imported sigma round-trips",
              np.abs(loaded[:, c["sigma_x_px"]]
                     - events[:, c["sigma_x_px"]]).max() < 0.01)
        check("imported product has drift_applied flag",
              "drift_applied" in source)
        check("观察窗口取真实分析帧数，不是 start+99999",
              int(np.asarray(source["frames"])) == N_ANALYSED
              and int(np.asarray(source["stop"])) == START + N_ANALYSED,
              f"frames={np.asarray(source['frames'])}, "
              f"stop={np.asarray(source['stop'])}")
        check("帧数来源被记录下来",
              str(np.asarray(source["frames_source"])) == "BKinfo_combo")

    record = os.path.join(store.result_dir("step3a", out_dir),
                          "matlab_import_test_ds.json")
    check("导入记录落盘", os.path.isfile(record))
    import json
    with open(record, encoding="utf-8") as fh:
        rec = json.load(fh)
    check("记录里写明帧数来源与可用范围",
          rec["acquisition"]["frames_source"] == "BKinfo_combo"
          and rec["capabilities"]["kinetics"] is True,
          str(rec.get("capabilities")))

    print("MATLAB s2 → Python step3b 产物")
    make_fake_matlab_s2_output(matlab_dir, 100)
    drift_path = matlab_import.import_s2_drift(
        matlab_dir, "test_ds", out_dir, start=START, stop=START + 100,
        pixel_nm=PIXEL_NM)
    check("s2 import saves a drift product", os.path.isfile(drift_path))
    z, _ = store.load("step3b", "drift_test_ds",
                      out=out_dir, dataset="test_ds")
    with z:
        drift = np.asarray(z["drift"])
        check("drift table round-trips", drift.shape == (100, 2))
        # MATLAB's table is [x_px, y_px, ...]; Python's is (row, col) = (y, x).
        # The fixture ramps x to +1.5 and y to -0.8, so a correct import puts
        # -0.8 in the row column. The old assertion expected +1.5 there, i.e.
        # the unswapped axes -- it passed only because the test was reading a
        # stale product left in the real output tree by an earlier run.
        check("drift x→列、y→行（不是原样照搬前两列）",
              abs(drift[-1, 0] + 0.8) < 0.01 and abs(drift[-1, 1] - 1.5) < 0.01,
              str(drift[-1]))

    print("MATLAB s3 → Python step3 产物（已筛选事件）")
    filtered = events[:30]  # simulate 30 events passing the filter
    make_fake_matlab_s3_output(matlab_dir, filtered, START, PIXEL_NM)
    events_path = matlab_import.import_matlab_s3_filtered(
        matlab_dir, "test_ds", out_dir, start=START, pixel_nm=PIXEL_NM)
    check("s3 import saves an events product", os.path.isfile(events_path))
    z3, _ = store.load("step3", "events_test_ds_th7",
                       out=out_dir, dataset="test_ds")
    with z3:
        imported = np.asarray(z3["events"])
        check("filtered events count matches",
              len(imported) == 30,
              f"{len(imported)} vs 30")
        check("filter_pass is all True",
              bool(np.all(np.asarray(z3["filter_pass"]))))

    print("一步导入（import_matlab_results）")
    results = matlab_import.import_matlab_results(
        matlab_dir, out_dir, ["test_ds"], start=START,
        pixel_nm=PIXEL_NM)
    check("batch import produced both types",
          len(results["s1_fitted"]) >= 1 and len(results["s2_drift"]) >= 1)

    print("导入后 Python 2c 筛选可直接运行")
    # the imported step3a product is loadable by step3_events.filter stage;
    # simulate what 2c does: load fitted, apply filter, save events
    from safi_detect import apply_filter
    keep = apply_filter(loaded)
    check("Python filter runs on imported MATLAB events",
          isinstance(keep, np.ndarray) and len(keep) <= len(loaded))
    print(f"    ({int(keep.sum())}/{len(loaded)} passed Python filter)")

# ------------------------------------------------- 缺采集信息时拒绝，不编造
# 第 7 条：帧数、观察时长、阈值、像元尺寸只能来自文件记录或调用方给的采集
# 配置；都没有就拒绝。尤其不能用"最后一个有事件的帧"当影片结束帧——影片
# 末尾通常还有一批无事件帧，那样算出的速率会偏高。
def _check_refusals():
    with tempfile.TemporaryDirectory() as tmp:
        matlab_dir = os.path.join(tmp, "matlab_output")
        out_dir = os.path.join(tmp, "python_out")
        os.makedirs(matlab_dir)
        os.makedirs(out_dir)
        make_fake_matlab_s1_output(matlab_dir, events, START, PIXEL_NM)
        os.remove(os.path.join(matlab_dir, "BKinfo_combo.mat"))

        try:
            matlab_import.import_s1_events(matlab_dir, "no_bk", out_dir,
                                           start=START, pixel_nm=PIXEL_NM)
        except matlab_import.MissingAcquisitionInfo as exc:
            check("没有 BKinfo 时拒绝导入而不是猜帧数",
                  "分析帧数" in str(exc), str(exc))
        else:
            check("没有 BKinfo 时拒绝导入而不是猜帧数", False, "竟然导入成功")

        # level 2: the caller supplies the value from an acquisition config
        saved = matlab_import.import_s1_events(
            matlab_dir, "no_bk", out_dir, start=START, pixel_nm=PIXEL_NM,
            frames=4000, exp_time=0.05, thresholds=[7.0])
        check("调用方提供采集值后可以导入", len(saved) == 1)
        z, _ = store.load("step3a", "fitted_no_bk_th7",
                          out=out_dir, dataset="no_bk")
        with z:
            check("调用方来源被标注为 caller",
                  str(np.asarray(z["frames_source"])) == "caller"
                  and int(np.asarray(z["frames"])) == 4000)

        # 分级可用：坐标可用、动力学不可用
        caps = matlab_import.import_capabilities(
            {"frames": 0, "exp_time": 0.05})
        check("缺帧数时定位图可用、动力学被禁用",
              caps["localisation"] and not caps["kinetics"] and caps["reason"])


def _check_threshold_parsing():
    with tempfile.TemporaryDirectory() as tmp:
        for name in ("flt_new_sgm100_th5.8.mat", "flt_new_SM_sgm100_th5.8.mat",
                     "XYZ_all_sgm100_th5.8.mat", "readme.txt"):
            open(os.path.join(tmp, name), "wb").close()
        found = matlab_import._detect_thresholds(tmp)
        # 实验用的就是 th5.8；旧解析在第一个点上截断，5.8 被读成 5，
        # 产物会被挂到另一个阈值名下
        check("th5.8 解析为 5.8 而不是 5", found == [5.8], str(found))
        check("没有阈值线索时返回空表而不是默认 7",
              matlab_import._detect_thresholds(os.path.join(tmp, "nope")) == [])


def _check_per_dataset_dirs():
    with tempfile.TemporaryDirectory() as tmp:
        try:
            matlab_import.dataset_matlab_dirs(tmp, ["A", "B"])
        except ValueError as exc:
            check("多个数据集共用一个 MATLAB 目录时拒绝", "同一个" in str(exc))
        else:
            check("多个数据集共用一个 MATLAB 目录时拒绝", False, "没有拒绝")
        for name in ("A", "B"):
            os.makedirs(os.path.join(tmp, name))
        dirs = matlab_import.dataset_matlab_dirs(tmp, ["A", "B"])
        check("按数据集子目录分别解析",
              dirs["A"].endswith("A") and dirs["B"].endswith("B"))
        mapping = {"A": os.path.join(tmp, "A"), "B": os.path.join(tmp, "B")}
        check("也接受 {数据集: 目录} 映射",
              matlab_import.dataset_matlab_dirs(mapping, ["A"]) ==
              {"A": mapping["A"]})
        check("单数据集仍可直接用产物目录",
              matlab_import.dataset_matlab_dirs(tmp, ["only"])["only"] == tmp)


_check_refusals()
_check_threshold_parsing()
_check_per_dataset_dirs()


# ---------------------------------------------------------------- 20 列真品
# Every fixture above is built with events_to_matlab_22, i.e. 22 columns. A
# real s1 product has **20**: iQ_ProtnCount_v9 fills 1..16 plus the integer
# peak at 19..20, and 17/18 and 21/22 are added later by fig_show_v7_4. The
# importer read rows[:, 20] unconditionally, so it raised IndexError on every
# genuine XYZ_all_combo.mat while these synthetic-22 tests stayed green.
def _check_20_column_product():
    from safi_thunderstorm.bridge import _matlab_22_to_events
    rows20 = np.zeros((3, 20))
    rows20[:, 0] = [11.0, 21.0, 31.0]        # x, 1-based px
    rows20[:, 1] = [12.0, 22.0, 32.0]        # y
    rows20[:, 11] = [1.0, 1.0, 2.0]          # analysis frame, 1-based
    rows20[:, 18] = [11.0, 21.0, 31.0]       # peak x
    rows20[:, 19] = [12.0, 22.0, 32.0]       # peak y
    ev = _matlab_22_to_events(rows20, 106.4, 0)
    check("20 列的真实 s1 事件表可以导入", len(ev) == 3)
    check("峰位按 1-based → 0-based 转换",
          ev[0, sd.COL["peak_col"]] == 10.0
          and ev[0, sd.COL["peak_row"]] == 11.0)
    check("缺失的 21/22 列填 NaN 而不是报错",
          np.isnan(ev[0, sd.COL["err_x_nm"]])
          and np.isnan(ev[0, sd.COL["err_y_nm"]]))
    rows22 = np.zeros((2, 22))
    rows22[:, 11] = 1.0
    rows22[:, 20] = [33.0, 44.0]
    rows22[:, 21] = [55.0, 66.0]
    ev22 = _matlab_22_to_events(rows22, 106.4, 0)
    check("22 列（fig_show 之后）仍读出误差列",
          ev22[0, sd.COL["err_x_nm"]] == 33.0
          and ev22[1, sd.COL["err_y_nm"]] == 66.0)
    try:
        _matlab_22_to_events(np.zeros((2, 12)), 106.4, 0)
    except ValueError:
        check("列数不足 20 时明确报错", True)
    else:
        check("列数不足 20 时明确报错", False, "没有报错")


_check_20_column_product()

print(f"\nall {count} MATLAB import checks passed")

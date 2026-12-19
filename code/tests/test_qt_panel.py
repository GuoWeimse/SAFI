"""Checks for the Qt panel that do not need a visible window.

The important one is the contract with the step scripts: the panel's
``Model`` produces the configuration JSON the steps read, and the steps are
the single source of truth for the science. If this test ever fails, the
panel has started changing results.
"""
from __future__ import annotations

import os
import sys
import tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

# Qt must run without a display for this to be a headless test.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
import safi_config as scfg  # noqa: E402
from safi_qt import steps as ST  # noqa: E402
from safi_qt.model import Model  # noqa: E402

passed = failed = 0


def check(name, condition, detail=""):
    global passed, failed
    if condition:
        passed += 1
    else:
        failed += 1
        print(f"  FAIL {name}" + (f": {detail}" if detail else ""))


def check_equal(name, got, want):
    check(name, got == want, f"got {got!r}, want {want!r}")


# ------------------------------------------------------- config key coverage
def test_key_surface():
    model = Model()
    bound = set(model.vars)
    defaults = set(scfg.DEFAULTS)
    check("no invented keys", not (bound - defaults),
          f"extra: {sorted(bound - defaults)}")
    # the three Langmuir knobs were never on the tkinter panel either;
    # no_mask_datasets is asked when 2c is launched, never saved (D-039)
    check_equal("unexposed keys", sorted(defaults - bound),
                ["langmuir_alpha", "langmuir_weighting",
                 "langmuir_zero_sigma_floor", "no_mask_datasets"])
    check("upstream_selection_mode is gone",
          "upstream_selection_mode" not in defaults)


def test_collect_types():
    """Every value must come back as the type its default implies."""
    cfg = Model().collect()
    for key, default in scfg.DEFAULTS.items():
        if key not in cfg:
            continue
        if isinstance(default, bool):
            check(f"{key} is bool", isinstance(cfg[key], bool))
        elif isinstance(default, list):
            check(f"{key} is list", isinstance(cfg[key], list))
        elif isinstance(default, dict):
            check(f"{key} is dict", isinstance(cfg[key], dict))
        elif isinstance(default, int):
            check(f"{key} is int", isinstance(cfg[key], int))
        elif isinstance(default, float):
            check(f"{key} is float", isinstance(cfg[key], (int, float)))


def test_dataset_enable_reaches_config():
    """Disabled table rows stay out of the pipeline until re-enabled."""
    model = Model()
    model.dataset_rows = [
        {"enabled": True, "name": "100nM", "path": "100nM",
         "concentration_nm": 100.0, "role": "sample", "fluorophore": "RZ",
         "reference": True, "threshold_k": None},
        {"enabled": False, "name": "PBS", "path": "PBS",
         "concentration_nm": 0.0, "role": "control", "fluorophore": "RZ",
         "reference": False, "threshold_k": None},
    ]
    model.vars["dataset_structure"].set("single")
    cfg = model.collect()
    check("disabled dataset stays out of the pipeline",
          "PBS" not in cfg["datasets"], str(cfg["datasets"]))
    model.dataset_rows[1]["enabled"] = True
    cfg = model.collect()
    check("explicitly re-enabled dataset joins the pipeline",
          "PBS" in cfg["datasets"], str(cfg["datasets"]))


def test_round_trip():
    model = Model()
    model.set("k", "7.5")
    model.set("mask_sz", "15")
    model.set("use_seg", "1")
    before = model.collect()
    path = os.path.join(tempfile.gettempdir(), "safi_qt_round_trip.json")
    # save() also records the project in the recent list; a test must not
    # put the default project at the top of the operator's real one
    import safi_qt.model as M
    real_recents = M.RECENTS
    M.RECENTS = os.path.join(tempfile.gettempdir(), "safi_qt_round_trip_recents.json")
    try:
        model.save(path)
    finally:
        temporary, M.RECENTS = M.RECENTS, real_recents
        if os.path.exists(temporary):
            os.unlink(temporary)
    reloaded = Model()
    reloaded.load(path)
    check("save/load preserves collect()", reloaded.collect() == before)
    os.unlink(path)


def test_output_follows_scan():
    """A scan points the output at the scanned folder unless it was set by
    hand (2026-10-30: it had stayed on 10-14 through 10-24 and 10-28)."""
    model = Model()
    model.set("src", r"E:\data\2026-10-28")
    model.set("out", r"E:\data\2026-10-14")
    check("scan moves an output not set by hand to the scanned folder",
          model.follow_root(r"E:\data\2026-10-28")
          and model.get("out") == r"E:\data\2026-10-28")
    model.set("out", r"D:\results")
    model.note_output_edit()
    check("an output set by hand stays through a scan",
          not model.follow_root(r"E:\data\2026-10-30")
          and model.get("out") == r"D:\results")
    reloaded = Model()
    reloaded.apply(model.document())
    check("set-by-hand is saved with the settings", reloaded.out_manual)
    legacy = model.document()
    legacy.pop("_out_manual")
    reloaded.apply(legacy)
    check("settings from before follow the next scan", not reloaded.out_manual)
    for typed in ("", "  ", r"E:\data\2026-10-28"):
        model.set("out", typed)
        model.note_output_edit()
        check(f"blank or the root itself is not set by hand: {typed!r}",
              not model.out_manual)


def test_validate_catches_bad_input():
    model = Model()
    model.set("mask_sz", "12")             # even
    problems = model.validate(model.collect())
    check("even mask_sz rejected",
          any("mask_sz" in p for p in problems), str(problems))

    model = Model()
    model.set("start", "500")
    model.set("stop", "100")               # stop <= start
    problems = model.validate(model.collect())
    check("stop <= start rejected",
          any("stop" in p for p in problems), str(problems))

    model = Model()
    model.set("magnification", "0")
    problems = model.validate(model.collect())
    check("zero magnification rejected",
          any("放大倍数" in p for p in problems), str(problems))


def test_unreadable_field_is_named():
    """A field collect() cannot read is named as its page shows it (D-042).

    The operator's report was a bare "could not convert string to float: ''"
    out of the detection preview, with nothing saying which of ~90 boxes was
    empty.
    """
    from types import SimpleNamespace

    from PySide6.QtWidgets import QApplication, QLineEdit
    from safi_qt import app as A
    from safi_qt import drift_flow
    from safi_qt.binding import FIELD_KEY, name_fields
    from safi_qt.errors import FieldError, FlowError
    from safi_qt.panels.analysis import AnalysisPage
    from safi_qt.panels.data import DataPage
    from safi_qt.panels.detect import DetectPage
    from safi_qt.panels.drift import DriftPage
    from safi_qt.panels.filter_page import FilterPage
    from safi_qt.panels.particles import ParticlesPage
    from safi_qt.panels.regional import RegionalPage
    from safi_qt.panels.run import RunPage

    def problem(model, key, value):
        old = model.get(key)
        model.set(key, value)
        try:
            model.collect()
            return None
        except FieldError as exc:
            return exc
        finally:
            model.set(key, old)

    check_equal("without pages the key itself is named",
                str(problem(Model(), "exp_time", "")),
                "「exp_time」是空的，请填一个数字")

    app = QApplication.instance() or QApplication([])
    model = Model()
    pages = [factory(model) for factory in (
        DataPage, DetectPage, DriftPage, FilterPage, ParticlesPage,
        AnalysisPage, RegionalPage, RunPage)]
    for page in pages:
        name_fields(page, model.vars)
    numeric = {key for key, value in scfg.DEFAULTS.items()
               if isinstance(value, (int, float)) and not isinstance(value, bool)}
    unnamed = sorted({edit.property(FIELD_KEY) for page in pages
                      for edit in page.findChildren(QLineEdit)
                      if edit.property(FIELD_KEY) in numeric
                      and not model.vars[edit.property(FIELD_KEY)].label})
    check("every numeric box on a page has a name", not unnamed, str(unnamed))
    check_equal("a criterion row is named by its tick box",
                model.field_name("frame_n_min"),
                "「事件筛选 · 帧号区间」（frame_n_min）")

    exc = problem(model, "exp_time", "")
    check_equal("an empty box is named", str(exc),
                "「数据 · 曝光时间」（exp_time）是空的，请填一个数字")
    check("it is both a ValueError and a FlowError",
          isinstance(exc, ValueError) and isinstance(exc, FlowError)
          and exc.title == "参数有问题")
    check_equal("a non-number is quoted back",
                str(problem(model, "cam_gain", "3oo")),
                "「数据 · EM 增益」（cam_gain）填的「3oo」不是有效的数字")
    check_equal("inf in an integer box is named, not an OverflowError",
                str(problem(model, "workers", "inf")),
                "「运行 · 并行进程」（workers）填的「inf」不是有效的数字")
    check_equal("an empty step-1 sweep box is named too",
                str(problem(model, "k", "")),
                "「检测 · 阈值 k」（k）是空的，请填一个数字")
    check_equal("sweep complaints name the box",
                str(problem(model, "k", "5,,6")),
                "「检测 · 阈值 k」（k）的多值格式错误")

    # every keystroke refreshes these notes; int(inf) used to escape them
    for key in ("stop", "bkg_back", "chunk"):
        old = model.get(key)
        model.set(key, "inf")
        try:
            notes = (model.frame_note(), model.chunk_note())
        except OverflowError as error:
            notes = error
        model.set(key, old)
        check(f"inf typed into {key} leaves the notes blank",
              not isinstance(notes, Exception), repr(notes))

    old = model.get("exp_time")
    model.set("exp_time", "")
    shown = []
    real = A.QMessageBox
    A.QMessageBox = SimpleNamespace(
        critical=lambda *a: shown.append(a[1:]),
        information=lambda *a: shown.append(a[1:]))
    try:
        A.MainWindow.preview_detection(SimpleNamespace(model=model))
        A.MainWindow.edit_regional_reference(SimpleNamespace(
            model=model,
            resolver=SimpleNamespace(resolve_regional=lambda cfg: None)))
    finally:
        A.QMessageBox = real
    named = ("参数有问题", "「数据 · 曝光时间」（exp_time）是空的，请填一个数字")
    check_equal("the detection preview says which box, in a box",
                shown[:1], [named])
    check_equal("so does the regional reference editor", shown[1:], [named])
    try:
        drift_flow.marker_projection(model, "any")
        caught = None
    except FlowError as error:          # what the drift and particle editors catch
        caught = error.message
    check_equal("the drift editors catch it as a FlowError", caught, named[1])
    model.set("exp_time", old)

    for page in pages:
        page.deleteLater()
    del app


# ------------------------------------------------------------ advisory notes
def test_notes_are_pure():
    model = Model()
    model.set("start", "1000")
    model.set("stop", "11000")
    model.set("bkg_mode", "insitu")
    text, tone = model.frame_note()
    check("frame note counts frames", "10000" in text, text)
    check_equal("frame note tone", tone, "ok")

    model.set("start", "10")               # below the background window
    text, tone = model.frame_note()
    check_equal("start under window warns", tone, "err")

    model.set("stop", "5")                 # stop <= start
    text, tone = model.frame_note()
    check("stop <= start explained", "stop" in text, text)
    check_equal("stop <= start tone", tone, "err")


def test_pixel_note_derives_value():
    model = Model()
    model.set("pixel_auto", "1")
    model.set("pixel_base", "160")
    model.set("magnification", "2")
    text, tone = model.pixel_note()
    check_equal("derived pixel size", model.get("pixel_nm"), "80.0")
    check_equal("derived tone", tone, "ok")

    model.set("magnification", "0")
    _text, tone = model.pixel_note()
    check_equal("zero magnification tone", tone, "err")


def test_1c_parameters_on_filter_page():
    """1c's figure bins, Delta and super-resolution rendering are set on the
    事件筛选 page, with 1c; they sat on 动力学与统计 (D-047)."""
    from PySide6.QtWidgets import QApplication, QComboBox, QLabel, QLineEdit
    QApplication.instance() or QApplication([])
    from safi_qt.panels.analysis import AnalysisPage
    from safi_qt.panels.filter_page import FilterPage
    from safi_qt.panels.regional import RegionalPage
    from safi_qt.binding import FIELD_KEY

    model = Model()
    moved = {"step_size1", "step_pixel_size", "delta_nm", "recon_px_nm",
             "recon_fixed_sigma_nm"}
    filters, analysis = FilterPage(model), AnalysisPage(model)
    on_filter = {edit.property(FIELD_KEY) for edit in filters.findChildren(QLineEdit)}
    on_analysis = {edit.property(FIELD_KEY) for edit in analysis.findChildren(QLineEdit)}
    check("1c 的分箱、Delta、渲染设置在事件筛选页可改", moved <= on_filter,
          str(moved - on_filter))
    check("动力学与统计页不再有它们的输入框", not (moved & on_analysis),
          str(moved & on_analysis))
    check("渲染宽度的下拉框也在事件筛选页",
          filters.recon_combo in filters.findChildren(QComboBox)
          and not hasattr(analysis, "recon_combo"))
    model.set("delta_nm", "120")
    check("动力学页照写 Delta 的值并说在哪里改",
          "120" in analysis.delta.text() and "事件筛选" in analysis.delta.text(),
          analysis.delta.text())
    model.set("use_recon", "0")
    model.set("recon_mode", "precision")
    check("不出 1c 的超分辨图时渲染设置仍可改（支线 B 也用，D-049）",
          filters.recon_px.isEnabled() and filters.recon_combo.isEnabled()
          and not filters.recon_sigma.isEnabled())
    model.set("recon_mode", "fixed")
    check("fixed 模式才能填固定宽度", filters.recon_sigma.isEnabled())
    hint = [w.text() for w in filters.findChildren(QLabel) if w.objectName() == "PageHint"]
    check("事件筛选页的说明写的是 1c（编号对调时漏改成了 1b）",
          len(hint) == 1 and "从 1c 起重跑" in hint[0], str(hint))
    regional = RegionalPage(model)
    check("区域超分辨页说明渲染设置在事件筛选页",
          any("事件筛选" in w.text() for w in regional.findChildren(QLabel)))


def test_misplaced_fields_moved_and_greying_follows_the_code():
    """2026-11-05 audit (D-049): parameters on the page of the first step
    whose results they change, and greying only what the code ignores."""
    from PySide6.QtWidgets import QApplication, QLineEdit
    QApplication.instance() or QApplication([])
    from safi_qt.panels.data import DataPage
    from safi_qt.panels.detect import DetectPage
    from safi_qt.panels.filter_page import FilterPage
    from safi_qt.panels.particles import ParticlesPage
    from safi_qt.binding import FIELD_KEY

    model = Model()
    detect, filters, data = DetectPage(model), FilterPage(model), DataPage(model)
    keys = {page: {edit.property(FIELD_KEY) for edit in page.findChildren(QLineEdit)}
            for page in (detect, filters, data)}
    region = {"nn_frames", "par_frame_select"}
    check("分析区域（ROI）从检测页移到事件筛选页：1a 始终全图检测",
          region <= keys[filters] and not (region & keys[detect])
          and hasattr(filters, "whole_check") and not hasattr(detect, "whole_check")
          and hasattr(filters, "pick_rois") and not hasattr(detect, "pick_rois"))
    check("概览抽帧间隔从检测页移到数据页：只有步骤 2 用",
          "survey_stride" in keys[data] and "survey_stride" not in keys[detect])

    model.set("use_sm", "0")
    sm = filters.entries["use_sm"][0]
    check("SM_flt 不勾也可改：它始终决定 flt_new 去弥散 burst", sm.isEnabled())
    model.set("use_sigma", "0")
    model.set("use_int", "0")
    model.set("use_sgm_or_int", "1")
    check("σ | 强度 并集开启时 σ、强度窗口可改，它们的勾选变灰",
          all(entry.isEnabled() for flag in ("use_sigma", "use_int")
              for entry in filters.entries[flag])
          and not filters.ticks["use_sigma"].isEnabled())
    model.set("use_sgm_or_int", "0")
    check("关掉并集后回到按勾选变灰",
          not filters.entries["use_sigma"][0].isEnabled()
          and filters.ticks["use_sigma"].isEnabled())

    page = ParticlesPage(model)
    heard = []
    page.reference_changed.connect(heard.append)
    page.set_datasets(["a", "b"], "")
    check("没有参考时选择框是空的，不假装选了第一个",
          page.reference.currentIndex() == -1 and heard == [])
    page.set_datasets(["a", "b"], "b")
    check("有参考时显示它", page.reference.currentText() == "b" and heard == [])
    page.reference.setCurrentText("a")
    check("在颗粒页改参考会发出改名信号", heard == ["a"])

    from types import SimpleNamespace
    from safi_qt import app as A
    model.dataset_rows = [{"enabled": True, "name": name, "path": name, "reference": name == "a"}
                          for name in ("a", "b")]
    refreshed = []
    win = SimpleNamespace(model=model, refresh_datasets=lambda: refreshed.append(1))
    A.MainWindow.set_reference_name(win, "b")
    check("颗粒页选的参考写进数据表的「参考」列（collect 会从这里重算）",
          [row["reference"] for row in model.dataset_rows] == [False, True]
          and model.reference_confirmed and refreshed == [1])


def test_operator_calls_d050():
    """2026-11-05 operator's calls (D-050): run page starts unticked, the
    pixel defaults are the 1.0x zoom, fields the code ignores are greyed,
    and the seven keys that had no field now have one."""
    from PySide6.QtWidgets import QApplication, QLineEdit
    QApplication.instance() or QApplication([])
    import safi_config as scfg
    from safi_qt.binding import FIELD_KEY
    from safi_qt.panels.detect import DetectPage
    from safi_qt.panels.drift import DriftPage
    from safi_qt.panels.run import RunPage

    check("运行页默认一个步骤都不勾", RunPage(Model()).selected_scripts() == [])
    check("像元默认 = Ti2 变倍 1.0×：基准 160、倍数 1、像元 160",
          (scfg.DEFAULTS["pixel_base"], scfg.DEFAULTS["magnification"],
           scfg.DEFAULTS["pixel_nm"]) == (160.0, 1.0, 160.0))
    model = Model()
    model.set("pixel_auto", "1")
    model.set("magnification", "1.5")
    check("由倍数换算：160 / 1.5 = 106.7（不再是 70.9）",
          abs(model.effective_pixel_nm() - 160 / 1.5) < 0.05, str(model.effective_pixel_nm()))

    model = Model()
    detect = DetectPage(model)
    model.set("engine", "thunderstorm")
    check("ThunderSTORM 引擎：MATLAB 检测器的设置变灰并说明，k 仍可改（产物名与 1b 用）",
          not detect.th_combo.isEnabled() and not detect.kernel_combo.isEnabled()
          and not detect.fit_tol.isEnabled() and "ThunderSTORM" in detect.th_combo.toolTip()
          and detect.k_entry.isEnabled() and detect.mask_entry.isEnabled())
    check("ThunderSTORM 且输入 raw 时说明 1a 不扣背景", "不扣背景" in detect.bkg_note.text())
    model.set("engine", "matlab")
    model.set("fit_method", "fast")
    check("fast 拟合：拟合初值核与四个精修参数变灰并说明",
          not detect.kernel_combo.isEnabled() and not detect.fit_max_iter.isEnabled()
          and detect.fit_combo.isEnabled() and "fast" in detect.fit_tol.toolTip())
    model.set("fit_method", "matlab")
    check("回到 matlab 拟合后恢复且不留说明",
          detect.kernel_combo.isEnabled() and detect.fit_tol.toolTip() == ""
          and detect.bkg_note.text() == "")

    drift = DriftPage(model)
    keys = {edit.property(FIELD_KEY) for page in (detect, drift)
            for edit in page.findChildren(QLineEdit)}
    seven = {"drift_stride", "drift_block", "dft_seg_num", "threshold_dftcorr",
             "drift_xcorr_roi_size_px", "drift_xcorr_consistency_px"}
    check("原来没有入口的漂移参数都有了字段", seven <= keys, str(seven - keys))
    check("ThunderSTORM 输入图像（ts_input）有下拉框",
          detect.ts_input_combo.count() == 2)
    model.set("use_drift", "1")
    model.set("drift_method", "xcorr")
    check("xcorr 时寻峰阈值变灰（只有 marker / 亮物质用）",
          drift.stride_entry.isEnabled() and not drift.threshold_entry.isEnabled())
    model.set("drift_method", "objects")
    check("亮物质时寻峰阈值可改", drift.threshold_entry.isEnabled())


def test_fluorophore_pick_d051():
    """「当前荧光分子」 (D-051): a dye picked by hand ticks 启用 on its own rows
    and unticks the rest, 全部 ticks every row; rows can still be changed one
    at a time afterwards, and no redraw or load re-applies an earlier pick."""
    from types import SimpleNamespace

    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    import safi_projects
    from safi_qt import app as A
    from safi_qt.panels.data import DataPage

    def rows():
        return [{"enabled": True, "name": "a", "path": "a", "fluorophore": "Cy5",
                 "role": "sample", "concentration_nm": 1.0, "reference": True},
                {"enabled": True, "name": "b", "path": "b", "fluorophore": "RZ",
                 "role": "sample", "concentration_nm": 2.0},
                {"enabled": False, "name": "c", "path": "c", "fluorophore": "cy5",
                 "role": "sample", "concentration_nm": 3.0}]

    model = Model()
    model.dataset_rows = rows()
    model.sync_dataset_config()
    check("启用了两种分子：显示「全部」，运行配置是所有启用的数据集",
          model.get("active_fluorophore") == "" and model.collect()["datasets"] == ["a", "b"],
          model.get("active_fluorophore"))

    log, calls = [], []
    win = SimpleNamespace(
        model=model,
        refresh_datasets=lambda: (model.sync_dataset_config(), calls.append("refresh")),
        _follow_movie_pixel=lambda: calls.append("pixel"),
        refresh_step_status=lambda: calls.append("status"),
        shell=SimpleNamespace(console=SimpleNamespace(append=log.append)))
    A.MainWindow.select_fluorophore(win, "Cy5")
    check("选 Cy5：Cy5 的行都勾上（不分大小写，含原来停用的 c），RZ 取消启用",
          [r["enabled"] for r in model.dataset_rows] == [True, False, True]
          and model.collect()["datasets"] == ["a", "c"]
          and model.get("active_fluorophore") == "Cy5",
          str([r["enabled"] for r in model.dataset_rows]))
    check("选后重画表格、重核像元与步骤状态，日志写明勾了几个",
          calls == ["refresh", "pixel", "status"]
          and "只勾选它的 2 个数据集" in log[-1], str(log))
    errors, _ = safi_projects.validate_rows(model.dataset_rows, "multi", "without_control",
                                            True, single_dye=True)
    check("只剩一种分子：要求单一分子的步骤放行",
          not any("只能启用一种荧光分子" in e for e in errors), str(errors))

    model.dataset_rows[2]["enabled"] = False     # 停用所选 / 启用所选, by hand
    model.dataset_rows[1]["enabled"] = True
    model.sync_dataset_config()
    check("之后逐行改「启用」照常生效，不会被先前的选择改回",
          model.collect()["datasets"] == ["a", "b"]
          and model.get("active_fluorophore") == "")
    A.MainWindow.select_fluorophore(win, "")
    check("选「全部」：每行都勾上",
          all(r["enabled"] for r in model.dataset_rows) and "全部启用" in log[-1], str(log))
    model.apply({"active_fluorophore": "RZ", "_dataset_rows": rows()})
    model.sync_dataset_config()
    check("载入设置：按载入的「启用」显示，存下的旧值不再改勾选",
          model.get("active_fluorophore") == ""
          and [r["enabled"] for r in model.dataset_rows] == [True, True, False])

    page = DataPage(model)
    page.set_fluorophores(["Cy5", "RZ"], "")
    check("下拉框第一项是「全部」，启用多种分子时显示它",
          [page.fluorophore.itemText(i) for i in range(page.fluorophore.count())]
          == ["全部", "Cy5", "RZ"] and page.fluorophore.currentText() == "全部")
    heard = []
    page.fluorophore_selected.connect(heard.append)
    page.set_fluorophores(["Cy5", "RZ"], "Cy5")
    page.fluorophore.setCurrentText("RZ")
    check("重画与程序改显示都不算选择（不会重新改勾选）", heard == [], str(heard))
    page.fluorophore.textActivated.emit("Cy5")
    page.fluorophore.textActivated.emit("全部")
    check_equal("手动选分子发出它的名字，选「全部」发出空", heard, ["Cy5", ""])


def test_exposure_per_dataset_d052():
    """Each movie's own exposure (D-052): shown per row, carried into the run
    config, the panel's exp_time only for movies that record none, and a
    reminder -- never a block -- when the enabled ones differ."""
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    from safi_qt.panels.data import DataPage

    model = Model()
    model.set("exp_time", "0.05")
    model.set("start", "0")
    model.set("stop", "1000")
    model.dataset_rows = [
        {"enabled": True, "name": "pbs001", "path": "p", "role": "control",
         "concentration_nm": 0.0, "exp_time": 0.05},
        {"enabled": True, "name": "rz100", "path": "r", "role": "sample",
         "concentration_nm": 100.0, "exp_time": 0.1, "reference": True}]
    model.sync_dataset_config()
    cfg = model.collect()
    check_equal("运行配置带上每部影片的曝光", cfg["dataset_exp_time"], "pbs001=0.05;rz100=0.1")
    text, tone = model.exposure_note()
    check("曝光不同只提醒：写明两组，提醒放在一起比较要谨慎",
          tone == "warn" and "50 ms：pbs001" in text and "100 ms：rz100" in text
          and "谨慎" in text, text)
    check("曝光不同不拦运行", not any("曝光" in e for e in model.validate(cfg)),
          str(model.validate(cfg)))
    check("帧数说明给出两个时长", "约 50.0–100.0 秒（各数据集曝光不同）" in model.frame_note()[0],
          model.frame_note()[0])

    page = DataPage(model)
    page.set_rows(model.dataset_rows)
    check("表里「曝光」列写每部影片的值",
          [page.table.topLevelItem(i).text(12) for i in range(2)] == ["50 ms", "100 ms"])

    model.dataset_rows[0]["enabled"] = False
    model.sync_dataset_config()
    text, tone = model.exposure_note()
    check("只剩 100 ms 的：按影片记录，并说明面板值只给没有记录的用",
          tone == "ok" and "按影片记录：100 ms" in text and "只给没有记录的影片用" in text, text)
    model.dataset_rows[0]["enabled"] = True
    model.dataset_rows[1]["exp_time"] = None
    model.sync_dataset_config()
    check("没有记录的影片按面板值，配置里不写它",
          model.collect()["dataset_exp_time"] == "pbs001=0.05"
          and "1 个影片没有记录" in model.exposure_note()[0], model.exposure_note()[0])
    page.set_rows(model.dataset_rows)
    check("表里没有记录的写「按面板」", page.table.topLevelItem(1).text(12) == "按面板")
    old = {"enabled": True, "name": "old", "path": "nowhere", "role": "sample",
           "concentration_nm": 1.0}
    model.dataset_rows = [old]
    model.sync_dataset_config()
    check("旧参数文件的行（没有 exp_time）读影片一次，读不到记为没有",
          "exp_time" in old and old["exp_time"] is None)


def test_pixel_follows_movie():
    """The pixel size follows what the movies record and says when it differs.

    The operator's 10-30 movies record 160 nm (Ti2 zoom 1.0x) while the panel
    held 166.7, and 10-24's were analysed with 106.4 (D-043).
    """
    from types import SimpleNamespace

    from PIL import Image, TiffImagePlugin
    from PySide6.QtWidgets import QApplication
    from safi_qt import app as A
    from safi_qt.panels.data import DataPage

    def rows(*pixels):
        return [{"enabled": True, "name": f"m{i}", "path": f"m{i}",
                 "pixel_nm": nm} for i, nm in enumerate(pixels)]

    model = Model()
    # the 1.5x calibration against 1.0x movies (the default is 160 since D-050)
    model.set("pixel_nm", "106.4")
    model.dataset_rows = rows(160.0, 160.0)
    check_equal("106.4 against 160 movies",
                model.pixel_check()["status"], "differs")
    check_equal("following takes the movies' value",
                model.follow_movie_pixel(), "跟随影片记录改为 160 nm（原来 106.4 nm）")
    check_equal("... as the pixel size", model.get("pixel_nm"), "160.0")
    check_equal("then they agree", model.pixel_check()["status"], "match")
    signature = model.run_signature()
    model.set("pixel_from_movie", "0")
    check_equal("the follow switch is not part of the step signature",
                model.run_signature(), signature)

    model.set("pixel_nm", "166.7")
    model.note_pixel_edit()
    check_equal("a typed value stays", model.follow_movie_pixel(), "")
    # D-068: the movies' 160 is what each dataset runs at; 166.7 is for
    # movies without a record
    check_equal("... and is flagged", model.pixel_note(),
                ("手动输入；各数据集按影片记录的 160 nm 分析；这里填的 166.7 nm，相差 4.2%"
                 "只给没有记录的影片用", "warn"))
    check_equal("... and the run gives every dataset the movies' 160",
                model.pixel_overrides(), "m0=160;m1=160")

    model.dataset_rows = rows(106.66666666666667)
    model.set("pixel_nm", "106.4")
    model.set("pixel_from_movie", "1")
    check_equal("measured 106.4 and recorded 106.7 are one calibration",
                model.pixel_check()["status"], "match")
    check_equal("so following leaves 106.4 (and its 1a results) alone",
                (model.follow_movie_pixel(), model.get("pixel_nm")), ("", "106.4"))

    model.dataset_rows = rows(160.0, 106.66666666666667)
    check_equal("one batch, two zooms", model.pixel_check()["groups"],
                {160.0: ["m0"], 106.7: ["m1"]})
    check_equal("no one value is taken for it", model.follow_movie_pixel(), "")
    check("the note lists both", "160 nm：m0" in model.pixel_note()[0]
          and "106.7 nm：m1" in model.pixel_note()[0], model.pixel_note()[0])
    model.dataset_rows[1]["enabled"] = False
    check_equal("disabling one group leaves the other to follow",
                model.follow_movie_pixel(), "跟随影片记录改为 160 nm（原来 106.4 nm）")

    model.dataset_rows = rows(None)
    check_equal("a movie without a record leaves the value as typed",
                model.pixel_check()["status"], "none")

    old = {"pixel_nm": 166.7, "_dataset_rows": rows(160.0)}
    legacy = Model()
    legacy.apply(old)
    check_equal("an old document's typed 166.7 is kept, not followed",
                (legacy.get("pixel_nm"), legacy.flag("pixel_from_movie")),
                ("166.7", False))
    legacy.apply(dict(old, pixel_nm=160.0))
    check("an old document that already agrees follows",
          legacy.flag("pixel_from_movie"))

    with tempfile.TemporaryDirectory() as tmp:
        os.makedirs(os.path.join(tmp, "movie"))
        tags = TiffImagePlugin.ImageFileDirectory_v2()
        tags[65326] = 0.16
        Image.new("I;16", (8, 6)).save(os.path.join(tmp, "movie", "t000001.tif"),
                                       tiffinfo=tags)
        model.set("src", tmp)
        model.dataset_rows = [{"enabled": True, "name": "movie", "path": "movie"}]
        check_equal("a row from before scans recorded it is not read for the note",
                    model.pixel_check()["status"], "none")
        check_equal("... but is read before a run",
                    model.pixel_check(read=True)["groups"], {160.0: ["movie"]})

    # the page: a typed value unticks following; the button takes the movie's
    app = QApplication.instance() or QApplication([])
    model = Model()
    model.set("pixel_nm", "106.4")
    model.dataset_rows = rows(160.0)
    page = DataPage(model)
    page.refresh()
    check("the page offers the movie's value",
          not page.pixel_adopt.isHidden() and page.pixel_adopt.text() == "用影片的 160 nm")
    page.pixel_nm.textEdited.emit("150")
    check("typing a pixel size unticks following",
          model.get("pixel_nm") == "150" and not page.pixel_follow.isChecked())
    asked = []
    page.pixel_follow_requested.connect(lambda: asked.append(True))
    page.pixel_follow.setChecked(True)
    check("ticking it asks to follow", asked == [True])
    stub = SimpleNamespace(model=model, data=page, log=lambda _text: None)
    A.MainWindow.adopt_movie_pixel(stub)
    check("the button takes 160 and follows again",
          model.get("pixel_nm") == "160.0" and model.flag("pixel_from_movie")
          and page.pixel_adopt.isHidden())

    # a run stops when the operator does not confirm the pixel size
    model.set("pixel_nm", "166.7")
    started = []
    run_stub = SimpleNamespace(
        model=model, shell=SimpleNamespace(console=None),
        runner=SimpleNamespace(busy=False, start=lambda *a: started.append(a)),
        _confirm_pixel=lambda: False,
        _ensure_xcorr_rois=lambda _s: started.append("went on") or False)
    A.MainWindow.run(run_stub, ["step3a_detect.py"])
    check("cancelling at the pixel question starts nothing", not started, str(started))
    page.deleteLater()
    del app


def test_flag_note_counts():
    model = Model()
    flags = ["use_sigma", "use_err", "use_int"]
    for flag in flags:
        model.set(flag, "1")
    check_equal("all live", model.flag_note(flags), ("3/3 条生效", "dim"))
    model.set("use_int", "0")
    check_equal("some live", model.flag_note(flags), ("2/3 条生效", "warn"))
    for flag in flags:
        model.set(flag, "0")
    check_equal("none live tone", model.flag_note(flags)[1], "err")


# --------------------------------------------------------------- step reorder
def test_step_reorder_preserves_contract():
    # Script names and the step1..step9 result keys may not be renumbered --
    # safi_store.result_dir and every output directory already on disk key
    # off them.
    phase_scripts = [s for phase in ST.PHASES for s in phase.scripts]
    check_equal("phases cover every step once, in run order",
                phase_scripts, ST.SCRIPTS)
    check("every step has a legacy tag",
          all(s.legacy for s in ST.STEPS))
    orders = [s.order for s in ST.STEPS]
    check("display numbers are unique", len(set(orders)) == len(orders))


def test_step_command_rejects_unknown():
    try:
        ST.step_command("step99_nope.py")
    except ValueError:
        check("unknown step rejected", True)
    else:
        check("unknown step rejected", False)
    check("known step accepted",
          ST.step_command("step1_survey.py")[-1] == "step1_survey.py")


# ------------------------------------------------- equivalence with tkinter
def test_binding_round_trip():
    from PySide6.QtWidgets import QApplication, QCheckBox, QComboBox, QLineEdit
    from safi_qt.binding import Var, bind_check, bind_combo, bind_text

    app = QApplication.instance() or QApplication([])

    var = Var("6.2", name="k")
    edit = bind_text(var, QLineEdit())
    check_equal("line edit shows the value", edit.text(), "6.2")
    var.set("7.0")
    check_equal("var -> widget", edit.text(), "7.0")
    edit.setText("8.0")
    edit.textEdited.emit("8.0")
    check_equal("widget -> var", var.get(), "8.0")

    flag = Var("0", name="use_seg")
    box = bind_check(flag, QCheckBox())
    check("checkbox starts off", not box.isChecked())
    flag.set("1")
    check("var -> checkbox", box.isChecked())
    box.setChecked(False)
    check_equal("checkbox -> var", flag.get(), "0")

    # the label/value split is the fix for the bug where a sync overwrote the
    # shown label with the bare config key
    mode = Var("kstd", name="th_mode")
    combo = bind_combo(mode, QComboBox(),
                       (("kstd", "kstd · mean + k×标准差"),
                        ("abs", "abs · mean + 固定计数")))
    check_equal("combo shows the label", combo.currentText(),
                "kstd · mean + k×标准差")
    check_equal("combo stores the key", mode.get(), "kstd")
    combo.setCurrentIndex(1)
    check_equal("combo -> var stores key", mode.get(), "abs")
    mode.set("kstd")
    check_equal("var -> combo restores label", combo.currentText(),
                "kstd · mean + k×标准差")
    del app


def test_pages_build_offscreen():
    """Every page must construct without a display and without overlapping."""
    from PySide6.QtWidgets import QApplication
    from safi_qt import theme, widgets
    from safi_qt.panels.analysis import AnalysisPage
    from safi_qt.panels.data import DataPage
    from safi_qt.panels.detect import DetectPage
    from safi_qt.panels.filter_page import FilterPage
    from safi_qt.panels.particles import ParticlesPage
    from safi_qt.panels.run import RunPage

    app = QApplication.instance() or QApplication([])
    app.setStyleSheet(theme.stylesheet("light"))
    widgets.set_palette("light")

    model = Model()
    for name, factory in (("data", DataPage), ("detect", DetectPage),
                          ("filter", FilterPage), ("particles", ParticlesPage),
                          ("analysis", AnalysisPage), ("run", RunPage)):
        try:
            page = factory(model)
            # the app's minimum window is 1120 px wide and the rail takes 196,
            # so this is the narrowest viewport a page ever gets
            page.resize(1120 - 196, 860)
            page.show()
            app.processEvents()
            check(f"{name} page builds", True)
            # The horizontal scrollbar is switched off, so anything wider than
            # the viewport is unreachable rather than scrollable. minimumSize-
            # Hint is the real floor: a word-wrapped label's sizeHint reports
            # its *unwrapped* width and would fail every page here.
            body = page.scroll.widget()
            floor = body.minimumSizeHint().width()
            check(f"{name} page fits the narrowest viewport",
                  floor <= page.scroll.viewport().width(),
                  f"needs {floor} px, viewport is "
                  f"{page.scroll.viewport().width()} px")
            page.hide()
            page.deleteLater()
        except Exception as exc:
            check(f"{name} page builds", False, f"{type(exc).__name__}: {exc}")
    del app


def test_both_themes_generate():
    from safi_qt import theme
    import re
    for mode in ("light", "dark"):
        qss = theme.stylesheet(mode)
        check(f"{mode} stylesheet non-empty", len(qss) > 4000)
        check(f"{mode} has no unresolved placeholders",
              not re.findall(r"\{[a-z_]+\}", qss))
        bad = [c for c in re.findall(r"#[0-9a-zA-Z]+", qss)
               if not re.fullmatch(r"#([0-9a-fA-F]{3}|[0-9a-fA-F]{6})", c)
               and not re.fullmatch(r"#[A-Za-z][A-Za-z0-9_]*", c)]
        check(f"{mode} colours well formed", not bad, str(bad))


# ------------------------------------------------------ upstream inheritance
def test_regional_state_round_trip():
    from safi_qt import regional_flow
    model = Model()
    check_equal("empty state", regional_flow.state(model), {})
    regional_flow.set_state(model, {"reference_dataset": "A",
                                    "reference_rois": []})
    check_equal("state stores and reads back",
                regional_flow.state(model)["reference_dataset"], "A")
    # a malformed blob must read as empty rather than raise mid-render
    model.set("regional_roi_state", "{not json")
    check_equal("malformed state reads empty", regional_flow.state(model), {})


def test_regional_note_flags_stale():
    from safi_qt import regional_flow
    model = Model()
    regional_flow.set_state(model, {"reference_confirmed": False})
    check_equal("stale note", regional_flow.note(model),
                regional_flow.STALE_NOTE)
    regional_flow.set_state(model, {"reference_confirmed": True})
    check_equal("ready note", regional_flow.note(model),
                regional_flow.READY_NOTE)


def test_regional_map_requires_reference():
    from safi_qt import regional_flow
    from safi_qt.drift_flow import FlowError

    model = Model()

    class Stub:
        def resolve_regional(self, cfg):
            return cfg, {"reference_dataset": "A", "densities": {},
                         "registration": {}, "source": "s", "pixel_nm": 100.0}

    try:
        regional_flow.map_to_all(model, Stub())
    except FlowError as exc:
        check("mapping without a reference refuses",
              "参考 ROI" in exc.title, exc.title)
    else:
        check("mapping without a reference refuses", False)


def test_regional_reorder_rejects_broken_state():
    from safi_qt import regional_flow
    from safi_qt.drift_flow import FlowError
    model = Model()
    regional_flow.set_state(model, {
        "reference_rois": [{"id": 0, "name": "a"}, {"id": 1, "name": "b"}],
        # the per-dataset rows disagree with the reference, so a swap would
        # silently re-pair coordinates with the wrong identity
        "datasets": {"A": {"auto_rois": [{"id": 0, "name": "a"}],
                           "final_rois": [{"id": 0, "name": "a"}]}},
    })
    try:
        regional_flow.move_roi(model, 0, 1)
    except FlowError as exc:
        check("incomplete ROI order refuses to reorder",
              "无法重排" in exc.title, exc.title)
    else:
        check("incomplete ROI order refuses to reorder", False)


def test_regional_reorder_swaps_consistently():
    from safi_qt import regional_flow
    model = Model()
    rois = [{"id": 0, "name": "a"}, {"id": 1, "name": "b"}]
    regional_flow.set_state(model, {
        "reference_rois": [dict(r) for r in rois],
        "datasets": {"A": {"auto_rois": [dict(r) for r in rois],
                           "final_rois": [dict(r) for r in rois]}},
    })
    check("reorder succeeds", regional_flow.move_roi(model, 0, 1))
    state = regional_flow.state(model)
    order = [r["id"] for r in state["reference_rois"]]
    check_equal("reference order swapped", order, [1, 0])
    for key in ("auto_rois", "final_rois"):
        check_equal(f"{key} follows the reference",
                    [r["id"] for r in state["datasets"]["A"][key]], [1, 0])


# -------------------------------------------------------------- drift flow
def test_drift_status_wording():
    from safi_qt import drift_flow
    model = Model()
    model.set("drift_coords_by_dataset", "{}")
    model.set("drift_coords", "")
    check_equal("no markers at all", drift_flow.marker_status(model, "A")[1],
                "留空时自动标点")

    model.set("drift_coords", "10,10, 20,20")
    check_equal("legacy shared list", drift_flow.marker_status(model, "A")[1],
                "旧版统一坐标")

    drift_flow.store_markers(model, "A", [(10.0, 10.0), (20.0, 20.0)])
    check_equal("marked for this dataset",
                drift_flow.marker_status(model, "A")[1], "已单独标记")
    check_equal("marker count follows", model.get("drift_markers"), "2")
    # another dataset in a config that has per-dataset markers must not fall
    # back to the shared list -- that is the silently-wrong case
    check_equal("sibling dataset is unmarked",
                drift_flow.marker_status(model, "B")[1], "未标记，运行前会拦下")

    drift_flow.clear_markers(model, "A")
    check_equal("cleared markers", drift_flow.marker_status(model, "A")[1],
                "留空时自动标点")


def test_xcorr_status_needs_three():
    from safi_qt import drift_flow
    model = Model()
    model.set("drift_xcorr_rois_by_dataset", "{}")
    check_equal("no ROIs", drift_flow.xcorr_status(model, "A")[1],
                "未确认，运行 1b 前会先请你选")
    model.set("drift_xcorr_rois_by_dataset",
              '{"A": [[10, 10], [40, 40]]}')      # only two
    check_equal("two ROIs is not enough",
                drift_flow.xcorr_status(model, "A")[1],
                "未确认，运行 1b 前会先请你选")
    model.set("drift_xcorr_rois_by_dataset",
              '{"A": [[10, 10], [40, 40], [70, 70]]}')
    coords, note, _tone = drift_flow.xcorr_status(model, "A")
    check("three ROIs are listed", "10,10" in coords, coords)
    check_equal("three ROIs await a shape check", note,
                "已设定三区域，待读取影片验证")


# -------------------------------------------------------------- dialogs
def test_dialogs_build_offscreen():
    from PySide6.QtWidgets import QApplication
    from safi_qt import theme, widgets
    app = QApplication.instance() or QApplication([])
    app.setStyleSheet(theme.stylesheet("light"))
    widgets.set_palette("light")

    from safi_qt.dialogs.dataset_editor import DatasetEditor
    from safi_qt.dialogs.figure_viewer import FigureViewer
    from safi_qt.dialogs.marker_picker import MarkerPicker, to_pixmap
    from safi_qt.dialogs.particle_editor import ParticleEditor
    from safi_qt.dialogs.roi_editor import RotatedROIEditor

    rng = np.random.default_rng(0)
    image = rng.random((128, 128)) * 1000

    pixmap, scale = to_pixmap(image, 240)
    check("projection renders to a pixmap", not pixmap.isNull())
    check("pixmap scale is sane", 0 < scale <= 2, str(scale))

    picker = MarkerPicker(image, [(10.0, 10.0)], 2)
    check("marker picker builds", picker.points == [(10.0, 10.0)])
    check("marker picker accepts one point", picker._valid())
    picker.deleteLater()

    roi_picker = MarkerPicker(image, [(10.0, 10.0)], box_size=32,
                              required_count=3)
    check("xcorr picker rejects one point", not roi_picker._valid())
    roi_picker.deleteLater()

    editor = ParticleEditor(image, [[10, 10], [40, 40]], "src", 106.4)
    check_equal("particle ids assigned once", editor.ids, [0, 1])
    editor.toggle_point(0)
    check("exclusion keeps the row", len(editor.points) == 2)
    check("exclusion is recorded", not editor.included[0])
    editor.add_point(70, 70)
    check_equal("new particle gets a fresh id", editor.ids, [0, 1, 2])
    editor.deleteLater()

    roi = RotatedROIEditor(image, pixel_nm=106.4)
    added = roi.add_roi([64, 64], 32, 16, 0.0)
    # ids start at 1 in an empty editor: _next_id is max(ids + [0]) + 1, the
    # tkinter editor's behaviour, kept so a reopened master keeps its numbers
    check_equal("ROI added with an id", added["id"], 1)
    check_equal("adding selects it", roi.selected_id, 1)
    roi.undo()
    check("undo removes it", not roi.rois)
    check_equal("undo clears the selection", roi.selected_id, None)
    roi.redo()
    check("redo restores it", len(roi.rois) == 1)
    # a selection naming a deleted ROI must read as no selection, not raise
    roi.selected_id = 999
    roi._refresh()
    check_equal("stale selection is dropped", roi.selected_id, None)
    roi.deleteLater()

    geometry_only = RotatedROIEditor(image, initial={"rois": [added]},
                                     geometry_only=True)
    try:
        geometry_only.add_roi([10, 10], 8, 8)
    except ValueError:
        check("geometry-only editor refuses to add", True)
    else:
        check("geometry-only editor refuses to add", False)
    geometry_only.deleteLater()


    row = {"name": "A", "path": "A", "concentration_nm": 100.0,
           "role": "sample", "fluorophore": "RZ", "threshold_k": None}
    form = DatasetEditor(dict(row))
    check_equal("dataset form shows the name", form.name.text(), "A")

    form.concentration.setText("nonsense")
    parsed, error = form.validate()
    check("non-numeric concentration rejected", parsed is None)
    check_equal("concentration error names the field", error[0], "浓度有误")

    form.concentration.setText("50")
    form.name.setText("   ")
    parsed, error = form.validate()
    check("blank name rejected", parsed is None)

    form.name.setText("A")
    form.threshold.setText("5, 6, 7")
    parsed, error = form.validate()
    check_equal("sweep threshold kept as a list", parsed["threshold_k"],
                "5.0,6.0,7.0")
    check_equal("concentration parsed", parsed["concentration_nm"], 50.0)
    check_equal("role is the config value, not the label", parsed["role"],
                "sample")

    form.threshold.setText("")
    parsed, _error = form.validate()
    check("blank threshold inherits the global k",
          parsed["threshold_k"] is None)
    form.deleteLater()

    viewer = FigureViewer()
    viewer.add([])
    check("figure viewer tolerates an empty add", not viewer.paths)
    viewer.deleteLater()
    del app


def test_matlab_import_dialog():
    """The import dialog is level 3 of D-022: it asks, it does not invent.

    A directory whose BKinfo_combo.mat is missing must leave 导入 disabled with
    the reason shown, and typing the missing values in must re-enable it -- the
    verdict banner is the only place the user sees why the import is refused.
    """
    import tempfile
    from scipy.io import savemat
    from PySide6.QtWidgets import QApplication
    from safi_qt import theme, widgets
    from safi_qt.dialogs.matlab_import import MatlabImportDialog

    app = QApplication.instance() or QApplication([])
    app.setStyleSheet(theme.stylesheet("light"))
    widgets.set_palette("light")

    dialog = MatlabImportDialog("ds", 200, 106.4, 0.05)
    check("no directory -> 导入 disabled", not dialog.ok.isEnabled())
    check("no directory -> reason names the directory",
          "产物目录" in (dialog.validate()[1] or ""))

    rows = np.zeros((4, 20))
    rows[:, 11] = [1.0, 1.0, 2.0, 2.0]
    combo = np.empty((1, 1), dtype=object)
    combo[0, 0] = rows
    with tempfile.TemporaryDirectory() as tmp:
        savemat(os.path.join(tmp, "XYZ_all_combo.mat"),
                {"XYZ_all_combo": combo}, do_compression=True)
        dialog.folder.setText(tmp)
        check("s1 present, BKinfo absent -> still disabled",
              not dialog.ok.isEnabled())
        reason = dialog.validate()[1] or ""
        check("refusal explains why the last-event frame is not used",
              "分析帧数" in reason and "无事件帧" in reason, reason)
        check("scan reports which files exist",
              "✓ XYZ_all_combo.mat" in dialog.found.text()
              and "✗ BKinfo_combo.mat" in dialog.found.text(),
              dialog.found.text())

        dialog.frames.setText("4000")
        check("frames alone is not enough without k",
              not dialog.ok.isEnabled(), dialog.verdict.text())
        # 阈值 was not connected to the verdict at first, so the banner kept
        # showing the old reason after the field had been filled in
        dialog.thresholds.setText("5.8")
        check("filling frames and k enables 导入", dialog.ok.isEnabled(),
              dialog.verdict.text())
        args, error = dialog.validate()
        check("no error once resolved", error is None, str(error))
        check("caller values are passed through, not defaults",
              args["frames"] == 4000.0 and args["thresholds"] == [5.8],
              str(args))
        check("verdict states the observation window",
              "200" in dialog.verdict.text(), dialog.verdict.text())

        dialog.thresholds.setText("5.8, 6.0")
        check("k count must match the threshold columns",
              not dialog.ok.isEnabled()
              and "阈值列" in (dialog.validate()[1] or ""),
              str(dialog.validate()[1]))
        dialog.thresholds.setText("5.8")

        dialog.exp_time.setText("0")
        check("non-positive exposure is refused",
              not dialog.ok.isEnabled(), dialog.verdict.text())
        dialog.exp_time.setText("0.05")

        dialog.frames.setText("0")
        check("frames = 0 is refused, not treated as unknown",
              not dialog.ok.isEnabled(), dialog.verdict.text())
    dialog.deleteLater()


def test_ts_parameters_follow_the_selected_algorithm():
    """每个 ThunderSTORM 参数只在读它的那一档算法下可用。

    pipeline.build_filter / build_detector / build_estimator 各自只读本档的
    键，所以别档的字段改了也不影响运行。全部保持可编辑会让这张卡片读起来像
    29 项同等重要的设置。
    """
    from PySide6.QtWidgets import QApplication
    from safi_qt import theme, widgets
    from safi_qt.panels.detect import DetectPage

    app = QApplication.instance() or QApplication([])
    app.setStyleSheet(theme.stylesheet("light"))
    widgets.set_palette("light")

    model = Model()
    model.set("engine", "thunderstorm")
    page = DetectPage(model)

    expected = {
        "compound_wavelet": {"ts_wavelet_order_entry", "ts_wavelet_scale_entry"},
        "gaussian": {"ts_gauss_sigma_entry"},
        # 同一个字段被两档共用：按档逐个开关会让后写的那档把它关掉
        "lowered_gaussian": {"ts_gauss_sigma_entry"},
        "difference_of_gaussians": {"ts_dog_pair"},
        "difference_of_box": {"ts_dob_pair"},
        "box": {"ts_box_size_entry"},
        "median": {"ts_median_size_entry", "ts_median_pattern"},
        "empty": set(),
    }
    every = set().union(*expected.values())
    for choice, live in expected.items():
        model.set("ts_filter", choice)
        for name in sorted(every):
            want = name in live
            got = getattr(page, name).isEnabled()
            check(f"滤波器 {choice}: {name} {'可用' if want else '置灰'}",
                  got == want, f"实际 {got}")

    model.set("ts_filter", "compound_wavelet")
    for choice, live in (("local_maximum", {"ts_connectivity"}),
                         ("non_max_suppression", {"ts_nms_radius_entry"})):
        model.set("ts_detector", choice)
        for name in ("ts_connectivity", "ts_nms_radius_entry"):
            want = name in live
            check(f"检测器 {choice}: {name} {'可用' if want else '置灰'}",
                  getattr(page, name).isEnabled() == want)

    # Center of mass / Radial symmetry 不拟合 PSF 模型：build_estimator 的那
    # 两支直接返回 CentroidFitter()/RadialSymmetryFitter()，既不看拟合方法也
    # 不看 sigma，更不看拥挤场设置
    for choice, fitted in (("integrated_symmetric_gaussian", True),
                           ("elliptic_gaussian", True),
                           ("center_of_mass", False),
                           ("radial_symmetry", False)):
        model.set("ts_estimator", choice)
        for name in ("ts_method_combo", "ts_sigma_entry", "ts_mfa_check"):
            check(f"估计器 {choice}: {name} {'可用' if fitted else '置灰'}",
                  getattr(page, name).isEnabled() == fitted)
        # 拟合半径对每个估计器都生效，不能跟着一起置灰
        check(f"估计器 {choice}: 拟合半径始终可用",
              page.ts_radius_entry.isEnabled())

    model.set("ts_estimator", "integrated_symmetric_gaussian")
    model.set("ts_mfa_enabled", "0")
    check("未勾选拥挤场时 MFA 上限置灰",
          not page.ts_mfa_max_entry.isEnabled())
    model.set("ts_mfa_enabled", "1")
    check("勾选拥挤场后 MFA 上限可用", page.ts_mfa_max_entry.isEnabled())
    check("期望强度仍置灰（还要勾固定强度）",
          not page.ts_mfa_range_entry.isEnabled())
    model.set("ts_mfa_fixed_intensity", "1")
    check("两个都勾上后期望强度可用", page.ts_mfa_range_entry.isEnabled())

    # 置灰的行要说清楚原因，否则看起来像坏了
    model.set("ts_filter", "box")
    check("置灰的行带原因提示",
          "滤波器" in page.ts_gauss_sigma_entry.toolTip(),
          page.ts_gauss_sigma_entry.toolTip())
    # 标签和说明也要一起变灰，否则读起来像"适用，只是被锁住"
    row = page.ts_grid._rows[id(page.ts_gauss_sigma_entry)]
    item = page.ts_grid.grid.itemAtPosition(row, 0)
    check("整行（含标签）一起置灰",
          item is not None and not item.widget().isEnabled())
    page.deleteLater()


def test_validate_scopes_composition_to_the_steps_that_read_it():
    """阶段 1/2 的运行不该被"只能一种荧光分子"这类整体约束拦住。

    survey / detect / drift / filter 读不到 fluorophore、concentrations、
    dataset_structure、control_state、reference_dataset 中的任何一个；它们一次
    处理一个影片。拿这些规则拦住一次投影，是要求操作者满足一条这次运行根本不会
    查的约束。
    """
    model = Model()
    model.dataset_rows = [
        {"enabled": True, "name": "Cy5_1nM", "path": "Cy5_1nM",
         "role": "sample", "fluorophore": "Cy5", "concentration_nm": 1.0,
         "reference": True, "shape": (512, 512), "frames": 100},
        {"enabled": True, "name": "RZ_5nM", "path": "RZ_5nM",
         "role": "sample", "fluorophore": "RZ", "concentration_nm": 5.0,
         "reference": False, "shape": (512, 512), "frames": 100},
    ]
    model.reference_confirmed = True
    cfg = model.collect()

    def dye_error(scripts):
        return [m for m in model.validate(cfg, scripts) if "荧光分子" in m]

    check("阶段 1 单独运行不再因混合荧光分子被拦",
          not dye_error(["step1_survey.py"]))
    check("阶段 2 单独运行不再因混合荧光分子被拦",
          not dye_error(["step3a_detect.py", "step3b_drift.py",
                         "step3c_filter.py"]))
    # 只有"把多个数据集并成一个科学量"的步骤才需要单一染料：step8 把各浓度的
    # burst_rate 拟合成一条 Langmuir 等温线，支线 B 的四列重建跨浓度拼图。
    check("浓度拟合仍然要求单一荧光分子",
          bool(dye_error(["step8_concentration.py"])))
    check("区域超分辨仍然要求单一荧光分子",
          bool(dye_error(["step6_regional_recon.py"])))
    # 配准是几何操作——对齐视野，不关心视野里是哪种报告分子；动力学逐数据集出
    # 结果，step5 配的是样品与它自己的零浓度对照
    check("配准不再要求单一荧光分子",
          not dye_error(["step5_paired.py"]))
    check("动力学不再要求单一荧光分子",
          not dye_error(["step4_kinetics.py"]))
    # 混跑时只要有一个步骤并数据集，整个运行就要满足
    check("阶段 1 与浓度拟合一起跑时仍然要求",
          bool(dye_error(["step1_survey.py", "step8_concentration.py"])))
    check("阶段 1 与配准一起跑不要求",
          not dye_error(["step1_survey.py", "step5_paired.py"]))
    # 配准/动力学各自的组合规则（对照个数、配准参考）不受影响
    check("配准仍然校验对照与配准参考等组合规则",
          any("对照" in m or "配准参考" in m
              for m in model.validate(cfg, ["step5_paired.py"])))
    # 没说跑什么就按全量校验，不放行
    check("未指明步骤时保持全量校验", bool(dye_error(None)))
    # step3_configs 是另一条校验路径（每个 sweep 轮次各校验一次），此前没接
    # scripts，于是 run() 那边放行了它还会带着"Step3 第 n/m 轮"前缀再拦一次
    try:
        model.step3_configs(["step3_events.py"])
        swept = []
    except ValueError as exc:
        swept = [line for line in str(exc).splitlines() if "荧光分子" in line]
    check("sweep 路径也不再因混合荧光分子被拦", not swept, str(swept))
    # 与数据集本身有关的校验不受影响
    model.dataset_rows[0]["threshold_k"] = "-3"
    check("逐数据集校验（阈值 k）在阶段 1 也照常生效",
          any("阈值 k" in m
              for m in model.validate(cfg, ["step1_survey.py"])))


def test_mainwindow_satisfies_prompter():
    """MainWindow is what the resolver asks its questions through."""
    from safi_qt.app import MainWindow
    for name in ("error", "confirm", "log"):
        check(f"MainWindow.{name} exists", callable(getattr(MainWindow, name,
                                                            None)))
    check("choose_version is gone with the version selector",
          not hasattr(MainWindow, "choose_version"))
    for name in ("pick_markers", "pick_xcorr_rois", "edit_particle_master",
                 "edit_dataset", "import_matlab_product",
                 "edit_regional_reference",
                 "map_regional_rois", "adjust_regional_rois",
                 "accept_all_regional_auto", "show_figures", "open_mat"):
        check(f"MainWindow.{name} exists", callable(getattr(MainWindow, name,
                                                            None)))


def test_no_overlapping_controls():
    """The failure check_gui_layout.py existed to catch, in Qt form.

    Two widgets grid'd into the same cell stack on top of each other and one
    becomes invisible -- silently, with no error. Qt does the same thing
    tkinter did, and this port hit it once already (a readout label added on
    top of the prose label that add_prose had just put in that cell).
    """
    from PySide6.QtWidgets import (
        QApplication, QGridLayout, QLabel, QWidget,
    )
    from safi_qt import theme, widgets
    from safi_qt.model import Model
    from safi_qt.panels.analysis import AnalysisPage
    from safi_qt.panels.data import DataPage
    from safi_qt.panels.detect import DetectPage
    from safi_qt.panels.filter_page import FilterPage
    from safi_qt.panels.particles import ParticlesPage
    from safi_qt.panels.regional import RegionalPage
    from safi_qt.panels.run import RunPage

    app = QApplication.instance() or QApplication([])
    app.setStyleSheet(theme.stylesheet("light"))
    widgets.set_palette("light")
    model = Model()

    def grid_cells(widget, page_name):
        """No two items may claim the same grid cell, spans included."""
        layout = widget.layout()
        if not isinstance(layout, QGridLayout):
            return
        claims = {}
        for index in range(layout.count()):
            item = layout.itemAt(index)
            row, column, row_span, column_span = layout.getItemPosition(index)
            held = item.widget()
            name = (held.objectName() or type(held).__name__) if held else "layout"
            text = held.text() if isinstance(held, QLabel) else ""
            for r in range(row, row + max(row_span, 1)):
                for c in range(column, column + max(column_span, 1)):
                    if (r, c) in claims:
                        check(f"{page_name}: grid cell ({r},{c}) claimed twice",
                              False, f"{claims[(r, c)]} vs {name} {text!r}")
                    claims[(r, c)] = f"{name} {text!r}"

    def overlaps(a, b):
        ix = min(a.right(), b.right()) - max(a.left(), b.left())
        iy = min(a.bottom(), b.bottom()) - max(a.top(), b.top())
        return ix > 1 and iy > 1

    def siblings(widget, page_name):
        """Leaf siblings must not overlap in pixels."""
        kids = [c for c in widget.children()
                if isinstance(c, QWidget) and c.isVisible()
                and c.width() > 1 and c.height() > 1
                and not c.findChildren(QWidget)]
        for i, first in enumerate(kids):
            for second in kids[i + 1:]:
                if overlaps(first.geometry(), second.geometry()):
                    def describe(w):
                        return (f"{w.objectName() or type(w).__name__}"
                                + (f" {w.text()!r}" if isinstance(w, QLabel)
                                   else ""))
                    check(f"{page_name}: controls overlap", False,
                          f"{describe(first)} vs {describe(second)}")

    for name, factory in (("data", DataPage), ("detect", DetectPage),
                          ("filter", FilterPage), ("particles", ParticlesPage),
                          ("analysis", AnalysisPage),
                          ("regional", RegionalPage), ("run", RunPage)):
        page = factory(model)
        page.resize(1400, 900)
        page.show()
        app.processEvents()
        before = failed
        stack = [page]
        seen = set()
        while stack:
            widget = stack.pop()
            if id(widget) in seen:
                continue
            seen.add(id(widget))
            grid_cells(widget, name)
            siblings(widget, name)
            stack.extend(c for c in widget.children()
                         if isinstance(c, QWidget))
        if failed == before:
            passed_note = True          # noqa: F841 - readability only
            check(f"{name} page has no overlapping controls", True)
        page.hide()
        page.deleteLater()
    del app


def test_every_launch_path_is_declared():
    """Every clickable entry point must agree on which panel they open."""
    import inspect
    import safi_app

    def read(path):
        with open(path, encoding="utf-8") as fh:
            return fh.read()

    source = inspect.getsource(safi_app)
    check("safi_app opens the Qt panel by default",
          "run_panel()" in source)
    check("the retired tkinter panel is gone from the entry point",
          "--tk" not in source and "safi_gui" not in source)
    check("the duplicate launcher is gone",
          not os.path.exists(os.path.join(HERE, "safi_qt_app.py")))


def main():
    for test in (test_key_surface, test_collect_types,
                 test_dataset_enable_reaches_config, test_round_trip,
                 test_output_follows_scan,
                 test_validate_catches_bad_input,
                 test_unreadable_field_is_named, test_notes_are_pure,
                 test_pixel_note_derives_value, test_pixel_follows_movie,
                 test_1c_parameters_on_filter_page,
                 test_misplaced_fields_moved_and_greying_follows_the_code,
                 test_operator_calls_d050, test_fluorophore_pick_d051,
                 test_exposure_per_dataset_d052,
                 test_flag_note_counts,
                 test_step_reorder_preserves_contract,
                 test_step_command_rejects_unknown,
                 test_binding_round_trip, test_both_themes_generate,
                 test_regional_state_round_trip,
                 test_regional_note_flags_stale,
                 test_regional_map_requires_reference,
                 test_regional_reorder_rejects_broken_state,
                 test_regional_reorder_swaps_consistently,
                 test_drift_status_wording, test_xcorr_status_needs_three,
                 test_pages_build_offscreen, test_dialogs_build_offscreen,
                 test_matlab_import_dialog,
                 test_ts_parameters_follow_the_selected_algorithm,
                 test_validate_scopes_composition_to_the_steps_that_read_it,
                 test_no_overlapping_controls,
                 test_mainwindow_satisfies_prompter,
                 test_every_launch_path_is_declared):
        try:
            test()
        except Exception as exc:
            global failed
            failed += 1
            print(f"  FAIL {test.__name__} raised {type(exc).__name__}: {exc}")
    total = passed + failed
    print(f"{passed}/{total} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

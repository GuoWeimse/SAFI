"""The image analysis workbench's window (D-065).

* The side columns follow the rules confirmed on 2026-12-18: default widths
  by window width, drag limits, the 40 % cap, arrow keys, double click,
  collapse, the drawer below 1100 px, widths remembered and clamped again.
* A range control: the slider and the fields edit the same two values;
  "inf" at the top; a bad value is marked; off means no exclusions.
* The workbench with a stand-in worker: the draft follows the panel until
  edited, reaches it only on 「应用筛选」 (a sweep field asks first), can be
  reverted or reset; requests carry the dataset's own k and the ROI fields;
  frame 0 is requested; the density is asked for only when shown; a pick
  sends the layers shown; a failed recomputation leaves a stale bar that
  names the change in the new terms; a new experiment restarts the worker.
* Terms: new names with the old ones in brackets.
* In the main window, on the synthetic experiment with the real worker:
  the views, the shared run bar, the rail button, 「预览筛选结果…」, the
  header and flow links, numbers that match the worker's, apply, and no
  file written -- the operator's own QSettings untouched.
"""
from __future__ import annotations

import base64
import os
import sys
import tempfile
import time
from unittest.mock import patch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "tests"))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
from PySide6.QtCore import QEvent, QObject, QPointF, QSettings, Qt, Signal  # noqa: E402
from PySide6.QtGui import QKeyEvent, QMouseEvent  # noqa: E402
from PySide6.QtWidgets import QApplication, QLabel, QMessageBox, QWidget  # noqa: E402

app = QApplication.instance() or QApplication(sys.argv)

from safi_qt import model as M  # noqa: E402
from safi_qt import theme  # noqa: E402
from safi_qt.binding import Var  # noqa: E402
from safi_qt.workbench import panels as P  # noqa: E402
from safi_qt.workbench import view as V  # noqa: E402
from safi_qt.workbench.rangeparam import RangeParam  # noqa: E402

app.setStyleSheet(theme.stylesheet("light"))
passed = failed = 0


def check(name, condition, detail=""):
    global passed, failed
    if condition:
        passed += 1
    else:
        failed += 1
        print(f"  FAIL {name}" + (f": {detail}" if detail else ""))


def wait(pred, seconds=60):
    end = time.time() + seconds
    while time.time() < end:
        app.processEvents()
        if pred():
            return True
        time.sleep(0.02)
    return False


def mouse(widget, kind, x, button=Qt.LeftButton):
    pos = QPointF(x, widget.height() / 2)
    glob = QPointF(widget.mapToGlobal(pos.toPoint()))
    event = QMouseEvent(kind, pos, glob, button,
                        button if kind != QEvent.MouseButtonRelease else Qt.NoButton,
                        Qt.NoModifier)
    QApplication.sendEvent(widget, event)


def key(widget, code):
    QApplication.sendEvent(widget, QKeyEvent(QEvent.KeyPress, code, Qt.NoModifier))


# ------------------------------------------------------------------ columns
class Left(QWidget):
    def __init__(self):
        super().__init__()
        self.collapsed_calls = []

    def set_collapsed(self, on):
        self.collapsed_calls.append(on)


def make_panels(settings=None, width=1440):
    left, centre, right = Left(), QWidget(), QWidget()
    panels = P.SidePanels(left, centre, right, settings=settings)
    panels.resize(width, 800)
    panels.show()
    app.processEvents()
    return panels


def test_columns(tmp):
    panels = make_panels()
    table = {1920: (False, 200, 340, False), 1600: (False, 200, 340, False),
             1440: (False, 200, 312, False), 1366: (False, 200, 312, False),
             1365: (True, 64, 312, False), 1200: (True, 64, 312, False),
             1099: (True, 64, 312, True)}
    for width, want in table.items():
        check(f"{width} px 的默认宽度", panels.widths(width) == want,
              f"{panels.widths(width)} vs {want}")
    panels.user_right = 520
    check("右栏不超过窗口 40%", panels.widths(1200)[2] == 480 and panels.widths(1920)[2] == 520,
          f"{panels.widths(1200)} {panels.widths(1920)}")
    panels.user_right = None
    check("左栏实际宽度", panels.left.width() == 200 and panels.right.width() == 312,
          f"{panels.left.width()} {panels.right.width()}")

    divider = panels.left_divider
    x0 = divider.width() // 2
    mouse(divider, QEvent.MouseButtonPress, x0)
    mouse(divider, QEvent.MouseMove, x0 + 500)
    mouse(divider, QEvent.MouseButtonRelease, x0 + 500)
    check("左栏拖宽到上限 320", panels.left.width() == 320, str(panels.left.width()))
    mouse(divider, QEvent.MouseButtonPress, x0)
    mouse(divider, QEvent.MouseMove, x0 - 500)
    mouse(divider, QEvent.MouseButtonRelease, x0 - 500)
    check("左栏拖窄到下限 160", panels.left.width() == 160, str(panels.left.width()))
    divider.setFocus()
    key(divider, Qt.Key_Right)
    check("方向键 → 加 16 px", panels.left.width() == 176, str(panels.left.width()))
    key(divider, Qt.Key_Left)
    check("方向键 ← 减 16 px", panels.left.width() == 160)
    QApplication.sendEvent(divider, QMouseEvent(
        QEvent.MouseButtonDblClick, QPointF(x0, 5), QPointF(x0, 5), Qt.LeftButton,
        Qt.LeftButton, Qt.NoModifier))
    check("双击恢复默认 200", panels.left.width() == 200 and panels.user_left is None)

    right = panels.right_divider
    mouse(right, QEvent.MouseButtonPress, 3)
    mouse(right, QEvent.MouseMove, 3 - 100)
    mouse(right, QEvent.MouseButtonRelease, 3 - 100)
    check("右栏向左拖变宽", panels.right.width() == 412, str(panels.right.width()))
    right.setFocus()
    key(right, Qt.Key_Left)
    check("右栏方向键 ← 变宽 16", panels.right.width() == 428, str(panels.right.width()))

    panels.toggle_left()
    check("收起左栏 = 64 px 图标栏", panels.left.width() == 64
          and panels.left.collapsed_calls[-1] is True)
    mouse(divider, QEvent.MouseButtonPress, x0)
    mouse(divider, QEvent.MouseMove, x0 + 10)
    mouse(divider, QEvent.MouseButtonRelease, x0 + 10)
    check("收起后拖动分隔条 = 展开", not panels.collapsed and panels.left.width() >= 160)
    panels.toggle_left()
    panels.resize(1900, 800)
    app.processEvents()
    check("选了收起，宽窗口也保持收起", panels.collapsed)
    panels.toggle_left()

    panels.resize(1050, 700)
    app.processEvents()
    check("窄于 1100：参数面板成抽屉、默认收起", panels.in_drawer and not panels.right.isVisible()
          and not panels.right_divider.isVisible())
    panels.toggle_drawer()
    app.processEvents()
    geometry = panels.right.geometry()
    check("打开抽屉：贴在右边、整高", panels.right.isVisible()
          and geometry.right() == panels.width() - 1 and geometry.height() == panels.height(),
          str(geometry))
    check("抽屉宽度也按 40% 夹紧", panels.right.width() == 420, str(panels.right.width()))
    panels.resize(1440, 800)
    app.processEvents()
    check("变宽后抽屉回到右栏", not panels.in_drawer and panels.right.isVisible()
          and panels.row.indexOf(panels.right) == 4)
    check("拖过的宽度在窗口内保留", panels.right.width() == 428, str(panels.right.width()))
    panels.close()

    ini = os.path.join(tmp, "columns.ini")
    store = QSettings(ini, QSettings.IniFormat)
    first = make_panels(store)
    first.left_divider.setFocus()
    key(first.left_divider, Qt.Key_Right)
    key(first.left_divider, Qt.Key_Right)
    first.right_divider.setFocus()
    key(first.right_divider, Qt.Key_Left)
    store.sync()
    second = make_panels(QSettings(ini, QSettings.IniFormat))
    check("宽度记住了（重开后还原）", second.left.width() == 232 and second.right.width() == 328,
          f"{second.left.width()} {second.right.width()}")
    second.toggle_left()
    third = make_panels(QSettings(ini, QSettings.IniFormat))
    check("收起也记住了", third.collapsed)
    for widget in (first, second, third):
        widget.close()


# -------------------------------------------------------------- range control
def test_range():
    flag, lo, hi = Var("1", name="use_int"), Var("200", name="int_min"), Var("inf", name="int_max")
    control = RangeParam("荧光强度（int）", "tip", "counts", flag, lo, hi, log=True, open_top=True)
    control.resize(300, 200)
    control.show()
    hist = {"edges": list(np.geomspace(50, 50000, 65)), "all": [10] * 64,
            "others": [5] * 64, "log": True, "below": 0, "above": 0}
    control.set_distribution(hist)
    check("上限 inf：滑块在最右", control.slider.hi == 1.0)
    check("下限 200：对数轴上的位置", abs(control.slider.lo - np.log(4) / np.log(1000)) < 1e-6,
          str(control.slider.lo))
    lo.set("5000")
    check("改数值框：滑块跟着动", abs(control.slider.lo - np.log(100) / np.log(1000)) < 1e-6)
    control.slider.dragging = "hi"
    control.slider.moved.emit(control.slider.lo, 0.5)
    control.slider.dragging = None
    check("拖上限：数值框写入整齐的值", hi.get() == "1580", hi.get())
    check("拖上限不改下限", lo.get() == "5000")
    control.slider.dragging = "hi"
    control.slider.moved.emit(control.slider.lo, 1.0)
    control.slider.dragging = None
    check("拖到最右 = 不限（inf）", hi.get() == "inf")
    lo.set("abc")
    check("填错的值标红", control.lo_edit.property("invalid") == "true")
    lo.set("200")
    control.set_tally(1258, 312)
    check("本项排除的说法", control.cut.text() == "本项排除 1,258 个事件（只被它排除 312 个）",
          control.cut.text())
    flag.set("0")
    check("关掉：滑块和数值框不可用", not control.slider.isEnabled()
          and not control.lo_edit.isEnabled())
    check("关掉：说不排除", control.cut.text() == "未启用：本项不排除事件")
    control.close()


# ------------------------------------------------------------ with a stand-in
class FakeWorker(QObject):
    ready = Signal(dict)
    status = Signal(str)
    result = Signal(dict)
    failed = Signal(str)
    made = []

    def __init__(self, config, parent=None):
        super().__init__(parent)
        self.config = dict(config)
        self.is_ready = False
        self.inflight = None
        self.asked = []
        self.stopped = False
        FakeWorker.made.append(self)

    def start(self):
        self.is_ready = True
        self.ready.emit({"Rz_100nM": {"thresholds": [4.0, 6.0]},
                         "PBS": {"thresholds": []}})

    def busy(self):
        return self.inflight is not None

    def ask(self, request):
        if not self.is_ready or self.inflight is not None:
            return False
        self.inflight = request
        self.asked.append(request)
        return True

    def reply(self, message):
        self.inflight = None
        self.result.emit(message)

    def stop(self):
        self.stopped = True


def fake_view(n=40, shape=(32, 48)):
    rng = np.random.default_rng(1)
    pts = {}
    for name, count in (("flt_new", n), ("passed", 4), ("rejected", 9)):
        xyf = np.column_stack([rng.uniform(0, shape[1] - 1, count),
                               rng.uniform(0, shape[0] - 1, count),
                               rng.integers(0, 5, count)]).astype("<f4")
        pts[name] = base64.b64encode(xyf.tobytes()).decode("ascii")
    edges = list(np.linspace(80, 400, 65))
    hist = {"edges": edges, "all": [3] * 64, "others": [2] * 64, "log": False,
            "below": 0, "above": 0}
    return {"source": {"product": "fitted_Rz_100nM_th6.mat:1"}, "shape": list(shape),
            "pixel_nm": 160.0, "n_frames": 5, "start": 0, "frames": 5,
            "points": pts, "counts": {"flt_new": [n, n], "passed": [4, 4], "rejected": [9, 9]},
            "hist": {"sigma": hist, "err": dict(hist), "intensity": dict(hist, log=True)},
            "metrics": {"fitted": n + 13, "passed": n + 4, "flt_new": n, "pass_share": 0.8,
                        "err_x": 21.4, "tally": [["sigma", 7, 3], ["err", 2, 1]]},
            "rois": [], "mask_note": "", "has_mask": False, "drift": False,
            "reference": None}


def experiment_cfg(root):
    import workbench_fixture as fx
    settings = fx.settings_for(root)
    settings.update(datasets=["Rz_100nM", "PBS"], dataset_paths="Rz_100nM=Rz_100nM;PBS=PBS",
                    control="PBS", concentrations=[100.0, 0.0], dataset_k="Rz_100nM=6")
    return settings


def test_workbench(tmp):
    model = M.Model()
    root = os.path.join(tmp, "exp")
    os.makedirs(os.path.join(root, "Rz_100nM"))
    os.makedirs(os.path.join(root, "PBS"))
    model.apply(experiment_cfg(root))
    FakeWorker.made.clear()
    with patch.object(V, "PreviewWorker", FakeWorker):
        wb = V.Workbench(model, settings=QSettings(os.path.join(tmp, "wb.ini"),
                                                   QSettings.IniFormat))
        wb.resize(1440, 860)
        wb.show()
        wb.activate()
        app.processEvents()
        worker = FakeWorker.made[-1]
        check("激活时启动计算进程", worker is not None and wb.worker is worker)
        first = worker.asked[0] if worker.asked else {}
        check("第一个请求是 view", first.get("event") == "view", str(first)[:200])
        check("用数据集自己的 k（6）", first.get("k") == 6.0, str(first.get("k")))
        check("默认数据集是有 1a 结果的那个", first.get("dataset") == "Rz_100nM")
        check("第一次要参考图", first.get("reference") is True)
        check("定位结果页不要密度图", first.get("density") is False)
        check("请求带上区域字段", first["values"]["mask_whole_im"] is True
              and first["values"]["analysis_roi_index"] == 0)
        check("左栏列出启用的数据集", set(wb.left.dataset_buttons) == {"Rz_100nM", "PBS"})
        check("没有 1a 结果的数据集标灰",
              "没有检测定位（1a）结果" in wb.left.dataset_buttons["PBS"].toolTip())

        view = fake_view()
        worker.reply({"ok": True, "view": view})
        app.processEvents()
        check("统计条：检出（拟合）", wb.stats["fitted"].value_label.text() == "53")
        check("统计条：保留事件（flt_new）", wb.stats["flt_new"].value_label.text() == "40")
        check("统计条：定位误差中位", wb.stats["err"].value_label.text() == "21 nm")
        check("通过率", wb.pass_rate.text() == "80.0%")
        check("σ 的本项排除来自结果", wb.ranges["sigma"].cut.text().startswith("本项排除 7 个"),
              wb.ranges["sigma"].cut.text())
        check("点图层有数据", wb.layers["flt_new"].available and len(wb.points["flt_new"]) == 40)
        check("没有 mask：参考图层不可用", not wb.layers["ref"].available)
        check("结果一致时没有过期提示", wb.stale_bar.isHidden())

        # the draft
        check("草稿 = 面板上的值", wb.vars["sigma_max"].get() == model.get("sigma_max"))
        model.set("sigma_max", "700")
        check("面板改了、草稿没改过：跟着变", wb.vars["sigma_max"].get() == "700")
        model.set("sigma_max", "500, 650")
        check("面板是多值扫描：草稿取最后一遍", wb.vars["sigma_max"].get() == "650")
        model.set("sigma_max", "700")
        wb.vars["sigma_max"].set("600")
        check("在这里改：记为未应用", wb.edited == {"sigma_max"}
              and wb.apply_button.text() == "应用筛选（1）" and wb.apply_button.isEnabled())
        check("未应用的改动用新名称（原名）", "斑点宽度 σ（sigma）上限" in wb.edit_note.text(),
              wb.edit_note.text())
        model.set("sigma_max", "720")
        check("改过的字段不再跟面板", wb.vars["sigma_max"].get() == "600")
        check("改动在应用前不进面板", model.get("sigma_max") == "720")

        # a failed recomputation leaves the stale bar, in the new terms
        wb.debounce.stop()
        wb.request_view()
        app.processEvents()
        worker.reply({"ok": False, "error": "测试：算不出来"})
        app.processEvents()
        check("重算失败：显示过期提示", wb.stale_bar.isVisible())
        check("过期提示说明哪里不同（新名称）", "斑点宽度 σ（sigma）上限" in wb.stale_text.text()
              and "Rz_100nM / th6 / 全图" in wb.stale_text.text(), wb.stale_text.text())
        check("过期提示带出错原因", "算不出来" in wb.stale_text.text())

        applied = []
        wb.applied.connect(applied.append)
        check("应用：写入面板", wb.apply() == ["sigma_max"] and model.get("sigma_max") == "600"
              and applied == [["sigma_max"]])
        check("应用后不再有未应用改动", not wb.edited and not wb.apply_button.isEnabled())
        model.set("sigma_max", "800, 900")
        wb.vars["sigma_max"].set("850")
        with patch.object(QMessageBox, "question", return_value=QMessageBox.No):
            check("覆盖多值扫描要先问，否就不写", wb.apply() == []
                  and model.get("sigma_max") == "800, 900")
        wb.revert()
        check("撤销：回到面板的值", wb.vars["sigma_max"].get() == "900" and not wb.edited)
        wb.restore_defaults()
        import safi_config as scfg
        check("恢复默认只改草稿", wb.vars["err_min"].get() == M.fmt(scfg.DEFAULTS["err_min"])
              and model.get("sigma_max") == "800, 900")
        wb.revert()

        # requests after the first
        app.processEvents()
        while worker.inflight is not None:
            worker.reply({"ok": True, "view": fake_view()})
            app.processEvents()
        worker.asked.clear()
        wb.set_tab("raw")
        app.processEvents()
        frame = next((r for r in worker.asked if r.get("event") == "frame"), None)
        check("原始图像：请求第 0 帧（0 也要发）", frame is not None and frame["index"] == 0,
              str(worker.asked)[:200])
        png = base64.b64encode(_grey_png((32, 48))).decode("ascii")
        worker.reply({"ok": True, "frame": {"dataset": "Rz_100nM", "index": 0, "frames": 5,
                                            "levels": [0, 1], "image": png}})
        app.processEvents()
        check("帧导航显示帧数", wb.frame_label.text() == "1 / 5" and wb.frame_bar.isVisible())
        check("本帧的定位圈出", wb.layers["frame_kept"].available)
        wb.step_frame(1)
        app.processEvents()
        check("下一帧", worker.asked[-1].get("event") == "frame" and worker.asked[-1]["index"] == 1)
        worker.reply({"ok": True, "frame": {"dataset": "Rz_100nM", "index": 1, "frames": 5,
                                            "levels": [0, 1], "image": png}})
        app.processEvents()
        worker.asked.clear()
        wb.set_tab("density")
        app.processEvents()
        check("密度图页：要密度", worker.asked and worker.asked[-1].get("density") is True,
              str(worker.asked)[:200])
        worker.reply({"ok": True, "view": dict(fake_view(), density={
            "image": base64.b64encode(_grey_png((64, 96), rgba=True)).decode("ascii"),
            "up": 2, "vmax": 1.0})})
        app.processEvents()
        check("密度图层有数据、按 1/2 缩放", wb.layers["density"].available
              and abs(wb.layers["density"].item.scale() - 0.5) < 1e-9)
        wb.set_tab("recon")
        check("重建图在本地算出", wb.layers["recon"].available)
        wb.set_tab("loc")
        worker.asked.clear()
        wb.tools["inspect"].click()
        wb._picked(10.0, 12.0)
        app.processEvents()
        pick = worker.asked[-1] if worker.asked else {}
        check("点选请求带上显示中的图层", pick.get("event") == "pick"
              and pick.get("layers") == ["flt_new"] and pick.get("x") == 10.0, str(pick)[:200])
        worker.reply({"ok": True, "pick": {
            "index": 17, "distance_px": 0.3, "passed": False, "flt_new": False,
            "reasons": ["sigma", "err"], "source": {},
            "fields": {"frame": 2, "row": 12.1, "col": 9.8, "sigma_x_nm": 420.0,
                       "sigma_y_nm": 400.0, "err_x_nm": 30.0, "err_y_nm": 31.0,
                       "intensity": 900.0, "r2": 0.9}}})
        app.processEvents()
        check("事件卡片：完整身份", wb.area.card.isVisible() and
              wb.area.card_title.text() == "Rz_100nM / th6 / 全图 / Event-000017",
              wb.area.card_title.text())
        check("事件卡片：被排除的条件用新名称", "斑点宽度 σ（sigma）" in wb.area.card_state.text()
              and "定位误差（err）" in wb.area.card_state.text(), wb.area.card_state.text())
        wb.area.fit_button.click()
        app.processEvents()
        inspect = worker.asked[-1]
        check("拟合与残差：按列表那条核对", inspect.get("event") == "inspect"
              and inspect.get("index") == 17 and inspect["expect"]["frame"] == 2)
        worker.reply({"ok": False, "error": "读不到影片"})
        app.processEvents()
        check("拟合读取出错：画布上提示，不弹窗", wb.area.busy.isVisible()
              and "读取拟合出错：读不到影片" in wb.area.busy.text(), wb.area.busy.text())

        # terms
        texts = " ".join(w.text() for w in wb.findChildren(QLabel)) + " " + " ".join(
            b.name_label.text() for b in wb.left.flow_buttons.values())
        for term in ("检测定位（1a）", "漂移校正（1b）", "事件筛选（1c）", "颗粒配准（3）",
                     "颗粒动力学（4）", "检出（拟合）", "通过筛选（过筛）", "保留事件（flt_new）",
                     "分析区域（ROI）", "事件合并距离（Delta）"):
            check(f"术语：{term}", term in texts)
        check("术语：范围控件", [c.check.text() for c in wb.ranges.values()] ==
              ["斑点宽度 σ（sigma）", "定位误差（err）", "荧光强度（int）"])
        check("术语：图层", {wb.layers[k].name for k in ("ref", "flt_new", "roi")} ==
              {"光学参考图（mask）", "保留事件（flt_new）", "分析区域（ROI）"})

        # quick mode, columns
        wb.set_quick(True)
        check("快速分析：收起高级筛选等", wb.folds["advanced"].isHidden()
              and not wb.quick_note.isHidden())
        wb.set_quick(False)
        check("专业分析：全部显示", not wb.folds["advanced"].isHidden())
        wb.left.collapse_button.click()
        check("左栏底部按钮收起左栏", wb.panels.collapsed and wb.left.collapsed)
        wb.left.collapse_button.click()
        for width, more, tally in ((1120, True, False), (1440, False, False), (1920, False, True)):
            wb.resize(width, 860)
            app.processEvents()
            check(f"{width} px：次要工具{'收进「更多」' if more else '都在'}",
                  wb.more.isVisible() == more and wb.tools["measure"].isVisible() != more)
            check(f"{width} px：各条件独自排除{'显示' if tally else '收起'}",
                  wb.tally.isVisible() == tally)
        wb.resize(1050, 700)
        app.processEvents()
        check("窄于 1100：工具栏有「参数」按钮", wb.drawer_button.isVisible()
              and not wb.right.isVisible())
        wb.drawer_button.click()
        app.processEvents()
        check("点「参数」打开抽屉，抽屉里有收起按钮", wb.right.isVisible()
              and wb.drawer_close.isVisible())
        wb.drawer_close.click()
        app.processEvents()
        check("抽屉里的收起按钮关上抽屉", not wb.right.isVisible())
        wb.resize(1440, 860)
        app.processEvents()

        # a panel setting the worker computes with: a new worker; a filter
        # value or an unchanged setting: the same one
        made = len(FakeWorker.made)
        model.set("err_max", "90")
        wb._watch()
        check("改筛选参数不重启计算进程", len(FakeWorker.made) == made)
        model.set("exp_time", "0.1")
        wb._watch()
        app.processEvents()
        check("改曝光等面板设置：重启计算进程（带新设置）", len(FakeWorker.made) == made + 1
              and abs(float(FakeWorker.made[-1].config["exp_time"]) - 0.1) < 1e-12,
              str(FakeWorker.made[-1].config.get("exp_time")))
        worker = FakeWorker.made[-1]
        # another experiment: a new worker
        os.makedirs(os.path.join(tmp, "exp2", "Rz_100nM"))
        model.set("src", os.path.join(tmp, "exp2"))
        wb._watch()
        app.processEvents()
        check("换实验：重启计算进程", len(FakeWorker.made) == made + 2 and worker.stopped
              and wb.worker is FakeWorker.made[-1])
        wb.shutdown()
        check("关闭：停掉计算进程", FakeWorker.made[-1].stopped)
        wb.close()


def _grey_png(shape, rgba=False):
    import io
    from PIL import Image
    data = np.zeros((*shape, 4) if rgba else shape, np.uint8)
    buf = io.BytesIO()
    Image.fromarray(data).save(buf, format="PNG")
    return buf.getvalue()


# --------------------------------------------------------------- the window
def test_window(tmp):
    import workbench_fixture as fx
    from test_filter_preview import snapshot
    from safi_qt import app as A
    root = os.path.join(tmp, "real")
    settings, runs = fx.build(root, thresholds=(4.0,))
    check("合成实验的 1a 正常结束", all(code == 0 for _k, code, _t in runs), str(runs)[-400:])
    operator = QSettings("SAFI", "panel")
    before_keys = sorted(operator.allKeys())
    before_files = snapshot(root)
    with patch.object(M, "SETTINGS", os.path.join(tmp, "none", "settings.json")), \
            patch.object(M, "RECENTS", os.path.join(tmp, "recents.json")), \
            patch.object(M, "STEP_STATUS", os.path.join(tmp, "status.json")), \
            patch.object(M, "RUNS_DIR", os.path.join(tmp, "runs")), \
            patch.object(A.MainWindow, "UI_SETTINGS",
                         QSettings(os.path.join(tmp, "ui.ini"), QSettings.IniFormat)):
        window = A.MainWindow()
        window.model.apply(settings)
        window.refresh_datasets()
        window.resize(1440, 900)
        window.show()
        app.processEvents()
        check("启动时是数据导入首页", window.shell.current_view() is window.experiment)
        window.shell.rail.workbench_button.click()
        app.processEvents()
        wb = window.workbench
        check("导轨按钮打开工作台", window.shell.current_view() is wb and wb.active)
        check("运行栏在工作台下面", window.shell.console.isVisible()
              and window.shell.console.run_btn.isVisible()
              and window.shell.console.stop_btn.isVisible())
        ok = wait(lambda: wb.view_data is not None and wb.inflight is None, 90)
        check("真实计算进程送回结果", ok, wb.failed)
        if ok:
            m = wb.view_data["metrics"]
            check("统计条与计算进程一致", wb.stats["flt_new"].value_label.text() == f"{m['flt_new']:,}"
                  and wb.stats["fitted"].value_label.text() == f"{m['fitted']:,}")
            check("参考图（mask）显示", wb.layers["ref"].available)
            check("三个范围控件都有分布", all(c.hist for c in wb.ranges.values()))
        wb.nav_buttons["实验"].click()
        app.processEvents()
        check("标题栏「实验」→ 数据导入首页", window.shell.current_view() is window.experiment
              and not wb.active)
        window.filters.preview_requested.emit()
        app.processEvents()
        check("「预览筛选结果…」打开工作台", window.shell.current_view() is wb)
        wb.nav_buttons["结果"].click()
        check("标题栏「结果」→ 结果页", window.shell.current_view() is window.results)
        window.open_workbench()
        wb.left.flow_buttons["step3a_detect.py"].click()
        check("流程「检测定位（1a）」→ 检测页", window.shell.stack.currentWidget() is window.detect)
        window.open_workbench()
        wait(lambda: wb.inflight is None and not wb._waiting(), 30)
        wb.vars["err_max"].set("50")
        logged = []
        with patch.object(window, "log", logged.append):
            wb.apply()
        check("应用后面板和事件筛选页是新值", window.model.get("err_max") == "50")
        check("应用写进日志（新名称）", logged and "定位误差（err）上限" in logged[-1], str(logged))
        wait(lambda: wb.inflight is None and not wb._waiting(), 30)
        window.workbench.shutdown()
        window.close()
    check("实验目录里什么都没写", snapshot(root) == before_files)
    check("没有写操作员的 QSettings", sorted(QSettings("SAFI", "panel").allKeys()) == before_keys,
          f"{before_keys} -> {sorted(QSettings('SAFI', 'panel').allKeys())}")


def main():
    with tempfile.TemporaryDirectory() as tmp:
        test_columns(tmp)
        test_range()
        test_workbench(tmp)
        test_window(tmp)
    total = passed + failed
    print(f"image analysis workbench UI (D-065): {passed}/{total} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

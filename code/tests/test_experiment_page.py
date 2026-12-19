"""The data import home page -- the 实验 workspace (D-066).

* Background reads: a movie's thumbnail is its mean over a few frames, fitted
  into the card; the 1a / 1c products already on disk are found by name.
* The page on a model: empty state; title, structure, rescan; the four
  calibration cards say where each value comes from (影片元数据 / 手动输入 /
  默认值) and turn red or amber when the movies disagree; the alerts carry
  their fixes (disable the odd pixel size, take the movies' pixel size, the
  structure the concentrations call for); dataset cards and their states;
  the selected dataset's 项目 / 值 / 来源; the buttons ask the window; the
  drawer in a narrow window.
* In the main window: the rail button and the headers reach it; 打开实验目录…
  scans; a recent entry loads; its fixes go through the window's own
  handlers; 下一步 opens the workbench; nothing is written in the experiment
  and the operator's QSettings are untouched.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "tests"))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QSettings  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

app = QApplication.instance() or QApplication(sys.argv)

from safi_qt import model as M  # noqa: E402
from safi_qt import theme  # noqa: E402
from safi_qt.workbench import experiment as E  # noqa: E402
import workbench_fixture as fx  # noqa: E402

app.setStyleSheet(theme.stylesheet("light"))
passed = failed = 0
FOLDERS = (("Rz_50nM", 11), ("Rz_100nM", 7), ("PBS_0nM", 17))


def check(name, condition, detail=""):
    global passed, failed
    if condition:
        passed += 1
    else:
        failed += 1
        print(f"  FAIL {name}" + (f": {detail}" if detail else ""))


def settle(page=None, seconds=0.2):
    if page is not None:
        page.wait_for_thumbnails()
    end = time.time() + seconds
    while time.time() < end:
        app.processEvents()
        time.sleep(0.01)


def build(root):
    for name, seed in FOLDERS:
        folder = os.path.join(root, name)
        os.makedirs(folder)
        fx.write_movie(folder, seed=seed)
    settings = fx.settings_for(root)
    cfg = dict(settings, datasets=["Rz_100nM"], dataset_paths="Rz_100nM=Rz_100nM",
               signal="Rz_100nM")
    path = os.path.join(root, "..", "cfg_1a.json")
    with open(path, "w", encoding="utf-8") as stream:
        json.dump(cfg, stream)
    run = subprocess.run([sys.executable, "step3a_detect.py"], cwd=HERE,
                         env=dict(os.environ, SAFI_CONFIG=path, PYTHONIOENCODING="utf-8"),
                         capture_output=True, text=True, encoding="utf-8", errors="replace")
    check("合成实验的 1a 正常结束", run.returncode == 0, run.stderr[-400:])
    # a 1c output folder, as 1c names it (the content does not matter here)
    os.makedirs(os.path.join(root, "Rz_100nM", "events_Rz_100nM_th4_MATLAB"))
    return settings


def test_background(root):
    grey, shape = E.thumbnail(os.path.join(root, "Rz_50nM"))
    check("缩略图：影片大小与灰度", shape == fx.SHAPE and grey.dtype.name == "uint8"
          and grey.shape[0] <= E.THUMB_SIZE[1] and grey.shape[1] <= E.THUMB_SIZE[0],
          f"{shape} {grey.shape}")
    check("缩略图有亮有暗（拉伸过）", grey.max() > 200 and grey.min() < 40)
    found = E.products_on_disk(os.path.join(root, "Rz_100nM"), "Rz_100nM")
    check("找到已有的 1a 与 1c 结果", found == {"1a": [4.0], "1c": [4.0]}, str(found))
    check("没有结果的数据集", E.products_on_disk(os.path.join(root, "Rz_50nM"), "Rz_50nM")
          == {"1a": [], "1c": []})


def page_with(root, settings, tmp):
    import safi_projects
    model = M.Model()
    model.apply({k: v for k, v in settings.items()
                 if k not in ("datasets", "dataset_paths", "signal", "control",
                              "concentrations", "fluorophores")})
    model.set("src", root)
    model.dataset_rows = safi_projects.scan_datasets(root)
    for row in model.dataset_rows:
        row["pixel_nm"] = 160.0
        row["exp_time"] = 0.05
    model.set("pixel_nm", "160")
    model.sync_dataset_config()
    page = E.ExperimentPage(model, settings=QSettings(os.path.join(tmp, "page.ini"),
                                                      QSettings.IniFormat))
    page.resize(1440, 860)
    page.show()
    page.refresh()
    settle(page)
    return model, page


def test_page(root, settings, tmp):
    empty_model = M.Model()
    empty_model.set("src", "")
    empty_model.dataset_rows = []
    empty = E.ExperimentPage(empty_model)
    empty.resize(1440, 860)
    empty.show()
    settle()
    check("没有实验：空状态", empty.empty.isVisible() and not empty.full.isVisible()
          and not empty.next_button.isEnabled() and empty.state.text() == "等待")
    asked = []
    empty.open_requested.connect(lambda: asked.append("open"))
    empty.empty_open.click()
    check("空状态的「打开实验目录…」交给主窗口", asked == ["open"])
    check("空状态：右栏说明怎么用", empty.no_selection.isVisible()
          and not empty.facts_box.isVisible())
    empty.close()

    model, page = page_with(root, settings, tmp)
    check("打开实验：显示内容", page.full.isVisible() and not page.empty.isVisible())
    check("标题是实验目录名", page.title.text() == os.path.basename(root))
    check("副标题：影片文件夹数与结果位置", "3 个影片文件夹" in page.subtitle.full
          and "结果写到" in page.subtitle.full, page.subtitle.full)
    calib = page.calib
    check("像元卡：影片元数据、一致", calib["pixel"].value.text() == "160 nm"
          and calib["pixel"].badge.text() == "影片元数据 · 3 个一致"
          and calib["pixel"].badge.objectName() == "ExBadgeOk", calib["pixel"].badge.text())
    check("曝光卡：影片元数据", calib["exposure"].value.text() == "50 ms"
          and calib["exposure"].badge.text() == "影片元数据")
    check("帧数卡：扫描影片文件夹、分析范围", calib["frames"].value.text() == f"{fx.FRAMES:,}"
          and "分析范围：第 1 帧起" in calib["frames"].note.text(), calib["frames"].note.text())
    check("k 卡：数值不带多余小数", calib["k"].value.text() == "4", calib["k"].value.text())
    check("数据集计数", page.counts.text().startswith("启用 3 / 3 · 样品 2、对照 1"),
          page.counts.text())
    check("每个数据集一张卡片", len(page.cards) == 3)
    states = {model.dataset_rows[c.index]["name"]: c.state.text() for c in page.cards}
    check("卡片：已有 1c 结果", states["Rz_100nM"] == "● 已事件筛选（1c）th4", str(states))
    check("卡片：还没有分析", states["Rz_50nM"] == "● 还没有分析", str(states))
    check("卡片有缩略图", all(c.thumb.source is not None for c in page.cards))
    check("就绪", page.state.text() == "就绪" and page.next_button.isEnabled())

    # where the values come from
    index = next(i for i, r in enumerate(model.dataset_rows) if r["name"] == "Rz_100nM")
    page.select(index)
    facts = {k: (v.text(), s.text()) for k, (v, s) in page.fact_rows.items()}
    check("详情：尺寸来自影片首帧", facts["尺寸"] == (f"{fx.SHAPE[1]} × {fx.SHAPE[0]}", "影片首帧"),
          str(facts["尺寸"]))
    check("详情：曝光来自影片元数据", facts["曝光"] == ("50 ms", "影片元数据"))
    check("详情：浓度来自文件夹名", facts["浓度"] == ("100 nM", "文件夹名"), str(facts["浓度"]))
    check("详情：k 来自全局", facts["检测阈值（k）"] == ("4", "全局（检测页）"))
    check("详情：分析进度列出 1a、1c 与全实验步骤", "检测定位（1a）：th4" in page.progress.text()
          and "颗粒动力学（4）" in page.progress.text())

    asks = []
    page.dataset_enabled.connect(lambda i, on: asks.append(("enable", i, on)))
    page.reference_requested.connect(lambda i: asks.append(("reference", i)))
    page.edit_requested.connect(lambda i: asks.append(("edit", i)))
    page.toggle_button.click()
    page.reference_button.click()
    page.edit_button.click()
    check("详情按钮交给主窗口（带行号）", asks == [("enable", index, False), ("reference", index),
                                         ("edit", index)], str(asks))

    # the movies disagree
    model.dataset_rows[0]["pixel_nm"] = 106.7
    model.dataset_rows[1]["exp_time"] = 0.1
    page.refresh()
    settle()
    # D-068: each dataset runs at its own size -- noted, not an error
    check("像元卡：按数据集（黄）", calib["pixel"].badge.text() == "按数据集"
          and calib["pixel"].value.text() == "2 种"
          and calib["pixel"].objectName() == "ExCardWarn", calib["pixel"].badge.text())
    check("右栏像元：这个数据集自己的", page.fact_rows["像元"][0].text() == "106.7 nm"
          or page.selected != 0, page.fact_rows["像元"][0].text())
    check("曝光卡：曝光不同（黄）", calib["exposure"].badge.text() == "曝光不同"
          and calib["exposure"].objectName() == "ExCardWarn")
    texts = [bar.text.text() for bar in page.alerts]
    check("提示：哪个数据集的像元不同", any(model.dataset_rows[0]["name"] in t and "106.7" in t
                                          for t in texts), str(texts))
    disabled = []
    page.disable_requested.connect(disabled.append)
    page.alerts[0].button.click()
    check("一键停用像元不同的那个", disabled == [[model.dataset_rows[0]["name"]]], str(disabled))
    check("像元不同不再算「需要处理」", page.state.text() == "就绪", page.state.text())
    model.dataset_rows[0]["pixel_nm"] = 160.0
    model.dataset_rows[1]["exp_time"] = 0.05
    model.set("pixel_nm", "150")
    page.refresh()
    settle()
    check("像元卡：按影片的、面板不同", calib["pixel"].badge.text() == "影片元数据 · 面板不同"
          and calib["pixel"].value.text() == "160 nm", calib["pixel"].badge.text())
    adopted = []
    page.adopt_pixel_requested.connect(lambda: adopted.append(1))
    page.alerts[0].button.click()
    check("一键用影片的像元", adopted == [1] and "用影片的 160 nm" == page.alerts[0].button.text())
    model.set("pixel_nm", "160")
    model.set("dataset_structure", "single")
    settle(seconds=0.3)
    check("单浓度却有两个浓度：提示并可一键改", any("改为多浓度同视野" == (b.button.text() if b.button
                                                             else "") for b in page.alerts))
    next(b for b in page.alerts if b.button and b.button.text() == "改为多浓度同视野").button.click()
    check("一键改结构", model.get("dataset_structure") == "multi")
    settle(seconds=0.3)
    check("结构切换按钮跟着模型", page.structure.buttons["multi"].isChecked())
    page.control.buttons["without_control"].click()
    check("对照切换写进模型", model.get("control_state") == "without_control")
    model.set("control_state", "with_control")

    # a narrow window: details in a drawer
    page.resize(1050, 700)
    settle(seconds=0.2)
    check("窄于 1100：详情改为抽屉、有「详情」按钮", page.panels.in_drawer
          and page.details_button.isVisible() and not page.right.isVisible())
    page.cards[0].clicked.emit(0)
    settle()
    check("点卡片打开详情抽屉", page.right.isVisible() and page.drawer_close.isVisible())
    page.drawer_close.click()
    check("抽屉里收起", not page.right.isVisible())
    page.close()
    return model


def test_window(root, settings, tmp):
    from test_filter_preview import snapshot
    from safi_qt import app as A
    operator_keys = sorted(QSettings("SAFI", "panel").allKeys())
    before = snapshot(root)
    with patch.object(M, "SETTINGS", os.path.join(tmp, "none", "settings.json")), \
            patch.object(M, "RECENTS", os.path.join(tmp, "recents.json")), \
            patch.object(M, "STEP_STATUS", os.path.join(tmp, "status.json")), \
            patch.object(M, "RUNS_DIR", os.path.join(tmp, "runs")), \
            patch.object(A.MainWindow, "UI_SETTINGS",
                         QSettings(os.path.join(tmp, "ui.ini"), QSettings.IniFormat)):
        window = A.MainWindow()
        window.model.apply({k: v for k, v in settings.items()
                            if k not in ("datasets", "dataset_paths", "signal", "control",
                                         "concentrations", "fluorophores")})
        window.model.set("src", "")
        window.model.dataset_rows = []
        window.refresh_datasets()
        window.resize(1440, 900)
        window.show()
        settle()
        ex = window.experiment
        window.shell.rail.experiment_button.click()
        settle()
        check("导轨按钮打开数据导入首页", window.shell.current_view() is ex and ex.active)
        check("运行栏在首页下面", window.shell.console.run_btn.isVisible())
        with patch.object(A.QFileDialog, "getExistingDirectory", return_value=root):
            ex.empty_open.click()
        settle(ex, 0.3)
        check("打开实验目录：设目录并扫描", window.model.get("src") == root
              and len(window.model.dataset_rows) == 3 and ex.full.isVisible(),
              str(len(window.model.dataset_rows)))
        check("扫描后卡片与就绪", len(ex.cards) == 3)
        names = [r["name"] for r in window.model.dataset_rows]
        window.model.dataset_rows[0]["pixel_nm"] = 106.7
        for row in window.model.dataset_rows[1:]:
            row["pixel_nm"] = 160.0
        window.refresh_datasets()
        settle()
        logged = []
        with patch.object(window, "log", logged.append):
            ex.alerts[0].button.click()
        settle()
        check("一键停用经主窗口处理（行停用、写日志）",
              window.model.dataset_rows[0]["enabled"] is False and logged
              and names[0] in logged[-1], str(logged))
        ex.dataset_enabled.emit(0, True)
        check("卡片启用经主窗口处理", window.model.dataset_rows[0]["enabled"] is True)
        ex.reference_requested.emit(1)
        check("设为配准参考经主窗口处理", window.model.dataset_rows[1]["reference"] is True)

        class FakeEditor:
            def __init__(self, row, parent, folder=None, global_mask=None):
                self.result = {"concentration_nm": 75.0}

            def exec(self):
                return 1
        with patch.object(A, "DatasetEditor", FakeEditor):
            ex.edit_requested.emit(2)
        check("编辑经主窗口处理（第 2 行）", window.model.dataset_rows[2]["concentration_nm"] == 75.0)
        ex.header.nav_buttons["分析"].click()
        settle()
        check("标题栏「分析」→ 工作台", window.shell.current_view() is window.workbench
              and not ex.active)
        window.workbench.header.nav_buttons["实验"].click()
        check("工作台标题栏「实验」→ 首页", window.shell.current_view() is ex)
        ex.header.nav_buttons["结果"].click()
        check("标题栏「结果」→ 结果页", window.shell.current_view() is window.results)
        window.open_experiment()
        ex.next_button.click()
        check("下一步：分析 → 工作台", window.shell.current_view() is window.workbench)
        window.open_experiment()
        import safi_projects
        safi_projects.save_recent(M.RECENTS, window.model.collect())
        window._refresh_recents()
        settle()
        check("最近实验列在左栏", len(ex.left.buttons) >= 1
              and ex.left.buttons[0].isChecked(), str(len(ex.left.buttons)))
        window.model.set("src", "")
        window.model.dataset_rows = []
        window.refresh_datasets()
        ex.left.buttons[0].click()
        settle()
        check("点最近实验：恢复目录与数据集", window.model.get("src") == root
              and len(window.model.dataset_rows) == 3)
        ex.table_link.click()
        check("「表格与全部设置…」→ 原来的数据页", window.shell.stack.currentWidget() is window.data
              and window.shell.current_view() is window.shell.classic)
        window.workbench.shutdown()
        ex.shutdown()
        window.close()
    check("实验目录里什么都没写", snapshot(root) == before)
    check("没有写操作员的 QSettings", sorted(QSettings("SAFI", "panel").allKeys()) == operator_keys)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        root = os.path.join(tmp, "Pd@Pt_Rz")
        os.makedirs(root)
        settings = build(root)
        test_background(root)
        test_page(root, settings, tmp)
        test_window(root, settings, tmp)
    total = passed + failed
    print(f"data import home page (D-066): {passed}/{total} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

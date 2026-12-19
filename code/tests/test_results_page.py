"""The particle kinetics results page -- the 结果 workspace (D-067).

* Reading: the 5a fit is used only when it was computed from exactly the
  step 4 products shown (their stamps); the table / CSV / report helpers.
* The page on controlled data: the formal result shows step 4's saved
  counts and rates even where a recount differs (D-064, Bug 04); 参数探索
  recomputes and says so; one id is followed across datasets only when the
  master is the same -- old products fade the other columns until confirmed,
  per-dataset picks show the map's dataset alone; selection from the table
  and the map; the right column, sections, exports, empty states, 快速分析,
  widths and the drawer.
* On real products: 1a → 1c → 3 → 4 → 5a run on a synthetic four-movie
  experiment; the page's numbers are the products' own; in the main window
  the rail, the headers and 「颗粒浏览…」 reach it, 「在图像中查看」 rings the
  particle in the workbench, nothing is written in the experiment and the
  operator's QSettings are untouched.
"""
from __future__ import annotations

import csv
import json
import os
import sys
import tempfile
import time
from unittest.mock import patch

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "tests"))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QSettings  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

app = QApplication.instance() or QApplication(sys.argv)

import langmuir_fit  # noqa: E402
import safi_particle_view as PV  # noqa: E402
import safi_store  # noqa: E402
import safi_traj as st  # noqa: E402
from safi_qt import model as M  # noqa: E402
from safi_qt import theme  # noqa: E402
from safi_qt import widgets as W  # noqa: E402
from safi_qt.workbench import results as R  # noqa: E402

app.setStyleSheet(theme.stylesheet("light"))
passed = failed = 0
PIXEL = 160.0
NAMES = ("Rz_50nM", "Rz_100nM", "PBS")


def check(name, condition, detail=""):
    global passed, failed
    if condition:
        passed += 1
    else:
        failed += 1
        print(f"  FAIL {name}" + (f": {detail}" if detail else ""))


def settle(seconds=0.1):
    end = time.time() + seconds
    while time.time() < end:
        app.processEvents()
        time.sleep(0.01)


class Product(dict):
    """What safi_store.load hands back: a mapping that is a context manager."""

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


def dataset(name, counts, master="m1", saved=None, radius=300.0):
    """Particles 7, 9, 12 at fixed places; ``counts`` bursts 100 nm from each
    (inside 150 nm, outside 50 nm), one stray. ``saved`` overrides the saved
    counts (a product whose numbers a recount does not reproduce)."""
    centres = np.array([[20.0, 30.0], [40.0, 10.0], [60.0, 70.0]])
    bursts, frame = [], 0
    for (row, col), count in zip(centres, counts):
        for i in range(count):
            frame += 15
            bursts.append([frame, 2, col * PIXEL + 100, row * PIXEL, 1000 + i])
    bursts.append([5, 1, 90 * PIXEL, 5 * PIXEL, 500])
    saved = np.array(counts if saved is None else saved)
    data = {"bursts": np.array(bursts, float), "centres": centres,
            "particle_ids": np.array([7, 9, 12]), "burst_count_all": saved,
            "burst_rate_all": saved / 100.0}
    density = np.zeros((96, 128))
    for row, col in centres:
        density[int(row) - 1:int(row) + 2, int(col) - 1:int(col) + 2] = 4
    d = PV.prepare(name, data, 100.0, density, PIXEL, radius, 0.05, 4.0)
    d.update(master=master, particle_source="master" if master else "", rated=2,
             enrichment={"ok": True, "enrichment": 6.0, "enrichment_lo": 3.0,
                         "enrichment_hi": 9.0, "observed": 0.5, "null_median": 0.08,
                         "randomization_p": 0.01},
             stamp=f"bursts_{name}_th4.mat:{100 + sum(counts)}", mtime=time.time(),
             product=f"X:/out/bursts_{name}_th4.mat",
             params={"pixel_nm": (PIXEL, "步骤 4 记录"), "particle_nm": (radius, "步骤 4 记录"),
                     "exp_time": (0.05, "步骤 4 记录")})
    return d


def result(datasets, fit=None, figures=None, missing=()):
    return {"datasets": datasets, "missing": list(missing), "fit": fit,
            "figures": figures or {"kinetics": [], "fit": [], "corr": []}}


# ------------------------------------------------------------ reading
def test_reading():
    check("_rows：二维表的行数，空表 0", PV._rows(np.zeros((3, 5))) == 3
          and PV._rows(np.zeros((0, 5))) == 0 and PV._rows(np.zeros(4)) == 0)
    check("_plain_dict：0 维 object 数组里的 dict", PV._plain_dict(np.array({"ok": True},
                                                                           dtype=object))
          == {"ok": True} and PV._plain_dict(np.array(3.0)) is None)
    one = {"v0": 0.1, "k": 2.0, "K": 0.01, "baseline": 0.05}
    conc = np.array([0.0, 50.0, 200.0])
    check("langmuir 与 langmuir_fit.model + baseline 一致",
          np.allclose(PV.langmuir(conc, one),
                      langmuir_fit.model(conc, 0.1, 2.0, 0.01) + 0.05))
    datasets = [dataset(n, [3, 4, 5]) for n in NAMES]
    fits = [{"ok": True, "v0": 0.0, "k": 1.0, "K": 0.02, "baseline": 0.0},
            {"ok": False, "reason": "x"}, {"ok": True, "v0": 0.0, "k": 2.0, "K": 0.01,
                                           "baseline": 0.0}]
    product = Product(particle_ids=np.array([7, 9, 12]),
                      fits_json=np.array(json.dumps(fits)),
                      concentrations_nm=np.array([50.0, 100.0, 0.0]),
                      weighting=np.array("poisson"))

    def fake_load(stamps):
        meta = {"manual_inputs": {"step4_products": stamps}, "_path": ""}
        return lambda *a, **k: (product, meta)
    stamps = {d["dataset"]: d["stamp"] for d in datasets}
    cfg = {"reference_dataset": "Rz_100nM", "datasets": list(NAMES)}
    with patch.object(safi_store, "movie_id", lambda *a, **k: "m"), \
            patch.object(safi_store, "load", fake_load(stamps)):
        fit = PV.load_fit(cfg, "X:/out", datasets)
    check("5a 记下的步骤 4 产物与现在的一致 → current", fit is not None and fit["current"]
          and fit["weighting"] == "poisson")
    check("fit_for：按编号取，未收敛的不给", PV.fit_for(fit, 7)["k"] == 1.0
          and PV.fit_for(fit, 9) is None and PV.fit_for(fit, 99) is None)
    changed = dict(stamps, Rz_50nM="bursts_Rz_50nM_th4.mat:1")
    with patch.object(safi_store, "movie_id", lambda *a, **k: "m"), \
            patch.object(safi_store, "load", fake_load(changed)):
        stale = PV.load_fit(cfg, "X:/out", datasets)
    check("有一个步骤 4 产物变了 → 不是 current", stale is not None and not stale["current"])
    fewer = {k: v for k, v in stamps.items() if k != "PBS"}
    with patch.object(safi_store, "movie_id", lambda *a, **k: "m"), \
            patch.object(safi_store, "load", fake_load(fewer)):
        partial = PV.load_fit(cfg, "X:/out", datasets)
    check("5a 少用了一个数据集 → 不是 current", not partial["current"])

    def missing(*_a, **_k):
        raise safi_store.MissingProduct("none")
    with patch.object(safi_store, "movie_id", lambda *a, **k: "m"), \
            patch.object(safi_store, "load", missing):
        check("没有 5a 产物 → None（不抛错）", PV.load_fit(cfg, "X:/out", datasets) is None)

    check("rate_text", R.rate_text(None) == "—" and R.rate_text(0) == "0"
          and R.rate_text(0.0766) == "0.077" and R.rate_text(0.0004) == "4.0e-04")
    check("pid_name", R.pid_name(7) == "P-007" and R.pid_name(1234) == "P-1234")
    rows = R.table_rows(datasets[:2])
    check("table_rows：每个编号一行，各列 (n, rate)", [pid for pid, _c in rows] == [7, 9, 12]
          and rows[1][1][0] == (4, 0.04))
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "t.csv")
        R.write_table_csv(path, datasets[:2], "颗粒动力学（4）正式结果", "同一主表")
        with open(path, encoding="utf-8-sig") as fh:
            lines = list(csv.reader(fh))
    check("颗粒表 CSV：第一行写明是哪种结果", lines[0][0].startswith("# 颗粒动力学（4）正式结果"))
    check("颗粒表 CSV：表头与数值", lines[1][:3] == ["particle", "Rz_50nM n_bursts",
                                                    "Rz_50nM burst_rate_per_s"]
          and lines[2][:3] == ["7", "3", "0.03"], str(lines[:3]))


# --------------------------------------------------------------- page
def make_page(tmp, rows=None):
    model = M.Model()
    model.set("src", os.path.join(tmp, "Pd@Pt_Rz"))
    model.dataset_rows = rows if rows is not None else [
        {"name": "Rz_50nM", "path": "Rz_50nM", "enabled": True, "role": "sample",
         "concentration_nm": 50.0, "shape": (96, 128)},
        {"name": "Rz_100nM", "path": "Rz_100nM", "enabled": True, "role": "sample",
         "concentration_nm": 100.0, "reference": True, "shape": (96, 128)},
        {"name": "PBS", "path": "PBS", "enabled": True, "role": "control",
         "concentration_nm": 0.0, "shape": (96, 128)}]
    settings = QSettings(os.path.join(tmp, "ui.ini"), QSettings.IniFormat)
    page = R.ResultsPage(model, settings=settings)
    page.cfg = {"datasets": list(NAMES), "concentrations": [50.0, 100.0, 0.0],
                "reference_dataset": "Rz_100nM", "signal": "Rz_100nM", "control": "PBS",
                "dataset_structure": "multi"}
    return page, model, settings


def cell(page, pid, column):
    for r in range(page.table.rowCount()):
        if page.table.item(r, 0).data(0x0100) == pid:
            return page.table.item(r, column)
    return None


def test_page(tmp):
    operator = sorted(QSettings("SAFI", "panel").allKeys())
    page, model, settings = make_page(tmp)
    page.resize(1440, 860)
    page.show()
    settle()
    check("没有结果时：正在读取的空页", page.stack.currentWidget() is page.pages["empty"])

    # step 4 saved 9 for particle 9 in Rz_100nM; a recount at its radius finds 4
    formal = [dataset("Rz_50nM", [3, 2, 1]), dataset("Rz_100nM", [5, 4, 2], saved=[5, 9, 2]),
              dataset("PBS", [1, 0, 0])]
    page.show_result(result(formal))
    settle()
    check("颗粒浏览：表三行（编号 7、9、12）四列", page.table.rowCount() == 3
          and page.table.columnCount() == 4)
    check("表头：数据集 · 浓度 · 对照", "PBS · 0 nM · 对照" in
          page.table.horizontalHeaderItem(3).text())
    check("正式结果：表里是步骤 4 保存的数（重数是 4，保存的是 9）",
          cell(page, 9, 2).text() == "9 / 0.090", cell(page, 9, 2).text())
    check("核对：底图数据集有 1 个颗粒与保存的计数不一致",
          "⚠ 1 个颗粒与保存的计数不一致" in page.provenance.text(), page.provenance.text())
    check("默认选中底图数据集计数最多的颗粒", page.selected == 9 and page.sel_name.text() == "P-009")
    check("右栏 KPI：burst 数、速率是保存的", page.kpis["n"].value.text() == "9"
          and page.kpis["rate"].value.text() == "0.090 /s")
    check("同一主表：绿色说明与「同一行 = 同一个物理颗粒」",
          page.link_bar.objectName() == "ExAlertOk" and "同一编号是同一个颗粒" in
          page.link_label.text() and "同一行" in page.table_note.text())
    check("burst 起点：三个数据集各一行", len(page.raster.rows) == 3)
    check("速率随浓度：三个点，PBS 是对照", len(page.rates.points) == 3
          and [p[2] for p in page.rates.points].count(True) == 1)
    check("没有 5a 结果：不画拟合线", page.rates.curve is None)
    check("底图默认是配准参考", page.map_name == "Rz_100nM")
    check("图：画了三个颗粒圈和编号", len(page.particle_items) == 3 and len(page.label_items) == 3)
    check("图：场景是影片的尺寸，不是 1c 密度的 512 网格", page.canvas.shape == (96, 128))
    check("图：所选颗粒的 burst 图层", page.burst_layer.available)

    # choosing in the table and on the map
    for r in range(page.table.rowCount()):
        if page.table.item(r, 0).data(0x0100) == 7:
            page.table.selectRow(r)
    check("表里选一行 → 右栏跟随", page.selected == 7 and page.kpis["n"].value.text() == "5")
    page._picked(70.2, 60.1)
    check("图上点颗粒附近 → 选中它", page.selected == 12)
    page._picked(5.0, 90.0)
    check("点在离颗粒很远处 → 不变", page.selected == 12)
    page.map_box.setCurrentIndex(0)
    settle()
    check("换底图 → 右栏与图跟随", page.map_name == "Rz_50nM"
          and "Rz_50nM" in page.caption.text() and "Rz_50nM" in page.sel_where.full)
    page.map_box.setCurrentIndex(1)

    # 参数探索
    page.set_mode(PV.EXPLORE)
    page.radius_edit.setText("50")
    page.recompute()
    settle()
    check("参数探索：50 nm 时 burst 都在圈外，数字是重算的",
          cell(page, 9, 2).text() == "0 / 0", cell(page, 9, 2).text())
    check("参数探索：整页标明是预览", page.explore_bar.isVisible()
          and "预览" in page.sel_caption.text() and "参数探索" in page.footnote.full
          and "参数探索" in page.caption.text() and "参数探索" in page.provenance.text())
    page.radius_edit.setText("-3")
    page.recompute()
    check("半径不是正数：说明，数字不变", "要是正数" in page.explore_text.text()
          and cell(page, 9, 2).text() == "0 / 0")
    page.set_mode(PV.FORMAL)
    settle()
    check("回到正式结果：保存的数", cell(page, 9, 2).text() == "9 / 0.090"
          and not page.explore_bar.isVisible())

    # 快速分析 hides the exploration and leaves it
    page.set_mode(PV.EXPLORE)
    page.set_quick(True)
    check("快速分析：没有参数探索，回到正式结果", page.mode == PV.FORMAL
          and page.explore_button.isHidden())
    page.set_quick(False)
    check("专业分析：参数探索回来", not page.explore_button.isHidden())

    # D-064 products: unverified
    old = [dict(d, master=None) for d in formal]
    page.show_result(result(old))
    settle()
    faint = W.PALETTE["text_faint"].lower()
    check("未核验：黄色说明与勾选框", page.link_bar.objectName() == "ExAlertWarn"
          and page.link_check.isVisible() and "无法核验" in page.link_label.text())
    check("未核验：其他数据集的列变淡，底图的不淡",
          cell(page, 9, 1).foreground().color().name() == faint
          and cell(page, 9, 2).foreground().color().name() != faint)
    check("未核验：右栏只跟底图数据集", [d["dataset"] for d in page.shown()] == ["Rz_100nM"]
          and len(page.rates.points) == 1)
    page.link_check.setChecked(True)
    settle()
    check("自己确认后勾选：按编号对应，不再变淡", page.linked()
          and cell(page, 9, 1).foreground().color().name() != faint
          and len(page.shown()) == 3)

    # per-dataset picks and different masters: never linked
    page.show_result(result([dict(d, master="") for d in formal]))
    check("各自挑点：只列底图数据集", page.table.columnCount() == 2
          and not page.link_check.isVisible() and "只列底图数据集" in page.table_note.text())
    page.show_result(result([dict(formal[0], master="a"), dict(formal[1], master="b"),
                             dict(formal[2], master="a")]))
    check("主表不同：只列底图数据集", page.table.columnCount() == 2)

    # 5a's fit, drawn only when it is these results'
    fit = {"ids": np.array([7, 9, 12]), "current": True, "weighting": "poisson",
           "fits": [{"ok": True, "v0": 0.0, "k": 0.1, "K": 0.01, "baseline": 0.0}] * 3,
           "used": {d["dataset"]: d["stamp"] for d in formal}, "mtime": time.time()}
    page.show_result(result(formal, fit=fit))
    check("5a 是这些结果的：画虚线并说明", page.rates.curve is not None
          and "浓度拟合（5a）保存的拟合" in page.rate_note.text())
    page.show_result(result(formal, fit=dict(fit, current=False)))
    check("5a 不是这些结果的：不画，说明要重跑", page.rates.curve is None
          and "不是用现在这些" in page.rate_note.text())
    page.set_mode(PV.EXPLORE)
    check("参数探索里不画 5a 的线", page.rates.curve is None and "参数探索" in page.rate_note.text())
    page.set_mode(PV.FORMAL)

    # sections
    page.show_section("kinetics")
    rows = page.summary_rows()
    check("颗粒动力学（4）：每个数据集一行", page.kin_table.rowCount() == 3)
    check("颗粒动力学（4）：burst 数（含没归到颗粒的）、全场速率、富集、来源", rows[1][3][0] == "12"
          and rows[1][4][0] == R.rate_text(st.burst_rate(12, 100.0))
          and rows[1][6][0].startswith("6.0×") and rows[1][7][0].startswith("共用主表"),
          str([t for t, _ in rows[1]]))
    check("对照组在数据集名后标明", rows[2][0][0] == "PBS（对照）")
    page.show_section("fit")
    check("浓度拟合：5a 不是这些结果的 → 黄色提示", page.fit_parts["alerts"].count() == 1
          and page.fit_parts["alerts"].itemAt(0).widget().objectName() == "ExAlertWarn")
    page.show_result(result(formal, fit=fit))
    check("浓度拟合：是这些结果的 → 绿色", page.fit_parts["alerts"].itemAt(0).widget()
          .objectName() == "ExAlertOk")
    check("浓度拟合：没有图 → 说明与「去运行」", page.fit_parts["empty"].isVisible()
          and page.fit_parts["go"].isVisible())
    page.show_section("corr")
    check("相关分析：没有图的说明", "还没有相关分析" in page.corr_parts["empty"].text())
    asked = []
    page.qc_requested.connect(lambda: asked.append("qc"))
    page.runs_requested.connect(lambda: asked.append("runs"))
    page.left.buttons["qc"].click()
    page.left.buttons["runs"].click()
    check("质量检查 / 运行记录：请主窗口打开，当前节不变", asked == ["qc", "runs"]
          and page.section == "corr" and page.left.buttons["corr"].isChecked())
    page.show_section("export")
    check("导出：结果文件列出步骤 4 产物", "bursts_Rz_100nM_th4.mat" in page.file_list.text())

    # exports
    with patch.object(R.QFileDialog, "getSaveFileName",
                      return_value=(os.path.join(tmp, "out", "table.csv"), "")):
        path = page.export_table()
    with open(path, encoding="utf-8-sig") as fh:
        first = fh.readline()
    check("导出颗粒表：正式结果、同一主表", "正式结果" in first and "同一张颗粒主表" in first,
          first)
    page.select(9)
    with patch.object(R.QFileDialog, "getSaveFileName",
                      return_value=(os.path.join(tmp, "out", "p9.csv"), "")):
        path = page.export_particle()
    with open(path, encoding="utf-8-sig") as fh:
        lines = list(csv.reader(fh))
    check("导出该颗粒：每个数据集的 burst 都在", len(lines) == 2 + 2 + 4 + 0
          and {row[1] for row in lines[2:]} == {"Rz_50nM", "Rz_100nM"}, str(len(lines)))
    with patch.object(R.QFileDialog, "getSaveFileName",
                      return_value=(os.path.join(tmp, "out", "report.html"), "")):
        path = page.export_report()
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    check("报告：摘要、颗粒表、结果说明", "颗粒动力学结果" in text and "P-009" in text
          and "颗粒动力学（4）正式结果" in text and "PBS（对照）" in text)
    with patch.object(R.QFileDialog, "getSaveFileName", return_value=("", "")):
        check("取消导出：什么都不写", page.export_table() is None)

    # states: products without a run record
    check("有产物但没有运行记录：「有结果」而不是「未运行」",
          page.step_state("step4_kinetics.py")[0] == "有结果"
          and "有结果" in page.state.text())

    # no step 4 / no datasets
    page.show_section("particles")
    page.show_result(result([], missing=[("Rz_50nM", "MissingProduct：…")]))
    check("没有步骤 4 结果：空页，说明哪些数据集缺", page.stack.currentWidget() is page.pages["empty"]
          and page.empty_kind == "nostep4" and "Rz_50nM" in page.empty_text.text())
    check("没有结果时导出按钮不可用", not page.table_export.isEnabled()
          and not page.report_button.isEnabled())
    page.show_section("fit")
    check("没有步骤 4 结果时其他节照常", page.stack.currentWidget() is page.pages["fit"])
    page.show_section("particles")
    cfg = page.cfg
    page.cfg = {"datasets": []}
    page.show_result(None)
    check("没有启用的数据集：去实验", page.empty_kind == "none" and page.empty_go.text() == "去实验")

    # widths and the drawer (D-065's columns, settings under results/)
    page.cfg = cfg
    page.show_result(result(formal))
    page.resize(1300, 800)
    settle()
    check("窄于 1366：左栏默认收起", page.panels.widths()[0])
    page.resize(1050, 700)
    settle()
    check("窄于 1100：右栏成抽屉，工具栏有「详情」", page.panels.in_drawer
          and page.details_button.isVisible() and not page.right.isVisible())
    page.details_button.click()
    settle()
    check("「详情」打开抽屉", page.right.isVisible() and page.drawer_close.isVisible())
    page.drawer_close.click()
    check("抽屉里收起", not page.right.isVisible())
    page.resize(1440, 860)
    page.panels.set_left_collapsed(True)
    settings.sync()
    check("宽度记在 results/ 下（临时 ini）", any(k.startswith("results/") for k in settings.allKeys()))
    page.set_theme("dark")
    page.set_theme("light")
    page.shutdown()
    page.close()
    check("没有写操作员的 QSettings", sorted(QSettings("SAFI", "panel").allKeys()) == operator)


# ------------------------------------------------- real products, window
def test_real(tmp):
    import results_fixture as rf
    from test_filter_preview import snapshot
    root = os.path.join(tmp, "Pd@Pt_Rz")
    settings, runs = rf.build(root)
    check("合成实验：1a → 1c → 3 → 4 → 5a 都正常结束",
          [code for _s, code, _t in runs] == [0] * len(rf.STEPS),
          "; ".join(f"{s} {c} {t[-300:]}" for s, c, t in runs if c))
    if any(code for _s, code, _t in runs):
        return
    loaded = R.load_all(settings, settings["out"])
    names = [d["dataset"] for d in loaded["datasets"]]
    check("读到四个数据集的步骤 4 产物", names == [n for n, *_ in rf.DATASETS]
          and not loaded["missing"], str(loaded["missing"]))
    check("同一张主表 → 已核验", PV.link_status(loaded["datasets"])[0] == "verified")
    check("按步骤 4 记录的参数重新归属，与保存的计数逐个一致",
          all(d["mismatch"] == 0 for d in loaded["datasets"]))
    check("5a 是用这些步骤 4 产物算的", loaded["fit"] is not None and loaded["fit"]["current"])
    check("找到步骤 4 与 5a 的图", len(loaded["figures"]["kinetics"]) == 1
          and len(loaded["figures"]["fit"]) == 2)
    product, _meta = safi_store.load("step4", "bursts_Rz_200nM_th4", cfg_dict=settings,
                                     out=settings["out"],
                                     movie=safi_store.movie_id("Rz_200nM", settings),
                                     dataset="Rz_200nM")
    with product:
        saved = np.asarray(product["burst_count_all"], int).ravel()
        ids = np.asarray(product["particle_ids"], int).ravel()

    from safi_qt import app as A
    operator = sorted(QSettings("SAFI", "panel").allKeys())
    before = snapshot(root)
    with patch.object(M, "SETTINGS", os.path.join(tmp, "none", "settings.json")), \
            patch.object(M, "RECENTS", os.path.join(tmp, "recents.json")), \
            patch.object(M, "STEP_STATUS", os.path.join(tmp, "status.json")), \
            patch.object(M, "RUNS_DIR", os.path.join(tmp, "runs")), \
            patch.object(A.MainWindow, "UI_SETTINGS",
                         QSettings(os.path.join(tmp, "ui_real.ini"), QSettings.IniFormat)):
        window = A.MainWindow()
        window.model.apply({k: v for k, v in settings.items()
                            if k not in ("datasets", "dataset_paths", "signal", "control",
                                         "concentrations", "fluorophores")})
        window.model.set("src", root)
        window.scan_experiment()
        window.model.set("out", settings["out"])
        window.set_reference_name("Rz_100nM")
        window.resize(1440, 900)
        window.show()
        settle()
        rs = window.results
        window.shell.rail.results_button.click()
        rs.wait_for_load()
        settle(0.2)
        check("导轨按钮打开结果页并在后台读完", window.shell.current_view() is rs and rs.active
              and len(rs.formal) == 4, str([d["dataset"] for d in rs.formal]))
        check("运行栏在结果页下面", window.shell.console.run_btn.isVisible())
        column = 1 + [d["dataset"] for d, _f in rs.columns()].index("Rz_200nM")
        shown = [int(cell(rs, int(pid), column).text().split(" / ")[0]) for pid in ids]
        check("表里 Rz_200nM 的 burst 数就是产物的 burst_count_all", shown == list(saved),
              f"{shown} vs {list(saved)}")
        check("没有面板运行记录：「有结果」", "有结果" in rs.state.text())
        window.model.record_step_success("step4_kinetics.py")
        rs.reload_if_changed()
        rs.wait_for_load()
        settle(0.1)
        check("记下运行后再读：已完成", "已完成" in rs.state.text(), rs.state.text())
        window.workbench.header.nav_buttons["结果"].click()
        check("工作台标题栏「结果」→ 结果页", window.shell.current_view() is rs)
        window.open_experiment()
        window.analysis.explore_particles.emit()
        check("动力学页「颗粒浏览…」→ 结果页的颗粒浏览", window.shell.current_view() is rs
              and rs.section == "particles")
        pid = rs.selected
        row, col = PV.particle(rs.map_data(), pid)["centre"]
        rs.view_button.click()
        wb = window.workbench
        check("「在图像中查看」→ 工作台，底图数据集", window.shell.current_view() is wb
              and wb.dataset == rs.map_name)
        end = time.time() + 90
        while time.time() < end and wb.pending_mark is not None:
            settle(0.2)
        marker = wb.canvas.marker
        check("工作台圈出颗粒的位置并放大", wb.pending_mark is None and marker is not None
              and abs(marker.path().boundingRect().center().x() - (col + 0.5)) < 0.01
              and not wb.canvas.fitted)
        shown_figures = []
        with patch.object(window, "show_figures", shown_figures.append):
            rs.figures_requested.disconnect()
            rs.figures_requested.connect(window.show_figures)
            window.open_results("kinetics")
            settle(0.1)
            boxes = [w for w in rs.pages["kinetics"].findChildren(R.FigureBox)]
            boxes[0].zoom.click()
        check("「放大查看」交给出图窗口", shown_figures and shown_figures[0][0].endswith("kinetics.png"))
        wb.shutdown()
        window.experiment.shutdown()
        rs.shutdown()
        window.close()
    check("实验目录里什么都没写", snapshot(root) == before)
    check("没有写操作员的 QSettings", sorted(QSettings("SAFI", "panel").allKeys()) == operator)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        test_reading()
        # the page reads run records: a temporary file, not the operator's
        with patch.object(M, "STEP_STATUS", os.path.join(tmp, "status_page.json")):
            test_page(tmp)
        test_real(tmp)
    total = passed + failed
    print(f"particle kinetics results page (D-067): {passed}/{total} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

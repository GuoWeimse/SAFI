"""Second review, first batch (D-064): the scenarios the review reproduced.

Bug 01  sweep SampleA, switch to SampleB, export: the file says SampleA;
Bug 02  list SampleA th4, switch to SampleB th5, click event 17: nothing is
        inspected, the list is void; a click on a valid list uses the list's
        own dataset, k and values;
Bug 03  global k = 4, 100nmRZ = 6, results [4, 6]: QC and the comparison
        use 6; a configured k without a result is said, not swapped;
Bug 05  launched at k = 4, panel moved to 6: the chip says 参数已变化, the
        line below 上次：✓ 完成;
Bug 06  stopped / failed: the step in progress 已中断 / 失败, the rest 已取消;
07      tool windows open while the experiment changes: each says so;
Bug 07  (interim) a window too narrow floats the preview instead of docking.

The worker processes are not started (no movie needed); their replies are
fed in as the worker would send them. Temporary folders only.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from unittest.mock import patch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication  # noqa: E402

app = QApplication.instance() or QApplication(sys.argv)

from safi_qt import model as M  # noqa: E402
from safi_qt import preview_worker as PW  # noqa: E402

passed = failed = 0
PW.PreviewWorker.start = lambda self: None           # no process in this test


def check(name, condition, detail=""):
    global passed, failed
    if condition:
        passed += 1
    else:
        failed += 1
        print(f"  FAIL {name}" + (f": {detail}" if detail else ""))


def settle(ms=350):
    from PySide6.QtTest import QTest
    QTest.qWait(ms)


def experiment(tmp, k="4", own=None):
    """``own``: per-dataset thresholds, set in the dataset table's 阈值 k
    column as the operator would (it writes dataset_k)."""
    model = M.Model()
    model.set("src", tmp)
    model.set("k", k)
    model.dataset_rows = [dict({"name": n, "path": n, "enabled": True, "role": "sample"},
                               **({"threshold_k": (own or {})[n]} if n in (own or {}) else {}))
                          for n in ("SampleA", "SampleB", "100nmRZ")]
    return model


def run_rows(dataset, k):
    return {"ok": True, "runs": [
        {"label": f"x={v}", "flt_new": 100 + v, "fitted": 1000, "passed": 500,
         "source": {"dataset": dataset, "k": k, "product": f"fitted_{dataset}_th{k:g}.mat:1"}}
        for v in (1, 2)], "figure": ""}


def ask_capture(dialog):
    sent = []

    def ask(request):
        sent.append(request)
        dialog.worker.inflight = len(sent)
        return True
    dialog.worker.ask = ask
    dialog.worker.busy = lambda: False
    return sent


def test_bug01_02(tmp):
    from safi_qt.dialogs import compare as CP
    model = experiment(tmp)
    dialog = CP.CompareDialog(model, model.collect())
    sent = ask_capture(dialog)
    dialog._ready({"SampleA": {"thresholds": [4.0]}, "SampleB": {"thresholds": [5.0]},
                   "100nmRZ": {"thresholds": [4.0]}})
    dialog.dataset_box.setCurrentIndex(0)                     # SampleA
    dialog.sweep_k.setCurrentIndex(dialog.sweep_k.findData(4.0))
    dialog.param_box.setCurrentIndex(dialog.param_box.findData("err_max"))
    dialog.values_edit.setText("60, 80")
    dialog._run_sweep()
    check("敏感性请求发给 SampleA", sent[-1]["dataset"] == "SampleA", str(sent[-1].get("dataset")))
    dialog._result(run_rows("SampleA", 4.0))
    check("算完：结果没过期", dialog.sweep_stale.isHidden())
    dialog.dataset_box.setCurrentIndex(1)                     # SampleB
    settle()
    check("切到 SampleB：旧结果标明来自 SampleA、需要重算",
          not dialog.sweep_stale.isHidden() and "SampleA" in dialog.sweep_stale.text()
          and "数据集 SampleA → SampleB" in dialog.sweep_stale.text(), dialog.sweep_stale.text())
    out = os.path.join(tmp, "export", "sweep.csv")
    with patch.object(CP.QFileDialog, "getSaveFileName", lambda *a, **k: (out, "")):
        dialog._export("sweep")
    with open(out.replace(".csv", ".json"), encoding="utf-8") as fh:
        payload = json.load(fh)
    check("Bug 01：导出写的是计算时的 SampleA", payload["dataset"] == "SampleA"
          and payload["result"].startswith("SampleA / th4 / 全图"), str(payload.get("result")))
    check("导出记下导出时已过期的原因", any("SampleB" in r for r in payload["stale_at_export"]))
    check("导出带完整记录（上游产物身份）", payload["record"]["upstream"][0]["product"]
          == "fitted_SampleA_th4.mat:1")

    # Bug 02: a list of SampleA th4; then SampleB th5; then event 17
    dialog.dataset_box.setCurrentIndex(0)
    dialog.event_k.setCurrentIndex(dialog.event_k.findData(4.0))
    dialog._list_events()
    listed = sent[-1]
    check("列表请求发给 SampleA th4", (listed["dataset"], listed["k"]) == ("SampleA", 4.0))
    rows = [[17, 30, 10.5, 20.25, 150.0, 30.0, 900.0, "flt_new", []],
            [18, 31, 11.0, 21.0, 150.0, 30.0, 900.0, "flt_new", []]]
    dialog._result({"ok": True, "events": {"rows": rows, "total": 2, "source": {"product": "a"}}})
    check("列表带完整身份", "SampleA / th4 / 全图" in dialog.event_source.text()
          and dialog.event_table.item(0, 0).text() == "Event-000017")
    dialog.event_table.selectRow(0)
    request = sent[-1]
    check("点一行：用列表的数据集、k 与参数，并带上帧与坐标核对",
          request["event"] == "inspect" and (request["dataset"], request["k"], request["index"])
          == ("SampleA", 4.0, 17) and request["expect"] == {"frame": 30, "col": 10.5, "row": 20.25},
          str(request))
    dialog._result({"ok": True, "inspect": {
        "index": 17, "fields": dict.fromkeys(
            ("row", "col", "x_nm", "y_nm", "sigma_x_nm", "sigma_y_nm", "ellipticity", "err_x_nm",
             "err_y_nm", "intensity", "r2", "snr", "ring_ratio"), 1.0) | {"frame": 30},
        "passed": True, "flt_new": True, "reasons": [], "neighbours": 0, "residual_rms": 1.0,
        "figure": ""}})
    check("详情写完整身份", "SampleA / th4 / 全图 / Event-000017" in dialog.event_detail.text())
    before = len(sent)
    dialog.dataset_box.setCurrentIndex(1)                     # SampleB, th5
    settle()
    check("Bug 02：换数据集后旧列表作废、不留可点的行",
          dialog.event_table.rowCount() == 0 and dialog.event_context is None
          and "已作废" in dialog.event_source.text(), dialog.event_source.text())
    dialog._event_selected()
    check("作废后不会发出检查请求", len(sent) == before)
    dialog.dataset_box.setCurrentIndex(0)
    dialog.event_k.setCurrentIndex(dialog.event_k.findData(4.0))
    dialog._list_events()
    dialog._result({"ok": True, "events": {"rows": rows, "total": 2}})
    model.set("err_max", "55")
    settle()
    check("改了筛选参数：列表也作废", dialog.event_context is None)
    dialog.done(0)


def test_bug03(tmp):
    from safi_qt.dialogs import compare as CP
    from safi_qt.dialogs import qc as QC
    model = experiment(tmp, k="4", own={"100nmRZ": 6.0, "SampleB": 5.0})
    cfg = model.collect()
    import safi_config as scfg
    check("正式分析的解析：100nmRZ 用 6", scfg.k_for_dataset("100nmRZ", cfg) == 6.0)
    dialog = QC.QCDialog(model, cfg)
    ask_capture(dialog)
    dialog._ready({"100nmRZ": {"thresholds": [4.0, 6.0]}, "SampleA": {"thresholds": [4.0]},
                   "SampleB": {"thresholds": [4.0]}})
    table = {dialog.k_table.item(r, 0).text(): (dialog.k_table.item(r, 1).text(),
                                                 dialog.k_table.cellWidget(r, 2).currentData(),
                                                 dialog.k_table.item(r, 3).text())
             for r in range(dialog.k_table.rowCount())}
    check("Bug 03：QC 给 100nmRZ 用 6（与正式分析一致）", table["100nmRZ"] == ("6", 6.0, "一致"),
          str(table["100nmRZ"]))
    check("没有专属 k 的用全局 4", table["SampleA"][1] == 4.0)
    check("配置 k=5 没有结果：标缺少，不换成别的", table["SampleB"][1] is None
          and table["SampleB"][2].startswith("缺少结果"), str(table["SampleB"]))
    dialog._start()
    check("只为有结果的发请求，且用配置的 k", [(r["dataset"], r["k"]) for r in dialog.requests]
          == [("100nmRZ", 6.0), ("SampleA", 4.0)], str([(r["dataset"], r["k"]) for r in dialog.requests]))
    rows = {caption: values for caption, _h, values in QC.table_rows(dialog.results)}
    check("缺少的数据集在结果表里写明", rows["阈值 k：配置 / QC 用 / 一致性"][0] == "配置 5 · 缺少结果",
          str(rows["阈值 k：配置 / QC 用 / 一致性"]))
    box = dialog.k_table.cellWidget(0, 2)                     # 100nmRZ by hand to 4
    box.setCurrentIndex(box.findData(4.0))
    check("手动选别的阈值：标「需要核对」", dialog.k_table.item(0, 3).text().startswith("需要核对"))
    dialog.done(0)
    compare = CP.CompareDialog(model, cfg)
    compare._ready({"100nmRZ": {"thresholds": [4.0, 6.0]}, "SampleB": {"thresholds": [4.0]}})
    check("参数对比默认也用 100nmRZ 的 6", compare.event_k.currentData() == 6.0
          and compare.sweep_k.currentData() == 6.0)
    compare.dataset_box.setCurrentIndex(1)
    check("SampleB 配置 5 没有结果：要用户自己选", compare.sweep_k.currentData() is None
          and "缺少" in compare.sweep_k.currentText())
    compare.done(0)


def window(tmp):
    from safi_qt import app as A
    win = A.MainWindow()
    win.model.set("src", tmp)
    return win


def test_bug05_06(tmp):
    win = window(tmp)
    model = win.model
    model.set("k", "4")
    win._run = {"id": "r", "scripts": ["step3a_detect.py", "step3c_filter.py", "step4_kinetics.py"],
                "signature": model.run_signature(), "root": model._status_root(),
                "inputs": {"step3a_detect.py": [model.step_inputs("step3a_detect.py", model.collect())]},
                "markers": [], "config": os.path.join(tmp, "none.json")}
    model.set("k", "6")                                       # edited during the run
    win._on_step_started("step3a_detect.py", 0)
    check("运行中：进度在状态下面", win.run_page.last_run("step3a_detect.py").startswith("本次：▶ 运行中"))
    win._on_step_finished("step3a_detect.py", 10.0, {})
    chip = win.run_page.status_chips["step3a_detect.py"].text()
    check("Bug 05：状态按现在的参数显示「参数已变化」", chip == "参数已变化", chip)
    check("下面一行：上次计算成功和用时", win.run_page.last_run("step3a_detect.py")
          == "上次：✓ 完成 · 10秒", win.run_page.last_run("step3a_detect.py"))
    win._on_step_started("step3c_filter.py", 0)
    win.runner.stopping = True
    win._on_finished(False)
    check("Bug 06：中断——正在跑的「已中断」，后面的「已取消」，完成的不变",
          win.run_page.last_run("step3c_filter.py") == "上次：■ 已中断"
          and win.run_page.last_run("step4_kinetics.py") == "上次：– 已取消"
          and win.run_page.last_run("step3a_detect.py").startswith("上次：✓ 完成"),
          [win.run_page.last_run(s) for s in ("step3a_detect.py", "step3c_filter.py",
                                              "step4_kinetics.py")])
    check("中断后状态栏不再写「运行中」「排队中」", all(
        chip.text() not in ("运行中", "排队中") for chip in win.run_page.status_chips.values()))
    win.runner.stopping = False
    win._run = {"id": "r2", "scripts": ["step3c_filter.py", "step4_kinetics.py"],
                "signature": "", "root": tmp, "inputs": {}, "markers": [],
                "config": os.path.join(tmp, "none.json")}
    win._on_step_started("step3c_filter.py", 0)
    win._on_finished(False)
    check("出错——那一步「失败」，后面的「已取消」",
          win.run_page.last_run("step3c_filter.py") == "上次：✕ 失败"
          and win.run_page.last_run("step4_kinetics.py") == "上次：– 已取消")
    win.deleteLater()


def test_windows_follow_experiment(tmp):
    """07: tool windows open while the panel moves to another experiment."""
    import numpy as np
    from safi_qt.dialogs import compare as CP
    from safi_qt.dialogs import filter_preview as FP
    from safi_qt.dialogs import qc as QC
    from safi_qt.dialogs.particles import ParticleDialog
    import safi_particle_view as PV
    win = window(tmp)
    model = win.model
    model.dataset_rows = [{"name": "SampleA", "path": "SampleA", "enabled": True}]
    compare = CP.CompareDialog(model, model.collect())
    compare._ready({"SampleA": {"thresholds": [4.0]}})
    qc = QC.QCDialog(model, model.collect())
    data = PV.prepare("SampleA", {"bursts": np.zeros((0, 5)), "centres": np.zeros((0, 2)),
                                  "particle_ids": [], "burst_count_all": [], "burst_rate_all": []},
                      10.0, None, 160.0, 300.0, 0.05)
    particles = ParticleDialog(model, {"datasets": ["SampleA"]}, datasets=[data])
    win.dock_previews = True
    win.resize(1920, 1000)
    win.show()
    with patch.object(FP.FilterPreviewDialog, "_start_worker", lambda self: None):
        preview = FP.FilterPreviewDialog(model, model.collect(), parent=win)
    preview.follow_panel(True)
    dock = win._present(preview, "1c 筛选预览")
    app.processEvents()
    check("宽窗口：预览停靠", not dock.isFloating())
    model.set("src", os.path.join(tmp, "another"))
    settle(800)
    check("参数对比：标明实验已切换，不能再算", not compare.experiment_banner.isHidden()
          and not compare.sweep_button.isEnabled())
    check("质量摘要：标明实验已切换", not qc.stale.isHidden() and "实验已切换" in qc.stale.text()
          and not qc.go.isEnabled())
    check("颗粒浏览：标明仍是打开时的结果", not particles.banner.isHidden())
    check("停靠的 1c 预览：标题写明、停止跟随面板", "实验已切换" in dock.windowTitle()
          and not preview.follow.isChecked() and not preview.follow.isEnabled(), dock.windowTitle())
    for d in (compare, qc, particles):
        d.done(0)
    preview.done(0)
    app.processEvents()

    # Bug 07 interim: too narrow for page + preview: the preview floats
    win.resize(1200, 760)
    model.set("src", tmp)
    with patch.object(FP.FilterPreviewDialog, "_start_worker", lambda self: None):
        narrow = FP.FilterPreviewDialog(model, model.collect(), parent=win)
    dock = win._present(narrow, "1c 筛选预览")
    app.processEvents()
    check("Bug 07（临时）：1200 宽放不下，预览改浮动", dock.isFloating()
          and win.width() < win.dock_width_needed(narrow))
    narrow.done(0)
    win.close()
    win.deleteLater()


def main():
    with tempfile.TemporaryDirectory() as tmp, \
            patch.object(M, "SETTINGS", os.path.join(tmp, "none", "settings.json")), \
            patch.object(M, "RECENTS", os.path.join(tmp, "recents.json")), \
            patch.object(M, "STEP_STATUS", os.path.join(tmp, "status.json")), \
            patch.object(M, "TIMING_HISTORY", os.path.join(tmp, "timing.json")), \
            patch.object(M, "RUNS_DIR", os.path.join(tmp, "runs")):
        with open(M.STEP_STATUS, "w", encoding="utf-8") as fh:
            json.dump({}, fh)
        for name, test in (("b0102", test_bug01_02), ("b03", test_bug03),
                           ("b0506", test_bug05_06), ("windows", test_windows_follow_experiment)):
            folder = os.path.join(tmp, name)
            os.makedirs(folder)
            test(folder)
    total = passed + failed
    print(f"second review fixes (D-064): {passed}/{total} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

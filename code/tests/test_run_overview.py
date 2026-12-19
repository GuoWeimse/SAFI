"""What the panel says before and after a run (D-063, review pages 4-5, 7.2).

- the data page's top line: pixel size, exposure, datasets, output folder,
  each with where its value comes from; the table's compact columns;
- the filter page: SM_flt still used with its box off;
- the bar beside 运行: the whole field or how many ROIs, and the sample mode;
- the record each run leaves in its output folder.

Everything runs in temporary folders; the operator's files are never touched.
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

passed = failed = 0


def check(name, condition, detail=""):
    global passed, failed
    if condition:
        passed += 1
    else:
        failed += 1
        print(f"  FAIL {name}" + (f": {detail}" if detail else ""))


def rows(pixel=160.0, exposure=0.05, third=True):
    out = [{"name": "A", "path": "A", "enabled": True, "role": "sample",
            "pixel_nm": pixel, "exp_time": exposure},
           {"name": "B", "path": "B", "enabled": True, "role": "control",
            "pixel_nm": pixel, "exp_time": exposure}]
    if third:
        out.append({"name": "C", "path": "C", "enabled": False, "role": "sample"})
    return out


def test_calibration_summary(tmp):
    model = M.Model()
    model.set("src", tmp)
    model.dataset_rows = rows()
    text, tone, tip = model.calibration_summary()
    check("像元与影片一致：写明来源", "像元 160 nm（与影片记录一致）" in text, text)
    check("曝光来自影片记录", "曝光 50 ms（影片记录）" in text, text)
    check("数据集数与样品/对照", "启用 2/3 个数据集（样品 1、对照 1）" in text, text)
    check("输出留空 = 实验根目录", "结果写到 实验根目录本身" in text, text)
    check("都正常时不显警告色", tone == "dim", tone)
    check("悬停写出完整输出目录", tmp in tip, tip)

    model.dataset_rows = rows(pixel=106.7)
    text, tone, _tip = model.calibration_summary()
    # D-068: the datasets run at their movies' 106.7; the panel's 160 is a fallback
    check("像元与影片不符：按影片的、标黄", "⚠ 像元按影片记录 106.7 nm（这里填的是 160 nm）" in text
          and tone == "warn", f"{text} {tone}")

    model.dataset_rows = [dict(r, pixel_nm=None, exp_time=None) for r in rows(third=False)]
    text, tone, _tip = model.calibration_summary()
    check("影片没有记录时说明是默认值", "像元 160 nm（默认值，影片没有记录）" in text, text)
    check("曝光也说明是默认值", "曝光 50 ms（默认值，影片没有记录）" in text, text)
    model.set("pixel_nm", "120")
    model.set("exp_time", "0.1")
    text, _tone, _tip = model.calibration_summary()
    check("改过的值标为手动输入", "像元 120 nm（手动输入" in text
          and "曝光 100 ms（手动输入" in text, text)

    model.dataset_rows = [dict(rows(third=False)[0], exp_time=0.1), rows(third=False)[1]]
    model.set("pixel_nm", "160")
    text, tone, _tip = model.calibration_summary()
    check("曝光不同：⚠ 列出各组", "⚠ 曝光不同：50 ms × 1、100 ms × 1" in text and tone == "warn",
          f"{text} {tone}")

    model.dataset_rows = [dict(r, enabled=False) for r in rows()]
    text, tone, _tip = model.calibration_summary()
    check("没有启用的数据集：标红", "⚠ 没有启用的数据集" in text and tone == "err", text)
    model.set("src", "")
    check("未选实验根目录：标红", "⚠ 未选实验根目录" in model.calibration_summary()[0])


def test_run_scope():
    model = M.Model()
    model.dataset_rows = rows()
    text, tone, tip = model.run_scope()
    check("全图：范围写全图", text == "范围：全图" and tone == "dim", text)
    check("悬停说明 1a 始终全图", "1a 始终按全图检测" in tip, tip)

    model.set("mask_whole_im", "0")
    model.set("analysis_rois_by_dataset", json.dumps(
        {"*": [[10, 10, 20, 20, 0], [40, 40, 20, 20, 0]]}))
    text, tone, tip = model.run_scope()
    check("本批默认 2 个 ROI", text == "范围：ROI × 2" and tone == "warn", text)
    check("悬停逐个数据集", "A：2 个 ROI（本批默认）" in tip and "C" not in tip, tip)

    model.set("par_frame_select", "2,2")
    text, _tone, _tip = model.run_scope()
    check("ROI 区间写进范围", text == "范围：ROI × 1（第 2–2 个）", text)
    model.set("par_frame_select", "0,0")

    model.set("analysis_rois_by_dataset", json.dumps(
        {"*": [[10, 10, 20, 20, 0], [40, 40, 20, 20, 0]], "B": [[5, 5, 9, 9, 0]]}))
    text, tone, tip = model.run_scope()
    check("个数不同：⚠ 标红", text.startswith("⚠") and tone == "err", text)
    check("悬停列出单独设置的", "B：1 个 ROI（单独设置）" in tip, tip)

    model.set("analysis_rois_by_dataset", "{}")
    text, tone, tip = model.run_scope()
    check("开了 ROI 却没画：⚠ 并说明", tone == "err" and "没有单独" in tip, tip)
    model.set("analysis_rois_by_dataset", "{not json")
    check("坐标 JSON 坏了不抛异常", model.run_scope()[1] == "err")

    model.set("mask_whole_im", "1")
    model.set("sample_mode", "keep")
    check("只保留样品附近写进范围",
          model.run_scope()[0] == "范围：全图 · 只留样品附近 300 nm", model.run_scope()[0])
    model.set("sample_mode", "highlight")
    check("突出显示也写明只改图", "图 2 突出样品附近" in model.run_scope()[0])


def test_filter_notes():
    model = M.Model()
    flags = ["use_sigma", "use_sm"]
    model.set("use_sigma", "1")
    model.set("use_sm", "0")
    text, tone = model.flag_note(flags)
    check("部分生效且 SM_flt 未勾：说明它仍在用",
          text == "1/2 条生效；SM_flt 未勾选，但 flt_new 仍按它去掉弥散 burst"
          and tone == "warn", text)
    from safi_qt.panels.filter_page import FilterPage
    page = FilterPage(model)
    check("SM_flt 未勾：旁边常驻说明", "未勾选" in page.sm_hint.text()
          and "flt_new" in page.sm_hint.text(), page.sm_hint.text())
    model.set("use_sm", "1")
    page.refresh()
    check("SM_flt 勾上：说明改为叠加在 σ 窗口上", page.sm_hint.text().startswith("勾选"))
    page._set_all(False)
    check("全部关闭后数值框仍可改（仍在用）",
          all(e.isEnabled() for e in page.entries["use_sm"]))
    tips = [b.toolTip() for b in page.findChildren(type(page.findChildren(
        __import__("PySide6.QtWidgets", fromlist=["QPushButton"]).QPushButton)[0]))
            if b.text() == "全部关闭"]
    check("「全部关闭」悬停说明 SM_flt 仍用于去 burst",
          tips and "SM_flt" in tips[0], str(tips))
    page.deleteLater()


def test_data_page_columns(tmp):
    from safi_qt.panels.data import DETAIL_COLUMNS, DataPage
    model = M.Model()
    model.set("src", tmp)
    page = DataPage(model)
    model.dataset_rows = rows()
    page.set_rows(model.dataset_rows)
    page.refresh()
    check("默认隐藏路径和算法专用列",
          all(page.table.isColumnHidden(i) for i in DETAIL_COLUMNS))
    check("启用、名称、角色常显",
          not any(page.table.isColumnHidden(i) for i in (0, 1, 9)))
    tip = page.table.topLevelItem(0).toolTip(1)
    check("名称悬停里有相对路径", "相对路径：A" in tip, tip)
    page.all_columns.setChecked(True)
    check("勾「全部列」后显示全部",
          not any(page.table.isColumnHidden(i) for i in DETAIL_COLUMNS))
    check("页首有本次运行摘要", page.summary.text().startswith("本次运行 · "))
    page.deleteLater()


def test_manifest(tmp):
    out = os.path.join(tmp, "out")
    movie = os.path.join(out, "A")
    os.makedirs(movie)
    product = os.path.join(movie, "fit_A.mat")
    with open(product, "w", encoding="utf-8") as fh:
        fh.write("x")
    st = os.stat(product)
    run = {"id": "run_x", "scripts": ["step3a_detect.py", "step3c_filter.py",
                                      "step4_kinetics.py"],
           "started": "2026-12-18 10:00:00", "src": out, "out": out,
           "parameters": {"k": 4.0}, "signature": "abc", "scope": "范围：全图",
           "datasets": [{"name": "A"}], "current": "step3c_filter.py",
           "steps_done": [{"script": "step3a_detect.py", "seconds": 12.34,
                           "products": {product: [st.st_size, st.st_mtime_ns]}}],
           "step3_passes": [{"k": 4.0}, {"k": 5.0}]}
    manifest = M.build_run_manifest(run, "已中断")
    steps = {s["script"]: s for s in manifest["steps"]}
    check("完成的步骤列出写下的文件（相对输出目录）",
          list(steps["step3a_detect.py"]["files"]) == [os.path.join("A", "fit_A.mat")],
          str(steps["step3a_detect.py"]))
    check("记下用时", steps["step3a_detect.py"]["seconds"] == 12.3)
    check("中断时正在跑的那步写「已中断」", steps["step3c_filter.py"]["result"]
          == "已中断", steps["step3c_filter.py"]["result"])
    check("没轮到的写「已取消」", steps["step4_kinetics.py"]["result"] == "已取消")
    run["lifecycle"] = {"step3c_filter.py": "failed", "step4_kinetics.py": "cancelled"}
    steps = {s["script"]: s for s in M.build_run_manifest(run, "失败")["steps"]}
    check("运行记录用运行页同一套词", steps["step3c_filter.py"]["result"] == "失败"
          and steps["step4_kinetics.py"]["result"] == "已取消")
    run.pop("lifecycle")
    check("参数快照、版本、多遍取值都在",
          manifest["parameters"] == {"k": 4.0} and manifest["safi_version"].startswith("V")
          and manifest["step3_passes"][1] == {"k": 5.0})
    path = M.write_run_manifest(manifest)
    check("写进输出目录的 safi_run_log", path == os.path.join(out, M.RUN_LOG_DIR, "run_x.json"))
    with open(path, encoding="utf-8") as fh:
        back = json.load(fh)
    check("JSON 可读回、中文不转义", back["status"] == "已中断" and "已中断" in open(
        path, encoding="utf-8").read())
    check("没留下临时文件", os.listdir(os.path.dirname(path)) == ["run_x.json"])

    from safi_qt import runner as R
    check("运行记录目录不算步骤产物", M.RUN_LOG_DIR in R.SKIP_DIRS)


def test_window(tmp):
    """The window writes the record when a run ends, and the scope label
    hides while a run goes on."""
    from safi_qt import app as A
    with patch.object(M, "SETTINGS", os.path.join(tmp, "none", "settings.json")), \
            patch.object(M, "RECENTS", os.path.join(tmp, "recents.json")), \
            patch.object(M, "RUNS_DIR", os.path.join(tmp, "runs")):
        window = A.MainWindow()
        window.model.set("src", tmp)
        console = window.shell.console
        window.refresh_run_scope()
        check("运行按钮旁显示范围", console.scope_label.text() == "范围：全图")
        console.set_running(True)
        check("运行中隐藏范围（给进度让位）", console.scope_label.isHidden())
        console.set_running(False)
        check("结束后恢复显示", not console.scope_label.isHidden())

        out = os.path.join(tmp, "results")
        os.makedirs(out)
        window._run = {"id": "run_w", "scripts": ["step4_kinetics.py"], "out": out,
                       "src": tmp, "started": "x", "parameters": {}, "steps_done": [],
                       "signature": "s", "root": tmp, "inputs": {}, "markers": [],
                       "config": os.path.join(tmp, "runs", "none.json")}
        window._on_step_finished("step4_kinetics.py", 2.0, {})
        window._on_finished(True)
        path = os.path.join(out, M.RUN_LOG_DIR, "run_w.json")
        check("运行结束在输出目录写记录", os.path.exists(path))
        with open(path, encoding="utf-8") as fh:
            record = json.load(fh)
        check("记录的状态与步骤", record["status"] == "完成"
              and record["steps"][0]["result"] == "完成", str(record["steps"]))
        window._run = None
        window._on_finished(True)            # nothing launched: nothing written
        check("没有运行时不写记录", os.listdir(os.path.join(out, M.RUN_LOG_DIR)) == ["run_w.json"])
        window.deleteLater()


def main():
    with tempfile.TemporaryDirectory() as tmp:
        with patch.object(M, "STEP_STATUS", os.path.join(tmp, "status.json")), \
                patch.object(M, "TIMING_HISTORY", os.path.join(tmp, "timing.json")):
            for name, test in (("summary", test_calibration_summary),
                               ("columns", test_data_page_columns),
                               ("manifest", test_manifest), ("window", test_window)):
                folder = os.path.join(tmp, name)
                os.makedirs(folder)
                test(folder)
            test_run_scope()
            test_filter_notes()
    total = passed + failed
    print(f"run overview (D-063): {passed}/{total} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

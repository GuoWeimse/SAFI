"""A colleague's first start (D-074): no experiment, nothing of this computer's.

The operator is giving SAFI to others in the group to test (2026-12-19) and
asked whether the default paths need adjusting. They did: a panel with no
settings file opened on the developer's E:\\SAFI\\data\\high_Conc.Pd with two
datasets, 100nmRZ and PBS_Buffer. Checked here, on temp files only:

* a fresh Model and 恢复默认参数 have no experiment: no folder, no datasets,
  no reference dataset; the output folder is "" rather than an error;
* the main window starts on the home page's 「还没有打开实验」 and every page,
  the Run button, 打开输出目录 and 查看 MAT work without an experiment;
* folder pickers start in the user's own folder;
* the panel's state goes beside SAFI.exe when it may write there, else to
  %LOCALAPPDATA%\\SAFI;
* safi_config.DEFAULTS still names the developer's data for the step scripts.
"""
from __future__ import annotations

import os
import sys
import tempfile
from unittest.mock import patch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QSettings  # noqa: E402
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication(sys.argv)

import safi_config as scfg  # noqa: E402
from safi_qt import app as A  # noqa: E402
from safi_qt import model as M  # noqa: E402

passed = failed = 0


def check(name, condition, detail=""):
    global passed, failed
    if condition:
        passed += 1
    else:
        failed += 1
        print(f"  FAIL {name}" + (f": {detail}" if detail else ""))


def test_model():
    model = M.Model()
    check("新模型没有实验目录", model.get("src") == "")
    check("新模型没有数据集", model.dataset_rows == [] and model.get("datasets") == "")
    check("新模型没有配准参考", model.get("reference_dataset") == "")
    check("没有实验时输出目录为空、不报错", model.out_path() == "")
    model.set("src", r"C:\somewhere\exp")
    model.dataset_rows = [{"name": "a", "path": "a", "enabled": True}]
    check("打开实验后输出目录跟随实验目录",
          os.path.normcase(model.out_path()) == os.path.normcase(r"C:\somewhere\exp"))
    model.reset()
    check("恢复默认参数也回到没有实验", model.get("src") == "" and model.dataset_rows == [])
    check("其他参数仍是默认值", model.get("k") == M.fmt(scfg.DEFAULTS["k"]))
    check("步骤脚本自己的默认仍是开发数据（测试与脚本在用）",
          scfg.DEFAULTS["src"].endswith("high_Conc.Pd")
          and scfg.DEFAULTS["datasets"] == ["100nmRZ", "PBS_Buffer"])


def test_state_dir(tmp):
    exe_dir = os.path.join(tmp, "Program Files", "SAFI")
    os.makedirs(exe_dir)
    local = os.path.join(tmp, "Local")
    with patch.object(sys, "frozen", True, create=True), \
            patch.object(sys, "executable", os.path.join(exe_dir, "SAFI.exe")):
        check("SAFI.exe 旁能写：设置放在它旁边", M._state_dir() == exe_dir)
        with patch.object(M, "_writable", lambda _folder: False), \
                patch.dict(os.environ, {"LOCALAPPDATA": local}):
            where = M._state_dir()
            check("不能写（如 Program Files）：放到 %LOCALAPPDATA%\\SAFI",
                  where == os.path.join(local, "SAFI") and os.path.isdir(where), where)
    check("源码运行：放在 code 文件夹", M._state_dir() == HERE)
    check("可写判断不留下文件", M._writable(tmp) and not [
        n for n in os.listdir(tmp) if n.startswith(".safi_probe_")])


def test_window(tmp):
    boxes, errors = [], []
    ini = QSettings(os.path.join(tmp, "ui.ini"), QSettings.IniFormat)

    def record(*args, **_kw):
        boxes.append(args)
        return QMessageBox.Ok

    hook = sys.excepthook
    sys.excepthook = lambda *exc: errors.append(exc)
    try:
        with patch.object(M, "SETTINGS", os.path.join(tmp, "settings.json")), \
                patch.object(M, "RECENTS", os.path.join(tmp, "recents.json")), \
                patch.object(M, "STEP_STATUS", os.path.join(tmp, "status.json")), \
                patch.object(M, "TIMING_HISTORY", os.path.join(tmp, "timing.json")), \
                patch.object(M, "RUNS_DIR", os.path.join(tmp, "runs")), \
                patch.object(A.MainWindow, "UI_SETTINGS", ini), \
                patch.object(A.MainWindow, "GUIDE_SETTINGS", ini), \
                patch.object(QMessageBox, "information", staticmethod(record)), \
                patch.object(QMessageBox, "warning", staticmethod(record)), \
                patch.object(QMessageBox, "question",
                             staticmethod(lambda *a, **k: QMessageBox.Yes)), \
                patch.object(QFileDialog, "getExistingDirectory",
                             staticmethod(lambda *a, **k: boxes.append(("dir", a[2])) or "")), \
                patch.object(QFileDialog, "getOpenFileName",
                             staticmethod(lambda *a, **k: boxes.append(("open", a[2])) or ("", ""))):
            window = A.MainWindow()
            window.show()
            app.processEvents()
            check("首页显示「还没有打开实验」", window.experiment.empty.isVisible()
                  and window.shell.current_view() is window.experiment)
            for key, index in window.page_index.items():
                window.shell.go(index)
                app.processEvents()
            for view in (window.open_workbench, window.open_results, window.open_experiment):
                view()
                app.processEvents()
            window.open_experiment_folder()
            check("选实验目录从自己的文件夹开始",
                  ("dir", os.path.expanduser("~")) in boxes, boxes)
            window.open_mat()
            check("查看 MAT 从自己的文件夹开始", ("open", os.path.expanduser("~")) in boxes)
            boxes.clear()
            window.open_output()
            check("没有实验时打开输出目录：说先打开实验",
                  boxes and boxes[0][1] == "还没有打开实验", boxes)
            window.shell.console.run_btn.click()
            app.processEvents()
            window.reset_settings()
            app.processEvents()
            check("恢复默认后仍没有实验", window.model.get("src") == ""
                  and window.experiment.empty.isVisible())
            check("一路没有报错", not errors, errors[:1])
            for page in (window.workbench, window.experiment, window.results):
                page.shutdown()
            window.close()
    finally:
        sys.excepthook = hook


def main():
    test_model()
    with tempfile.TemporaryDirectory() as tmp:
        test_state_dir(tmp)
    with tempfile.TemporaryDirectory() as tmp:
        test_window(tmp)
    total = passed + failed
    print(f"a colleague's first start (D-074): {passed}/{total} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

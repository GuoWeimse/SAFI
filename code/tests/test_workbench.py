"""Previews docked in the main window (D-063, review 4.1 / 5.2).

A docked preview finishes like a window would (its handler runs once, the
dock goes away); closing the dock closes the preview properly; a second
preview of the same kind replaces the first; the 1c preview follows the
page's edits, takes them as its baseline and lets go when closed; with
docking off the old modal window is used.
"""
from __future__ import annotations

import os
import sys
import tempfile
from unittest.mock import patch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QDialog, QDockWidget  # noqa: E402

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


class Probe(QDialog):
    def __init__(self):
        super().__init__()
        self.closed = []

    def done(self, result):
        self.closed.append(result)
        super().done(result)


def docks(window):
    return [d for d in window.findChildren(QDockWidget) if d.isVisible()]


def main():
    from safi_qt import app as A
    with tempfile.TemporaryDirectory() as tmp, \
            patch.object(M, "SETTINGS", os.path.join(tmp, "none", "settings.json")), \
            patch.object(M, "RECENTS", os.path.join(tmp, "recents.json")), \
            patch.object(M, "STEP_STATUS", os.path.join(tmp, "status.json")), \
            patch.object(M, "RUNS_DIR", os.path.join(tmp, "runs")):
        window = A.MainWindow()
        window.resize(1400, 860)
        window.show()
        window.dock_previews = True
        finished = []
        probe = Probe()
        dock = window._present(probe, "测试预览", lambda d: finished.append(d))
        app.processEvents()
        check("停靠：预览进了主窗口右侧", dock is not None and docks(window) == [dock]
              and window.dockWidgetArea(dock) == A.Qt.RightDockWidgetArea)
        check("预览成了普通子控件", probe.isWindow() is False)
        from PySide6.QtCore import QEvent
        from PySide6.QtGui import QKeyEvent
        QApplication.sendEvent(probe, QKeyEvent(QEvent.KeyPress, A.Qt.Key_Escape,
                                                A.Qt.NoModifier))
        app.processEvents()
        check("停靠时 Esc 不关预览", probe.closed == [] and docks(window) == [dock])
        probe.accept()
        app.processEvents()
        check("预览结束：处理函数跑一次、停靠栏关掉", finished == [probe] and docks(window) == [],
              f"{finished} {docks(window)}")

        finished.clear()
        probe = Probe()
        dock = window._present(probe, "测试预览", lambda d: finished.append(d))
        app.processEvents()
        dock.close()
        app.processEvents()
        check("关停靠栏 = 关预览（done 被调用一次）", probe.closed == [QDialog.Rejected]
              and finished == [probe], f"{probe.closed} {finished}")

        first, second = Probe(), Probe()
        window._present(first, "测试预览")
        window._present(second, "测试预览")
        app.processEvents()
        check("同类预览再开：替换旧的", first.closed == [QDialog.Rejected]
              and len(docks(window)) == 1)
        second.reject()
        app.processEvents()

        window.dock_previews = False
        modal = Probe()
        ran = []
        with patch.object(Probe, "exec", lambda self: ran.append("exec")):
            result = window._present(modal, "测试预览", lambda d: ran.append("done"))
        check("关闭停靠时用原来的独立窗口", result is None and ran == ["exec", "done"])

        # the 1c preview follows the page (no worker in this test)
        from safi_qt.dialogs import filter_preview as FP
        with patch.object(FP.FilterPreviewDialog, "_start_worker", lambda self: None):
            dialog = FP.FilterPreviewDialog(window.model, window.model.collect(), parent=window)
        dialog.follow_panel(True)
        window.model.set("sigma_max", "640")
        check("跟随面板：页上的改动进预览", dialog.vars["sigma_max"].get() == "640")
        check("跟随时隐藏预览自己的参数栏（参数在页上改）", dialog.parameter_column.isHidden())
        check("跟随的值作为基准，「应用」不会回写它", dialog.initial["sigma_max"] == "640")
        window.model.set("sigma_max", "500, 700")
        check("多值扫描字段取最后一遍", dialog.vars["sigma_max"].get() == "700")
        dialog.follow.setChecked(False)
        window.model.set("sigma_max", "900")
        check("取消跟随后不再同步", dialog.vars["sigma_max"].get() == "700")
        check("取消跟随后显示预览自己的参数栏", not dialog.parameter_column.isHidden())
        dialog.follow.setChecked(True)
        dialog.done(0)
        window.model.set("sigma_max", "750")
        check("关闭后断开（改面板不报错、不再写）", dialog.vars["sigma_max"].get() == "700"
              and dialog._following == [])
        window.close()
        window.deleteLater()
    total = passed + failed
    print(f"image workbench (D-063): {passed}/{total} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

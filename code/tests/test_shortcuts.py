"""Shared keyboard shortcuts (D-063, review 5.6).

ROI editor: Ctrl+Z / Ctrl+Y undo and redo, F fits the view; the 1c preview
and the comparison window take Ctrl+Enter; a focused text field keeps its own
keys; the main window lists them all.
"""
from __future__ import annotations

import os
import sys
from unittest.mock import patch

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

app = QApplication.instance() or QApplication(sys.argv)

from safi_qt import model as M  # noqa: E402
from safi_qt import shortcuts  # noqa: E402

passed = failed = 0


def check(name, condition, detail=""):
    global passed, failed
    if condition:
        passed += 1
    else:
        failed += 1
        print(f"  FAIL {name}" + (f": {detail}" if detail else ""))


def keys(widget, key, modifier=Qt.NoModifier):
    widget.activateWindow()
    widget.setFocus()
    QTest.keyClick(widget, key, modifier)
    app.processEvents()


def main():
    from safi_qt.dialogs.roi_editor import RotatedROIEditor
    editor = RotatedROIEditor(np.random.default_rng(0).normal(size=(64, 64)))
    editor.show()
    app.processEvents()
    editor.add_roi([30.0, 30.0], 10.0, 6.0)
    check("加了一个 ROI", len(editor.rois) == 1)
    keys(editor.canvas, Qt.Key_Z, Qt.ControlModifier)
    check("Ctrl+Z 撤销", len(editor.rois) == 0, str(editor.rois))
    keys(editor.canvas, Qt.Key_Y, Qt.ControlModifier)
    check("Ctrl+Y 恢复", len(editor.rois) == 1)
    keys(editor.canvas, Qt.Key_Z, Qt.ControlModifier | Qt.ShiftModifier)
    check("Ctrl+Shift+Z 也是恢复（没有可恢复时不变）", len(editor.rois) == 1)
    editor.zoom, editor.pan_x = 3.0, 40.0
    keys(editor.canvas, Qt.Key_F)
    check("F 回到完整视野", editor.zoom == 1.0 and editor.pan_x == 0.0)
    editor.zoom = 2.0
    editor.name.setFocus()
    QTest.keyClick(editor.name, Qt.Key_F)
    app.processEvents()
    check("文字框有焦点时 F 是输入，不是快捷键", editor.zoom == 2.0 and editor.name.text().endswith("f")
          or editor.name.text().endswith("F"), editor.name.text())
    editor.reject()

    from safi_qt.dialogs import compare as CP
    from safi_qt import preview_worker as PW
    with patch.object(PW.PreviewWorker, "start", lambda self: None):
        model = M.Model()
        dialog = CP.CompareDialog(model, model.collect())
    ran = []
    dialog._run_ab = lambda: ran.append("ab")
    dialog._run_sweep = lambda: ran.append("sweep")
    dialog.show()
    app.processEvents()
    keys(dialog.tabs, Qt.Key_Return, Qt.ControlModifier)
    dialog.tabs.setCurrentIndex(1)
    keys(dialog.tabs, Qt.Key_Return, Qt.ControlModifier)
    check("对比窗口 Ctrl+Enter 跑当前页", ran == ["ab", "sweep"], str(ran))
    dialog.reject()

    from safi_qt.dialogs import filter_preview as FP
    with patch.object(FP.FilterPreviewDialog, "_start_worker", lambda self: None):
        preview = FP.FilterPreviewDialog(model, model.collect())
    hits = []
    preview.refresh = lambda: hits.append(1)
    for sc in preview.findChildren(type(shortcuts.add(preview, "Ctrl+F12", lambda: None))):
        if sc.key().toString() in ("Ctrl+Return", "Ctrl+Enter"):
            sc.activated.disconnect()
            sc.activated.connect(preview.refresh)
    preview.show()
    app.processEvents()
    keys(preview.dataset_box, Qt.Key_Return, Qt.ControlModifier)
    check("1c 预览 Ctrl+Enter 立即刷新", hits == [1], str(hits))
    preview.closing = True
    preview.reject()

    text = shortcuts.help_text()
    check("快捷键清单列出各项", all(k in text for k in ("Ctrl+Z", "Shift+←", "Ctrl+Enter", "空格")))
    total = passed + failed
    print(f"shortcuts (D-063): {passed}/{total} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

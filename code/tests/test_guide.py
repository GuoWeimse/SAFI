"""快速上手 (D-073): the steps, their buttons, 「启动时不再显示」 and the
short user guide that ships beside SAFI.exe.

The operator asked (2026-12-19) for a guide "so that a user who opens the
software knows what to do". Checked here: every step's button reaches the
page it names; the window remembers 「启动时不再显示」 in the settings it is
given (a temp ini here, never the operator's QSettings); the home page, its
empty state and the ⋯ menu (F1) open it; the steps are the ones in
verification/v4_0/SAFI_V4.0_使用说明.md, in the same order; the full report
it opens exists.
"""
from __future__ import annotations

import os
import re
import sys
import tempfile
from unittest.mock import patch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJECT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QSettings  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

app = QApplication.instance() or QApplication(sys.argv)

from safi_qt import app as A  # noqa: E402
from safi_qt import model as M  # noqa: E402
from safi_qt.dialogs import guide as G  # noqa: E402

passed = failed = 0


def check(name, condition, detail=""):
    global passed, failed
    if condition:
        passed += 1
    else:
        failed += 1
        print(f"  FAIL {name}" + (f": {detail}" if detail else ""))


def settle():
    for _ in range(5):
        app.processEvents()


def test_doc():
    path = os.path.join(PROJECT, "verification", "v4_0", "SAFI_V4.0_使用说明.md")
    check("快速上手说明文件存在", os.path.isfile(path), path)
    if not os.path.isfile(path):
        return
    text = open(path, encoding="utf-8").read()
    section = text.split("## 1.", 1)[1].split("## 2.", 1)[0]
    titles = re.findall(r"^\d+\. \*\*(.+?)\*\*", section, re.M)
    check("说明里的步骤与窗口里的一一对应、顺序相同",
          titles == [step[1] for step in G.STEPS], titles)
    for where, title, text_, _go in G.STEPS:
        flat = section.replace("\n   ", "").replace("**", "")
        check(f"窗口与说明的「{title}」文字相同", f"{title}：{text_}" in flat, title)
    check("完整说明（软件使用报告）找得到", G.report_path() is not None)
    check("完整说明优先打开 PDF（D-075）", str(G.report_path()).endswith("软件使用报告.pdf"),
          G.report_path())


def test_window(tmp):
    ini = QSettings(os.path.join(tmp, "ui.ini"), QSettings.IniFormat)
    with patch.object(M, "SETTINGS", os.path.join(tmp, "none", "settings.json")), \
            patch.object(M, "RECENTS", os.path.join(tmp, "recents.json")), \
            patch.object(M, "STEP_STATUS", os.path.join(tmp, "status.json")), \
            patch.object(M, "RUNS_DIR", os.path.join(tmp, "runs")), \
            patch.object(A.MainWindow, "UI_SETTINGS", ini), \
            patch.object(A.MainWindow, "GUIDE_SETTINGS", ini):
        window = A.MainWindow()
        window.show()
        settle()
        check("没看过时会自己弹出", not G.seen(ini))
        # the ⋯ menu: 快速上手… on F1
        item = next((a for a in window.shell.console.menu.actions()
                     if a.text() == "快速上手…"), None)
        check("⋯ 菜单有「快速上手…」", item is not None)
        check("快捷键 F1", item is not None and item.shortcut().toString() == "F1")
        # the home page, before an experiment is open and after
        ex = window.experiment
        check("首页空状态有「快速上手」", ex.empty_guide.text() == "快速上手")
        check("首页标题行有「快速上手」", ex.guide_button.text() == "快速上手")
        ex.empty_guide.click()
        settle()
        dialog = getattr(window, "guide", None)
        check("点「快速上手」打开窗口", dialog is not None and dialog.isVisible())
        if dialog is None:
            window.close()
            return
        check("每一步都有按钮", len(dialog.buttons) == len(G.STEPS) == 7)
        check("窗口不挡主窗口操作（非模态）", not dialog.isModal())
        expect = {"experiment": ex, "workbench": window.workbench, "results": window.results}
        for (where, title, _text, _go), go in zip(G.STEPS, dialog.buttons):
            window.shell.show_view(window.workbench if where != "workbench" else ex)
            go.click()
            settle()
            if where in expect:
                ok = window.shell.current_view() is expect[where]
            else:
                ok = (window.shell.current_view() is window.shell.classic
                      and window.shell.stack.currentIndex() == window.page_index[where])
            check(f"「{title}」的按钮到 {where}", ok)
            check(f"「{title}」点完窗口还开着", dialog.isVisible())
        # 启动时不再显示: ticked by default, remembered in the settings given
        check("默认勾「启动时不再显示」", dialog.never.isChecked())
        dialog.never.setChecked(False)
        dialog.close()
        settle()
        check("不勾就下次还弹", ini.value(G.SEEN_KEY) == "false" and not G.seen(ini))
        window.show_guide()
        settle()
        check("再次打开是同一个窗口", window.guide is dialog and dialog.isVisible())
        dialog.never.setChecked(True)
        dialog.close()
        settle()
        check("勾了就不再弹", ini.value(G.SEEN_KEY) == "true" and G.seen(ini))
        ex.guide_button.click()
        settle()
        check("标题行的「快速上手」也能打开", dialog.isVisible())
        dialog.close()
        for page in (window.workbench, window.experiment, window.results):
            page.shutdown()
        window.close()


def main():
    test_doc()
    with tempfile.TemporaryDirectory() as tmp:
        test_window(tmp)
    total = passed + failed
    print(f"quick-start guide (D-073): {passed}/{total} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

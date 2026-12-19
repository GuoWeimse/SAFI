"""Basic and expert modes (D-063, review 5.1).

The basic mode hides the expert items, but only those left at their
defaults; switching changes no value; each page says what it hides.
"""
from __future__ import annotations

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
from safi_qt import modes  # noqa: E402

passed = failed = 0


def check(name, condition, detail=""):
    global passed, failed
    if condition:
        passed += 1
    else:
        failed += 1
        print(f"  FAIL {name}" + (f": {detail}" if detail else ""))


def hidden(item):
    return all(w.isHidden() for w in modes.item_widgets(item))


def main():
    from safi_qt import app as A
    with tempfile.TemporaryDirectory() as tmp, \
            patch.object(M, "SETTINGS", os.path.join(tmp, "none", "settings.json")), \
            patch.object(M, "RECENTS", os.path.join(tmp, "recents.json")), \
            patch.object(M, "STEP_STATUS", os.path.join(tmp, "status.json")), \
            patch.object(M, "RUNS_DIR", os.path.join(tmp, "runs")), \
            patch.object(A.MainWindow, "_set_ui_mode",
                         lambda self, _on: self.apply_ui_mode()):   # no registry write
        window = A.MainWindow()
        model = window.model
        pages = window._mode_pages()
        items = [(page, item) for page in pages for item in page.expert_items]
        check("五个页面登记了高级项", len(items) >= 15 and all(p.expert_items for p in pages),
              str(len(items)))
        check("每项都找得到参数键", all(modes.item_keys(item) for _p, item in items),
              str([modes.item_keys(i) for _p, i in items if not modes.item_keys(i)]))
        before = {key: var.get() for key, var in model.vars.items()}
        window.basic_check.setChecked(False)
        window.apply_ui_mode()
        check("专家模式：全部显示", not any(hidden(item) for _p, item in items))

        model.set("fit_max_iter", "250")                # a changed expert setting
        model.set("workers", "3")
        window.basic_check.setChecked(True)
        window.apply_ui_mode()
        detect = window.detect
        changed_row = ("row", detect.detection_grid, detect.fit_max_iter)
        check("基础模式：默认值的高级项隐藏", hidden(("row", detect.detection_grid, detect.fit_tol))
              and hidden(("card", window.data.camera_card)) and hidden(("card", window.filters.scan_card)))
        check("改过默认值的仍然显示", not hidden(changed_row)
              and not hidden(("card", window.run_page.resources_card)))
        check("页首说明隐藏了几项、几项改过",
              "基础模式：隐藏了" in detect.mode_note.text() and "1 项改过默认值" in detect.mode_note.text(),
              detect.mode_note.text())
        check("基本参数不受影响", not detect.k_entry.isHidden())
        check("切换模式不改任何值", {k: v.get() for k, v in model.vars.items()}
              == dict(before, fit_max_iter="250", workers="3"))
        model.set("fit_max_iter", M.fmt(__import__("safi_config").DEFAULTS["fit_max_iter"]))
        window.refresh_all()                           # e.g. after loading parameters
        check("改回默认后再刷新即隐藏", hidden(changed_row))
        window.basic_check.setChecked(False)
        window.apply_ui_mode()
        check("回到专家模式：全部显示、说明收起", not any(hidden(item) for _p, item in items)
              and detect.mode_note.isHidden())
        check("默认值判断：数字按数值比", modes.is_default(model, "sigma_min")
              and (model.set("sigma_min", "100.00") or modes.is_default(model, "sigma_min")))
        window.deleteLater()
    total = passed + failed
    print(f"basic / expert modes (D-063): {passed}/{total} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

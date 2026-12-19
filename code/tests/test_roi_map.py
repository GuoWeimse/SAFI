"""Carrying analysis ROIs between datasets (D-063, review 5.5).

Phase correlation recovers a known translation to a fraction of a pixel and
with the right sign; ROIs move by it and keep their size, angle, id and
name; what does not match is reported; the window writes each target's own
ROIs, and the panel switches to the ROI mode. All synthetic, in memory.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from unittest.mock import patch

import numpy as np
from scipy import ndimage

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication  # noqa: E402

app = QApplication.instance() or QApplication(sys.argv)

import safi_roi_map as RM  # noqa: E402
from safi_qt import model as M  # noqa: E402

passed = failed = 0


def check(name, condition, detail=""):
    global passed, failed
    if condition:
        passed += 1
    else:
        failed += 1
        print(f"  FAIL {name}" + (f": {detail}" if detail else ""))


def field(seed=3, shape=(128, 160)):
    rng = np.random.default_rng(seed)
    image = rng.normal(100, 3, shape)
    for _ in range(40):
        r, c = rng.uniform(10, shape[0] - 10), rng.uniform(10, shape[1] - 10)
        rr, cc = np.mgrid[:shape[0], :shape[1]]
        image += 400 * np.exp(-((rr - r) ** 2 + (cc - c) ** 2) / (2 * 2.0 ** 2))
    return image


ROI = {"id": 1, "name": "rod", "center": [60.0, 70.0], "width_px": 30.0,
       "height_px": 12.0, "angle_deg": 25.0}


def test_shift():
    reference = field()
    for true in ((3.4, -5.2), (-7.0, 2.25), (0.0, 0.0)):
        moving = ndimage.shift(reference, true, order=3, mode="nearest")
        d_row, d_col, peak = RM.phase_shift(reference, moving)
        check(f"相位相关找回平移 {true}", abs(d_row - true[0]) < 0.3 and abs(d_col - true[1]) < 0.3,
              f"{d_row:.2f} {d_col:.2f}")
        check(f"相关峰明显 {true}", peak > 0.2, f"{peak:.3f}")
    noise = np.random.default_rng(9).normal(0, 1, reference.shape)
    check("不相干的图相关峰低", RM.phase_shift(reference, noise)[2] < 0.05)
    try:
        RM.phase_shift(reference, reference[:100])
        check("大小不同报错", False)
    except ValueError as exc:
        check("大小不同报错", "大小不同" in str(exc))

    moved = RM.moved([ROI], 3.0, -4.0)[0]
    check("ROI 按平移移动、其余不变", moved["center"] == [63.0, 66.0]
          and (moved["id"], moved["name"], moved["width_px"], moved["height_px"],
               moved["angle_deg"]) == (1, "rod", 30.0, 12.0, 25.0), str(moved))
    check("没有越界", RM.outside([ROI], (128, 160)) == [])
    check("越界的 ROI 点名", RM.outside(RM.moved([ROI], 0, 85.0), (128, 160)) == ["rod"])
    lines = RM.consistency({"name": "A", "shape": (128, 160), "pixel_nm": 160.0},
                           {"name": "B", "shape": (100, 160), "pixel_nm": 106.7})
    check("一致性：图像大小与像元都报", len(lines) == 2 and "大小不同" in lines[0]
          and "像元不同" in lines[1], str(lines))
    check("一致时不报", RM.consistency({"name": "A", "shape": (8, 8), "pixel_nm": 160.0},
                                    {"name": "B", "shape": (8, 8), "pixel_nm": 160.4}) == [])


def test_dialog():
    from safi_qt.dialogs.roi_map import RoiMapDialog
    reference = field()
    images = {"A": reference, "B": ndimage.shift(reference, (4.0, -3.0), order=3, mode="nearest"),
              "C": field(shape=(100, 160))}
    dialog = RoiMapDialog("A", [ROI], images, {"A": 160.0, "B": 160.0, "C": 106.7})
    chosen = dialog.chosen()
    check("默认按平移：B 的 ROI 移过去", abs(chosen["B"][0]["center"][0] - 64.0) < 0.3
          and abs(chosen["B"][0]["center"][1] - 67.0) < 0.3, str(chosen.get("B")))
    check("大小不同的 C 不给平移结果", "C" not in chosen)
    check("C 的检查写明原因", "大小不同" in dialog.table.item(1, 4).text()
          and "像元不同" in dialog.table.item(1, 4).text(), dialog.table.item(1, 4).text())
    check("叠加图画出来了", not dialog.image.pixmap_full.isNull())
    from PySide6.QtCore import Qt
    check("配不准的 C 默认不勾", dialog.table.item(1, 0).checkState() == Qt.Unchecked)
    dialog.same_radio.setChecked(True)
    dialog.table.item(1, 0).setCheckState(Qt.Checked)
    same = dialog.chosen()
    check("沿用像素坐标：坐标不变；手动勾上的 C 也给", same["B"][0]["center"] == [60.0, 70.0]
          and "C" in same)
    dialog.deleteLater()


def test_window(tmp):
    from safi_qt import app as A
    from safi_qt.dialogs import roi_map
    reference = field()
    images = {"A": reference, "B": ndimage.shift(reference, (2.0, 5.0), order=3, mode="nearest")}
    with patch.object(M, "SETTINGS", os.path.join(tmp, "none", "settings.json")), \
            patch.object(M, "RECENTS", os.path.join(tmp, "recents.json")), \
            patch.object(M, "RUNS_DIR", os.path.join(tmp, "runs")), \
            patch.object(roi_map.RoiMapDialog, "exec", lambda self: self._apply()):
        window = A.MainWindow()
        window.model.dataset_rows = [{"name": "A", "path": "A", "enabled": True},
                                     {"name": "B", "path": "B", "enabled": True}]
        window.refresh_datasets()
        window.model.set("analysis_rois_by_dataset", json.dumps({"*": [ROI]}))
        window._analysis_preview = lambda name: images[name]
        window._mask_dataset = lambda: "A"
        window.map_analysis_rois()
        mapping = json.loads(window.model.get("analysis_rois_by_dataset"))
        check("B 得到单独设置的、移过去的 ROI", "B" in mapping
              and abs(mapping["B"][0]["center"][0] - 62.0) < 0.3
              and abs(mapping["B"][0]["center"][1] - 75.0) < 0.3, str(mapping.get("B")))
        check("本批默认保留", mapping["*"][0]["center"] == [60.0, 70.0])
        check("面板切到 ROI 模式", window.model.get("mask_whole_im") == "0")
        window.deleteLater()


def main():
    test_shift()
    test_dialog()
    with tempfile.TemporaryDirectory() as tmp:
        with patch.object(M, "STEP_STATUS", os.path.join(tmp, "status.json")):
            test_window(tmp)
    total = passed + failed
    print(f"ROI mapping (D-063): {passed}/{total} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

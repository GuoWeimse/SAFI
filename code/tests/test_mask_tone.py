"""Fig.2's mask brightness and contrast, and the panel's window for them.

2026-11-05 (D-045, D-046, operator's request): the mask is drawn brighter,
with its white point at its own 99.9th percentile, and the panel has a window
to set brightness and contrast with the mask on screen. Both are display
settings: the mask file is read, never changed.
"""
from __future__ import annotations

import os
import sys
import tempfile
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PIL import Image

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)
import safi_mask_tone as tone  # noqa: E402

count = 0


def check(label, condition, detail=""):
    global count
    count += 1
    if not condition:
        raise AssertionError(label + (f": {detail}" if detail else ""))
    print("  ok  " + label)


def main():
    # -------------------------------------------------------------- the rule
    field = np.full((40, 40), 20000, np.uint16)       # median 20000
    field[10:12] = 15000                              # a dark rod
    field[30:] = 24000                                # the 99.9th percentile
    check("默认（1, 1）：黑点 0，白点为 mask 自己的 99.9 百分位",
          tone.display_range(field) == (0.0, 24000.0))
    black, white = tone.display_range(field, 2.0, 1.0)
    check("亮度 2：显示范围减半，整体亮一倍", black == 0.0 and abs(white - 12000.0) < 1e-9)
    usual, steep = tone.grey(field, 1.0, 1.0), tone.grey(field, 1.0, 3.0)
    check("对比度以中位数为支点：中位数处的灰度不变", np.isclose(steep[0, 0], usual[0, 0]))
    check("对比度 3：棒比周围暗的程度变为三倍",
          np.isclose(steep[0, 0] - steep[10, 0], 3 * (usual[0, 0] - usual[10, 0])))
    check("平的图、不大于 0 的数值：按类型满量程显示（MATLAB 的做法）",
          tone.display_range(np.full((8, 8), 7, np.uint16)) is None
          and tone.display_range(field, 0.0, 1.0) is None
          and np.allclose(tone.grey(np.full((8, 8), 255, np.uint8), 2.0, 2.0), 1.0))
    colour = np.zeros((8, 8, 3), np.uint8)
    colour[..., 0] = 255
    colour[2:, :, 1] = 90
    check("已用满 255 的 8 位彩色 mask 在默认下不变",
          np.allclose(tone.grey(colour), colour / 255.0))

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "mask.tif")
        Image.fromarray(field).save(path)
        pixels = tone.read(path)
        moved = path + ".moved"
        os.replace(path, moved)                       # fails while held open
        check("读出的 mask 与文件相同，读完不占着文件", np.array_equal(pixels, field))
        rgba = os.path.join(tmp, "rgba.png")
        Image.fromarray(np.zeros((8, 8, 4), np.uint8)).save(rgba)
        check("RGBA 的 mask 去掉 alpha", tone.read(rgba).shape == (8, 8, 3))

        # ---------------------------------------------------------- the window
        from PySide6.QtWidgets import QApplication, QPushButton
        QApplication.instance() or QApplication(sys.argv)
        from safi_qt.dialogs.mask_tone import MaskToneDialog
        dialog = MaskToneDialog([("全局 · mask.tif", moved)], 1.0, 1.0)
        before = dialog.dots.pixmap().toImage()
        check("打开就显示两张预览和显示范围",
              not before.isNull() and not dialog.lines.pixmap().isNull()
              and "24000" in dialog.window.text(), dialog.window.text())
        dialog.sliders["contrast"].setValue(300)
        check("拖对比度滑块：数值框跟着变，预览重画",
              dialog.tone["contrast"] == 3.0 and float(dialog.edits["contrast"].text()) == 3.0
              and dialog.dots.pixmap().toImage() != before)
        dialog.edits["brightness"].setText("4.5")
        dialog.edits["brightness"].editingFinished.emit()
        check("数值框可以填超出滑块的数，滑块停在头上",
              dialog.tone["brightness"] == 4.5 and dialog.sliders["brightness"].value() == 300)
        dialog.edits["brightness"].setText("0")
        dialog.edits["brightness"].editingFinished.emit()
        check("不大于 0 的数不收，退回原值",
              dialog.tone["brightness"] == 4.5 and float(dialog.edits["brightness"].text()) == 4.5)
        dialog.reset()
        check("恢复默认回到 1、1", dialog.tone == {"brightness": 1.0, "contrast": 1.0}
              and dialog.sliders["contrast"].value() == 100)
        dialog.sliders["brightness"].setValue(150)
        dialog._accept()
        check("确定后交出（亮度, 对比度）", dialog.values == (1.5, 1.0), str(dialog.values))
        check("取消时不交出", MaskToneDialog([], 1.0, 1.0).values is None)
        check("没有 mask 也能打开并说明", "没有可预览的 mask" in MaskToneDialog([], 1, 1).path.text())
        broken = MaskToneDialog([("x", os.path.join(tmp, "gone.tif"))], 1, 1)
        check("mask 打不开时说明，不抛错", "打不开" in broken.path.text())

        # ------------------------------------- exporting the adjusted mask, D-048
        movie = os.path.join(tmp, "movie")
        os.makedirs(movie)
        out = os.path.join(tmp, "out")
        os.makedirs(out)
        check("导出：只收 .png / .tif / .tiff",
              "只能存成" in tone.export_problem(os.path.join(out, "x.jpg")))
        check("导出：不能叫 mask.png 等（会被当成 mask 再调一次）",
              "不能叫" in tone.export_problem(os.path.join(out, "mask.png")))
        own = os.path.join(out, "optical.png")             # a mask chosen by hand
        check("导出：不能覆盖原来的 mask", "不能覆盖" in tone.export_problem(own, own))
        check("导出：影片文件夹里不能存 .tif（会被当成一帧），.png 可以",
              "一帧" in tone.export_problem(os.path.join(movie, "a.tif"), moved, [movie])
              and tone.export_problem(os.path.join(movie, "a.png"), moved, [movie]) == ""
              and tone.export_problem(os.path.join(out, "a.tif"), moved, [movie]) == "")
        picture = os.path.join(out, "shown.png")
        tone.export(field, picture, 1.0, 3.0, source=moved)
        with Image.open(picture) as image:
            saved, description = np.asarray(image), image.info.get("Description", "")
        check("导出的是预览里点图底图的样子，8 位，注明来源与亮度、对比度",
              saved.dtype == np.uint8
              and np.array_equal(saved, np.round(tone.grey(field, 1.0, 3.0) * 255).astype(np.uint8))
              and "contrast 3" in description and "mask.tif.moved" in description,
              description)
        tiff = os.path.join(out, "shown.tif")
        tone.export(colour, tiff, 1.0, 1.0, source=moved)
        with Image.open(tiff) as image:
            check("彩色 mask 也能导出成 TIFF", image.mode == "RGB" and image.size == (8, 8))

        from safi_qt.dialogs import mask_tone
        offered, warned = [], []
        real_dialog, real_box = mask_tone.QFileDialog, mask_tone.QMessageBox
        mask_tone.QMessageBox = SimpleNamespace(warning=lambda *a: warned.append(a[2]))
        try:
            window = MaskToneDialog([("全局 · mask.tif", moved)], 1.5, 2.0,
                                    out_dir=out, movie_dirs=[movie])
            for target in (os.path.join(out, "mask.png"), os.path.join(out, "for_slides.png")):
                mask_tone.QFileDialog = SimpleNamespace(
                    getSaveFileName=lambda *a, target=target: offered.append(a[2]) or (target, ""))
                window.export()
        finally:
            mask_tone.QFileDialog, mask_tone.QMessageBox = real_dialog, real_box
        check("导出对话框先停在输出目录，文件名带亮度和对比度",
              offered[0] == os.path.join(out, "mask.tif_b1.5_c2.png"), str(offered))
        check("起了不行的名字：说明原因，不写文件",
              len(warned) == 1 and "不能叫" in warned[0]
              and not os.path.exists(os.path.join(out, "mask.png")))
        check("导出成功：写出文件、记下、窗口里写明",
              window.exported == [os.path.join(out, "for_slides.png")]
              and os.path.isfile(os.path.join(out, "for_slides.png"))
              and "已导出" in window.export_note.text())
        check("没有 mask 时导出按钮不可用", not MaskToneDialog([], 1, 1).export_button.isEnabled())
        check("mask 文件没有被改动", np.array_equal(tone.read(moved), field))

        # -------------------------------------------- the panel around it
        from safi_qt import app as A
        from safi_qt import model as M
        from safi_qt.dialogs import filter_preview, mask_tone
        from safi_qt.panels.data import DataPage
        from safi_qt.panels.filter_page import FilterPage
        model = M.Model()
        model.set("src", tmp)
        for name in ("a", "b", "c"):
            os.makedirs(os.path.join(tmp, name))
        model.dataset_rows = [
            {"enabled": True, "name": name, "path": name, "shape": [40, 40],
             "mask": "" if name == "c" else moved, "concentration_nm": 1.0,
             "role": "sample", "fluorophore": "Cy5", "reference": name == "a",
             "threshold_k": None} for name in ("a", "b", "c")]
        choices = model.mask_choices()
        check("可预览的 mask：同一张只列一次，没有 mask 的数据集不列",
              choices == [("a · 手动 · mask.tif.moved", moved)], str(choices))
        model.set("global_mask", moved)
        check("设了全局 mask 时只列它",
              model.mask_choices() == [("全局 · mask.tif.moved", moved)], str(model.mask_choices()))

        made, log = [], []

        class Stub:
            def __init__(self, masks, brightness, contrast, parent=None, **places):
                made.append((masks, brightness, contrast, places))
                self.values = (1.5, 2.5)
                self.exported = [os.path.join(out, "for_slides.png")]

            def exec(self):
                return 1

        real = mask_tone.MaskToneDialog
        mask_tone.MaskToneDialog = Stub
        try:
            model.set("fig2_mask_brightness", "abc")
            A.MainWindow.edit_mask_tone(SimpleNamespace(
                model=model, shell=SimpleNamespace(console=SimpleNamespace(append=log.append))))
        finally:
            mask_tone.MaskToneDialog = real
        check("编辑窗从当前参数开始（读不了的按 1），列出可预览的 mask",
              made[0][:3] == (model.mask_choices(), 1.0, 1.0), str(made))
        check("导出先停在输出目录；三个影片文件夹都不许存 .tif",
              made[0][3]["out_dir"] == model.get("out").strip()
              and sorted(made[0][3]["movie_dirs"])
              == sorted(os.path.join(tmp, name) for name in ("a", "b", "c")), str(made[0][3]))
        check("确定后写回两个参数，导出与参数都记日志",
              float(model.get("fig2_mask_brightness")) == 1.5
              and float(model.get("fig2_mask_contrast")) == 2.5 and "对比度 2.5" in log[-1]
              and any("导出调整后的 mask" in line and "for_slides.png" in line for line in log),
              str(log))
        model.set("fig2_mask_contrast", "0")
        check("对比度不大于 0 时拦下 1c",
              "图 2 底图对比度必须大于 0" in model.validate(model.collect(), ["step3c_filter.py"]))
        model.set("fig2_mask_contrast", "1")

        heard = []
        for page in (DataPage(model), FilterPage(model)):
            page.mask_tone_requested.connect(lambda: heard.append(1))
            [b for b in page.findChildren(QPushButton) if "亮度 / 对比度" in b.text()][0].click()
        check("数据页和事件筛选页都有打开编辑窗的按钮", heard == [1, 1])
        check("事件筛选页与 1c 预览都能改对比度",
              FilterPage(model).fig2_contrast_entry.text() == model.get("fig2_mask_contrast")
              and "fig2_mask_contrast" in filter_preview.KEYS)

    print(f"\n图 2 底图亮度/对比度: {count} 项全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())

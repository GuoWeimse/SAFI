"""Fig.2's mask brightness and contrast, set with the mask on screen (D-046).

The operator asked for a way to edit the mask's brightness and contrast in
the panel. Both are display settings (``fig2_mask_brightness``,
``fig2_mask_contrast``, safi_mask_tone): the mask file is never changed. The
two previews are the mask as 1c draws it -- under the dots, and as grey lines
under the density map -- with the same code 1c uses. The operator then asked
to be able to save the adjusted mask: 「导出调整后的 mask…」 writes what the
first preview shows as a new 8-bit picture (D-048).
"""
from __future__ import annotations

import os
import sys

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QDialog, QFileDialog, QHBoxLayout, QLabel, QMessageBox, QSlider, QVBoxLayout,
    QWidget,
)

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import safi_fig2_density  # noqa: E402
import safi_mask_tone  # noqa: E402

from ..model import fmt  # noqa: E402
from ..widgets import (  # noqa: E402
    Card, FieldGrid, S, button, column, combo, label, number_edit, row,
)

PREVIEW = 320                    # px across each preview
STEPS = 100                      # slider steps per 1.0
LIMITS = {"brightness": (0.1, 3.0), "contrast": (0.1, 5.0)}
CAPTIONS = {"brightness": "亮度", "contrast": "对比度"}


def to_pixmap(grey, size=PREVIEW) -> QPixmap:
    """A 0..1 grey (or colour) array as a pixmap ``size`` across."""
    pixels = np.ascontiguousarray((np.clip(grey, 0.0, 1.0) * 255 + 0.5).astype(np.uint8))
    height, width = pixels.shape[:2]
    # QImage borrows the buffer; copy() before it goes away
    if pixels.ndim == 2:
        image = QImage(pixels.data, width, height, width, QImage.Format_Grayscale8)
    else:
        image = QImage(pixels.data, width, height, 3 * width, QImage.Format_RGB888)
    return QPixmap.fromImage(image.copy()).scaled(
        size, size, Qt.KeepAspectRatio, Qt.SmoothTransformation)


class MaskToneDialog(QDialog):
    """``masks`` is ``[(label, path)]``; ``values`` is ``(brightness,
    contrast)`` once accepted, else None; ``exported`` the pictures saved.

    ``out_dir`` is where an export is offered first; ``movie_dirs`` are the
    movie folders, where a .tif would be read as a frame (D-048).
    """

    def __init__(self, masks, brightness=1.0, contrast=1.0, parent=None,
                 out_dir="", movie_dirs=()):
        super().__init__(parent)
        self.setWindowTitle("图 2 底图（mask）亮度 / 对比度")
        self.setModal(True)
        self.masks = list(masks)
        self.tone = {"brightness": float(brightness), "contrast": float(contrast)}
        self.values = None
        self.out_dir = out_dir
        self.movie_dirs = tuple(movie_dirs)
        self.exported = []
        self.loaded = {}                     # path -> (pixels, density lines)
        self.current = None

        view = Card("mask 预览", "只改图 2 的显示，mask 文件不变；确定后存进参数，1c 出图与 1c 预览都按它画")
        self.choice = combo(300)
        self.choice.addItems([text for text, _path in self.masks])
        view.add(row(label("预览哪张", "FieldLabel"), self.choice, None))
        self.path = label("", "FieldHint", wrap=True)
        view.add(self.path)
        self.dots, self.lines = QLabel(), QLabel()
        for picture in (self.dots, self.lines):
            picture.setFixedSize(PREVIEW, PREVIEW)
            picture.setAlignment(Qt.AlignCenter)
            picture.setWordWrap(True)
        view.add(row(column(label("点图的底图", "FieldLabel"), self.dots),
                     column(label("密度版的底图（灰线）", "FieldLabel"), self.lines), None))
        self.window = label("", "FieldHint", wrap=True)
        view.add(self.window)
        self.export_button = button(
            "导出调整后的 mask…", on_click=self.export,
            tip="把当前亮度、对比度下的 mask 存成 8 位 PNG / TIFF，放幻灯片或论文用；"
                "原来的 mask 不变，1c 也不读它")
        self.export_note = label("", "FieldHint", wrap=True)
        view.add(row(self.export_button, None))
        view.add(self.export_note)

        tone = Card("亮度 / 对比度",
                    "1 = 默认。亮度越大越亮；对比度越大，棒与周围的明暗差越大")
        grid = FieldGrid(70)
        self.sliders, self.edits = {}, {}
        for key in ("brightness", "contrast"):
            slider = QSlider(Qt.Horizontal)
            low, high = LIMITS[key]
            slider.setRange(int(round(low * STEPS)), int(round(high * STEPS)))
            edit = number_edit(70)
            holder = QWidget()
            line = QHBoxLayout(holder)
            line.setContentsMargins(0, 0, 0, 0)
            line.setSpacing(S["sm"])
            line.addWidget(slider, 1)
            line.addWidget(edit)
            grid.add_row(CAPTIONS[key], holder, wide=True)
            self.sliders[key], self.edits[key] = slider, edit
            slider.valueChanged.connect(lambda value, key=key: self._slid(key, value))
            edit.editingFinished.connect(lambda key=key: self._typed(key))
        tone.add(grid)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(S["lg"], S["lg"], S["lg"], S["lg"])
        outer.setSpacing(S["md"])
        outer.addWidget(view)
        outer.addWidget(tone)
        outer.addLayout(row(button("恢复默认（1, 1）", on_click=self.reset), None,
                            button("取消", on_click=self.reject),
                            button("确定", "Primary", self._accept)))

        self._show_tone()
        self.choice.currentIndexChanged.connect(self._load)
        self._load(0)

    # ---------------------------------------------------------------- values
    def _show_tone(self):
        for key, value in self.tone.items():
            slider = self.sliders[key]
            slider.blockSignals(True)
            slider.setValue(int(round(min(max(value, LIMITS[key][0]), LIMITS[key][1]) * STEPS)))
            slider.blockSignals(False)
            self.edits[key].setText(fmt(round(value, 3)))

    def _slid(self, key, value):
        self.tone[key] = value / STEPS
        self.edits[key].setText(fmt(self.tone[key]))
        self.redraw()

    def _typed(self, key):
        """A typed value may go past the slider's ends; it has to be above 0."""
        try:
            value = float(self.edits[key].text())
        except ValueError:
            value = float("nan")
        if np.isfinite(value) and value > 0:
            self.tone[key] = value
        self._show_tone()
        self.redraw()

    def reset(self):
        self.tone = {"brightness": 1.0, "contrast": 1.0}
        self._show_tone()
        self.redraw()

    def _accept(self):
        self.values = (self.tone["brightness"], self.tone["contrast"])
        self.accept()

    def export(self):
        """Save the mask as previewed, as a new picture (D-048)."""
        if self.current is None:
            return
        source = self.masks[self.choice.currentIndex()][1]
        brightness, contrast = self.tone["brightness"], self.tone["contrast"]
        stem = os.path.splitext(os.path.basename(source))[0]
        start = os.path.join(self.out_dir or os.path.dirname(source),
                             f"{stem}_b{brightness:g}_c{contrast:g}.png")
        path, _ = QFileDialog.getSaveFileName(
            self, "导出调整后的 mask", start, "PNG 图像 (*.png);;TIFF 图像 (*.tif *.tiff)")
        if not path:
            return
        path = os.path.normpath(path)
        problem = safi_mask_tone.export_problem(path, source, self.movie_dirs)
        if not problem:
            try:
                safi_mask_tone.export(self.current[0], path, brightness, contrast, source)
            except (OSError, ValueError) as exc:
                problem = f"写不进去：{exc}"
        if problem:
            QMessageBox.warning(self, "没有导出", problem)
            return
        self.exported.append(path)
        self.export_note.setText(f"已导出：{path}（亮度 {brightness:g}，对比度 {contrast:g}）")

    # --------------------------------------------------------------- picture
    def _load(self, index):
        self.current = None
        if not 0 <= index < len(self.masks):
            self.path.setText("没有可预览的 mask：先扫描实验目录、给数据集选 mask 或「一键选择 mask」。"
                              "这里仍可改数值。")
            self.redraw()
            return
        path = self.masks[index][1]
        self.path.setText(path)
        if path not in self.loaded:
            try:
                pixels = safi_mask_tone.read(path)
            except OSError as exc:
                self.path.setText(f"{path}：打不开（{exc}）")
                self.redraw()
                return
            self.loaded[path] = (pixels, safi_fig2_density.plate_lines(pixels))
        self.current = self.loaded[path]
        self.redraw()

    def redraw(self):
        self.export_button.setEnabled(self.current is not None)
        if self.current is None:
            for picture in (self.dots, self.lines):
                picture.setPixmap(QPixmap())
                picture.setText("（没有图）")
            self.window.setText("")
            return
        pixels, lines = self.current
        brightness, contrast = self.tone["brightness"], self.tone["contrast"]
        self.dots.setPixmap(to_pixmap(safi_mask_tone.grey(pixels, brightness, contrast)))
        self.lines.setPixmap(to_pixmap(
            safi_fig2_density.tone_plate(lines, brightness, contrast)))
        window = safi_mask_tone.display_range(pixels, brightness, contrast)
        if window is None:
            self.window.setText("这张 mask 是平的，按原样显示")
        elif pixels.ndim == 3:
            self.window.setText("彩色 mask：三个通道按同一显示范围缩放")
        else:
            kind = pixels.dtype
            top = (f"，类型满量程 {np.iinfo(kind).max}（MATLAB 按它显示）"
                   if np.issubdtype(kind, np.integer) else "")
            self.window.setText(f"点图：mask 值 {window[0]:.0f} 及以下显示为黑、{window[1]:.0f} 及以上"
                                f"显示为白{top}")

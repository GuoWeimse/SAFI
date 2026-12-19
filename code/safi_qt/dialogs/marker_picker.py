"""Click position markers, or xcorr reference ROIs, on a mean projection.

The equivalent of the ginput call in ``dftcorr_pos_marker_v3.m``, minus the
guessing: the automatic pick is shown first so there is something to judge, and
every marker can be moved or removed before accepting.

The projection is turned into a QImage straight from the array. The tkinter
version rendered it through a matplotlib figure saved as
``_marker_preview.png`` *in the source directory* and read back as a
PhotoImage -- a write into the checkout every time the dialog opened, and a
file left behind if the remove failed.
"""
from __future__ import annotations

import os
import sys

import numpy as np
from PySide6.QtCore import QPoint, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QDialog, QMessageBox, QVBoxLayout, QWidget

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from ..widgets import S, button, label, row  # noqa: E402

MARK = "#2ee6a0"
CANVAS = 720


def to_pixmap(image, size=CANVAS) -> tuple[QPixmap, float]:
    """Percentile-stretched, inferno-mapped pixmap plus its scale factor."""
    array = np.asarray(image, dtype=float)
    lo, hi = np.percentile(array, [1, 99.8])
    hi = max(hi, lo + 1e-6)
    normalised = np.clip((array - lo) / (hi - lo), 0.0, 1.0)

    from matplotlib import colormaps
    lut = (colormaps["inferno"](np.linspace(0, 1, 256))[:, :3] * 255)
    indexed = (normalised * 255).astype(np.uint8)
    rgb = lut.astype(np.uint8)[indexed]           # (h, w, 3)

    height, width = indexed.shape
    # QImage needs a contiguous buffer that outlives it, hence the copy()
    buffer = np.ascontiguousarray(rgb)
    qimage = QImage(buffer.data, width, height, 3 * width,
                    QImage.Format_RGB888).copy()
    scale = size / max(height, width)
    pixmap = QPixmap.fromImage(qimage).scaled(
        int(round(width * scale)), int(round(height * scale)),
        Qt.KeepAspectRatio, Qt.SmoothTransformation)
    return pixmap, scale


class _Canvas(QWidget):
    """Shows the projection and the markers; left adds, right removes."""

    changed = Signal()

    def __init__(self, pixmap, scale, points, box_size=None, parent=None):
        super().__init__(parent)
        self.pixmap = pixmap
        self.scale = scale
        self.points = points
        self.box_size = box_size
        self.setFixedSize(pixmap.size())
        self.setCursor(Qt.CrossCursor)

    def to_image(self, x, y):
        return y / self.scale, x / self.scale         # (row, col)

    def to_canvas(self, r, c):
        return c * self.scale, r * self.scale

    def mousePressEvent(self, event):
        row_col = self.to_image(event.position().x(), event.position().y())
        if event.button() == Qt.LeftButton:
            self.points.append(row_col)
        elif event.button() == Qt.RightButton and self.points:
            r, c = row_col
            distances = [(pr - r) ** 2 + (pc - c) ** 2
                         for pr, pc in self.points]
            self.points.pop(int(np.argmin(distances)))
        else:
            return
        self.update()
        self.changed.emit()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.drawPixmap(0, 0, self.pixmap)
        painter.setRenderHint(QPainter.Antialiasing)
        pen = QPen(QColor(MARK), 2)
        painter.setPen(pen)
        font = QFont(self.font())
        font.setBold(True)
        painter.setFont(font)
        for index, (r, c) in enumerate(self.points, 1):
            x, y = self.to_canvas(r, c)
            if self.box_size:
                half = self.box_size * self.scale / 2
                painter.drawRect(QRectF(x - half, y - half,
                                        2 * half, 2 * half))
            painter.drawEllipse(QPoint(int(x), int(y)), 11, 11)
            painter.drawText(QPoint(int(x) + 16, int(y) - 10), str(index))
        painter.end()


class MarkerPicker(QDialog):
    def __init__(self, image, initial=None, n_default=2, box_size=None,
                 required_count=None, title=None, auto_candidates=None,
                 parent=None):
        super().__init__(parent)
        self.setWindowTitle(
            title or "选择位置标记点 — 左键添加，右键删除最近的一个")
        self.setModal(True)
        self.image = np.asarray(image)
        self.result = None
        self.box_size = box_size
        self.required_count = required_count
        self.points = [tuple(float(v) for v in p) for p in (initial or [])]
        self.auto_candidates = (None if auto_candidates is None else
                                [tuple(float(v) for v in p)
                                 for p in auto_candidates])

        pixmap, scale = to_pixmap(self.image)
        self.canvas = _Canvas(pixmap, scale, self.points, box_size)
        self.canvas.changed.connect(self._refresh)

        if self.auto_candidates is None:
            auto = button(f"自动选 {n_default} 个最亮点",
                          on_click=lambda: self._auto(n_default))
        else:
            auto = button("恢复推荐的三个区域",
                          on_click=self._restore_recommendations)
        self.info = label("", "FieldHint")
        self.ok_btn = button("确定", "Primary", self._accept)

        roi_mode = box_size is not None and required_count == 3
        help_text = ("为当前浓度确认三个纹理稳定、互不重叠的方形 ROI。"
                     "每个 ROI 独立测量；至少两个结果须在 0.5 px 内一致。"
                     if roi_mode else
                     "标记点要选常亮、不闪烁的物体；每个浓度的坐标独立保存。")

        outer = QVBoxLayout(self)
        outer.setContentsMargins(S["lg"], S["md"], S["lg"], S["md"])
        outer.setSpacing(S["sm"])
        outer.addLayout(row(auto, button("清除", on_click=self._clear),
                            self.info, None,
                            button("取消", on_click=self.reject),
                            self.ok_btn))
        outer.addWidget(self.canvas, 0, Qt.AlignCenter)
        outer.addWidget(label(help_text, "FieldHint", wrap=True))
        self._refresh()

    # ----------------------------------------------------------------- state
    def _valid(self):
        if self.required_count is None:
            return bool(self.points)
        if len(self.points) != self.required_count:
            return False
        if not self.box_size:
            return True
        import safi_drift
        try:
            safi_drift.validate_xcorr_rois(self.points, self.image.shape,
                                           self.box_size)
        except safi_drift.DriftRoiError:
            return False
        return True

    def _refresh(self):
        valid = self._valid()
        self.ok_btn.setEnabled(valid)
        shown = "  ".join(f"({int(r)},{int(c)})" for r, c in self.points)
        if self.required_count is not None:
            suffix = ("，可确定" if valid
                      else f"，需恰好 {self.required_count} 个合法区域")
        else:
            suffix = ""
        self.info.setText(f"{len(self.points)} 个：{shown}{suffix}"
                          if self.points else "还没有选点")
        self.canvas.update()

    # --------------------------------------------------------------- actions
    def _auto(self, n):
        import safi_drift
        self.points[:] = [tuple(float(v) for v in m)
                          for m in safi_drift.auto_markers(self.image, n)]
        self._refresh()

    def _restore_recommendations(self):
        self.points[:] = list(self.auto_candidates)
        self._refresh()

    def _clear(self):
        self.points.clear()
        self._refresh()

    def _accept(self):
        if not self._valid():
            QMessageBox.information(
                self, "区域还不能使用",
                f"请保留恰好 {self.required_count} 个不重叠且在图内的区域。"
                if self.required_count is not None
                else "至少选一个标记点，或点取消。")
            return
        self.result = [(round(r, 1), round(c, 1)) for r, c in self.points]
        self.accept()

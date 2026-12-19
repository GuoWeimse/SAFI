"""Add, move, exclude and freeze the particle master table.

Particle numbers are stable by construction: they are assigned once and never
renumbered. Excluding a particle keeps its id and marks it out rather than
deleting the row, so a number that appears in one analysis means the same
object in the next -- renumbering after every edit would quietly invalidate
every figure that cites a particle by index.

Freezing writes ``particle_master_<content hash>.npz``. The hash covers the
coordinates, ids, inclusion flags, source draft and registration, because the
configuration cannot distinguish two different hand edits.
"""
from __future__ import annotations

import os
import sys

import numpy as np
from PySide6.QtCore import QPoint, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QDialog, QMessageBox, QVBoxLayout, QWidget

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import safi_store  # noqa: E402

from ..widgets import S, button, combo, label, row  # noqa: E402
from .marker_picker import to_pixmap  # noqa: E402

INCLUDED = "#2ee6a0"
EXCLUDED = "#ff6b5f"
CANVAS = 720


class _Canvas(QWidget):
    """Left adds or drags, right excludes or restores."""

    edited = Signal()

    def __init__(self, pixmap, scale, editor, parent=None):
        super().__init__(parent)
        self.pixmap = pixmap
        self.scale = scale
        self.editor = editor
        self._drag = None
        self.setFixedSize(pixmap.size())
        self.setCursor(Qt.CrossCursor)

    def set_pixmap(self, pixmap):
        self.pixmap = pixmap
        self.update()

    def to_image(self, x, y):
        return y / self.scale, x / self.scale

    def to_canvas(self, r, c):
        return c * self.scale, r * self.scale

    def _nearest(self, r, c, max_px=14):
        points = self.editor.points
        if not points:
            return None
        distances = [np.hypot(p[0] - r, p[1] - c) for p in points]
        index = int(np.argmin(distances))
        return index if distances[index] * self.scale <= max_px else None

    def mousePressEvent(self, event):
        r, c = self.to_image(event.position().x(), event.position().y())
        index = self._nearest(r, c)
        if event.button() == Qt.LeftButton:
            if index is None:
                self.editor.add_point(r, c)
            else:
                self._drag = index
        elif event.button() == Qt.RightButton and index is not None:
            self.editor.toggle_point(index)
        self.update()
        self.edited.emit()

    def mouseMoveEvent(self, event):
        if self._drag is None:
            return
        self.editor.points[self._drag] = list(
            self.to_image(event.position().x(), event.position().y()))
        self.update()
        self.edited.emit()

    def mouseReleaseEvent(self, event):
        if self._drag is not None:
            self.editor.mark_moved(self._drag)
            self._drag = None
            self.update()
            self.edited.emit()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.drawPixmap(0, 0, self.pixmap)
        painter.setRenderHint(QPainter.Antialiasing)
        font = QFont(self.font())
        font.setBold(True)
        painter.setFont(font)
        for index, (pid, (r, c)) in enumerate(
                zip(self.editor.ids, self.editor.points)):
            x, y = self.to_canvas(r, c)
            on = self.editor.included[index]
            pen = QPen(QColor(INCLUDED if on else EXCLUDED), 2)
            if not on:
                pen.setStyle(Qt.DashLine)
            painter.setPen(pen)
            painter.drawEllipse(QPoint(int(x), int(y)), 9, 9)
            painter.setPen(QPen(QColor(INCLUDED if on else EXCLUDED)))
            painter.drawText(QPoint(int(x) + 12, int(y) - 8), str(pid))
        painter.end()


class ParticleEditor(QDialog):
    def __init__(self, image, centres, source_hash, pixel_nm,
                 registration=None, on_freeze=None, log=print, ids=None,
                 included=None, status=None, out=None, mean_projection=None,
                 parent=None):
        super().__init__(parent)
        self.setWindowTitle("颗粒主表编辑 — 左键新增/拖动，右键排除或恢复")
        self.setModal(True)
        self.image = np.asarray(image)
        self.mean_projection = mean_projection
        self.pixel_nm = pixel_nm
        self.source_hash = source_hash
        self.registration = registration or {}
        self.on_freeze = on_freeze
        self.log = log
        self.out = out
        self.result = None

        centres = np.asarray(centres, float).reshape(-1, 2)
        self.points = [list(p) for p in centres]
        # Reopening a frozen master must not renumber it or resurrect the
        # particles it excluded. Defaulting these used to break that on every
        # reload, silently turning "particle 17" into a different object.
        self.ids = (list(range(len(centres))) if ids is None
                    else [int(i) for i in ids])
        self.included = ([True] * len(centres) if included is None
                         else [bool(v) for v in included])
        self.status = ([safi_store.EDIT_AUTO] * len(centres) if status is None
                       else [str(s) for s in status])
        if not (len(self.ids) == len(self.included) == len(self.status)
                == len(centres)):
            raise ValueError("颗粒主表的坐标、编号、包含状态、编辑状态长度不一致")
        self._next_id = (max(self.ids) + 1) if self.ids else 0

        self._pixmaps = {}
        pixmap, scale = self._pixmap_for("密度图")
        self.canvas = _Canvas(pixmap, scale, self)
        self.canvas.edited.connect(self._refresh)

        self.view = combo(140)
        self.view.addItems(["密度图"]
                           + (["均值投影"] if mean_projection is not None else []))
        self.view.currentTextChanged.connect(self._switch_view)
        self.info = label("", "FieldHint")

        outer = QVBoxLayout(self)
        outer.setContentsMargins(S["lg"], S["md"], S["lg"], S["md"])
        outer.setSpacing(S["sm"])
        outer.addLayout(row(self.view,
                            button("全部恢复", on_click=self._include_all),
                            self.info, None,
                            button("取消", on_click=self.reject),
                            button("冻结为主表", "Primary", self._freeze)))
        outer.addWidget(self.canvas, 0, Qt.AlignCenter)
        outer.addWidget(label(
            "编号一经分配就不再变动 —— 排除颗粒只是标记，不重新编号，"
            "否则引用了颗粒序号的图会在下次编辑后悄悄指向别的物体。",
            "FieldHint", wrap=True))
        self._refresh()

    # ------------------------------------------------------------------ view
    def _pixmap_for(self, key):
        if key not in self._pixmaps:
            array = (self.mean_projection if key == "均值投影"
                     else self.image)
            self._pixmaps[key] = to_pixmap(array, CANVAS)
        return self._pixmaps[key]

    def _switch_view(self, key):
        pixmap, _scale = self._pixmap_for(key)
        self.canvas.set_pixmap(pixmap)

    # ----------------------------------------------------------------- edits
    # Each mutator refreshes its own readout. The canvas also emits `edited`
    # after a click, but a programmatic edit has no click behind it, and a
    # counter that disagrees with the picture is worse than no counter.
    def add_point(self, r, c):
        self.ids.append(self._next_id)
        self._next_id += 1
        self.points.append([r, c])
        self.included.append(True)
        self.status.append(safi_store.EDIT_ADDED)
        self._refresh()

    def toggle_point(self, index):
        self.included[index] = not self.included[index]
        self.status[index] = (safi_store.EDIT_EXCLUDED
                              if not self.included[index]
                              else safi_store.EDIT_AUTO)
        self._refresh()

    def mark_moved(self, index):
        if self.status[index] == safi_store.EDIT_AUTO:
            self.status[index] = safi_store.EDIT_MOVED
        self._refresh()

    def _include_all(self):
        self.included = [True] * len(self.points)
        self.status = [safi_store.EDIT_AUTO if s == safi_store.EDIT_EXCLUDED
                       else s for s in self.status]
        self._refresh()
        self.canvas.update()

    def _refresh(self):
        live = sum(self.included)
        moved = sum(1 for s in self.status if s == safi_store.EDIT_MOVED)
        added = sum(1 for s in self.status if s == safi_store.EDIT_ADDED)
        self.info.setText(
            f"{live}/{len(self.points)} 个纳入　"
            f"（移动过 {moved}，新增 {added}，排除 {len(self.points) - live}）")

    # ---------------------------------------------------------------- freeze
    def _freeze(self):
        if not any(self.included):
            QMessageBox.information(self, "没有纳入任何颗粒",
                                    "至少要保留一个颗粒才能冻结。")
            return
        try:
            # out=, or the table lands in safi_config's default directory while
            # every other product goes to the one chosen on the panel -- and the
            # step scripts look in the panel's directory and would not find it
            path, digest = safi_store.save_particle_master(
                self.points, self.ids, self.included, self.source_hash,
                self.registration, self.status, self.pixel_nm, out=self.out)
        except Exception as exc:
            QMessageBox.critical(self, "冻结失败", str(exc))
            return
        self.result = {"path": path, "hash": digest}
        self.log(f"颗粒主表已冻结: {os.path.basename(path)}"
                 f"（{sum(self.included)}/{len(self.points)} 个纳入）")
        if self.on_freeze:
            self.on_freeze(path)
        self.accept()

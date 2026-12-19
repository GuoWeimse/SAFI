"""Edit finite camera-pixel rectangles without changing their stable IDs.

A Qt reimplementation of ``safi_roi_editor.RotatedROIEditor``. The geometry --
handle placement, hit testing, the local/image rotation transforms, the
undo/redo snapshots -- is the same, and every ROI still goes through
``safi_regional.validate_roi`` so an invalid rectangle can never be stored.

The tkinter editor rendered its preview by calling
``safi_gui.MarkerPicker._render``, so the ROI editor imported the panel it was
launched from. This one takes the array and paints it, which is also what lets
zooming redraw without writing a PNG to disk each time.
"""
from __future__ import annotations

import copy
import math
import os
import sys

import numpy as np
from PySide6.QtCore import QPoint, QPointF, Qt, Signal
from PySide6.QtGui import (
    QColor, QKeySequence, QPainter, QPen, QPolygonF, QShortcut,
)
from PySide6.QtWidgets import QDialog, QMessageBox, QVBoxLayout, QWidget

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import safi_regional as regional  # noqa: E402

from ..widgets import S, button, label, row, text_edit  # noqa: E402
from .marker_picker import to_pixmap  # noqa: E402

MIN_SIZE_PX = 1e-6
CANVAS = 720
SELECTED = "#2ee6a0"
UNSELECTED = "#ffcc33"
GHOST = "#8b929e"
HANDLE_FILL = "#111318"
HIT_PX = 8


class _Canvas(QWidget):
    changed = Signal()

    def __init__(self, editor, parent=None):
        super().__init__(parent)
        self.editor = editor
        self.setFixedSize(CANVAS, CANVAS)
        self.setCursor(Qt.CrossCursor)
        self.setMouseTracking(False)
        self._view_drag = None

    # ---------------------------------------------------------- transforms
    def mousePressEvent(self, event):
        x, y = event.position().x(), event.position().y()
        if event.button() in (Qt.MiddleButton, Qt.RightButton):
            self._view_drag = (x, y, self.editor.pan_x, self.editor.pan_y)
            return
        self.editor.begin_drag(x, y)
        self.update()
        self.changed.emit()

    def mouseMoveEvent(self, event):
        x, y = event.position().x(), event.position().y()
        if self._view_drag is not None:
            x0, y0, pan_x, pan_y = self._view_drag
            self.editor.pan_x, self.editor.pan_y = pan_x + x - x0, pan_y + y - y0
            self.update()
            return
        self.editor.drag_to(x, y)
        self.update()
        self.changed.emit()

    def mouseReleaseEvent(self, event):
        if self._view_drag is not None and event.button() in (
                Qt.MiddleButton, Qt.RightButton):
            self._view_drag = None
            return
        self.editor.end_drag(event.position().x(), event.position().y())
        self.update()
        self.changed.emit()

    def wheelEvent(self, event):
        factor = 1.15 if event.angleDelta().y() > 0 else 1 / 1.15
        self.editor.zoom_at(event.position().x(), event.position().y(), factor)
        self.update()

    # -------------------------------------------------------------- painting
    def paintEvent(self, event):
        editor = self.editor
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#0d0f13"))
        origin_x, origin_y = editor.view_origin()
        scaled = editor.pixmap.scaled(
            max(1, round(editor.display_width * editor.zoom)),
            max(1, round(editor.display_height * editor.zoom)),
            Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
        painter.drawPixmap(int(round(origin_x)), int(round(origin_y)), scaled)
        painter.setRenderHint(QPainter.Antialiasing)

        for roi in editor.ghost:
            self._draw(painter, roi, GHOST, dashed=True)
        for roi in editor.rois:
            chosen = roi["id"] == editor.selected_id
            self._draw(painter, roi, SELECTED if chosen else UNSELECTED,
                       selected=chosen)
        painter.end()

    def _draw(self, painter, roi, colour, selected=False, dashed=False):
        editor = self.editor
        pen = QPen(QColor(colour), 2)
        if dashed:
            pen.setStyle(Qt.DashLine)
        painter.setPen(pen)
        painter.setBrush(Qt.NoBrush)
        corners = [editor.to_display(*point)
                   for point in regional.roi_polygon(roi)]
        painter.drawPolygon(QPolygonF([QPointF(x, y) for x, y in corners]))

        cx, cy = editor.to_display(*roi["center"])
        painter.drawText(QPointF(cx + 8, cy - 8),
                         f"{roi['id']}: {roi['name']}")
        if not selected:
            return
        painter.setBrush(QColor(HANDLE_FILL))
        for x, y in corners:
            painter.drawRect(int(x) - 4, int(y) - 4, 8, 8)
        for point in editor.edge_handles(roi):
            x, y = editor.to_display(*point)
            painter.drawRect(int(x) - 4, int(y) - 4, 8, 8)
        hx, hy = editor.to_display(*editor.rotation_handle(roi))
        painter.setBrush(Qt.NoBrush)
        painter.drawLine(QPointF(cx, cy), QPointF(hx, hy))
        painter.setBrush(QColor(HANDLE_FILL))
        painter.drawEllipse(QPoint(int(hx), int(hy)), 5, 5)


class RotatedROIEditor(QDialog):
    def __init__(self, image, initial=None, ghost=None, title=None,
                 geometry_only=False, pixel_nm=1.0, parent=None):
        super().__init__(parent)
        self.setWindowTitle(title or "编辑区域 — 拖动中心移动、角点缩放、圆点旋转")
        self.setModal(True)
        self.image = np.asarray(image, float)
        if self.image.ndim != 2:
            raise ValueError("ROI 编辑器需要二维图像")
        self.result = None
        self.geometry_only = bool(geometry_only)
        self.pixel_nm = float(pixel_nm) if float(pixel_nm) > 0 else 1.0

        state = initial if isinstance(initial, dict) else {}
        rows = (state.get("rois", state.get("reference_rois", []))
                if state else (initial or []))
        self.rois = [regional.validate_roi(roi) for roi in rows]
        self.ghost = [regional.validate_roi(roi) for roi in (ghost or [])]
        self.selected_id = self.rois[-1]["id"] if self.rois else None
        try:
            stored_next = int(state.get("next_roi_id", state.get("next_id", 0)))
        except (TypeError, ValueError):
            stored_next = 0
        self._next_id = max(stored_next,
                            max([roi["id"] for roi in self.rois] + [0]) + 1)
        self.undo_stack, self.redo_stack, self._drag = [], [], None

        height, width = self.image.shape
        self.scale = CANVAS / max(height, width)
        self.display_width = round(width * self.scale)
        self.display_height = round(height * self.scale)
        self.zoom, self.pan_x, self.pan_y = 1.0, 0.0, 0.0
        self.pixmap, _scale = to_pixmap(self.image, CANVAS)

        self.canvas = _Canvas(self)
        self.canvas.changed.connect(self._refresh)

        self.delete_btn = button("删除", on_click=self._delete)
        self.name = text_edit(180)
        self.rename_btn = button(
            "改名", on_click=lambda: self._rename(self.name.text()))
        self.info = label("", "FieldHint")

        outer = QVBoxLayout(self)
        outer.setContentsMargins(S["lg"], S["md"], S["lg"], S["md"])
        outer.setSpacing(S["sm"])
        outer.addLayout(row(
            self.delete_btn,
            button("撤销", on_click=self.undo),
            button("恢复", on_click=self.redo),
            12, self.name, self.rename_btn,
            self.info, None,
            button("取消", on_click=self.reject),
            button("确定", "Primary", self._accept),
        ))
        outer.addWidget(self.canvas, 0, Qt.AlignCenter)
        outer.addWidget(label(
            "滚轮缩放，右键或中键平移。空白处拖出矩形可新建区域；"
            "逐浓度微调时只能改几何，不能增删或改名。", "FieldHint", wrap=True))

        if self.geometry_only:
            self.delete_btn.setEnabled(False)
            self.name.setEnabled(False)
            self.rename_btn.setEnabled(False)
        for keys in ("Delete", "Backspace"):
            shortcut = QShortcut(QKeySequence(keys), self.canvas)
            shortcut.activated.connect(self._delete)
        # D-063 (review 5.6): the buttons' keys, and the whole picture again
        from .. import shortcuts
        shortcuts.add(self, "Ctrl+Z", self.undo)
        shortcuts.add(self, "Ctrl+Y", self.redo)
        shortcuts.add(self, "Ctrl+Shift+Z", self.redo)
        shortcuts.add(self, "F", self.fit_view)
        self._refresh()

    # --------------------------------------------------------------- view
    def view_origin(self):
        return (CANVAS / 2 + self.pan_x - self.display_width * self.zoom / 2,
                CANVAS / 2 + self.pan_y - self.display_height * self.zoom / 2)

    def to_display(self, row_value, col_value):
        x0, y0 = self.view_origin()
        return (x0 + float(col_value) * self.scale * self.zoom,
                y0 + float(row_value) * self.scale * self.zoom)

    def to_image(self, x, y):
        x0, y0 = self.view_origin()
        return ((float(y) - y0) / (self.scale * self.zoom),
                (float(x) - x0) / (self.scale * self.zoom))

    def fit_view(self):
        self.zoom, self.pan_x, self.pan_y = 1.0, 0.0, 0.0
        self._refresh()

    def zoom_at(self, x, y, factor):
        before = self.to_image(x, y)
        self.zoom = max(0.2, min(12.0, self.zoom * factor))
        after = self.to_image(x, y)
        # keep the point under the cursor fixed
        self.pan_x += (after[1] - before[1]) * self.scale * self.zoom
        self.pan_y += (after[0] - before[0]) * self.scale * self.zoom

    # -------------------------------------------------------------- handles
    def rotation_handle(self, roi):
        roi = regional.validate_roi(roi)
        theta = math.radians(roi["angle_deg"])
        distance = roi["height_px"] / 2 + 18 / (self.scale * self.zoom)
        return (roi["center"][0] - distance * math.cos(theta),
                roi["center"][1] + distance * math.sin(theta))

    def edge_handles(self, roi):
        roi = regional.validate_roi(roi)
        return [self._local_to_image(roi, -roi["width_px"] / 2, 0),
                self._local_to_image(roi, roi["width_px"] / 2, 0),
                self._local_to_image(roi, 0, -roi["height_px"] / 2),
                self._local_to_image(roi, 0, roi["height_px"] / 2)]

    @staticmethod
    def _local_to_image(roi, local_x, local_y):
        theta = math.radians(roi["angle_deg"])
        return (roi["center"][0] + local_x * math.sin(theta)
                + local_y * math.cos(theta),
                roi["center"][1] + local_x * math.cos(theta)
                - local_y * math.sin(theta))

    def _hit(self, x, y):
        row_value, col_value = self.to_image(x, y)
        for roi in reversed(self.rois):
            hx, hy = self.to_display(*self.rotation_handle(roi))
            if np.hypot(x - hx, y - hy) <= HIT_PX:
                return roi, "rotate"
        for roi in reversed(self.rois):
            for corner in regional.roi_polygon(roi):
                cx, cy = self.to_display(*corner)
                if np.hypot(x - cx, y - cy) <= HIT_PX:
                    return roi, "corner"
        for roi in reversed(self.rois):
            for index, edge in enumerate(self.edge_handles(roi)):
                ex, ey = self.to_display(*edge)
                if np.hypot(x - ex, y - ey) <= HIT_PX:
                    return roi, "width" if index < 2 else "height"
        for roi in reversed(self.rois):
            if regional.select_roi_points(
                    np.array([[row_value, col_value]]), roi)[0][0]:
                return roi, "move"
        return None

    # ----------------------------------------------------------------- edits
    def _selected(self):
        for roi in self.rois:
            if roi["id"] == self.selected_id:
                return roi
        raise ValueError("请先选择一个 ROI")

    def _remember(self):
        self.undo_stack.append((copy.deepcopy(self.rois), self.selected_id))

    def _restore(self, state):
        self.rois, self.selected_id = copy.deepcopy(state[0]), state[1]

    def add_roi(self, center, width, height, angle=0.0):
        if self.geometry_only:
            raise ValueError("逐浓度微调只允许改变 ROI 几何")
        next_id = self._next_id
        roi = regional.validate_roi({
            "id": next_id, "name": f"ROI {next_id}", "center": list(center),
            "width_px": width, "height_px": height, "angle_deg": angle})
        self._remember()
        self.rois.append(roi)
        self._next_id += 1
        self.selected_id = next_id
        self.redo_stack.clear()
        # the interactive path refreshes via the canvas signal, but a
        # programmatic add has to do it itself or the readout stays stale
        self._refresh()
        self.canvas.update()
        return roi

    def _delete(self):
        if self.geometry_only or self.selected_id is None:
            return
        self._remember()
        self.rois = [roi for roi in self.rois if roi["id"] != self.selected_id]
        self.selected_id = self.rois[-1]["id"] if self.rois else None
        self.redo_stack.clear()
        self._refresh()
        self.canvas.update()

    def _rename(self, name):
        if self.geometry_only or self.selected_id is None:
            return
        roi = self._selected()
        self._remember()
        roi["name"] = str(name).strip() or f"ROI {roi['id']}"
        self.redo_stack.clear()
        self._refresh()
        self.canvas.update()

    def undo(self):
        if not self.undo_stack:
            return
        self.redo_stack.append((copy.deepcopy(self.rois), self.selected_id))
        self._restore(self.undo_stack.pop())
        self._refresh()
        self.canvas.update()

    def redo(self):
        if not self.redo_stack:
            return
        self.undo_stack.append((copy.deepcopy(self.rois), self.selected_id))
        self._restore(self.redo_stack.pop())
        self._refresh()
        self.canvas.update()

    # ------------------------------------------------------------------ drag
    def begin_drag(self, x, y):
        hit = self._hit(x, y)
        if hit is None:
            if self.geometry_only:
                return
            self._drag = {"kind": "create", "start": self.to_image(x, y)}
            return
        roi, kind = hit
        self.selected_id = roi["id"]
        self._remember()
        self.redo_stack.clear()
        self._drag = {"kind": kind, "start": self.to_image(x, y),
                      "roi": copy.deepcopy(roi)}

    def drag_to(self, x, y):
        if self._drag is None or self._drag["kind"] == "create":
            return
        row_value, col_value = self.to_image(x, y)
        roi, original = self._selected(), self._drag["roi"]
        kind = self._drag["kind"]
        if kind == "move":
            start = self._drag["start"]
            roi["center"] = [original["center"][0] + row_value - start[0],
                             original["center"][1] + col_value - start[1]]
        elif kind in ("corner", "width", "height"):
            theta = math.radians(original["angle_deg"])
            dr = row_value - original["center"][0]
            dc = col_value - original["center"][1]
            local_x = dc * math.cos(theta) + dr * math.sin(theta)
            local_y = -dc * math.sin(theta) + dr * math.cos(theta)
            if kind in ("corner", "width"):
                roi["width_px"] = max(MIN_SIZE_PX, 2 * abs(local_x))
            if kind in ("corner", "height"):
                roi["height_px"] = max(MIN_SIZE_PX, 2 * abs(local_y))
        else:
            roi["angle_deg"] = regional.validate_roi(dict(
                roi, angle_deg=math.degrees(
                    math.atan2(row_value - roi["center"][0],
                               col_value - roi["center"][1])) + 90))["angle_deg"]

    def end_drag(self, x, y):
        if self._drag and self._drag["kind"] == "create":
            row_value, col_value = self.to_image(x, y)
            start = self._drag["start"]
            self._drag = None
            # a click without a meaningful drag is selection-free, not a zero ROI
            if (abs(row_value - start[0]) > 1 / self.scale
                    and abs(col_value - start[1]) > 1 / self.scale):
                self.add_roi([(start[0] + row_value) / 2,
                              (start[1] + col_value) / 2],
                             abs(col_value - start[1]),
                             abs(row_value - start[0]), 0.0)
            return
        self._drag = None

    # --------------------------------------------------------------- readout
    def _refresh(self):
        # An undo/redo snapshot can name an id the current list no longer has,
        # so a stale selection reads as no selection rather than raising out of
        # a repaint.
        roi = next((r for r in self.rois if r["id"] == self.selected_id), None)
        if roi is None:
            self.selected_id = None
            self.info.setText("没有 ROI")
            self.name.setText("")
            return
        if not self.name.hasFocus():
            self.name.setText(roi["name"])
        self.info.setText(
            f"{roi['id']}: {roi['name']}　center "
            f"r={roi['center'][0]:.2f}, c={roi['center'][1]:.2f}　"
            f"{roi['width_px']:.2f}×{roi['height_px']:.2f} px　"
            f"{roi['width_px'] * self.pixel_nm:.1f}×"
            f"{roi['height_px'] * self.pixel_nm:.1f} nm　"
            f"{roi['angle_deg']:.1f}°")

    def persistence_state(self):
        """Backward-compatible spelling of the normal confirmation result."""
        return self._result()

    def _result(self):
        return {"rois": [regional.validate_roi(roi) for roi in self.rois],
                "next_roi_id": self._next_id}

    def _accept(self):
        try:
            self.result = self._result()
        except ValueError as exc:
            QMessageBox.critical(self, "ROI 无效", str(exc))
            return
        self.accept()

"""The workbench's shared image canvas (D-065, second review 4.2 / 6.2 / 6.3).

Scene units are camera pixels: pixel i covers [i, i + 1), so an event the
pipeline places at 0-based column x is drawn at x + 0.5. Every layer lives in
those units, which is what lets the raw frame, the optical reference, the
events, the ROIs and the density map sit on one picture and keep the same
zoom when the data under them changes.

Points are not one graphics item each: a pass can hold a million events.
``PointsItem`` maps them to the screen with numpy and stamps them into one
image per repaint, so only the points in view cost anything and a dot stays
the same size on screen at any zoom.
"""
from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QLineF, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QBrush, QColor, QFont, QImage, QPainter, QPainterPath, QPen, QPixmap,
    QPolygonF,
)
from PySide6.QtWidgets import (
    QGraphicsItem, QGraphicsPixmapItem, QGraphicsScene, QGraphicsView,
)

#: canvas colours: the image area is always dark (review 5.1)
CANVAS = {"light": "#101317", "dark": "#0b0e12"}
#: what the canvas writes on itself
INK = QColor("#e6ebf2")
INK_DIM = QColor("#a5b2c3")


class Layer:
    """One thing drawn on the canvas, as the layer panel lists it."""

    def __init__(self, key, name, colour, opacity=1.0, visible=True, z=0.0):
        self.key, self.name = key, name
        self.colour = QColor(colour)
        self.opacity = float(opacity)
        self.visible = bool(visible)
        self.z = z
        self.item = None
        self.available = False          # has data now

    def apply(self):
        if self.item is not None:
            self.item.setVisible(self.visible and self.available)
            self.item.setOpacity(self.opacity)


class PointsItem(QGraphicsItem):
    """Many points of one colour, stamped in screen space."""

    def __init__(self, colour, ring=False):
        super().__init__()
        self.xy = np.zeros((0, 2), np.float32)       # scene coordinates
        self.colour = QColor(colour)
        self.ring = ring
        self._rect = QRectF()
        self.setFlag(QGraphicsItem.ItemUsesExtendedStyleOption, True)

    def set_points(self, xy, rect):
        self.prepareGeometryChange()
        self.xy = np.asarray(xy, np.float32).reshape(-1, 2)
        self._rect = QRectF(rect)
        self.update()

    def boundingRect(self):
        return self._rect

    @staticmethod
    def radius(scale):
        """Dot radius on screen: grows a little as one zooms in."""
        return min(7.0, max(1.5, 0.9 + 0.22 * scale))

    def paint(self, painter, _option, _widget=None):
        if not len(self.xy):
            return
        device = painter.device()
        ratio = device.devicePixelRatioF() if hasattr(device, "devicePixelRatioF") else 1.0
        width = int(device.width() * ratio)
        height = int(device.height() * ratio)
        if width <= 0 or height <= 0:
            return
        t = painter.worldTransform()
        x = (self.xy[:, 0] * t.m11() + self.xy[:, 1] * t.m21() + t.dx()) * ratio
        y = (self.xy[:, 0] * t.m12() + self.xy[:, 1] * t.m22() + t.dy()) * ratio
        scale = math.hypot(t.m11(), t.m12())
        # a ring circles a spot on the raw frame: about 2 camera pixels
        r = (min(30.0, max(6.0, 2.0 * scale)) if self.ring else self.radius(scale)) * ratio
        keep = (x > -r) & (y > -r) & (x < width + r) & (y < height + r)
        x, y = x[keep], y[keep]
        if not len(x):
            return
        xi = np.rint(x).astype(np.int64)
        yi = np.rint(y).astype(np.int64)
        reach = int(math.ceil(r))
        dy, dx = np.mgrid[-reach:reach + 1, -reach:reach + 1]
        d = np.hypot(dx, dy)
        stamp = (d <= r) & ((d >= r - 1.8 * ratio) if self.ring else True)
        image = np.zeros((height, width), np.bool_)
        for ox, oy in zip(dx[stamp], dy[stamp]):
            cx, cy = xi + ox, yi + oy
            ok = (cx >= 0) & (cy >= 0) & (cx < width) & (cy < height)
            image[cy[ok], cx[ok]] = True
        rgba = np.zeros((height, width, 4), np.uint8)
        rgba[image] = (self.colour.red(), self.colour.green(), self.colour.blue(), 255)
        qimage = QImage(rgba.data, width, height, width * 4, QImage.Format_RGBA8888)
        qimage.setDevicePixelRatio(ratio)
        painter.save()
        painter.resetTransform()
        painter.drawImage(0, 0, qimage)
        painter.restore()


def pixmap_from_png(data):
    image = QImage.fromData(data, "PNG")
    return QPixmap.fromImage(image) if not image.isNull() else None


def pixmap_from_array(rgba):
    rgba = np.ascontiguousarray(rgba, np.uint8)
    h, w = rgba.shape[:2]
    image = QImage(rgba.data, w, h, w * 4, QImage.Format_RGBA8888).copy()
    return QPixmap.fromImage(image)


def nice_length(target):
    """1, 2 or 5 times a power of ten, not above ``target``."""
    if target <= 0:
        return 0.0
    power = 10 ** math.floor(math.log10(target))
    for step in (5, 2, 1):
        if step * power <= target:
            return step * power
    return power


class ImageCanvas(QGraphicsView):
    """Pan, zoom and fit; tools: move, inspect an event, measure."""

    picked = Signal(float, float)          # 0-based (col, row) in pixels
    hovered = Signal(object)               # (col, row) or None
    measured = Signal(object)              # (length_px, length_nm) or None
    zoomed = Signal()

    ZOOM = (0.05, 80.0)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.scene_ = QGraphicsScene(self)
        self.setScene(self.scene_)
        self.setRenderHint(QPainter.SmoothPixmapTransform, False)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.AnchorViewCenter)
        self.setViewportUpdateMode(QGraphicsView.FullViewportUpdate)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setFrameShape(QGraphicsView.NoFrame)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setAccessibleName("图像画布：滚轮缩放，按住拖动移动，F 适应窗口")
        self.mode = "pan"
        self.pixel_nm = None
        self.shape = None                  # (h, w) the scene shows
        self.fitted = True                 # follow the window until zoomed
        self.layers = {}
        self.marker = None
        self._measure = None               # (start, end) scene points
        self._press = None
        self.set_theme("light")

    # ----------------------------------------------------------- layers
    def add_layer(self, layer, item):
        layer.item = item
        item.setZValue(layer.z)
        self.scene_.addItem(item)
        self.layers[layer.key] = layer
        layer.apply()
        return layer

    def set_shape(self, shape):
        """The picture's size in pixels; a new size fits the view again."""
        shape = tuple(int(v) for v in shape)
        if shape == self.shape:
            return
        self.shape = shape
        h, w = shape
        self.scene_.setSceneRect(QRectF(-w * 0.5, -h * 0.5, w * 2.0, h * 2.0))
        self.fit()

    def image_rect(self):
        if not self.shape:
            return QRectF()
        h, w = self.shape
        return QRectF(0, 0, w, h)

    def set_theme(self, mode):
        self.setBackgroundBrush(QBrush(QColor(CANVAS.get(mode, CANVAS["light"]))))

    # ------------------------------------------------------------- view
    def fit(self):
        if not self.shape:
            return
        self.fitted = True
        self.fitInView(self.image_rect().adjusted(-2, -2, 2, 2), Qt.KeepAspectRatio)
        self.zoomed.emit()

    def scale_now(self):
        t = self.transform()
        return math.hypot(t.m11(), t.m12())

    def zoom_by(self, factor, anchor=None):
        now = self.scale_now()
        factor = min(max(factor, self.ZOOM[0] / now), self.ZOOM[1] / now)
        if anchor is not None:
            self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        else:
            self.setTransformationAnchor(QGraphicsView.AnchorViewCenter)
        self.scale(factor, factor)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.fitted = False
        self.zoomed.emit()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.fitted:
            self.fit()

    def wheelEvent(self, event):
        steps = event.angleDelta().y() / 120.0
        if steps:
            self.zoom_by(1.25 ** steps, anchor=event.position())

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_F:
            self.fit()
        elif event.key() in (Qt.Key_Plus, Qt.Key_Equal):
            self.zoom_by(1.25)
        elif event.key() == Qt.Key_Minus:
            self.zoom_by(0.8)
        else:
            super().keyPressEvent(event)

    def set_mode(self, mode):
        self.mode = mode
        self.setDragMode(QGraphicsView.ScrollHandDrag if mode == "pan"
                         else QGraphicsView.NoDrag)
        self.viewport().setCursor(Qt.OpenHandCursor if mode == "pan" else Qt.CrossCursor)
        if mode != "measure" and self._measure:
            self._measure = None
            self.measured.emit(None)
            self.viewport().update()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton and self.mode == "measure":
            p = self.mapToScene(event.position().toPoint())
            self._measure = (p, p)
            self._emit_measure()
            return
        if event.button() == Qt.LeftButton and self.mode == "inspect":
            self._press = event.position()
            return
        super().mousePressEvent(event)
        if self.mode == "pan":
            self.fitted = False

    def mouseMoveEvent(self, event):
        p = self.mapToScene(event.position().toPoint())
        if self.shape:
            inside = self.image_rect().contains(p)
            self.hovered.emit((p.x() - 0.5, p.y() - 0.5) if inside else None)
        if self.mode == "measure" and self._measure and event.buttons() & Qt.LeftButton:
            self._measure = (self._measure[0], p)
            self._emit_measure()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self.mode == "inspect" and event.button() == Qt.LeftButton and self._press is not None:
            moved = (event.position() - self._press).manhattanLength()
            self._press = None
            if moved < 6:
                p = self.mapToScene(event.position().toPoint())
                self.picked.emit(p.x() - 0.5, p.y() - 0.5)
            return
        super().mouseReleaseEvent(event)

    def leaveEvent(self, event):
        self.hovered.emit(None)
        super().leaveEvent(event)

    def _emit_measure(self):
        a, b = self._measure
        px = QLineF(a, b).length()
        nm = px * self.pixel_nm if self.pixel_nm else None
        self.measured.emit((px, nm))
        self.viewport().update()

    def measure_points(self):
        return self._measure

    # ----------------------------------------------------------- marker
    def mark(self, col=None, row=None):
        """Ring the picked event; None clears."""
        if self.marker is not None:
            self.scene_.removeItem(self.marker)
            self.marker = None
        if col is None:
            return
        path = QPainterPath()
        path.addEllipse(QPointF(col + 0.5, row + 0.5), 1.6, 1.6)
        pen = QPen(QColor("#ffffff"), 2)
        pen.setCosmetic(True)
        self.marker = self.scene_.addPath(path, pen)
        self.marker.setZValue(100)

    # ------------------------------------------------------- foreground
    def drawForeground(self, painter, rect):
        super().drawForeground(painter, rect)
        painter.save()
        painter.resetTransform()
        if self._measure:
            a, b = (self.mapFromScene(p) for p in self._measure)
            pen = QPen(QColor("#ffc15a"), 2)
            painter.setPen(pen)
            painter.drawLine(a, b)
            px = QLineF(*self._measure).length()
            text = (f"{px * self.pixel_nm / 1000:.2f} µm（{px:.1f} 像素）"
                    if self.pixel_nm else f"{px:.1f} 像素")
            painter.setFont(QFont(self.font().family(), 10))
            painter.drawText(b + QPointF(8, -8), text)
        if self.pixel_nm and self.shape:
            self._scale_bar(painter)
        painter.restore()

    def _scale_bar(self, painter):
        scale = self.scale_now()
        if scale <= 0:
            return
        nm_per_screen_px = self.pixel_nm / scale
        length_nm = nice_length(110 * nm_per_screen_px)
        if length_nm <= 0:
            return
        length_px = length_nm / nm_per_screen_px
        right = self.viewport().width() - 24
        bottom = self.viewport().height() - 22
        painter.fillRect(QRectF(right - length_px, bottom, length_px, 4), INK)
        label = (f"{length_nm / 1000:g} µm" if length_nm >= 1000 else f"{length_nm:g} nm")
        painter.setPen(INK)
        painter.setFont(QFont(self.font().family(), 10))
        painter.drawText(QRectF(right - length_px - 40, bottom - 24, length_px + 80, 20),
                         Qt.AlignHCenter | Qt.AlignBottom, label)


def roi_items(scene, rois, colour="#ff9d3d"):
    """ROI outlines and names; returns the items so they can be removed."""
    items = []
    pen = QPen(QColor(colour), 2)
    pen.setCosmetic(True)
    for roi in rois or []:
        polygon = QPolygonF([QPointF(c + 0.5, r + 0.5) for r, c in roi["polygon"]])
        item = scene.addPolygon(polygon, pen)
        items.append(item)
        top = min(polygon, key=lambda p: (p.y(), p.x()))
        text = scene.addSimpleText(roi.get("name") or f"ROI {roi['id']}")
        text.setBrush(QColor(colour))
        text.setFlag(QGraphicsItem.ItemIgnoresTransformations, True)
        text.setPos(top.x(), top.y())
        text.moveBy(0, 0)
        items.append(text)
    return items


def pixmap_item(pixmap, scale=1.0):
    item = QGraphicsPixmapItem(pixmap)
    item.setTransformationMode(Qt.FastTransformation)
    item.setShapeMode(QGraphicsPixmapItem.BoundingRectShape)
    if scale != 1.0:
        item.setScale(scale)
    return item

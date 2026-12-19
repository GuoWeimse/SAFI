"""Line icons for the workbench toolbar (D-065, review 5.1 "有功能含义的矢量图标").

Drawn with QPainter on a 24-unit grid, in the colour of the text around them,
so they follow the light and dark themes and stay sharp at any scaling.
"""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap


def _path(name):
    p = QPainterPath()
    if name == "move":
        for a, b in (((12, 3), (12, 21)), ((3, 12), (21, 12))):
            p.moveTo(*a)
            p.lineTo(*b)
        for tip, l, r in (((12, 3), (9, 6), (15, 6)), ((12, 21), (9, 18), (15, 18)),
                          ((3, 12), (6, 9), (6, 15)), ((21, 12), (18, 9), (18, 15))):
            p.moveTo(*l)
            p.lineTo(*tip)
            p.lineTo(*r)
    elif name in ("zoom_in", "zoom_out"):
        p.addEllipse(QPointF(10.5, 10.5), 6.5, 6.5)
        p.moveTo(15.5, 15.5)
        p.lineTo(21, 21)
        p.moveTo(7.5, 10.5)
        p.lineTo(13.5, 10.5)
        if name == "zoom_in":
            p.moveTo(10.5, 7.5)
            p.lineTo(10.5, 13.5)
    elif name == "fit":
        for x, y, dx, dy in ((4, 9, 0, -5), (15, 4, 5, 0), (20, 15, 0, 5), (9, 20, -5, 0)):
            p.moveTo(x, y)
            p.lineTo(x + dx, y + dy)
            p.lineTo(x + dx + (5 if dy < 0 else -5 if dy > 0 else 0),
                     y + dy + (5 if dx > 0 else -5 if dx < 0 else 0))
    elif name == "inspect":
        p.addEllipse(QPointF(12, 12), 7, 7)
        p.addEllipse(QPointF(12, 12), 1.6, 1.6)
        for a, b in (((12, 2), (12, 6)), ((12, 18), (12, 22)), ((2, 12), (6, 12)),
                     ((18, 12), (22, 12))):
            p.moveTo(*a)
            p.lineTo(*b)
    elif name == "measure":
        p.moveTo(4, 18)
        p.lineTo(18, 4)
        p.lineTo(21, 7)
        p.lineTo(7, 21)
        p.closeSubpath()
        for i in range(4):
            x, y = 8 + 3 * i, 14 - 3 * i
            p.moveTo(x, y)
            p.lineTo(x + 2, y + 2)
    elif name == "layers":
        for dy in (0, 5):
            p.moveTo(12, 4 + dy)
            p.lineTo(21, 9 + dy)
            p.lineTo(12, 14 + dy)
            p.lineTo(3, 9 + dy)
            p.closeSubpath()
    elif name == "export":
        p.moveTo(12, 3)
        p.lineTo(12, 15)
        p.moveTo(7, 10)
        p.lineTo(12, 15)
        p.lineTo(17, 10)
        p.moveTo(4, 17)
        p.lineTo(4, 21)
        p.lineTo(20, 21)
        p.lineTo(20, 17)
    elif name == "prev":
        p.moveTo(15, 5)
        p.lineTo(8, 12)
        p.lineTo(15, 19)
    elif name == "next":
        p.moveTo(9, 5)
        p.lineTo(16, 12)
        p.lineTo(9, 19)
    elif name == "down":
        p.moveTo(5, 9)
        p.lineTo(12, 16)
        p.lineTo(19, 9)
    elif name == "canvas":
        p.addRoundedRect(QRectF(3, 4, 18, 16), 2.5, 2.5)
        p.addEllipse(QPointF(9, 10), 1.6, 1.6)
        p.addEllipse(QPointF(15, 14), 1.6, 1.6)
        p.addEllipse(QPointF(14, 8), 1.2, 1.2)
    elif name == "folder":
        p.moveTo(3, 6)
        p.lineTo(9, 6)
        p.lineTo(11, 8)
        p.lineTo(21, 8)
        p.lineTo(21, 19)
        p.lineTo(3, 19)
        p.closeSubpath()
    elif name == "more":
        for x in (5, 12, 19):
            p.addEllipse(QPointF(x, 12), 1.3, 1.3)
    elif name == "collapse":
        for x in (13, 19):
            p.moveTo(x, 6)
            p.lineTo(x - 6, 12)
            p.lineTo(x, 18)
    elif name == "expand":
        for x in (5, 11):
            p.moveTo(x, 6)
            p.lineTo(x + 6, 12)
            p.lineTo(x, 18)
    # the results page's sections (D-067), as drawn in the confirmed design
    elif name == "chart":
        p.moveTo(3, 20)
        p.lineTo(21, 20)
        for i, (x, y) in enumerate(((6, 16), (10, 10), (14, 13), (19, 5))):
            (p.lineTo if i else p.moveTo)(x, y)
    elif name == "particle":
        p.addEllipse(QPointF(12, 12), 8, 8)
        p.addEllipse(QPointF(12, 12), 1.2, 1.2)
    elif name == "curve":
        p.moveTo(4, 4)
        p.lineTo(4, 20)
        p.lineTo(20, 20)
        p.moveTo(4, 20)
        p.cubicTo(8, 10, 13, 6, 20, 5)
    elif name == "pulse":
        for i, (x, y) in enumerate(((4, 12), (8, 12), (10, 6), (14, 18), (16, 12), (20, 12))):
            (p.lineTo if i else p.moveTo)(x, y)
    elif name == "check":
        p.moveTo(5, 12)
        p.lineTo(9, 16)
        p.lineTo(19, 6)
    elif name == "clock":
        p.addEllipse(QPointF(12, 12), 9, 9)
        p.moveTo(12, 7)
        p.lineTo(12, 12)
        p.lineTo(15, 14)
    elif name == "refresh":
        p.arcMoveTo(QRectF(4, 4, 16, 16), 60)
        p.arcTo(QRectF(4, 4, 16, 16), 60, 270)
        p.moveTo(16, 3.5)
        p.lineTo(16.2, 7.6)
        p.lineTo(12.2, 7.8)
    return p


def icon(name, colour, size=18):
    """``name`` drawn in ``colour`` (a QColor or "#rrggbb")."""
    out = QIcon()
    for ratio in (1, 2):
        pixmap = QPixmap(size * ratio, size * ratio)
        pixmap.fill(Qt.transparent)
        pixmap.setDevicePixelRatio(ratio)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.scale(size / 24.0, size / 24.0)
        pen = QPen(QColor(colour), 1.8)
        pen.setCapStyle(Qt.RoundCap)
        pen.setJoinStyle(Qt.RoundJoin)
        painter.setPen(pen)
        if name == "play":
            painter.setBrush(QColor(colour))
            path = QPainterPath()
            path.moveTo(7, 5)
            path.lineTo(19, 12)
            path.lineTo(7, 19)
            path.closeSubpath()
            painter.drawPath(path)
        elif name == "pause":
            painter.setBrush(QColor(colour))
            painter.setPen(Qt.NoPen)
            painter.drawRect(QRectF(7, 5, 3.5, 14))
            painter.drawRect(QRectF(13.5, 5, 3.5, 14))
        else:
            painter.setBrush(Qt.NoBrush)
            painter.drawPath(_path(name))
        painter.end()
        out.addPixmap(pixmap)
    return out


def dot(colour, size=12, ring=None):
    """A filled circle (dataset markers, layer swatches)."""
    pixmap = QPixmap(size * 2, size * 2)
    pixmap.fill(Qt.transparent)
    pixmap.setDevicePixelRatio(2)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.Antialiasing, True)
    if ring:
        painter.setPen(QPen(QColor(ring), 2))
    else:
        painter.setPen(Qt.NoPen)
    painter.setBrush(QColor(colour))
    painter.drawEllipse(QRectF(2, 2, size - 4, size - 4))
    painter.end()
    return QIcon(pixmap)


def badge(text, fill, ink, size=22, outline=None):
    """A round step badge: ✓, a number, or a warning mark."""
    pixmap = QPixmap(size * 2, size * 2)
    pixmap.fill(Qt.transparent)
    pixmap.setDevicePixelRatio(2)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.Antialiasing, True)
    painter.setPen(QPen(QColor(outline), 1.4) if outline else Qt.NoPen)
    painter.setBrush(QColor(fill))
    painter.drawEllipse(QRectF(1, 1, size - 2, size - 2))
    painter.setPen(QColor(ink))
    font = painter.font()
    font.setPixelSize(int(size * 0.5))
    font.setBold(True)
    painter.setFont(font)
    painter.drawText(QRectF(0, 0, size, size), Qt.AlignCenter, text)
    painter.end()
    return QIcon(pixmap)

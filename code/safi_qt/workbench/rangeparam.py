"""A filter bound pair as the second review's 5.2 asks for it (D-065).

    ☑ 斑点宽度 σ（sigma）                    ⓘ
      ▂▄▆█▇▅▃▂            the events' distribution, the kept span shaded
      ├━━━━●━━━━━━━━●━━┤   drag either end
      [ 100 ] — [ 750 ] nm  or type the exact value
      本项排除 1,258 个（只被它排除 312）

The slider and the fields edit the same two values (the same Var each),
so neither can disagree with the other or with what is sent to the worker.
The bars come from the worker: every fitted event of the pass, and in
colour those that pass every other condition -- the ones this control alone
decides; red where the current bounds drop them.
"""
from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QHBoxLayout, QToolTip, QVBoxLayout, QWidget

from .. import widgets as W
from ..binding import bind_check, bind_text, mark_invalid


def parse(text):
    """A bound as typed: a float (inf allowed), or None when it is not one."""
    try:
        return float(str(text).strip())
    except ValueError:
        return None


def nice(value, digits=3):
    """``value`` rounded to ``digits`` significant figures, written plainly."""
    if value is None or not math.isfinite(value):
        return "inf" if value == math.inf else "-inf" if value == -math.inf else ""
    if value == 0:
        return "0"
    rounded = float(f"{value:.{digits}g}")
    if rounded == int(rounded) and abs(rounded) < 1e12:
        return str(int(rounded))
    return f"{rounded:g}"


class Axis:
    """Value <-> 0..1 along a control, linear or logarithmic."""

    def __init__(self, lo, hi, log=False):
        self.log = bool(log) and lo > 0 and hi > lo
        self.lo, self.hi = float(lo), float(hi)
        if not self.hi > self.lo:
            self.hi = self.lo + 1.0

    def unit(self, value):
        if value is None or math.isnan(value):
            return 0.0
        if value == math.inf:
            return 1.0
        if value == -math.inf:
            return 0.0
        if self.log:
            if value <= 0:
                return 0.0
            u = (math.log(value) - math.log(self.lo)) / (math.log(self.hi) - math.log(self.lo))
        else:
            u = (value - self.lo) / (self.hi - self.lo)
        return min(1.0, max(0.0, u))

    def value(self, unit):
        unit = min(1.0, max(0.0, unit))
        if self.log:
            return math.exp(math.log(self.lo) + unit * (math.log(self.hi) - math.log(self.lo)))
        return self.lo + unit * (self.hi - self.lo)


def colour(key, alpha=None):
    c = QColor(W.PALETTE.get(key, key))
    if alpha is not None:
        c.setAlphaF(alpha)
    return c


#: the slider's handle radius: the bars and the track share this inset
INSET = 8


class Distribution(QWidget):
    """The bars above the slider."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(54)
        self.setMouseTracking(True)
        self.hist = None
        self.axis = Axis(0, 1)
        self.bounds = (None, None)
        self.unit = ""
        self.setToolTip("事件分布：灰色为本遍全部拟合；彩色为其他条件都通过、只由本项决定的事件，"
                        "红色是当前界限会排除的部分")

    def set_data(self, hist, axis, bounds, unit=""):
        self.hist, self.axis, self.bounds, self.unit = hist, axis, bounds, unit
        self.update()

    def _x(self, value):
        return INSET + self.axis.unit(value) * (self.width() - 2 * INSET)

    def _bars(self):
        if not self.hist:
            return []
        edges = self.hist["edges"]
        return [(i, self._x(a), self._x(b), a, b)
                for i, (a, b) in enumerate(zip(edges[:-1], edges[1:]))]

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, False)
        height = self.height()
        lo, hi = self.bounds
        x_lo = self._x(lo if lo is not None else -math.inf)
        x_hi = self._x(hi if hi is not None else math.inf)
        painter.fillRect(QRectF(x_lo, 0, max(0.0, x_hi - x_lo), height),
                         colour("select", 0.10))
        if not self.hist:
            painter.setPen(colour("text_hint"))
            painter.drawText(self.rect(), Qt.AlignCenter, "等待分布…")
            return
        everything, decided = self.hist["all"], self.hist["others"]
        top = max(max(everything), 1)
        for i, x0, x1, a, b in self._bars():
            w = max(1.0, x1 - x0 - 1.0)
            h_all = (height - 2) * everything[i] / top
            painter.fillRect(QRectF(x0, height - h_all, w, h_all), colour("border_strong", 0.55))
            h_dec = (height - 2) * decided[i] / top
            centre = math.sqrt(a * b) if self.axis.log and a > 0 else (a + b) / 2
            inside = ((lo is None or centre >= lo) and (hi is None or centre <= hi))
            painter.fillRect(QRectF(x0, height - h_dec, w, h_dec),
                             colour("select" if inside else "err", 0.9))

    def mouseMoveEvent(self, event):
        x = event.position().x()
        for i, x0, x1, a, b in self._bars():
            if x0 <= x < x1:
                QToolTip.showText(
                    event.globalPosition().toPoint(),
                    f"{nice(a)}–{nice(b)} {self.unit}：全部 {self.hist['all'][i]:,}，"
                    f"其他条件都通过 {self.hist['others'][i]:,}", self)
                return


class RangeSlider(QWidget):
    """Two handles on one track."""

    moved = Signal(float, float)        # unit positions of lo and hi
    released = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(22)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setCursor(Qt.PointingHandCursor)
        self.lo, self.hi = 0.0, 1.0
        self.active = "hi"
        self.dragging = None
        self.setAccessibleName("范围滑块：拖动两端调整下限和上限，方向键微调")

    R = INSET

    def set_units(self, lo, hi):
        self.lo, self.hi = min(lo, hi), max(lo, hi)
        self.update()

    def _x(self, u):
        return self.R + u * (self.width() - 2 * self.R)

    def _u(self, x):
        span = max(1.0, self.width() - 2 * self.R)
        return min(1.0, max(0.0, (x - self.R) / span))

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        y = self.height() / 2
        enabled = self.isEnabled()
        painter.setPen(Qt.NoPen)
        painter.setBrush(colour("border"))
        painter.drawRoundedRect(QRectF(self.R, y - 2, self.width() - 2 * self.R, 4), 2, 2)
        accent = colour("select" if enabled else "border_strong")
        painter.setBrush(accent)
        painter.drawRoundedRect(QRectF(self._x(self.lo), y - 2,
                                       self._x(self.hi) - self._x(self.lo), 4), 2, 2)
        for name, u in (("lo", self.lo), ("hi", self.hi)):
            painter.setBrush(colour("surface"))
            pen = QPen(accent, 2.5 if (self.hasFocus() and name == self.active) else 2)
            painter.setPen(pen)
            painter.drawEllipse(QPointF(self._x(u), y), self.R - 1, self.R - 1)

    def mousePressEvent(self, event):
        if event.button() != Qt.LeftButton:
            return
        x = event.position().x()
        near_lo = abs(x - self._x(self.lo))
        near_hi = abs(x - self._x(self.hi))
        self.dragging = "lo" if near_lo < near_hi or (near_lo == near_hi and x < self._x(self.lo)) \
            else "hi"
        self.active = self.dragging
        self._move_to(x)

    def mouseMoveEvent(self, event):
        if self.dragging:
            self._move_to(event.position().x())

    def mouseReleaseEvent(self, _event):
        if self.dragging:
            self.dragging = None
            self.released.emit()

    def _move_to(self, x):
        u = self._u(x)
        if self.dragging == "lo":
            self.lo = min(u, self.hi)
        else:
            self.hi = max(u, self.lo)
        self.update()
        self.moved.emit(self.lo, self.hi)

    def keyPressEvent(self, event):
        step = {Qt.Key_Left: -0.01, Qt.Key_Right: 0.01, Qt.Key_PageDown: -0.1,
                Qt.Key_PageUp: 0.1}.get(event.key())
        if event.key() == Qt.Key_Tab and event.modifiers() == Qt.NoModifier \
                and self.active == "lo":
            self.active = "hi"
            self.update()
            return
        if step is None:
            super().keyPressEvent(event)
            return
        if self.active == "lo":
            self.lo = min(max(0.0, self.lo + step), self.hi)
        else:
            self.hi = max(min(1.0, self.hi + step), self.lo)
        self.update()
        self.moved.emit(self.lo, self.hi)
        self.released.emit()


class RangeParam(QWidget):
    """One bound pair: tick, distribution, slider, exact fields, exclusions."""

    def __init__(self, name, tip, unit, flag_var, lo_var, hi_var, log=False,
                 open_top=False, parent=None):
        super().__init__(parent)
        self.flag_var, self.lo_var, self.hi_var = flag_var, lo_var, hi_var
        self.unit = unit
        self.log = log
        #: the top end may be dragged off the scale to mean "no limit" (inf)
        self.open_top = open_top
        self.hist = None
        self.axis = Axis(0, 1, log)
        self._writing = False

        self.check = bind_check(flag_var, W.checkbox(name))
        self.check.setObjectName("WbParamName")
        self.info = W.label("ⓘ", "FieldHint")
        self.info.setToolTip(tip)
        self.info.setCursor(Qt.WhatsThisCursor)
        self.distribution = Distribution()
        self.distribution.unit = unit
        self.slider = RangeSlider()
        self.lo_edit = bind_text(lo_var, W.number_edit(76))
        self.hi_edit = bind_text(hi_var, W.number_edit(76))
        self.lo_edit.setAccessibleName(f"{name}下限")
        self.hi_edit.setAccessibleName(f"{name}上限")
        self.cut = W.label("—", "WbCut")
        self.cut.setWordWrap(True)

        head = QHBoxLayout()
        head.setSpacing(6)
        head.addWidget(self.check)
        head.addWidget(self.info)
        head.addStretch(1)
        fields = QHBoxLayout()
        fields.setSpacing(8)
        fields.addWidget(self.lo_edit)
        fields.addWidget(W.label("—", "FieldHint"))
        fields.addWidget(self.hi_edit)
        fields.addWidget(W.label(unit, "FieldUnit"))
        fields.addStretch(1)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        layout.addLayout(head)
        layout.addWidget(self.distribution)
        layout.addWidget(self.slider)
        layout.addLayout(fields)
        layout.addWidget(self.cut)

        self.slider.moved.connect(self._slid)
        for var in (lo_var, hi_var):
            var.changed.connect(lambda _text: self._from_vars())
        flag_var.changed.connect(lambda _text: self._enabled())
        self._from_vars()
        self._enabled()

    # ------------------------------------------------------------ values
    def bounds(self):
        return parse(self.lo_var.get()), parse(self.hi_var.get())

    def set_distribution(self, hist):
        self.hist = hist
        self._from_vars()

    def _domain(self):
        lo, hi = self.bounds()
        if self.hist:
            a, b = float(self.hist["edges"][0]), float(self.hist["edges"][-1])
        else:
            finite = [v for v in (lo, hi) if v is not None and math.isfinite(v)]
            a = min(finite + [0.0]) if not self.log else max(min(finite or [1.0]) / 4, 1e-3)
            b = max(finite + [1.0]) * (1.6 if finite else 1.0)
        for v in (lo, hi):
            if v is not None and math.isfinite(v) and (v > 0 or not self.log):
                a, b = min(a, v), max(b, v)
        return Axis(a, b, self.log)

    def _from_vars(self):
        if self._writing:
            return
        lo, hi = self.bounds()
        mark_invalid(self.lo_edit, lo is None)
        mark_invalid(self.hi_edit, hi is None)
        self.axis = self._domain()
        self.slider.set_units(self.axis.unit(lo if lo is not None else -math.inf),
                              self.axis.unit(hi if hi is not None else math.inf))
        self.distribution.set_data(self.hist, self.axis, (lo, hi), self.unit)

    def _slid(self, u_lo, u_hi):
        lo = self.axis.value(u_lo)
        hi = math.inf if (self.open_top and u_hi >= 0.995) else self.axis.value(u_hi)
        digits = 3 if self.log else (4 if self.axis.hi - self.axis.lo > 200 else 3)
        self._writing = True
        try:
            if self.slider.dragging in (None, "lo"):
                self.lo_var.set(nice(lo, digits))
            if self.slider.dragging in (None, "hi"):
                self.hi_var.set(nice(hi, digits))
        finally:
            self._writing = False
        self.distribution.set_data(self.hist, self.axis, self.bounds(), self.unit)

    def _enabled(self):
        on = self.flag_var.get() == "1"
        for widget in (self.slider, self.lo_edit, self.hi_edit):
            widget.setEnabled(on)
        self.distribution.setEnabled(on)
        if not on:
            self.cut.setText("未启用：本项不排除事件")

    # ----------------------------------------------------------- results
    def set_tally(self, rejected=None, sole=None, pending=False):
        if self.flag_var.get() != "1":
            self.cut.setText("未启用：本项不排除事件")
            return
        if pending:
            self.cut.setText("计算中…")
        elif rejected is None:
            self.cut.setText("—")
        else:
            self.cut.setText(f"本项排除 {rejected:,} 个事件（只被它排除 {sole:,} 个）")

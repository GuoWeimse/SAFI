"""Three columns whose side columns the operator sizes (D-065).

The rules confirmed with the design on 2026-12-18 ("窗口宽度都改成可调整宽度"):

* left column: 200 px by default, dragged anywhere in 160-320 px, and
  collapsible to a 64 px icon strip; below a 1366 px window it starts
  collapsed;
* right column: 340 px by default (312 px below a 1600 px window), dragged
  in 280-520 px but never past 40 % of the window;
* below 1100 px the right column leaves the row and opens as a drawer over
  the canvas;
* each divider moves with the mouse, with the arrow keys (16 px) once it has
  focus, and goes back to the default on a double click;
* widths the operator chose are remembered (``settings``) and clamped
  again whenever the window changes size.

The divider is a widget of its own rather than a QSplitter handle: a
splitter cannot collapse one side to a fixed strip, keep a drawer, or clamp
against the window's width the way these rules ask.
"""
from __future__ import annotations

from PySide6.QtCore import QRect, QSize, Qt, Signal
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import QGraphicsDropShadowEffect, QHBoxLayout, QLayout, QWidget

LEFT_RANGE = (160, 320)
LEFT_DEFAULT = 200
LEFT_COLLAPSED = 64
RIGHT_RANGE = (280, 520)
RIGHT_DEFAULT = (312, 340)       # below / from WIDE
RIGHT_SHARE = 0.4
NARROW = 1366                    # left starts collapsed below this
WIDE = 1600
DRAWER = 1100                    # right becomes a drawer below this
STEP = 16
HANDLE = 7
#: the narrowest the three columns let the window get: the icon strip and a
#: usable canvas. Not the sum of the columns' current widths -- those follow
#: the window, so a window maximised on a wide screen can still be restored
#: to a narrow one in one step
FLOOR = (LEFT_COLLAPSED + 2 * HANDLE + 520, 320)


def clamp(value, lo, hi):
    return max(lo, min(hi, value))


class Divider(QWidget):
    """The strip between two columns: drag, arrow keys, double click."""

    dragged = Signal(int)          # pixels moved since the press
    pressed = Signal()
    released = Signal()
    nudged = Signal(int)           # -STEP / +STEP
    reset = Signal()

    def __init__(self, name, parent=None):
        super().__init__(parent)
        self.setFixedWidth(HANDLE)
        self.setCursor(Qt.SplitHCursor)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setAccessibleName(f"拖动调整{name}宽度（方向键微调，双击恢复默认）")
        self.base_tip = f"拖动调整{name}宽度；选中后可用方向键微调，双击恢复默认"
        self.setToolTip(self.base_tip)
        self.setAttribute(Qt.WA_Hover)
        self._start = None
        self.colour = QColor("#246bfd")

    def paintEvent(self, _event):
        if not (self.underMouse() or self.hasFocus() or self._start is not None):
            return
        painter = QPainter(self)
        painter.fillRect(QRect(self.width() // 2 - 1, 0, 2, self.height()), self.colour)

    def enterEvent(self, event):
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event):
        self.update()
        super().leaveEvent(event)

    def focusInEvent(self, event):
        self.update()
        super().focusInEvent(event)

    def focusOutEvent(self, event):
        self.update()
        super().focusOutEvent(event)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._start = event.globalPosition().toPoint().x()
            self.pressed.emit()
            self.update()

    def mouseMoveEvent(self, event):
        if self._start is not None:
            self.dragged.emit(event.globalPosition().toPoint().x() - self._start)

    def mouseReleaseEvent(self, event):
        if self._start is not None and event.button() == Qt.LeftButton:
            self._start = None
            self.released.emit()
            self.update()

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._start = None
            self.reset.emit()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Left:
            self.nudged.emit(-STEP)
        elif event.key() == Qt.Key_Right:
            self.nudged.emit(STEP)
        else:
            super().keyPressEvent(event)


class SidePanels(QWidget):
    """``left | centre | right`` with the rules above.

    ``left`` may define ``set_collapsed(bool)`` to switch to its icon strip.
    ``settings`` is anything with ``value(key)`` / ``setValue(key, value)``
    (a QSettings); None keeps the widths for this session only.
    """

    changed = Signal()             # widths, collapse or drawer changed

    def __init__(self, left, centre, right, settings=None, key="workbench",
                 parent=None):
        super().__init__(parent)
        self.left, self.centre, self.right = left, centre, right
        self.settings = settings
        self.key = key
        # what the operator chose; None: the default for the window's width
        self.user_left = self._load("left_w")
        self.user_right = self._load("right_w")
        self.user_collapsed = self._load_bool("left_collapsed")
        self.drawer_open = False
        self.in_drawer = False
        self._from = None

        self.left_divider = Divider("左栏", self)
        self.right_divider = Divider("参数面板", self)
        self.row = QHBoxLayout(self)
        self.row.setContentsMargins(0, 0, 0, 0)
        self.row.setSpacing(0)
        # the columns' widths follow the window (apply), not the other way
        self.row.setSizeConstraint(QLayout.SetNoConstraint)
        for widget in (left, self.left_divider, centre, self.right_divider, right):
            self.row.addWidget(widget)
        self.row.setStretch(2, 1)

        self.left_divider.pressed.connect(lambda: self._press("left"))
        self.right_divider.pressed.connect(lambda: self._press("right"))
        self.left_divider.dragged.connect(lambda dx: self._drag("left", dx))
        self.right_divider.dragged.connect(lambda dx: self._drag("right", dx))
        self.left_divider.released.connect(self._save)
        self.right_divider.released.connect(self._save)
        self.left_divider.nudged.connect(lambda dx: self._nudge("left", dx))
        self.right_divider.nudged.connect(lambda dx: self._nudge("right", dx))
        self.left_divider.reset.connect(self.reset_left)
        self.right_divider.reset.connect(self.reset_right)
        self._shadow = None
        self.apply()

    def minimumSizeHint(self):
        return QSize(*FLOOR)

    def sizeHint(self):
        return QSize(1440, 800)

    # ----------------------------------------------------------- settings
    def _load(self, name):
        if self.settings is None:
            return None
        value = self.settings.value(f"{self.key}/{name}")
        try:
            return int(float(value)) if value not in (None, "") else None
        except (TypeError, ValueError):
            return None

    def _load_bool(self, name):
        if self.settings is None:
            return None
        value = self.settings.value(f"{self.key}/{name}")
        if value in (None, ""):
            return None
        return str(value).lower() in ("1", "true", "yes")

    def _save(self):
        if self.settings is None:
            return
        for name, value in (("left_w", self.user_left), ("right_w", self.user_right),
                            ("left_collapsed", self.user_collapsed)):
            self.settings.setValue(f"{self.key}/{name}",
                                   "" if value is None else
                                   ("true" if value is True else "false" if value is False
                                    else str(int(value))))

    # ------------------------------------------------------------- widths
    def widths(self, width=None):
        """``(collapsed, left, right, drawer)`` for a window ``width`` wide."""
        width = self.width() if width is None else width
        collapsed = (self.user_collapsed if self.user_collapsed is not None
                     else width < NARROW)
        left = LEFT_COLLAPSED if collapsed else clamp(
            self.user_left or LEFT_DEFAULT, *LEFT_RANGE)
        right_max = max(RIGHT_RANGE[0] + 20, min(RIGHT_RANGE[1], round(width * RIGHT_SHARE)))
        right = clamp(self.user_right or RIGHT_DEFAULT[width >= WIDE],
                      RIGHT_RANGE[0], right_max)
        return collapsed, int(left), int(right), width < DRAWER

    @property
    def collapsed(self):
        return self.widths()[0]

    def apply(self):
        collapsed, left, right, drawer = self.widths()
        self.left.setFixedWidth(left)
        self.right.setFixedWidth(right)
        if hasattr(self.left, "set_collapsed"):
            self.left.set_collapsed(collapsed)
        self.left_divider.setToolTip(f"{self.left_divider.base_tip} · 现在 {left} px")
        self.right_divider.setToolTip(f"{self.right_divider.base_tip} · 现在 {right} px")
        self._set_drawer(drawer)
        self.changed.emit()

    def _set_drawer(self, drawer):
        if drawer and not self.in_drawer:
            self.row.removeWidget(self.right)
            self.right_divider.hide()
            self.in_drawer = True
            self._shadow = QGraphicsDropShadowEffect(self.right)
            self._shadow.setBlurRadius(24)
            self._shadow.setOffset(-8, 0)
            self._shadow.setColor(QColor(0, 0, 0, 90))
            self.right.setGraphicsEffect(self._shadow)
        elif not drawer and self.in_drawer:
            self.right.setGraphicsEffect(None)
            self._shadow = None
            self.row.addWidget(self.right)
            self.right_divider.show()
            self.right.show()
            self.in_drawer = False
            self.drawer_open = False
        if self.in_drawer:
            self.right.setVisible(self.drawer_open)
            self._place_drawer()

    def _place_drawer(self):
        if self.in_drawer:
            width = self.right.width()
            self.right.setGeometry(self.width() - width, 0, width, self.height())
            self.right.raise_()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.apply()

    # ---------------------------------------------------------- operator
    def _press(self, side):
        _collapsed, left, right, _drawer = self.widths()
        self._from = left if side == "left" else right

    def _drag(self, side, dx):
        if self._from is None:
            return
        if side == "left":
            self.user_collapsed = False
            self.user_left = clamp(self._from + dx, *LEFT_RANGE)
        else:
            self.user_right = clamp(self._from - dx, RIGHT_RANGE[0], RIGHT_RANGE[1])
        self.apply()

    def _nudge(self, side, dx):
        collapsed, left, right, _drawer = self.widths()
        if side == "left":
            self.user_collapsed = False
            self.user_left = clamp((LEFT_RANGE[0] if collapsed else left) + dx, *LEFT_RANGE)
        else:
            self.user_right = clamp(right - dx, *RIGHT_RANGE)
        self.apply()
        self._save()

    def reset_left(self):
        self.user_left = None
        self.user_collapsed = None
        self.apply()
        self._save()

    def reset_right(self):
        self.user_right = None
        self.apply()
        self._save()

    def set_left_collapsed(self, on):
        self.user_collapsed = bool(on)
        self.apply()
        self._save()

    def toggle_left(self):
        self.set_left_collapsed(not self.collapsed)

    def toggle_drawer(self, on=None):
        if not self.in_drawer:
            return
        self.drawer_open = (not self.drawer_open) if on is None else bool(on)
        self.right.setVisible(self.drawer_open)
        self._place_drawer()
        self.changed.emit()

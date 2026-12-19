"""Layout primitives shared by every panel.

Two rules here are what keep the old panel's overflow from coming back:

* hint text wraps instead of widening its row, so a long explanation can never
  push a page past the window and summon a horizontal scrollbar;
* pages scroll vertically only -- the horizontal bar is switched off, so a
  layout that does not fit is a visible bug rather than a silent scroll.
"""
from __future__ import annotations

from PySide6.QtCore import QPoint, QPointF, QRect, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFrame, QGridLayout, QHBoxLayout, QLabel, QLayout, QLineEdit,
    QPushButton, QRadioButton, QScrollArea, QSizePolicy, QStyleOptionButton, QVBoxLayout, QWidget,
)

from . import theme

S = theme.SPACE

# Set once by app.apply_theme so the self-drawn controls match the stylesheet.
PALETTE = theme.tokens("light")


def set_palette(mode):
    global PALETTE
    PALETTE = theme.tokens(mode)


# --------------------------------------------------------------- separators
def hline(parent=None) -> QFrame:
    line = QFrame(parent)
    line.setObjectName("Divider")
    line.setFrameShape(QFrame.NoFrame)
    line.setFixedHeight(1)
    return line


def vline(parent=None) -> QFrame:
    line = QFrame(parent)
    line.setObjectName("VDivider")
    line.setFrameShape(QFrame.NoFrame)
    line.setFixedWidth(1)
    return line


def label(text, role="", wrap=False, parent=None) -> QLabel:
    widget = QLabel(text, parent)
    if role:
        widget.setObjectName(role)
    if wrap:
        widget.setWordWrap(True)
    return widget


# --------------------------------------------------------------------- chip
class Chip(QLabel):
    """A small status pill: neutral, ok, warn, err or accent."""

    TONES = {"": "Chip", "ok": "ChipOk", "warn": "ChipWarn",
             "err": "ChipErr", "accent": "ChipAccent"}

    def __init__(self, text="", tone="", parent=None):
        super().__init__(text, parent)
        self.setAlignment(Qt.AlignCenter)
        self.set_tone(tone)

    def set_tone(self, tone):
        self.setObjectName(self.TONES.get(tone, "Chip"))
        self.style().unpolish(self)
        self.style().polish(self)


# --------------------------------------------------------------------- card
class _ClickRow(QWidget):
    """A row of plain labels that reports clicks. Used for a card's header.

    A QPushButton would need its own QSS to stop looking like a button next to
    a section title, so the header stays labels and only the cursor and this
    signal mark it as interactive.
    """

    clicked = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setCursor(Qt.PointingHandCursor)

    def mousePressEvent(self, event):       # noqa: N802  (Qt naming)
        if event.button() == Qt.LeftButton:
            self.clicked.emit()
        super().mousePressEvent(event)


class Card(QFrame):
    """A surface with a typographic header; the border does the grouping.

    The tkinter panel used a ``LabelFrame`` per group -- 19 of them, each with
    a solid border and a bold blue caption, all competing for attention. Here
    the caption is plain weight and the border is a hairline.

    ``collapsible=True`` makes the header a click target that folds the body
    away. Only then is the body wrapped in a host widget: the plain path builds
    the same widget tree it always did, so the other cards are untouched.
    """

    def __init__(self, title="", note="", parent=None, collapsible=False,
                 collapsed=False):
        super().__init__(parent)
        self.setObjectName("Card")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(S["lg"], S["md"], S["lg"], S["lg"])
        outer.setSpacing(S["md"])
        self._collapsible = bool(collapsible)
        self._collapsed = False
        self._chevron = None

        if title:
            head = QVBoxLayout()
            head.setSpacing(2)
            if collapsible:
                self._chevron = label("▾", "SectionTitle")
                row = QHBoxLayout()
                row.setContentsMargins(0, 0, 0, 0)
                row.setSpacing(S["sm"])
                row.addWidget(self._chevron)
                row.addWidget(label(title, "SectionTitle"))
                row.addStretch(1)
                host = _ClickRow()
                host.setLayout(row)
                host.clicked.connect(self.toggle_collapsed)
                head.addWidget(host)
            else:
                head.addWidget(label(title, "SectionTitle"))
            if note:
                head.addWidget(label(note, "SectionNote", wrap=True))
            outer.addLayout(head)

        self.body = QVBoxLayout()
        self.body.setSpacing(S["md"])
        if collapsible:
            self._body_host = QWidget()
            self._body_host.setLayout(self.body)
            outer.addWidget(self._body_host)
        else:
            self._body_host = None
            outer.addLayout(self.body)
        self._outer = outer
        if collapsible and collapsed:
            self.set_collapsed(True)

    def add(self, widget_or_layout):
        if isinstance(widget_or_layout, QWidget):
            self.body.addWidget(widget_or_layout)
        else:
            self.body.addLayout(widget_or_layout)
        return widget_or_layout

    def add_stretch(self, factor=1):
        self.body.addStretch(factor)

    # ------------------------------------------------------------- collapse
    def is_collapsed(self):
        return self._collapsed

    def set_collapsed(self, collapsed):
        if not self._collapsible:
            return
        self._collapsed = bool(collapsed)
        if self._body_host is not None:
            self._body_host.setVisible(not self._collapsed)
        if self._chevron is not None:
            self._chevron.setText("▸" if self._collapsed else "▾")

    def toggle_collapsed(self):
        self.set_collapsed(not self._collapsed)


# ---------------------------------------------------------------- field grid
class FieldGrid(QWidget):
    """Aligned parameter rows: ``label | control | unit``, hint underneath.

    The label column is shared by every row in one grid, so controls line up
    without anyone hard-coding a pixel width.
    """

    def __init__(self, label_width=112, parent=None):
        super().__init__(parent)
        self.grid = QGridLayout(self)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setHorizontalSpacing(S["sm"])
        # 6 px, between the 4 and 8 of the spacing scale: 8 left a visible
        # gap between a field and its own hint, 4 ran the rows together
        self.grid.setVerticalSpacing(6)
        self.grid.setColumnMinimumWidth(0, label_width)
        self.grid.setColumnStretch(0, 0)
        self.grid.setColumnStretch(1, 0)
        self.grid.setColumnStretch(2, 1)
        self._row = 0
        #: control -> grid row, so a whole row (label, field, unit, hint) can
        #: be greyed out together. Greying the field alone leaves its label and
        #: hint at full contrast, which reads as "this applies, it is just
        #: locked" -- the opposite of what a not-applicable parameter means.
        self._rows = {}
        #: (row name, control) for every row with a control, so name_fields
        #: can tell a bound var which field it is (D-042)
        self.fields = []

    def add_row(self, text, control, hint="", unit="", lead=None, below=False,
                wide=False):
        """One parameter: ``label | control | unit + hint``.

        The hint shares the row and wraps inside the stretch column, so a long
        explanation adds height to that row instead of width to the page. The
        old panel put hints in a third column of fixed-width labels that could
        not wrap, which is what pushed every page off the right edge.
        """
        row = self._row
        if lead is not None:
            self.grid.addWidget(lead, row, 0, Qt.AlignLeft | Qt.AlignVCenter)
        elif text:
            self.grid.addWidget(label(text, "FieldLabel"), row, 0,
                                Qt.AlignLeft | Qt.AlignVCenter)

        if control is not None:
            if wide:
                # a path or a long free-text field needs the stretch column;
                # left in the control column it gets that column's minimum and
                # shows "ata\2026-09-16\p(" instead of the path
                control.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
                self.grid.addWidget(control, row, 1, 1, 2)
            elif unit:
                # the unit belongs against its field, not out in the hint
                # column where "× 标准差 · 每帧候选点 30 个左右算正常" reads as
                # one run-on sentence
                cell = QHBoxLayout()
                cell.setContentsMargins(0, 0, 0, 0)
                cell.setSpacing(6)
                cell.addWidget(control)
                cell.addWidget(label(unit, "FieldUnit"))
                cell.addStretch(1)
                self.grid.addLayout(cell, row, 1)
            else:
                self.grid.addWidget(control, row, 1,
                                    Qt.AlignLeft | Qt.AlignVCenter)

        if hint and not below:
            note = label(hint, "FieldHint", wrap=True)
            note.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
            self.grid.addWidget(note, row, 2)
        self._row += 1

        if hint and below:
            note = label(hint, "FieldHint", wrap=True)
            self.grid.addWidget(note, self._row, 1, 1, 2)
            self._row += 1
        if control is not None:
            self._rows[id(control)] = row
            # a criterion row is named by its tick box, not by the empty text
            name = text or (lead.text() if hasattr(lead, "text") else "")
            self.fields.append((name, control))
        return control

    def row_widgets(self, control):
        """Every widget in ``control``'s row: lead, control (+unit), hint."""
        row = self._rows.get(id(control))
        if row is None:
            return [control]
        out = []
        for column in range(self.grid.columnCount()):
            item = self.grid.itemAtPosition(row, column)
            if item is None:
                continue
            if item.widget() is not None:
                out.append(item.widget())
                continue
            layout = item.layout()
            for index in range(layout.count() if layout else 0):
                child = layout.itemAt(index).widget()
                if child is not None:
                    out.append(child)
        return out

    def set_row_visible(self, control, visible):
        for widget in self.row_widgets(control):
            widget.setVisible(bool(visible))

    def set_row_enabled(self, control, enabled, reason=""):
        """Enable or grey out a whole parameter row.

        ``reason`` becomes the row's tooltip when it is off, so a greyed field
        can say which algorithm it belongs to instead of just looking broken.
        """
        row = self._rows.get(id(control))
        if row is None:
            control.setEnabled(bool(enabled))
            return
        tip = "" if enabled else reason
        for column in range(self.grid.columnCount()):
            item = self.grid.itemAtPosition(row, column)
            if item is None:
                continue
            widget = item.widget()
            if widget is not None:
                widget.setEnabled(bool(enabled))
                widget.setToolTip(tip)
                continue
            layout = item.layout()          # the control+unit cell
            for index in range(layout.count() if layout else 0):
                child = layout.itemAt(index).widget()
                if child is not None:
                    child.setEnabled(bool(enabled))
                    child.setToolTip(tip)

    def add_prose(self, text, body, role="FieldLabel"):
        """A label plus a block of wrapping text across the control columns.

        Wrapping text must live in the stretch column; put it in the control
        column and it gets that column's minimum width and spills over the row
        below it.
        """
        self.grid.addWidget(label(text, "FieldLabel"), self._row, 0,
                            Qt.AlignLeft | Qt.AlignTop)
        prose = label(body, role, wrap=True)
        self.grid.addWidget(prose, self._row, 1, 1, 2)
        self._row += 1
        return prose

    def add_widget(self, widget, span=3):
        self.grid.addWidget(widget, self._row, 0, 1, span)
        self._row += 1
        return widget

    def add_layout(self, layout, span=3, column=0):
        self.grid.addLayout(layout, self._row, column, 1, span)
        self._row += 1
        return layout

    def add_note(self, text, tone="ok"):
        note = label(text, {"ok": "NoteOk", "warn": "NoteWarn",
                            "err": "NoteErr"}.get(tone, "FieldHint"), wrap=True)
        self.grid.addWidget(note, self._row, 0, 1, 3)
        self._row += 1
        return note

    def add_gap(self, height=None):
        spacer = QWidget()
        spacer.setFixedHeight(S["sm"] if height is None else height)
        return self.add_widget(spacer)


# ------------------------------------------------------------------ controls
def number_edit(width=84, placeholder="") -> QLineEdit:
    """A numeric field: monospaced digits so columns of values line up.

    84 px fits a right-aligned "106.4" or "-1000" with room to spare at the
    body size; the previous 110 was sized for a font two points larger and
    left most of the box empty. Call sites that hold longer text still pass
    their own width.
    """
    edit = QLineEdit()
    edit.setProperty("numeric", "true")
    edit.setFixedWidth(width)
    edit.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
    if placeholder:
        edit.setPlaceholderText(placeholder)
    return edit


def text_edit(width=None, placeholder="") -> QLineEdit:
    edit = QLineEdit()
    if width:
        edit.setFixedWidth(width)
    else:
        edit.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
    if placeholder:
        edit.setPlaceholderText(placeholder)
    return edit


def combo(width=None) -> QComboBox:
    box = QComboBox()
    if width:
        box.setFixedWidth(width)
    return box


def button(text, role="", on_click=None, tip="") -> QPushButton:
    btn = QPushButton(text)
    if role:
        btn.setObjectName(role)
    if on_click is not None:
        btn.clicked.connect(on_click)
    if tip:
        btn.setToolTip(tip)
    btn.setCursor(Qt.PointingHandCursor)
    return btn


class CheckBox(QCheckBox):
    """A checkbox that paints its own indicator.

    A QSS-styled indicator can be given a background but not a tick: Qt's
    ``image:`` property needs a real file, and shipping one would mean a data
    file for PyInstaller to bundle. Painting it is a few lines, stays crisp at
    any DPI and takes its colours from the active token table.
    """

    BOX = 15

    def __init__(self, text="", parent=None):
        super().__init__(text, parent)
        self.setCursor(Qt.PointingHandCursor)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        option = QStyleOptionButton()
        self.initStyleOption(option)
        box = QRectF(0, (self.height() - self.BOX) / 2.0, self.BOX, self.BOX)

        enabled = self.isEnabled()
        checked = self.isChecked()
        accent = QColor(PALETTE["accent"])
        if not enabled:
            accent = QColor(PALETTE["border_strong"])

        path = QPainterPath()
        path.addRoundedRect(box.adjusted(0.5, 0.5, -0.5, -0.5), 4, 4)
        if checked:
            painter.fillPath(path, accent)
        else:
            painter.fillPath(path, QColor(
                PALETTE["surface"] if enabled else PALETTE["surface_2"]))
            painter.setPen(QPen(QColor(
                PALETTE["border_strong"] if enabled else PALETTE["border"]), 1))
            painter.drawPath(path)

        if checked:
            pen = QPen(QColor("#ffffff"), 1.9)
            pen.setCapStyle(Qt.RoundCap)
            pen.setJoinStyle(Qt.RoundJoin)
            painter.setPen(pen)
            left, top = box.left(), box.top()
            painter.drawPolyline([
                QPointF(left + 3.6, top + 7.7),
                QPointF(left + 6.2, top + 10.4),
                QPointF(left + 11.3, top + 4.7),
            ])

        if self.text():
            painter.setPen(QColor(PALETTE["text"] if enabled
                                  else PALETTE["text_faint"]))
            painter.setFont(self.font())
            text_rect = self.rect().adjusted(self.BOX + 7, 0, 0, 0)
            painter.drawText(text_rect, Qt.AlignLeft | Qt.AlignVCenter,
                             self.text())
        painter.end()

    def sizeHint(self):
        hint = super().sizeHint()
        width = self.BOX + 7 + (
            self.fontMetrics().horizontalAdvance(self.text()) if self.text() else 0)
        return hint.__class__(max(width + 2, self.BOX + 2),
                              max(hint.height(), self.BOX + 4))


def checkbox(text="") -> CheckBox:
    return CheckBox(text)


class RadioButton(QRadioButton):
    """A radio button with a painted dot.

    QSS draws the checked state with a thick border on a rounded rect, which at
    15 px comes out as a square doughnut rather than a dot.
    """

    BOX = 15

    def __init__(self, text="", parent=None):
        super().__init__(text, parent)
        self.setCursor(Qt.PointingHandCursor)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        enabled = self.isEnabled()
        radius = self.BOX / 2.0
        centre = QPointF(radius, self.height() / 2.0)
        accent = QColor(PALETTE["accent"] if enabled else PALETTE["border_strong"])

        if self.isChecked():
            painter.setBrush(QColor(PALETTE["surface"]))
            painter.setPen(QPen(accent, 1.4))
            painter.drawEllipse(centre, radius - 1.0, radius - 1.0)
            painter.setBrush(accent)
            painter.setPen(Qt.NoPen)
            painter.drawEllipse(centre, radius - 4.6, radius - 4.6)
        else:
            painter.setBrush(QColor(
                PALETTE["surface"] if enabled else PALETTE["surface_2"]))
            painter.setPen(QPen(QColor(
                PALETTE["border_strong"] if enabled else PALETTE["border"]), 1))
            painter.drawEllipse(centre, radius - 1.0, radius - 1.0)

        if self.text():
            painter.setPen(QColor(PALETTE["text"] if enabled
                                  else PALETTE["text_faint"]))
            painter.setFont(self.font())
            painter.drawText(self.rect().adjusted(self.BOX + 7, 0, 0, 0),
                             Qt.AlignLeft | Qt.AlignVCenter, self.text())
        painter.end()

    def sizeHint(self):
        hint = super().sizeHint()
        width = self.BOX + 7 + self.fontMetrics().horizontalAdvance(self.text())
        return hint.__class__(max(width + 2, self.BOX + 2),
                              max(hint.height(), self.BOX + 4))


def radio(text="") -> RadioButton:
    return RadioButton(text)


def row(*items, spacing=None, margins=(0, 0, 0, 0)) -> QHBoxLayout:
    """A horizontal strip. ``None`` becomes a stretch."""
    layout = QHBoxLayout()
    layout.setContentsMargins(*margins)
    layout.setSpacing(S["sm"] if spacing is None else spacing)
    for item in items:
        if item is None:
            layout.addStretch(1)
        elif isinstance(item, QWidget):
            layout.addWidget(item)
        elif isinstance(item, int):
            layout.addSpacing(item)
        else:
            layout.addLayout(item)
    return layout


def column(*items, spacing=None, margins=(0, 0, 0, 0)) -> QVBoxLayout:
    layout = QVBoxLayout()
    layout.setContentsMargins(*margins)
    layout.setSpacing(S["md"] if spacing is None else spacing)
    for item in items:
        if item is None:
            layout.addStretch(1)
        elif isinstance(item, QWidget):
            layout.addWidget(item)
        elif isinstance(item, int):
            layout.addSpacing(item)
        else:
            layout.addLayout(item)
    return layout


class PathField(QWidget):
    """A directory field with its own browse button."""

    browse_requested = Signal()

    def __init__(self, placeholder="", parent=None):
        super().__init__(parent)
        self.edit = text_edit(placeholder=placeholder)
        self.button = button("浏览…", on_click=self.browse_requested.emit)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(S["sm"])
        layout.addWidget(self.edit, 1)
        layout.addWidget(self.button, 0)


class Pair(QWidget):
    """Two numeric fields that belong together, e.g. start / stop."""

    def __init__(self, width=84, separator="", parent=None):
        super().__init__(parent)
        self.left = number_edit(width)
        self.right = number_edit(width)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(S["sm"])
        layout.addWidget(self.left)
        if separator:
            layout.addWidget(label(separator, "FieldUnit"))
        layout.addWidget(self.right)
        layout.addStretch(1)


# ------------------------------------------------------------------ page shell
class FlowLayout(QLayout):
    """Widgets in rows, right-aligned, wrapping when the width runs out."""

    def __init__(self, parent=None, spacing=6):
        super().__init__(parent)
        self._items = []
        self._spacing = spacing
        self.setContentsMargins(0, 0, 0, 0)

    def addItem(self, item):
        self._items.append(item)

    def count(self):
        return len(self._items)

    def itemAt(self, index):
        return self._items[index] if 0 <= index < len(self._items) else None

    def takeAt(self, index):
        return self._items.pop(index) if 0 <= index < len(self._items) else None

    def expandingDirections(self):
        return Qt.Orientations()

    def hasHeightForWidth(self):
        return True

    def heightForWidth(self, width):
        return self._place(QRect(0, 0, width, 0), apply=False)

    def setGeometry(self, rect):
        super().setGeometry(rect)
        self._place(rect, apply=True)

    def sizeHint(self):
        return self.minimumSize()

    def minimumSize(self):
        size = QSize()
        for item in self._items:
            size = size.expandedTo(item.minimumSize())
        return size

    def _lines(self, width):
        lines, line, used = [], [], 0
        for item in self._items:
            if not item.widget() or item.widget().isHidden():
                continue
            w = item.sizeHint().width()
            if line and used + self._spacing + w > width:
                lines.append(line)
                line, used = [], 0
            used += (self._spacing if line else 0) + w
            line.append(item)
        if line:
            lines.append(line)
        return lines

    def _place(self, rect, apply):
        y = rect.y()
        for line in self._lines(rect.width()):
            height = max(item.sizeHint().height() for item in line)
            used = sum(item.sizeHint().width() for item in line) + self._spacing * (len(line) - 1)
            x = rect.x() + max(0, rect.width() - used)
            for item in line:
                hint = item.sizeHint()
                if apply:
                    item.setGeometry(QRect(QPoint(x, y + (height - hint.height()) // 2), hint))
                x += hint.width() + self._spacing
            y += height + self._spacing
        return max(0, y - rect.y() - self._spacing)


class Page(QWidget):
    """A panel page: fixed title block, vertically scrolling body.

    ``title`` and ``hint`` stay put while the body scrolls, and the body never
    scrolls sideways.
    """

    def __init__(self, title, hint="", parent=None):
        super().__init__(parent)
        self.title_text = title

        outer = QVBoxLayout(self)
        outer.setContentsMargins(S["xxl"], S["xl"], S["xxl"], 0)
        outer.setSpacing(S["lg"])

        head = QVBoxLayout()
        head.setSpacing(3)
        head.addWidget(label(title, "PageTitle"))
        if hint:
            head.addWidget(label(hint, "PageHint", wrap=True))
        self.head = head
        outer.addLayout(head)

        self.scroll = QScrollArea(self)
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.NoFrame)
        # a page that does not fit is a bug to fix, not something to scroll past
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)

        holder = QWidget()
        holder.setObjectName("PageBody")
        self.body = QVBoxLayout(holder)
        self.body.setContentsMargins(0, 0, S["sm"], S["xl"])
        self.body.setSpacing(S["lg"])
        self.scroll.setWidget(holder)
        outer.addWidget(self.scroll, 1)

    def add(self, widget_or_layout, stretch=0):
        if isinstance(widget_or_layout, QWidget):
            self.body.addWidget(widget_or_layout, stretch)
        else:
            self.body.addLayout(widget_or_layout, stretch)
        return widget_or_layout

    def add_actions(self, *widgets):
        """A right-aligned strip in the title block that wraps onto a second
        line when the page is narrow -- with a preview docked beside it
        (D-063) a single row of six buttons was cut off."""
        holder = QWidget()
        strip = FlowLayout(holder, spacing=S["sm"])
        for widget in widgets:
            strip.addWidget(widget)
        self.head.addWidget(holder)
        return strip

    def finish(self):
        self.body.addStretch(1)


def _wrap(layout) -> QWidget:
    """Put a layout in a widget so a container can move it around."""
    holder = QWidget()
    holder.setLayout(layout)
    return holder


class Columns(QWidget):
    """Side-by-side columns that fall back to one column when narrow.

    Two fixed columns are what pushed the detection and statistics pages past
    a 1120 px window: each side has its own label column and hint column, and
    together they needed more than the viewport. Reflowing to a single column
    is what makes "the page always fits" true rather than aspirational.
    """

    def __init__(self, *items, breakpoint=1080, gap=None, parent=None):
        super().__init__(parent)
        # only widgets, so adding and removing on a breakpoint is uniform
        self._items = [item if isinstance(item, QWidget) else _wrap(item)
                       for item in items]
        self._breakpoint = breakpoint
        self._stacked = None
        self._grid = QGridLayout(self)
        self._grid.setContentsMargins(0, 0, 0, 0)
        spacing = S["lg"] if gap is None else gap
        self._grid.setHorizontalSpacing(spacing)
        self._grid.setVerticalSpacing(spacing)
        self._relayout(stacked=False)

    def _relayout(self, stacked):
        if stacked == self._stacked:
            return
        self._stacked = stacked
        for item in self._items:
            self._grid.removeWidget(item)
        for index, item in enumerate(self._items):
            row, col = (index, 0) if stacked else (0, index)
            self._grid.addWidget(item, row, col, Qt.AlignTop)
        for col in range(len(self._items)):
            self._grid.setColumnStretch(col, 1 if (col == 0 or not stacked)
                                        else 0)

    def minimumSizeHint(self):
        """Always report the stacked floor, even while side by side.

        Otherwise the scroll area sizes the page to the two-column minimum,
        the container then sees that width, decides it is wide enough to stay
        side by side, and the breakpoint can never be crossed.
        """
        hint = super().minimumSizeHint()
        widest = max((item.minimumSizeHint().width() for item in self._items),
                     default=0)
        hint.setWidth(widest)
        return hint

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._relayout(self.width() < self._breakpoint)


def responsive_columns(*items, breakpoint=1080, gap=None) -> Columns:
    return Columns(*items, breakpoint=breakpoint, gap=gap)


def columns(*column_layouts, gap=None, weights=None) -> QHBoxLayout:
    """Side-by-side page columns with an even gap."""
    layout = QHBoxLayout()
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(S["lg"] if gap is None else gap)
    for index, item in enumerate(column_layouts):
        weight = 1 if weights is None else weights[index]
        if isinstance(item, QWidget):
            layout.addWidget(item, weight)
        else:
            layout.addLayout(item, weight)
    return layout


def mono_font(size=None) -> QFont:
    font = QFont("Cascadia Mono")
    font.setStyleHint(QFont.Monospace)
    font.setPointSize(theme.SIZE["small"] if size is None else size)
    return font

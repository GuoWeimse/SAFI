"""The data import home page -- the 实验 workspace (D-066, review 4.1).

    ┌ ● SAFI   实验  分析  结果                    快速分析 | 专业分析  ⋯ ┐
    │ 实验        │ Pd@Pt_Rz                     单浓度|多浓度  重新扫描  │ 所选数据集  │
    │ ▸ 12-04     │ [像元 160 nm] [曝光 50 ms] [帧数] [检测阈值（k）]      │ 项目 值 来源│
    │   11-29     │ ⚠ 一个影片的像元是 106.7 nm …            [停用它]     │ …           │
    │ + 打开…     │ 数据集  启用 6 / 7 …                                   │ 分析进度    │
    │             │ [card] [card] [card] …                                 │ [操作]      │
    ├─────────────┴────────────────────────────────────────────────────────┴─────────────┤
    │ 就绪  启用 6 个数据集 · 像元 160 nm · 曝光 50 ms           下一步：分析 →          │

Everything shown is read from the model and the files the scan found; every
value says where it comes from (影片元数据 / 手动输入 / 默认值). Every action
is the main window's own (scan, recent experiments, enable, reference, edit,
global mask, the movies' pixel size) -- this page only asks for it, so the
old data page and this one can never disagree. Thumbnails and what is
already on disk are read in the background; nothing is written.
"""
from __future__ import annotations

import glob
import os
import re

import numpy as np
from PySide6.QtCore import QObject, QRunnable, QSize, Qt, QThreadPool, QTimer, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QButtonGroup, QFrame, QGraphicsOpacityEffect, QGridLayout, QHBoxLayout, QLabel,
    QLayout, QMenu, QPushButton, QScrollArea, QVBoxLayout, QWidget,
)

from .. import widgets as W
from . import icons
from .header import ElidedLabel, WorkspaceHeader
from .panels import SidePanels
from .view import ItemButton

import safi_projects  # noqa: E402  (model put code/ on sys.path)

#: frames a thumbnail averages, spread over the movie
THUMB_FRAMES = 6
#: a thumbnail's size in device pixels (shown at half)
THUMB_SIZE = (412, 220)
CARD_MIN = 206
CARD_GAP = 12


# ------------------------------------------------------------ background
def thumbnail(folder, size=THUMB_SIZE):
    """A movie's mean over a few frames, as 8-bit grey fitted into ``size``."""
    import safi_io
    from PIL import Image
    source = safi_io.open_source(folder)
    n = len(source)
    if not n:
        raise ValueError("影片里没有帧")
    picks = np.unique(np.linspace(0, n - 1, min(THUMB_FRAMES, n)).round().astype(int))
    stack = np.asarray(source.read_indices(picks) if hasattr(source, "read_indices")
                       else source.read_range(0, 1), np.float64)
    mean = stack.mean(axis=0)
    lo, hi = np.percentile(mean, [1.0, 99.8])
    grey = (np.clip((mean - lo) / ((hi - lo) or 1.0), 0, 1) * 255).astype(np.uint8)
    image = Image.fromarray(grey)
    image.thumbnail(size, Image.Resampling.LANCZOS)
    return np.asarray(image), (int(mean.shape[0]), int(mean.shape[1]))


def products_on_disk(folder, name):
    """The thresholds of the 1a and 1c products already in a movie's folder
    (and its ROI folders): ``{"1a": [k...], "1c": [k...]}``. Found by name,
    as the steps find them (D-013); read-only."""
    def ks(paths, pattern):
        found = set()
        for path in paths:
            match = re.search(pattern, os.path.basename(path))
            if match:
                try:
                    found.add(float(match.group(1)))
                except ValueError:
                    pass
        return sorted(found)
    stem = glob.escape(name)
    fitted = glob.glob(os.path.join(glob.escape(folder), f"fitted_{stem}_th*.mat"))
    events = (glob.glob(os.path.join(glob.escape(folder), f"events_{stem}_th*_MATLAB"))
              + glob.glob(os.path.join(glob.escape(folder), "ROI-*", f"events_{stem}_th*_MATLAB")))
    return {"1a": ks(fitted, r"_th([0-9.]+?)\.mat$"),
            "1c": ks([p for p in events if os.path.isdir(p)], r"_th([0-9.]+?)_MATLAB$")}


class _Signals(QObject):
    done = Signal(str, object)          # key, (grey, shape, products) or Exception


class _Job(QRunnable):
    def __init__(self, key, folder, name, signals):
        super().__init__()
        self.key, self.folder, self.name, self.signals = key, folder, name, signals

    def run(self):
        try:
            grey, shape = thumbnail(self.folder)
            result = (grey, shape, products_on_disk(self.folder, self.name))
        except Exception as exc:                          # noqa: BLE001
            try:
                result = (None, None, products_on_disk(self.folder, self.name), exc)
            except Exception:                             # noqa: BLE001
                result = exc
        self.signals.done.emit(self.key, result)


# ---------------------------------------------------------------- pieces
def chip(text, tone):
    label = QLabel(text)
    label.setObjectName({"ok": "ExBadgeOk", "warn": "ExBadgeWarn", "err": "ExBadgeErr",
                         "accent": "ExBadgeAccent"}.get(tone, "ExBadge"))
    return label


def set_tone(label, tone):
    label.setObjectName({"ok": "ExBadgeOk", "warn": "ExBadgeWarn", "err": "ExBadgeErr",
                         "accent": "ExBadgeAccent"}.get(tone, "ExBadge"))
    label.style().unpolish(label)
    label.style().polish(label)


class CalibCard(QFrame):
    """One acquisition value, where it comes from, and a note."""

    def __init__(self, name, parent=None):
        super().__init__(parent)
        self.setObjectName("ExCard")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(6)
        self.name = W.label(name, "ExCardName")
        self.value = W.label("—", "ExValue")
        self.badge = chip("", "")
        self.note = W.label("", "ExNote", wrap=True)
        layout.addWidget(self.name)
        layout.addWidget(self.value)
        layout.addWidget(self.badge, 0, Qt.AlignLeft)
        layout.addWidget(self.note)
        layout.addStretch(1)
        self.setMinimumWidth(150)

    def show_value(self, value, source, tone="", note="", tip=""):
        self.value.setText(value)
        self.badge.setText(source)
        set_tone(self.badge, tone)
        self.note.setText(note)
        self.note.setVisible(bool(note))
        self.setToolTip(tip)
        self.setProperty("tone", tone)
        self.setObjectName("ExCardErr" if tone == "err" else
                           "ExCardWarn" if tone == "warn" else "ExCard")
        self.style().unpolish(self)
        self.style().polish(self)


class AlertBar(QFrame):
    """A problem to look at before analysing, with its fix when there is one
    (tone "ok": a confirmation, D-067)."""

    def __init__(self, tone, text, action="", on_action=None, parent=None):
        super().__init__(parent)
        self.setObjectName({"err": "ExAlertErr", "ok": "ExAlertOk"}.get(tone, "ExAlertWarn"))
        self.setAccessibleName("提示")
        row = QHBoxLayout(self)
        row.setContentsMargins(14, 10, 10, 10)
        row.setSpacing(10)
        mark = W.label("✓" if tone == "ok" else "⚠", "ExAlertText")
        mark.setAlignment(Qt.AlignTop)
        self.text = W.label(text, "ExAlertText", wrap=True)
        self.text.setTextFormat(Qt.RichText)
        row.addWidget(mark)
        row.addWidget(self.text, 1)
        self.button = None
        if action:
            self.button = W.button(action, on_click=on_action)
            row.addWidget(self.button, 0, Qt.AlignTop)


class ThumbLabel(QLabel):
    """The movie's mean, scaled to the room it has, never cropped."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.source = None
        self.setMinimumWidth(1)

    def set_source(self, pixmap):
        self.source = pixmap
        self._scale()

    def _scale(self):
        if self.source is None or self.source.isNull():
            return
        ratio = self.devicePixelRatioF()
        size = self.size() * ratio
        scaled = self.source.scaled(size, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        scaled.setDevicePixelRatio(ratio)
        super().setPixmap(scaled)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._scale()


class DatasetCard(QFrame):
    """A dataset: thumbnail, name, role, concentration · frames · exposure, state."""

    clicked = Signal(int)
    pressed = Signal(int, int)          # index, keyboard modifiers (Ctrl / Shift: several)
    activated = Signal(int)
    menu_requested = Signal(int, object)

    def __init__(self, index, parent=None):
        super().__init__(parent)
        self.index = index
        self.setObjectName("ExDataset")
        self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.StrongFocus)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.thumb = ThumbLabel()
        self.thumb.setObjectName("ExThumb")
        self.thumb.setFixedHeight(110)
        self.thumb.setAlignment(Qt.AlignCenter)
        self.thumb.setText("读取缩略图…")
        layout.addWidget(self.thumb)
        body = QVBoxLayout()
        body.setContentsMargins(12, 10, 12, 12)
        body.setSpacing(6)
        top = QHBoxLayout()
        top.setSpacing(8)
        self.name = ElidedLabel("", "ExCardTitle")
        self.role = chip("", "")
        top.addWidget(self.name, 1)
        top.addWidget(self.role)
        body.addLayout(top)
        self.info = W.label("", "ExNote")
        self.state = W.label("", "ExState")
        body.addWidget(self.info)
        body.addWidget(self.state)
        layout.addLayout(body)
        self.fade = QGraphicsOpacityEffect(self)
        self.fade.setOpacity(1.0)
        self.setGraphicsEffect(self.fade)
        self.setMinimumWidth(CARD_MIN)

    def set_selected(self, on):
        self.setObjectName("ExDatasetSel" if on else "ExDataset")
        self.style().unpolish(self)
        self.style().polish(self)

    def set_enabled_look(self, on):
        self.fade.setOpacity(1.0 if on else 0.5)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.pressed.emit(self.index, int(event.modifiers().value))
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.activated.emit(self.index)

    def contextMenuEvent(self, event):
        self.menu_requested.emit(self.index, event.globalPos())

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key_Return, Qt.Key_Enter):
            self.activated.emit(self.index)
        elif event.key() == Qt.Key_Space:
            self.clicked.emit(self.index)
        else:
            super().keyPressEvent(event)

    def focusInEvent(self, event):
        if event.reason() not in (Qt.MouseFocusReason, Qt.PopupFocusReason):
            self.clicked.emit(self.index)
        super().focusInEvent(event)


class CardGrid(QWidget):
    """Cards in as many columns of at least CARD_MIN px as fit. Its minimum
    width is one card, not the columns it has now: those follow the width,
    so the page can shrink and the cards reflow."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.grid = QGridLayout(self)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setSpacing(CARD_GAP)
        self.grid.setSizeConstraint(QLayout.SetNoConstraint)
        self.cards = []
        self.columns = 0

    def set_cards(self, cards):
        for card in self.cards:
            self.grid.removeWidget(card)
            card.setParent(None)
            card.deleteLater()
        self.cards = list(cards)
        self.columns = 0
        self._place()

    def _place(self):
        width = max(self.width(), CARD_MIN)
        columns = max(1, (width + CARD_GAP) // (CARD_MIN + CARD_GAP))
        if columns == self.columns and all(c.parent() is self for c in self.cards):
            return
        self.columns = columns
        for card in self.cards:
            self.grid.removeWidget(card)
        for i, card in enumerate(self.cards):
            card.setParent(self)
            self.grid.addWidget(card, i // columns, i % columns)
            card.show()
        for c in range(max(columns, 1) + 8):
            self.grid.setColumnStretch(c, 1 if c < columns else 0)

    def minimumSizeHint(self):
        return QSize(CARD_MIN, self.grid.minimumSize().height())

    def sizeHint(self):
        return QSize(CARD_MIN, self.grid.sizeHint().height())

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._place()


class Segmented(QFrame):
    """Two or three exclusive choices bound to one model value."""

    def __init__(self, var, choices, parent=None):
        super().__init__(parent)
        self.setObjectName("WbModeBox")
        self.setFixedHeight(34)
        self.var = var
        row = QHBoxLayout(self)
        row.setContentsMargins(3, 3, 3, 3)
        row.setSpacing(2)
        self.group = QButtonGroup(self)
        self.buttons = {}
        for value, text, tip in choices:
            button = QPushButton(text)
            button.setObjectName("WbMode")
            button.setCheckable(True)
            button.setCursor(Qt.PointingHandCursor)
            button.setToolTip(tip)
            button.clicked.connect(lambda _c=False, v=value: self.var.set(v))
            self.group.addButton(button)
            self.buttons[value] = button
            row.addWidget(button)
        var.changed.connect(lambda _v: self._show())
        self._show()

    def _show(self):
        button = self.buttons.get(self.var.get())
        if button is not None:
            button.setChecked(True)


class ProjectColumn(QFrame):
    """The left column: recent experiments and 打开实验目录…"""

    chosen = Signal(int)
    open_requested = Signal()
    collapse_clicked = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("WbSideLeft")
        self.collapsed = False
        self.buttons = []
        self.group = QButtonGroup(self)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 12, 8, 10)
        layout.setSpacing(4)
        self.caption = W.label("实验", "WbCaption")
        layout.addWidget(self.caption)
        self.list_box = QVBoxLayout()
        self.list_box.setSpacing(2)
        layout.addLayout(self.list_box)
        self.none = W.label("还没有打开过实验", "FieldHint", wrap=True)
        layout.addWidget(self.none)
        self.open_button = QPushButton("打开实验目录…")
        self.open_button.setObjectName("ExOpen")
        self.open_button.setCursor(Qt.PointingHandCursor)
        self.open_button.setToolTip("选一个实验目录并扫描其中的影片文件夹")
        self.open_button.clicked.connect(self.open_requested.emit)
        layout.addSpacing(6)
        layout.addWidget(self.open_button)
        layout.addStretch(1)
        self.collapse_button = QPushButton()
        self.collapse_button.setObjectName("WbItem")
        self.collapse_button.setCursor(Qt.PointingHandCursor)
        self.collapse_button.clicked.connect(self.collapse_clicked.emit)
        layout.addWidget(self.collapse_button)
        self._colour()

    def _colour(self):
        ink = W.PALETTE["text_dim"]
        self.collapse_button.setIcon(icons.icon("expand" if self.collapsed else "collapse", ink))
        self.collapse_button.setText("" if self.collapsed else "收起左栏")
        self.collapse_button.setToolTip("展开左栏" if self.collapsed else "收起左栏（只留图标）")
        self.collapse_button.setAccessibleName(self.collapse_button.toolTip())
        self.open_button.setIcon(icons.icon("folder", W.PALETTE["accent"]))

    def set_collapsed(self, on):
        self.collapsed = bool(on)
        self.caption.setVisible(not on)
        self.none.setVisible(not on and not self.buttons)
        self.open_button.setText("" if on else "打开实验目录…")
        for button in self.buttons:
            button.set_collapsed(on)
        self._colour()

    def set_items(self, items, current):
        """``items``: the recent entries (saved documents); ``current``: the
        experiment folder now open."""
        for button in self.buttons:
            self.group.removeButton(button)
            self.list_box.removeWidget(button)
            button.setParent(None)
            button.deleteLater()
        self.buttons = []
        now = os.path.normcase(os.path.normpath(current)) if current else ""
        for index, item in enumerate(items):
            src = str(item.get("src", ""))
            name = os.path.basename(os.path.normpath(src)) or src
            structure = "单浓度" if item.get("dataset_structure") == "single" else "多浓度"
            button = ItemButton(name, structure)
            button.set_icon(icons.icon("folder", W.PALETTE["text_dim"], 16), 16)
            button.setToolTip(f"{src}\n{structure} · "
                              + ("无对照" if item.get("control_state") == "without_control"
                                 else "有对照") + "\n点击恢复这个实验的全部参数")
            button.clicked.connect(lambda _c=False, i=index: self.chosen.emit(i))
            self.group.addButton(button)
            self.list_box.addWidget(button)
            self.buttons.append(button)
            button.set_collapsed(self.collapsed)
            if now and os.path.normcase(os.path.normpath(src)) == now:
                button.setChecked(True)
        self.none.setVisible(not items and not self.collapsed)


# ------------------------------------------------------------------ page
class ExperimentPage(QWidget):
    workspace_requested = Signal(str)
    mode_changed = Signal(bool)
    open_requested = Signal()
    recent_chosen = Signal(int)
    rescan_requested = Signal()
    all_enabled = Signal(bool)
    dataset_enabled = Signal(int, bool)
    datasets_enabled = Signal(list, bool)  # several rows at once
    videos_requested = Signal(list)        # names ticked at first; [] = the enabled ones
    reference_requested = Signal(int)
    edit_requested = Signal(int)
    global_mask_requested = Signal()
    guide_requested = Signal()             # 快速上手 (D-073)
    adopt_pixel_requested = Signal()
    disable_requested = Signal(list)       # dataset names
    classic_requested = Signal()
    next_requested = Signal()

    def __init__(self, model, settings=None, menu=None, parent=None):
        super().__init__(parent)
        self.setObjectName("ExperimentPage")
        self.model = model
        self.selected = -1
        self.picked = set()                # the cards chosen (Ctrl / Shift: several)
        self.anchor = -1
        self.cards = []
        self.thumbs = {}                   # key -> (QPixmap | None, shape, products, error)
        self.pending = set()
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(2)
        self.signals = _Signals()
        self.signals.done.connect(self._thumb_done)
        self.active = False
        self.refresh_timer = QTimer(self)
        self.refresh_timer.setSingleShot(True)
        self.refresh_timer.setInterval(120)
        self.refresh_timer.timeout.connect(self.refresh)
        for key in ("src", "out", "pixel_nm", "pixel_auto", "pixel_base", "magnification",
                    "pixel_from_movie", "exp_time", "k", "start", "stop", "global_mask",
                    "dataset_structure", "control_state", "dataset_k"):
            if key in model.vars:
                model.vars[key].changed.connect(lambda _v: self.refresh_timer.start())

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        self.header = WorkspaceHeader("实验", menu)
        self.header.workspace_requested.connect(self.workspace_requested.emit)
        self.header.mode_changed.connect(self.mode_changed.emit)
        outer.addWidget(self.header)
        self.left = ProjectColumn()
        self.left.chosen.connect(self.recent_chosen.emit)
        self.left.open_requested.connect(self.open_requested.emit)
        self.centre = self._centre()
        self.right = self._right()
        self.panels = SidePanels(self.left, self.centre, self.right, settings=settings,
                                 key="experiment")
        self.left.collapse_clicked.connect(self.panels.toggle_left)
        self.panels.changed.connect(self._columns_changed)
        outer.addWidget(self.panels, 1)
        outer.addWidget(self._footer())
        self.refresh()

    # ------------------------------------------------------------ layout
    def _centre(self):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setObjectName("ExScroll")
        body = QWidget()
        body.setObjectName("ExBody")
        layout = QVBoxLayout(body)
        layout.setContentsMargins(24, 20, 24, 20)
        layout.setSpacing(16)

        # nothing open yet
        self.empty = QWidget()
        empty = QVBoxLayout(self.empty)
        empty.setSpacing(14)
        empty.addStretch(1)
        icon = QLabel()
        icon.setAlignment(Qt.AlignCenter)
        icon.setPixmap(icons.icon("folder", W.PALETTE["text_dim"], 56).pixmap(QSize(56, 56)))
        self.empty_icon = icon
        empty.addWidget(icon)
        title = W.label("还没有打开实验", "ExTitle")
        title.setAlignment(Qt.AlignCenter)
        empty.addWidget(title)
        text = W.label("选一个实验目录，SAFI 会找出其中每个影片文件夹，读出尺寸、帧数、曝光和像元，"
                       "并列出样品与对照。", "ExSub", wrap=True)
        text.setAlignment(Qt.AlignCenter)
        text.setFixedWidth(460)
        # centred in its row the label gets one line unless told its height
        text.ensurePolished()
        text.setMinimumHeight(text.heightForWidth(460) + 8)
        empty.addWidget(text, 0, Qt.AlignHCenter)
        self.empty_open = W.button("打开实验目录…", "Primary", self.open_requested.emit)
        self.empty_recent = W.button("打开最近的实验", on_click=lambda: self.recent_chosen.emit(0))
        self.empty_guide = W.button("快速上手", "Ghost", self.guide_requested.emit,
                                    tip="一步一步：从打开实验目录到看结果（D-073）")
        empty.addLayout(W.row(None, self.empty_open, self.empty_recent, None, spacing=10))
        empty.addLayout(W.row(None, self.empty_guide, None, spacing=10))
        empty.addStretch(2)
        layout.addWidget(self.empty, 1)

        self.full = QWidget()
        full = QVBoxLayout(self.full)
        full.setContentsMargins(0, 0, 0, 0)
        full.setSpacing(16)
        head = QHBoxLayout()
        head.setSpacing(16)
        titles = QVBoxLayout()
        titles.setSpacing(4)
        self.title = W.label("", "ExTitle")
        self.subtitle = ElidedLabel("", "ExSub")
        titles.addWidget(self.title)
        titles.addWidget(self.subtitle)
        head.addLayout(titles, 1)
        v = self.model.vars
        self.structure = Segmented(v["dataset_structure"], (
            ("single", "单浓度", "只有一个浓度：可做配对质控，不能拟合 Langmuir"),
            ("multi", "多浓度同视野", "同一视野的多个浓度：完整流程")))
        self.control = Segmented(v["control_state"], (
            ("with_control", "有对照", "有对照组（如 PBS）"),
            ("without_control", "无对照", "没有对照组：只报告绝对动力学")))
        head.addWidget(self.structure, 0, Qt.AlignBottom)
        head.addWidget(self.control, 0, Qt.AlignBottom)
        self.rescan = W.button("重新扫描", on_click=self.rescan_requested.emit,
                               tip="重新扫描实验目录（手动选的 mask 保留）")
        head.addWidget(self.rescan, 0, Qt.AlignBottom)
        self.guide_button = W.button("快速上手", "Ghost", self.guide_requested.emit,
                                     tip="一步一步：从打开实验目录到看结果（F1，D-073）")
        head.addWidget(self.guide_button, 0, Qt.AlignBottom)
        full.addLayout(head)

        self.calib_box = QWidget()
        self.calib_grid = QGridLayout(self.calib_box)
        self.calib_grid.setContentsMargins(0, 0, 0, 0)
        self.calib_grid.setSpacing(12)
        self.calib = {key: CalibCard(name) for key, name in (
            ("pixel", "像元尺寸"), ("exposure", "曝光时间"), ("frames", "帧数"),
            ("k", "检测阈值（k）"))}
        self.calib_columns = 0
        full.addWidget(self.calib_box)
        self.alerts_box = QVBoxLayout()
        self.alerts_box.setSpacing(8)
        full.addLayout(self.alerts_box)
        self.alerts = []

        # three rows, so the buttons never widen the column past the window:
        # the title and the links, the actions on all datasets, and -- only
        # while several cards are chosen -- the actions on those (D-068)
        heading = QHBoxLayout()
        heading.setSpacing(12)
        heading.addWidget(W.label("数据集", "ExSection"))
        self.counts = ElidedLabel("", "ExSub")
        heading.addWidget(self.counts, 1)
        self.picked_note = W.label("", "ExSub")
        self.picked_on = W.button("启用所选", on_click=lambda: self._set_picked(True),
                                  tip="启用选中的数据集（按住 Ctrl 或 Shift 点卡片可选多个，Ctrl+A 全选）")
        self.picked_off = W.button("停用所选", on_click=lambda: self._set_picked(False),
                                   tip="停用选中的数据集（按住 Ctrl 或 Shift 点卡片可选多个，Ctrl+A 全选）")
        self.videos_button = W.button(
            "导出预览视频…", on_click=self._videos,
            tip="一次导出多组影片的预览视频（AVI / GIF）；选了几张卡片时先勾选它们")
        self.enable_all = W.button("全部启用", on_click=lambda: self.all_enabled.emit(True))
        self.global_mask = W.button("给全部选光学参考图（mask）…",
                                    on_click=self.global_mask_requested.emit,
                                    tip="选一张光学参考图给所有数据集的图 2 用（优先于各自的 mask）")
        self.table_link = W.button("表格与全部设置…", "Ghost", self.classic_requested.emit,
                                   tip="原来的数据页：完整数据集表、相机常数、概览投影、输出目录、导入 MATLAB 产物")
        self.details_button = W.button("详情", on_click=lambda: self.panels.toggle_drawer(True),
                                       tip="打开所选数据集的详情")
        self.details_button.hide()
        heading.addWidget(self.table_link)
        heading.addWidget(self.details_button)
        full.addLayout(heading)
        actions = QHBoxLayout()
        actions.setSpacing(10)
        for widget in (self.enable_all, self.videos_button, self.global_mask):
            actions.addWidget(widget)
        actions.addStretch(1)
        full.addLayout(actions)
        self.picked_row = QWidget()
        chosen = QHBoxLayout(self.picked_row)
        chosen.setContentsMargins(0, 0, 0, 0)
        chosen.setSpacing(10)
        self.picked_note.setObjectName("ExSectionSmall")
        for widget in (self.picked_note, self.picked_on, self.picked_off):
            chosen.addWidget(widget)
        chosen.addStretch(1)
        self.picked_row.hide()
        full.addWidget(self.picked_row)
        self.grid = CardGrid()
        full.addWidget(self.grid)
        from .. import shortcuts
        shortcuts.add(self.grid, "Ctrl+A", self.pick_all)
        full.addStretch(1)
        layout.addWidget(self.full, 1)
        scroll.setWidget(body)
        self.scroll = scroll
        return scroll

    def _right(self):
        column = QFrame()
        column.setObjectName("WbSideRight")
        layout = QVBoxLayout(column)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        head = QWidget()
        top = QVBoxLayout(head)
        top.setContentsMargins(16, 14, 16, 12)
        top.setSpacing(4)
        caption = QHBoxLayout()
        caption.addWidget(W.label("所选数据集", "ExSub"))
        caption.addStretch(1)
        self.drawer_close = W.button("收起", "Ghost", lambda: self.panels.toggle_drawer(False),
                                     tip="收起详情抽屉")
        self.drawer_close.hide()
        caption.addWidget(self.drawer_close)
        top.addLayout(caption)
        self.sel_name = ElidedLabel("—", "WbPanelTitle")
        top.addWidget(self.sel_name)
        layout.addWidget(head)
        line = QFrame()
        line.setObjectName("Divider")
        line.setFixedHeight(1)
        layout.addWidget(line)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        body = QWidget()
        inner = QVBoxLayout(body)
        inner.setContentsMargins(16, 12, 16, 12)
        inner.setSpacing(14)
        self.no_selection = W.label("打开实验后，点一个数据集在这里看它的尺寸、帧数、曝光、像元、浓度、"
                                    "检测阈值（k）和光学参考图（mask），以及每一项的来源。", "ExNote", wrap=True)
        inner.addWidget(self.no_selection)
        self.facts_box = QWidget()
        self.facts = QGridLayout(self.facts_box)
        self.facts.setContentsMargins(0, 0, 0, 0)
        self.facts.setHorizontalSpacing(8)
        self.facts.setVerticalSpacing(7)
        for column_index, caption in enumerate(("项目", "值", "来源")):
            self.facts.addWidget(W.label(caption, "ExColHead"), 0, column_index)
        self.fact_rows = {}
        for row_index, key in enumerate(("影片", "尺寸", "帧数", "曝光", "像元", "浓度", "角色",
                                         "检测阈值（k）", "光学参考图（mask）"), 1):
            name = W.label(key, "ExFactName", wrap=True)
            value = W.label("—", "ExFactValue", wrap=True)
            source = W.label("", "ExNote", wrap=True)
            value.setTextInteractionFlags(Qt.TextSelectableByMouse)
            self.facts.addWidget(name, row_index, 0, Qt.AlignTop)
            self.facts.addWidget(value, row_index, 1, Qt.AlignTop)
            self.facts.addWidget(source, row_index, 2, Qt.AlignTop)
            self.fact_rows[key] = (value, source)
        self.facts.setColumnStretch(1, 1)
        self.facts.setColumnStretch(2, 1)
        inner.addWidget(self.facts_box)
        self.progress_title = W.label("分析进度", "ExSectionSmall")
        inner.addWidget(self.progress_title)
        self.progress = W.label("", "ExFactValue", wrap=True)
        self.progress.setTextFormat(Qt.RichText)
        inner.addWidget(self.progress)
        inner.addStretch(1)
        scroll.setWidget(body)
        layout.addWidget(scroll, 1)
        foot = QWidget()
        actions = QGridLayout(foot)
        actions.setContentsMargins(16, 10, 16, 12)
        actions.setSpacing(8)
        self.toggle_button = W.button("停用", on_click=self._toggle_selected)
        self.reference_button = W.button("设为配准参考", on_click=lambda: self._act(
            self.reference_requested))
        self.edit_button = W.button("编辑（含 mask）…", on_click=lambda: self._act(
            self.edit_requested))
        actions.addWidget(self.toggle_button, 0, 0)
        actions.addWidget(self.reference_button, 0, 1)
        actions.addWidget(self.edit_button, 1, 0, 1, 2)
        layout.addWidget(foot)
        return column

    def _footer(self):
        bar = QFrame()
        bar.setObjectName("WbBarTop")
        bar.setFixedHeight(48)
        row = QHBoxLayout(bar)
        row.setContentsMargins(16, 0, 16, 0)
        row.setSpacing(12)
        self.state = chip("", "")
        self.footnote = ElidedLabel("", "ExSub")
        self.next_button = W.button("下一步：分析 →", "Primary", self.next_requested.emit,
                                    tip="打开图像分析工作台")
        row.addWidget(self.state, 0, Qt.AlignVCenter)
        row.addWidget(self.footnote, 1)
        row.addWidget(self.next_button)
        return bar

    # ---------------------------------------------------------- columns
    def _columns_changed(self):
        _collapsed, left, right, drawer = self.panels.widths()
        self.details_button.setVisible(drawer)
        self.drawer_close.setVisible(drawer)
        centre = self.panels.width() - left - (0 if drawer else right) - 14
        columns = 4 if centre >= 760 else 2
        if columns != self.calib_columns:
            self.calib_columns = columns
            for i, card in enumerate(self.calib.values()):
                self.calib_grid.addWidget(card, i // columns, i % columns)
            for c in range(4):
                self.calib_grid.setColumnStretch(c, 1 if c < columns else 0)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._columns_changed()

    # ------------------------------------------------------------ data
    def set_recents(self, items):
        self.recents = list(items)
        self.left.set_items(self.recents, self.model.get("src"))
        self.empty_recent.setVisible(bool(self.recents))

    def _folder(self, row):
        src = self.model.get("src").strip()
        path = str(row.get("path", ""))
        return os.path.normpath(path if os.path.isabs(path) or not src
                                else os.path.join(src, path))

    def _k_for(self, row):
        if row.get("threshold_k") is not None:
            return float(row["threshold_k"]), "本数据集单独设"
        try:
            return float(self.model.get("k")), "全局（检测页）"
        except ValueError:
            return None, "检测页填写有误"

    def refresh(self):
        """Redraw from the model (and the background reads already done)."""
        rows = self.model.dataset_rows
        src = self.model.get("src").strip()
        self.header.set_project(src)
        self.left.set_items(getattr(self, "recents", []), src)
        has = bool(src) and bool(rows)
        self.empty.setVisible(not has)
        self.full.setVisible(has)
        self.right.setVisible(self.right.isVisible() if self.panels.in_drawer else True)
        if not has:
            self._footer_state([])
            self._show_selected()
            return
        live = [r for r in rows if r.get("enabled", True)]
        self.title.setText(os.path.basename(os.path.normpath(src)))
        out = self.model.out_path()
        where = ("结果写到实验目录本身" if os.path.normcase(os.path.normpath(out))
                 == os.path.normcase(os.path.normpath(src)) else f"结果写到 {out}")
        self.subtitle.setText(f"{src} · {len(rows)} 个影片文件夹 · {where}")
        self._calibration(live)
        problems = self._alerts(live)
        samples = sum(1 for r in live if r.get("role") == "sample")
        dye = safi_projects.enabled_fluorophore(rows)
        self.counts.setText(f"启用 {len(live)} / {len(rows)} · 样品 {samples}、对照 {len(live) - samples}"
                            + (f" · 荧光分子 {dye}" if dye else ""))
        self.enable_all.setVisible(len(live) < len(rows))
        self._cards(rows)
        if not 0 <= self.selected < len(rows):
            self.selected = next((i for i, r in enumerate(rows) if r.get("enabled", True)), 0)
        self._show_selected()
        self._footer_state(problems)

    # calibration cards
    def _calibration(self, live):
        m = self.model
        check = m.pixel_check()
        current, groups = check["current"], check["groups"]
        shown = "—" if current is None else f"{current:g} nm"
        tip = "；".join(f"{nm:g} nm：{'、'.join(names)}" for nm, names in sorted(groups.items()))
        if current is None:
            self.calib["pixel"].show_value("填写有误", "像元尺寸读不出来", "err",
                                           "在「表格与全部设置」的采集标定里改")
        elif check["status"] == "match":
            (movie,) = groups
            self.calib["pixel"].show_value(shown, f"影片元数据 · {len(groups[movie])} 个一致", "ok",
                                           "跟随影片记录" if m.flag("pixel_from_movie") else "", tip)
        elif check["status"] == "mixed":
            # each runs at its own (D-068)
            self.calib["pixel"].show_value(
                f"{len(groups)} 种", "按数据集", "warn",
                "；".join(f"{len(n)} 个 {nm:g} nm" for nm, n in sorted(groups.items()))
                + "；1a–1c 各按自己的像元跑", tip)
        elif check["status"] == "differs":
            (movie,) = groups
            self.calib["pixel"].show_value(f"{movie:g} nm", "影片元数据 · 面板不同", "warn",
                                           f"面板填的 {shown} 只给没有记录的影片用，见下方提示", tip)
        else:
            source = ("基准 / 倍数换算" if m.flag("pixel_auto") else
                      "默认值" if m._is_default("pixel_nm", current) else "手动输入")
            self.calib["pixel"].show_value(shown, source, "", "影片里没有像元记录")

        exposures = m.movie_exposures()
        if not exposures:
            self.calib["exposure"].show_value("—", "没有启用的数据集", "")
        elif any(s is None or s <= 0 for s, _ in exposures.values()):
            self.calib["exposure"].show_value("填写有误", "曝光读不出来", "err")
        else:
            by = {}
            for name, (seconds, _rec) in exposures.items():
                by.setdefault(seconds, []).append(name)
            recorded = sum(1 for _s, rec in exposures.values() if rec)
            tip = "；".join(f"{name} {s * 1000:g} ms（{'影片记录' if rec else '按面板'}）"
                           for name, (s, rec) in exposures.items())
            if len(by) > 1:
                self.calib["exposure"].show_value(
                    " / ".join(f"{s * 1000:g}" for s in sorted(by)) + " ms", "曝光不同", "warn",
                    "；".join(f"{s * 1000:g} ms × {len(n)}" for s, n in sorted(by.items()))
                    + "；每个数据集按自己的曝光换算", tip)
            else:
                (seconds,) = by
                if recorded == len(exposures):
                    source, tone = "影片元数据", "ok"
                elif recorded == 0:
                    source = ("默认值" if m._is_default("exp_time", seconds) else "手动输入")
                    tone = ""
                else:
                    source, tone = f"{recorded} 个影片记录、{len(exposures) - recorded} 个按面板", "warn"
                self.calib["exposure"].show_value(f"{seconds * 1000:g} ms", source, tone,
                                                  "每个数据集按自己的记录换算", tip)

        frames = [int(r["frames"]) for r in live if r.get("frames")]
        start, stop = m.get("start").strip(), m.get("stop").strip()
        span = (f"分析范围：第 {start} 帧起，" + ("到最后" if stop in ("", "-1", "0")
                                                 else f"到第 {stop} 帧"))
        if frames:
            value = (f"{min(frames):,}" if min(frames) == max(frames)
                     else f"{min(frames):,}–{max(frames):,}")
            self.calib["frames"].show_value(value, "扫描影片文件夹", "", span)
        else:
            self.calib["frames"].show_value("—", "没有启用的数据集", "", span)

        k = m.get("k").strip()
        own = [r.get("name", "") for r in live if r.get("threshold_k") is not None]
        try:
            default = m._is_default("k", float(k))
            k = f"{float(k):g}"
        except ValueError:
            default = False
        self.calib["k"].show_value(k or "—", "默认值" if default else "检测页", "warn" if own else "",
                                   f"{len(own)} 个数据集单独设了 k：" + "、".join(own) if own
                                   else "所有数据集用同一个 k")

    # problems worth fixing before analysing
    def _alerts(self, live):
        for bar in self.alerts:
            self.alerts_box.removeWidget(bar)
            bar.setParent(None)
            bar.deleteLater()
        self.alerts = []
        problems = []
        check = self.model.pixel_check()
        groups = check["groups"]
        if check["status"] == "mixed":
            main = max(groups.items(), key=lambda kv: len(kv[1]))
            others = [(nm, names) for nm, names in groups.items() if nm != main[0]]
            odd = [n for _nm, names in others for n in names]
            text = ("<b>" + "；".join(f"{'、'.join(names)} 的影片记录像元 {nm:g} nm"
                                      for nm, names in others) + "</b>"
                    + f"，其余 {len(main[1])} 个是 {main[0]:g} nm。检测定位（1a）到事件筛选（1c）"
                    "各按自己的像元分开跑；颗粒配准（3）及之后的步骤一次只能用同一像元的一组。")
            problems.append(("warn", text, f"停用这 {len(odd)} 个数据集",
                             lambda _checked=False, names=odd:
                             self.disable_requested.emit(list(names))))
        elif check["status"] == "differs":
            (movie,) = groups
            current = check["current"]
            problems.append(("warn", f"<b>影片记录像元 {movie:g} nm</b>，面板填的是 "
                             f"{'—' if current is None else f'{current:g}'} nm：各数据集按影片的 "
                             f"{movie:g} nm 分析，运行前会问一次；要一直用面板的值，在运行时选「仍用」。",
                             f"用影片的 {movie:g} nm", self.adopt_pixel_requested.emit))
        if self.model.dataset_rows and not live:
            problems.append(("err", "<b>没有启用的数据集</b>：至少启用一个才能分析。", "全部启用",
                             lambda: self.all_enabled.emit(True)))
        concentrations = sorted({float(r["concentration_nm"]) for r in live
                                 if r.get("role") == "sample"
                                 and isinstance(r.get("concentration_nm"), (int, float))})
        if self.model.get("dataset_structure") == "single" and len(concentrations) > 1:
            problems.append(("warn", f"启用的样品有 {len(concentrations)} 个浓度（"
                             + "、".join(f"{c:g} nM" for c in concentrations)
                             + "），实验结构却是「单浓度」：单浓度不做浓度拟合（5a）。",
                             "改为多浓度同视野",
                             lambda: self.model.set("dataset_structure", "multi")))
        elif self.model.get("dataset_structure") == "multi" and len(concentrations) == 1:
            problems.append(("warn", "启用的样品只有一个浓度，实验结构却是「多浓度同视野」："
                             "浓度拟合（5a）至少要两个浓度。", "改为单浓度",
                             lambda: self.model.set("dataset_structure", "single")))
        exposures = self.model.movie_exposures()
        values = {s for s, _r in exposures.values() if s}
        if len(values) > 1:
            problems.append(("warn", "启用的数据集曝光不同（" + " / ".join(
                f"{s * 1000:g} ms" for s in sorted(values)) + "）：每个按自己的曝光换算时间，"
                "跨数据集比较速率时请留意。", "", None))
        for tone, text, action, slot in problems:
            bar = AlertBar(tone, text, action, slot)
            self.alerts_box.addWidget(bar)
            self.alerts.append(bar)
        return problems

    # dataset cards
    def _cards(self, rows):
        cards = []
        for index, row in enumerate(rows):
            card = DatasetCard(index)
            card.clicked.connect(lambda index: self.select(index, reveal=True))
            card.pressed.connect(self._card_pressed)
            card.activated.connect(self.edit_requested.emit)
            card.menu_requested.connect(self._card_menu)
            self._fill_card(card, row)
            cards.append(card)
        self.cards = cards
        self.grid.set_cards(cards)
        self.picked = {i for i in self.picked if i < len(cards)}
        self._show_picked()

    def _thumb_key(self, row):
        folder = self._folder(row)
        return f"{folder}|{row.get('frames')}|{row.get('name')}"

    def _fill_card(self, card, row):
        name = str(row.get("name", ""))
        card.name.setText(name)
        sample = row.get("role") == "sample"
        card.role.setText(("样品" if sample else "对照") + (" · 参考" if row.get("reference") else ""))
        set_tone(card.role, "accent" if sample else "")
        conc = row.get("concentration_nm")
        exposure = safi_projects.recorded_exposure(row)
        parts = [f"{conc:g} nM" if isinstance(conc, (int, float)) else "浓度未填",
                 f"{int(row['frames']):,} 帧" if row.get("frames") else "帧数未知",
                 f"{exposure * 1000:g} ms" if exposure else "曝光按面板"]
        card.info.setText(" · ".join(parts))
        card.set_enabled_look(row.get("enabled", True))
        key = self._thumb_key(row)
        done = self.thumbs.get(key)
        if done is None:
            card.thumb.setText("读取缩略图…")
            self._queue(key, row)
            products = None
        else:
            pixmap, shape, products, error = done
            if pixmap is not None:
                card.thumb.set_source(pixmap)
            else:
                card.thumb.setText("读不出影片" + (f"：{error}" if error else ""))
            if shape:
                card.thumb.setToolTip(f"{name} · {shape[1]} × {shape[0]} 像素 · 前后几帧的均值")
        text, tone = self._state(row, products)
        card.state.setText("● " + text)
        card.state.setObjectName({"ok": "ExStateOk", "warn": "ExStateWarn"}.get(tone, "ExState"))
        card.state.style().unpolish(card.state)
        card.state.style().polish(card.state)
        card.setToolTip(f"{name}\n{self._folder(row)}\n点击查看详情，双击编辑，右键更多操作")

    def _state(self, row, products):
        if not row.get("enabled", True):
            return "未启用", ""
        if products is None:
            return "查看已有结果…", ""
        k, _source = self._k_for(row)
        have_1c, have_1a = products.get("1c") or [], products.get("1a") or []
        if k is not None and any(abs(k - x) < 1e-9 for x in have_1c):
            return f"已事件筛选（1c）th{k:g}", "ok"
        if k is not None and any(abs(k - x) < 1e-9 for x in have_1a):
            return f"已检测定位（1a）th{k:g}", "ok"
        if have_1a:
            return ("有 " + "、".join(f"th{x:g}" for x in have_1a)
                    + f" 的定位；k = {k:g} 还没检测" if k is not None else "k 读不出来"), "warn"
        return "还没有分析", ""

    def _queue(self, key, row):
        if key in self.pending:
            return
        self.pending.add(key)
        self.pool.start(_Job(key, self._folder(row), str(row.get("name", "")), self.signals))

    def _thumb_done(self, key, result):
        self.pending.discard(key)
        if isinstance(result, Exception):
            self.thumbs[key] = (None, None, None, str(result))
        else:
            if len(result) == 4:
                grey, shape, products, error = result
                error = str(error)
            else:
                grey, shape, products = result
                error = ""
            pixmap = None
            if grey is not None:
                h, w = grey.shape
                image = QImage(np.ascontiguousarray(grey).data, w, h, w,
                               QImage.Format_Grayscale8).copy()
                pixmap = QPixmap.fromImage(image)
            self.thumbs[key] = (pixmap, shape, products, error)
        rows = self.model.dataset_rows
        for card in self.cards:
            if card.index < len(rows) and self._thumb_key(rows[card.index]) == key:
                self._fill_card(card, rows[card.index])
        if 0 <= self.selected < len(rows) and self._thumb_key(rows[self.selected]) == key:
            self._show_selected()

    def wait_for_thumbnails(self, msecs=30000):
        """Tests and screenshots: let the background reads finish."""
        self.pool.waitForDone(msecs)

    # selection and actions
    def select(self, index, reveal=False, keep=False):
        """Show ``index`` in the right column; it alone is chosen unless
        ``keep`` (a Ctrl / Shift click that adds to the choice)."""
        self.selected = index
        if not keep:
            self.picked = {index} if index >= 0 else set()
            self.anchor = index
        self._show_picked()
        self._show_selected()
        if reveal and self.panels.in_drawer:
            self.panels.toggle_drawer(True)

    def _card_pressed(self, index, modifiers):
        """Click: this card; Ctrl+click: add or take it away; Shift+click:
        the run of cards from the last one clicked."""
        mods = Qt.KeyboardModifier(modifiers)
        if mods & Qt.ShiftModifier and self.anchor >= 0:
            lo, hi = sorted((self.anchor, index))
            self.picked = set(range(lo, hi + 1))
            self.select(index, reveal=False, keep=True)
        elif mods & Qt.ControlModifier:
            self.picked ^= {index}
            self.anchor = index
            shown = index if index in self.picked else (min(self.picked) if self.picked else -1)
            self.select(shown, reveal=False, keep=True)
        else:
            self.select(index, reveal=True)

    def pick_all(self):
        """Ctrl+A: every card."""
        self.picked = set(range(len(self.cards)))
        self._show_picked()
        self._show_selected()

    def _show_picked(self):
        for card in self.cards:
            card.set_selected(card.index in self.picked or card.index == self.selected
                              and not self.picked)
        many = len(self.picked) > 1
        self.picked_row.setVisible(many)
        for widget in (self.picked_note, self.picked_on, self.picked_off):
            widget.setVisible(many)
        if many:
            rows = self.model.dataset_rows
            live = sum(1 for i in self.picked if i < len(rows) and rows[i].get("enabled", True))
            self.picked_note.setText(f"已选 {len(self.picked)} 个（启用 {live} 个）")

    def _videos(self):
        rows = self.model.dataset_rows
        names = ([str(rows[i].get("name", "")) for i in sorted(self.picked) if i < len(rows)]
                 if len(self.picked) > 1 else [])
        self.videos_requested.emit(names)

    def _set_picked(self, on):
        if self.picked:
            self.datasets_enabled.emit(sorted(self.picked), bool(on))

    def _show_selected(self):
        rows = self.model.dataset_rows
        on = 0 <= self.selected < len(rows) and bool(self.model.get("src").strip())
        for button in (self.toggle_button, self.reference_button, self.edit_button):
            button.setEnabled(on)
        for widget in (self.facts_box, self.progress_title, self.progress):
            widget.setVisible(on)
        self.no_selection.setVisible(not on)
        if not on:
            self.sel_name.setText("—")
            self.progress.setText("")
            return
        row = rows[self.selected]
        name = str(row.get("name", ""))
        self.sel_name.setText(name)
        facts = self.fact_rows
        done = self.thumbs.get(self._thumb_key(row))
        shape = (row.get("shape") or (done[1] if done else None))
        facts["影片"][0].setText(str(row.get("path", "")) + os.sep)
        facts["影片"][1].setText("扫描")
        facts["影片"][0].setToolTip(self._folder(row))
        facts["尺寸"][0].setText(f"{shape[-1]} × {shape[-2]}" if shape else "—")
        facts["尺寸"][1].setText("影片首帧" if shape else "")
        facts["帧数"][0].setText(f"{int(row['frames']):,}" if row.get("frames") else "—")
        facts["帧数"][1].setText("影片文件数")
        recorded = safi_projects.recorded_exposure(row)
        try:
            panel = float(self.model.get("exp_time"))
        except ValueError:
            panel = None
        seconds = recorded if recorded is not None else panel
        facts["曝光"][0].setText("—" if seconds is None else f"{seconds * 1000:g} ms")
        facts["曝光"][1].setText("影片元数据" if recorded is not None else "按面板（影片没有记录）")
        # what this dataset runs at (D-068)
        used, source = self.model.dataset_pixels(every=True).get(name, (None, ""))
        facts["像元"][0].setText("—" if used is None else f"{used:.4g} nm")
        facts["像元"][1].setText(source)
        conc = row.get("concentration_nm")
        facts["浓度"][0].setText(f"{conc:g} nM" if isinstance(conc, (int, float)) else "—")
        parsed = safi_projects.parse_concentration(os.path.basename(str(row.get("path", ""))))
        facts["浓度"][1].setText("文件夹名" if parsed is not None and parsed == conc
                               else "数据集表" if conc is not None else "")
        facts["角色"][0].setText(("样品" if row.get("role") == "sample" else "对照")
                               + ("（配准参考）" if row.get("reference") else ""))
        facts["角色"][1].setText("浓度为 0 记作对照" if row.get("role") != "sample" else "")
        k, source = self._k_for(row)
        facts["检测阈值（k）"][0].setText("—" if k is None else f"{k:g}")
        facts["检测阈值（k）"][1].setText(source)
        text, tone, tip = self.model.mask_status(row)
        facts["光学参考图（mask）"][0].setText(text)
        facts["光学参考图（mask）"][0].setToolTip(tip)
        parent = text.startswith("实验目录")
        facts["光学参考图（mask）"][1].setText(
            ("实验目录的 OM，需核对" if tone == "warn" else "实验目录的 OM") if parent else
            {"ok": "可用", "warn": "无法检查", "err": "缺少或不能用"}.get(tone, ""))
        if len(self.picked) > 1:
            every = all(rows[i].get("enabled", True) for i in self.picked if i < len(rows))
            self.toggle_button.setText(f"{'停用' if every else '启用'}所选 {len(self.picked)} 个")
        else:
            self.toggle_button.setText("停用" if row.get("enabled", True) else "启用")
        self.reference_button.setEnabled(bool(row.get("enabled", True)) and not row.get("reference"))
        self._show_progress(row, done[2] if done else None)

    def _show_progress(self, row, products):
        ok, warn, dim = W.PALETTE["select"], W.PALETTE["warn"], W.PALETTE["text_dim"]
        lines = []
        if products is None:
            lines.append(f"<span style='color:{dim}'>查看已有结果…</span>")
        else:
            for step, label in (("1a", "检测定位（1a）"), ("1c", "事件筛选（1c）")):
                have = products.get(step) or []
                if have:
                    lines.append(f"<span style='color:{ok}'>✓</span> {label}："
                                 + "、".join(f"th{x:g}" for x in have))
                else:
                    lines.append(f"<span style='color:{dim}'>○ {label}：还没有结果</span>")
        try:
            states = self.model.step_states(["step5_paired.py", "step4_kinetics.py"])
        except Exception:                                  # noqa: BLE001
            states = {}
        for script, label in (("step5_paired.py", "颗粒配准（3）"),
                              ("step4_kinetics.py", "颗粒动力学（4）")):
            text, tone, _tip = states.get(script, ("未运行", "", ""))
            colour = ok if tone == "ok" else warn if tone in ("warn", "err") else dim
            mark = "✓" if tone == "ok" else "⚠" if tone in ("warn", "err") else "○"
            lines.append(f"<span style='color:{colour}'>{mark}</span> {label}：{text}"
                         f"<span style='color:{dim}'>（全实验）</span>")
        self.progress.setText("<br>".join(lines))

    def _act(self, signal):
        if 0 <= self.selected < len(self.model.dataset_rows):
            signal.emit(self.selected)

    def _toggle_selected(self):
        rows = self.model.dataset_rows
        if len(self.picked) > 1:
            # all of them on, unless all already are
            self._set_picked(not all(rows[i].get("enabled", True) for i in self.picked
                                     if i < len(rows)))
        elif 0 <= self.selected < len(rows):
            self.dataset_enabled.emit(self.selected, not rows[self.selected].get("enabled", True))

    def _card_menu(self, index, where):
        rows = self.model.dataset_rows
        if not 0 <= index < len(rows):
            return
        row = rows[index]
        menu = QMenu(self)
        if index in self.picked and len(self.picked) > 1:
            # the whole choice
            menu.addAction(f"启用所选 {len(self.picked)} 个", lambda: self._set_picked(True))
            menu.addAction(f"停用所选 {len(self.picked)} 个", lambda: self._set_picked(False))
            menu.exec(where)
            return
        self.select(index, reveal=False)
        on = row.get("enabled", True)
        menu.addAction("停用" if on else "启用",
                       lambda: self.dataset_enabled.emit(index, not on))
        reference = menu.addAction("设为配准参考", lambda: self.reference_requested.emit(index))
        reference.setEnabled(bool(on) and not row.get("reference"))
        menu.addAction("编辑（含 mask）…", lambda: self.edit_requested.emit(index))
        menu.exec(where)

    def _footer_state(self, problems):
        rows = self.model.dataset_rows
        live = [r for r in rows if r.get("enabled", True)]
        if not rows or not self.model.get("src").strip():
            self.state.setText("等待")
            set_tone(self.state, "")
            self.footnote.setText("先打开一个实验目录")
            self.next_button.setEnabled(False)
            return
        bad = any(tone == "err" for tone, *_rest in problems)
        self.state.setText("需要处理" if bad else "就绪")
        set_tone(self.state, "err" if bad else "ok")
        structure = "多浓度同视野" if self.model.get("dataset_structure") == "multi" else "单浓度"
        control = "有对照" if self.model.get("control_state") == "with_control" else "无对照"
        pixel = self.calib["pixel"].value.text()
        check = self.model.pixel_check()
        if check["status"] == "mixed":
            pixel = "按数据集（" + " / ".join(f"{nm:g}" for nm in sorted(check["groups"])) + " nm）"
        exposure = self.calib["exposure"].value.text()
        self.footnote.setText(f"启用 {len(live)} 个数据集 · 像元 {pixel} · 曝光 {exposure} · "
                              f"{structure}、{control}")
        self.next_button.setEnabled(bool(live))

    # ------------------------------------------------------------ misc
    def activate(self):
        self.active = True
        self.refresh()

    def deactivate(self):
        self.active = False

    def set_quick(self, quick):
        self.header.set_quick(quick)

    def set_theme(self, _mode=None):
        self.header.set_theme()
        self.left._colour()
        self.empty_icon.setPixmap(icons.icon("folder", W.PALETTE["text_dim"], 56).pixmap(
            QSize(56, 56)))
        self.refresh()

    def shutdown(self):
        self.pool.clear()
        self.pool.waitForDone(3000)

"""The window shell: navigation rail, page stack and the run console.

Navigation is one level deep. The tkinter panel nested a notebook inside a
notebook inside a sidebar -- thirteen surfaces reached through six layers of
chrome, one of which was a notebook holding a single tab. Here the rail is the
only navigation, and a page is a page.
"""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QButtonGroup, QFrame, QMenu, QPlainTextEdit, QProgressBar,
    QPushButton, QSizePolicy, QSplitter, QStackedWidget, QVBoxLayout, QWidget,
)

from .widgets import Chip, S, button, column, hline, label, row


# ---------------------------------------------------------------------- rail
class Rail(QFrame):
    """Single-level navigation. Items are grouped by workflow stage."""

    navigated = Signal(int)
    workbench_requested = Signal()
    experiment_requested = Signal()
    results_requested = Signal()

    def __init__(self, brand="SAFI", version="", parent=None):
        super().__init__(parent)
        self.setObjectName("Rail")
        self.setFixedWidth(196)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(S["md"], S["xl"], S["md"], S["lg"])
        layout.setSpacing(S["xs"])

        # the old sidebar pinned itself to 190 px and let a 28 pt brand plus
        # 22 px of padding overflow it, clipping "SINGLE MOLECULE ANALYSIS"
        # down to "SINGLE MOLECULE ANALY"
        head = QVBoxLayout()
        head.setSpacing(1)
        head.setContentsMargins(S["xs"], 0, 0, 0)
        head.addWidget(label(brand, "RailBrand"))
        sub = label("单分子成像分析", "RailBrandSub")
        sub.setWordWrap(True)
        head.addWidget(sub)
        layout.addLayout(head)
        layout.addSpacing(S["lg"])
        # the redone screens (D-065 / D-066): the data import home page and
        # the image analysis workbench
        self.experiment_button = QPushButton("数据导入首页")
        self.experiment_button.setObjectName("RailWorkbench")
        self.experiment_button.setCursor(Qt.PointingHandCursor)
        self.experiment_button.setToolTip("实验目录、标定与数据集一览（新界面）；这里的「数据」页仍是完整表格")
        self.experiment_button.clicked.connect(self.experiment_requested.emit)
        layout.addWidget(self.experiment_button)
        layout.addSpacing(S["xs"])
        self.workbench_button = QPushButton("图像分析工作台")
        self.workbench_button.setObjectName("RailWorkbench")
        self.workbench_button.setCursor(Qt.PointingHandCursor)
        self.workbench_button.setToolTip(
            "检测结果、筛选参数、图层和统计在同一块画布上（Ctrl+0）；"
            "这里各页仍是全部参数")
        self.workbench_button.clicked.connect(self.workbench_requested.emit)
        layout.addWidget(self.workbench_button)
        layout.addSpacing(S["xs"])
        self.results_button = QPushButton("颗粒动力学结果")
        self.results_button.setObjectName("RailWorkbench")
        self.results_button.setCursor(Qt.PointingHandCursor)
        self.results_button.setToolTip(
            "每个颗粒在各数据集的 burst 与速率、浓度拟合与相关分析的图、导出（新界面）；"
            "这里的「动力学与统计」页仍是全部参数")
        self.results_button.clicked.connect(self.results_requested.emit)
        layout.addWidget(self.results_button)
        layout.addSpacing(S["md"])

        self.group = QButtonGroup(self)
        self.group.setExclusive(True)
        self.items = []

        # nav items live in their own layout, so adding one never has to
        # reason about where the footer starts
        self.nav = QVBoxLayout()
        self.nav.setSpacing(S["xs"])
        layout.addLayout(self.nav)

        layout.addStretch(1)
        layout.addWidget(hline())
        layout.addSpacing(S["sm"])
        self.foot = row()
        layout.addLayout(self.foot)
        layout.addSpacing(S["xs"])
        self.version_label = label(version, "RailFoot")
        layout.addWidget(self.version_label)

    def add_group(self, title):
        if self.items:
            self.nav.addSpacing(S["md"])
        caption = label(title, "RailGroup")
        caption.setContentsMargins(S["sm"], 0, 0, S["xs"])
        self.nav.addWidget(caption)

    def add_item(self, text, tip=""):
        index = len(self.items)
        btn = QPushButton(text)
        btn.setObjectName("RailItem")
        btn.setCheckable(True)
        btn.setCursor(Qt.PointingHandCursor)
        if tip:
            btn.setToolTip(tip)
        btn.clicked.connect(lambda: self.navigated.emit(index))
        self.group.addButton(btn, index)
        self.items.append(btn)
        self.nav.addWidget(btn)
        return btn

    def select(self, index):
        if 0 <= index < len(self.items):
            self.items[index].setChecked(True)


# ------------------------------------------------------------------- console
class RunConsole(QWidget):
    """Collapsible run console: a always-visible status bar plus a log drawer.

    The tkinter panel gave a quarter of the window to a black log box that was
    empty until something ran, and put eight equal-weight buttons in a row
    beside it -- one of which was squeezed down to a single character. Here the
    log is a drawer, and the bar carries one primary action.
    """

    run_requested = Signal()
    stop_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)

        self.log = QPlainTextEdit()
        self.log.setObjectName("Console")
        self.log.setReadOnly(True)
        self.log.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.log.setMaximumBlockCount(6000)
        self.log.setVisible(False)

        self.status_chip = Chip("就绪", "")
        self.step_label = label("", "StatusText")
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setFixedWidth(180)
        self.progress.setVisible(False)

        self.metrics = {}
        metric_strip = row(spacing=S["lg"])
        for key, caption in (("amount", "进度"), ("elapsed", "已用"),
                             ("eta", "预计完成")):
            block = column(spacing=0)
            block.addWidget(label(caption, "MetricKey"))
            value = label("—", "MetricVal")
            block.addWidget(value)
            self.metrics[key] = value
            holder = QWidget()
            holder.setLayout(block)
            holder.setVisible(False)
            self.metrics[key + "_box"] = holder
            metric_strip.addWidget(holder)

        # what a run would analyse, beside the button that starts it (D-063)
        self.scope_label = label("", "FieldHint")
        self.scope_label.setVisible(False)

        self.log_toggle = button("▸  日志", "IconBtn")
        self.log_toggle.setCheckable(True)
        self.log_toggle.toggled.connect(self._toggle_log)

        self.more = button("⋯", "IconBtn", tip="更多操作")
        self.menu = QMenu(self)
        self.more.clicked.connect(
            lambda: self.menu.exec(self.more.mapToGlobal(
                self.more.rect().bottomLeft())))

        self.stop_btn = button("■  中断", "Danger", self.stop_requested.emit)
        self.stop_btn.setEnabled(False)
        self.run_btn = button("▶  运行选中步骤", "Primary", self.run_requested.emit)

        bar = QFrame()
        bar.setObjectName("ConsoleBar")
        bar_layout = row(margins=(S["xl"], S["sm"], S["xl"], S["sm"]),
                         spacing=S["md"])
        bar_layout.addWidget(self.status_chip)
        bar_layout.addWidget(self.step_label)
        bar_layout.addWidget(self.progress)
        bar_layout.addLayout(metric_strip)
        bar_layout.addStretch(1)
        bar_layout.addWidget(self.scope_label)
        bar_layout.addWidget(self.log_toggle)
        bar_layout.addWidget(self.more)
        bar_layout.addWidget(self.stop_btn)
        bar_layout.addWidget(self.run_btn)
        bar.setLayout(bar_layout)
        self.bar = bar

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        outer.addWidget(bar)
        holder = QWidget()
        holder_layout = QVBoxLayout(holder)
        holder_layout.setContentsMargins(S["xl"], S["sm"], S["xl"], S["md"])
        holder_layout.addWidget(self.log)
        self.log_holder = holder
        holder.setVisible(False)
        outer.addWidget(holder, 1)

        self.log.setMinimumHeight(180)
        self.set_running(False)

    # -------------------------------------------------------------- log pane
    def _toggle_log(self, shown):
        self.log_toggle.setText(("▾  日志" if shown else "▸  日志"))
        self.log.setVisible(shown)
        self.log_holder.setVisible(shown)
        if shown:
            self.log.verticalScrollBar().setValue(
                self.log.verticalScrollBar().maximum())

    def show_log(self):
        if not self.log_toggle.isChecked():
            self.log_toggle.setChecked(True)

    def append(self, text):
        bar = self.log.verticalScrollBar()
        at_end = bar.value() >= bar.maximum() - 4
        self.log.appendPlainText(text)
        if at_end:
            bar.setValue(bar.maximum())

    def clear(self):
        self.log.clear()

    # ---------------------------------------------------------------- status
    def set_status(self, text, tone=""):
        self.status_chip.setText(text)
        self.status_chip.set_tone(tone)

    def set_step(self, text):
        self.step_label.setText(text)

    def set_scope(self, text, tone="dim", tip=""):
        self.scope_label.setText(text)
        self.scope_label.setToolTip(tip)
        self.scope_label.setObjectName(
            {"warn": "NoteWarn", "err": "NoteErr"}.get(tone, "FieldHint"))
        self.scope_label.style().unpolish(self.scope_label)
        self.scope_label.style().polish(self.scope_label)
        self.scope_label.setVisible(bool(text) and not self.stop_btn.isEnabled())

    def set_running(self, running):
        self.stop_btn.setEnabled(running)
        # the run's own scope went to the log; the bar needs the room
        self.scope_label.setVisible(not running and bool(self.scope_label.text()))
        self.run_btn.setEnabled(not running)
        self.progress.setVisible(running)
        for key in ("amount", "elapsed", "eta"):
            self.metrics[key + "_box"].setVisible(running)
        if not running:
            self.progress.setValue(0)
            for key in ("amount", "elapsed", "eta"):
                self.metrics[key].setText("—")

    def set_progress(self, percent):
        if percent is None:
            self.progress.setRange(0, 0)
        else:
            self.progress.setRange(0, 100)
            self.progress.setValue(max(0, min(100, int(percent))))

    def set_metric(self, key, text):
        if key in self.metrics:
            self.metrics[key].setText(text)


# --------------------------------------------------------------------- shell
class Shell(QWidget):
    """Two views over one run console: the pages (rail on the left, page
    stack on the right) and, since D-065, the image analysis workbench. The
    console sits below both, so 运行 and 中断 are always on screen."""

    def __init__(self, version="", parent=None):
        super().__init__(parent)
        self.setObjectName("Root")

        self.rail = Rail(version=version)
        self.stack = QStackedWidget()
        self.stack.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.console = RunConsole()

        self.classic = QWidget()
        pages = row(self.rail, self.stack, spacing=0)
        pages.setStretch(1, 1)
        self.classic.setLayout(pages)
        self.views = QStackedWidget()
        self.views.addWidget(self.classic)

        right = QSplitter(Qt.Vertical)
        right.setChildrenCollapsible(False)
        right.setHandleWidth(1)
        right.addWidget(self.views)
        right.addWidget(self.console)
        right.setStretchFactor(0, 1)
        right.setStretchFactor(1, 0)
        self.splitter = right

        layout = row(right, spacing=0)
        layout.setStretch(0, 1)
        self.setLayout(layout)

        self.rail.navigated.connect(self.go)
        self._pages = []

    def add_page(self, page, group=""):
        if group:
            self.rail.add_group(group)
        index = self.stack.count()
        self.stack.addWidget(page)
        item = self.rail.add_item(page.title_text)
        self._pages.append(page)
        if index == 0:
            item.setChecked(True)
        shortcut = QShortcut(QKeySequence(f"Ctrl+{index + 1}"), self)
        shortcut.activated.connect(lambda i=index: self.go(i))
        return index

    def go(self, index):
        self.views.setCurrentWidget(self.classic)
        self.stack.setCurrentIndex(index)
        self.rail.select(index)

    # ------------------------------------------------------ views (D-065)
    def add_view(self, widget):
        self.views.addWidget(widget)

    def show_view(self, widget):
        self.views.setCurrentWidget(widget)

    def current_view(self):
        return self.views.currentWidget()

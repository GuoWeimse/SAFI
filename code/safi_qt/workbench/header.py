"""The header the three workspaces share (D-065 / D-066, review 4.1).

    ● SAFI   实验  分析  结果     project  path …        快速分析 | 专业分析  ⋯

The workspace a page belongs to stays checked; a click on another one asks
the window to go there (``workspace_requested``). 快速分析 / 专业分析 is the
panel's basic mode, one switch for every page.
"""
from __future__ import annotations

import os

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QButtonGroup, QFrame, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QToolButton,
)

from .. import widgets as W

WORKSPACES = (
    ("实验", "导入数据、检查图像、标定、设置样品与对照"),
    ("分析", "检测、漂移、筛选、ROI、颗粒与参数调整（图像分析工作台）"),
    ("结果", "颗粒动力学、颗粒浏览、浓度拟合、相关分析、质量检查、导出（颗粒动力学结果页）"),
)


class ElidedLabel(QLabel):
    """A one-line label that shortens itself with … to the room it gets."""

    def __init__(self, text="", role="", parent=None):
        super().__init__(parent)
        self.setObjectName(role)
        self.full = text
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.setMinimumWidth(0)
        self.setText(text)

    def setText(self, text):
        self.full = text
        self.setToolTip(text)
        self._elide()

    def _elide(self):
        shown = self.fontMetrics().elidedText(self.full, Qt.ElideRight, max(0, self.width()))
        super().setText(shown)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._elide()


class WorkspaceHeader(QFrame):
    workspace_requested = Signal(str)
    mode_changed = Signal(bool)            # True: 快速分析

    def __init__(self, current, menu=None, parent=None):
        super().__init__(parent)
        self.setObjectName("WbHeader")
        self.setFixedHeight(52)
        self.current = current
        self.menu = menu
        row = QHBoxLayout(self)
        self.row = row
        row.setContentsMargins(16, 0, 12, 0)
        row.setSpacing(16)
        self.brand = QLabel()
        self.brand.setObjectName("WbBrand")
        row.addWidget(self.brand)
        nav = QHBoxLayout()
        nav.setSpacing(2)
        self.nav_group = QButtonGroup(self)
        self.nav_buttons = {}
        for name, tip in WORKSPACES:
            button = QPushButton(name)
            button.setObjectName("WbNav")
            button.setCheckable(True)
            button.setFixedHeight(50)
            button.setCursor(Qt.PointingHandCursor)
            button.setToolTip(tip + ("（本页）" if name == current else ""))
            self.nav_group.addButton(button)
            self.nav_buttons[name] = button
            nav.addWidget(button)
            button.clicked.connect(lambda _c=False, n=name: self._clicked(n))
        self.nav_buttons[current].setChecked(True)
        row.addLayout(nav)
        self.project = W.label("", "WbProject")
        self.path = ElidedLabel("", "WbPath")
        row.addWidget(self.project)
        row.addWidget(self.path, 1)
        box = QFrame()
        box.setObjectName("WbModeBox")
        box.setFixedHeight(34)
        modes = QHBoxLayout(box)
        modes.setContentsMargins(3, 3, 3, 3)
        modes.setSpacing(2)
        self.mode_group = QButtonGroup(self)
        self.quick_button = QPushButton("快速分析")
        self.pro_button = QPushButton("专业分析")
        for button, quick in ((self.quick_button, True), (self.pro_button, False)):
            button.setObjectName("WbMode")
            button.setCheckable(True)
            button.setCursor(Qt.PointingHandCursor)
            self.mode_group.addButton(button)
            modes.addWidget(button)
            button.clicked.connect(lambda _c=False, q=quick: self.mode_changed.emit(q))
        self.quick_button.setToolTip("只显示标准分析用到的参数；与原来的「基础模式」是同一个开关")
        self.pro_button.setToolTip("显示全部参数和工具")
        self.pro_button.setChecked(True)
        self.mode_box = box
        row.addWidget(box)
        self.settings_button = QToolButton()
        self.settings_button.setObjectName("WbTool")
        self.settings_button.setText("⋯")
        self.settings_button.setToolTip("更多操作（保存参数、主题、说明…）")
        self.settings_button.setAccessibleName("更多操作")
        if menu is not None:
            self.settings_button.clicked.connect(
                lambda: menu.exec(self.settings_button.mapToGlobal(
                    self.settings_button.rect().bottomLeft())))
        row.addWidget(self.settings_button)
        self.set_theme()

    def _clicked(self, name):
        self.nav_buttons[self.current].setChecked(True)
        if name != self.current:
            self.workspace_requested.emit(name)

    def add_control(self, widget):
        """A page's own switch, left of 快速分析 / 专业分析 (the results page's
        正式结果 / 参数探索, D-067)."""
        self.row.insertWidget(self.row.indexOf(self.mode_box), widget)

    def set_project(self, src):
        src = (src or "").strip()
        self.project.setText(os.path.basename(os.path.normpath(src)) if src else "未选择实验")
        self.path.setText(src)

    def set_quick(self, quick):
        self.quick_button.setChecked(bool(quick))
        self.pro_button.setChecked(not quick)

    def set_theme(self):
        self.brand.setText(f"<span style='color:{W.PALETTE['select']}'>●</span> SAFI")

"""快速上手: what to do, in order, for someone opening SAFI for the first time.

The operator asked (2026-12-19) for a guide and walkthrough "so that a user
who opens the software knows what to do" (D-073). It opens by itself the
first time the panel starts, and again from the 实验 home page
(「快速上手」), the ⋯ menu (F1) or the empty page before an experiment is
open. Each step says where it is done and has a button that goes there; the
window stays open beside the panel while the operator follows it. The full
usage report opens from the bottom of the window.

The same steps are in the short user guide that ships next to SAFI.exe
(verification/v4_0/SAFI_V4.0_使用说明.md); test_guide keeps the two in step.
"""
from __future__ import annotations

import os
import sys

from PySide6.QtCore import QSettings, Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QCheckBox, QDialog, QFrame, QGridLayout, QHBoxLayout, QLabel, QScrollArea,
    QVBoxLayout, QWidget,
)

from ..widgets import button, label

#: QSettings key: the operator ticked 「启动时不再显示」
SEEN_KEY = "guide_seen"

#: (where, title, what to do, button text). ``where`` is a page of the main
#: window: experiment / workbench / results (the three workspaces) or a key of
#: MainWindow.page_index (data, detect, run).
STEPS = (
    ("experiment", "打开实验目录",
     "在「实验」首页点「打开实验目录…」，选放着各影片文件夹的那一层（例如 2026-12-18）。"
     "SAFI 找出每个影片文件夹，读出尺寸、帧数、曝光和像元；实验目录里直接放的光学图"
     "（om.tif、mask.tif…）当作下面影片的 mask，不算数据集。",
     "去「实验」首页"),
    ("experiment", "核对数据集",
     "每部影片一张卡片。荧光分子、浓度和激光由文件夹名读出（如 RZ100-405、CY5-100-637；"
     "带 pbs 的是只有溶液的对照，荧光分子为「无」），认错了就双击卡片改。"
     "用「启用所选 / 停用所选」挑这次要跑的，上方选「单浓度 / 多浓度同视野」和「有对照 / 无对照」。",
     "去「实验」首页"),
    ("data", "核对光学参考图（mask）",
     "1c 的图 2 把事件叠在 mask 上。标黄「需核对」的是从几张里按名字挑的，看一眼对不对，"
     "不对就在「数据」页另选；运行 1c 前还会列出每个数据集用哪张，请你确认。",
     "去「数据」页"),
    ("detect", "设检测阈值 k",
     "在「检测」页填 k：越小检出越多，假阳性也越多。点「预览检测结果…」在一部影片上看效果。"
     "改了 k 要从 1a 重跑。",
     "去「检测」页"),
    ("run", "运行事件提取 1a → 1b → 1c",
     "在「运行」页选预设「事件提取：1a → 1b → 1c」，点底栏「▶ 运行选中步骤」。"
     "进度、日志和剩余时间在底栏；跑完先看 1c 的图 1、图 2。",
     "去「运行」页"),
    ("workbench", "调筛选并复查",
     "在「分析」工作台选数据集，看哪些事件被保留；右侧调筛选条件，点「应用筛选」，"
     "再跑预设「只重新筛选：1c」。",
     "去「分析」工作台"),
    ("results", "颗粒动力学与结果",
     "跑预设「颗粒动力学与统计：3 → 4 → 5a/5b/5c」（多浓度同视野才有 5a 浓度拟合）。"
     "在「结果」页看速率、驻留时间和各图；文件在输出目录（默认就是实验目录）。",
     "去「结果」页"),
)

#: the full usage report, as a PDF first (operator 2026-12-19, D-075: a
#: Markdown file opens as plain text on a colleague's computer), the
#: Markdown it is printed from when there is no PDF
REPORT_NAMES = ("软件使用报告.pdf", "软件使用报告.md")


def report_path():
    """The full usage report: beside SAFI.exe in the Windows package, at the
    project root when run from source; None when neither is there."""
    here = os.path.dirname(os.path.abspath(__file__))
    folders = [os.path.dirname(os.path.dirname(os.path.dirname(here)))]
    if getattr(sys, "frozen", False):
        folders.insert(0, os.path.dirname(sys.executable))
    return next((path for name in REPORT_NAMES for folder in folders
                 for path in [os.path.join(folder, name)] if os.path.isfile(path)), None)


def seen(settings=None):
    settings = settings if settings is not None else QSettings("SAFI", "panel")
    return str(settings.value(SEEN_KEY, "")).lower() in ("true", "1")


class GuideDialog(QDialog):
    """The steps, each with a button to the page where it is done."""

    go = Signal(str)                   # STEPS' ``where``

    def __init__(self, parent=None, settings=None):
        super().__init__(parent)
        self.settings = settings if settings is not None else QSettings("SAFI", "panel")
        self.setWindowTitle("快速上手 · SAFI 怎么用")
        self.setModal(False)
        screen = (parent.screen() if parent is not None else None)
        tall = screen.availableGeometry().height() - 80 if screen is not None else 860
        self.resize(680, max(520, min(860, tall)))
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 16)
        layout.setSpacing(12)
        layout.addWidget(label("按顺序做这几步", "ExTitle"))
        layout.addWidget(label(
            "每一步右边的按钮直接带你过去；这个窗口可以一直开着。以后从「实验」首页的"
            "「快速上手」或右下角「⋯」菜单（F1）再打开。", "ExSub", wrap=True))

        body = QWidget()
        grid = QGridLayout(body)
        grid.setContentsMargins(0, 4, 0, 4)
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(14)
        grid.setColumnStretch(1, 1)
        self.buttons = []
        for n, (where, title, text, go_text) in enumerate(STEPS, 1):
            badge = QLabel(str(n))
            badge.setObjectName("ExBadgeAccent")
            badge.setAlignment(Qt.AlignCenter)
            badge.setFixedSize(26, 26)
            words = QVBoxLayout()
            words.setSpacing(3)
            words.addWidget(label(title, "SectionTitle"))
            words.addWidget(label(text, "ExSub", wrap=True))
            go = button(go_text, on_click=lambda _=False, w=where: self.go.emit(w))
            self.buttons.append(go)
            grid.addWidget(badge, n - 1, 0, Qt.AlignTop)
            grid.addLayout(words, n - 1, 1)
            grid.addWidget(go, n - 1, 2, Qt.AlignTop)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setWidget(body)
        layout.addWidget(scroll, 1)

        layout.addWidget(label(
            "要点：改了 k 要从 1a 重跑；1a–1c 的结果写在各影片自己的文件夹里，3 配准以后的在输出目录；"
            "像元、曝光按每部影片自己的记录。", "NoteOk", wrap=True))
        self.never = QCheckBox("启动时不再显示")
        self.never.setChecked(True)
        self.report = button("打开完整说明（软件使用报告 PDF）", on_click=self.open_report)
        self.report.setEnabled(report_path() is not None)
        close = button("关闭", "Primary", self.close)
        foot = QHBoxLayout()
        foot.addWidget(self.never)
        foot.addStretch(1)
        foot.addWidget(self.report)
        foot.addWidget(close)
        layout.addLayout(foot)

    def open_report(self):
        path = report_path()
        if path:
            QDesktopServices.openUrl(QUrl.fromLocalFile(path))

    def done(self, result):
        self._remember()
        super().done(result)

    def closeEvent(self, event):
        self._remember()
        super().closeEvent(event)

    def _remember(self):
        self.settings.setValue(SEEN_KEY, "true" if self.never.isChecked() else "false")

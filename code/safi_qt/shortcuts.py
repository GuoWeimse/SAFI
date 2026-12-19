"""Keyboard shortcuts shared by the preview and editing windows (D-063,
review 5.6), and the list 「⋯ → 快捷键」 shows.

A shortcut is bound to its window and the widgets in it. A text field that
has the focus keeps its own keys (arrows, Delete, Ctrl+Z, letters) -- Qt
gives an editor first claim on them -- so typing never triggers one.
"""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence, QShortcut

#: (keys, what, where) -- what the help lists, in this order
HELP = (
    ("Ctrl+1 … Ctrl+8", "切换左侧各页", "主窗口"),
    ("Ctrl+0", "打开图像分析工作台", "主窗口"),
    ("滚轮 / 拖动 / F", "缩放 / 移动 / 适应窗口", "图像分析工作台"),
    ("Ctrl+Enter", "重新计算", "图像分析工作台"),
    ("Ctrl+A / Ctrl+点击 / Shift+点击", "全选 / 加选 / 连选数据集", "数据导入首页的卡片、数据页的表格"),
    ("Ctrl+S / Ctrl+Shift+S / Ctrl+O", "保存参数 / 另存为 / 载入", "主窗口"),
    ("空格", "播放 / 暂停", "检测预览"),
    ("← / →", "前一帧 / 后一帧", "检测预览、图窗"),
    ("Shift+← / Shift+→", "后退 / 前进 10 帧", "检测预览"),
    ("Ctrl+Enter", "立即刷新 / 计算", "1c 筛选预览、参数对比"),
    ("F", "图回到完整视野", "1c 筛选预览、ROI 编辑"),
    ("滚轮", "缩放（ROI 编辑、可缩放的图）", "ROI 编辑、1c 筛选预览"),
    ("Delete / Backspace", "删除选中的 ROI", "ROI 编辑"),
    ("Ctrl+Z / Ctrl+Y（Ctrl+Shift+Z）", "撤销 / 恢复", "ROI 编辑"),
    ("Esc", "关闭窗口（停靠在主窗口里的预览不响应，防止误关）", "各窗口"),
)


def add(widget, keys, slot):
    """``slot`` on ``keys`` while ``widget`` or a child of it has the focus."""
    shortcut = QShortcut(QKeySequence(keys), widget)
    shortcut.setContext(Qt.WidgetWithChildrenShortcut)
    shortcut.activated.connect(slot)
    return shortcut


def help_text():
    width = max(len(keys) for keys, _what, _where in HELP)
    return "\n".join(f"{keys.ljust(width)}　{what}（{where}）" for keys, what, where in HELP)

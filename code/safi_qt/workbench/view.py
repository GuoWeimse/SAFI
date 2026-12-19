"""The image analysis workbench (D-065), as confirmed in the design of 2026-12-18.

    ┌ SAFI   实验  分析  结果      project · path        快速分析 | 专业分析  ⚙ ┐
    │ 数据集      │ 原始图像 定位结果 密度图 重建图      tools │ 事件筛选（1c）   │
    │ ● Rz 100 nM │                                         │ 通过率 68.2 %    │
    │ 分析流程    │        the shared dark canvas           │ σ / err / int    │
    │ ✓ 检测定位  │   (layers, inspect card, scale bar)     │ ▸ 高级筛选 …     │
    │ ● 事件筛选  ├─────────────────────────────────────────┤                  │
    │             │ 检出 · 通过筛选 · 保留事件 · 定位误差   │ 恢复默认 应用筛选│
    └─────────────┴─────────────────────────────────────────┴──────────────────┘

What it shows is one 1c pass computed by the preview worker (step3_preview,
``view`` / ``frame`` / ``pick``): the same code 1c runs, on the 1a product of
the dataset and threshold chosen here, with the values in the right column.
Those values are a draft: they follow the panel until edited here, and reach
the panel -- and so the next run -- only with 「应用筛选」. Nothing is
written to disk.

Terms are the new names with the old ones in brackets (confirmed
2026-12-18): 保留事件（flt_new）, 检测定位（1a）, 事件合并距离（Delta）.
"""
from __future__ import annotations

import base64
import copy
import json
import time

import numpy as np
from PySide6.QtCore import QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPixmap
from PySide6.QtWidgets import (
    QButtonGroup, QCheckBox, QComboBox, QDialog, QFileDialog, QFrame,
    QGridLayout, QHBoxLayout, QLabel, QMenu, QMessageBox, QProgressBar,
    QPushButton, QScrollArea, QSizePolicy, QSlider, QToolButton, QToolTip,
    QVBoxLayout, QWidget,
)

from .. import model as M
from .. import widgets as W
from ..binding import Var, bind_check, bind_text
from ..context import AnalysisConfig, ExperimentContext, configured_k
from ..dialogs.filter_preview import KEYS, SWEEP_KEYS, coerce
from ..preview_worker import PreviewWorker
from . import icons
from .header import ElidedLabel
from .canvas import (
    ImageCanvas, Layer, PointsItem, pixmap_from_array, pixmap_from_png,
    pixmap_item, roi_items,
)
from .panels import HANDLE, SidePanels
from .rangeparam import RangeParam

import safi_config as scfg  # noqa: E402  (model put code/ on sys.path)

# ------------------------------------------------------------------ wording
#: the analysis flow in the left column: script, name (old name), the page
#: that still holds its parameters (None: this workbench)
FLOW = (("step3a_detect.py", "检测定位（1a）", "detect"),
        ("step3b_drift.py", "漂移校正（1b）", "drift"),
        ("step3c_filter.py", "事件筛选（1c）", None),
        ("step5_paired.py", "颗粒配准（3）", "particles"),
        ("step4_kinetics.py", "颗粒动力学（4）", "analysis"))
TABS = (("raw", "原始图像"), ("loc", "定位结果"), ("density", "密度图"), ("recon", "重建图"))
#: the three range controls: flag, lower, upper, name, unit, tip, distribution,
#: logarithmic, top may be "inf"
RANGES = (
    ("use_sigma", "sigma_min", "sigma_max", "斑点宽度 σ（sigma）", "nm",
     "高斯拟合的宽度；σx、σy 都要在区间内。分布按 σx 画（与质量摘要相同）。"
     "sgm_flt 非空时下限取它的行", "sigma", False, False),
    ("use_err", "err_min", "err_max", "定位误差（err）", "nm",
     "Thompson 公式算的定位精度；x、y 都要在区间内。下限 25 nm 是故意的", "err", False, False),
    ("use_int", "int_min", "int_max", "荧光强度（int）", "counts",
     "积分强度；上限拖到最右端或填 inf 表示不限。对数轴", "intensity", True, True),
)
#: the other conditions, folded under 「高级筛选」: flag, name, keys, tip
ADVANCED = (
    ("use_ellip", "椭率上限（ellip）", ("ellip_max",), "0 是完美圆斑"),
    ("use_ring", "邻域比值下限（ring）", ("ring_min",), "噪声尖峰约 0.05，真实 PSF 约 0.55"),
    ("use_r2", "拟合优度下限（r2）", ("r2_min",), "PSF 太窄时这条没有区分力"),
    ("use_sgmxy", "σx·σy 乘积 下 / 上（sgmxy）", ("sgmxy_min", "sgmxy_max"),
     "FIL 第 9 列，原版开着但边界是 0~inf"),
    ("use_sm", "单分子宽度上限（SM_flt）", ("sm_flt",),
     "勾选时叠加在 σ 窗口之上；不勾也决定保留事件（flt_new）去掉偏暗的弥散 burst"),
    ("use_sgm_or_int", "σ 或强度并集（sgm_or_int）", ("sgmint_sgm", "sgmint_int"),
     "FIL 第 10 列；开启后 σ、强度两条的勾选不起作用，两个窗口改由并集使用"),
    ("use_frame_n", "帧号区间（FIL_N）", ("frame_n_min", "frame_n_max"),
     "只保留帧号在区间内的事件"),
)
#: safi_detect.FILTER_BITS, as the workbench names them
CRITERION = {
    "sigma": "斑点宽度 σ（sigma）", "intensity": "荧光强度（int）", "err": "定位误差（err）",
    "sgmxy": "σx·σy 乘积（sgmxy）", "ellipticity": "椭率（ellip）",
    "sm": "单分子宽度上限（SM_flt）", "r2": "拟合优度（r2）", "ring_ratio": "邻域比值（ring）",
    "sgm_or_int": "σ 或强度并集（sgm_or_int）", "frame_n": "帧号区间（FIL_N）",
    "near_sample": "样品外（near_sample）",
}
#: value keys, as the stale bar and the apply note name them
KEY_NAMES = {
    "use_sigma": "斑点宽度 σ（sigma）开关", "sigma_min": "斑点宽度 σ（sigma）下限",
    "sigma_max": "斑点宽度 σ（sigma）上限", "use_err": "定位误差（err）开关",
    "err_min": "定位误差（err）下限", "err_max": "定位误差（err）上限",
    "use_int": "荧光强度（int）开关", "int_min": "荧光强度（int）下限",
    "int_max": "荧光强度（int）上限", "delta_nm": "事件合并距离（Delta）",
    "sm_flt": "单分子宽度上限（SM_flt）", "sgm_flt": "多组宽度下限（sgm_flt）",
}
for _flag, _name, _keys, _tip in ADVANCED:
    KEY_NAMES.setdefault(_flag, _name + "开关")
    for _key in _keys:
        KEY_NAMES.setdefault(_key, _name)

#: (key, name, colour, opacity, z) of every layer
LAYERS = (
    ("raw", "原始荧光图像", "#cfd6df", 1.0, 0),
    ("ref", "光学参考图（mask）", "#8a94a6", 0.4, 1),
    ("recon", "重建图（保留事件）", "#ff9d3d", 1.0, 2),
    ("density", "活性密度图", "#ff9d3d", 0.6, 3),
    ("rejected", "被排除事件", "#ff6b6b", 0.5, 4),
    ("passed", "过筛但未计入保留事件", "#7aa2ff", 0.8, 5),
    ("flt_new", "保留事件（flt_new）", "#4ade80", 1.0, 6),
    ("frame_rejected", "本帧被排除的定位", "#ff6b6b", 1.0, 7),
    ("frame_kept", "本帧保留的定位", "#4ade80", 1.0, 8),
    ("roi", "分析区域（ROI）", "#ff9d3d", 1.0, 9),
)
#: which layers each picture lists, and which of them are on at first
TAB_LAYERS = {
    "raw": (("raw", True), ("frame_kept", True), ("frame_rejected", True), ("roi", True)),
    "loc": (("ref", True), ("flt_new", True), ("passed", False), ("rejected", False),
            ("density", False), ("roi", True)),
    "density": (("ref", True), ("density", True), ("flt_new", False), ("roi", True)),
    "recon": (("recon", True), ("roi", True)),
}
DEBOUNCE_MS = 400
WATCH_MS = 1000
PLAY_MS = 120
#: below this centre width the secondary tools fold into 「更多」
COMPACT_TOOLS = 760
#: from this centre width the stats strip also shows the per-condition bars
WIDE_STATS = 980


def _repolish(widget):
    widget.style().unpolish(widget)
    widget.style().polish(widget)


def decode_points(text):
    return np.frombuffer(base64.b64decode(text or ""), "<f4").reshape(-1, 3)


def hot(level):
    """matplotlib's 'hot' for 0..1, without importing matplotlib here."""
    level = np.clip(level, 0.0, 1.0)
    rgb = np.stack([np.clip(3 * level, 0, 1), np.clip(3 * level - 1, 0, 1),
                    np.clip(3 * level - 2, 0, 1)], axis=-1)
    return (rgb * 255).round().astype(np.uint8)


def reconstruction(xy, shape):
    """A display-only super-resolution picture of ``xy`` (scene units):
    events per render pixel, lightly blurred, 'hot' with a square-root
    scale. Returns (RGBA array, render pixels per camera pixel)."""
    from scipy import ndimage
    h, w = shape
    up = max(1, min(8, int(2048 // max(h, w, 1))))
    counts, _e1, _e2 = np.histogram2d(xy[:, 1] * up, xy[:, 0] * up, bins=[h * up, w * up],
                                      range=[[0, h * up], [0, w * up]])
    blurred = ndimage.gaussian_filter(counts, 0.6 * up / 2 + 0.4)
    positive = blurred[blurred > 0]
    top = float(np.percentile(positive, 99.8)) if len(positive) else 1.0
    level = np.sqrt(np.clip(blurred / (top or 1.0), 0, 1))
    rgba = np.zeros((h * up, w * up, 4), np.uint8)
    rgba[..., :3] = hot(level)
    rgba[..., 3] = 255
    return rgba, up


# ------------------------------------------------------------------ pieces
class ItemButton(QPushButton):
    """A left-column row: icon, name, tag; the name and tag hide when the
    column is collapsed."""

    def __init__(self, name, tag="", parent=None):
        super().__init__(parent)
        self.setObjectName("WbItem")
        self.setCheckable(True)
        self.setCursor(Qt.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.icon_label = QLabel()
        self.icon_label.setFixedSize(22, 22)
        self.icon_label.setAlignment(Qt.AlignCenter)
        self.name_label = QLabel(name)
        self.tag_label = QLabel(tag)
        self.tag_label.setObjectName("FieldHint")
        row = QHBoxLayout(self)
        row.setContentsMargins(10, 0, 8, 0)
        row.setSpacing(10)
        row.addWidget(self.icon_label)
        row.addWidget(self.name_label, 1)
        row.addWidget(self.tag_label)
        for label in (self.icon_label, self.name_label, self.tag_label):
            label.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.setMinimumHeight(36)
        self.setToolTip(name + (f" · {tag}" if tag else ""))

    def set_icon(self, qicon, size=22):
        self.icon_label.setPixmap(qicon.pixmap(QSize(size, size)))

    def set_collapsed(self, on):
        self.name_label.setVisible(not on)
        self.tag_label.setVisible(not on and bool(self.tag_label.text()))


class LeftColumn(QFrame):
    dataset_chosen = Signal(str)
    step_chosen = Signal(str)          # the page key of a step kept on its page
    collapse_clicked = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("WbSideLeft")
        self.collapsed = False
        self.dataset_buttons = {}
        self.flow_buttons = {}
        self.dataset_group = QButtonGroup(self)
        self.dataset_group.setExclusive(True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 12, 8, 10)
        layout.setSpacing(4)
        self.dataset_caption = W.label("数据集", "WbCaption")
        layout.addWidget(self.dataset_caption)
        self.dataset_box = QVBoxLayout()
        self.dataset_box.setSpacing(2)
        layout.addLayout(self.dataset_box)
        self.empty = W.label("还没有启用的数据集：在「实验」里扫描并启用", "FieldHint", wrap=True)
        layout.addWidget(self.empty)
        line = QFrame()
        line.setObjectName("Divider")
        line.setFixedHeight(1)
        layout.addSpacing(8)
        layout.addWidget(line)
        layout.addSpacing(8)
        self.flow_caption = W.label("分析流程", "WbCaption")
        layout.addWidget(self.flow_caption)
        for script, name, page in FLOW:
            button = ItemButton(name)
            button.setCheckable(page is None)
            button.setChecked(page is None)
            if page is not None:
                button.setToolTip(f"{name}：参数仍在原来的页面，点击打开（之后会搬进工作台）")
                button.clicked.connect(lambda _checked=False, p=page: self.step_chosen.emit(p))
            else:
                button.setToolTip(f"{name}：当前步骤")
            self.flow_buttons[script] = button
            layout.addWidget(button)
        layout.addStretch(1)
        self.collapse_button = QPushButton()
        self.collapse_button.setObjectName("WbItem")
        self.collapse_button.setCursor(Qt.PointingHandCursor)
        self.collapse_button.clicked.connect(self.collapse_clicked.emit)
        layout.addWidget(self.collapse_button)
        self._colour_collapse()

    def _colour_collapse(self):
        ink = W.PALETTE["text_dim"]
        self.collapse_button.setIcon(icons.icon("expand" if self.collapsed else "collapse", ink))
        self.collapse_button.setText("" if self.collapsed else "收起左栏")
        self.collapse_button.setToolTip("展开左栏" if self.collapsed else "收起左栏（只留图标）")
        self.collapse_button.setAccessibleName(self.collapse_button.toolTip())

    def set_collapsed(self, on):
        self.collapsed = bool(on)
        for label in (self.dataset_caption, self.flow_caption, self.empty):
            label.setVisible(not on and (label is not self.empty or not self.dataset_buttons))
        for button in (*self.dataset_buttons.values(), *self.flow_buttons.values()):
            button.set_collapsed(on)
        self._colour_collapse()

    def set_datasets(self, rows, current):
        """``rows``: [(name, tag, role, usable)]."""
        for button in list(self.dataset_buttons.values()):
            self.dataset_group.removeButton(button)
            self.dataset_box.removeWidget(button)
            button.setParent(None)          # gone now, not at the next event loop
            button.deleteLater()
        self.dataset_buttons = {}
        for name, tag, role, usable in rows:
            button = ItemButton(name, tag)
            colour = W.PALETTE["select"] if role == "sample" else W.PALETTE["text_faint"]
            button.set_icon(icons.dot(colour if usable else W.PALETTE["border_strong"], 12), 12)
            button.setToolTip(f"{name} · {tag} · {'样品' if role == 'sample' else '对照'}"
                              + ("" if usable else " · 没有检测定位（1a）结果"))
            button.clicked.connect(lambda _checked=False, n=name: self.dataset_chosen.emit(n))
            self.dataset_group.addButton(button)
            self.dataset_box.addWidget(button)
            self.dataset_buttons[name] = button
            button.set_collapsed(self.collapsed)
        if current in self.dataset_buttons:
            self.dataset_buttons[current].setChecked(True)
        self.empty.setVisible(not rows and not self.collapsed)

    def select_dataset(self, name):
        if name in self.dataset_buttons:
            self.dataset_buttons[name].setChecked(True)

    def set_flow(self, states):
        """``states``: {script: (text, tone, tip)} from Model.step_states()."""
        p = W.PALETTE
        for number, (script, name, page) in enumerate(FLOW, 1):
            text, tone, tip = states.get(script, ("未运行", "", ""))
            button = self.flow_buttons[script]
            current = page is None
            if tone == "ok":
                qicon = icons.badge("✓", p["ok_soft"], p["ok"])
            elif tone in ("warn", "err"):
                qicon = icons.badge("!", p["warn_soft"] if tone == "warn" else p["err_soft"],
                                    p[tone])
            elif current:
                qicon = icons.badge(str(number), p["accent"], "#ffffff")
            else:
                qicon = icons.badge(str(number), p["surface"], p["text_dim"],
                                    outline=p["border_strong"])
            button.set_icon(qicon)
            where = "当前步骤" if current else "参数在原来的页面，点击打开"
            button.setToolTip(f"{name}：{text}" + (f" · {tip}" if tip else "") + f"\n{where}")


class Fold(QWidget):
    """A collapsible group in the right column."""

    def __init__(self, title, note="", parent=None):
        super().__init__(parent)
        self.title = title
        self.head = QPushButton()
        self.head.setObjectName("WbFold")
        self.head.setCursor(Qt.PointingHandCursor)
        self.head.clicked.connect(lambda: self.toggle())
        self.chevron = QLabel()
        self.chevron.setFixedSize(16, 16)
        self.title_label = QLabel()
        self.title_label.setObjectName("WbParamName")
        self.note = ElidedLabel(note, "WbFoldNote")
        self.note.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        for label in (self.chevron, self.title_label, self.note):
            label.setAttribute(Qt.WA_TransparentForMouseEvents)
        head = QHBoxLayout(self.head)
        head.setContentsMargins(2, 0, 2, 0)
        head.setSpacing(8)
        head.addWidget(self.chevron)
        head.addWidget(self.title_label)
        head.addWidget(self.note, 1)
        self.body = QWidget()
        self.body_layout = QVBoxLayout(self.body)
        self.body_layout.setContentsMargins(4, 4, 0, 10)
        self.body_layout.setSpacing(8)
        self.body.hide()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.head)
        layout.addWidget(self.body)
        self._label()

    def _label(self):
        self.title_label.setText(self.title)
        self.chevron.setPixmap(icons.icon("down" if self.body.isVisible() else "next",
                                          W.PALETTE["text_dim"], 16).pixmap(QSize(16, 16)))
        self.head.setAccessibleName(self.title + ("（已展开）" if self.body.isVisible() else ""))

    def toggle(self, on=None):
        on = (not self.body.isVisible()) if on is None else bool(on)
        self.body.setVisible(on)
        self._label()

    def add(self, widget):
        self.body_layout.addWidget(widget)
        return widget


class StatButton(QPushButton):
    def __init__(self, name, tip, parent=None):
        super().__init__(parent)
        self.setObjectName("WbStat")
        self.setCursor(Qt.PointingHandCursor)
        self.setToolTip(tip)
        self.name_label = W.label(name, "WbStatName")
        self.value_label = W.label("—", "WbStatValue")
        for label in (self.name_label, self.value_label):
            label.setAttribute(Qt.WA_TransparentForMouseEvents)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 6, 10, 6)
        layout.setSpacing(1)
        layout.addWidget(self.name_label)
        layout.addWidget(self.value_label)
        self.setMinimumHeight(56)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def set_value(self, text):
        self.value_label.setText(text)


class TallyBars(QWidget):
    """The conditions that drop the most events on their own."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.rows = []
        self.setMinimumWidth(240)
        self.setFixedHeight(60)

    def set_rows(self, tally):
        rows = sorted(((CRITERION.get(n, n), sole) for n, _rej, sole in tally or []),
                      key=lambda r: -r[1])
        self.rows = [r for r in rows if r[1] > 0][:3]
        self.setToolTip("各条件独自排除的事件数（只被这一条排除）：\n" + "\n".join(
            f"{name}：{count:,}" for name, count in rows) if rows else "")
        self.update()

    def paintEvent(self, _event):
        from PySide6.QtGui import QPainter
        painter = QPainter(self)
        p = W.PALETTE
        painter.setPen(QColor(p["text_dim"]))
        font = painter.font()
        font.setPixelSize(11)
        painter.setFont(font)
        line = painter.fontMetrics().height()
        painter.drawText(0, line - 2, "各条件独自排除")
        if not self.rows:
            painter.drawText(0, 2 * line + 2, "—")
            return
        top = max(r[1] for r in self.rows) or 1
        name_w = max(painter.fontMetrics().horizontalAdvance(r[0].split("（")[0])
                     for r in self.rows) + 10
        step = (self.height() - line) / 3.0
        for i, (name, count) in enumerate(self.rows):
            base = int(line + step * (i + 1) - 3)
            painter.setPen(QColor(p["text"]))
            painter.drawText(0, base, name.split("（")[0])
            bar = (self.width() - name_w - 56) * count / top
            painter.fillRect(name_w, base - 7, max(2, int(bar)), 6, QColor(p["accent"]))
            painter.drawText(int(name_w + bar + 6), base, f"{count:,}")


class FitDialog(QDialog):
    """One event's fit and residual (the worker's inspect figure)."""

    def __init__(self, title, text, png, parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        layout = QVBoxLayout(self)
        info = W.label(text, "FieldHint", wrap=True)
        info.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(info)
        picture = QLabel()
        picture.setAlignment(Qt.AlignCenter)
        pixmap = QPixmap()
        pixmap.loadFromData(base64.b64decode(png or ""), "PNG")
        if not pixmap.isNull():
            picture.setPixmap(pixmap.scaledToWidth(min(1000, pixmap.width()),
                                                   Qt.SmoothTransformation))
        layout.addWidget(picture, 1)
        layout.addLayout(W.row(None, W.button("关闭", on_click=self.accept)))


class LayerPanel(QFrame):
    """Show / hide and opacity of the current picture's layers."""

    changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("WbLayers")
        self.setStyleSheet(
            "#WbLayers { background: rgba(32,38,48,0.94); border-radius: 8px; }"
            "#WbLayers QLabel, #WbLayers QCheckBox { color: #e6ebf2; background: transparent; }"
            "#WbLayersTitle { font-weight: 600; }"
            "#WbLayers QSlider::groove:horizontal { height: 4px; background: #3a4352;"
            " border-radius: 2px; }"
            "#WbLayers QSlider::sub-page:horizontal { background: #35d4c5; border-radius: 2px; }"
            "#WbLayers QSlider::handle:horizontal { width: 12px; height: 12px; margin: -4px 0;"
            " background: #e6ebf2; border-radius: 6px; }")
        self.layout_ = QVBoxLayout(self)
        self.layout_.setContentsMargins(12, 10, 12, 10)
        self.layout_.setSpacing(4)
        self.rows = []
        self.setFixedWidth(312)

    def show_layers(self, layers):
        while self.layout_.count():
            widget = self.layout_.takeAt(0).widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()
        title = QLabel("图层")
        title.setObjectName("WbLayersTitle")
        self.layout_.addWidget(title)
        for layer in layers:
            row = QWidget()
            line = QHBoxLayout(row)
            line.setContentsMargins(0, 0, 0, 0)
            line.setSpacing(6)
            check = QCheckBox(layer.name)
            check.setChecked(layer.visible)
            check.setEnabled(layer.available)
            if not layer.available:
                check.setToolTip("这一层现在没有数据")
            swatch = QLabel()
            swatch.setPixmap(icons.dot(layer.colour.name(), 12).pixmap(QSize(12, 12)))
            slider = QSlider(Qt.Horizontal)
            slider.setRange(0, 100)
            slider.setValue(int(round(layer.opacity * 100)))
            slider.setFixedWidth(50)
            slider.setToolTip("透明度")
            value = QLabel(f"{slider.value()}%")
            value.setFixedWidth(34)
            value.setStyleSheet("color: #a5b2c3;")

            def toggled(on, layer=layer):
                layer.visible = bool(on)
                layer.apply()
                self.changed.emit()

            def slid(v, layer=layer, value=value):
                layer.opacity = v / 100.0
                value.setText(f"{v}%")
                layer.apply()

            check.toggled.connect(toggled)
            slider.valueChanged.connect(slid)
            line.addWidget(swatch)
            line.addWidget(check, 1)
            line.addWidget(slider)
            line.addWidget(value)
            self.layout_.addWidget(row)
            row.show()
        title.show()
        self.layout_.activate()
        self.adjustSize()


class CanvasArea(QWidget):
    """The canvas with its overlays: the info chip, the layers, the inspect
    card and the empty-state note. The overlays are siblings of the view, not
    children of its viewport, so panning never drags them along."""

    def __init__(self, canvas, parent=None):
        super().__init__(parent)
        self.canvas = canvas
        canvas.setParent(self)
        self.chip = QLabel(self)
        self.chip.setTextFormat(Qt.RichText)
        self.chip.setStyleSheet("background: rgba(11,14,18,0.80); color: #e6ebf2; "
                                "border-radius: 6px; padding: 5px 10px;")
        self.readout = QLabel(self)
        self.readout.setStyleSheet("background: transparent; color: #a5b2c3;")
        self.layers = LayerPanel(self)
        self.card = QFrame(self)
        self.card.setObjectName("WbCard")
        self.card.setStyleSheet(
            "#WbCard { background: rgba(32,38,48,0.96); border-radius: 8px; }"
            "#WbCard QLabel { color: #e6ebf2; background: transparent; }"
            "#WbCard QPushButton { color: #e6ebf2; background: transparent; border: 1px solid #3a4352;"
            " border-radius: 6px; padding: 0 10px; min-height: 28px; }"
            "#WbCard QPushButton:hover { border-color: #5794ff; }")
        self.card.setFixedWidth(300)
        card = QVBoxLayout(self.card)
        card.setContentsMargins(12, 10, 12, 10)
        card.setSpacing(5)
        self.card_title = QLabel()
        self.card_title.setStyleSheet("font-weight: 600;")
        self.card_title.setWordWrap(True)
        self.card_body = QLabel()
        self.card_body.setStyleSheet("color: #a5b2c3;")
        self.card_body.setWordWrap(True)
        self.card_state = QLabel()
        self.card_state.setWordWrap(True)
        self.fit_button = QPushButton("拟合与残差")
        self.close_card = QPushButton("关闭")
        card.addWidget(self.card_title)
        card.addWidget(self.card_body)
        card.addWidget(self.card_state)
        card.addLayout(W.row(self.fit_button, self.close_card, None, spacing=6))
        self.card.hide()
        self.close_card.clicked.connect(self.card.hide)
        self.empty = QLabel(self)
        self.empty.setAlignment(Qt.AlignCenter)
        self.empty.setWordWrap(True)
        self.empty.setStyleSheet("background: transparent; color: #a5b2c3; font-size: 11pt;")
        self.busy = QLabel(self)
        self.busy.setStyleSheet("background: rgba(11,14,18,0.80); color: #ffc15a; "
                                "border-radius: 6px; padding: 5px 10px;")
        self.busy.hide()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        w, h = self.width(), self.height()
        self.canvas.setGeometry(0, 0, w, h)
        self.chip.adjustSize()
        self.chip.move(12, 12)
        self.busy.adjustSize()
        self.busy.move(12, 12 + self.chip.height() + 6)
        self.layers.adjustSize()
        self.layers.move(w - self.layers.width() - 12, 12)
        self.card.adjustSize()
        self.card.move(12, h - self.card.height() - 12)
        self.readout.adjustSize()
        self.readout.move(12, h - self.readout.height() - 8)
        self.empty.setGeometry(40, h // 2 - 60, max(10, w - 80), 120)

    def relayout(self):
        self.resizeEvent(None)


# ---------------------------------------------------------------- workbench
class Workbench(QWidget):
    """The workbench. ``settings`` keeps the column widths (see panels)."""

    workspace_requested = Signal(str)      # "实验" / "结果"
    page_requested = Signal(str)           # a step whose parameters stay on its page
    mode_changed = Signal(bool)            # True: quick (the panel's basic mode)
    qc_requested = Signal()
    events_requested = Signal()
    compare_requested = Signal()
    classic_preview_requested = Signal()
    edit_rois_requested = Signal()
    applied = Signal(list)                 # keys written to the panel

    def __init__(self, model, settings=None, menu=None, parent=None):
        super().__init__(parent)
        self.setObjectName("Workbench")
        self.model = model
        self.menu = menu
        self.settings_store = settings
        self.rois = []
        self.points = {}
        self.picked_event = (None, None)
        self.worker = None
        self.worker_key = None             # (experiment, settings) the worker started with
        self.thresholds = {}               # dataset -> [k] from the worker
        self.dataset = None
        self.cfg = {}
        self.pending = {"pick": None, "view": False, "frame": None, "inspect": None}
        self.inflight = None               # (kind, request)
        self.view_data = None
        self.shown = None                  # AnalysisConfig of the picture shown
        self.shown_at = ""
        self.reference_for = None          # (dataset, shape) the reference was sent for
        self.frame_index = 0
        self.frame_count = 0
        self.frame_for = None
        self.tab = "loc"
        self.quick = False
        self.active = False
        self.failed = ""
        self.recon_for = None
        self.layer_state = {tab: {key: on for key, on in rows} for tab, rows in TAB_LAYERS.items()}
        self.edited = set()                # draft keys changed here, not yet applied
        self._writing = False
        self.experiment = None
        self.pending_mark = None           # (dataset, col, row) from the results page

        # any other panel setting (pixel size, exposure, drift…) changes what
        # the worker computes: noted here, acted on by the watch
        self.config_dirty = False
        for key, var in model.vars.items():
            if key not in KEYS:
                var.changed.connect(lambda _text: setattr(self, "config_dirty", True))
        # the draft: a copy of the panel's 1c values, followed until edited
        self.vars = {}
        for key in KEYS:
            self.vars[key] = Var(self._panel_text(key), name=key)
            self.vars[key].changed.connect(lambda _text, key=key: self._draft_edited(key))
            if key in model.vars:
                model.vars[key].changed.connect(lambda _text, key=key: self._panel_edited(key))

        self.debounce = QTimer(self)
        self.debounce.setSingleShot(True)
        self.debounce.setInterval(DEBOUNCE_MS)
        self.debounce.timeout.connect(self.request_view)
        self.watch = QTimer(self)
        self.watch.setInterval(WATCH_MS)
        self.watch.timeout.connect(self._watch)
        self.player = QTimer(self)
        self.player.setInterval(PLAY_MS)
        self.player.timeout.connect(lambda: self.step_frame(1, wrap=True))

        self.canvas = ImageCanvas()
        self._build()
        self.set_theme(W.PALETTE.get("name", "light"))
        from .. import shortcuts
        for keys in ("Ctrl+Return", "Ctrl+Enter"):
            shortcuts.add(self, keys, self.request_view)

    # =========================================================== layout
    def _build(self):
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        outer.addWidget(self._header())
        self.left = LeftColumn()
        self.centre = self._centre()
        self.right = self._right()
        self.panels = SidePanels(self.left, self.centre, self.right,
                                 settings=self.settings_store, key="workbench")
        self.left.collapse_clicked.connect(self.panels.toggle_left)
        self.left.dataset_chosen.connect(self.choose_dataset)
        self.left.step_chosen.connect(self.page_requested.emit)
        self.panels.changed.connect(self._columns_changed)
        outer.addWidget(self.panels, 1)

    def _header(self):
        from .header import WorkspaceHeader
        header = WorkspaceHeader("分析", self.menu)
        self.header = header
        # the names the workbench and its tests use
        self.brand, self.nav_buttons = header.brand, header.nav_buttons
        self.project, self.path = header.project, header.path
        self.quick_button, self.pro_button = header.quick_button, header.pro_button
        self.settings_button = header.settings_button
        header.workspace_requested.connect(self.workspace_requested.emit)
        header.mode_changed.connect(self._mode_clicked)
        return header

    def _centre(self):
        column = QWidget()
        layout = QVBoxLayout(column)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        bar = QFrame()
        bar.setObjectName("WbBar")
        bar.setFixedHeight(44)
        top = QHBoxLayout(bar)
        top.setContentsMargins(12, 0, 8, 0)
        top.setSpacing(2)
        self.tab_group = QButtonGroup(self)
        self.tab_buttons = {}
        for key, name in TABS:
            button = QPushButton(name)
            button.setObjectName("WbTab")
            button.setCheckable(True)
            button.setCursor(Qt.PointingHandCursor)
            self.tab_group.addButton(button)
            self.tab_buttons[key] = button
            button.clicked.connect(lambda _c=False, k=key: self.set_tab(k))
            top.addWidget(button)
        self.tab_buttons["loc"].setChecked(True)
        self.tab_buttons["raw"].setToolTip("影片的一帧，圈出本帧拟合到的定位；下方可逐帧查看")
        self.tab_buttons["loc"].setToolTip("保留事件（flt_new）叠在光学参考图（mask）上")
        self.tab_buttons["density"].setToolTip("活性密度：与 1c 密度版图 2 同一算法")
        self.tab_buttons["recon"].setToolTip("保留事件的超分辨重建示意（显示用，不是区域超分辨步骤的产物）")
        top.addStretch(1)
        self.tools = {}
        self.tool_group = QButtonGroup(self)
        self.tool_group.setExclusive(True)
        for key, name, mode, secondary in (
                ("move", "移动（拖动图像）", "pan", False),
                ("inspect", "事件检查（点击定位点看拟合）", "inspect", False),
                ("measure", "测量距离（拖出一条线）", "measure", True),
                ("zoom_in", "放大", None, True), ("zoom_out", "缩小", None, True),
                ("fit", "适应窗口（F）", None, False),
                ("layers", "图层", None, False),
                ("export", "导出当前视图（PNG）", None, True)):
            button = QToolButton()
            button.setObjectName("WbTool")
            button.setToolTip(name)
            button.setAccessibleName(name.split("（")[0])
            button.setIconSize(QSize(18, 18))
            button.setCursor(Qt.PointingHandCursor)
            button.secondary = secondary
            if mode is not None:
                button.setCheckable(True)
                self.tool_group.addButton(button)
                button.clicked.connect(lambda _c=False, m=mode: self.canvas.set_mode(m))
            elif key == "layers":
                button.setCheckable(True)
                button.setChecked(True)
                button.toggled.connect(self._show_layers)
            self.tools[key] = button
            top.addWidget(button)
        self.tools["move"].setChecked(True)
        self.tools["zoom_in"].clicked.connect(lambda: self.canvas.zoom_by(1.25))
        self.tools["zoom_out"].clicked.connect(lambda: self.canvas.zoom_by(0.8))
        self.tools["fit"].clicked.connect(self.canvas.fit)
        self.tools["export"].clicked.connect(self.export_view)
        self.more = QToolButton()
        self.more.setObjectName("WbTool")
        self.more.setToolTip("更多工具")
        self.more.setAccessibleName("更多工具")
        self.more.setPopupMode(QToolButton.InstantPopup)
        more_menu = QMenu(self.more)
        more_menu.addAction("测量距离", lambda: (self.tools["measure"].setChecked(True),
                                              self.canvas.set_mode("measure")))
        more_menu.addAction("放大", lambda: self.canvas.zoom_by(1.25))
        more_menu.addAction("缩小", lambda: self.canvas.zoom_by(0.8))
        more_menu.addAction("导出当前视图（PNG）…", self.export_view)
        self.more.setMenu(more_menu)
        self.more.hide()
        top.addWidget(self.more)
        self.drawer_button = QPushButton("参数")
        self.drawer_button.setToolTip("打开 / 收起事件筛选参数")
        self.drawer_button.clicked.connect(lambda: self.panels.toggle_drawer())
        self.drawer_button.hide()
        top.addSpacing(6)
        top.addWidget(self.drawer_button)
        layout.addWidget(bar)

        self.area = CanvasArea(self.canvas)
        self.area.fit_button.clicked.connect(self._ask_fit)
        self.area.layers.changed.connect(self._layers_toggled)
        layout.addWidget(self.area, 1)
        self.canvas.picked.connect(self._picked)
        self.canvas.hovered.connect(self._hovered)
        self.canvas.measured.connect(self._measured)
        self.canvas.set_mode("pan")
        self._make_layers()

        frames = QFrame()
        frames.setObjectName("WbBarTop")
        frames.setFixedHeight(44)
        nav = QHBoxLayout(frames)
        nav.setContentsMargins(12, 0, 12, 0)
        nav.setSpacing(6)
        self.prev_button = QToolButton()
        self.play_button = QToolButton()
        self.next_button = QToolButton()
        for button, name in ((self.prev_button, "上一帧"), (self.play_button, "播放"),
                             (self.next_button, "下一帧")):
            button.setObjectName("WbTool")
            button.setToolTip(name)
            button.setAccessibleName(name)
            nav.addWidget(button)
        self.play_button.setCheckable(True)
        self.prev_button.clicked.connect(lambda: self.step_frame(-1))
        self.next_button.clicked.connect(lambda: self.step_frame(1))
        self.play_button.toggled.connect(self._play)
        self.frame_slider = QSlider(Qt.Horizontal)
        self.frame_slider.setObjectName("WbFrameSlider")
        self.frame_slider.setRange(0, 0)
        self.frame_slider.setAccessibleName("帧号")
        self.frame_slider.valueChanged.connect(self._slider_frame)
        nav.addWidget(self.frame_slider, 1)
        self.frame_label = W.label("— / —", "FieldHint")
        self.frame_label.setMinimumWidth(110)
        self.frame_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        nav.addWidget(self.frame_label)
        self.frame_bar = frames
        frames.hide()
        layout.addWidget(frames)

        stale = QFrame()
        stale.setObjectName("WbStale")
        line = QHBoxLayout(stale)
        line.setContentsMargins(14, 6, 10, 6)
        self.stale_text = W.label("", "WbStaleText", wrap=True)
        self.stale_button = W.button("重新计算", on_click=self.request_view)
        line.addWidget(self.stale_text, 1)
        line.addWidget(self.stale_button)
        self.stale_bar = stale
        stale.hide()
        layout.addWidget(stale)

        strip = QFrame()
        strip.setObjectName("WbBarTop")
        row = QHBoxLayout(strip)
        row.setContentsMargins(12, 8, 12, 8)
        row.setSpacing(8)
        self.stats = {
            "fitted": StatButton("检出（拟合）", "点击：在「定位结果」里显示全部拟合到的定位"),
            "passed": StatButton("通过筛选（过筛）", "点击：各条件排除了多少"),
            "flt_new": StatButton("保留事件（flt_new）", "点击：在图上同时显示被排除的事件"),
            "err": StatButton("定位误差中位", "点击：转到定位误差（err）的分布"),
        }
        for key, button in self.stats.items():
            row.addWidget(button, 1)
            button.clicked.connect(lambda _c=False, k=key: self._stat_clicked(k))
        self.tally = TallyBars()
        row.addWidget(self.tally, 2)
        side = QVBoxLayout()
        side.setSpacing(6)
        self.qc_button = W.button("质量检查", on_click=self.qc_requested.emit,
                                  tip="QC 数字与图（打开质量摘要窗口）")
        self.events_button = W.button("事件列表", on_click=self.events_requested.emit,
                                      tip="列出事件，逐条看原始像素与拟合")
        side.addWidget(self.qc_button)
        side.addWidget(self.events_button)
        row.addLayout(side)
        layout.addWidget(strip)
        return column

    def _right(self):
        column = QFrame()
        column.setObjectName("WbSideRight")
        layout = QVBoxLayout(column)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        head = QWidget()
        top = QVBoxLayout(head)
        top.setContentsMargins(16, 14, 16, 10)
        top.setSpacing(8)
        title = QHBoxLayout()
        self.drawer_close = QToolButton()
        self.drawer_close.setObjectName("WbTool")
        self.drawer_close.setToolTip("收起参数抽屉")
        self.drawer_close.setAccessibleName("收起参数抽屉")
        self.drawer_close.clicked.connect(lambda: self.panels.toggle_drawer(False))
        self.drawer_close.hide()
        title.addWidget(self.drawer_close)
        title.addWidget(W.label("事件筛选（1c）", "WbPanelTitle"))
        title.addStretch(1)
        title.addWidget(W.label("通过率", "FieldHint"))
        self.pass_rate = W.label("—", "WbBig")
        title.addWidget(self.pass_rate)
        top.addLayout(title)
        self.pass_bar = QProgressBar()
        self.pass_bar.setRange(0, 1000)
        self.pass_bar.setTextVisible(False)
        self.pass_bar.setFixedHeight(6)
        top.addWidget(self.pass_bar)
        self.k_box = QComboBox()
        self.k_box.setToolTip("用哪个阈值的检测定位（1a）结果；默认是这个数据集配置的 k")
        self.roi_box = QComboBox()
        self.roi_box.setToolTip("分析区域（ROI）：全图，或数据页 / 事件筛选页定义的某个 ROI")
        self.row_box = QComboBox()
        self.row_box.setToolTip("多组宽度下限（sgm_flt）的哪一遍；最后一遍是规范名")
        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(6)
        grid.addWidget(W.label("阈值", "FieldHint"), 0, 0)
        grid.addWidget(self.k_box, 0, 1)
        grid.addWidget(W.label("区域", "FieldHint"), 1, 0)
        grid.addWidget(self.roi_box, 1, 1)
        self.row_label = W.label("筛选遍", "FieldHint")
        grid.addWidget(self.row_label, 2, 0)
        grid.addWidget(self.row_box, 2, 1)
        grid.setColumnStretch(1, 1)
        top.addLayout(grid)
        for box in (self.k_box, self.roi_box, self.row_box):
            box.currentIndexChanged.connect(lambda _i: self.request_view())
        layout.addWidget(head)
        line = QFrame()
        line.setObjectName("Divider")
        line.setFixedHeight(1)
        layout.addWidget(line)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        body = QWidget()
        params = QVBoxLayout(body)
        params.setContentsMargins(16, 14, 16, 14)
        params.setSpacing(18)
        self.ranges = {}
        for flag, lo, hi, name, unit, tip, hist, log, open_top in RANGES:
            control = RangeParam(name, tip, unit, self.vars[flag], self.vars[lo], self.vars[hi],
                                 log=log, open_top=open_top)
            self.ranges[hist] = control
            params.addWidget(control)
        self.folds = {}
        advanced = Fold("高级筛选", "椭率、邻域比值、单分子宽度上限（SM_flt）…")
        for flag, name, keys, tip in ADVANCED:
            box = QWidget()
            rows = QVBoxLayout(box)
            rows.setContentsMargins(0, 0, 0, 0)
            rows.setSpacing(4)
            tick = bind_check(self.vars[flag], W.checkbox(name))
            tick.setToolTip(tip)
            rows.addWidget(tick)
            fields = QHBoxLayout()
            fields.setContentsMargins(22, 0, 0, 0)
            fields.setSpacing(6)
            for i, key in enumerate(keys):
                if i:
                    fields.addWidget(W.label("—", "FieldHint"))
                edit = bind_text(self.vars[key], W.number_edit(70))
                edit.setAccessibleName(KEY_NAMES.get(key, key))
                fields.addWidget(edit)
            fields.addStretch(1)
            rows.addLayout(fields)
            advanced.add(box)
        self.folds["advanced"] = advanced
        params.addWidget(advanced)
        region = Fold("分析区域（ROI）", "全图")
        self.roi_note = W.label("", "FieldHint", wrap=True)
        region.add(self.roi_note)
        region.add(W.button("编辑分析区域（ROI）…", on_click=self.edit_rois_requested.emit,
                            tip="打开 ROI 编辑窗口（与事件筛选页同一个）；在画布上直接画 ROI 之后会加入"))
        self.folds["roi"] = region
        params.addWidget(region)
        merge = Fold("事件合并距离（Delta）", "")
        delta = bind_text(self.vars["delta_nm"], W.number_edit(76))
        delta.setAccessibleName("事件合并距离（Delta）")
        merge_box = QWidget()
        merge_row = QHBoxLayout(merge_box)
        merge_row.setContentsMargins(0, 0, 0, 0)
        merge_row.addWidget(delta)
        merge_row.addWidget(W.label("nm · 同一位置相邻帧的定位合并成一个 burst", "FieldHint"))
        merge_row.addStretch(1)
        merge.add(merge_box)
        self.folds["delta"] = merge
        params.addWidget(merge)
        tools = Fold("参数对比与敏感性", "A/B · 取值序列")
        tools.add(W.button("参数对比 / 敏感性…", on_click=self.compare_requested.emit,
                           tip="两组参数 A/B 对比，或一个参数取一串值看结果怎么变"))
        tools.add(W.button("1c 原图（图 1 九宫格 / 图 2）…",
                           on_click=self.classic_preview_requested.emit,
                           tip="原来的 1c 预览窗口：1c 保存的图 1、图 2 和密度版图 2，可另存"))
        self.folds["tools"] = tools
        params.addWidget(tools)
        self.quick_note = W.label("", "FieldHint", wrap=True)
        self.quick_note.hide()
        params.addWidget(self.quick_note)
        params.addStretch(1)
        scroll.setWidget(body)
        self.scroll = scroll
        layout.addWidget(scroll, 1)

        foot = QWidget()
        bottom = QVBoxLayout(foot)
        bottom.setContentsMargins(16, 8, 16, 12)
        bottom.setSpacing(6)
        self.edit_note = W.label("", "NoteWarn", wrap=True)
        self.edit_note.setTextFormat(Qt.RichText)
        self.edit_note.setToolTip("「撤销改动」回到面板上的参数（运行用的那一组）")
        self.edit_note.linkActivated.connect(lambda _link: self.revert())
        bottom.addWidget(self.edit_note)
        self.defaults_button = W.button("恢复默认", on_click=self.restore_defaults,
                                        tip="筛选参数改回软件默认值（还要「应用筛选」才写入面板）")
        self.apply_button = W.button("应用筛选", "Primary", self.apply,
                                     tip="把这里的筛选参数写入面板：下次运行事件筛选（1c）用它们")
        bottom.addLayout(W.row(self.defaults_button, self.apply_button, spacing=8))
        layout.addWidget(foot)
        self._edits_changed()
        return column

    # ------------------------------------------------------------- layers
    def _make_layers(self):
        self.layers = {}
        for key, name, colour, opacity, z in LAYERS:
            layer = Layer(key, name, colour, opacity, True, z)
            if key in ("flt_new", "passed", "rejected"):
                item = PointsItem(colour)
            elif key in ("frame_kept", "frame_rejected"):
                item = PointsItem(colour, ring=True)
            else:
                item = pixmap_item(QPixmap())
            self.canvas.add_layer(layer, item)
            self.layers[key] = layer
        self.roi_layer_items = []
        self._apply_tab_layers()

    def _apply_tab_layers(self):
        listed = dict(TAB_LAYERS[self.tab])
        state = self.layer_state[self.tab]
        for key, layer in self.layers.items():
            if key in listed:
                layer.visible = state.get(key, listed[key])
            else:
                layer.visible = False
            layer.apply()
        for item in self.roi_layer_items:
            item.setVisible(self.layers["roi"].visible)
        self.area.layers.show_layers([self.layers[key] for key, _on in TAB_LAYERS[self.tab]])
        self.area.relayout()

    def _layers_toggled(self):
        for key, _on in TAB_LAYERS[self.tab]:
            self.layer_state[self.tab][key] = self.layers[key].visible
        for item in self.roi_layer_items:
            item.setVisible(self.layers["roi"].visible)
        if self.tab in ("loc", "density") and self.layers["density"].visible \
                and self.view_data is not None and "density" not in self.view_data:
            self.request_view()
        if self.tab == "recon":
            self._ensure_recon()

    def _show_layers(self, on):
        self.area.layers.setVisible(on)

    # ============================================================ theme
    def set_theme(self, mode):
        self.canvas.set_theme(mode)
        ink = W.PALETTE["text_dim"]
        for key, button in self.tools.items():
            button.setIcon(icons.icon(key if key != "move" else "move", ink))
        self.more.setIcon(icons.icon("more", ink))
        self.drawer_close.setIcon(icons.icon("next", ink))
        self.prev_button.setIcon(icons.icon("prev", ink))
        self.next_button.setIcon(icons.icon("next", ink))
        self.play_button.setIcon(icons.icon("pause" if self.play_button.isChecked() else "play",
                                            ink))
        self.header.set_theme()
        self.left._colour_collapse()
        if self.view_data is not None or self.thresholds:
            self._fill_left()
        self.pass_bar.setStyleSheet(
            f"QProgressBar {{ background: {W.PALETTE['border']}; border: none; border-radius: 3px; }}"
            f"QProgressBar::chunk {{ background: {W.PALETTE['select']}; border-radius: 3px; }}")

    # ======================================================= activation
    def activate(self):
        """Shown: (re)start the worker if the experiment or its settings moved."""
        self.active = True
        self.watch.start()
        self._refresh_project()
        self._fill_left()
        self.ensure_worker()

    def deactivate(self):
        self.active = False
        self.watch.stop()
        self.player.stop()
        if self.play_button.isChecked():
            self.play_button.setChecked(False)

    def shutdown(self):
        self.deactivate()
        self.debounce.stop()
        if self.worker is not None:
            self.worker.stop()
            self.worker = None

    def _refresh_project(self):
        self.header.set_project(self.model.get("src"))

    def _watch(self):
        now = ExperimentContext.from_model(self.model)
        moved = self.experiment is not None and now.key != self.experiment.key
        if moved or self.config_dirty:
            self.config_dirty = False
            self._refresh_project()
            self.ensure_worker()          # restarts only if the worker's input changed
        self._fill_flow()

    def _config_key(self, cfg):
        plain = {k: v for k, v in cfg.items()
                 if k not in KEYS and k not in ("analysis_rois_by_dataset", "analysis_roi_index",
                                                "mask_whole_im", "par_frame_select",
                                                "dataset_k", "k")}
        return json.dumps(plain, sort_keys=True, default=str)

    def ensure_worker(self):
        self.config_dirty = False
        try:
            cfg = self.model.collect()
        except ValueError as exc:
            self._fail(f"参数有问题：{exc}")
            return
        self.cfg = cfg
        self.experiment = ExperimentContext.from_model(self.model)
        key = (self.experiment.key, self._config_key(cfg))
        if not cfg.get("datasets"):
            self._stop_worker()
            self.thresholds = {}
            self.worker_key = None
            self._fill_left()
            self._clear_view("还没有启用的数据集：点上方「实验」扫描实验目录并启用数据集")
            return
        if self.worker is not None and key == self.worker_key:
            self._fill_left()
            return
        self._stop_worker()
        self.worker_key = key
        self.thresholds = {}
        self.view_data = None
        self.reference_for = None
        self.frame_for = None
        self.pending = {"pick": None, "view": False, "frame": None, "inspect": None}
        self.inflight = None
        self.worker = PreviewWorker(cfg, self)
        self.worker.ready.connect(self._ready)
        self.worker.status.connect(self._status)
        self.worker.result.connect(self._result)
        self.worker.failed.connect(self._worker_failed)
        self._busy("启动计算进程…")
        self.worker.start()

    def _stop_worker(self):
        if self.worker is not None:
            self.worker.stop()
            self.worker.deleteLater()
            self.worker = None

    def _ready(self, datasets):
        self.thresholds = {name: info.get("thresholds") or [] for name, info in datasets.items()}
        self._fill_left()
        usable = [n for n, ks in self.thresholds.items() if ks]
        if self.dataset not in self.thresholds or not self.thresholds.get(self.dataset):
            self.dataset = usable[0] if usable else next(iter(self.thresholds), None)
        self._dataset_changed()

    # ========================================================== datasets
    def _rows_for_left(self):
        rows = []
        for row in self.model.dataset_rows:
            if not row.get("enabled", True):
                continue
            name = str(row.get("name", ""))
            conc = row.get("concentration_nm")
            tag = (f"{conc:g} nM" if isinstance(conc, (int, float)) else "")
            usable = bool(self.thresholds.get(name)) if self.thresholds else True
            rows.append((name, tag, row.get("role", "sample"), usable))
        return rows

    def _fill_left(self):
        self.left.set_datasets(self._rows_for_left(), self.dataset)
        self._fill_flow()

    def _fill_flow(self):
        try:
            states = self.model.step_states([s for s, _n, _p in FLOW])
        except Exception:                                  # noqa: BLE001
            states = {}
        self.left.set_flow(states)

    def choose_dataset(self, name):
        if name == self.dataset:
            return
        self.dataset = name
        self.left.select_dataset(name)
        self._dataset_changed()

    def _dataset_changed(self):
        name = self.dataset
        self.k_box.blockSignals(True)
        self.k_box.clear()
        ks = self.thresholds.get(name) or []
        for k in ks:
            self.k_box.addItem(f"th{k:g}", float(k))
        wanted = configured_k(name, self.cfg) if name else None
        index = self.k_box.findData(float(wanted)) if wanted is not None else -1
        self.k_box.setCurrentIndex(index if index >= 0 else self.k_box.count() - 1)
        if wanted is not None and index < 0 and ks:
            self.k_box.setToolTip(f"配置的 k = {wanted:g} 没有 1a 结果，暂用 th{ks[-1]:g}")
        self.k_box.blockSignals(False)
        self._fill_rois()
        self._fill_rows()
        self.left.select_dataset(name)
        self.canvas.mark(None)
        self.area.card.hide()
        if not ks:
            self._clear_view(f"{name or '这个数据集'} 还没有检测定位（1a）结果：先运行检测定位（1a）"
                             if name else "没有可显示的数据集")
            return
        self.frame_for = None
        self.request_view()
        if self.tab == "raw":
            self.request_frame(self.frame_index)

    def _panel_rois(self, name):
        try:
            rois = scfg.analysis_rois_for_dataset(
                name, dict(self.cfg, analysis_roi_index=0, par_frame_select=[0, 0]))
        except (ValueError, KeyError, TypeError):
            rois = None
        return copy.deepcopy(list(rois or []))

    def _fill_rois(self):
        rois = self._panel_rois(self.dataset) if self.dataset else []
        keep = self.roi_box.currentData()
        self.roi_box.blockSignals(True)
        self.roi_box.clear()
        self.roi_box.addItem("全图", 0)
        for index, roi in enumerate(rois, 1):
            self.roi_box.addItem(f"ROI-{index:02d} · {roi.get('name') or roi['id']}", index)
        whole = self.model.flag("mask_whole_im") if "mask_whole_im" in self.model.vars else True
        chosen = keep if isinstance(keep, int) and 0 <= keep <= len(rois) else \
            (0 if whole or not rois else 1)
        self.roi_box.setCurrentIndex(self.roi_box.findData(chosen))
        self.roi_box.blockSignals(False)
        self.rois = rois
        text = ("全图" if not rois else f"{len(rois)} 个 ROI")
        self.folds["roi"].note.setText(text)
        self.roi_note.setText(
            "这个数据集没有分析区域：统计按全图。" if not rois else
            "分析区域来自面板（数据页 / 事件筛选页）；上方「区域」选择看哪一个。")

    def _fill_rows(self):
        try:
            rows = scfg.parse_sgm_flt(self.vars["sgm_flt"].get())
        except ValueError:
            rows = []
        keep = self.row_box.currentData()
        self.row_box.blockSignals(True)
        self.row_box.clear()
        for index, (sx, sy) in enumerate(rows):
            tail = " · 规范名" if index == len(rows) - 1 else ""
            self.row_box.addItem(f"sgm{sx:g}（σ 下限 {sx:g}, {sy:g}）{tail}", index)
        if not rows:
            self.row_box.addItem("单遍", -1)
        found = self.row_box.findData(keep) if keep is not None else -1
        self.row_box.setCurrentIndex(found if found >= 0 else self.row_box.count() - 1)
        self.row_box.blockSignals(False)
        for widget in (self.row_box, self.row_label):
            widget.setVisible(len(rows) > 1)

    # ============================================================ draft
    def _panel_text(self, key):
        if key in self.model.vars:
            text = self.model.get(key)
        else:
            text = M.fmt(scfg.DEFAULTS[key])
        if key in SWEEP_KEYS and "," in text.replace("，", ","):
            # a sweep field shows the pass the run ends on
            text = text.replace("，", ",").split(",")[-1].strip()
        return text

    def _panel_edited(self, key):
        if key in self.edited:
            return
        text = self._panel_text(key)
        if self.vars[key].get() != text:
            self._writing = True
            try:
                self.vars[key].set(text)
            finally:
                self._writing = False
            self.debounce.start()

    def _draft_edited(self, key):
        if not self._writing:
            if self.vars[key].get().strip() != self._panel_text(key).strip():
                self.edited.add(key)
            else:
                self.edited.discard(key)
            self._edits_changed()
        if key == "sgm_flt":
            self._fill_rows()
        if self.view_data is not None:
            for name, control in self.ranges.items():
                control.set_tally(pending=True)
        self.debounce.start()

    def _edits_changed(self):
        n = len(self.edited)
        self.apply_button.setText(f"应用筛选（{n}）" if n else "应用筛选")
        self.apply_button.setEnabled(bool(n))
        self.edit_note.setVisible(bool(n))
        if n:
            names = [KEY_NAMES.get(k, k) for k in sorted(self.edited)]
            link = W.PALETTE["accent"]
            self.edit_note.setText(
                f"未应用的改动 {n} 项：" + "、".join(names[:3]) + (" 等" if n > 3 else "")
                + f"。运行仍用面板上的参数 · <a href='revert' style='color:{link}'>撤销改动</a>")

    def revert(self):
        self._writing = True
        try:
            for key in list(self.edited):
                self.vars[key].set(self._panel_text(key))
        finally:
            self._writing = False
        self.edited.clear()
        self._edits_changed()
        self.request_view()

    def restore_defaults(self):
        for flag, lo, hi, *_rest in RANGES:
            for key in (flag, lo, hi):
                self.vars[key].set(M.fmt(scfg.DEFAULTS[key]))
        for flag, _name, keys, _tip in ADVANCED:
            for key in (flag, *keys):
                self.vars[key].set(M.fmt(scfg.DEFAULTS[key]))
        self.vars["delta_nm"].set(M.fmt(scfg.DEFAULTS["delta_nm"]))

    def apply(self):
        """The draft's edits into the panel: what the next 1c run uses."""
        values, bad = coerce({key: var.get() for key, var in self.vars.items()})
        if bad:
            QMessageBox.warning(self, "参数格式有误", "先改正这些字段："
                                + "、".join(KEY_NAMES.get(k, k) for k in bad))
            return []
        changed = sorted(self.edited)
        swept = [key for key in changed if key in SWEEP_KEYS and key in self.model.vars
                 and "," in self.model.get(key).replace("，", ",")]
        if swept and QMessageBox.question(
                self, "覆盖多值扫描",
                "这些字段在面板上是多值扫描，应用后改为这里的单个值：\n"
                + "、".join(KEY_NAMES.get(k, k) for k in swept)) != QMessageBox.Yes:
            return []
        for key in changed:
            if key in self.model.vars:
                self.model.set(key, self.vars[key].get().strip())
        self.edited.clear()
        self._edits_changed()
        if changed:
            self.applied.emit(changed)
        return changed

    # ========================================================= requests
    def _request(self, event, quiet=False):
        values, bad = coerce({key: var.get() for key, var in self.vars.items()})
        if bad:
            if not quiet:
                self._fail("参数格式有误：" + "、".join(KEY_NAMES.get(k, k) for k in bad))
            return None
        ds, k = self.dataset, self.k_box.currentData()
        if ds is None or k is None:
            return None
        index = int(self.roi_box.currentData() or 0) if self.rois else 0
        values["mask_whole_im"] = not index
        values["analysis_rois_by_dataset"] = {ds: self.rois} if self.rois else {}
        values["analysis_roi_index"] = index
        values["par_frame_select"] = [0, 0]
        row = self.row_box.currentData()
        return {"event": event, "dataset": ds, "k": float(k),
                "row": -1 if row is None else int(row), "values": values}

    def current_analysis(self):
        request = self._request("view", quiet=True)
        if request is None:
            return None
        return AnalysisConfig.make(request["dataset"], request["k"], request["values"],
                                   request["row"])

    def request_view(self):
        self.debounce.stop()
        if self.worker is None or not self.dataset:
            return
        self.pending["view"] = True
        self._pump()

    def request_frame(self, index):
        if self.worker is None or not self.dataset:
            return
        self.pending["frame"] = int(index)
        self._pump()

    def _has(self, kind):
        """Whether a request of ``kind`` waits (frame 0 is a request too)."""
        want = self.pending[kind]
        return want is True if kind == "view" else want is not None

    def _waiting(self):
        return any(self._has(kind) for kind in self.pending)

    def _pump(self):
        if self.worker is None or not self.worker.is_ready or self.worker.busy():
            return
        for kind in ("pick", "inspect", "view", "frame"):
            if not self._has(kind):
                continue
            want = self.pending[kind]
            self.pending[kind] = None if kind != "view" else False
            if kind == "frame":
                request = {"event": "frame", "dataset": self.dataset, "index": want}
                self._busy(f"读取第 {want + 1} 帧…", quiet=True)
            else:
                request = self._request(kind)
                if request is None:
                    continue
                if kind == "view":
                    shape = None if self.view_data is None else tuple(self.view_data["shape"])
                    request["reference"] = self.reference_for != (self.dataset, shape) \
                        or shape is None
                    request["density"] = self._density_wanted()
                    self._busy("计算中…")
                elif kind == "pick":
                    request.update(want)
                    self._busy("查找定位…", quiet=True)
                elif kind == "inspect":
                    request.update(want)
                    self._busy("读取原始像素并拟合…", quiet=True)
            if self.worker.ask(request):
                self.inflight = (kind, request)
            return

    def _density_wanted(self):
        listed = dict(TAB_LAYERS[self.tab])
        return "density" in listed and self.layer_state[self.tab].get("density", False)

    def _status(self, text):
        self._busy(text, quiet=self.inflight is not None and self.inflight[0] != "view")

    def _result(self, message):
        kind, request = self.inflight or (None, None)
        self.inflight = None
        if not message.get("ok"):
            error = message.get("error", "")
            if kind == "view":
                self._fail(f"计算出错：{error}")
            else:
                # a pick or a fit that failed: say so on the canvas, no
                # dialog to dismiss -- the picture itself is still right
                self._note(("查找定位" if kind == "pick" else "读取拟合" if kind == "inspect"
                            else "读取帧") + f"出错：{error}")
            self._pump()
            return
        self.failed = ""
        if "view" in message:
            self._show_view(message["view"], request)
        elif "frame" in message:
            self._show_frame(message["frame"])
        elif "pick" in message:
            self._show_pick(message["pick"], request)
        elif "inspect" in message:
            self._show_inspect(message["inspect"])
        if not self.inflight and not self._waiting():
            self._idle()
        self._pump()

    def _worker_failed(self, text):
        self.inflight = None
        self.worker_key = None
        self._fail(text + "\n切回本页或点「重新计算」会重新启动计算进程")

    # ======================================================= showing
    def _clear_view(self, note):
        self.view_data = None
        self.shown = None
        for key in ("flt_new", "passed", "rejected", "frame_kept", "frame_rejected"):
            layer = self.layers[key]
            layer.item.set_points(np.zeros((0, 2)), self.canvas.image_rect())
            layer.available = False
            layer.apply()
        for key in ("ref", "density", "recon", "raw"):
            self.layers[key].item.setPixmap(QPixmap())
            self.layers[key].available = False
            self.layers[key].apply()
        self._set_rois([])
        for button in self.stats.values():
            button.set_value("—")
        self.pass_rate.setText("—")
        self.pass_bar.setValue(0)
        self.tally.set_rows([])
        for control in self.ranges.values():
            control.set_distribution(None)
            control.set_tally()
        self.area.empty.setText(note)
        self.area.empty.show()
        self.stale_bar.hide()
        self._idle()
        self._chip()

    def _set_rois(self, rois):
        for item in self.roi_layer_items:
            self.canvas.scene_.removeItem(item)
        self.roi_layer_items = roi_items(self.canvas.scene_, rois)
        for item in self.roi_layer_items:
            item.setZValue(self.layers["roi"].z)
            item.setVisible(self.layers["roi"].visible)
        self.layers["roi"].available = bool(rois)
        self.area.layers.show_layers([self.layers[key] for key, _on in TAB_LAYERS[self.tab]])

    def _show_view(self, view, request):
        self.view_data = view
        self.area.empty.hide()
        shape = tuple(view["shape"])
        self.canvas.pixel_nm = view["pixel_nm"]
        self.canvas.set_shape(shape)
        rect = self.canvas.image_rect()
        self.points = {}
        for key in ("flt_new", "passed", "rejected"):
            xyf = decode_points(view["points"][key])
            self.points[key] = xyf
            layer = self.layers[key]
            layer.item.set_points(xyf[:, :2] + 0.5, rect)
            layer.available = len(xyf) > 0
            layer.apply()
        if "reference" in view:
            self.reference_for = (request["dataset"], shape)
            layer = self.layers["ref"]
            data = view["reference"]
            pixmap = pixmap_from_png(base64.b64decode(data)) if data else None
            layer.item.setPixmap(pixmap or QPixmap())
            layer.available = pixmap is not None
            layer.apply()
        if "density" in view and view["density"]:
            layer = self.layers["density"]
            pixmap = pixmap_from_png(base64.b64decode(view["density"]["image"]))
            layer.item.setPixmap(pixmap or QPixmap())
            layer.item.setScale(1.0 / view["density"]["up"])
            layer.available = pixmap is not None
            layer.apply()
        elif "density" not in view:
            # drawn for earlier values: drop it rather than show it stale
            self.layers["density"].available = False
            self.layers["density"].apply()
        self._set_rois(view.get("rois") or [])
        self.recon_for = None
        if self.tab == "recon":
            self._ensure_recon()
        self._frame_points()
        m = view["metrics"]
        self.stats["fitted"].set_value(f"{m['fitted']:,}")
        self.stats["passed"].set_value(f"{m['passed']:,}")
        self.stats["flt_new"].set_value(f"{m['flt_new']:,}")
        self.stats["err"].set_value("—" if m.get("err_x") is None else f"{m['err_x']:.0f} nm")
        share = m.get("pass_share")
        self.pass_rate.setText("—" if share is None else f"{100 * share:.1f}%")
        self.pass_bar.setValue(0 if share is None else int(round(share * 1000)))
        self.tally.set_rows(m.get("tally"))
        tally = {name: (rejected, sole) for name, rejected, sole in m.get("tally") or []}
        union = self.vars["use_sgm_or_int"].get() == "1"
        for name, control in self.ranges.items():
            control.set_distribution((view.get("hist") or {}).get(name))
            key = "sgm_or_int" if union and name in ("sigma", "intensity") else name
            control.set_tally(*tally.get(key, (0, 0)))
        self.shown = AnalysisConfig.make(request["dataset"], request["k"], request["values"],
                                         request["row"])
        self.shown_at = time.strftime("%H:%M:%S")
        self._check_stale()
        self._chip()
        notes = []
        if view.get("mask_note"):
            notes.append(view["mask_note"])
        counts = view.get("counts") or {}
        thinned = [f"{KEY_LABEL.get(k, k)} 显示 {sent:,} / {total:,}"
                   for k, (total, sent) in counts.items() if sent < total]
        if thinned:
            notes.append("点太多，均匀抽样显示：" + "；".join(thinned))
        self.area.readout.setToolTip("\n".join(notes))
        self._apply_mark()
        self._idle()

    # ------------------------------------------- from the results page (D-067)
    def show_position(self, name, col, row):
        """「在图像中查看」: ``name``'s 定位结果 with the place ringed and
        zoomed to (0-based camera pixels, as step 4's particle centres)."""
        self.pending_mark = (str(name), float(col), float(row))
        if self.tab not in ("loc", "density"):
            self.set_tab("loc")
        if not self.thresholds:
            self.dataset = str(name)       # the worker is starting: _ready keeps it
            return
        if name != self.dataset:
            self.choose_dataset(name)
        elif self.view_data is not None:
            self._apply_mark()

    def _apply_mark(self):
        if self.pending_mark is None or self.pending_mark[0] != self.dataset:
            return
        from PySide6.QtCore import QRectF
        _name, col, row = self.pending_mark
        self.pending_mark = None
        self.canvas.mark(col, row)
        span = 24.0
        self.canvas.fitInView(QRectF(col + 0.5 - span / 2, row + 0.5 - span / 2, span, span),
                              Qt.KeepAspectRatio)
        self.canvas.fitted = False
        self.canvas.zoomed.emit()

    def _check_stale(self):
        """The bar under the canvas: the picture is not the current choice's
        and no new one is on its way (or computing it failed)."""
        now = self.current_analysis()
        if self.shown is None or now is None:
            self.stale_bar.setVisible(bool(self.failed) and self.shown is not None)
            if self.failed:
                self.stale_text.setText(self.failed)
            return
        reasons = self.shown.differences(now)
        if not reasons:
            self.stale_bar.hide()
            return
        words = []
        for reason in reasons:
            if reason.startswith("筛选参数 "):
                keys = [k for k in reason[len("筛选参数 "):].replace(" 等", "").split("、")]
                words.append("筛选参数 " + "、".join(KEY_NAMES.get(k, k) for k in keys))
            else:
                words.append(reason)
        self.stale_text.setText(
            f"这些统计来自 {self.shown.label}（{self.shown_at}），与现在的选择不同："
            + "；".join(words) + "。" + (f"\n{self.failed}" if self.failed else ""))
        coming = (self.debounce.isActive() or self._has("view")
                  or (self.inflight is not None and self.inflight[0] == "view"))
        self.stale_bar.setVisible(bool(self.failed) or not coming)

    def _chip(self):
        if not self.dataset:
            self.area.chip.setText("<b>没有数据集</b>")
            self.area.relayout()
            return
        k = self.k_box.currentData()
        region = self.roi_box.currentText().split(" · ")[0] if self.roi_box.count() else "全图"
        parts = [f"th{k:g}" if k is not None else "无 1a 结果", region]
        if self.tab == "raw" and self.frame_count:
            parts.append(f"帧 {self.frame_index + 1:,} / {self.frame_count:,}")
        self.area.chip.setText(
            f"<b>{self.dataset}</b>&nbsp;&nbsp;<span style='color:#a5b2c3'>"
            + " · ".join(parts) + "</span>&nbsp;&nbsp;<span style='color:#ffc15a'>预览，未写入</span>")
        self.area.relayout()

    def _busy(self, text, quiet=False):
        self.area.busy.setText(f"⏳ {text}")
        self.area.busy.setVisible(True)
        self.area.relayout()
        if not quiet:
            for control in self.ranges.values():
                if self.view_data is not None:
                    control.set_tally(pending=True)

    def _idle(self):
        self.area.busy.hide()

    def _note(self, text, seconds=6):
        """A passing message on the canvas (where the busy note goes)."""
        self.area.busy.setText(text)
        self.area.busy.setStyleSheet("background: rgba(11,14,18,0.85); color: #ff8a80; "
                                     "border-radius: 6px; padding: 5px 10px;")
        self.area.busy.show()
        self.area.relayout()

        def restore():
            self.area.busy.setStyleSheet("background: rgba(11,14,18,0.80); color: #ffc15a; "
                                         "border-radius: 6px; padding: 5px 10px;")
            if self.area.busy.text() == text:
                self.area.busy.hide()

        QTimer.singleShot(int(seconds * 1000), restore)

    def _fail(self, text):
        self.failed = text
        self._idle()
        if self.view_data is None:
            self.area.empty.setText(text)
            self.area.empty.show()
            return
        self._check_stale()
        if self.stale_bar.isHidden():
            self.stale_text.setText(text)
            self.stale_bar.show()

    # ======================================================== pictures
    def set_tab(self, key):
        self.tab = key
        self.tab_buttons[key].setChecked(True)
        self.frame_bar.setVisible(key == "raw")
        if key != "raw" and self.play_button.isChecked():
            self.play_button.setChecked(False)
        self._apply_tab_layers()
        if key == "raw" and self.dataset and self.frame_for != (self.dataset, self.frame_index):
            self.request_frame(self.frame_index)
        if key == "recon":
            self._ensure_recon()
        if self._density_wanted() and self.view_data is not None \
                and "density" not in self.view_data:
            self.request_view()
        self._chip()

    def _ensure_recon(self):
        if self.view_data is None or self.recon_for is self.view_data:
            return
        xy = self.points.get("flt_new", np.zeros((0, 3)))
        rgba, up = reconstruction(xy[:, :2] + 0.5, tuple(self.view_data["shape"]))
        layer = self.layers["recon"]
        layer.item.setPixmap(pixmap_from_array(rgba))
        layer.item.setScale(1.0 / up)
        layer.available = True
        layer.apply()
        self.recon_for = self.view_data

    def _show_frame(self, frame):
        self.frame_count = int(frame["frames"])
        self.frame_index = int(frame["index"])
        self.frame_for = (frame["dataset"], self.frame_index)
        layer = self.layers["raw"]
        pixmap = pixmap_from_png(base64.b64decode(frame["image"]))
        layer.item.setPixmap(pixmap or QPixmap())
        layer.available = pixmap is not None
        layer.apply()
        if pixmap is not None:
            self.canvas.set_shape((pixmap.height(), pixmap.width()))
        self.frame_slider.blockSignals(True)
        self.frame_slider.setRange(0, max(0, self.frame_count - 1))
        self.frame_slider.setValue(self.frame_index)
        self.frame_slider.blockSignals(False)
        self.frame_label.setText(f"{self.frame_index + 1:,} / {self.frame_count:,}")
        self._frame_points()
        self._chip()

    def _frame_points(self):
        rect = self.canvas.image_rect()
        for key, sources in (("frame_kept", ("flt_new",)), ("frame_rejected", ("rejected",))):
            parts = [self.points[s] for s in sources if s in self.points]
            xyf = np.concatenate(parts) if parts else np.zeros((0, 3), np.float32)
            here = xyf[np.rint(xyf[:, 2]) == self.frame_index] if len(xyf) else xyf
            layer = self.layers[key]
            layer.item.set_points(here[:, :2] + 0.5, rect)
            layer.available = self.view_data is not None
            layer.apply()

    def step_frame(self, delta, wrap=False):
        if not self.frame_count:
            return
        index = self.frame_index + delta
        if wrap:
            index %= self.frame_count
        index = max(0, min(self.frame_count - 1, index))
        if index == self.frame_index and not wrap:
            return
        if self._has("frame") or (self.inflight and self.inflight[0] == "frame"):
            if wrap:
                return              # playing: skip a tick rather than queue
        self.frame_index = index
        self.request_frame(index)

    def _slider_frame(self, value):
        self.frame_index = int(value)
        self.frame_label.setText(f"{value + 1:,} / {self.frame_count:,}")
        self.request_frame(value)

    def _play(self, on):
        self.play_button.setIcon(icons.icon("pause" if on else "play", W.PALETTE["text_dim"]))
        self.play_button.setToolTip("暂停" if on else "播放")
        if on:
            self.player.start()
        else:
            self.player.stop()

    # ========================================================== picking
    def _picked(self, col, row):
        if self.view_data is None:
            return
        shown = [key for key in ("flt_new", "passed", "rejected")
                 if self.layers[key].visible and self.layers[key].available]
        if self.tab == "raw":
            shown = [key for key, layer in (("flt_new", "frame_kept"),
                                            ("rejected", "frame_rejected"))
                     if self.layers[layer].visible]
        radius = max(1.5, 8.0 / max(self.canvas.scale_now(), 1e-6))
        self.pending["pick"] = {"x": col, "y": row, "radius": radius,
                                "layers": shown or ["flt_new"]}
        self._pump()

    def _show_pick(self, hit, request):
        if hit.get("index") is None:
            self.canvas.mark(None)
            self.area.card.hide()
            QToolTip.showText(self.canvas.mapToGlobal(self.canvas.rect().center()),
                              "附近没有显示中的定位", self.canvas)
            return
        f = hit["fields"]
        self.picked_event = (hit, request)
        self.canvas.mark(f["col"], f["row"])
        analysis = AnalysisConfig.make(request["dataset"], request["k"], request["values"],
                                       request["row"])
        self.area.card_title.setText(f"{analysis.label} / Event-{hit['index']:06d}")
        self.area.card_body.setText(
            f"帧 {f['frame'] + 1:,} · σx {f['sigma_x_nm']:.0f} nm · σy {f['sigma_y_nm']:.0f} nm\n"
            f"定位误差 {f['err_x_nm']:.0f} / {f['err_y_nm']:.0f} nm · 强度 {f['intensity']:,.0f}"
            f" · r2 {f['r2']:.2f}")
        if hit["flt_new"]:
            state, ink = "✓ 保留事件（flt_new）：全部条件通过", "#4ade80"
        elif hit["passed"]:
            state, ink = "通过筛选（过筛），但未计入保留事件：同一 burst 的后续定位或弥散 burst", "#7aa2ff"
        else:
            state, ink = ("✗ 被排除：" + "、".join(CRITERION.get(n, n) for n in hit["reasons"]),
                          "#ff8a80")
        self.area.card_state.setText(state)
        self.area.card_state.setStyleSheet(f"color: {ink};")
        self.area.card.show()
        self.area.relayout()

    def _ask_fit(self):
        hit, request = self.picked_event
        if hit is None:
            return
        f = hit["fields"]
        self.pending["inspect"] = {"index": hit["index"],
                                   "expect": {"frame": f["frame"], "row": f["row"],
                                              "col": f["col"]}}
        self._pump()

    def _show_inspect(self, reply):
        f = reply["fields"]
        source = reply.get("source") or {}
        text = (f"帧 {f['frame'] + 1:,} · x {f['col']:.2f}、y {f['row']:.2f} 像素 · "
                f"残差 RMS {reply['residual_rms']:.1f}"
                + (f" · 同帧附近另有 {reply['neighbours']} 个拟合" if reply["neighbours"] else "")
                + (f"\n读自 {source.get('product')}（{source.get('modified')}）" if source else ""))
        dialog = FitDialog(f"事件 Event-{reply['index']:06d}：拟合与残差", text,
                           reply.get("figure"), self)
        dialog.setAttribute(Qt.WA_DeleteOnClose)
        dialog.resize(1060, 680)
        dialog.show()

    def _hovered(self, where):
        if where is None or not self.canvas.pixel_nm:
            self.area.readout.setText("")
        else:
            col, row = where
            nm = self.canvas.pixel_nm
            self.area.readout.setText(
                f"x {col:.1f}、y {row:.1f} 像素 · {col * nm / 1000:.2f}、{row * nm / 1000:.2f} µm")
        self.area.relayout()
        self.area.card.raise_()

    def _measured(self, value):
        if value is None:
            return
        px, nm = value
        self.area.readout.setText(
            f"测量：{px:.1f} 像素" + (f" · {nm / 1000:.3f} µm" if nm else ""))
        self.area.relayout()

    # ============================================================ stats
    def _stat_clicked(self, key):
        if key == "fitted":
            self.set_tab("loc")
            for layer in ("flt_new", "passed", "rejected"):
                self.layer_state["loc"][layer] = True
            self._apply_tab_layers()
        elif key == "passed":
            tally = (self.view_data or {}).get("metrics", {}).get("tally") or []
            text = "\n".join(f"{CRITERION.get(n, n)}：排除 {r:,}（只被它排除 {s:,}）"
                             for n, r, s in tally) or "没有条件排除事件"
            QToolTip.showText(self.stats["passed"].mapToGlobal(
                self.stats["passed"].rect().topLeft()), text, self.stats["passed"])
        elif key == "flt_new":
            self.set_tab("loc")
            self.layer_state["loc"]["rejected"] = not self.layer_state["loc"]["rejected"]
            self._apply_tab_layers()
        elif key == "err":
            self.scroll.ensureWidgetVisible(self.ranges["err"])
            self.ranges["err"].slider.setFocus()

    # =========================================================== modes
    def set_quick(self, quick):
        self.quick = bool(quick)
        self.header.set_quick(self.quick)
        for key in ("advanced", "delta", "tools"):
            self.folds[key].setVisible(not self.quick)
        hidden = [flag for flag, _n, _k, _t in ADVANCED]
        changed = sum(1 for flag, _n, keys, _t in ADVANCED for key in (flag, *keys)
                      if self.vars[key].get().strip() != M.fmt(scfg.DEFAULTS[key]).strip())
        self.quick_note.setText(
            f"专业分析里还有 {len(hidden) + 2} 项（高级筛选、事件合并距离（Delta）、参数对比）"
            + (f"，其中 {changed} 项不是默认值，照常生效" if changed else "，都是默认值")
            + "。切到「专业分析」查看。")
        self.quick_note.setVisible(self.quick)

    def _mode_clicked(self, quick):
        self.set_quick(quick)
        self.mode_changed.emit(quick)

    # ========================================================== columns
    def _columns_changed(self):
        drawer = self.panels.in_drawer
        self.drawer_button.setVisible(drawer)
        self.drawer_button.setText("收起参数" if drawer and self.panels.drawer_open else "参数")
        # the centre's width by the column rules: the layout may not have
        # caught up with the window yet when this runs
        _collapsed, left, right, _drawer = self.panels.widths()
        centre = self.panels.width() - left - (0 if drawer else right) - 2 * HANDLE
        compact = centre < COMPACT_TOOLS
        for button in self.tools.values():
            if getattr(button, "secondary", False):
                button.setVisible(not compact)
        self.more.setVisible(compact)
        self.tally.setVisible(centre >= WIDE_STATS)
        self.drawer_close.setVisible(drawer)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._columns_changed()

    # ============================================================ export
    def export_view(self):
        path, _ = QFileDialog.getSaveFileName(self, "导出当前视图", "workbench_view.png",
                                              "PNG (*.png)")
        if not path:
            return
        self.area.layers.hide()
        try:
            self.area.grab().save(path, "PNG")
        finally:
            self.area.layers.setVisible(self.tools["layers"].isChecked())


#: the point categories, as notes name them
KEY_LABEL = {"flt_new": "保留事件（flt_new）", "passed": "过筛但未计入保留事件",
             "rejected": "被排除事件"}

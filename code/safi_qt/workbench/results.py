"""The particle kinetics results page -- the 结果 workspace (D-067, review 4.1 / 6.2).

    ┌ ● SAFI  实验 分析 结果   project      正式结果 | 参数探索   快速分析 | 专业分析  ⋯ ┐
    │ 结果          │ ✓ 4 个数据集用同一张颗粒主表 …                  │ 所选颗粒 · 正式结果 │
    │ 颗粒动力学（4）│ 底图 [Rz_100nM ▾]  ☑密度图 ☑编号 ☑burst   ⤢ + − ⤓ │ P-023               │
    │ ● 颗粒浏览    │       dark canvas: activity density + particles  │ burst 数 速率 <τoff>│
    │ 浓度拟合（5a）│                                                  │ burst 起点（各数据集）│
    │ 相关分析      ├──────────────────────────────────────────────────┤ 等待时间 τ_off 分布 │
    │ 质量检查      │ 颗粒   同一行 = 同一个物理颗粒                    │ 速率随浓度          │
    │ 导出          │ P-017   14 / 0.047   23 / 0.077 …                  │ [在图像中查看][导出]│
    ├───────────────┴──────────────────────────────────────────────────┴─────────────────────┤
    │ 颗粒动力学（4）· 已完成   12-04 22:40 · 4 个数据集 · 42 个颗粒    导出颗粒表…  生成报告… │

Everything shown is read from the products: step 4's (through
safi_particle_view, the same reading the old 颗粒浏览 window does), 1c's
density for the map, and 5a / 5b / 5c's products and figures. The reads run
in the background; nothing is written except where the operator exports.

As D-064 settled (second review, Bug 04): the **formal result** (default)
shows step 4's saved counts and rates and gives bursts to particles with the
radius, pixel and exposure step 4 recorded; **参数探索** recomputes at a radius
of the operator's choosing and the whole page says it is a preview. One id is
followed across datasets only when the products name the same particle master;
older products are "未核验" (the other datasets' columns fade until the
operator confirms), per-dataset picks are never linked.

Terms are 「新名称（原名）」 as confirmed on 2026-12-18: 颗粒动力学（4）,
颗粒归属半径（particle_nm）, 浓度拟合（5a）.
"""
from __future__ import annotations

import base64
import csv
import html
import json
import os
import time

import numpy as np
from PySide6.QtCore import QObject, QPointF, QRectF, QRunnable, QSize, Qt, QThreadPool, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QPixmap, QTransform
from PySide6.QtWidgets import (
    QAbstractItemView, QButtonGroup, QCheckBox, QComboBox, QFileDialog, QFrame,
    QGraphicsItem, QGraphicsSimpleTextItem, QGridLayout, QHBoxLayout, QHeaderView, QLabel,
    QLineEdit, QMenu, QMessageBox, QPushButton, QScrollArea, QSizePolicy, QSplitter,
    QStackedWidget, QTableWidget, QTableWidgetItem, QToolButton, QVBoxLayout, QWidget,
)

from .. import widgets as W
from . import icons
from .canvas import ImageCanvas, Layer, PointsItem, pixmap_from_array, pixmap_item
from .experiment import AlertBar, chip, set_tone
from .header import ElidedLabel, WorkspaceHeader
from .panels import SidePanels
from .view import ItemButton, hot

import safi_particle_view as PV  # noqa: E402  (model put code/ on sys.path)

#: the left column: key, name (old name), icon, the scripts whose state it shows;
#: a section without a page of its own (None) asks the window for a tool
SECTIONS = (
    ("kinetics", "颗粒动力学（4）", "chart", ("step4_kinetics.py",)),
    ("particles", "颗粒浏览", "particle", ("step4_kinetics.py",)),
    ("fit", "浓度拟合（5a）", "curve", ("step8_concentration.py",)),
    ("corr", "相关分析（5b / 5c）", "pulse", ("step9_crosscorr.py", "step7_autocorr.py")),
    ("qc", "质量检查", "check", None),
    ("export", "导出", "export", ()),
    ("runs", "运行记录", "clock", None),
)
STEP_NAMES = {"step4_kinetics.py": "颗粒动力学（4）", "step8_concentration.py": "浓度拟合（5a）",
              "step9_crosscorr.py": "交叉相关（5b）", "step7_autocorr.py": "自相关（5c）"}
#: canvas colours (the image area is always dark)
PARTICLE = "#b78cff"
SELECTED = "#ffffff"
BURSTS = "#35d4c5"
#: particle names are written on the map when there are this few, or when
#: a camera pixel is at least this many screen pixels
LABEL_COUNT = 60
LABEL_ZOOM = 6.0
WATCH_MS = 2000
#: the 颗粒动力学（4） table, one row per dataset
SUMMARY_HEADS = ("数据集", "浓度", "颗粒", "burst（首事件过筛）", "全场速率 /s",
                 "≥3 个 burst 的颗粒", "富集（随机位置 5–95%）", "颗粒来源")


def pid_name(pid):
    return f"P-{int(pid):03d}"


def rate_text(rate):
    if rate is None or not np.isfinite(rate):
        return "—"
    if rate == 0:
        return "0"
    return f"{rate:.3f}" if abs(rate) >= 0.001 else f"{rate:.1e}"


def when(mtime, fmt="%m-%d %H:%M"):
    return time.strftime(fmt, time.localtime(mtime)) if mtime else "—"


# ------------------------------------------------------------- background
def figures_for(cfg, out, datasets):
    """The figures steps 4 / 5a / 5b / 5c wrote, where they write them:
    {"kinetics": [path], "fit": [...], "corr": [(title, path)...]}; only
    files that exist."""
    import safi_config as scfg
    import safi_store

    def existing(paths):
        return [p for p in paths if p and os.path.isfile(p)]

    def folder(step, dataset=None):
        try:
            return safi_store.figure_dir(step, out, dataset, cfg_dict=cfg)
        except Exception:                                  # noqa: BLE001
            return ""
    found = {"kinetics": existing([os.path.join(folder("step4"), "kinetics.png")]),
             "fit": existing([os.path.join(folder("step8"), "langmuir_summary.png"),
                              os.path.join(folder("step8"), "langmuir_particles.png")]),
             "corr": []}
    auto = os.path.join(folder("step7"), "autocorr.png")
    if os.path.isfile(auto):
        found["corr"].append(("等待时间自相关（5c）", auto))
    for name in datasets:
        try:
            k = scfg.k_for_dataset(name, cfg)
        except Exception:                                  # noqa: BLE001
            continue
        path = os.path.join(folder("step9", name), f"crosscorr_{name}_th{k:g}.png")
        if os.path.isfile(path):
            found["corr"].append((f"颗粒间交叉相关（5b）· {name}", path))
    return found


def load_all(cfg, out):
    """Everything the page shows, read from the products; never raises.
    ``datasets``: safi_particle_view.load_dataset of each enabled dataset
    that has a step 4 product; ``missing``: (name, why) of the others."""
    datasets, missing = [], []
    names = list(cfg.get("datasets") or [])
    for name in names:
        try:
            datasets.append(PV.load_dataset(name, cfg, out))
        except Exception as exc:                          # noqa: BLE001
            first = str(exc).strip().splitlines()[0] if str(exc).strip() else ""
            missing.append((name, f"{type(exc).__name__}：{first}" if first
                            else type(exc).__name__))
    fit = PV.load_fit(cfg, out, datasets) if datasets else None
    return {"datasets": datasets, "missing": missing, "fit": fit,
            "figures": figures_for(cfg, out, names)}


class _Signals(QObject):
    done = Signal(int, object)


class _Load(QRunnable):
    def __init__(self, generation, cfg, out, signals):
        super().__init__()
        self.generation, self.cfg, self.out, self.signals = generation, cfg, out, signals

    def run(self):
        try:
            result = load_all(self.cfg, self.out)
        except Exception as exc:                          # noqa: BLE001
            result = exc
        self.signals.done.emit(self.generation, result)


# ----------------------------------------------------------------- export
def table_rows(columns):
    """The particle table as shown: [(pid, [(n, rate) | None per column])]."""
    ids = sorted({int(i) for d in columns for i in d["ids"]})
    rows = []
    for pid in ids:
        cells = []
        for d in columns:
            one = PV.particle(d, pid)
            cells.append(None if one is None else (one["n"], one["rate"]))
        rows.append((pid, cells))
    return rows


def write_table_csv(path, columns, mode, link):
    """The particle table: one row per particle, burst count and rate (/s)
    per dataset; the first line says which result it is."""
    with open(path, "w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow([f"# {mode}；{link}"])
        header = ["particle"]
        for d in columns:
            header += [f"{d['dataset']} n_bursts", f"{d['dataset']} burst_rate_per_s"]
        writer.writerow(header)
        for pid, cells in table_rows(columns):
            line = [pid]
            for cell in cells:
                if cell is None:
                    line += ["", ""]
                else:
                    line += [int(cell[0]), "" if cell[1] is None else f"{cell[1]:.6g}"]
            writer.writerow(line)


def _image_tag(path, width=900):
    try:
        with open(path, "rb") as stream:
            data = base64.b64encode(stream.read()).decode("ascii")
    except OSError:
        return ""
    return (f"<figure><img alt='{html.escape(os.path.basename(path))}' style='max-width:{width}px;"
            f"width:100%' src='data:image/png;base64,{data}'><figcaption>"
            f"{html.escape(path)}</figcaption></figure>")


def report_html(context):
    """A self-contained HTML summary of what the page shows (D-067):
    experiment, which result (formal or preview), the link state, one row per
    dataset, the particle table and the saved figures."""
    e = html.escape
    rows = "".join(
        "<tr>" + "".join(f"<td>{e(str(v))}</td>" for v in row) + "</tr>"
        for row in context["summary"])
    head = "".join(f"<th>{e(h)}</th>" for h in context["summary_head"])
    p_head = "".join(f"<th>{e(h)}</th>" for h in context["table_head"])
    p_rows = "".join(
        "<tr>" + "".join(f"<td>{e(str(v))}</td>" for v in row) + "</tr>"
        for row in context["table"])
    figures = "".join(f"<h3>{e(title)}</h3>{_image_tag(path)}"
                      for title, path in context["figures"])
    missing = ("<p class='warn'>没有颗粒动力学（4）结果：" + e("；".join(context["missing"]))
               + "</p>") if context["missing"] else ""
    return f"""<!DOCTYPE html>
<html lang="zh"><head><meta charset="utf-8"><title>SAFI 颗粒动力学结果 · {e(context['project'])}</title>
<style>
body{{font-family:'Microsoft YaHei','Noto Sans SC',sans-serif;margin:24px;color:#172033;max-width:1100px}}
h1{{font-size:20px}} h2{{font-size:16px;margin-top:28px}} h3{{font-size:13px}}
table{{border-collapse:collapse;font-size:12px}} th,td{{border:1px solid #dde3ea;padding:4px 8px;text-align:right}}
th{{background:#f5f7fa}} td:first-child,th:first-child{{text-align:left}}
.note{{color:#546579;font-size:12px}} .warn{{color:#a65d00}} .ok{{color:#008c95}}
figcaption{{color:#8592a3;font-size:11px}}
</style></head><body>
<h1>颗粒动力学结果 · {e(context['project'])}</h1>
<p class="note">{e(context['src'])}<br>输出目录 {e(context['out'])}<br>生成于 {e(context['made'])}，SAFI 结果页（D-067）；数字读自各步骤的产物。</p>
<p class="{'warn' if context['explore'] else 'ok'}">{e(context['mode'])}</p>
<p class="{'ok' if context['linked'] else 'warn'}">{e(context['link'])}</p>
{missing}
<h2>各数据集（颗粒动力学（4））</h2>
<table><tr>{head}</tr>{rows}</table>
<h2>颗粒</h2><p class="note">{e(context['table_note'])}</p>
<table><tr>{p_head}</tr>{p_rows}</table>
<h2>图</h2>{figures or "<p class='note'>没有已保存的图。</p>"}
</body></html>
"""


# ----------------------------------------------------------------- pieces
class SectionColumn(QFrame):
    """The left column: the result sections and two tools."""

    chosen = Signal(str)
    collapse_clicked = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("WbSideLeft")
        self.collapsed = False
        self.buttons = {}
        self.group = QButtonGroup(self)
        self.group.setExclusive(True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 12, 8, 10)
        layout.setSpacing(4)
        self.caption = W.label("结果", "WbCaption")
        layout.addWidget(self.caption)
        for key, name, _icon, scripts in SECTIONS:
            button = ItemButton(name)
            button.setCheckable(scripts is not None)
            if scripts is not None:
                self.group.addButton(button)
            button.clicked.connect(lambda _c=False, k=key: self.chosen.emit(k))
            self.buttons[key] = button
            layout.addWidget(button)
        layout.addStretch(1)
        self.collapse_button = QPushButton()
        self.collapse_button.setObjectName("WbItem")
        self.collapse_button.setCursor(Qt.PointingHandCursor)
        self.collapse_button.clicked.connect(self.collapse_clicked.emit)
        layout.addWidget(self.collapse_button)
        self.states = {}
        self.colour()

    def colour(self):
        ink = W.PALETTE["text_dim"]
        self.collapse_button.setIcon(icons.icon("expand" if self.collapsed else "collapse", ink))
        self.collapse_button.setText("" if self.collapsed else "收起左栏")
        self.collapse_button.setToolTip("展开左栏" if self.collapsed else "收起左栏（只留图标）")
        self.collapse_button.setAccessibleName(self.collapse_button.toolTip())
        self.set_states(self.states)

    def set_collapsed(self, on):
        self.collapsed = bool(on)
        self.caption.setVisible(not on)
        for button in self.buttons.values():
            button.set_collapsed(on)
        self.colour()

    def select(self, key):
        if key in self.buttons and self.buttons[key].isCheckable():
            self.buttons[key].setChecked(True)

    def set_states(self, states):
        """``states``: {script: (text, tone, tip)} from Model.step_states()."""
        self.states = dict(states or {})
        p = W.PALETTE
        tips = {"qc": "打开质量检查窗口：各数据集的检测质量、事件数与图",
                "runs": "打开运行页：每一步的状态与上次运行的记录",
                "export": "导出颗粒表、所选颗粒的 burst、HTML 报告，列出结果文件"}
        for key, name, icon_name, scripts in SECTIONS:
            button = self.buttons[key]
            found = [self.states.get(s, ("未运行", "", "")) for s in scripts or ()]
            tones = {tone for _t, tone, _tip in found}
            ink = p["err"] if "err" in tones else p["warn"] if "warn" in tones else p["text_dim"]
            button.set_icon(icons.icon(icon_name, ink), 18)
            tip = tips.get(key) or "\n".join(
                f"{STEP_NAMES.get(s, s)}：{text}" + (f"（{why}）" if why else "")
                for s, (text, _tone, why) in zip(scripts, found))
            # the state is in the icon's colour, the tooltip and the section's
            # own chip: a tag here cut the names off at the default width
            button.setToolTip(f"{name}\n{tip}")


class ParticleCanvas(ImageCanvas):
    """The shared canvas, where a click without a drag picks a particle."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._click = None
        self.setAccessibleName("颗粒图：点颗粒看详情；滚轮缩放，拖动移动，F 适应窗口")

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton and self.mode == "pan":
            self._click = (event.position(), self.fitted)
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        super().mouseReleaseEvent(event)
        if self.mode == "pan" and event.button() == Qt.LeftButton and self._click is not None:
            start, fitted = self._click
            self._click = None
            if (event.position() - start).manhattanLength() < 6:
                self.fitted = fitted              # a click is not a pan
                p = self.mapToScene(event.position().toPoint())
                self.picked.emit(p.x() - 0.5, p.y() - 0.5)


class Kpi(QFrame):
    def __init__(self, name, parent=None):
        super().__init__(parent)
        self.setObjectName("RsKpi")
        column = QVBoxLayout(self)
        column.setContentsMargins(10, 8, 10, 8)
        column.setSpacing(2)
        self.name = W.label(name, "RsKpiName")
        self.value = W.label("—", "RsKpiValue")
        self.value.setTextInteractionFlags(Qt.TextSelectableByMouse)
        column.addWidget(self.name)
        column.addWidget(self.value)

    def set_value(self, text, tip=""):
        self.value.setText(text)
        self.setToolTip(tip)


class _Chart(QWidget):
    """A small chart painted in the theme's colours."""

    def __init__(self, height, name, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(height)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setFixedHeight(height)
        self.setAccessibleName(name)
        self.empty_text = ""

    def _font(self, painter, size=8.5):
        font = QFont(self.font())
        font.setPointSizeF(size)
        painter.setFont(font)

    def _empty(self, painter):
        painter.setPen(QColor(W.PALETTE["text_hint"]))
        self._font(painter, 9)
        painter.drawText(self.rect(), Qt.AlignCenter | Qt.TextWordWrap, self.empty_text)


class RasterChart(_Chart):
    """When each burst of the particle starts, one row per dataset."""

    ROW = 21
    LEFT = 78

    def __init__(self, parent=None):
        super().__init__(self.ROW + 22, "各数据集 burst 起点时间", parent)
        self.rows = []
        self.span = 0.0

    def set_rows(self, rows, span):
        """``rows``: [(name, starts_s, control, faded)]; ``span``: seconds."""
        self.rows = list(rows)
        self.span = float(span or 0.0)
        self.empty_text = "没有可画的数据集"
        self.setFixedHeight(max(1, len(self.rows)) * self.ROW + 22)
        self.update()

    def paintEvent(self, _event):
        p = W.PALETTE
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, False)
        if not self.rows or self.span <= 0:
            self._empty(painter)
            return
        width = self.width() - self.LEFT - 4
        self._font(painter)
        metrics = painter.fontMetrics()
        for i, (name, starts, control, faded) in enumerate(self.rows):
            y = 4 + i * self.ROW
            painter.setPen(QColor(p["text_dim"]))
            painter.drawText(QRectF(0, y, self.LEFT - 8, 14), Qt.AlignLeft | Qt.AlignVCenter,
                             metrics.elidedText(name, Qt.ElideRight, self.LEFT - 8))
            colour = QColor(p["text_faint"] if control else p["accent"])
            if faded:
                colour.setAlphaF(0.35)
            for start in np.asarray(starts, float):
                x = self.LEFT + width * min(max(start / self.span, 0.0), 1.0)
                painter.fillRect(QRectF(x, y, 1.6, 14), colour)
            if not len(starts):
                painter.setPen(QColor(p["text_hint"]))
                painter.drawText(QRectF(self.LEFT, y, width, 14), Qt.AlignLeft | Qt.AlignVCenter,
                                 "没有 burst")
        base = 4 + len(self.rows) * self.ROW
        painter.fillRect(QRectF(self.LEFT, base - 3, width, 1), QColor(p["border"]))
        painter.setPen(QColor(p["text_hint"]))
        painter.drawText(QRectF(self.LEFT, base, 60, 14), Qt.AlignLeft | Qt.AlignTop, "0 s")
        painter.drawText(QRectF(self.LEFT + width - 80, base, 80, 14), Qt.AlignRight | Qt.AlignTop,
                         f"{self.span:.0f} s")


class WaitChart(_Chart):
    """The particle's waiting times between bursts."""

    BINS = 18

    def __init__(self, parent=None):
        super().__init__(96, "等待时间直方图", parent)
        self.counts = np.zeros(0)
        self.top = 0.0
        self.n = 0

    def set_values(self, values):
        values = np.asarray(values, float)
        values = values[np.isfinite(values)]
        self.n = len(values)
        self.empty_text = "少于 2 个 burst，没有等待时间"
        if len(values):
            self.top = float(np.percentile(values, 97)) if len(values) > 5 else float(values.max())
            self.top = self.top or float(values.max()) or 1.0
            self.counts, _edges = np.histogram(np.clip(values, 0, self.top), bins=self.BINS,
                                               range=(0, self.top))
        else:
            self.counts, self.top = np.zeros(0), 0.0
        self.update()

    def paintEvent(self, _event):
        p = W.PALETTE
        painter = QPainter(self)
        if not self.n:
            self._empty(painter)
            return
        plot = QRectF(0, 14, self.width(), self.height() - 30)
        step = plot.width() / self.BINS
        peak = max(1, int(self.counts.max()))
        for i, count in enumerate(self.counts):
            h = plot.height() * count / peak
            painter.fillRect(QRectF(plot.left() + i * step + 1, plot.bottom() - max(h, 1 if count else 0),
                                    max(1.0, step - 2), max(h, 1 if count else 0)),
                             QColor(p["accent"]))
        painter.fillRect(QRectF(plot.left(), plot.bottom(), plot.width(), 1), QColor(p["border"]))
        self._font(painter)
        painter.setPen(QColor(p["text_hint"]))
        painter.drawText(QRectF(0, plot.bottom() + 2, 60, 14), Qt.AlignLeft | Qt.AlignTop, "0 s")
        painter.drawText(QRectF(self.width() - 90, plot.bottom() + 2, 90, 14),
                         Qt.AlignRight | Qt.AlignTop, f"{self.top:.1f} s")
        painter.drawText(QRectF(self.width() - 140, 0, 140, 12), Qt.AlignRight | Qt.AlignTop,
                         f"n = {self.n}")


class RateChart(_Chart):
    """The particle's rate against concentration; squares are controls, the
    dashed line 浓度拟合（5a）'s saved fit when it belongs to these results."""

    def __init__(self, parent=None):
        super().__init__(132, "速率随浓度，方块为对照", parent)
        self.points = []
        self.curve = None

    def set_points(self, points, curve=None):
        """``points``: [(conc_nM, rate, control, name)]; ``curve``: one
        particle's saved fit (safi_particle_view.fit_for) or None."""
        self.points = [pt for pt in points if pt[0] is not None and pt[1] is not None]
        self.curve = curve
        self.empty_text = "数据集没有填浓度，画不出速率随浓度"
        self.update()

    def paintEvent(self, _event):
        p = W.PALETTE
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        if not self.points:
            self._empty(painter)
            return
        plot = QRectF(40, 8, self.width() - 48, self.height() - 30)
        cmax = max(pt[0] for pt in self.points) or 1.0
        rmax = max(pt[1] for pt in self.points)
        xs = np.linspace(0, cmax, 60)
        fitted = PV.langmuir(xs, self.curve) if self.curve else None
        if fitted is not None and np.all(np.isfinite(fitted)):
            rmax = max(rmax, float(np.max(fitted)))
        rmax = rmax * 1.15 or 1.0

        def at(c, r):
            return QPointF(plot.left() + plot.width() * c / (cmax * 1.04),
                           plot.bottom() - plot.height() * r / rmax)
        painter.fillRect(QRectF(plot.left(), plot.bottom(), plot.width(), 1), QColor(p["border"]))
        painter.fillRect(QRectF(plot.left(), plot.top(), 1, plot.height()), QColor(p["border"]))
        if fitted is not None and np.all(np.isfinite(fitted)):
            pen = QPen(QColor(p["select"]), 1.6, Qt.DashLine)
            painter.setPen(pen)
            for a, b in zip(range(len(xs) - 1), range(1, len(xs))):
                painter.drawLine(at(xs[a], fitted[a]), at(xs[b], fitted[b]))
        samples = sorted((pt for pt in self.points if not pt[2]), key=lambda pt: pt[0])
        if len(samples) > 1 and not self.curve:
            painter.setPen(QPen(QColor(p["accent"]), 1))
            for a, b in zip(samples, samples[1:]):
                painter.drawLine(at(a[0], a[1]), at(b[0], b[1]))
        for conc, rate, control, _name in self.points:
            centre = at(conc, rate)
            if control:
                painter.setPen(Qt.NoPen)
                painter.setBrush(QColor(p["text_dim"]))
                painter.drawRect(QRectF(centre.x() - 4, centre.y() - 4, 8, 8))
            else:
                painter.setPen(Qt.NoPen)
                painter.setBrush(QColor(p["accent"]))
                painter.drawEllipse(centre, 5, 5)
        self._font(painter)
        painter.setPen(QColor(p["text_hint"]))
        painter.drawText(QRectF(0, 0, 38, 14), Qt.AlignRight | Qt.AlignTop, f"{rmax:.2g}")
        painter.drawText(QRectF(0, plot.bottom() - 7, 36, 14), Qt.AlignRight | Qt.AlignVCenter, "0")
        painter.drawText(QRectF(plot.right() - 120, plot.bottom() + 4, 120, 14),
                         Qt.AlignRight | Qt.AlignTop, f"{cmax:g} nM")
        painter.drawText(QRectF(plot.left() + 4, plot.top(), 120, 14), Qt.AlignLeft | Qt.AlignTop,
                         "速率 /s")


class ScaledImage(QLabel):
    """A saved figure, scaled to the width it has, never cropped."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.source = None
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumWidth(1)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)

    def set_path(self, path):
        pixmap = QPixmap(path) if path else QPixmap()
        self.source = pixmap if not pixmap.isNull() else None
        if self.source is None:
            self.setText("图读不出来")
        self._scale()

    def _scale(self):
        if self.source is None:
            return
        ratio = self.devicePixelRatioF()
        width = max(1, self.width())
        height = int(width * self.source.height() / max(1, self.source.width()))
        scaled = self.source.scaled(QSize(width, height) * ratio, Qt.KeepAspectRatio,
                                    Qt.SmoothTransformation)
        scaled.setDevicePixelRatio(ratio)
        super().setPixmap(scaled)
        self.setFixedHeight(height)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.source is not None and event.size().width() != event.oldSize().width():
            self._scale()


class FigureBox(QFrame):
    """One saved figure: title, where it is, 放大查看 / 打开所在文件夹."""

    def __init__(self, title, path, on_zoom, parent=None):
        super().__init__(parent)
        self.setObjectName("RsFigure")
        self.path = path
        column = QVBoxLayout(self)
        column.setContentsMargins(14, 10, 14, 12)
        column.setSpacing(8)
        head = QHBoxLayout()
        head.setSpacing(10)
        head.addWidget(W.label(title, "ExSectionSmall"))
        stamp = W.label(f"{when(os.path.getmtime(path))} · {os.path.basename(path)}", "ExNote")
        stamp.setToolTip(path)
        head.addWidget(stamp, 1)
        self.zoom = W.button("放大查看", on_click=lambda: on_zoom([path]),
                             tip="在出图窗口里看（有可缩放版本时可缩放、取数据点）")
        self.folder = W.button("打开所在文件夹", "Ghost", lambda: _open_folder(path))
        head.addWidget(self.zoom)
        head.addWidget(self.folder)
        column.addLayout(head)
        self.image = ScaledImage()
        self.image.set_path(path)
        column.addWidget(self.image)


def _open_folder(path):
    folder = path if os.path.isdir(path) else os.path.dirname(path)
    if os.path.isdir(folder) and hasattr(os, "startfile"):
        os.startfile(folder)  # noqa: S606 - Windows only, intentional


class SortItem(QTableWidgetItem):
    """A cell that sorts by its number, not its text."""

    def __lt__(self, other):
        a, b = self.data(Qt.UserRole), other.data(Qt.UserRole)
        if a is None or b is None:
            return (a is None) > (b is None)
        return a < b


def _section(title, note=""):
    box = QHBoxLayout()
    box.setSpacing(10)
    box.addWidget(W.label(title, "ExSection"))
    note_label = W.label(note, "ExSub")
    box.addWidget(note_label, 1)
    return box, note_label


def _clear(layout):
    while layout.count():
        item = layout.takeAt(0)
        widget = item.widget()
        if widget is not None:
            widget.setParent(None)
            widget.deleteLater()
        elif item.layout() is not None:
            _clear(item.layout())


# ------------------------------------------------------------------- page
class ResultsPage(QWidget):
    workspace_requested = Signal(str)
    mode_changed = Signal(bool)              # True: quick (the panel's basic mode)
    qc_requested = Signal()
    runs_requested = Signal()
    page_requested = Signal(str)             # a classic page: "analysis", "particles"
    figures_requested = Signal(list)
    show_in_image = Signal(str, float, float)   # dataset, col, row (0-based pixels)
    output_requested = Signal()
    classic_browser_requested = Signal()

    def __init__(self, model, settings=None, menu=None, parent=None):
        super().__init__(parent)
        self.setObjectName("ResultsPage")
        self.model = model
        self.active = False
        self.cfg = {}
        self.result = None                 # load_all's, for the context it was read in
        self.loaded_key = None
        self.loading_key = None
        self.generation = 0
        self.formal = []
        self.datasets = []
        self.mode = PV.FORMAL
        self.radius_used = None
        self.map_name = ""
        self.selected = None
        self.link_state, self.link_text = "single", ""
        self.section = "particles"
        self.quick = False
        self.particle_items = []
        self.label_items = []
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(1)
        self.signals = _Signals()
        self.signals.done.connect(self._loaded)
        self.watch = QTimer(self)
        self.watch.setInterval(WATCH_MS)
        self.watch.timeout.connect(self.reload_if_changed)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        self.header = WorkspaceHeader("结果", menu)
        self.header.workspace_requested.connect(self.workspace_requested.emit)
        self.header.mode_changed.connect(self.mode_changed.emit)
        self.header.add_control(self._mode_switch())
        outer.addWidget(self.header)
        self.left = SectionColumn()
        self.left.chosen.connect(self._section_chosen)
        self.centre = self._centre()
        self.right = self._right()
        self.panels = SidePanels(self.left, self.centre, self.right, settings=settings,
                                 key="results")
        self.left.collapse_clicked.connect(self.panels.toggle_left)
        self.panels.changed.connect(self._columns_changed)
        outer.addWidget(self.panels, 1)
        outer.addWidget(self._footer())
        self.left.select(self.section)
        self._show_section()
        self._show_selection()

    # ------------------------------------------------------------ layout
    def _mode_switch(self):
        box = QFrame()
        box.setObjectName("WbModeBox")
        box.setFixedHeight(34)
        row = QHBoxLayout(box)
        row.setContentsMargins(3, 3, 3, 3)
        row.setSpacing(2)
        group = QButtonGroup(box)
        self.formal_button = QPushButton("正式结果")
        self.explore_button = QPushButton("参数探索")
        for button, mode in ((self.formal_button, PV.FORMAL), (self.explore_button, PV.EXPLORE)):
            button.setObjectName("WbMode")
            button.setCheckable(True)
            button.setCursor(Qt.PointingHandCursor)
            group.addButton(button)
            row.addWidget(button)
            button.clicked.connect(lambda _c=False, m=mode: self.set_mode(m))
        self.formal_button.setToolTip("burst 数与速率是颗粒动力学（4）保存的结果，归属用它记录的参数")
        self.explore_button.setToolTip("临时改颗粒归属半径（particle_nm）重新归属 burst 的预览，"
                                       "不改面板、不改颗粒动力学（4）的结果")
        self.formal_button.setChecked(True)
        self.mode_box = box
        return box

    def _centre(self):
        self.stack = QStackedWidget()
        self.pages = {}
        self.pages["empty"] = self._message_page()
        self.pages["particles"] = self._particles_page()
        self.pages["kinetics"] = self._kinetics_page()
        self.pages["fit"] = self._figures_page("fit")
        self.pages["corr"] = self._figures_page("corr")
        self.pages["export"] = self._export_page()
        for page in self.pages.values():
            self.stack.addWidget(page)
        return self.stack

    def _message_page(self):
        page = QWidget()
        page.setObjectName("ExBody")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(24, 20, 24, 20)
        layout.setSpacing(14)
        layout.addStretch(1)
        self.empty_icon = QLabel()
        self.empty_icon.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.empty_icon)
        self.empty_title = W.label("", "ExTitle")
        self.empty_title.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.empty_title)
        self.empty_text = W.label("", "ExSub", wrap=True)
        self.empty_text.setAlignment(Qt.AlignCenter)
        self.empty_text.setFixedWidth(480)
        layout.addWidget(self.empty_text, 0, Qt.AlignHCenter)
        self.empty_go = W.button("", "Primary", self._empty_action)
        self.empty_params = W.button("颗粒动力学参数…", on_click=lambda: self.page_requested.emit(
            "analysis"), tip="原来的动力学与统计页：颗粒归属半径（particle_nm）等参数")
        layout.addLayout(W.row(None, self.empty_go, self.empty_params, None, spacing=10))
        layout.addStretch(2)
        self.empty_kind = ""
        return page

    def _particles_page(self):
        page = QWidget()
        page.setObjectName("ExBody")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(16, 14, 16, 12)
        layout.setSpacing(10)
        # which result this is and whether one id is one particle
        self.link_bar = QFrame()
        self.link_bar.setObjectName("ExAlertOk")
        link = QHBoxLayout(self.link_bar)
        link.setContentsMargins(14, 9, 12, 9)
        link.setSpacing(10)
        self.link_mark = W.label("✓", "ExAlertText")
        self.link_label = W.label("", "ExAlertText", wrap=True)
        self.link_check = QCheckBox("按编号跨数据集对应（自己确认后勾）")
        self.link_check.setToolTip("只有旧产物（没记下颗粒主表）时可选：确认各数据集用的是同一张主表再勾")
        self.link_check.toggled.connect(lambda _on: self._relink())
        link.addWidget(self.link_mark, 0, Qt.AlignTop)
        link.addWidget(self.link_label, 1)
        link.addWidget(self.link_check)
        layout.addWidget(self.link_bar)
        self.explore_bar = QFrame()
        self.explore_bar.setObjectName("ExAlertWarn")
        bar = QHBoxLayout(self.explore_bar)
        bar.setContentsMargins(14, 8, 12, 8)
        bar.setSpacing(10)
        bar.addWidget(W.label("参数探索", "RsExploreTitle"))
        self.explore_text = W.label("按临时半径重新归属 burst 的预览，不是颗粒动力学（4）的结果；"
                                    "要正式结果请改参数后重跑颗粒动力学（4）。", "ExAlertText", wrap=True)
        bar.addWidget(self.explore_text, 1)
        bar.addWidget(W.label("颗粒归属半径（particle_nm）", "ExAlertText"))
        self.radius_edit = QLineEdit()
        self.radius_edit.setFixedWidth(70)
        self.radius_edit.setAlignment(Qt.AlignRight)
        self.radius_edit.setAccessibleName("颗粒归属半径（nm）")
        self.radius_edit.returnPressed.connect(self.recompute)
        bar.addWidget(self.radius_edit)
        bar.addWidget(W.label("nm", "ExAlertText"))
        self.recompute_button = W.button("重算预览", on_click=self.recompute)
        bar.addWidget(self.recompute_button)
        self.explore_bar.hide()
        layout.addWidget(self.explore_bar)

        tools = QHBoxLayout()
        tools.setSpacing(6)
        tools.addWidget(W.label("底图", "FieldLabel"))
        self.map_box = QComboBox()
        self.map_box.setMinimumWidth(170)
        self.map_box.setToolTip("画在图上的数据集；表的其他列与右侧的图跟随它的颗粒")
        self.map_box.currentIndexChanged.connect(self._map_chosen)
        tools.addWidget(self.map_box)
        tools.addSpacing(8)
        self.show_density = QCheckBox("活性密度")
        self.show_labels = QCheckBox("编号")
        self.show_bursts = QCheckBox("所选颗粒的 burst")
        for box, tip in ((self.show_density, "事件筛选（1c）的事件密度图（对数色标）"),
                         (self.show_labels, "颗粒编号（颗粒多时放大后才写）"),
                         (self.show_bursts, "所选颗粒在这个数据集里的 burst 位置")):
            box.setChecked(True)
            box.setToolTip(tip)
            box.toggled.connect(lambda _on: self._layers_toggled())
            tools.addWidget(box)
        tools.addStretch(1)
        self.tool_buttons = {}
        for key, tip, call in (
                ("fit", "适应窗口（F）", lambda: self.canvas.fit()),
                ("zoom_in", "放大", lambda: self.canvas.zoom_by(1.25)),
                ("zoom_out", "缩小", lambda: self.canvas.zoom_by(0.8)),
                ("export", "导出当前视图（PNG）…", self.export_view),
                ("refresh", "重新读取结果", lambda: self.reload_if_changed(force=True))):
            button = QToolButton()
            button.setObjectName("WbTool")
            button.setToolTip(tip)
            button.setAccessibleName(tip)
            button.setIconSize(QSize(18, 18))
            button.clicked.connect(call)
            self.tool_buttons[key] = button
            tools.addWidget(button)
        more = QToolButton()
        more.setObjectName("WbTool")
        more.setToolTip("更多")
        more.setAccessibleName("更多")
        more.setPopupMode(QToolButton.InstantPopup)
        menu = QMenu(more)
        menu.addAction("原来的颗粒浏览窗口…", self.classic_browser_requested.emit)
        menu.addAction("颗粒动力学参数…", lambda: self.page_requested.emit("analysis"))
        menu.addAction("颗粒与配准（主表）…", lambda: self.page_requested.emit("particles"))
        more.setMenu(menu)
        self.tool_buttons["more"] = more
        tools.addWidget(more)
        self.details_button = W.button("详情", on_click=lambda: self.panels.toggle_drawer(True),
                                       tip="打开所选颗粒的详情")
        self.details_button.hide()
        tools.addWidget(self.details_button)
        layout.addLayout(tools)

        split = QSplitter(Qt.Vertical)
        split.setChildrenCollapsible(False)
        holder = QWidget()
        holder_layout = QVBoxLayout(holder)
        holder_layout.setContentsMargins(0, 0, 0, 0)
        self.canvas = ParticleCanvas()
        self.canvas.setMinimumHeight(180)
        self.canvas.picked.connect(self._picked)
        self.canvas.zoomed.connect(self._update_labels)
        holder_layout.addWidget(self.canvas)
        self.caption = QLabel(self.canvas)
        self.caption.setObjectName("RsCaption")
        self.caption.move(12, 12)
        self.density_layer = Layer("density", "活性密度", "#ff9d3d", 0.9, True, 1)
        self.canvas.add_layer(self.density_layer, pixmap_item(QPixmap()))
        self.burst_layer = Layer("bursts", "所选颗粒的 burst", BURSTS, 1.0, True, 6)
        self.canvas.add_layer(self.burst_layer, PointsItem(BURSTS))
        split.addWidget(holder)

        table_box = QWidget()
        table_layout = QVBoxLayout(table_box)
        table_layout.setContentsMargins(0, 6, 0, 0)
        table_layout.setSpacing(6)
        head, self.table_note = _section("颗粒")
        table_layout.addLayout(head)
        self.table = QTableWidget(0, 1)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setAlternatingRowColors(False)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.itemSelectionChanged.connect(self._table_selected)
        table_layout.addWidget(self.table, 1)
        split.addWidget(table_box)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        self.split = split
        layout.addWidget(split, 1)
        return page

    def _scroll_page(self):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setObjectName("ExScroll")
        body = QWidget()
        body.setObjectName("ExBody")
        layout = QVBoxLayout(body)
        layout.setContentsMargins(24, 20, 24, 20)
        layout.setSpacing(14)
        scroll.setWidget(body)
        return scroll, layout

    def _kinetics_page(self):
        scroll, layout = self._scroll_page()
        head, self.kin_note = _section("颗粒动力学（4）")
        self.kin_chip = chip("", "")
        head.insertWidget(1, self.kin_chip, 0, Qt.AlignVCenter)
        layout.addLayout(head)
        self.kin_table = QTableWidget(0, 0)
        self.kin_table.verticalHeader().setVisible(False)
        self.kin_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.kin_table.setSelectionMode(QAbstractItemView.NoSelection)
        self.kin_table.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.kin_table.setWordWrap(False)
        layout.addWidget(self.kin_table)
        self.kin_missing = W.label("", "ExStateWarn", wrap=True)
        layout.addWidget(self.kin_missing)
        self.kin_figures = QVBoxLayout()
        self.kin_figures.setSpacing(14)
        layout.addLayout(self.kin_figures)
        layout.addStretch(1)
        return scroll

    def _figures_page(self, key):
        scroll, layout = self._scroll_page()
        title = "浓度拟合（5a）" if key == "fit" else "相关分析（5b / 5c）"
        head, note = _section(title)
        chips = QHBoxLayout()
        chips.setSpacing(6)
        head.insertLayout(1, chips)
        layout.addLayout(head)
        alerts = QVBoxLayout()
        alerts.setSpacing(8)
        layout.addLayout(alerts)
        figures = QVBoxLayout()
        figures.setSpacing(14)
        layout.addLayout(figures)
        empty = W.label("", "ExSub", wrap=True)
        layout.addWidget(empty)
        go = W.button("去运行（运行页）", on_click=self.runs_requested.emit,
                      tip="在运行页勾选这一步再运行")
        layout.addLayout(W.row(go, None))
        layout.addStretch(1)
        setattr(self, f"{key}_parts", {"note": note, "chips": chips, "alerts": alerts,
                                       "figures": figures, "empty": empty, "go": go})
        return scroll

    def _export_page(self):
        scroll, layout = self._scroll_page()
        head, self.export_note = _section("导出", "只写到你选的位置；实验目录里的产物不改")
        layout.addLayout(head)
        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(10)
        self.export_buttons = {}
        for row_index, (key, text, note, call) in enumerate((
                ("table", "导出颗粒表（CSV）…", "表里每个颗粒在各数据集的 burst 数与速率；第一行写明是正式结果还是预览",
                 self.export_table),
                ("particle", "导出所选颗粒的 burst（CSV）…", "所选颗粒每个 burst 的数据集、起始帧、帧数、时间与位置",
                 self.export_particle),
                ("report", "生成报告（HTML）…", "一份自带图的网页：各数据集的颗粒动力学（4）摘要、颗粒表与已保存的图",
                 self.export_report),
                ("folder", "打开输出目录", "在资源管理器里打开输出目录", self.output_requested.emit))):
            button = W.button(text, "Primary" if key == "report" else "", call)
            self.export_buttons[key] = button
            grid.addWidget(button, row_index, 0)
            grid.addWidget(W.label(note, "ExSub", wrap=True), row_index, 1)
        grid.setColumnStretch(1, 1)
        layout.addLayout(grid)
        layout.addSpacing(6)
        layout.addWidget(W.label("结果文件", "ExSectionSmall"))
        self.file_list = W.label("", "ExFactValue", wrap=True)
        self.file_list.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.file_list)
        layout.addStretch(1)
        return scroll

    def _right(self):
        column = QFrame()
        column.setObjectName("WbSideRight")
        layout = QVBoxLayout(column)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        head = QWidget()
        top = QVBoxLayout(head)
        top.setContentsMargins(16, 14, 16, 10)
        top.setSpacing(4)
        caption = QHBoxLayout()
        self.sel_caption = W.label("所选颗粒 · 正式结果", "ExSub")
        caption.addWidget(self.sel_caption)
        caption.addStretch(1)
        self.drawer_close = W.button("收起", "Ghost", lambda: self.panels.toggle_drawer(False),
                                     tip="收起详情抽屉")
        self.drawer_close.hide()
        caption.addWidget(self.drawer_close)
        top.addLayout(caption)
        names = QHBoxLayout()
        names.setSpacing(10)
        self.sel_name = W.label("—", "RsTitle")
        self.sel_where = ElidedLabel("", "ExSub")
        names.addWidget(self.sel_name)
        names.addWidget(self.sel_where, 1, Qt.AlignBottom)
        top.addLayout(names)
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
        self.no_selection = W.label("在表里选一行，或在图上点一个颗粒。", "ExNote", wrap=True)
        inner.addWidget(self.no_selection)
        self.detail = QWidget()
        detail = QVBoxLayout(self.detail)
        detail.setContentsMargins(0, 0, 0, 0)
        detail.setSpacing(14)
        kpis = QGridLayout()
        kpis.setSpacing(8)
        self.kpis = {key: Kpi(name) for key, name in (
            ("n", "burst 数"), ("rate", "速率"), ("off", "<τ_off>"))}
        for i, box in enumerate(self.kpis.values()):
            kpis.addWidget(box, 0, i)
        detail.addLayout(kpis)
        self.few_note = W.label("", "ExStateWarn", wrap=True)
        detail.addWidget(self.few_note)
        detail.addWidget(W.label("burst 起点（各数据集）", "RsChartTitle"))
        self.raster = RasterChart()
        detail.addWidget(self.raster)
        self.wait_title = W.label("等待时间 τ_off 分布", "RsChartTitle")
        detail.addWidget(self.wait_title)
        self.wait = WaitChart()
        detail.addWidget(self.wait)
        detail.addWidget(W.label("速率随浓度", "RsChartTitle"))
        self.rates = RateChart()
        detail.addWidget(self.rates)
        self.rate_note = W.label("", "ExNote", wrap=True)
        detail.addWidget(self.rate_note)
        self.provenance = W.label("", "ExNote", wrap=True)
        self.provenance.setTextInteractionFlags(Qt.TextSelectableByMouse)
        detail.addWidget(self.provenance)
        inner.addWidget(self.detail)
        inner.addStretch(1)
        scroll.setWidget(body)
        layout.addWidget(scroll, 1)
        foot = QWidget()
        actions = QHBoxLayout(foot)
        actions.setContentsMargins(16, 10, 16, 12)
        actions.setSpacing(8)
        self.view_button = W.button("在图像中查看", on_click=self._show_in_image,
                                    tip="在图像分析工作台打开这个数据集，圈出颗粒的位置")
        self.export_button = W.button("导出该颗粒…", "Primary", self.export_particle,
                                      tip="所选颗粒每个 burst 的数据集、帧、时间与位置（CSV）")
        actions.addWidget(self.view_button)
        actions.addWidget(self.export_button, 1)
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
        self.table_export = W.button("导出颗粒表…", on_click=self.export_table,
                                     tip="表里每个颗粒在各数据集的 burst 数与速率（CSV）")
        self.report_button = W.button("生成报告…", on_click=self.export_report,
                                      tip="自带图的 HTML 报告：摘要、颗粒表与已保存的图")
        row.addWidget(self.state, 0, Qt.AlignVCenter)
        row.addWidget(self.footnote, 1)
        row.addWidget(self.table_export)
        row.addWidget(self.report_button)
        return bar

    # ---------------------------------------------------------- columns
    def _columns_changed(self):
        _collapsed, _left, _right, drawer = self.panels.widths()
        self.details_button.setVisible(drawer)
        self.drawer_close.setVisible(drawer)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._columns_changed()

    # ------------------------------------------------------------- data
    def _key(self, cfg):
        try:
            states = self.model.step_states([s for s in STEP_NAMES])
        except Exception:                                  # noqa: BLE001
            states = {}
        return json.dumps([cfg, states], sort_keys=True, default=str)

    def reload_if_changed(self, force=False):
        """Read the products again when the experiment, its settings or a
        step's run record moved (or when asked)."""
        try:
            cfg = self.model.collect()
        except ValueError as exc:
            self.cfg = {}
            self._fill_states()
            self._show_empty("params", "参数有问题", str(exc))
            return
        key = self._key(cfg)
        self._fill_states()
        if not force and key in (self.loaded_key, self.loading_key):
            return
        self.cfg = cfg
        self.header.set_project(self.model.get("src"))
        if not cfg.get("datasets"):
            self.generation += 1
            self.loading_key = None
            self.loaded_key = key
            self._set_result(None)
            return
        self.generation += 1
        self.loading_key = key
        self.state.setText("读取中…")
        set_tone(self.state, "")
        self.pool.start(_Load(self.generation, dict(cfg), self.model.out_path(), self.signals))
        if self.result is None:
            self._show_section()

    def wait_for_load(self, msecs=60000):
        """For tests and screenshots: until the read in flight is shown."""
        end = time.time() + msecs / 1000.0
        while self.loading_key is not None and time.time() < end:
            self.pool.waitForDone(50)
            from PySide6.QtWidgets import QApplication
            QApplication.processEvents()

    def _loaded(self, generation, result):
        if generation != self.generation:
            return
        self.loaded_key, self.loading_key = self.loading_key, None
        if isinstance(result, Exception):
            self._show_empty("params", "读不出结果", f"{type(result).__name__}: {result}")
            self._fill_footer()
            return
        self.show_result(result)

    def show_result(self, result):
        """Show what load_all read (also the tests' way in)."""
        self._set_result(result)

    def _set_result(self, result):
        self.result = result
        self.formal = list((result or {}).get("datasets") or [])
        self.link_state, self.link_text = PV.link_status(self.formal)
        previous = self.map_name
        names = [d["dataset"] for d in self.formal]
        reference = str(self.cfg.get("reference_dataset") or self.cfg.get("signal") or "")
        self.map_name = (previous if previous in names else reference if reference in names
                         else names[0] if names else "")
        self.map_box.blockSignals(True)
        self.map_box.clear()
        for d in self.formal:
            self.map_box.addItem(self._label(d["dataset"]), d["dataset"])
        self.map_box.setCurrentIndex(max(0, names.index(self.map_name)) if self.map_name else -1)
        self.map_box.blockSignals(False)
        if self.formal and (self.radius_used is None or not self.radius_edit.text().strip()):
            self.radius_edit.setText(f"{self._map_formal()['radius_nm']:g}")
        self.link_check.blockSignals(True)
        self.link_check.setChecked(False)
        self.link_check.blockSignals(False)
        self._apply_mode(quiet=True)
        self._fill_kinetics()
        self._fill_figures()
        self._fill_export()
        self._fill_footer()
        self._show_section()

    def _info(self, name):
        """(concentration nM or None, control?) of a dataset."""
        names = list(self.cfg.get("datasets") or [])
        conc = None
        concs = list(self.cfg.get("concentrations") or [])
        if name in names and names.index(name) < len(concs):
            conc = concs[names.index(name)]
        row = next((r for r in self.model.dataset_rows if r.get("name") == name), {})
        if conc is None:
            conc = row.get("concentration_nm")
        try:
            conc = None if conc is None else float(conc)
        except (TypeError, ValueError):
            conc = None
        control = (row.get("role") == "control" or name == self.cfg.get("control")) \
            and name != self.cfg.get("signal")
        return conc, bool(control)

    def _label(self, name):
        conc, control = self._info(name)
        bits = [name]
        if conc is not None:
            bits.append(f"{conc:g} nM")
        if control:
            bits.append("对照")
        return " · ".join(bits)

    # ------------------------------------------------------------ modes
    def set_mode(self, mode):
        if mode == PV.EXPLORE and self.quick:
            mode = PV.FORMAL
        self.mode = mode
        (self.explore_button if mode == PV.EXPLORE else self.formal_button).setChecked(True)
        self._apply_mode()

    def recompute(self):
        if self.mode != PV.EXPLORE:
            self.set_mode(PV.EXPLORE)
            return
        self._apply_mode()

    def _apply_mode(self, quiet=False):
        explore = self.mode == PV.EXPLORE and bool(self.formal)
        self.explore_bar.setVisible(self.mode == PV.EXPLORE)
        if explore:
            try:
                radius = float(self.radius_edit.text())
                valid = radius > 0 and np.isfinite(radius)
            except ValueError:
                valid = False
            if not valid:
                # the last good radius (or step 4's), never formal numbers
                # under a preview's label
                radius = self.radius_used or self._map_formal()["radius_nm"]
            self.radius_used = radius
            self.datasets = [PV.explore(d, radius) for d in self.formal]
            self.explore_text.setText(
                (f"颗粒归属半径（particle_nm）要是正数（nm）；下面仍按 {radius:g} nm。" if not valid
                 else f"按 {radius:g} nm 重新归属 burst 的预览，不是颗粒动力学（4）的结果；"
                      "要正式结果请改参数后重跑颗粒动力学（4）。"))
        else:
            self.datasets = list(self.formal)
        self.sel_caption.setText("所选颗粒 · " + ("参数探索（预览）" if self.mode == PV.EXPLORE
                                                  else "正式结果"))
        self._relink(quiet=quiet)
        self._fill_footer()

    def linked(self):
        return self.link_state == "verified" or (
            self.link_state == "unverified" and self.link_check.isChecked())

    def _map_formal(self):
        return next((d for d in self.formal if d["dataset"] == self.map_name),
                    self.formal[0] if self.formal else None)

    def map_data(self):
        return next((d for d in self.datasets if d["dataset"] == self.map_name),
                    self.datasets[0] if self.datasets else None)

    def columns(self):
        """[(data, faded)] of the table, in dataset order."""
        here = self.map_data()
        if here is None:
            return []
        if self.linked() or len(self.datasets) < 2:
            return [(d, False) for d in self.datasets]
        if self.link_state == "unverified":
            return [(d, d is not here) for d in self.datasets]
        return [(here, False)]

    def shown(self):
        """The datasets the right column follows the particle in."""
        here = self.map_data()
        if here is None:
            return []
        return list(self.datasets) if self.linked() else [here]

    def _map_chosen(self, _index):
        name = self.map_box.currentData()
        if name and name != self.map_name:
            self.map_name = name
            self._relink()

    def _relink(self, quiet=False):
        self._fill_link()
        self._fill_table()
        self._draw_map()
        ids = {int(i) for d, _f in self.columns() for i in d["ids"]}
        if self.selected not in ids:
            self.selected = self._default_particle()
        self._select_row(self.selected)
        self._show_selection()
        self._draw_selection()

    def _default_particle(self):
        here = self.map_data()
        if here is None or not len(here["ids"]):
            return None
        counts = np.asarray(here.get("saved_counts", []), float)
        if self.mode == PV.FORMAL and len(counts) == len(here["ids"]) and len(counts):
            return int(here["ids"][int(np.argmax(counts))])
        owner = here["owner"]
        tally = np.bincount(owner[owner >= 0], minlength=len(here["ids"]))
        return int(here["ids"][int(np.argmax(tally))]) if len(tally) else int(here["ids"][0])

    # ------------------------------------------------------------- fill
    def _fill_link(self):
        n = len(self.formal)
        state = self.link_state
        if state == "verified":
            master = str(self.formal[0].get("master") or "")
            text = (f"{n} 个数据集用同一张颗粒主表（核验码 {master[:8]}），同一编号是同一个颗粒，"
                    "可以跨浓度比较。")
            tone = "ok"
        elif state == "single":
            text = "只有一个数据集有颗粒动力学（4）结果。" if n else "没有颗粒动力学（4）结果。"
            tone = "ok"
        elif state == "unverified":
            text = ("这些颗粒动力学（4）结果没有记下颗粒主表（D-064 之前的产物），无法核验同一编号在各数据集"
                    "是否同一颗粒；重跑颗粒动力学（4）后可核验。")
            tone = "warn"
        else:
            text = self.link_text + "；表与右侧只看底图数据集。"
            tone = "warn"
        self.link_bar.setObjectName("ExAlertOk" if tone == "ok" else "ExAlertWarn")
        self.link_mark.setText("✓" if tone == "ok" else "⚠")
        self.link_label.setText(text)
        self.link_label.setToolTip("\n".join(f"{d['dataset']}：{d.get('particle_source') or '—'}"
                                             for d in self.formal))
        self.link_check.setVisible(state == "unverified")
        for widget in (self.link_bar, self.link_mark, self.link_label):
            widget.style().unpolish(widget)
            widget.style().polish(widget)
        if self.linked() and len(self.datasets) > 1:
            note = ("同一行 = 同一个物理颗粒（主表已核验）" if state == "verified"
                    else "同一行按编号对应（你确认过，未核验）")
        elif state == "unverified":
            note = "只能按数据集分开看：编号在不同数据集是否同一颗粒未核验（其他数据集的列变淡）"
        elif state in ("different", "per-dataset"):
            note = f"只列底图数据集 {self.map_name} 的颗粒"
        else:
            note = ""
        self.table_note.setText(note)

    def _fill_table(self):
        columns = self.columns()
        self.table.blockSignals(True)
        self.table.setSortingEnabled(False)
        self.table.clear()
        self.table.setColumnCount(1 + len(columns))
        heads = ["颗粒"] + [f"{self._label(d['dataset'])}\nburst / 速率（/s）" for d, _f in columns]
        self.table.setHorizontalHeaderLabels(heads)
        rows = table_rows([d for d, _f in columns])
        self.table.setRowCount(len(rows))
        faint = QColor(W.PALETTE["text_faint"])
        for r, (pid, cells) in enumerate(rows):
            item = SortItem(pid_name(pid))
            item.setData(Qt.UserRole, int(pid))
            item.setTextAlignment(Qt.AlignLeft | Qt.AlignVCenter)
            self.table.setItem(r, 0, item)
            for c, (cell, (d, faded)) in enumerate(zip(cells, columns), 1):
                if cell is None:
                    item = SortItem("—")
                    item.setData(Qt.UserRole, -1)
                else:
                    n, rate = cell
                    item = SortItem(f"{n} / {rate_text(rate)}")
                    item.setData(Qt.UserRole, (int(n), -1.0 if rate is None else float(rate)))
                item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                if faded:
                    item.setForeground(faint)
                    item.setToolTip(f"{d['dataset']}：编号在这个数据集是否同一颗粒未核验")
                self.table.setItem(r, c, item)
        self.table.setSortingEnabled(True)
        self.table.sortByColumn(0, Qt.AscendingOrder)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        for c in range(1, self.table.columnCount()):
            header.setSectionResizeMode(c, QHeaderView.Stretch)
        self.table.blockSignals(False)

    def _select_row(self, pid):
        self.table.blockSignals(True)
        self.table.clearSelection()
        if pid is not None:
            for r in range(self.table.rowCount()):
                if self.table.item(r, 0).data(Qt.UserRole) == int(pid):
                    self.table.selectRow(r)
                    self.table.scrollToItem(self.table.item(r, 0))
                    break
        self.table.blockSignals(False)

    def _table_selected(self):
        items = self.table.selectedItems()
        if items:
            pid = self.table.item(items[0].row(), 0).data(Qt.UserRole)
            if pid != self.selected:
                self.select(pid, from_table=True)

    def select(self, pid, from_table=False):
        self.selected = None if pid is None else int(pid)
        if not from_table:
            self._select_row(self.selected)
        self._show_selection()
        self._draw_selection()

    def _picked(self, col, row):
        here = self.map_data()
        if here is None:
            return
        pid = PV.nearest(here, row, col, limit_px=3 * here["radius_nm"] / here["pixel_nm"])
        if pid is not None:
            self.select(pid)

    # ----------------------------------------------------------- canvas
    def _draw_map(self):
        scene = self.canvas.scene_
        for item in self.particle_items + self.label_items:
            scene.removeItem(item)
        self.particle_items, self.label_items = [], []
        here = self.map_data()
        layer = self.density_layer
        if here is None:
            layer.available = False
            layer.apply()
            self.burst_layer.available = False
            self.burst_layer.apply()
            self.caption.hide()
            return
        density = here.get("density")
        centres = np.asarray(here["centres"], float).reshape(-1, 2)
        shape = self._map_shape(here)
        if density is not None and np.ndim(density) == 2:
            density = np.asarray(density, float)[:shape[0], :shape[1]]
            shape = density.shape
            level = np.log1p(np.clip(np.asarray(density, float), 0, None))
            positive = level[level > 0]
            top = float(np.percentile(positive, 99.5)) if len(positive) else 1.0
            norm = np.clip(level / (top or 1.0), 0, 1)
            rgba = np.zeros(shape + (4,), np.uint8)
            rgba[..., :3] = hot(0.25 + 0.75 * norm)
            rgba[..., 3] = (np.sqrt(norm) * 235).astype(np.uint8)
            layer.item.setPixmap(pixmap_from_array(rgba))
            layer.available = True
        else:
            layer.item.setPixmap(QPixmap())
            layer.available = False
        layer.visible = self.show_density.isChecked()
        layer.apply()
        self.canvas.pixel_nm = here["pixel_nm"]
        self.canvas.set_shape(shape)
        r = here["radius_nm"] / here["pixel_nm"]
        pen = QPen(QColor(PARTICLE), 1.4, Qt.DashLine)
        pen.setCosmetic(True)
        font = QFont(self.font())
        font.setPointSizeF(9)
        for (row, col), pid in zip(centres, here["ids"]):
            ellipse = scene.addEllipse(QRectF(col + 0.5 - r, row + 0.5 - r, 2 * r, 2 * r), pen)
            ellipse.setZValue(4)
            ellipse.setData(0, int(pid))
            self.particle_items.append(ellipse)
            text = QGraphicsSimpleTextItem(pid_name(pid))
            text.setFont(font)
            text.setBrush(QColor(PARTICLE))
            text.setFlag(QGraphicsItem.ItemIgnoresTransformations, True)
            # beside the circle, a few screen pixels clear of it at any zoom
            text.setPos(col + 0.5 + r * 0.72, row + 0.5 - r * 0.72)
            text.setTransform(QTransform.fromTranslate(3, -text.boundingRect().height() + 2))
            text.setZValue(5)
            text.setData(0, int(pid))
            scene.addItem(text)
            self.label_items.append(text)
        what = "活性密度" if layer.available else "没有事件密度图（1c 产物读不出）"
        self.caption.setText(f"{self._label(here['dataset'])} · {what} · {len(centres)} 个颗粒"
                             "（点颗粒看详情）"
                             + (" · 参数探索" if self.mode == PV.EXPLORE else ""))
        self.caption.adjustSize()
        self.caption.show()
        self._update_labels()

    def _map_shape(self, here):
        """The movie's size in pixels: 1c's density grid is always 512 x 512
        (events clipped into it), so the scan's record of the movie decides
        what part of it is the field; without one, the part with data."""
        row = next((r for r in self.model.dataset_rows if r.get("name") == here["dataset"]), {})
        try:
            shape = row.get("shape")
            h, w = int(shape[-2]), int(shape[-1])
            if h > 0 and w > 0:
                return h, w
        except (TypeError, ValueError, IndexError):
            pass
        points = [np.asarray(here["centres"], float).reshape(-1, 2)]
        density = here.get("density")
        if density is not None and np.ndim(density) == 2 and np.any(density):
            points.append(np.argwhere(np.asarray(density) > 0).astype(float))
        if len(here["bursts"]):
            points.append(here["bursts"][:, [3, 2]] / here["pixel_nm"])
        allpts = np.concatenate(points) if points else np.zeros((0, 2))
        if not len(allpts):
            return (64, 64)
        top = np.ceil((allpts.max(axis=0) + 8) / 32.0) * 32
        return int(top[0]), int(top[1])

    def _draw_selection(self):
        here = self.map_data()
        pid = self.selected
        thin = QPen(QColor(PARTICLE), 1.4, Qt.DashLine)
        thin.setCosmetic(True)
        bold = QPen(QColor(SELECTED), 2.4)
        bold.setCosmetic(True)
        for item in self.particle_items:
            on = item.data(0) == pid
            item.setPen(bold if on else thin)
            item.setZValue(5 if on else 4)
        for item in self.label_items:
            item.setBrush(QColor(SELECTED if item.data(0) == pid else PARTICLE))
        self._update_labels()
        one = PV.particle(here, pid) if here is not None and pid is not None else None
        layer = self.burst_layer
        if one is not None and len(one["bursts"]):
            xy = one["bursts"][:, 2:4] / here["pixel_nm"] + 0.5
            layer.item.set_points(xy, self.canvas.image_rect())
            layer.available = True
        else:
            layer.item.set_points(np.zeros((0, 2)), self.canvas.image_rect())
            layer.available = False
        layer.visible = self.show_bursts.isChecked()
        layer.apply()

    def _update_labels(self):
        many = len(self.label_items) > LABEL_COUNT and self.canvas.scale_now() < LABEL_ZOOM
        on = self.show_labels.isChecked()
        for item in self.label_items:
            item.setVisible(on and (not many or item.data(0) == self.selected))

    def _layers_toggled(self):
        self.density_layer.visible = self.show_density.isChecked()
        self.density_layer.apply()
        self.burst_layer.visible = self.show_bursts.isChecked()
        self.burst_layer.apply()
        self._update_labels()

    def export_view(self):
        if self.map_data() is None:
            return
        out = self.model.out_path() or "."
        path, _ = QFileDialog.getSaveFileName(
            self, "导出当前视图", os.path.join(out, f"particles_{self.map_name}.png"), "PNG (*.png)")
        if path:
            self.canvas.viewport().grab().save(path, "PNG")

    # ------------------------------------------------------------ right
    def _show_selection(self):
        here = self.map_data()
        pid = self.selected
        one = PV.particle(here, pid) if here is not None and pid is not None else None
        self.detail.setVisible(one is not None)
        self.no_selection.setVisible(one is None)
        self.view_button.setEnabled(one is not None)
        self.export_button.setEnabled(pid is not None)
        if one is None:
            self.sel_name.setText("—")
            self.sel_where.setText("")
            self.no_selection.setText("在表里选一行，或在图上点一个颗粒。" if self.formal
                                      else "还没有颗粒动力学（4）结果。")
            return
        row, col = one["centre"]
        self.sel_name.setText(pid_name(pid))
        self.sel_where.setText(f"中心 ({col:.0f}, {row:.0f}) px · {self._label(here['dataset'])}")
        how = "颗粒动力学（4）保存的" if one["formal"] else "重新计算的"
        self.kpis["n"].set_value(str(one["n"]), f"{here['dataset']}：{one['n']} 个 burst（{how}）")
        self.kpis["rate"].set_value("—" if one["rate"] is None else f"{rate_text(one['rate'])} /s",
                                    f"{here['dataset']}：burst 数 / 影片时长（{how}）")
        off = one["tau_off"]
        self.kpis["off"].set_value(f"{off.mean():.1f} s" if len(off) else "—",
                                   "相邻两个 burst 之间（上一个结束到下一个开始）的平均等待时间")
        few = one["n"] < 3
        self.few_note.setText("少于 3 个 burst：颗粒动力学（4）不把它列入每颗粒统计" if few else "")
        self.few_note.setVisible(few)
        shown = self.shown()
        faded = {d["dataset"] for d, f in self.columns() if f}
        rows, span = [], 0.0
        for d in (self.datasets if self.link_state == "unverified" else shown):
            p = PV.particle(d, pid)
            if p is None:
                continue
            _conc, control = self._info(d["dataset"])
            rows.append((d["dataset"], p["start_s"], control,
                         d["dataset"] in faded and not self.linked()))
            span = max(span, float(d["duration"]))
        self.raster.set_rows(rows, span)
        self.wait.set_values(one["tau_off"])
        self.wait_title.setText(f"等待时间 τ_off 分布 · {here['dataset']}")
        points = []
        for d in shown:
            p = PV.particle(d, pid)
            conc, control = self._info(d["dataset"])
            if p is not None and p["rate"] is not None and conc is not None:
                points.append((conc, float(p["rate"]), control, d["dataset"]))
        fit = (self.result or {}).get("fit")
        curve = None
        if self.mode == PV.EXPLORE:
            note = "参数探索里不画浓度拟合（5a）的曲线。"
        elif not fit:
            note = "没有浓度拟合（5a）结果。" if len(points) > 1 else ""
        elif not fit.get("current"):
            note = "浓度拟合（5a）的结果不是用现在这些颗粒动力学（4）结果算的，未画拟合线；重跑浓度拟合（5a）。"
        elif not self.linked():
            note = "编号未核验为同一颗粒，不画浓度拟合（5a）的曲线。"
        else:
            curve = PV.fit_for(fit, pid)
            note = ("虚线：浓度拟合（5a）保存的拟合" + (f"（{fit['weighting']}）" if fit.get("weighting")
                                                     else "") + "。" if curve else
                    "浓度拟合（5a）没有这个颗粒的拟合（未收敛或不在拟合里）。")
        self.rates.set_points(points, curve)
        self.rate_note.setText(note)
        self.rate_note.setVisible(bool(note))
        self.provenance.setText(self._provenance(here))

    def _provenance(self, here):
        base = self._map_formal() or here
        params = base.get("params") or {}

        def used(key, fallback, scale=1.0, unit=""):
            value, where = params.get(key, (fallback, "?"))
            note = "" if where == "步骤 4 记录" else "（产物没有记录，用面板的）"
            return f"{value * scale:g} {unit}{note}"
        recorded = (f"颗粒归属半径（particle_nm）{used('particle_nm', base['radius_nm'], unit='nm')}、"
                    f"像元 {used('pixel_nm', base['pixel_nm'], unit='nm')}、"
                    f"曝光 {used('exp_time', base['exp_time'], 1000.0, 'ms')}")
        if self.mode == PV.EXPLORE:
            return (f"参数探索：按 {here['radius_nm']:g} nm 重新归属，数字是预览。正式结果用颗粒动力学（4）"
                    f"记录的{recorded}。")
        mismatch = base.get("mismatch")
        check = ("与保存的计数一致" if mismatch == 0 else
                 f"⚠ {mismatch} 个颗粒与保存的计数不一致" if mismatch else "无法核对计数")
        product = os.path.basename(base.get("product") or "")
        return (f"burst 数与速率是颗粒动力学（4）保存的结果；归属用它记录的{recorded}，{check}。"
                + (f"产物 {product}（{when(base.get('mtime'))}）。" if product else ""))

    def _show_in_image(self):
        here = self.map_data()
        one = PV.particle(here, self.selected) if here is not None and self.selected is not None \
            else None
        if one is not None:
            row, col = one["centre"]
            self.show_in_image.emit(here["dataset"], float(col), float(row))

    # ---------------------------------------------------------- sections
    def _section_chosen(self, key):
        if key == "qc":
            self.left.select(self.section)
            self.qc_requested.emit()
            return
        if key == "runs":
            self.left.select(self.section)
            self.runs_requested.emit()
            return
        self.show_section(key)

    def show_section(self, key):
        self.section = key
        self.left.select(key)
        self._show_section()

    def _show_section(self):
        enabled = bool(self.cfg.get("datasets")) if self.cfg else bool(
            [r for r in self.model.dataset_rows if r.get("enabled", True)])
        if not enabled:
            self._show_empty("none", "还没有启用的数据集",
                             "在「实验」里打开实验目录、启用数据集，运行到颗粒动力学（4）后，"
                             "这里列出每个颗粒在各数据集的 burst 与速率。")
            return
        if self.result is None:
            self._show_empty("loading", "正在读取结果…", "读颗粒动力学（4）及后面各步的产物；不写文件。")
            return
        if self.section in ("particles", "kinetics") and not self.formal:
            missing = "；".join(f"{n}（{why}）" for n, why in self.result.get("missing") or [])
            self._show_empty("nostep4", "还没有颗粒动力学（4）的结果",
                             "运行到颗粒动力学（4）后，这里列出每个颗粒在各数据集的 burst 与速率。"
                             + (f"\n没有结果的数据集：{missing}" if missing else ""))
            return
        self.stack.setCurrentWidget(self.pages[self.section])

    def _show_empty(self, kind, title, text):
        self.empty_kind = kind
        self.empty_title.setText(title)
        self.empty_text.setText(text)
        self.empty_text.ensurePolished()
        self.empty_text.setMinimumHeight(self.empty_text.heightForWidth(480) + 8)
        icon_name = {"none": "folder", "nostep4": "chart", "loading": "refresh"}.get(kind, "chart")
        self.empty_icon.setPixmap(icons.icon(icon_name, W.PALETTE["text_dim"], 56).pixmap(
            QSize(56, 56)))
        self.empty_go.setText({"none": "去实验", "nostep4": "去运行（运行页）",
                               "params": "去运行（运行页）"}.get(kind, ""))
        self.empty_go.setVisible(kind in ("none", "nostep4", "params"))
        self.empty_params.setVisible(kind == "nostep4")
        self.stack.setCurrentWidget(self.pages["empty"])

    def _empty_action(self):
        if self.empty_kind == "none":
            self.workspace_requested.emit("实验")
        else:
            self.runs_requested.emit()

    def _fill_states(self):
        try:
            states = self.model.step_states(list(STEP_NAMES))
        except Exception:                                  # noqa: BLE001
            states = {}
        if states == getattr(self, "states", None):
            return
        self.states = states
        self._paint_states()

    def _has_result(self, script):
        result = self.result or {}
        corr = [title for title, _p in (result.get("figures") or {}).get("corr", [])]
        return {"step4_kinetics.py": bool(self.formal),
                "step8_concentration.py": bool(result.get("fit"))
                or bool((result.get("figures") or {}).get("fit")),
                "step7_autocorr.py": any("5c" in t for t in corr),
                "step9_crosscorr.py": any("5b" in t for t in corr)}.get(script, False)

    def step_state(self, script):
        """Model.step_states()'s word, except that products found without a
        run record (run from the command line, or the record cleared) read
        「有结果」 rather than 「未运行」."""
        text, tone, tip = (getattr(self, "states", None) or {}).get(script, ("未运行", "", ""))
        if text == "未运行" and self._has_result(script):
            return ("有结果", "", "找到了这一步的产物，但这个实验目录没有从面板运行它的记录（命令行运行，"
                                 "或记录已清除），无法核对它是否按当前参数生成")
        return text, tone, tip

    def _paint_states(self):
        states = {script: self.step_state(script) for script in STEP_NAMES}
        self.left.set_states(states)
        text, tone, tip = states["step4_kinetics.py"]
        self.kin_chip.setText(text)
        set_tone(self.kin_chip, tone)
        self.kin_chip.setToolTip(tip)
        for key, scripts in (("fit", ("step8_concentration.py",)),
                             ("corr", ("step9_crosscorr.py", "step7_autocorr.py"))):
            parts = getattr(self, f"{key}_parts")
            _clear(parts["chips"])
            for script in scripts:
                text, tone, tip = states[script]
                label = chip(f"{STEP_NAMES[script]} · {text}" if len(scripts) > 1 else text, tone)
                label.setToolTip(tip)
                parts["chips"].addWidget(label, 0, Qt.AlignVCenter)
        text, tone, tip = states["step4_kinetics.py"]
        if self.loading_key is None:
            self.state.setText(f"颗粒动力学（4）· {text}")
            set_tone(self.state, tone)
            self.state.setToolTip(tip)

    def _fill_footer(self):
        self._paint_states()
        bits = []
        if self.formal:
            newest = max((d.get("mtime") or 0) for d in self.formal)
            here = self._map_formal()
            bits.append(f"{when(newest)} · {len(self.formal)} 个数据集 · {len(here['ids'])} 个颗粒"
                        + (f"，{here['dataset']} 有 ≥3 个 burst 的 {here['rated']} 个"
                           if here.get("rated") is not None else ""))
        missing = (self.result or {}).get("missing") or []
        if missing:
            bits.append(f"{len(missing)} 个数据集没有结果")
        if self.mode == PV.EXPLORE and self.formal:
            bits.append(f"参数探索：按 {self.radius_used:g} nm 的预览" if self.radius_used
                        else "参数探索")
        self.footnote.setText(" · ".join(bits))
        has = bool(self.formal)
        self.table_export.setEnabled(has)
        self.report_button.setEnabled(has)
        for key in ("table", "particle", "report"):
            self.export_buttons[key].setEnabled(has)

    def _fill_kinetics(self):
        heads = SUMMARY_HEADS
        self.kin_table.clear()
        self.kin_table.setColumnCount(len(heads))
        self.kin_table.setHorizontalHeaderLabels(heads)
        self.kin_table.setRowCount(len(self.formal))
        for r, row in enumerate(self.summary_rows()):
            for c, (text, tip) in enumerate(row):
                item = QTableWidgetItem(text)
                item.setToolTip(tip)
                item.setTextAlignment((Qt.AlignLeft if c in (0, 6, 7) else Qt.AlignRight)
                                      | Qt.AlignVCenter)
                self.kin_table.setItem(r, c, item)
        header = self.kin_table.horizontalHeader()
        for c in range(len(heads)):
            header.setSectionResizeMode(c, QHeaderView.Stretch if c in (6, 7)
                                        else QHeaderView.ResizeToContents)
        self.kin_table.resizeRowsToContents()
        height = self.kin_table.horizontalHeader().height() + 4 + sum(
            self.kin_table.rowHeight(r) for r in range(self.kin_table.rowCount()))
        self.kin_table.setFixedHeight(max(height, 40))
        self.kin_note.setText("每个数据集一行；数字读自颗粒动力学（4）的产物" if self.formal else "")
        missing = (self.result or {}).get("missing") or []
        self.kin_missing.setText("没有颗粒动力学（4）结果：" + "；".join(
            f"{n}（{why}）" for n, why in missing) if missing else "")
        self.kin_missing.setVisible(bool(missing))
        _clear(self.kin_figures)
        for path in ((self.result or {}).get("figures") or {}).get("kinetics", []):
            self.kin_figures.addWidget(FigureBox("颗粒动力学（4）总图：burst 时长、等待时间、每颗粒速率",
                                                 path, self.figures_requested.emit))

    def summary_rows(self):
        """One row per dataset: [(text, tooltip)] in the kinetics table's order."""
        import safi_traj as st
        rows = []
        for d in self.formal:
            conc, control = self._info(d["dataset"])
            n_bursts = len(d["bursts"])
            field = st.burst_rate(n_bursts, d["duration"]) if d["duration"] else None
            e = d.get("enrichment")
            if isinstance(e, dict) and e.get("ok") and not np.isfinite(e.get("enrichment", 0)):
                enrich = ("随机位置没有命中",
                          f"观测 {100 * e.get('observed', 0):.2f}% 的 burst 落在颗粒上，随机抽样的位置一个也没有"
                          "命中，富集倍数无穷大；加大「富集随机对照」次数可得有限的下界")
            elif isinstance(e, dict) and e.get("ok"):
                enrich = (f"{e['enrichment']:.1f}×（{e['enrichment_lo']:.1f}–{e['enrichment_hi']:.1f}）",
                          f"观测 {100 * e.get('observed', 0):.2f}%，随机中位 "
                          f"{100 * e.get('null_median', 0):.2f}%，随机化 p={e.get('randomization_p', 0):.3g}")
            elif isinstance(e, dict):
                enrich = ("未计算", str(e.get("reason") or ""))
            else:
                enrich = ("—", "产物没有富集记录")
            master = d.get("master")
            source = ("各自挑点" if master == "" else "未记录（D-064 之前）" if master is None
                      else f"共用主表 · {str(master)[:8]}")
            rated = d.get("rated")
            rows.append([
                (d["dataset"] + ("（对照）" if control else ""),
                 f"{d.get('product') or ''}\n写于 {when(d.get('mtime'), '%Y-%m-%d %H:%M')}"),
                ("—" if conc is None else f"{conc:g} nM", ""),
                (str(len(d["ids"])), ""),
                (str(n_bursts), "首事件通过筛选的 burst，颗粒动力学（4）计数用的就是它们"),
                (rate_text(field), "全部 burst 数 / 影片时长"),
                ("—" if rated is None else str(rated),
                 "颗粒动力学（4）的每颗粒统计（有光照归一化时已去掉太暗的颗粒）"),
                enrich,
                (source, d.get("particle_source") or ""),
            ])
        return rows

    def _fill_figures(self):
        figures = (self.result or {}).get("figures") or {}
        fit = (self.result or {}).get("fit")
        for key in ("fit", "corr"):
            parts = getattr(self, f"{key}_parts")
            _clear(parts["alerts"])
            _clear(parts["figures"])
            found = ([("浓度拟合（5a）汇总" if "summary" in p else "浓度拟合（5a）逐颗粒", p)
                      for p in figures.get("fit", [])] if key == "fit"
                     else list(figures.get("corr", [])))
            if key == "fit":
                if str(self.cfg.get("dataset_structure")) != "multi":
                    parts["note"].setText("单浓度实验不做浓度拟合（5a）")
                else:
                    parts["note"].setText("每个颗粒的速率对浓度做 Langmuir 拟合")
                if fit:
                    if fit.get("current"):
                        bar = AlertBar("ok", f"这次浓度拟合（5a）用的就是现在这些颗粒动力学（4）结果"
                                             f"（{len(fit['used'])} 个数据集逐个核对了产物）；"
                                             f"{when(fit.get('mtime'))}。")
                    else:
                        bar = AlertBar("warn", "浓度拟合（5a）之后颗粒动力学（4）重跑过或数据集变了："
                                               "下面的图不是用现在的结果算的，重跑浓度拟合（5a）。")
                    parts["alerts"].addWidget(bar)
            else:
                parts["note"].setText("颗粒间等待时间的交叉相关（5b）与逐颗粒自相关（5c）")
            for title, path in found:
                parts["figures"].addWidget(FigureBox(title, path, self.figures_requested.emit))
            parts["empty"].setText("" if found else (
                "还没有浓度拟合（5a）的图。" if key == "fit" else
                "还没有相关分析（5b / 5c）的图（样本量不够时这两步不出图，看运行日志）。"))
            parts["empty"].setVisible(not found)
            parts["go"].setVisible(not found)

    def _fill_export(self):
        lines = []
        for d in self.formal:
            path = d.get("product") or ""
            if path:
                bridge = os.path.splitext(path)[0] + "_MATLAB"
                lines.append(f"{d['dataset']}：{path}" + ("（旁边有 MATLAB 桥接文件夹）"
                                                         if os.path.isdir(bridge) else ""))
        figures = (self.result or {}).get("figures") or {}
        for key in ("kinetics", "fit"):
            lines += figures.get(key, [])
        lines += [path for _title, path in figures.get("corr", [])]
        self.file_list.setText("\n".join(lines) if lines else "还没有结果文件。")

    # ------------------------------------------------------------ export
    def _mode_text(self):
        if self.mode == PV.EXPLORE:
            return (f"参数探索（颗粒归属半径 {self.radius_used:g} nm，重新计算的预览，"
                    "不是颗粒动力学（4）的结果）")
        return "颗粒动力学（4）正式结果"

    def _ask_path(self, title, name, kind):
        folder = os.path.join(self.model.out_path() or ".", "safi_particles")
        path, _ = QFileDialog.getSaveFileName(self, title, os.path.join(folder, name), kind)
        if path:
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        return path

    def export_table(self):
        columns = [d for d, _f in self.columns()]
        if not columns:
            return None
        path = self._ask_path("导出颗粒表", "particle_table.csv", "表格 (*.csv)")
        if not path:
            return None
        try:
            write_table_csv(path, columns, self._mode_text(), self.link_text)
        except OSError as exc:
            QMessageBox.critical(self, "导出失败", str(exc))
            return None
        return path

    def export_particle(self):
        if self.selected is None or not self.datasets:
            return None
        from ..dialogs.particles import write_particle_csv
        path = self._ask_path("导出该颗粒的 burst", f"particle_{self.selected}.csv", "表格 (*.csv)")
        if not path:
            return None
        try:
            write_particle_csv(path, self.selected, self.shown(), self._mode_text(), self.link_text)
        except OSError as exc:
            QMessageBox.critical(self, "导出失败", str(exc))
            return None
        return path

    def report_context(self):
        heads = SUMMARY_HEADS
        columns = [d for d, _f in self.columns()]
        table = []
        for pid, cells in table_rows(columns):
            table.append([pid_name(pid)] + ["—" if c is None else f"{c[0]} / {rate_text(c[1])}"
                                            for c in cells])
        figures = (self.result or {}).get("figures") or {}
        fit = (self.result or {}).get("fit")
        shown = [("颗粒动力学（4）总图", p) for p in figures.get("kinetics", [])]
        if fit is None or fit.get("current"):
            shown += [("浓度拟合（5a）", p) for p in figures.get("fit", [])]
        shown += list(figures.get("corr", []))
        src = self.model.get("src").strip()
        return {
            "project": os.path.basename(os.path.normpath(src)) if src else "未命名实验",
            "src": src, "out": self.model.out_path(), "made": time.strftime("%Y-%m-%d %H:%M"),
            "mode": self._mode_text(), "explore": self.mode == PV.EXPLORE,
            "link": self.link_text or "", "linked": self.linked() or len(self.datasets) < 2,
            "summary_head": heads, "summary": [[t for t, _tip in row] for row in self.summary_rows()],
            "table_head": ["颗粒"] + [f"{self._label(d['dataset'])} · burst / 速率" for d in columns],
            "table": table, "table_note": self.table_note.text(),
            "missing": [f"{n}（{why}）" for n, why in (self.result or {}).get("missing") or []],
            "figures": shown,
        }

    def export_report(self):
        if not self.formal:
            return None
        path = self._ask_path("生成报告", "safi_results_report.html", "网页 (*.html)")
        if not path:
            return None
        try:
            with open(path, "w", encoding="utf-8") as stream:
                stream.write(report_html(self.report_context()))
        except OSError as exc:
            QMessageBox.critical(self, "生成失败", str(exc))
            return None
        return path

    # ------------------------------------------------------------- page
    def activate(self):
        self.active = True
        self.header.set_project(self.model.get("src"))
        self.watch.start()
        self.reload_if_changed()

    def deactivate(self):
        self.active = False
        self.watch.stop()

    def set_quick(self, quick):
        """快速分析 hides 参数探索 (and leaves it if it was on)."""
        self.quick = bool(quick)
        self.header.set_quick(quick)
        self.explore_button.setVisible(not quick)
        if quick and self.mode == PV.EXPLORE:
            self.set_mode(PV.FORMAL)

    def set_theme(self, mode=None):
        self.header.set_theme()
        self.canvas.set_theme(mode or W.PALETTE.get("name", "light"))
        for key, button in self.tool_buttons.items():
            button.setIcon(icons.icon("more" if key == "more" else key, W.PALETTE["text_dim"]))
        self.left.colour()
        self._fill_table()
        self._select_row(self.selected)
        for chart in (self.raster, self.wait, self.rates):
            chart.update()

    def shutdown(self):
        self.deactivate()
        self.generation += 1
        self.pool.waitForDone(5000)

    def showEvent(self, event):
        super().showEvent(event)
        if not getattr(self, "_themed", False):
            self._themed = True
            self.set_theme()

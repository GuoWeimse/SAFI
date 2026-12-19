"""Parameter A/B comparison and sensitivity sweep for 1c (D-063, review 5.3 / 6.3).

Both answer "what does this parameter change?" on the same movie, region and
1a localisations, with the very code 1c runs (step3_preview.py's worker,
numbers only): nothing is written unless 「导出…」 is clicked.

* A/B: 「取当前面板参数」 stores the 事件筛选 page's values as scheme A or B
  (each with its own 1a threshold); 「对比」 filters both and lists the
  numbers side by side, which events only one of them keeps, and a figure of
  where those lie and how flt_new runs over time.
* 敏感性: one parameter over a list of values, the rest as on the panel; a
  table and curves of the event count, the event rate per area and time, and
  the median localisation error and sigma.

Which set is right is not something these numbers decide: a higher pass rate
does not by itself mean a better detection (review p.7). The window says so.
"""
from __future__ import annotations

import base64
import csv
import json
import math
import os
import time

from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QDialog, QFileDialog, QHBoxLayout, QLabel, QMessageBox,
    QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget,
)

from PySide6.QtCore import QTimer

from .. import model as M
from ..context import (
    AnalysisConfig, ExperimentContext, ResultRecord, stale_text, threshold_choice,
)
from ..preview_worker import PreviewWorker
from ..widgets import Card, S, button, combo, label, row, text_edit
from .filter_preview import CRITERION_NAMES, KEYS, SWEEP_KEYS, coerce

import safi_config as scfg  # noqa: E402

#: (metric key, caption, format) in the order the tables list them
METRICS = (
    ("fitted", "1a 拟合数", "{:,.0f}"),
    ("passed", "过筛数", "{:,.0f}"),
    ("pass_share", "过筛比例", "{:.2%}"),
    ("flt_new", "flt_new 事件数", "{:,.0f}"),
    ("per_frame", "每帧 flt_new", "{:.3f}"),
    ("density", "密度（个/µm²）", "{:.4g}"),
    ("rate", "事件率（个/µm²/s）", "{:.4g}"),
    ("sigma_x", "σx 中位（nm）", "{:.1f}"),
    ("err_x", "定位误差中位（nm）", "{:.1f}"),
    ("intensity", "强度中位（counts）", "{:.0f}"),
)
#: sample-near numbers, when the panel tells those events apart
NEAR_METRICS = (("near", "样品附近 flt_new", "{:,.0f}"),
                ("off", "样品外 flt_new", "{:,.0f}"),
                ("ratio", "附近/样品外 密度比", "{:.3g}"))
#: the numeric 1c settings a sweep may vary, besides the 1a threshold k
SWEEPABLE = tuple(key for key in (*scfg.FILTER_INPUTS, "delta_nm", "sample_near_nm",
                                  "sample_k_mad")
                  if isinstance(scfg.DEFAULTS.get(key), (int, float))
                  and not isinstance(scfg.DEFAULTS.get(key), bool))
#: which tick a bound belongs to: sweeping a bound whose tick is off changes nothing
TICK_OF = {key: flag for flag, keys in (
    ("use_sigma", ("sigma_min", "sigma_max")), ("use_err", ("err_min", "err_max")),
    ("use_int", ("int_min", "int_max")), ("use_ellip", ("ellip_max",)),
    ("use_ring", ("ring_min",)), ("use_r2", ("r2_min",)),
    ("use_sgmxy", ("sgmxy_min", "sgmxy_max")),
    ("use_sgm_or_int", ("sgmint_sgm", "sgmint_int"))) for key in keys}
NOTE = ("这些数字只说明两组参数的结果有什么不同；哪组更准，要靠对照、已知真值或人工核查来判断"
        "——过筛比例更高本身不能说明检测更准。")


# ------------------------------------------------------------------ pure
def parse_values(text):
    """「80, 100, 150」 or 「80:150:10」 (inclusive) -> floats."""
    text = text.replace("，", ",").replace("：", ":").strip()
    if not text:
        return []
    if ":" in text:
        parts = [float(x) for x in text.split(":")]
        if len(parts) != 3 or parts[2] <= 0 or parts[1] < parts[0]:
            raise ValueError("范围写成 起:止:步长，例如 80:150:10")
        count = int(math.floor((parts[1] - parts[0]) / parts[2] + 1e-9)) + 1
        if count > 60:
            raise ValueError(f"一次最多 60 个取值（现在 {count} 个）")
        return [round(parts[0] + i * parts[2], 10) for i in range(count)]
    values = [float(x) for x in text.split(",") if x.strip()]
    if len(values) > 60:
        raise ValueError(f"一次最多 60 个取值（现在 {len(values)} 个）")
    return values


def panel_values(model, cfg):
    """The 事件筛选 page's values as a run would use them (a comma-separated
    sweep field gives the pass the run ends on, as the preview window does)."""
    raw = {}
    for key in KEYS:
        text = model.get(key) if key in model.vars else M.fmt(cfg[key])
        if key in SWEEP_KEYS and "," in text.replace("，", ","):
            text = M.fmt(cfg[key])
        raw[key] = text
    values, bad = coerce(raw)
    if bad:
        raise ValueError("参数格式有误：" + "、".join(bad))
    return values


def region_values(model, dataset, index):
    """The ROI fields for one region: 0 = the whole field, i = ROI i of the
    dataset's list as the panel has it (its own, else the batch's)."""
    if not index:
        return {"mask_whole_im": True, "analysis_rois_by_dataset": {},
                "analysis_roi_index": 0, "par_frame_select": [0, 0]}
    mapping = json.loads(model.get("analysis_rois_by_dataset") or "{}")
    rois = mapping.get(dataset) or mapping.get(scfg.BATCH_ROI_KEY) or []
    return {"mask_whole_im": False, "analysis_rois_by_dataset": {dataset: rois},
            "analysis_roi_index": int(index), "par_frame_select": [0, 0]}


def panel_rois(model, dataset):
    try:
        mapping = json.loads(model.get("analysis_rois_by_dataset") or "{}")
    except ValueError:
        return []
    if not isinstance(mapping, dict):
        return []
    return list(mapping.get(dataset) or mapping.get(scfg.BATCH_ROI_KEY) or [])


def value_text(key, value):
    caption = dict((k, f) for k, _c, f in (*METRICS, *NEAR_METRICS)).get(key, "{}")
    if value is None:
        return "—"
    try:
        return caption.format(value)
    except (TypeError, ValueError):
        return str(value)


def metric_value(run, key):
    if key in dict((k, c) for k, c, _f in NEAR_METRICS):
        return (run.get("near_sample") or {}).get(key)
    return run.get(key)


def change_text(a, b, share=False):
    if a is None or b is None:
        return "—"
    diff = b - a
    if share:
        return f"{diff * 100:+.1f} 个百分点"
    text = f"{diff:+,.0f}" if abs(diff) >= 100 else f"{diff:+.3g}"
    return f"{text}（{diff / abs(a):+.1%}）" if a else text


def differences(model, a, b):
    """The settings A and B differ in, worded with the page's field names."""
    out = []
    for key in sorted(set(a["values"]) | set(b["values"])):
        if a["values"].get(key) != b["values"].get(key):
            out.append(f"{model.field_name(key)}：{a['values'].get(key)} → "
                       f"{b['values'].get(key)}")
    if a["k"] != b["k"]:
        out.insert(0, f"1a 阈值 k：{a['k']:g} → {b['k']:g}")
    return out


def comparison_rows(a, b):
    """(caption, A, B, change) for the A/B table."""
    keys = list(METRICS)
    if a.get("near_sample") or b.get("near_sample"):
        keys += list(NEAR_METRICS)
    return [(caption, value_text(key, metric_value(a, key)),
             value_text(key, metric_value(b, key)),
             change_text(metric_value(a, key), metric_value(b, key),
                         share=key == "pass_share"))
            for key, caption, _f in keys]


def sweep_table(values, runs):
    """Metrics down, values across -- how the A/B table reads too."""
    keys = list(METRICS)
    if any(r.get("near_sample") for r in runs):
        keys += list(NEAR_METRICS)
    header = ["指标"] + [f"{v:g}" for v in values]
    rows = [[caption] + [r["error"] if r.get("error") else
                         value_text(key, metric_value(r, key)) for r in runs]
            for key, caption, _f in keys]
    return [header, *rows]


class FitImage(QLabel):
    """A PNG shrunk to the space it has, never enlarged."""

    def __init__(self):
        super().__init__("尚未计算")
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumWidth(200)
        self.pixmap_full = QPixmap()

    def set_png(self, data):
        self.pixmap_full = QPixmap()
        if data and self.pixmap_full.loadFromData(data):
            self._fit()
        else:
            self.setPixmap(QPixmap())
            self.setText("没有图")

    def _fit(self):
        if self.pixmap_full.isNull():
            return
        size = self.size()
        if (self.pixmap_full.width() <= size.width()
                and self.pixmap_full.height() <= size.height()):
            self.setPixmap(self.pixmap_full)
        else:
            self.setPixmap(self.pixmap_full.scaled(size, Qt.KeepAspectRatio,
                                                   Qt.SmoothTransformation))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit()


def write_export(path, payload, figure_b64):
    """The table as CSV (Excel-readable), everything as JSON, the figure as
    PNG -- side by side, named after ``path``."""
    stem = os.path.splitext(path)[0]
    with open(stem + ".csv", "w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        for line in payload["table"]:
            writer.writerow(line)
    with open(stem + ".json", "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False, default=str)
    written = [stem + ".csv", stem + ".json"]
    if figure_b64:
        with open(stem + ".png", "wb") as fh:
            fh.write(base64.b64decode(figure_b64))
        written.append(stem + ".png")
    return written


# ------------------------------------------------------------------ window
class CompareDialog(QDialog):
    def __init__(self, model, cfg, parent=None):
        super().__init__(parent)
        self.setWindowTitle("1c 参数对比、敏感性与单事件检查")
        self.model = model
        self.cfg = dict(cfg)
        self.schemes = {"A": None, "B": None}
        self.thresholds = {}
        self.last = {"ab": None, "sweep": None}
        self.pending = None
        # the experiment this window computes for: its worker was started on it
        self.opened = ExperimentContext.from_model(model)
        self.event_context = None
        self.event_rows = {}
        self.worker = PreviewWorker(self.cfg, self)
        self.worker.ready.connect(self._ready)
        self.worker.status.connect(lambda text: self.state.setText(text))
        self.worker.result.connect(self._result)
        self.worker.failed.connect(self._failed)
        self._build()
        self.resize(1180, 820)
        # any edit on the panel: say which results it leaves behind (D-064)
        self._ctx_timer = QTimer(self)
        self._ctx_timer.setSingleShot(True)
        self._ctx_timer.setInterval(300)
        self._ctx_timer.timeout.connect(self._context_changed)
        self._watching = []
        for var in model.vars.values():
            slot = (lambda _value: self._ctx_timer.start())
            var.changed.connect(slot)
            self._watching.append((var, slot))
        from .. import shortcuts               # D-063, review 5.6
        for keys in ("Ctrl+Return", "Ctrl+Enter"):
            shortcuts.add(self, keys, self._run_current)
        self.state.setText("启动计算进程…")
        self.worker.start()

    # -------------------------------------------------------------- layout
    def _build(self):
        outer = QVBoxLayout(self)
        outer.setContentsMargins(S["lg"], S["lg"], S["lg"], S["md"])
        self.dataset_box = combo(180)
        self.dataset_box.currentIndexChanged.connect(self._dataset_changed)
        self.region_box = combo(150)
        self.region_box.currentIndexChanged.connect(lambda _i: self._context_changed())
        outer.addLayout(row(label("数据集", "FieldLabel"), self.dataset_box, 12,
                            label("区域", "FieldLabel"), self.region_box, None))
        outer.addWidget(label(NOTE, "FieldHint", wrap=True))
        # the experiment changed under this window (D-064)
        self.experiment_banner = label("", "NoteErr", wrap=True)
        self.experiment_banner.hide()
        outer.addWidget(self.experiment_banner)
        self.tabs = QTabWidget()
        self.tabs.addTab(self._ab_tab(), "A/B 对比")
        self.tabs.addTab(self._sweep_tab(), "敏感性分析")
        self.tabs.addTab(self._event_tab(), "单事件检查")
        outer.addWidget(self.tabs, 1)
        self.state = label("", "FieldHint")
        outer.addLayout(row(self.state, None,
                            button("关闭", on_click=self.reject)))

    def _figure_area(self):
        image = FitImage()
        image.setMinimumHeight(260)
        return image, image

    def _table(self, columns):
        table = QTableWidget(0, len(columns))
        table.setHorizontalHeaderLabels(columns)
        table.verticalHeader().setVisible(False)
        table.setEditTriggers(QTableWidget.NoEditTriggers)
        table.horizontalHeader().setStretchLastSection(True)
        return table

    def _ab_tab(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        self.scheme_ui = {}
        cards = QHBoxLayout()
        for name in ("A", "B"):
            card = Card(f"方案 {name}")
            k_box = combo(120)
            summary = label("尚未设定：在事件筛选页调好参数后点「取当前面板参数」",
                            "FieldHint", wrap=True)
            k_box.currentIndexChanged.connect(lambda _i: self._context_changed())
            card.add(row(button("取当前面板参数", on_click=lambda n=name: self._take(n)),
                         12, label("1a 阈值 k", "FieldLabel"), k_box, None))
            card.add(summary)
            self.scheme_ui[name] = {"k": k_box, "summary": summary}
            cards.addWidget(card)
        layout.addLayout(cards)
        self.ab_stale = label("", "NoteWarn", wrap=True)
        self.ab_stale.hide()
        layout.addWidget(self.ab_stale)
        self.diff_label = label("", "FieldHint", wrap=True)
        layout.addWidget(self.diff_label)
        self.ab_button = button("对比", "Primary", self._run_ab)
        self.ab_export = button("导出…", on_click=lambda: self._export("ab"))
        self.ab_export.setEnabled(False)
        layout.addLayout(row(self.ab_button, self.ab_export, None))
        split = QHBoxLayout()
        self.ab_table = self._table(["指标", "A", "B", "B − A"])
        self.ab_table.setMinimumWidth(430)
        split.addWidget(self.ab_table, 0)
        area, self.ab_image = self._figure_area()
        split.addWidget(area, 1)
        layout.addLayout(split, 1)
        self.pair_label = label("", "FieldHint", wrap=True)
        layout.addWidget(self.pair_label)
        return page

    def _sweep_tab(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        self.param_box = combo(260)
        self.param_box.addItem("1a 阈值 k（用已有的 1a 结果）", "k")
        for key in SWEEPABLE:
            self.param_box.addItem(self.model.field_name(key), key)
        self.param_box.currentIndexChanged.connect(self._param_changed)
        self.values_edit = text_edit(260)
        self.values_edit.setPlaceholderText("例如 80, 100, 150 或 80:150:10")
        self.sweep_button = button("计算", "Primary", self._run_sweep)
        self.sweep_export = button("导出…", on_click=lambda: self._export("sweep"))
        self.sweep_export.setEnabled(False)
        # the threshold the other parameters are swept at (D-064: the
        # dataset's own k, never the global one)
        self.sweep_k = combo(150)
        self.sweep_k.currentIndexChanged.connect(lambda _i: self._context_changed())
        layout.addLayout(row(label("参数", "FieldLabel"), self.param_box, 12,
                             label("取值", "FieldLabel"), self.values_edit, 12,
                             label("基准 k", "FieldLabel"), self.sweep_k, 12,
                             self.sweep_button, self.sweep_export, None))
        self.param_note = label("", "FieldHint", wrap=True)
        layout.addWidget(self.param_note)
        self.sweep_stale = label("", "NoteWarn", wrap=True)
        self.sweep_stale.hide()
        layout.addWidget(self.sweep_stale)
        split = QHBoxLayout()
        self.sweep_table = self._table(["取值"])
        self.sweep_table.setMinimumWidth(430)
        split.addWidget(self.sweep_table, 0)
        area, self.sweep_image = self._figure_area()
        split.addWidget(area, 1)
        layout.addLayout(split, 1)
        self._param_changed()
        return page

    def _event_tab(self):
        """Review 5.4: from a row back to the pixels, the fit and why it was
        kept or rejected."""
        page = QWidget()
        layout = QVBoxLayout(page)
        self.subset_box = combo(150)
        for caption, value in (("flt_new 事件", "flt_new"), ("被否决的定位", "rejected"),
                               ("全部拟合", "all")):
            self.subset_box.addItem(caption, value)
        self.event_k = combo(150)
        self.event_k.currentIndexChanged.connect(lambda _i: self._context_changed())
        self.list_button = button("列出", "Primary", self._list_events)
        layout.addLayout(row(label("显示", "FieldLabel"), self.subset_box, 12,
                             label("1a 阈值 k", "FieldLabel"), self.event_k, 12,
                             self.list_button, None))
        layout.addWidget(label("参数取当前面板（事件筛选页）的；点一行看这条定位的原始像素、拟合、残差、"
                               "前后帧和未通过的条件。背景按局部框边缘的中位数估计（1a 用时间窗背景，"
                               "数值可能略有差别）。", "FieldHint", wrap=True))
        # which data the list is of; an edit that changes it empties the list
        self.event_source = label("", "FieldHint", wrap=True)
        layout.addWidget(self.event_source)
        split = QHBoxLayout()
        self.event_table = self._table(["事件", "帧", "x（px）", "y（px）", "σx（nm）",
                                        "误差（nm）", "强度", "状态", "未通过"])
        self.event_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.event_table.setSelectionMode(QTableWidget.SingleSelection)
        self.event_table.setSortingEnabled(True)
        self.event_table.setMinimumWidth(520)
        self.event_table.itemSelectionChanged.connect(self._event_selected)
        split.addWidget(self.event_table, 0)
        right = QVBoxLayout()
        self.event_detail = label("", "FieldHint", wrap=True)
        self.event_detail.setTextInteractionFlags(Qt.TextSelectableByMouse)
        right.addWidget(self.event_detail)
        self.event_image = FitImage()
        self.event_image.setMinimumHeight(260)
        right.addWidget(self.event_image, 1)
        split.addLayout(right, 1)
        layout.addLayout(split, 1)
        self.event_values = None
        self.inspect_next = None
        return page

    def _event_request(self, extra):
        """A request for what the event tab shows now (its dataset, k,
        region and the panel's 1c values)."""
        k = self.event_k.currentData()
        if k is None:
            return None
        values = self._base_values(panel_values(self.model, self.model.collect()))
        return dict({"dataset": self.dataset_box.currentData(), "row": -1,
                     "k": float(k), "values": values}, **extra)

    def _list_events(self):
        try:
            request = self._event_request({"event": "events",
                                           "subset": self.subset_box.currentData()})
        except ValueError as exc:
            QMessageBox.critical(self, "参数有问题", str(exc))
            return
        if request is None:
            QMessageBox.information(self, "没有可用的 1a 结果",
                                    "这个数据集没有选中可用的阈值：先选一个已有的 1a 阈值。")
            return
        self._send(request, "events", {})

    def _event_selected(self):
        items = self.event_table.selectedItems()
        if not items or self.event_context is None:
            return
        index = int(self.event_table.item(items[0].row(), 0).data(Qt.UserRole))
        row = self.event_rows.get(index)
        # the list's own context, never the window's now (D-064, review Bug 02)
        listed = self.event_context["request"]
        request = {"event": "inspect", "dataset": listed["dataset"], "k": listed["k"],
                   "row": listed["row"], "values": listed["values"], "index": index,
                   "expect": {"frame": row[1], "col": row[2], "row": row[3]}}
        if self.worker.busy():
            self.inspect_next = request          # the latest click wins
            return
        self._send(request, "inspect", {"index": index})

    def _event_id(self, index):
        return f"{self.event_context['record'].label} / Event-{index:06d}"

    def _show_events(self, reply, record, request):
        rows = reply.get("rows") or []
        self.event_context = {"record": record, "request": request}
        self.event_rows = {int(r[0]): r for r in rows}
        self.event_table.setSortingEnabled(False)
        self.event_table.setRowCount(len(rows))
        for r, (index, frame, x, y, sigma, err, intensity, state, why) in enumerate(rows):
            head = QTableWidgetItem(f"Event-{int(index):06d}")
            head.setData(Qt.UserRole, int(index))
            head.setToolTip(f"{record.label} / Event-{int(index):06d}")
            self.event_table.setItem(r, 0, head)
            for c, value in enumerate((frame, x, y, sigma, err, intensity), 1):
                item = QTableWidgetItem()
                item.setData(Qt.DisplayRole, round(value, 2) if isinstance(value, float)
                             else value)
                item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                self.event_table.setItem(r, c, item)
            self.event_table.setItem(r, 7, QTableWidgetItem(state))
            self.event_table.setItem(r, 8, QTableWidgetItem(
                "、".join(CRITERION_NAMES.get(n, n) for n in why)))
        self.event_table.setSortingEnabled(True)
        self.event_table.sortByColumn(1, Qt.AscendingOrder)       # by frame
        self.event_table.resizeColumnsToContents()
        shown = len(rows)
        total = reply.get("total", shown)
        self.event_source.setText(
            f"列表：{record.label}（{record.produced} 生成，"
            f"{self.subset_box.currentText()}，共 {total:,} 条"
            + (f"，均匀抽取 {shown:,} 条" if shown < total else "") + "）；点一行查看")
        self.event_source.setObjectName("FieldHint")
        self._repolish(self.event_source)
        self.state.setText("列表已生成")

    def _invalidate_events(self, reasons):
        """The list was made for other data or settings: empty it (Bug 02)."""
        if self.event_context is None:
            return
        old = self.event_context["record"].label
        self.event_context = None
        self.event_rows = {}
        self.event_table.setRowCount(0)
        self.event_detail.setText("")
        self.event_image.set_png(b"")
        self.event_source.setText(f"⚠ 原来的列表（{old}）已作废：" + "；".join(reasons)
                                  + "。请重新「列出」")
        self.event_source.setObjectName("NoteWarn")
        self._repolish(self.event_source)

    def _show_inspect(self, reply):
        f = reply["fields"]
        state = ("flt_new 事件" if reply["flt_new"] else
                 "过筛但不在 flt_new（burst 合并或去弥散）" if reply["passed"] else
                 "被否决：" + "、".join(CRITERION_NAMES.get(n, n) for n in reply["reasons"]))
        source = reply.get("source") or {}
        self.event_detail.setText(
            f"{self._event_id(reply['index'])} · 帧 {f['frame']} · x {f['col']:.2f}、y {f['row']:.2f} px"
            f"（{f['x_nm']:.0f}、{f['y_nm']:.0f} nm）\n"
            f"σx {f['sigma_x_nm']:.0f} nm、σy {f['sigma_y_nm']:.0f} nm · 椭率 {f['ellipticity']:.2f} · "
            f"定位误差 {f['err_x_nm']:.1f} / {f['err_y_nm']:.1f} nm · 强度 {f['intensity']:.0f} · "
            f"r2 {f['r2']:.2f} · SNR {f['snr']:.1f} · 邻域比值 {f['ring_ratio']:.2f}\n"
            f"状态：{state}" + (f" · 同帧附近另有 {reply['neighbours']} 个拟合"
                               if reply["neighbours"] else "")
            + f" · 残差 RMS {reply['residual_rms']:.1f}"
            + (f"\n读自 {source.get('product')}（{source.get('modified')}）" if source else ""))
        self._show_image(self.event_image, reply.get("figure"))

    # --------------------------------------------------------- context (D-064)
    def _cfg_now(self):
        """The panel's settings now (per-dataset k may have been edited)."""
        try:
            return self.model.collect()
        except ValueError:
            return self.cfg

    @staticmethod
    def _repolish(widget):
        widget.style().unpolish(widget)
        widget.style().polish(widget)

    def _current_analyses(self, kind):
        """What pressing the tab's button would compute now, as AnalysisConfigs;
        None when that cannot be said (no scheme yet, panel values unreadable)."""
        dataset = self.dataset_box.currentData()
        try:
            if kind == "ab":
                a, b = self._scheme("A"), self._scheme("B")
                if a is None or b is None:
                    return None
                return tuple(AnalysisConfig.make(dataset, s["k"], self._base_values(s["values"]))
                             for s in (a, b))
            if kind == "sweep":
                k = self.sweep_k.currentData()
                return (AnalysisConfig.make(dataset, k, self._base_values(
                    panel_values(self.model, self.model.collect()))),)
            if kind == "events":
                values = self._base_values(panel_values(self.model, self.model.collect()))
                return (AnalysisConfig.make(dataset, self.event_k.currentData(), values),)
        except ValueError:
            return None
        return None

    def _context_changed(self):
        """Mark what the current selection no longer matches (Bug 01), empty
        an event list made for other data (Bug 02), stop computing for an
        experiment this window was not opened on."""
        now = ExperimentContext.from_model(self.model)
        moved = self.opened.differences(now)
        if moved:
            self.experiment_banner.setText(
                "⚠ 实验已切换：" + "；".join(moved) + "。本窗口是按打开时的实验计算的，"
                "不能再算新实验；已有结果仍可按原来源导出。请关闭后重新打开。")
            self.experiment_banner.show()
            for widget in (self.ab_button, self.sweep_button, self.list_button):
                widget.setEnabled(False)
        for kind, banner in (("ab", self.ab_stale), ("sweep", self.sweep_stale)):
            last = self.last.get(kind)
            if not last:
                banner.hide()
                continue
            record = last["record"]
            current = self._current_analyses(kind)
            if kind == "sweep" and current is not None:
                # the swept value itself is meant to differ from the panel
                current = (self._without(current[0], last["context"]["parameter"]),)
                mine = (self._without(record.analyses[0], last["context"]["parameter"]),)
                reasons = record.experiment.differences(now) + mine[0].differences(current[0])
            elif current is None:
                reasons = record.experiment.differences(now) + ["现在的选择还不完整或参数有误"]
            else:
                reasons = record.stale(now, current)
            banner.setText(stale_text(record, reasons))
            banner.setVisible(bool(reasons))
        if self.event_context is not None:
            record = self.event_context["record"]
            current = self._current_analyses("events")
            reasons = (record.stale(now, current) if current is not None
                       else record.experiment.differences(now) + ["没有选中可用的阈值或参数有误"])
            if reasons:
                self._invalidate_events(reasons)

    @staticmethod
    def _without(analysis, key):
        import json as _json
        values = _json.loads(analysis.values or "{}")
        values.pop(key, None)
        k = None if key == "k" else analysis.k
        return AnalysisConfig(analysis.dataset, k, analysis.region, analysis.rois,
                              _json.dumps(values, sort_keys=True, ensure_ascii=False,
                                          default=str), analysis.row)

    # ------------------------------------------------------------ datasets
    def _ready(self, datasets):
        self.thresholds = {name: info.get("thresholds") or []
                           for name, info in datasets.items()}
        self.dataset_box.blockSignals(True)
        self.dataset_box.clear()
        for name, info in datasets.items():
            caption = name if info.get("thresholds") else f"{name}（没有 1a 结果）"
            self.dataset_box.addItem(caption, name)
        self.dataset_box.blockSignals(False)
        self._dataset_changed()
        self.state.setText("就绪：取两组参数后点「对比」，或在「敏感性分析」选一个参数")

    def _dataset_changed(self, _index=None):
        dataset = self.dataset_box.currentData()
        thresholds = self.thresholds.get(dataset, [])
        # the dataset's own k, as the run resolves it (D-064, review Bug 03);
        # missing, it is said and nothing else is picked for the user
        wanted, missing = threshold_choice(dataset, self._cfg_now(), thresholds)
        boxes = [ui["k"] for ui in self.scheme_ui.values()] + [self.event_k, self.sweep_k]
        for box in boxes:
            box.blockSignals(True)
            box.clear()
            if wanted is None:
                box.addItem("缺少结果，请选", None)
                box.setToolTip(missing)
            else:
                box.setToolTip(f"按数据集取的 k（{dataset}：{wanted:g}）")
            for k in thresholds:
                box.addItem(f"th{k:g}" + ("（配置）" if wanted is not None
                                          and abs(k - wanted) < 1e-9 else ""), float(k))
            if wanted is not None:
                box.setCurrentIndex([float(k) for k in thresholds].index(wanted))
            box.blockSignals(False)
        self.k_note = missing
        if missing:
            self.state.setText(f"{dataset}：{missing}；要比较请手动选一个已有阈值")
        self.region_box.blockSignals(True)
        self.region_box.clear()
        self.region_box.addItem("全图", 0)
        for i, roi in enumerate(panel_rois(self.model, dataset), 1):
            name = roi.get("name") if isinstance(roi, dict) else None
            self.region_box.addItem(f"ROI {i}" + (f"（{name}）" if name else ""), i)
        self.region_box.blockSignals(False)
        self._context_changed()

    def _param_changed(self, _index=None):
        key = self.param_box.currentData()
        if key == "k":
            self.param_note.setText("k 决定 1a 检测，不能只靠 1c 重算：这里比较的是已经跑过的 1a 结果"
                                    "（在检测页 k 填「4, 5, 6」跑一次 1a 就有多个）。取值留空 = 全部已有的。")
            return
        tick = TICK_OF.get(key)
        note = f"现在面板上是 {self.model.get(key)}。"
        if tick and not self.model.flag(tick):
            note += f"⚠ 它所属的「{self.model.vars[tick].label or tick}」没有勾选，改它不影响结果。"
        if key == "delta_nm":
            note += "改 Delta 每个取值都要重新连接 burst，比别的参数慢。"
        self.param_note.setText(note)

    # -------------------------------------------------------------- schemes
    def _take(self, name):
        try:
            values = panel_values(self.model, self.model.collect())
        except ValueError as exc:
            QMessageBox.critical(self, "参数有问题", str(exc))
            return
        box = self.scheme_ui[name]["k"]
        self.schemes[name] = {"values": values, "taken": time.strftime("%H:%M:%S")}
        ticked = sum(1 for flag in ("use_sigma", "use_err", "use_int", "use_ellip",
                                    "use_ring", "use_r2", "use_sgmxy", "use_sm",
                                    "use_sgm_or_int") if values.get(flag))
        self.scheme_ui[name]["summary"].setText(
            f"{self.schemes[name]['taken']} 取自面板：{ticked}/9 条筛选生效，"
            f"σ {values['sigma_min']:g}–{values['sigma_max']:g} nm，"
            f"定位误差 {values['err_min']:g}–{values['err_max']:g} nm，"
            f"Delta {values['delta_nm']:g} nm，样品附近"
            f"{dict(M.SAMPLE_CHOICES).get(values['sample_mode'], values['sample_mode'])}"
            + ("" if box.count() else "；这个数据集还没有 1a 结果"))
        self._show_differences()
        self._context_changed()

    def _scheme(self, name):
        scheme = self.schemes[name]
        k = self.scheme_ui[name]["k"].currentData()
        if scheme is None or k is None:
            return None
        return {"values": scheme["values"], "k": float(k)}

    def _show_differences(self):
        a, b = self._scheme("A"), self._scheme("B")
        if a is None or b is None:
            self.diff_label.setText("")
            return
        lines = differences(self.model, a, b)
        self.diff_label.setText("A → B 不同之处：" + ("；".join(lines) if lines
                                                     else "没有（两组参数相同）"))

    # ------------------------------------------------------------- running
    def _run_current(self):
        (self._run_ab, self._run_sweep, self._list_events)[self.tabs.currentIndex()]()

    def _base_values(self, values):
        dataset = self.dataset_box.currentData()
        return dict(values, **region_values(self.model, dataset,
                                            self.region_box.currentData() or 0))

    def _run_ab(self):
        a, b = self._scheme("A"), self._scheme("B")
        if a is None or b is None:
            QMessageBox.information(self, "还差一组参数",
                                    "两组都要先「取当前面板参数」，并且数据集要有 1a 结果。")
            return
        self._show_differences()
        request = {"event": "evaluate", "dataset": self.dataset_box.currentData(),
                   "row": -1, "pair": True,
                   "runs": [{"label": "A", "k": a["k"], "values": self._base_values(a["values"])},
                            {"label": "B", "k": b["k"], "values": self._base_values(b["values"])}]}
        self._send(request, "ab", {"A": a, "B": b})

    def _run_sweep(self):
        key = self.param_box.currentData()
        dataset = self.dataset_box.currentData()
        try:
            values = parse_values(self.values_edit.text())
            base = panel_values(self.model, self.model.collect())
        except ValueError as exc:
            QMessageBox.critical(self, "取值有问题", str(exc))
            return
        have = self.thresholds.get(dataset, [])
        if key == "k":
            values = values or list(have)
            missing = [v for v in values if v not in have]
            if missing:
                QMessageBox.critical(self, "没有这些 1a 结果",
                                     "1a 没跑过 k = " + "、".join(f"{v:g}" for v in missing)
                                     + "。现有：" + "、".join(f"{v:g}" for v in have))
                return
        elif not values:
            QMessageBox.information(self, "没有取值", "填几个取值，例如 80, 100, 150 或 80:150:10。")
            return
        k0 = self.sweep_k.currentData()
        if k0 is None and key != "k":
            QMessageBox.information(self, "没有选阈值",
                                    (getattr(self, "k_note", "") or "这个数据集还没有 1a 结果")
                                    + "。请在「基准 k」里选一个已有的阈值。")
            return
        integer = isinstance(scfg.DEFAULTS.get(key), int)
        runs = []
        for v in values:
            if key == "k":
                runs.append({"label": f"k={v:g}", "k": v, "x": v,
                             "values": self._base_values(base)})
            else:
                value = int(v) if integer else v
                runs.append({"label": f"{key}={v:g}", "k": k0, "x": v,
                             "values": self._base_values(dict(base, **{key: value}))})
        request = {"event": "evaluate", "dataset": dataset, "row": -1,
                   "parameter": key, "runs": runs}
        self._send(request, "sweep", {"parameter": key, "values": values, "k": k0,
                                      "base": base})

    def _send(self, request, kind, context):
        if not self.worker.ask(request):
            self.state.setText("计算进程还没就绪或正忙，稍候再点")
            return
        # the experiment as it is when the request leaves (D-064)
        self.pending = (kind, request, context, ExperimentContext.from_model(self.model))
        for widget in (self.ab_button, self.sweep_button, self.list_button):
            widget.setEnabled(False)
        self.state.setText("计算中…（第一次要载入 1a 结果并连接 burst，大数据集约半分钟）")

    def _result(self, message):
        for widget in (self.ab_button, self.sweep_button, self.list_button):
            widget.setEnabled(True)
        kind, request, context, experiment = self.pending or (None, None, None, None)
        self.pending = None
        if not message.get("ok"):
            self.state.setText("出错：" + str(message.get("error", "")))
            if kind in ("events", "inspect") and self.inspect_next is not None:
                request, self.inspect_next = self.inspect_next, None
                self._send(request, "inspect", {"index": request["index"]})
            return
        runs = message.get("runs") or []
        errors = [r["error"] for r in runs if r.get("error")]
        record = self._record(kind, request, message, experiment)
        if kind == "events":
            self._show_events(message["events"], record, request)
        elif kind == "inspect":
            self._show_inspect(message["inspect"])
            self.state.setText("完成")
        if kind in ("events", "inspect"):
            if self.inspect_next is not None:
                request, self.inspect_next = self.inspect_next, None
                self._send(request, "inspect", {"index": request["index"]})
            return
        if kind == "ab":
            self._show_ab(runs, message, context)
        elif kind == "sweep":
            self._show_sweep(runs, message, context)
        self.last[kind] = {"request": request, "reply": message, "context": context,
                           "record": record}
        (self.ab_export if kind == "ab" else self.sweep_export).setEnabled(True)
        self._context_changed()
        self.state.setText("完成" + ("；" + "；".join(errors) if errors else ""))

    def _record(self, kind, request, message, experiment):
        """The immutable record of what was computed (D-064, review Bug 01)."""
        if kind in ("ab", "sweep"):
            analyses = tuple(AnalysisConfig.make(request["dataset"], run["k"], run["values"],
                                                 request.get("row", -1))
                             for run in request["runs"])
            upstream = [run.get("source") for run in message.get("runs") or []]
        else:
            analyses = (AnalysisConfig.make(request["dataset"], request["k"],
                                            request["values"], request.get("row", -1)),)
            reply = message.get(kind) or {}
            upstream = [reply.get("source")]
        return ResultRecord(kind=kind, experiment=experiment, analyses=analyses,
                            upstream=[u for u in upstream if u])

    def _show_image(self, image, figure_b64):
        image.set_png(base64.b64decode(figure_b64) if figure_b64 else b"")

    def _fill(self, table, rows):
        table.setRowCount(len(rows))
        for r, values in enumerate(rows):
            for c, value in enumerate(values):
                item = QTableWidgetItem(str(value))
                if c:
                    item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                table.setItem(r, c, item)
        table.resizeColumnsToContents()

    def _show_ab(self, runs, message, _context):
        if len(runs) != 2 or any(r.get("error") for r in runs):
            self._fill(self.ab_table, [])
            self.pair_label.setText("；".join(r.get("error", "") for r in runs))
            return
        self._fill(self.ab_table, comparison_rows(*runs))
        pair = message.get("pair") or {}
        self.pair_label.setText(
            f"flt_new 逐个比对（{pair.get('matched_by', '')}）：两者都有 {pair.get('both', 0):,}，"
            f"只有 A {pair.get('only_a', 0):,}，只有 B {pair.get('only_b', 0):,}" if pair else "")
        self._show_image(self.ab_image, message.get("figure"))

    def _show_sweep(self, runs, message, context):
        key = context["parameter"]
        table = sweep_table(context["values"], runs)
        self.sweep_table.setColumnCount(len(table[0]))
        self.sweep_table.setHorizontalHeaderLabels(table[0])
        self._fill(self.sweep_table, table[1:])
        self._show_image(self.sweep_image, message.get("figure"))
        self.state.setText(f"{self.model.field_name(key) if key != 'k' else 'k'}："
                           f"{len(runs)} 个取值")

    # -------------------------------------------------------------- export
    def _export(self, kind):
        """Everything from the result's own record -- never from what the
        window shows now (D-064, review Bug 01)."""
        last = self.last.get(kind)
        if not last:
            return
        record = last["record"]
        dataset = record.analyses[0].dataset or "dataset"
        folder = os.path.join(record.experiment.out or self.model.out_path() or ".",
                              "safi_compare")
        stem = time.strftime("%Y%m%d-%H%M%S") + ("_AB_" if kind == "ab" else "_sweep_") + dataset
        path, _ = QFileDialog.getSaveFileName(
            self, "导出对比结果（另存 .csv、.json、.png）", os.path.join(folder, stem + ".csv"),
            "表格 (*.csv)")
        if not path:
            return
        reply, context = last["reply"], last["context"]
        runs = reply.get("runs") or []
        if kind == "ab":
            table = [["指标", "A", "B", "B − A"], *comparison_rows(*runs)] if len(runs) == 2 else []
            extra = {"differences": differences(self.model, context["A"], context["B"]),
                     "pair": reply.get("pair"),
                     "schemes": {"A": context["A"], "B": context["B"]}}
        else:
            table = sweep_table(context["values"], runs)
            extra = {"parameter": context["parameter"], "values": context["values"],
                     "k": context["k"], "base_values": context["base"]}
        now = ExperimentContext.from_model(self.model)
        current = self._current_analyses(kind)
        if kind == "sweep" and current is not None:
            stale = record.experiment.differences(now) + self._without(
                record.analyses[0], context["parameter"]).differences(
                self._without(current[0], context["parameter"]))
        else:
            stale = (record.stale(now, current) if current is not None
                     else record.experiment.differences(now))
        payload = {"note": NOTE, "dataset": dataset, "region": record.analyses[0].region,
                   "result": record.label, "computed": record.produced,
                   "exported": time.strftime("%Y-%m-%d %H:%M:%S"),
                   "stale_at_export": stale, "record": record.to_dict(),
                   "table": table, "runs": runs, **extra}
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            written = write_export(path, payload, reply.get("figure"))
        except OSError as exc:
            QMessageBox.critical(self, "导出失败", str(exc))
            return
        self.state.setText("已导出：" + "、".join(os.path.basename(p) for p in written))

    def _failed(self, text):
        for widget in (self.ab_button, self.sweep_button, self.list_button):
            widget.setEnabled(True)
        self.pending = None
        self.state.setText(text)

    def done(self, result):
        for var, slot in self._watching:
            try:
                var.changed.disconnect(slot)
            except (RuntimeError, TypeError):
                pass
        self._watching = []
        self._ctx_timer.stop()
        self.worker.stop()
        super().done(result)

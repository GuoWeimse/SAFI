"""QC summary of the datasets taking part (D-063, review 6.1).

For each enabled dataset with a 1a result, the 1c pass the panel describes,
summarised from the products already on disk: how many candidates were
fitted, whether detections and background drift over the movie, the sigma,
localisation-error and intensity distributions, the drift table, what the
filter rejects, and step 4's particles if it ran. Numbers and figures to look
at, not a verdict: no threshold here has been calibrated against real or
simulated data, so the window passes no judgement (as the review asks).
「保存报告…」 writes an HTML page (figures inside) and the numbers as JSON.
"""
from __future__ import annotations

import base64
import html
import json
import os
import time

from PySide6.QtWidgets import (
    QDialog, QFileDialog, QMessageBox, QTableWidget, QTableWidgetItem,
    QVBoxLayout,
)

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QComboBox

from ..context import AnalysisConfig, ExperimentContext, ResultRecord, configured_k, stale_text
from ..preview_worker import PreviewWorker
from ..widgets import S, button, combo, label, row
from .compare import FitImage, panel_values, region_values
from .filter_preview import CRITERION_NAMES

NOTE = ("质量摘要只汇总数字和图，供人工核查，不判定通过或不通过：判定阈值要先用真实数据和模拟数据标定。"
        "「看什么」写在每个指标的悬停提示里。")


def _q(values, fmt="{:.1f}"):
    if not values:
        return "—"
    lo, mid, hi = values
    return f"{fmt.format(mid)}（{fmt.format(lo)}–{fmt.format(hi)}）"


def _num(value, fmt="{:.2f}"):
    return "—" if value is None else fmt.format(value)


def _tally(filter_numbers):
    tally = sorted(filter_numbers.get("tally") or [], key=lambda t: -t[1])[:3]
    return "；".join(f"{CRITERION_NAMES.get(name, name)} {count:,}（只被它 {alone:,}）"
                    for name, count, alone in tally) or "—"


def _kinetics(k):
    if not k or k.get("missing"):
        return (k or {}).get("missing", "—")
    return (f"{k['particles']} 个颗粒，≥3 个 burst 的 {k['particles_3plus']} 个；"
            f"每颗 burst 中位 {_q(k['bursts_per_particle'], '{:.0f}')}；"
            f"速率中位 {_q(k['burst_rate'], '{:.3g}')} /s")


def _near(n):
    if not n:
        return "未区分样品附近"
    text = f"密度比 {_num(n.get('ratio'), '{:.3g}')}"
    alignment = n.get("alignment")
    if isinstance(alignment, dict) and alignment.get("best_shift") is not None:
        down, right = alignment["best_shift"]
        text += f"；对齐检查：比值最高在下移 {down}、右移 {right} px"
    return text


#: (caption, how to read it off one dataset's numbers, what to look at)
def _threshold(q):
    """配置 k / 实际 QC k / 是否一致 (D-064, review Bug 03)."""
    wanted, used = q.get("configured_k"), q.get("k")
    wanted_text = "—" if wanted is None else f"{wanted:g}"
    if used is None:
        return f"配置 {wanted_text} · 缺少结果"
    same = wanted is not None and abs(float(wanted) - float(used)) < 1e-9
    return f"配置 {wanted_text} · QC 用 {float(used):g} · " + ("一致" if same else "需要核对（手动选的）")


ROWS = (
    ("阈值 k：配置 / QC 用 / 一致性", _threshold,
     "QC 应该用正式分析给这个数据集的 k（数据集专属 k 优先）；不一致时数字不代表正式结果"),
    ("帧范围", lambda q: f"{q['start']}–{q['stop']}（{q['frames']:,} 帧）", ""),
    ("候选 → 拟合", lambda q: f"{q['candidates']:,} → {q['fitted']:,}"
     f"（{_num(q['fit_share'], '{:.1%}')}）",
     "拟合成功的比例低：PSF 不像高斯，或阈值低、捡了噪声"),
    ("每帧拟合数的变异系数", lambda q: _num(q["fitted_cv"]),
     "大：检出数逐帧起伏大，看图 a（对焦、照明或背景跳变）"),
    ("每帧拟合数 末 10% / 首 10%", lambda q: _num(q["fitted_trend"]),
     "远离 1：漂白、失焦或漂移，看图 a"),
    ("flt_new 末 10% / 首 10%", lambda q: _num(q["flt_new_trend"]),
     "远离 1：事件率随时间变化——是催化本身，还是漂白、失焦？对照组同样变化就要警惕"),
    ("背景均值 中位（四分位）", lambda q: _q(q["bg_mean"], "{:.0f}"), ""),
    ("背景 末 10% / 首 10%", lambda q: _num(q["bg_trend"]),
     "远离 1：照明或基底荧光随时间变化，看图 b"),
    ("背景噪声 中位（四分位）", lambda q: _q(q["bg_std"], "{:.1f}"), ""),
    ("σx（nm）", lambda q: _q(q["sigma_x"], "{:.0f}"),
     "比单分子 PSF 宽很多：失焦、聚集或背景斑；看图 c"),
    ("定位误差 x（nm）", lambda q: _q(q["err_x"], "{:.1f}"), "看图 d"),
    ("强度（counts）", lambda q: _q(q["intensity"], "{:.0f}"), "看图 e"),
    ("r2", lambda q: _q(q["r2"], "{:.2f}"), ""),
    ("SNR", lambda q: _q(q["snr"], "{:.1f}"), ""),
    ("漂移：最大位移 / 最大单帧跳变", lambda q: (
        "未施加漂移表" if not q["drift"] else
        f"{q['drift']['max_nm']:.0f} nm / {q['drift']['jump_nm']:.1f} nm"),
     "单帧跳变大：样品台抖动或漂移估计出错，看图 f"),
    ("拟合 → 过筛 → flt_new", lambda q: f"{q['filter']['fitted']:,} → "
     f"{q['filter']['passed']:,} → {q['filter']['flt_new']:,}",
     "过筛比例高不等于检测更准"),
    ("否决最多的条件", lambda q: _tally(q["filter"]),
     "某一条独自否决很多：看它的边界是否合适（可用「参数对比 / 敏感性」）"),
    ("flt_new 密度（个/µm²）", lambda q: _num(q["filter"].get("density"), "{:.4g}"),
     "样品与对照比较时看这一行"),
    ("事件率（个/µm²/s）", lambda q: _num(q["filter"].get("rate"), "{:.4g}"), ""),
    ("样品附近", lambda q: _near(q.get("near_sample")),
     "对齐检查的最佳平移不为 0：OM 与荧光可能有漂移"),
    ("步骤 4 颗粒与 burst", lambda q: _kinetics(q.get("kinetics")),
     "≥3 个 burst 的颗粒太少时，速率的分布不可靠"),
    ("mask", lambda q: q.get("mask_note") or "有", ""),
)


def table_rows(results):
    """[caption, value per dataset...] for every row, plus the hints."""
    out = []
    for caption, read, hint in ROWS:
        values = []
        for q in results:
            if q.get("error") and read is not _threshold:
                values.append(q["error"])
                continue
            try:
                values.append(read(q))
            except (KeyError, TypeError, ValueError):
                values.append("—")
        out.append((caption, hint, values))
    return out


def report_html(results, context):
    """The whole summary as one self-contained HTML page."""
    names = [q.get("dataset", "?") for q in results]
    head = "".join(f"<th>{html.escape(str(n))}</th>" for n in names)
    body = []
    for caption, hint, values in table_rows(results):
        cells = "".join(f"<td>{html.escape(str(v))}</td>" for v in values)
        body.append(f"<tr><th title='{html.escape(hint)}'>{html.escape(caption)}</th>"
                    f"<td class='hint'>{html.escape(hint)}</td>{cells}</tr>")
    figures = "".join(
        f"<h2>{html.escape(str(q.get('dataset')))} · th{q.get('k') or 0:g}</h2>"
        f"<img src='data:image/png;base64,{q['figure']}' alt='QC figure'>"
        for q in results if q.get("figure"))
    return f"""<!DOCTYPE html>
<html lang="zh"><head><meta charset="utf-8"><title>SAFI 质量摘要</title>
<style>
body {{ font-family: "Microsoft YaHei", Arial, sans-serif; margin: 24px; color: #182230; }}
table {{ border-collapse: collapse; font-size: 13px; }}
th, td {{ border: 1px solid #d0d7e2; padding: 4px 8px; text-align: left; vertical-align: top; }}
td.hint {{ color: #526175; font-size: 12px; max-width: 320px; }}
img {{ max-width: 100%; border: 1px solid #d0d7e2; margin-bottom: 18px; }}
.note {{ color: #526175; }}
.warn {{ color: #a65d00; font-weight: bold; }}
</style></head><body>
<h1>SAFI 质量摘要</h1>
<p class="note">{html.escape(NOTE)}</p>
<p>生成：{html.escape(context.get('generated', ''))} · {html.escape(context.get('version', ''))}
 · 实验根目录：{html.escape(context.get('src', ''))} · 区域：{html.escape(context.get('region', ''))}</p>
{('<p class="warn">' + html.escape(context['stale']) + '</p>') if context.get('stale') else ''}
<table><tr><th>指标</th><th>看什么</th>{head}</tr>{''.join(body)}</table>
{figures}
</body></html>"""


class QCDialog(QDialog):
    def __init__(self, model, cfg, parent=None):
        super().__init__(parent)
        self.setWindowTitle("质量摘要（QC）")
        self.model = model
        self.cfg = dict(cfg)
        self.thresholds = {}
        self.results = []
        self.queue = []
        self.record = None
        self.opened = ExperimentContext.from_model(model)
        self.worker = PreviewWorker(self.cfg, self)
        self.worker.ready.connect(self._ready)
        self.worker.status.connect(lambda text: self.state.setText(text))
        self.worker.result.connect(self._result)
        self.worker.failed.connect(self._failed)
        self._build()
        self.resize(1200, 860)
        self._ctx_timer = QTimer(self)
        self._ctx_timer.setSingleShot(True)
        self._ctx_timer.setInterval(300)
        self._ctx_timer.timeout.connect(self._context_changed)
        self._watching = []
        for var in model.vars.values():
            slot = (lambda _value: self._ctx_timer.start())
            var.changed.connect(slot)
            self._watching.append((var, slot))
        self.state.setText("启动计算进程…")
        self.worker.start()

    def _build(self):
        outer = QVBoxLayout(self)
        outer.setContentsMargins(S["lg"], S["lg"], S["lg"], S["md"])
        self.go = button("生成", "Primary", self._start)
        self.go.setEnabled(False)
        self.save = button("保存报告…", on_click=self._save)
        self.save.setEnabled(False)
        outer.addLayout(row(self.go, self.save, 12,
                            label("按全图、面板上的 1c 参数和各数据集的 k 汇总", "FieldHint"), None))
        outer.addWidget(label(NOTE, "FieldHint", wrap=True))
        # which threshold each dataset is summarised at (D-064, review Bug 03)
        self.k_table = QTableWidget(0, 4)
        self.k_table.setHorizontalHeaderLabels(["数据集", "配置 k", "QC 用的 k", "一致性"])
        self.k_table.verticalHeader().setVisible(False)
        self.k_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.k_table.horizontalHeader().setStretchLastSection(True)
        self.k_table.setMaximumHeight(150)
        outer.addWidget(self.k_table)
        self.stale = label("", "NoteWarn", wrap=True)
        self.stale.hide()
        outer.addWidget(self.stale)
        self.table = QTableWidget(0, 1)
        self.table.setHorizontalHeaderLabels(["指标"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.horizontalHeader().setStretchLastSection(True)
        outer.addWidget(self.table, 3)
        self.figure_box = combo(220)
        self.figure_box.currentIndexChanged.connect(self._show_figure)
        outer.addLayout(row(label("图", "FieldLabel"), self.figure_box, None))
        self.image = FitImage()
        self.image.setMinimumHeight(300)
        outer.addWidget(self.image, 4)
        self.state = label("", "FieldHint")
        outer.addLayout(row(self.state, None, button("关闭", on_click=self.reject)))

    def _cfg_now(self):
        try:
            return self.model.collect()
        except ValueError:
            return self.cfg

    def _ready(self, datasets):
        self.thresholds = {name: [float(k) for k in info.get("thresholds") or []]
                           for name, info in datasets.items()}
        self.go.setEnabled(True)
        self._fill_thresholds()
        self.state.setText("就绪：核对上表各数据集用的 k，再点「生成」")

    def _fill_thresholds(self):
        """One row per dataset: the k the run uses (its own, else the global
        one), and the k QC will use -- the same, or 「缺少结果」 when 1a never
        made it. Another existing threshold can be picked by hand; it is
        then marked as such everywhere (D-064)."""
        cfg = self._cfg_now()
        self.k_boxes = {}
        self.k_table.setRowCount(len(self.thresholds))
        for r, (name, have) in enumerate(self.thresholds.items()):
            wanted = configured_k(name, cfg)
            box = QComboBox()
            box.setMinimumWidth(170)
            box.addItem("缺少结果", None)
            for k in have:
                box.addItem(f"th{k:g}" + ("（配置）" if wanted is not None
                                          and abs(k - wanted) < 1e-9 else "（手动选）"), k)
            match = [i for i, k in enumerate(have) if wanted is not None and abs(k - wanted) < 1e-9]
            box.setCurrentIndex(match[0] + 1 if match else 0)
            box.currentIndexChanged.connect(lambda _i, r=r: self._mark_threshold(r))
            self.k_boxes[name] = (box, wanted)
            self.k_table.setItem(r, 0, QTableWidgetItem(name))
            self.k_table.setItem(r, 1, QTableWidgetItem("—" if wanted is None else f"{wanted:g}"))
            self.k_table.setCellWidget(r, 2, box)
            self._mark_threshold(r)
        self.k_table.resizeColumnsToContents()

    def _mark_threshold(self, r):
        name = self.k_table.item(r, 0).text()
        box, wanted = self.k_boxes[name]
        used = box.currentData()
        if used is None:
            text = ("缺少结果：1a 没跑过配置的 k" if self.thresholds[name]
                    else "缺少结果：还没有 1a 结果")
        elif wanted is not None and abs(used - wanted) < 1e-9:
            text = "一致"
        else:
            text = "需要核对：不是正式分析用的 k"
        self.k_table.setItem(r, 3, QTableWidgetItem(text))

    def _start(self):
        try:
            values = panel_values(self.model, self.model.collect())
        except ValueError as exc:
            QMessageBox.critical(self, "参数有问题", str(exc))
            return
        self.queue, skipped = [], []
        for name in self.thresholds:
            box, wanted = self.k_boxes[name]
            k = box.currentData()
            if k is None:
                # said in the table, not swapped for another threshold
                skipped.append({"dataset": name, "k": None, "configured_k": wanted,
                                "error": "缺少结果：没有这个数据集该用的 1a 阈值"})
                continue
            self.queue.append({"event": "qc", "dataset": name, "k": k, "row": -1,
                               "configured_k": wanted,
                               "values": dict(values, **region_values(self.model, name, 0))})
        if not self.queue:
            QMessageBox.information(self, "没有可汇总的数据集",
                                    "所有数据集都缺少该用的 1a 阈值（见上表）。")
            return
        self.results = list(skipped)
        self.requests = list(self.queue)
        self.sent_experiment = ExperimentContext.from_model(self.model)
        self.go.setEnabled(False)
        self.save.setEnabled(False)
        self._next()

    def _next(self):
        if not self.queue:
            self.go.setEnabled(True)
            self.save.setEnabled(bool(self.results))
            self.record = ResultRecord(
                kind="qc", experiment=self.sent_experiment,
                analyses=tuple(AnalysisConfig.make(r["dataset"], r["k"], r["values"])
                               for r in self.requests),
                upstream=[q.get("source") for q in self.results if q.get("source")])
            self._fill()
            self._context_changed()
            self.state.setText(f"完成：{len(self.results)} 个数据集")
            return
        request = self.queue.pop(0)
        self.current = request
        if not self.worker.ask(request):
            self.state.setText("计算进程忙或未就绪")
            self.go.setEnabled(True)
            return
        self.state.setText(f"{request['dataset']}：计算中…（第一次要载入 1a 结果）")

    def _result(self, message):
        if message.get("ok"):
            self.results.append(dict(message["qc"],
                                     configured_k=self.current["configured_k"]))
        else:
            self.results.append({"dataset": self.current["dataset"], "k": self.current["k"],
                                 "configured_k": self.current["configured_k"],
                                 "error": str(message.get("error", ""))})
        self._fill()
        self._next()

    def _fill(self):
        names = [f"{q.get('dataset')} · " + ("缺少结果" if q.get("k") is None else f"th{q['k']:g}")
                 for q in self.results]
        rows = table_rows(self.results)
        self.table.setColumnCount(1 + len(names))
        self.table.setHorizontalHeaderLabels(["指标", *names])
        self.table.setRowCount(len(rows))
        for r, (caption, hint, values) in enumerate(rows):
            head = QTableWidgetItem(caption)
            head.setToolTip(hint or "")
            self.table.setItem(r, 0, head)
            for c, value in enumerate(values, 1):
                item = QTableWidgetItem(str(value))
                item.setToolTip(hint or "")
                self.table.setItem(r, c, item)
        self.table.resizeColumnsToContents()
        current = self.figure_box.currentIndex()
        self.figure_box.blockSignals(True)
        self.figure_box.clear()
        for q in self.results:
            if q.get("figure"):
                self.figure_box.addItem(f"{q['dataset']} · th{q['k']:g}", q["figure"])
        self.figure_box.blockSignals(False)
        self.figure_box.setCurrentIndex(max(current, 0) if self.figure_box.count() else -1)
        self._show_figure()

    def _show_figure(self, _index=None):
        data = self.figure_box.currentData()
        self.image.set_png(base64.b64decode(data) if data else b"")

    def _save(self):
        folder = os.path.join(self.model.out_path() or ".", "safi_qc")
        stem = "QC_" + time.strftime("%Y%m%d-%H%M%S")
        path, _ = QFileDialog.getSaveFileName(
            self, "保存质量摘要（另存 .json）", os.path.join(folder, stem + ".html"),
            "网页 (*.html)")
        if not path:
            return
        import safi_version
        # what the numbers belong to, from the record, not the panel now (D-064)
        record = self.record
        stale = self._stale_reasons()
        context = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"),
                   "version": f"SAFI {safi_version.DISPLAY_VERSION}",
                   "computed": record.produced if record else "",
                   "src": record.experiment.src if record else self.model.get("src"),
                   "region": "全图",
                   "stale": stale_text(record, stale) if record else "",
                   "record": record.to_dict() if record else None}
        try:
            written = save_report(path, self.results, context)
        except OSError as exc:
            QMessageBox.critical(self, "保存失败", str(exc))
            return
        self.state.setText("已保存：" + "、".join(os.path.basename(p) for p in written))

    def _failed(self, text):
        self.go.setEnabled(True)
        self.queue = []
        self.state.setText(text)

    def _stale_reasons(self):
        if self.record is None:
            return []
        now = ExperimentContext.from_model(self.model)
        reasons = self.record.experiment.differences(now)
        if not reasons:
            try:
                values = panel_values(self.model, self.model.collect())
            except ValueError:
                return ["面板参数有误"]
            cfg = self._cfg_now()
            for mine in self.record.analyses:
                # the k a new run of this window would use: the table's choice
                box, wanted = self.k_boxes.get(mine.dataset, (None, None))
                k = box.currentData() if box is not None else None
                now_wanted = configured_k(mine.dataset, cfg)
                cur = AnalysisConfig.make(mine.dataset, k, dict(
                    values, **region_values(self.model, mine.dataset, 0)))
                reasons += [f"{mine.dataset}：{r}" for r in mine.differences(cur)]
                if wanted is not None and now_wanted is not None and abs(wanted - now_wanted) > 1e-9:
                    reasons.append(f"{mine.dataset}：配置的 k 改成了 {now_wanted:g}")
        return reasons

    def _context_changed(self):
        now = ExperimentContext.from_model(self.model)
        moved = self.opened.differences(now)
        if moved:
            self.go.setEnabled(False)
        if self.record is not None:
            reasons = self._stale_reasons()
            self.stale.setText(stale_text(self.record, reasons))
            self.stale.setVisible(bool(reasons))
        elif moved:
            self.stale.setText("⚠ 实验已切换：" + "；".join(moved) + "。请关闭后重新打开质量摘要。")
            self.stale.show()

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


def save_report(path, results, context):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(report_html(results, context))
    stem = os.path.splitext(path)[0]
    numbers = [{k: v for k, v in q.items() if k != "figure"} for q in results]
    with open(stem + ".json", "w", encoding="utf-8") as fh:
        json.dump({"note": NOTE, **context, "datasets": numbers}, fh, indent=2,
                  ensure_ascii=False, default=str)
    return [path, stem + ".json"]

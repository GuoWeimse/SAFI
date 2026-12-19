"""2c filter preview: change a filter setting, see 2c's Fig.1 and Fig.2
(dots, and as event density).

2c is a batch step -- every dataset, threshold and sgm_flt row, with products
and MATLAB exports -- which is the wrong loop for choosing a sigma window.
This window runs one pass of it, for the dataset, threshold and row picked at
the top, in a worker process (step3_preview.py) that keeps the 2a
localisations and their burst linking in memory. Only the first picture
waits for loading and linking (rz50, 1.5 M detections: about 20 s); after
that an edit costs the refilter and the two figures (rz50: 2 s on the
canonical sgm100 pass, 7 s on the 1.5 M-event sgm0 pass).

The fields are a copy of the 事件筛选 page's -- Delta and the figure bins
among them since 2026-11 (D-047). The panel changes only on 「应用到面板」, and
nothing is written to disk: what 2c saves is still made by running 2c.

Since D-055 the worker sends each figure itself (a .pyzw archive) rather
than a PNG, and the window draws it on a canvas that zooms, pans and gives
data tips like a MATLAB figure; a zoom stays put while the parameters change.
「另存当前图…」 writes the PNG 1c would save (pixel for pixel), or the .pyzw.

D-057: rotatable analysis ROIs drawn on Fig.2 itself (safi_qt.roi_tool),
over the mask and the events. 「画 ROI」 shows the whole field to draw on;
done, the preview runs the selected ROI the way 1c will -- events cut by
their peak pixel from the whole-field 1a, which the worker keeps in memory --
and the numbers give the ROI's area and event density. 「应用到面板」 also
writes the ROIs to the 事件筛选 page's 分析区域, for this sample or the batch.

D-058/D-059: 「样品附近的事件」 finds the sample in the mask, as 1c will, and
outlines the region near it in cyan on Fig.2; 「突出显示」 draws those events
red over the rest, 「只保留」 keeps only them. The numbers say where the
events lie without the rule and how the alignment check came out.
"""
from __future__ import annotations

import base64
import copy
import json
import os
import time

from PySide6.QtCore import QProcess, QProcessEnvironment, Qt, QTimer
from PySide6.QtWidgets import (
    QApplication, QButtonGroup, QDialog, QFileDialog, QHBoxLayout,
    QMessageBox, QProgressBar, QScrollArea, QStackedWidget, QVBoxLayout,
    QWidget,
)

from .. import model as M
from .. import steps as ST
from ..binding import Var, bind_check, bind_combo, bind_text, mark_invalid
from ..panels.filter_page import CRITERIA
from ..roi_tool import RoiTool
from ..widgets import (
    Card, FieldGrid, Pair, S, button, checkbox, combo, label, number_edit,
    radio, row, text_edit,
)

import safi_config as scfg  # noqa: E402  (model put code/ on sys.path)
import safi_live_figure as live  # noqa: E402
import safi_sample_mask as sample_mask  # noqa: E402
import safi_step3_sweep  # noqa: E402
from safi_live_viewer import LiveFigure  # noqa: E402

#: every value the window edits: the 事件筛选 page's, then Delta and the bins
KEYS = (*scfg.FILTER_INPUTS, *scfg.SAMPLE_INPUTS, "fit_max", "fig2_marker_size",
        "fig2_mask_brightness", "fig2_mask_contrast", "delta_nm", "step_size1",
        "step_pixel_size")
#: the keys a comma turns into a step 3 sweep rather than a value
SWEEP_KEYS = set(safi_step3_sweep.STEP3_FLOAT_KEYS) | set(
    safi_step3_sweep.STEP3_INT_KEYS)
#: safi_detect.FILTER_BITS' criteria, worded as the page words them
CRITERION_NAMES = {
    "sigma": "σ 窗口", "intensity": "强度", "err": "定位误差",
    "sgmxy": "σx·σy", "ellipticity": "椭率", "sm": "SM_flt", "r2": "r2",
    "ring_ratio": "邻域比值", "sgm_or_int": "σ | 强度并集",
    "frame_n": "帧号区间", "near_sample": "样品外",
}
#: captions shorter than the page's, so a bounds pair fits the column; the
#: page's caption and hint become the tooltip
SHORT_CAPTIONS = {
    "use_sigma": "σ 下 / 上", "use_err": "定位误差 下 / 上",
    "use_int": "强度 下 / 上", "use_ellip": "椭率上限",
    "use_ring": "邻域比值下限", "use_r2": "r2 下限",
    "use_sgmxy": "σx·σy 下 / 上", "use_sm": "SM_flt 上限",
    "use_sgm_or_int": "σ | 强度 并集", "use_frame_n": "帧号区间",
}
DEBOUNCE_MS = 450
#: the density page before it is drawn: it costs about a second, so only on show
DENSITY_LATER = "图 2 密度版在切换到本页时生成（约 1 秒）"


def coerce(raw):
    """``{key: text}`` -> (values typed like safi_config.DEFAULTS, bad keys).

    The conversion Model.collect applies, so the worker filters with exactly
    what a run would be given.
    """
    values, bad = {}, []
    for key, text in raw.items():
        text = str(text).strip()
        ref = scfg.DEFAULTS[key]
        try:
            if isinstance(ref, bool):
                value = text.lower() in ("1", "true", "yes", "on")
            elif isinstance(ref, int):
                value = int(float(text))
            elif isinstance(ref, float):
                value = float(text)
            else:
                value = text
        except ValueError:
            bad.append(key)
            continue
        values[key] = value
    if "sgm_flt" in values:
        try:
            scfg.parse_sgm_flt(values["sgm_flt"])
        except ValueError:
            bad.append("sgm_flt")
    return values, bad


def save_figure_bytes(data, path):
    """A preview figure to ``path``: the .pyzw as sent, or the PNG 1c saves.

    The PNG is drawn from a fresh copy of the figure at the dpi 1c saves it
    with (recorded in the archive), so it is 1c's picture pixel for pixel.
    """
    if path.lower().endswith(live.SUFFIX):
        if not live.is_archive(data):
            raise ValueError("这张图只有 PNG，存不成 .pyzw")
        with open(path, "wb") as stream:
            stream.write(data)
        return
    if live.is_archive(data):
        figure, info = live.read_pyzw(data)
        with live.rc_context(info):
            figure.savefig(path, dpi=float(info["dpi"]), metadata={"Software": "SAFI"})
        return
    with open(path, "wb") as stream:
        stream.write(data)


def stats_text(stats, row_label=""):
    """The worker's numbers for one pass, as the window prints them."""
    fitted, passed = stats["fitted"], stats["passed"]
    share = f"{100.0 * passed / fitted:.2f}%" if fitted else "—"
    lo, hi = stats["sigma_lo"], stats["sigma_hi"]
    first = [f"1a 拟合 {fitted:,} → 过筛 {passed:,}（{share}）"
             f" → flt_new {stats['flt_new']:,}",
             f"每帧过筛 {stats['per_frame']:.3f}"]
    second = []
    if stats.get("sigma_x") is not None:
        second.append(f"σx 中位 {stats['sigma_x']:.0f} nm")
    if stats.get("err_x") is not None:
        second.append(f"定位误差中位 {stats['err_x']:.1f} nm")
    second.append(f"本遍 σ 下限 {lo[0]:g} / {lo[1]:g} nm、上限 {hi:g} nm"
                  + (f"（{row_label}）" if row_label else ""))
    lines = [" · ".join(first), " · ".join(second)]
    # the area the pass covers and the flt_new events per µm² in it (D-057):
    # an ROI on a rod against one on bare glass says how much is background
    near = stats.get("near_sample")
    kept = bool(near) and near.get("mode") == "keep"
    if stats.get("area_um2"):
        where = ("样品附近" if kept else
                 "ROI" if stats.get("roi_source") in ("2a", "2c") else "全视野")
        lines.append(f"{where}面积 {stats['area_um2']:,.1f} µm² · flt_new 密度 "
                     f"{stats['density']:.3g} 个/µm²")
    if near:
        # D-058/D-059: the region, where flt_new lies without the rule, and
        # the alignment check
        split, check = sample_mask.describe(near, near["alignment"])
        lines.append(f"{'只保留' if kept else '突出显示'}样品附近：mask 里 "
                     f"{near['objects']} 个样品，距样品 ≤ {near['near_nm']:g} nm，"
                     f"整幅占视野 {100 * near['share']:.2f}%")
        lines.append("不按样品筛时的 flt_new：" + split)
        lines.append(check)
    if stats["tally"]:
        lines.append("否决（其中只被它否决）：" + "；".join(
            f"{CRITERION_NAMES.get(name, name)} {count:,}（{alone:,}）"
            for name, count, alone in stats["tally"]))
    notes = ["已施加 1b 漂移表" if stats["drift"] else "未施加漂移校正"]
    if stats.get("roi_source") == "2c":
        notes.append("ROI 由全图 1a 按峰值像素提取")
    if stats.get("mask_note"):
        notes.append(stats["mask_note"])
    sec = stats["seconds"]
    notes.append(f"用时：筛选 {sec['filter']:.2f} 秒"
                 + ("（含连接 burst）" if stats.get("linked") else "")
                 + f"，图 1 {sec['fig1']:.1f} 秒，图 2 {sec['fig2']:.1f} 秒"
                 + (f"，密度版 {sec['fig2_density']:.1f} 秒"
                    if sec.get("fig2_density", 0) > 0.05 else ""))
    lines.append(" · ".join(notes))
    return "\n".join(lines)


class FilterPreviewDialog(QDialog):
    def __init__(self, model, cfg=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("1c 筛选预览 — 图 1 / 图 2")
        self.model = model
        self.cfg = dict(cfg if cfg is not None else model.collect())
        # a sweep field ("800, 1000") starts at the pass the run ends on
        self.initial = {}
        for key in KEYS:
            text = model.get(key) if key in model.vars else M.fmt(self.cfg[key])
            if key in SWEEP_KEYS and "," in text.replace("，", ","):
                text = M.fmt(self.cfg[key])
            self.initial[key] = text
        self.vars = {key: Var(text, name=key) for key, text in self.initial.items()}
        self.fields: dict[str, QWidget] = {}          # value key -> its field
        self.flag_widgets: dict[str, list[QWidget]] = {}
        self.roi_count = 0
        # per dataset: the ROIs the window shows (edited here), what the
        # panel had, and the next free id -- the panel changes on 「应用到面板」
        self.roi_lists: dict[str, list] = {}
        self.roi_initial: dict[str, list] = {}
        self.roi_next: dict[str, int] = {}
        self.roi_editing = False
        # each page's figure as the worker sent it: a .pyzw archive, or a PNG
        self.figures = {"fig1": b"", "fig2": b"", "fig2d": b""}
        # what a figure page says while it has no picture
        self.notes = {"fig1": "图 1 尚未生成", "fig2": "图 2 尚未生成",
                      "fig2d": DENSITY_LATER}
        # the density Fig.2 (about a second) is drawn only while its page shows;
        # True: the current values have none yet
        self.density_stale = True
        self.datasets = {}
        self.proc = None
        self.ready = False
        self.closing = False
        self.request_id = 0
        self.inflight = None        # the id the worker is working on
        self.dirty = False          # edited since that request was sent
        self.busy_text = ""
        self.busy_since = None
        self.applied = False
        self.changed: list[str] = []
        self._stdout = b""
        self._stderr: list[str] = []

        self.debounce = QTimer(self)
        self.debounce.setSingleShot(True)
        self.debounce.setInterval(DEBOUNCE_MS)
        self.debounce.timeout.connect(self.refresh)
        self.ticker = QTimer(self)
        self.ticker.setInterval(500)
        self.ticker.timeout.connect(self._tick)

        self._build()
        self._fit_screen()
        from .. import shortcuts               # D-063, review 5.6
        for keys in ("Ctrl+Return", "Ctrl+Enter"):
            shortcuts.add(self, keys, self.refresh)
        shortcuts.add(self, "F", self._fit_figure)
        for key, var in self.vars.items():
            var.changed.connect(lambda _value, key=key: self._edited(key))
        self._fill_rows()
        self._refresh_enabled()
        self._start_worker()

    # ------------------------------------------------------------------ layout
    def _build(self):
        outer = QVBoxLayout(self)
        outer.setContentsMargins(S["lg"], S["md"], S["lg"], S["md"])
        outer.setSpacing(S["sm"])

        self.dataset_box = combo(150)
        self.k_box = combo(90)
        self.row_box = combo(210)
        self.roi_box = combo(150)
        self.auto = checkbox("自动刷新")
        self.auto.setChecked(True)
        # docked in the main window (D-063): the page's edits redraw this
        self.follow = checkbox("跟随面板")
        self.follow.setToolTip("改事件筛选页的参数，这里随之刷新；这里的改动仍要「应用到面板」")
        self.follow.hide()
        self._following = []
        self.roi_label = label("ROI", "FieldLabel")
        outer.addLayout(row(
            label("数据集", "FieldLabel"), self.dataset_box,
            label("阈值", "FieldLabel"), self.k_box,
            label("筛选遍", "FieldLabel"), self.row_box,
            self.roi_label, self.roi_box, None))
        self.dataset_box.currentIndexChanged.connect(self._dataset_changed)
        for box in (self.k_box, self.row_box, self.roi_box):
            box.currentIndexChanged.connect(lambda _index: self.refresh())
        self.auto.toggled.connect(lambda on: on and self.refresh())

        middle = QHBoxLayout()
        middle.setSpacing(S["lg"])
        self.parameter_column = self._parameter_column()
        middle.addWidget(self.parameter_column, 0)
        middle.addLayout(self._figure_column(), 1)
        outer.addLayout(middle, 1)

        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setFixedWidth(110)
        self.progress.setTextVisible(False)
        self.progress.hide()
        self.status = label("", "StatusText")
        outer.addLayout(row(
            self.progress, self.status, None,
            self.follow, self.auto, button("立即刷新", on_click=self.refresh), 12,
            button("应用到面板", "Primary", self._apply,
                   tip="把这里的参数写回事件筛选页"),
            button("关闭", on_click=self.reject)))

    def _parameter_column(self):
        v = self.vars
        criteria = Card("筛选条件", "勾选 = 生效；与事件筛选页同一组参数")
        grid = FieldGrid(150)
        for flag, caption, keys, hint in (
                *CRITERIA,
                ("use_frame_n", "帧号区间", ("frame_n_min", "frame_n_max"),
                 "FIL_N：只保留帧号在区间内的事件")):
            tick = bind_check(v[flag], checkbox(SHORT_CAPTIONS.get(flag, caption)))
            tick.setToolTip(f"{caption} · {hint}")
            if len(keys) == 2:
                control = Pair(84, "/")
                bind_text(v[keys[0]], control.left)
                bind_text(v[keys[1]], control.right)
                widgets = [control.left, control.right]
            else:
                control = bind_text(v[keys[0]], number_edit(84))
                widgets = [control]
            self.fields.update(zip(keys, widgets))
            self.flag_widgets[flag] = widgets
            grid.add_row("", control, lead=tick)
        criteria.add(grid)
        self.sigma_note = label("", "FieldHint", wrap=True)
        criteria.add(self.sigma_note)

        figures = Card("多行筛选与出图")
        grid = FieldGrid(150)
        for key, caption, unit, widget in (
                ("sgm_flt", "sgm_flt 行", "", text_edit(150)),
                ("fit_max", "σx 拟合上限", "nm", number_edit(84)),
                ("fig2_marker_size", "图 2 点大小", "MarkerSize", number_edit(84)),
                ("fig2_mask_brightness", "图 2 底图亮度", "倍", number_edit(84)),
                ("fig2_mask_contrast", "图 2 底图对比度", "倍", number_edit(84)),
                ("step_size1", "定位图分箱", "nm", number_edit(84)),
                ("step_pixel_size", "σ 分箱", "nm", number_edit(84))):
            self.fields[key] = bind_text(v[key], widget)
            grid.add_row(caption, widget, unit=unit)
        figures.add(grid)

        linking = Card("burst 连接")
        grid = FieldGrid(150)
        self.fields["delta_nm"] = bind_text(v["delta_nm"], number_edit(84))
        grid.add_row("Delta", self.fields["delta_nm"], unit="nm")
        linking.add(grid)
        linking.add(label("与阶段 4 共用；改它要重新连接 burst（rz50 约 15 秒），"
                          "其余参数只重新筛选", "FieldHint", wrap=True))

        # D-058/D-059: the events near the sample found in the mask
        samples = Card("样品附近（按 mask）", "默认不区分；MATLAB 没有这一步")
        grid = FieldGrid(150)
        self.sample_box = bind_combo(v["sample_mode"], combo(150), M.SAMPLE_CHOICES)
        self.sample_box.setToolTip("在 mask（图 2 底下的光学图）里找样品（棒、颗粒等）；"
                                   "图 2 上青色线围起来的就是「样品附近」")
        grid.add_row("样品附近的事件", self.sample_box)
        widgets = []
        for key, caption, unit in (("sample_near_nm", "距样品", "nm"),
                                   ("sample_k_mad", "找样品阈值", "倍噪声")):
            self.fields[key] = bind_text(v[key], number_edit(84))
            widgets.append(self.fields[key])
            grid.add_row(caption, self.fields[key], unit=unit)
        self.flag_widgets["sample_mode"] = widgets
        samples.add(grid)
        samples.add(label("突出显示只改图 2：样品附近的点画红色，其余变淡；只保留会筛掉"
                          "样品外的事件。下方数字里有不按样品筛时样品附近与样品外的密度比，"
                          "以及对齐检查：mask 与影片对齐时，比值最高处应在不平移的位置",
                          "FieldHint", wrap=True))

        holder = QWidget()
        layout = QVBoxLayout(holder)
        layout.setContentsMargins(0, 0, S["sm"], 0)
        layout.setSpacing(S["md"])
        for card in (criteria, samples, figures, linking):
            layout.addWidget(card)
        layout.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidget(holder)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setFixedWidth(480)
        return scroll

    def _figure_column(self):
        self.fig1_radio = radio("图 1 · 九宫格")
        self.fig2_radio = radio("图 2 · 光学图叠加")
        self.fig2d_radio = radio("图 2 · 事件密度")
        self.fig2d_radio.setToolTip("同一批事件画成密度（黑底 hot 色标），自动标出事件扎堆的位点；"
                                    "1c 会把它和点图一起保存")
        self.fig1_radio.setChecked(True)
        group = QButtonGroup(self)
        group.addButton(self.fig1_radio, 0)
        group.addButton(self.fig2_radio, 1)
        group.addButton(self.fig2d_radio, 2)
        group.idToggled.connect(lambda index, on: on and self._show_page(index))

        # each page a figure that zooms like MATLAB's (D-055)
        self.stack = QStackedWidget()
        self.live = {}
        for key, text in (("fig1", "图 1 尚未生成"), ("fig2", "图 2 尚未生成"),
                          ("fig2d", DENSITY_LATER)):
            self.live[key] = LiveFigure()
            self.live[key].show_text(text)
            self.stack.addWidget(self.live[key])
        # the rotatable ROIs, on both Fig.2 pages (D-057); one list, two views
        self.roi_tools = {}
        for key in ("fig2", "fig2d"):
            tool = RoiTool(on_change=self._roi_changed, on_select=self._roi_selected)
            self.roi_tools[key] = tool
            self.live[key].set_tool(tool)
        self.roi_button = button(
            "画 ROI", on_click=None,
            tip="在图 2 上画可旋转的分析 ROI：空白处拖出新框，框内拖动移动，拖角点缩放，"
                "拖圆点旋转，Delete 删除。画的时候显示全图；画完，预览改按选中的 ROI 计算")
        self.roi_button.setCheckable(True)
        self.roi_button.toggled.connect(self._roi_editing)
        self.roi_delete = button("删除 ROI", on_click=self._delete_roi,
                                 tip="删除选中的 ROI（也可以按 Delete）")
        self.roi_info = label("", "FieldHint", wrap=True)
        column = QVBoxLayout()
        column.setSpacing(S["sm"])
        column.addLayout(row(self.fig1_radio, self.fig2_radio, self.fig2d_radio, None,
                             self.roi_button, self.roi_delete,
                             button("另存当前图…", on_click=self._save_figure,
                                    tip="存成 1c 会存的 PNG（逐像素相同），或可缩放的 .pyzw")))
        column.addWidget(self.roi_info)
        column.addWidget(self.stack, 1)
        # under the figure, so the numbers stay in view while a field is edited
        result = Card("本遍结果")
        self.stats = label("尚未计算", "FieldHint", wrap=True)
        self.stats.setTextInteractionFlags(Qt.TextSelectableByMouse)
        result.add(self.stats)
        column.addWidget(result, 0)
        return column

    def _fit_screen(self):
        screen = QApplication.primaryScreen().availableGeometry()
        self.resize(min(1440, screen.width() - 60),
                    min(920, screen.height() - 60))

    # ------------------------------------------------------------------ worker
    def _start_worker(self):
        self.ready = False
        self.inflight = None
        self._stdout = b""
        command = ST.step_command("step3_preview.py")
        if self.proc is not None:
            self.proc.deleteLater()
        self.proc = QProcess(self)
        env = QProcessEnvironment.systemEnvironment()
        env.remove("SAFI_CONFIG")          # the settings come over stdin
        env.insert("PYTHONIOENCODING", "utf-8")
        env.insert("PYTHONUNBUFFERED", "1")
        self.proc.setProcessEnvironment(env)
        self.proc.setWorkingDirectory(M.HERE)
        self.proc.readyReadStandardOutput.connect(self._read_stdout)
        self.proc.readyReadStandardError.connect(self._read_stderr)
        self.proc.finished.connect(self._worker_finished)
        self.proc.errorOccurred.connect(self._worker_error)
        self._busy("启动预览进程…")
        self.proc.start(command[0], command[1:])
        # one process holds one pixel size (D-068): the size of the dataset
        # wanted, so a dataset of another size restarts it at its own
        wanted = getattr(self, "wanted_dataset", None) or self.dataset_box.currentData()
        self.proc_pixel = self._pixel_key(wanted)
        config = (self.cfg if self.proc_pixel is None
                  else dict(self.cfg, pixel_nm=self.proc_pixel, pixel_auto=False))
        # the settings, before anything else; Qt holds the write until started
        self.proc.write((json.dumps({"event": "config", "values": config})
                         + "\n").encode("ascii"))

    def _pixel_key(self, dataset):
        """None when ``dataset`` is analysed at pixel_nm, else its own size."""
        raw = scfg._dataset_mapping_value(self.cfg.get("dataset_pixel_nm"), dataset)
        try:
            return None if raw is None else float(raw)
        except ValueError:
            return None

    def _stop_worker(self):
        proc, self.proc = self.proc, None
        if proc is None or proc.state() == QProcess.NotRunning:
            return
        # a process stopped on purpose (another pixel size, D-068) is not a
        # crash: its finished signal must not report one
        for signal in (proc.finished, proc.errorOccurred):
            try:
                signal.disconnect()
            except (RuntimeError, TypeError):
                pass
        self.ready = False
        self.inflight = None
        proc.write(b'{"event": "quit"}\n')
        # mid-computation it reads the quit only when done; do not wait for that
        if not proc.waitForFinished(1500):
            proc.kill()
            proc.waitForFinished(2000)

    def _read_stdout(self):
        if self.proc is None:
            return
        self._stdout += bytes(self.proc.readAllStandardOutput())
        *lines, self._stdout = self._stdout.split(b"\n")
        for line in lines:
            try:
                message = json.loads(line.decode("utf-8", "replace"))
            except ValueError:
                continue
            self.handle(message)

    def _read_stderr(self):
        if self.proc is None:
            return
        text = bytes(self.proc.readAllStandardError()).decode("utf-8", "replace")
        self._stderr = (self._stderr + text.splitlines())[-60:]

    def _worker_finished(self, code, _status):
        if self.closing:
            return
        self.ready = False
        self.inflight = None
        tail = "\n".join(self._stderr[-8:])
        self._done(f"预览进程已退出（代码 {code}）；点「立即刷新」重新启动", "err")
        if tail:
            self.stats.setText(tail)

    def _worker_error(self, error):
        # a process that never started emits no finished signal
        if error == QProcess.FailedToStart and not self.closing:
            self.ready = False
            self.inflight = None
            self._done("预览进程无法启动：" + (self.proc.errorString()
                                              if self.proc else ""), "err")

    # ---------------------------------------------------------------- protocol
    def handle(self, message):
        event = message.get("event")
        if event == "ready":
            self.ready = True
            self.datasets = message.get("datasets") or {}
            self._done("预览进程就绪")
            self._fill_datasets()           # sends the first request
        elif event == "status":
            if message.get("id") == self.inflight:
                self._busy(message.get("text", ""), restart=False)
        elif event == "result":
            if message.get("id") != self.inflight:
                return
            self.inflight = None
            if message.get("ok"):
                self._show_result(message)
            else:
                self._done(f"出错：{message.get('error', '')}", "err")
            if self.dirty:
                self.dirty = False
                self.refresh()

    def request(self):
        """The request for what the window shows now; None if it cannot be made."""
        values, bad = coerce({key: var.get() for key, var in self.vars.items()})
        for key, widget in self.fields.items():
            mark_invalid(widget, key in bad)
        if bad:
            self._done("参数格式有误：" + "、".join(bad), "err")
            return None
        dataset, k = self.dataset_box.currentData(), self.k_box.currentData()
        if dataset is None or k is None:
            return None
        # the window's own ROIs (D-057), not the panel's: 「全图」 or ROI i of
        # this dataset's list, every request, so nothing stale stays behind
        rois = self.roi_lists.get(dataset) or []
        index = int(self.roi_box.currentData() or 0) if rois else 0
        values["mask_whole_im"] = not index
        values["analysis_rois_by_dataset"] = {dataset: rois} if rois else {}
        values["analysis_roi_index"] = index
        values["par_frame_select"] = [0, 0]
        row_index = self.row_box.currentData()
        # "live": the figures themselves, at 1c's own dpi, not PNGs (D-055)
        return {"dataset": dataset, "k": float(k),
                "row": -1 if row_index is None else int(row_index),
                "live": True,
                "density": self.fig2d_radio.isChecked(),
                "values": values}

    def refresh(self):
        self.debounce.stop()
        if self.proc is None or self.proc.state() == QProcess.NotRunning:
            if not self.closing:
                self._start_worker()
            return
        if not self.ready:
            return              # the ready message triggers the first request
        request = self.request()
        if request is None:
            return
        if self._pixel_key(request["dataset"]) != getattr(self, "proc_pixel", None):
            # another pixel size: its own process (D-068)
            if self.inflight is not None:
                self.dirty = True
                return
            self.wanted_dataset = request["dataset"]
            self._stop_worker()
            self._start_worker()
            return
        if self.inflight is not None:
            self.dirty = True
            return
        self.request_id += 1
        request["id"] = self.inflight = self.request_id
        self.proc.write((json.dumps(request) + "\n").encode("ascii"))
        self._busy("计算中…")

    # ----------------------------------------------------------------- results
    def _show_result(self, message):
        stats = message["stats"]
        # null: not drawn for these values (its page was not showing)
        self.density_stale = message.get("fig2_density") is None
        # a mask that cannot be used: nothing is generated, and 2c refuses the
        # same way (without any mask Fig.2 is drawn over a blank field, D-039)
        no_mask = (stats["mask_note"] + "\n\n运行 1c 时同样会拦下，不会自己生成底图"
                   if stats.get("mask_note") else "")
        self.notes = {
            "fig1": "本遍没有 flt_new 事件：1c 不会出图 1",
            "fig2": no_mask or "图 2 尚未生成",
            "fig2d": DENSITY_LATER if self.density_stale else (no_mask or "图 2 密度版尚未生成")}
        for key, field in (("fig1", "fig1"), ("fig2", "fig2"), ("fig2d", "fig2_density")):
            self.figures[key] = base64.b64decode(message.get(field) or "")
            self._render(key)
        self.stats.setText(stats_text(stats, self._row_label()))
        self._done(f"完成 · 用时 {stats['seconds']['total']:.1f} 秒")

    def _render(self, key):
        """One page: the figure (keeping a zoom on the same view), a PNG, or why not."""
        data, page = self.figures[key], self.live[key]
        if live.is_archive(data):
            try:
                page.show_figure(*live.read_pyzw(data), keep_view=True)
                return
            except Exception as exc:                 # noqa: BLE001
                page.show_text(f"这张图显示不了：{type(exc).__name__}: {exc}")
                return
        if data:
            page.show_png(data, note="预览进程没能发来可缩放的图，显示的是 PNG")
        else:
            page.show_text(self.notes[key])

    def _show_page(self, index):
        self.stack.setCurrentIndex(index)
        if index == 2 and self.density_stale:
            self.refresh()              # draws it for the values now in the window

    def _save_figure(self):
        key = ("fig1" if self.fig1_radio.isChecked()
               else "fig2d" if self.fig2d_radio.isChecked() else "fig2")
        data = self.figures[key]
        if not data:
            return
        stem = {"fig1": "Fig.1", "fig2": "Fig.2", "fig2d": "Fig.2_density"}[key]
        name = (f"preview_{stem}_"
                f"{self.dataset_box.currentData()}_{self._row_tag()}"
                f"_th{float(self.k_box.currentData() or 0):g}.png")
        try:
            name = os.path.join(scfg.resolve_out_dir(self.cfg.get("src"),
                                                     self.cfg.get("out")), name)
        except ValueError:
            pass
        archive = live.is_archive(data)
        path, _filter = QFileDialog.getSaveFileName(
            self, "保存预览图", name,
            "PNG (*.png);;可缩放的图 (*.pyzw)" if archive else "PNG (*.png)")
        if not path:
            return
        try:
            save_figure_bytes(data, path)
        except Exception as exc:                     # noqa: BLE001
            QMessageBox.warning(self, "保存失败", f"{type(exc).__name__}: {exc}")

    # ------------------------------------------------------------ the pickers
    def _fill_datasets(self):
        self.dataset_box.blockSignals(True)
        self.dataset_box.clear()
        for name, info in self.datasets.items():
            self.dataset_box.addItem(
                name if info.get("thresholds") else f"{name}（无 1a 结果）", name)
        usable = [i for i, info in enumerate(self.datasets.values())
                  if info.get("thresholds")]
        # after a restart for another pixel size, the dataset that asked for it
        wanted = self.dataset_box.findData(getattr(self, "wanted_dataset", None))
        self.dataset_box.setCurrentIndex(wanted if wanted >= 0 else
                                         usable[0] if usable else 0)
        self.dataset_box.blockSignals(False)
        self._dataset_changed()

    def _dataset_changed(self, _index=None):
        name = self.dataset_box.currentData()
        info = self.datasets.get(name) or {}
        self.k_box.blockSignals(True)
        self.k_box.clear()
        for k in info.get("thresholds", []):
            self.k_box.addItem(f"k = {k:g}", float(k))
        try:
            wanted = scfg.k_for_dataset(name, self.cfg)
        except (ValueError, TypeError):
            wanted = None
        index = self.k_box.findData(float(wanted)) if wanted is not None else -1
        self.k_box.setCurrentIndex(index if index >= 0 else self.k_box.count() - 1)
        self.k_box.blockSignals(False)
        self._fill_rois(name)
        if info.get("error"):
            self._done(info["error"], "err")
        else:
            self.refresh()

    def _panel_rois(self, name):
        """The analysis ROIs the panel gives ``name`` now; [] for the whole field."""
        try:
            rois = scfg.analysis_rois_for_dataset(
                name, dict(self.cfg, analysis_roi_index=0, par_frame_select=[0, 0]))
        except (ValueError, KeyError, TypeError):
            rois = None
        return copy.deepcopy(list(rois or []))

    def _fill_rois(self, name, select_id=None):
        """The ROI box for ``name``: 「全图」 and each ROI of its list (D-057)."""
        first = name not in self.roi_lists
        if first:
            self.roi_initial[name] = self._panel_rois(name)
            self.roi_lists[name] = copy.deepcopy(self.roi_initial[name])
        rois = self.roi_lists[name]
        ids = [roi["id"] for roi in rois]
        keep = self.roi_box.currentData()
        self.roi_box.blockSignals(True)
        self.roi_box.clear()
        self.roi_box.addItem("全图", 0)
        for index, roi in enumerate(rois, 1):
            self.roi_box.addItem(f"第 {index} 个 · {roi.get('name') or roi['id']}", index)
        if self.roi_editing:
            chosen = 0                          # drawing: the whole field
        elif select_id in ids:
            chosen = ids.index(select_id) + 1
        elif first:
            chosen = 1 if rois else 0           # the panel's ROIs, as 1c runs them
        else:
            chosen = keep if isinstance(keep, int) and 0 <= keep <= len(rois) else 0
        self.roi_box.setCurrentIndex(self.roi_box.findData(chosen))
        self.roi_box.blockSignals(False)
        self.roi_count = len(rois)
        for widget in (self.roi_label, self.roi_box):
            widget.setVisible(bool(rois) or self.roi_editing)
        selected = (ids[chosen - 1] if chosen else
                    (self.roi_tools["fig2"].selected_id if self.roi_tools["fig2"].selected_id in ids
                     else (ids[-1] if ids else None)))
        for tool in self.roi_tools.values():
            tool.set_rois(rois, self.roi_next.get(name), selected_id=selected)
        self._roi_readout()

    # -------------------------------------------------------------- the ROIs
    def _roi_tool(self):
        return self.roi_tools["fig2d" if self.fig2d_radio.isChecked() else "fig2"]

    def _roi_changed(self, tool):
        """A rectangle was drawn, moved, resized, turned or deleted."""
        name = self.dataset_box.currentData()
        if name is None:
            return
        self.roi_lists[name] = copy.deepcopy(tool.rois)
        self.roi_next[name] = tool.next_id
        previewing = bool(self.roi_box.currentData())
        self._fill_rois(name, select_id=tool.selected_id)
        if previewing and not self.roi_editing:
            self.debounce.start()               # the previewed ROI changed

    def _roi_selected(self, tool):
        for other in self.roi_tools.values():
            if other is not tool:
                other.selected_id = tool.selected_id
                other.refresh()
        self._roi_readout()

    def _roi_editing(self, on):
        self.roi_editing = bool(on)
        self.roi_button.setText("完成 ROI" if on else "画 ROI")
        for tool in self.roi_tools.values():
            tool.set_editing(on)
        name = self.dataset_box.currentData()
        if on:
            if self.fig1_radio.isChecked():
                self.fig2_radio.setChecked(True)
            if self.roi_box.currentData():      # draw over the whole field
                self.roi_box.setCurrentIndex(0)
        if name is not None:
            # done: preview the ROI picked last, as 1c will run it
            self._fill_rois(name, select_id=None if on else self._roi_tool().selected_id)
            if not on and self.roi_box.currentData():
                self.refresh()

    def _delete_roi(self):
        if not self._roi_tool().delete_selected():
            self._done("先在图 2 上点选一个 ROI")

    def _roi_readout(self):
        tool = self.roi_tools["fig2"]
        roi = tool.selected()
        try:
            pixel_um = scfg.pixel_for(self.dataset_box.currentData(), self.cfg) / 1000.0
        except ValueError:
            pixel_um = float(self.cfg.get("pixel_nm") or 0) / 1000.0
        parts = []
        if self.roi_editing:
            parts.append("在图 2 上：空白处拖出新框；框内拖动移动，拖角点缩放，拖边中点改一边，"
                         "拖圆点旋转；Delete 删除。滚轮照样缩放")
        if roi is not None and (self.roi_editing or self.roi_count):
            parts.append(
                f"{roi['name']}：{roi['width_px']:.1f} × {roi['height_px']:.1f} px"
                + (f"（{roi['width_px'] * pixel_um:.2f} × {roi['height_px'] * pixel_um:.2f} µm，"
                   f"{roi['width_px'] * roi['height_px'] * pixel_um ** 2:.2f} µm²）"
                   if pixel_um > 0 else "")
                + f"，转角 {roi['angle_deg']:.1f}°")
        if self.roi_count and not self.roi_editing:
            parts.append("上方「ROI」选「全图」或某个 ROI；「应用到面板」时写进事件筛选页的分析区域")
        self.roi_info.setText("　".join(parts))
        self.roi_info.setVisible(bool(parts))
        self.roi_delete.setEnabled(self.roi_editing and roi is not None)

    def _changed_rois(self):
        """The datasets whose ROIs differ from the panel's."""
        def canon(rois):
            return json.dumps(rois, sort_keys=True)
        return [name for name, rois in self.roi_lists.items()
                if canon(rois) != canon(self.roi_initial.get(name, []))]

    def _ask_roi_scope(self, names):
        """Where the window's ROIs go: "batch", "own", "skip" or None (cancel)."""
        ask = QMessageBox(self)
        ask.setWindowTitle("ROI 写到哪里")
        ask.setText("预览里改过 ROI 的样品：" + "、".join(names))
        choices = {}
        if len(names) == 1:
            ask.setInformativeText(
                "「本批全部样品」：没有单独设置 ROI 的样品都用这组。\n"
                "「只用于此样品」：只给这个样品单独设置。\n"
                "每个 ROI 单独分析，同一批样品的 ROI 个数要相同。")
            choices[ask.addButton("本批全部样品", QMessageBox.AcceptRole)] = "batch"
            choices[ask.addButton(f"只用于 {names[0]}", QMessageBox.AcceptRole)] = "own"
        else:
            choices[ask.addButton("各自单独设置", QMessageBox.AcceptRole)] = "own"
        choices[ask.addButton("ROI 不应用", QMessageBox.DestructiveRole)] = "skip"
        ask.addButton("取消", QMessageBox.RejectRole)
        ask.exec()
        return choices.get(ask.clickedButton())

    def _write_rois(self, names, scope):
        """The edited ROIs into analysis_rois_by_dataset, as the 画 ROI… button."""
        mapping = json.loads(self.model.get("analysis_rois_by_dataset") or "{}")
        batch = scfg.BATCH_ROI_KEY
        for name in names:
            rois = copy.deepcopy(self.roi_lists[name])
            if scope == "batch":
                if rois:
                    mapping[batch] = rois
                else:
                    mapping.pop(batch, None)
                mapping.pop(name, None)         # this sample follows the batch
            elif rois:
                mapping[name] = rois
            else:
                mapping.pop(name, None)
        self.model.set("analysis_rois_by_dataset", json.dumps(mapping, ensure_ascii=False))
        self.model.set("mask_whole_im", "0" if any(mapping.values()) else "1")

    def _fill_rows(self):
        try:
            rows = scfg.parse_sgm_flt(self.vars["sgm_flt"].get())
        except ValueError:
            return                  # marked red when the request is built
        keep = self.row_box.currentData()
        self.row_box.blockSignals(True)
        self.row_box.clear()
        if not rows:
            self.row_box.addItem("单遍 · σ 窗口取 sigma 下 / 上", -1)
        for index, (sx, sy) in enumerate(rows):
            tail = " · 规范名" if index == len(rows) - 1 else ""
            self.row_box.addItem(f"sgm{sx:g}（σ 下限 {sx:g}, {sy:g}）{tail}", index)
        found = self.row_box.findData(keep) if keep is not None else -1
        self.row_box.setCurrentIndex(found if found >= 0
                                     else self.row_box.count() - 1)
        self.row_box.blockSignals(False)
        self.sigma_note.setText(
            "sgm_flt 非空：每遍的 σ 下限取它的行，「sigma 下」不起作用；"
            "上限仍取「sigma 上」。" if rows else
            "sgm_flt 为空：单遍，σ 窗口就是「sigma 下 / 上」。")

    def _row_label(self):
        index = self.row_box.currentData()
        if index is None or index < 0:
            return ""
        return f"sgm_flt 第 {index + 1}/{self.row_box.count()} 行"

    def _row_tag(self):
        text = self.row_box.currentText()
        return text.split("（", 1)[0] if text.startswith("sgm") else "single"

    # ------------------------------------------------------------------ edits
    def _edited(self, key):
        if key == "sgm_flt":
            self._fill_rows()
        if key.startswith("use_") or key == "sample_mode":
            self._refresh_enabled()
        if self.auto.isChecked():
            self.debounce.start()
        elif not self.inflight:
            self._done("参数已修改 · 点「立即刷新」查看")

    def _refresh_enabled(self):
        for flag, *_rest in (*CRITERIA, ("use_frame_n",)):
            on = self.vars[flag].get() == "1"
            for widget in self.flag_widgets.get(flag, []):
                widget.setEnabled(on)
        # read only when the events near the sample are told apart (D-059)
        on = self.vars["sample_mode"].get() != "off"
        for widget in self.flag_widgets.get("sample_mode", []):
            widget.setEnabled(on)

    def _apply(self):
        values, bad = coerce({key: var.get() for key, var in self.vars.items()})
        if bad:
            QMessageBox.warning(self, "参数格式有误",
                                "先改正这些字段：" + "、".join(bad))
            return
        changed = [key for key, var in self.vars.items()
                   if var.get().strip() != self.initial[key].strip()]
        swept = [key for key in changed if key in SWEEP_KEYS
                 and "," in self.model.get(key).replace("，", ",")]
        if swept and QMessageBox.question(
                self, "覆盖多值扫描",
                "这些字段在面板上是多值扫描，应用后改为预览里的单个值：\n"
                + "、".join(swept)) != QMessageBox.Yes:
            return
        # the ROIs drawn here (D-057): asked before anything is written
        roi_names = self._changed_rois()
        scope = self._ask_roi_scope(roi_names) if roi_names else "skip"
        if scope is None:
            return
        for key in changed:
            self.model.set(key, self.vars[key].get().strip())
        if scope in ("batch", "own"):
            self._write_rois(roi_names, scope)
            changed = changed + ["analysis_rois_by_dataset", "mask_whole_im"]
        self.changed = changed
        self.applied = True
        self.accept()

    # ----------------------------------------------------------------- status
    def _busy(self, text, restart=True):
        if restart or self.busy_since is None:
            self.busy_since = time.monotonic()
        self.busy_text = text
        self.progress.show()
        self.ticker.start()
        self._tick()

    def _tick(self):
        if self.busy_since is None:
            return
        elapsed = time.monotonic() - self.busy_since
        self.status.setText(f"{self.busy_text}（{elapsed:.0f} 秒）"
                            if elapsed >= 1 else self.busy_text)

    def _done(self, text, tone=""):
        self.busy_since = None
        self.ticker.stop()
        self.progress.hide()
        self.status.setText(text)
        self.status.setObjectName("NoteErr" if tone == "err" else "StatusText")
        self.status.style().unpolish(self.status)
        self.status.style().polish(self.status)

    def _fit_figure(self):
        """The shown figure back to its whole view."""
        for page in self.live.values():
            if page.isVisible():
                page.fit_view()

    def follow_panel(self, on=True):
        """Let the 事件筛选 page drive this window (D-063, review 5.2): each
        page edit is copied in and becomes the new baseline, so 「应用到面板」
        only carries what was changed here."""
        self.follow.show()
        self.follow.setChecked(on)
        if not self._following:
            # following, the page is where the values are edited: the copy
            # here would only take room from the figures
            self.follow.toggled.connect(
                lambda checked: self.parameter_column.setVisible(not checked))
        self.parameter_column.setVisible(not on)
        if self._following:
            return
        for key in self.vars:
            var = self.model.vars.get(key)
            if var is None:
                continue
            slot = (lambda _value, key=key: self._from_panel(key))
            var.changed.connect(slot)
            self._following.append((var, slot))

    def _from_panel(self, key):
        if self.closing or not self.follow.isChecked():
            return
        text = self.model.get(key)
        if key in SWEEP_KEYS and "," in text.replace("，", ","):
            # a sweep field previews the pass the run ends on
            text = text.replace("，", ",").split(",")[-1].strip()
        self.initial[key] = text
        if self.vars[key].get() != text:
            self.vars[key].set(text)

    def done(self, result):
        self.closing = True
        for var, slot in self._following:
            try:
                var.changed.disconnect(slot)
            except (RuntimeError, TypeError):
                pass
        self._following = []
        self.debounce.stop()
        self.ticker.stop()
        self._stop_worker()
        super().done(result)

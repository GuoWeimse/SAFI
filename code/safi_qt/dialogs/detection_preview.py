"""Frame-by-frame detection preview dialog (ThunderSTORM Preview equivalent).

Shows the frame with the detector's pre-fit candidates (red crosses) and the
fitted localisations (cyan circles) overlaid. A slider + prev/next buttons
navigate the analysable range; results are cached per frame. A range of frames
can be exported as an animated GIF or an MJPG AVI.

The display range (ImageJ's Image > Adjust > Brightness/Contrast) is held
across frames rather than recomputed per frame: autoscaling every frame makes
the background brightness jump while you step through, which reads as the data
changing when only the scaling did.

Brightness, contrast, gamma and the colour table (D-060, safi_frame_tone)
reshape the picture within that range, so they also work under 逐帧自动 and
with a locked range. They are display only -- detection, the filter and the
config never see them -- and the GIF/AVI export writes what the preview shows.

Works with both engines: matlab (safi_detect) and thunderstorm (v1.3 port).
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QHBoxLayout, QLabel, QMessageBox,
    QPushButton, QSlider, QSpinBox, QVBoxLayout, QFileDialog, QProgressBar,
    QDoubleSpinBox,
    QApplication, QLineEdit, QWidget,
)

from ..widgets import Card, FieldGrid, Pair, S, label as _label

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import safi_frame_tone as frame_tone  # noqa: E402

# matplotlib 默认 DejaVu Sans 不含中文字形，标题/图例会渲染成方块；
# 优先使用系统中文字体（Windows 必有 YaHei/SimHei）。
_CJK_FONTS = ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "PingFang SC")

_EXPORT_DPI = 72     # preview video resolution (7 in × 72 ≈ 504 px)
_EXPORT_MS = 200     # GIF frame duration / AVI frame period (5 fps)
_PLAY_FPS = 5.0      # default auto-play speed
_EXPORT_MAX = 600    # frames rendered per export without confirmation

# Brightness/contrast sliders are integers; the display range is a float, so
# the slider position is a fraction of the frame's own data range.
_BC_STEPS = 1000
_AUTO_LO, _AUTO_HI = 1.0, 99.5    # the percentiles "自动" uses

# Brightness / contrast / gamma sliders (D-060): positions -100..100, 0 the
# neutral setting. Brightness is linear (-100 %..+100 %); contrast and gamma
# are logarithmic, 5 ** (pos / 100), so 0.2..5 with 1 in the middle and
# halving as far from the centre as doubling.
_TONE_STEPS = 100
_TONE_LOG_BASE = 5.0


def _tone_to_pos(key, value):
    """Slider position for a brightness, contrast or gamma value."""
    if key == "brightness":
        return int(round(float(value) * _TONE_STEPS))
    return int(round(_TONE_STEPS * math.log(float(value))
                     / math.log(_TONE_LOG_BASE)))


def _pos_to_tone(key, pos):
    """The value a slider position stands for (contrast/gamma to 0.01,
    the precision their boxes show)."""
    if key == "brightness":
        return int(pos) / _TONE_STEPS
    return round(_TONE_LOG_BASE ** (int(pos) / _TONE_STEPS), 2)

# Extra frames read either side of the in-situ background window. At the
# shipped 1000/1000 window one navigation step would otherwise re-read 2001
# frames; with a margin, that many consecutive steps come out of the cache.
_WINDOW_MARGIN = 120


def _ensure_cjk_font():
    import matplotlib as mpl
    from matplotlib import font_manager
    sans = list(mpl.rcParams["font.sans-serif"])
    if sans and sans[0] in _CJK_FONTS:
        return
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in _CJK_FONTS:
        if name in available:
            mpl.rcParams["font.sans-serif"] = [name] + sans
            mpl.rcParams["axes.unicode_minus"] = False
            return


class DetectionPreviewDialog(QDialog):
    """Navigate through a movie with detection results overlaid on each frame."""

    # the locked display window, shared by every preview dialog in this
    # session (class attribute: survives closing/reopening the dialog)
    _shared_range = None
    # the export frame span and step, kept the same way. Switching samples
    # *inside* one dialog already clamped rather than reset, but the usual
    # way to move to the next concentration is to close the preview and open
    # it from the main window again -- and every new dialog started over at
    # "current frame + 99", so the same range had to be re-typed per sample.
    _export_span = None
    # brightness / contrast / gamma / colour table (D-060), kept the same
    # way: set once, every sample and every later preview this session is
    # shown alike. None = the neutral settings.
    _tone = None

    def __init__(self, parent, src, start_frame, engine, cfg, dataset_name,
                 datasets=None):
        super().__init__(parent)
        self.src = src
        self.engine = engine
        self.cfg = cfg
        self.dataset = dataset_name
        # selectable samples: a multi-concentration experiment previews any
        # enabled dataset without reopening the dialog
        self.datasets = list(datasets) if datasets else [dataset_name]
        if dataset_name not in self.datasets:
            self.datasets.insert(0, dataset_name)
        # frame_idx → (cand, fit, props); props carries each fitted point's
        # filterable quantities (σx/σy in nm, intensity) so the σ/intensity
        # windows can be retuned without re-detecting, the way ThunderSTORM's
        # results-table filter retunes without re-running the analysis
        self.cache = {}
        self.current_frame_data = None
        self._win = None         # (lo, hi) of the cached raw window
        self._win_stack = None

        # Only frames with a full background window on both sides can be
        # previewed, because those are the only ones step 2a will analyse
        # (run_multi clamps to the same range). Outside it the old code read a
        # short stack, so insitu_background raised, or -- worse, when the movie
        # was long enough -- indexed the corrected stack negatively and showed
        # a different frame than the label claimed.
        self.bkg_back = int(cfg.get("bkg_back", 1000))
        self.bkg_fwd = int(cfg.get("bkg_fwd", 1000))
        self._compute_insitu()
        self._compute_window()
        self.frame_idx = min(max(int(start_frame), self.lo_ok), self.hi_ok - 1)

        # Display range, in data units. ``_domain`` is what the two sliders
        # span; both are set from the first frame and then held, so stepping
        # through frames does not rescale the picture under the operator.
        # 逐帧自动 is on by default and overrides the held range per frame;
        # turning it off (or any manual range action) fixes the range again
        # (see _effective_range / _on_frame_auto_changed).
        self.vmin = None
        self.vmax = None
        self._domain = None
        # brightness / contrast / gamma / colour table on top of that range
        self.tone = frame_tone.clean(DetectionPreviewDialog._tone)

        self._update_title()
        self.resize(1060, 720)
        self._build_ui()
        self._load_frame(self.frame_idx)

    def _compute_insitu(self):
        """Whether the previewed image is the in-situ corrected one.

        The TS engine analyses whichever image ts_input selects, so the
        preview has to show that one -- a preview of a different image than
        the run will see is worse than no preview. Depends on the engine,
        so it is recomputed on every algorithm switch.
        """
        ts_raw = str(self.cfg.get("ts_input", "insitu")) == "raw"
        self.insitu = (self.cfg.get("bkg_mode", "insitu") == "insitu"
                       and not (self.engine == "thunderstorm" and ts_raw))

    def _compute_window(self):
        """Analysable frame range for the current movie (see note above)."""
        import safi_io as sio
        if self.insitu:
            self.lo_ok, self.hi_ok = sio.insitu_window(
                len(self.src), self.bkg_back, self.bkg_fwd)
            if self.hi_ok - self.lo_ok < 1:
                raise ValueError(
                    f"{self.dataset}: 共 {len(self.src)} 帧，扣掉前 "
                    f"{self.bkg_back} / 后 {self.bkg_fwd} 帧的背景窗口后"
                    "没有可预览的帧")
        else:
            self.lo_ok, self.hi_ok = 0, len(self.src)

    def _update_title(self):
        self.setWindowTitle(f"检测预览 — {self.dataset} ({self.engine})")

    def _effective_ts_threshold(self):
        """Per-dataset formula if set, else the global one (dataset_ts_threshold)."""
        try:
            import safi_config as scfg
            override = scfg.ts_threshold_for_dataset(self.dataset, self.cfg)
        except Exception:                               # noqa: BLE001
            override = None
        return (override
                or str(self.cfg.get("ts_threshold") or "std(Wave.F1)"))

    def _apply_wavelet_override(self):
        """Per-dataset wavelet order/scale (dataset_ts_wavelet_*), if any."""
        try:
            import safi_config as scfg
            order, scale = scfg.ts_wavelet_for_dataset(self.dataset, self.cfg)
        except Exception:                               # noqa: BLE001
            return
        if order is not None:
            self._ts_filter_params["ts_wavelet_order"][1].setText(str(order))
        if scale is not None:
            self._ts_filter_params["ts_wavelet_scale"][1].setText(str(scale))

    def _switch_dataset(self, name):
        """Open another enabled dataset in place, resetting per-movie state."""
        if name == self.dataset:
            return
        try:
            import safi_io as sio
            import safi_store as store
            src = sio.open_source(store.dataset_path(name, self.cfg))
        except Exception as exc:                    # noqa: BLE001
            QMessageBox.critical(self, "无法读取影片",
                                 f"{name}: {type(exc).__name__}: {exc}")
            return
        self.dataset = name
        self.src = src
        self.cache = {}
        self._win = None
        self._win_stack = None
        if not self.chk_lock.isChecked():
            self.vmin = self.vmax = None
            self._domain = None
        self.current_frame_data = None
        # the threshold box follows the per-dataset formula, the way the run
        # will: dataset_ts_threshold wins over the global ts_threshold
        self.det_ts_threshold.setText(self._effective_ts_threshold())
        self._apply_wavelet_override()
        try:
            self._compute_window()
        except ValueError as exc:
            QMessageBox.critical(self, "该样品无法预览", str(exc))
            return
        self._update_title()
        self.slider.setRange(self.lo_ok, self.hi_ok - 1)
        first, last = self.lo_ok, self.hi_ok - 1
        sf = getattr(self, "spin_frame", None)
        if sf is not None:
            sf.setRange(first, last)
        # keep the operator's export range across samples: only clamp into
        # the new movie's analysable span instead of resetting to 0/0+99,
        # which forced re-entering the same range for every concentration
        self._apply_export_span(first, last)
        self.frame_idx = first
        self._load_frame(first)

    def _switch_engine(self, engine):
        """Retune the preview onto the other engine without reopening.

        The analysable window can change with the engine (ts_input=raw frees
        the whole movie for the TS engine, matlab needs the background
        window), so the window and the export range are recomputed too.
        """
        if engine == self.engine:
            return
        self.engine = engine
        self.cache = {}
        unit = ("光子（TS 引擎经相机换算）"
                if engine == "thunderstorm" else "counts")
        self.chk_int.setToolTip(f"单位：{unit}；上限可填 inf")
        self._refresh_criteria_availability()
        self._refresh_detect_param_visibility()
        try:
            self._compute_insitu()
            self._compute_window()
        except ValueError as exc:
            QMessageBox.critical(self, "该算法无法预览", str(exc))
            return
        self._update_title()
        self.slider.setRange(self.lo_ok, self.hi_ok - 1)
        first, last = self.lo_ok, self.hi_ok - 1
        sf = getattr(self, "spin_frame", None)
        if sf is not None:
            sf.setRange(first, last)
        # same retention rule on engine switch: clamp, don't reset
        self._apply_export_span(first, last)
        self.frame_idx = min(max(self.frame_idx, first), last)
        self._load_frame(self.frame_idx)

    def _build_ui(self):
        from PySide6.QtWidgets import QComboBox
        # one-screen layout, no scrolling: image and navigation on the left,
        # every parameter/control row in a right-hand column. The controls
        # used to stack into one long vertical strip whose natural size far
        # exceeded the screen, which is what forced the scroll area.
        outer = QVBoxLayout(self)          # 顶部选择行 + 双栏主体
        outer.setContentsMargins(S["lg"], S["lg"], S["lg"], S["lg"])
        outer.setSpacing(S["md"])
        cfg = self.cfg
        body = QHBoxLayout()            # 左：画布/信息/导航  右：控制栏
        body.setSpacing(S["lg"])
        layout = QVBoxLayout()          # 左列（沿用各处 add 调用的名字）
        layout.setSpacing(S["sm"])
        self._side = QVBoxLayout()      # 右列：参数/筛选/导出
        self._side.setSpacing(S["md"])
        side_host = QWidget()
        side_host.setLayout(self._side)
        # A fixed side column instead of a stretch ratio: these controls are
        # labels and short numeric fields, so extra width only spreads them
        # apart. Everything left over goes to the image, which is the thing
        # the operator is actually looking at.
        side_host.setFixedWidth(392)
        # ...and the column scrolls, because its natural height is 1046 px on
        # the matlab engine and 1286 px on ThunderSTORM -- taller than a 1080p
        # screen's usable area. Only the controls scroll; the image never does,
        # which is what made the old whole-dialog scroll area unusable.
        from PySide6.QtWidgets import QScrollArea
        side_scroll = QScrollArea()
        side_scroll.setWidget(side_host)
        side_scroll.setWidgetResizable(True)
        side_scroll.setFrameShape(QScrollArea.NoFrame)
        side_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        side_scroll.setFixedWidth(392 + 16)
        self._side_scroll = side_scroll
        body.addLayout(layout, stretch=1)
        body.addWidget(side_scroll, stretch=0)
        outer.addLayout(body)
        self._outer = outer

        # -- sample and algorithm selectors, both live while the dialog is
        #    open: neither should require closing and reopening the preview
        top = QHBoxLayout()
        if len(self.datasets) > 1:
            top.addWidget(QLabel("样品"))
            self.dataset_combo = QComboBox()
            self.dataset_combo.addItems(self.datasets)
            self.dataset_combo.setCurrentText(self.dataset)
            self.dataset_combo.currentTextChanged.connect(self._switch_dataset)
            top.addWidget(self.dataset_combo, stretch=1)
        top.addWidget(QLabel("算法"))
        self.engine_combo = QComboBox()
        self.engine_combo.addItem("matlab", "matlab")
        self.engine_combo.addItem("thunderstorm", "thunderstorm")
        self.engine_combo.setCurrentIndex(
            1 if self.engine == "thunderstorm" else 0)
        self.engine_combo.currentIndexChanged.connect(
            lambda _i: self._switch_engine(self.engine_combo.currentData()))
        top.addWidget(self.engine_combo)
        top.addStretch(1)
        outer.insertLayout(0, top)

        # -- detection parameters: the first layer, the ones that decide the
        #    candidate set itself. Each engine shows its own set (and within
        #    an engine, the mode decides: th_mode=abs reveals th_abs, the TS
        #    filter choice reveals that filter's parameters), mirroring the
        #    detect page. Edits clear the cache and re-detect the current
        #    frame; they are preview-local and do not write back to config.
        def _dedit(width=64):
            edit = QLineEdit()
            edit.setFixedWidth(width)
            edit.editingFinished.connect(self._on_detect_param_changed)
            return edit

        # One card, one grid per engine. These used to be a single horizontal
        # strip each: with five (matlab) or eleven (TS) labelled controls on
        # one line, the surplus width was distributed *between* them, so the
        # row read as scattered fragments rather than a parameter list. A grid
        # puts every label in one column and every field in the next, and the
        # leftover width sits in a third column where it costs nothing.
        det_card = Card("检测参数", "预览本地生效，不写回配置")
        self.det_card = det_card
        self._side.addWidget(det_card)

        # The row container *is* the grid: wrapping a FieldGrid in a bare
        # QWidget left the parent without a layout, so the fields were laid
        # out at (0,0) with a default size and never appeared.
        self.matlab_det_row = FieldGrid(72)
        mgrid = self.matlab_det_row
        self.det_k = _dedit(); self.det_k.setText(str(cfg.get("k", 7.0)))
        mgrid.add_row("阈值 k", self.det_k, unit="× 标准差")
        self.det_th_mode = QComboBox()
        self.det_th_mode.addItem("k·std", "kstd")
        self.det_th_mode.addItem("固定计数", "abs")
        self.det_th_mode.setCurrentIndex(
            0 if str(cfg.get("th_mode", "kstd")) != "abs" else 1)
        self.det_th_mode.currentIndexChanged.connect(
            self._on_th_mode_changed)
        mgrid.add_row("阈值方式", self.det_th_mode)
        self.det_th_abs = _dedit()
        self.det_th_abs.setText(str(cfg.get("th_abs", 500)))
        mgrid.add_row("固定计数", self.det_th_abs, unit="counts")
        self.det_mask = _dedit(); self.det_mask.setText(str(cfg.get("mask_sz", 13)))
        mgrid.add_row("拟合窗", self.det_mask, unit="px")
        self.det_mode = QComboBox()
        for value, text in (("b-c", "b-c"), ("a-c", "a-c")):
            self.det_mode.addItem(text, value)
        self.det_mode.setCurrentText(str(cfg.get("mode", "b-c")))
        self.det_mode.currentIndexChanged.connect(self._on_detect_param_changed)
        mgrid.add_row("带通", self.det_mode)
        det_card.add(self.matlab_det_row)

        self.ts_det_row = FieldGrid(72)
        tgrid = self.ts_det_row
        self.det_ts_filter = QComboBox()
        for value, text in (
                ("compound_wavelet", "Compound wavelet"),
                ("gaussian", "Gaussian"),
                ("lowered_gaussian", "Lowered Gaussian"),
                ("difference_of_gaussians", "DoG"),
                ("difference_of_box", "DoB"),
                ("box", "Box"),
                ("median", "Median"),
                ("empty", "无滤波")):
            self.det_ts_filter.addItem(text, value)
        self.det_ts_filter.setCurrentIndex(0)
        if str(cfg.get("ts_filter", "compound_wavelet")) in {
                self.det_ts_filter.itemData(i)
                for i in range(self.det_ts_filter.count())}:
            self.det_ts_filter.setCurrentText(
                "Compound wavelet" if cfg.get("ts_filter")
                == "compound_wavelet" else str(cfg.get("ts_filter")))
        self.det_ts_filter.currentIndexChanged.connect(
            self._on_ts_filter_changed)
        tgrid.add_row("滤波器", self.det_ts_filter)
        _want_filter = str(cfg.get("ts_filter", "compound_wavelet"))
        for _i in range(self.det_ts_filter.count()):
            if self.det_ts_filter.itemData(_i) == _want_filter:
                self.det_ts_filter.setCurrentIndex(_i)
                break
        # per-filter parameters; visibility follows the filter combo
        self._ts_filter_params = {}
        # The label handle is kept because visibility follows the filter combo:
        # a grid row whose label and field are both hidden collapses to zero
        # height, so only the selected filter's parameters take up space.
        def _tsparam(key, text, width=64, unit=""):
            lab = _label(text, "FieldLabel")
            edit = _dedit(width)
            edit.setText(str(cfg.get(key, "")))
            tgrid.add_row("", edit, lead=lab, unit=unit)
            self._ts_filter_params[key] = (lab, edit)
        _tsparam("ts_wavelet_order", "小波阶数")
        _tsparam("ts_wavelet_scale", "小波尺度")
        _tsparam("ts_gauss_sigma", "高斯 σ", unit="px")
        _tsparam("ts_dog_sigma1", "DoG σ₁", unit="px")
        _tsparam("ts_dog_sigma2", "DoG σ₂", unit="px")
        _tsparam("ts_dob_size1", "DoB 尺寸₁", unit="px")
        _tsparam("ts_dob_size2", "DoB 尺寸₂", unit="px")
        _tsparam("ts_box_size", "方框尺寸", unit="px")
        _tsparam("ts_median_size", "中值尺寸", unit="px")
        self.det_ts_med_pattern = QComboBox()
        self.det_ts_med_pattern.addItem("box", "box")
        self.det_ts_med_pattern.addItem("cross", "cross")
        _med_lab = _label("中值形状", "FieldLabel")
        self._ts_filter_params["ts_median_pattern"] = (
            _med_lab, self.det_ts_med_pattern)
        tgrid.add_row("", self.det_ts_med_pattern, lead=_med_lab)
        self.det_ts_threshold = QLineEdit(self._effective_ts_threshold())
        self.det_ts_threshold.editingFinished.connect(
            self._on_detect_param_changed)
        tgrid.add_row("阈值公式", self.det_ts_threshold, wide=True)
        self.det_ts_sigma = _dedit(); self.det_ts_sigma.setText(
            str(cfg.get("ts_sigma", 1.6)))
        tgrid.add_row("拟合 σ", self.det_ts_sigma, unit="px")
        self.det_ts_radius = _dedit(); self.det_ts_radius.setText(
            str(cfg.get("ts_fitting_radius", 3)))
        tgrid.add_row("拟合半径", self.det_ts_radius, unit="px")
        det_card.add(self.ts_det_row)
        self._refresh_detect_param_visibility()
        self._apply_wavelet_override()

        # -- matplotlib canvas --
        import matplotlib
        matplotlib.use("Agg")
        _ensure_cjk_font()
        import matplotlib.pyplot as plt
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
        self.plt = plt
        self.fig, self.ax = plt.subplots(figsize=(6.2, 4.9))
        self.canvas = FigureCanvasQTAgg(self.fig)
        layout.addWidget(self.canvas, stretch=1)

        # -- info label --
        self.info_label = QLabel("")
        self.info_label.setStyleSheet("font-size:9pt; padding:2px;")
        self.info_label.setWordWrap(True)
        self.info_label.setMaximumWidth(520)
        layout.addWidget(self.info_label)

        # -- navigation bar --
        nav = QHBoxLayout()
        self.btn_prev = QPushButton("◀")
        self.btn_prev.setToolTip("上一帧（←）")
        self.btn_prev.clicked.connect(self._prev_frame)
        self.btn_next = QPushButton("▶")
        self.btn_next.setToolTip("下一帧（→）")
        self.btn_next.clicked.connect(self._next_frame)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(self.lo_ok, self.hi_ok - 1)
        self.slider.setValue(self.frame_idx)
        self.slider.valueChanged.connect(self._on_slider)
        # a typeable frame number: stepping with the slider through a
        # 5798-frame movie to reach frame 4321 is not a workflow
        self.spin_frame = QSpinBox()
        self.spin_frame.setRange(self.lo_ok, self.hi_ok - 1)
        self.spin_frame.setValue(self.frame_idx)
        self.spin_frame.setFixedWidth(96)
        self.spin_frame.setKeyboardTracking(False)
        self.spin_frame.setToolTip("直接键入帧号回车跳转")
        self.spin_frame.valueChanged.connect(self._on_frame_spin)
        self.frame_label = QLabel(f"/ {self.hi_ok - 1}")
        self.frame_label.setMinimumWidth(52)
        nav.addWidget(self.btn_prev)
        nav.addWidget(self.spin_frame)
        nav.addWidget(self.frame_label)
        nav.addWidget(self.slider, stretch=1)
        nav.addWidget(self.btn_next)
        # markers on/off: off shows (and exports) the clean, unmarked frame
        self.chk_markers = QCheckBox("标记")
        self.chk_markers.setChecked(True)
        self.chk_markers.setToolTip(
            "叠加检测/拟合标记；取消勾选则预览与 GIF/AVI 导出均为无标记原图")
        self.chk_markers.stateChanged.connect(self._on_markers_changed)
        nav.addWidget(self.chk_markers)
        layout.addLayout(nav)

        # -- auto-play, ImageJ's Animate: its own step and speed, looping
        #    over the analysable range. Detection runs per frame, so with
        #    markers on the achievable rate is the detector's; the readout
        #    says so instead of silently playing slower than asked.
        play = QHBoxLayout()
        play.setSpacing(S["sm"])
        self.btn_play = QPushButton("▶ 播放")
        self.btn_play.setCheckable(True)
        self.btn_play.setToolTip("自动逐帧播放（空格），到末帧回到首帧循环")
        self.btn_play.setShortcut("Space")
        self.btn_play.toggled.connect(self._on_play_toggled)
        self.spin_play_step = QSpinBox()
        self.spin_play_step.setRange(1, 1000)
        self.spin_play_step.setValue(1)
        self.spin_play_step.setSuffix(" 帧")
        self.spin_play_step.setToolTip("每次前进的帧数（跳帧播放）")
        self.spin_play_fps = QDoubleSpinBox()
        self.spin_play_fps.setRange(0.5, 60.0)
        self.spin_play_fps.setDecimals(1)
        self.spin_play_fps.setValue(_PLAY_FPS)
        self.spin_play_fps.setSuffix(" fps")
        self.spin_play_fps.setToolTip("每秒播放的帧数")
        self.spin_play_fps.valueChanged.connect(self._on_play_speed)
        self.play_rate = _label("", "FieldHint")
        play.addWidget(self.btn_play)
        play.addWidget(_label("步长"))
        play.addWidget(self.spin_play_step)
        play.addWidget(_label("速度"))
        play.addWidget(self.spin_play_fps)
        play.addWidget(self.play_rate, stretch=1)
        layout.addLayout(play)
        self._play_timer = QTimer(self)
        self._play_timer.timeout.connect(self._play_tick)
        self._play_last = None
        self._play_dt = None

        # -- brightness / contrast, i.e. ImageJ's Image > Adjust > B&C --
        # Was one line holding two labels, two sliders, a readout, two buttons
        # and two checkboxes; at this column width the readout was clipped
        # mid-word ("992 – 2257 (逐帧"). Now: a slider per row, then the
        # actions, then the two modes.
        bc_card = Card("显示")
        self._side.addWidget(bc_card)
        bc_grid = FieldGrid(56)
        self.slider_min = QSlider(Qt.Horizontal)
        self.slider_min.setRange(0, _BC_STEPS)
        self.slider_min.valueChanged.connect(self._on_range_slider)
        bc_grid.add_row("下限", self.slider_min, wide=True)
        self.slider_max = QSlider(Qt.Horizontal)
        self.slider_max.setRange(0, _BC_STEPS)
        self.slider_max.setValue(_BC_STEPS)
        self.slider_max.valueChanged.connect(self._on_range_slider)
        bc_grid.add_row("上限", self.slider_max, wide=True)
        bc_card.add(bc_grid)
        self.range_label = _label("", "FieldHint")
        bc = QHBoxLayout()
        bc.setSpacing(S["sm"])
        bc.addWidget(self.range_label, stretch=1)
        self.btn_auto = QPushButton("自动")
        self.btn_auto.setToolTip(
            f"按当前帧的 {_AUTO_LO}% / {_AUTO_HI}% 分位数设定显示范围")
        self.btn_auto.clicked.connect(self.auto_range)
        self.btn_full = QPushButton("全范围")
        self.btn_full.setToolTip("用当前帧的最小/最大值，不裁剪")
        self.btn_full.clicked.connect(self.full_range)
        bc.addWidget(self.btn_auto)
        bc.addWidget(self.btn_full)
        # cross-movie lock: the displayed window is shared by every sample
        # in this dialog and every later dialog in this session, so
        # intensity comparisons between concentrations are honest. The two
        # edits also allow typing an exact range.
        self.chk_lock = QCheckBox("跨样品锁定")
        self.chk_lock.setChecked(self._shared_range is not None)
        self.chk_lock.setToolTip(
            "开启后：同一显示范围对所有样品（及本次会话内新开的预览）强制"
            "生效，切换样品不重算；下面的输入框可直接键入精确上下限")
        self.chk_lock.stateChanged.connect(self._on_lock_changed)
        bc_card.add(bc)
        modes = QHBoxLayout()
        modes.setSpacing(S["md"])
        modes.addWidget(self.chk_lock)
        # per-frame auto: every frame gets its own percentile stretch,
        # ImageJ's Auto applied frame by frame instead of held. Default on;
        # a fixed range is opted into by unchecking or by any manual action.
        self.chk_frame_auto = QCheckBox("逐帧自动")
        # A range locked earlier this session is a fixed range: opening on
        # 逐帧自动 showed the locked numbers in the boxes while every frame,
        # previewed and exported, was stretched on its own percentiles.
        self.chk_frame_auto.setChecked(self._shared_range is None)
        self.chk_frame_auto.setToolTip(
            "默认开启：每一帧都按该帧的 1%/99.5% 分位数自动定显示范围，预览与"
            " GIF/AVI 导出同样生效；亮度、对比度、伽马在这个范围上再调。\n"
            "取消勾选、拖动滑块或点自动/全范围即转为固定范围；取消勾选时以当前帧"
            "的分位值为固定范围起点")
        self.chk_frame_auto.stateChanged.connect(self._on_frame_auto_changed)
        modes.addWidget(self.chk_frame_auto)
        modes.addStretch(1)
        bc_card.add(modes)

        # -- exact numeric range: type the window directly. With 跨样品锁定
        #    on (or 逐帧自动 off) these values are the forced range shared
        #    by every sample and every later preview this session.
        # exact numeric window, grouped tightly: one labelled pair with the
        # lock checkbox immediately after, so the row reads as a unit instead
        # of two tiny boxes floating at either end of a wide strip
        bright = Pair(84, "–")
        self.edit_vmin, self.edit_vmax = bright.left, bright.right
        self.edit_vmin.editingFinished.connect(self._on_range_edit)
        self.edit_vmax.editingFinished.connect(self._on_range_edit)
        # This row was labelled 亮度, but the two numbers are the counts shown
        # as black and white -- the range. 亮度 is now its own slider below.
        bright.setToolTip("显示为黑、白的计数（显示范围的下限、上限）")
        br = FieldGrid(56)
        br.add_row("范围", bright)
        bc_card.add(br)

        # -- brightness, contrast, gamma and colour table (D-060). The range
        #    above decides which counts are black and white; these reshape
        #    the picture within it, so they keep working under 逐帧自动 and
        #    with a locked range. Display only: detection and the filter
        #    never see them; the GIF/AVI export writes what is shown.
        tone_grid = FieldGrid(56)
        self._tone_sliders, self._tone_spins = {}, {}
        brightness = QSpinBox()
        brightness.setRange(-_TONE_STEPS, _TONE_STEPS)
        brightness.setSuffix(" %")
        self.slider_brightness, self.spin_brightness = self._tone_row(
            tone_grid, "brightness", "亮度", brightness,
            "整体提亮（+）或压暗（−），按满灰度的百分比；0 = 不变。\n"
            "相当于 ImageJ 的 Brightness：显示范围整体平移")
        contrast = QDoubleSpinBox()
        contrast.setRange(*frame_tone.LIMITS["contrast"])
        contrast.setDecimals(2)
        contrast.setSingleStep(0.05)
        contrast.setSuffix(" ×")
        self.slider_contrast, self.spin_contrast = self._tone_row(
            tone_grid, "contrast", "对比度", contrast,
            "亮暗差放大（> 1）或缩小（< 1）；1 = 不变。\n"
            "相当于 ImageJ 的 Contrast：显示范围绕中点收窄或放宽")
        gamma = QDoubleSpinBox()
        gamma.setRange(*frame_tone.LIMITS["gamma"])
        gamma.setDecimals(2)
        gamma.setSingleStep(0.05)
        self.slider_gamma, self.spin_gamma = self._tone_row(
            tone_grid, "gamma", "伽马", gamma,
            "灰度 = 原灰度的 γ 次方：< 1 提亮暗部，弱的亮点更容易看见；"
            "> 1 压暗暗部；1 = 线性。\n不是 1 时灰度不再与计数成正比，"
            "比较不同样品的亮度时请用 1")
        self.combo_lut = QComboBox()
        for key, caption in frame_tone.LUTS:
            self.combo_lut.addItem(caption, key)
        self.combo_lut.setToolTip(
            "色表：灰度级换成的颜色。标记是红叉、青圈，选红、青色表时不易看清")
        self.combo_lut.currentIndexChanged.connect(self._on_lut_changed)
        self.chk_invert = QCheckBox("反色")
        self.chk_invert.setToolTip("亮暗对调：信号显示为暗、背景为亮")
        self.chk_invert.toggled.connect(self._on_invert_changed)
        self.btn_tone_reset = QPushButton("重置")
        self.btn_tone_reset.setToolTip(
            "亮度、对比度、伽马、色表、反色回到默认（不动上面的显示范围）")
        self.btn_tone_reset.clicked.connect(self.reset_tone)
        lut_cell = QWidget()
        lut_row = QHBoxLayout(lut_cell)
        lut_row.setContentsMargins(0, 0, 0, 0)
        lut_row.setSpacing(S["sm"])
        lut_row.addWidget(self.combo_lut)
        lut_row.addWidget(self.chk_invert)
        lut_row.addStretch(1)
        lut_row.addWidget(self.btn_tone_reset)
        tone_grid.add_row("色表", lut_cell, wide=True)
        bc_card.add(tone_grid)
        # what is actually black and white once the settings apply; hidden
        # at the defaults, where it would only repeat the range above
        self.tone_label = _label("", "FieldHint", wrap=True)
        self.tone_label.setVisible(False)
        bc_card.add(self.tone_label)
        self._show_tone()

        # -- event filter: the criteria step 2c will apply, retunable here
        #    against the cached fits without re-detecting (ThunderSTORM's
        #    results-table filter, live in the preview)

        def _fedit(width=72, default="0"):
            edit = QLineEdit()
            edit.setFixedWidth(width)
            edit.editingFinished.connect(self._on_filter_changed)
            return edit

        unit = ("光子（TS 引擎经相机换算）"
                if self.engine == "thunderstorm" else "counts")
        # criteria go on a 2-column grid, one criterion per cell -- a single
        # horizontal strip crammed nine controls edge to edge and read as
        # one blob; the grid gives every criterion its own labelled row
        # Each criterion is "switch + its bounds", so the checkbox *is* the
        # row label (FieldGrid's lead slot) and the bounds live in the control
        # column as one Pair. Previously the checkbox sat in grid column 0 and
        # the two fields in columns 1/3, each column sized to the widest cell
        # in it -- which pushed the numbers to the far right of a 560 px strip
        # with a chasm in between.
        crit_card = Card("事件筛选", "对已缓存的拟合结果即时生效，不重新检测")
        self._side.addWidget(crit_card)
        self._crit_grid = FieldGrid(150)

        def _add_criterion(box, *fields):
            control = fields[0] if len(fields) == 1 else None
            if control is None:
                control = QWidget()
                inner = QHBoxLayout(control)
                inner.setContentsMargins(0, 0, 0, 0)
                inner.setSpacing(S["xs"])
                for w in fields:
                    inner.addWidget(w)
                inner.addStretch(1)
            self._crit_grid.add_row("", control, lead=box)

        self.chk_sigma = QCheckBox("σ 下 / 上 (nm)")
        self.chk_sigma.setChecked(bool(cfg.get("use_sigma", True)))
        self.chk_sigma.setToolTip("两轴 σ 都须落在窗口内（与 1c 语义一致）")
        self.edit_sgm_lo = QLineEdit(str(cfg.get("sigma_min", 50)))
        self.edit_sgm_hi = QLineEdit(str(cfg.get("sigma_max", 2000)))
        self.chk_int = QCheckBox("强度 下 / 上")
        self.chk_int.setToolTip(f"单位：{unit}；上限可填 inf")
        self.chk_int.setChecked(bool(cfg.get("use_int", True)))
        self.edit_int_lo = QLineEdit(str(cfg.get("int_min", 0)))
        self.edit_int_hi = QLineEdit(str(cfg.get("int_max", "inf")))
        for edit in (self.edit_sgm_lo, self.edit_sgm_hi,
                     self.edit_int_lo, self.edit_int_hi):
            edit.setFixedWidth(72)
            edit.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            edit.editingFinished.connect(self._on_filter_changed)
        for box in (self.chk_sigma, self.chk_int):
            box.stateChanged.connect(self._on_filter_changed)
        _add_criterion(self.chk_sigma, self.edit_sgm_lo, _label("–"),
                       self.edit_sgm_hi)
        _add_criterion(self.chk_int, self.edit_int_lo, _label("–"),
                       self.edit_int_hi)
        self.filter_note = _label("", "FieldHint", wrap=True)

        # second row: the remaining 2c criteria that the cached fits can
        # evaluate. err / r2 exist only for the matlab engine (the TS port
        # fits no Thompson error and its chi2 is not r2); those two controls
        # are disabled for TS rather than silently passing everything.
        self.chk_err = QCheckBox("定位误差 下 / 上 (nm)")
        self.chk_err.setChecked(bool(cfg.get("use_err", True)))
        self.chk_err.setToolTip("err_x 与 err_y 都须在窗口内（Thompson 公式）")
        self.edit_err_lo = _fedit(default=str(cfg.get("err_min", 25)))
        self.edit_err_lo.setText(str(cfg.get("err_min", 25)))
        self.edit_err_hi = _fedit(default=str(cfg.get("err_max", 100)))
        self.edit_err_hi.setText(str(cfg.get("err_max", 100)))
        self.chk_ellip = QCheckBox("椭率 ≤")
        self.chk_ellip.setChecked(bool(cfg.get("use_ellip", False)))
        self.chk_ellip.setToolTip(
            "0 是完美圆斑；对称 PSF 的点无椭率值，勾选后会被切掉（与 1c 一致）")
        self.edit_ellip = _fedit(default=str(cfg.get("ellip_max", 0.8)))
        self.edit_ellip.setText(str(cfg.get("ellip_max", 0.8)))
        self.chk_sgmxy = QCheckBox("σx·σy 下 / 上")
        self.chk_sgmxy.setChecked(bool(cfg.get("use_sgmxy", False)))
        self.edit_sgmxy_lo = _fedit(default=str(cfg.get("sgmxy_min", 0)))
        self.edit_sgmxy_lo.setText(str(cfg.get("sgmxy_min", 0)))
        self.edit_sgmxy_hi = _fedit(default=str(cfg.get("sgmxy_max", "inf")))
        self.edit_sgmxy_hi.setText(str(cfg.get("sgmxy_max", "inf")))
        self.chk_r2 = QCheckBox("r² ≥")
        self.chk_r2.setChecked(bool(cfg.get("use_r2", False)))
        self.edit_r2 = _fedit(default=str(cfg.get("r2_min", "-inf")))
        self.edit_r2.setText(str(cfg.get("r2_min", "-inf")))
        self.chk_sm = QCheckBox("SM σ <")
        self.chk_sm.setChecked(bool(cfg.get("use_sm", False)))
        self.chk_sm.setToolTip("单分子 σ 上限，叠加在 σ 窗口之上（SM_flt）")
        self.edit_sm = _fedit(default=str(cfg.get("sm_flt", 400)))
        self.edit_sm.setText(str(cfg.get("sm_flt", 400)))
        self.chk_union = QCheckBox("σ|强度 并集 σ≥/强度≥")
        self.chk_union.setChecked(bool(cfg.get("use_sgm_or_int", False)))
        self.chk_union.setToolTip(
            "FIL 第 10 列：σ 与强度不再 AND 而是取并集（形态好或够亮即留）")
        self.edit_union_sgm = _fedit(default=str(cfg.get("sgmint_sgm", 100)))
        self.edit_union_sgm.setText(str(cfg.get("sgmint_sgm", 100)))
        self.edit_union_int = _fedit(default=str(cfg.get("sgmint_int", 900)))
        self.edit_union_int.setText(str(cfg.get("sgmint_int", 900)))
        for box in (self.chk_err, self.chk_ellip, self.chk_sgmxy, self.chk_r2,
                    self.chk_sm, self.chk_union):
            box.stateChanged.connect(self._on_filter_changed)
        for edit in (self.edit_err_lo, self.edit_err_hi, self.edit_ellip,
                     self.edit_sgmxy_lo, self.edit_sgmxy_hi, self.edit_r2,
                     self.edit_sm, self.edit_union_sgm, self.edit_union_int):
            edit.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        _add_criterion(self.chk_err, self.edit_err_lo, _label("–"),
                       self.edit_err_hi)
        _add_criterion(self.chk_ellip, self.edit_ellip)
        _add_criterion(self.chk_sgmxy, self.edit_sgmxy_lo, _label("–"),
                       self.edit_sgmxy_hi)
        _add_criterion(self.chk_r2, self.edit_r2)
        _add_criterion(self.chk_sm, self.edit_sm)
        _add_criterion(self.chk_union, self.edit_union_sgm, _label("/"),
                       self.edit_union_int)
        crit_card.add(self._crit_grid)
        crit_card.add(self.filter_note)
        self._refresh_criteria_availability()

        # -- export --
        exp_card = Card("导出")
        self._side.addWidget(exp_card)
        exp_grid = FieldGrid(72)
        first, last = self.lo_ok, self.hi_ok - 1
        self.spin_lo = QSpinBox()
        self.spin_lo.setRange(first, last)
        self.spin_hi = QSpinBox()
        self.spin_hi.setRange(first, last)
        self.spin_step = QSpinBox()
        self.spin_step.setRange(1, 1000)
        if DetectionPreviewDialog._export_span is not None:
            # the span chosen earlier this session, clamped into this movie's
            # analysable range the same way an in-dialog switch clamps it
            self._apply_export_span(first, last)
        else:
            self.spin_lo.setValue(min(max(self.frame_idx, first), last))
            self.spin_hi.setValue(min(self.spin_lo.value() + 99, last))
            self.spin_step.setValue(1)
        for spin in (self.spin_lo, self.spin_hi, self.spin_step):
            spin.valueChanged.connect(self._remember_export_span)
        span = QWidget()
        span_row = QHBoxLayout(span)
        span_row.setContentsMargins(0, 0, 0, 0)
        span_row.setSpacing(S["xs"])
        span_row.addWidget(self.spin_lo)
        span_row.addWidget(_label("–"))
        span_row.addWidget(self.spin_hi)
        span_row.addStretch(1)
        exp_grid.add_row("帧范围", span)
        self.spin_step.setToolTip("每 N 帧取一帧（跳帧导出）")
        exp_grid.add_row("步长", self.spin_step, unit="帧")

        # -- one button per format. A format dropdown plus a generic "export"
        # button hid AVI behind a menu the operator had no reason to open.
        row = QHBoxLayout()
        self.chk_native = QCheckBox("原始像素")
        self.chk_native.setChecked(True)
        self.chk_native.setToolTip(
            "导出影片原生分辨率（如 512×512），一像素对一像素；"
            "不裁边、不带标题图例，标记直接画在原始画面上。\n"
            "取消勾选则导出整张图表（含标题/图例，画面较宽）。")
        self.btn_gif = QPushButton("导出 GIF…")
        self.btn_gif.clicked.connect(lambda: self._export_video("GIF"))
        self.btn_avi = QPushButton("导出 AVI…")
        self.btn_avi.setToolTip(
            "MJPG 编码的 AVI，可直接插入 PowerPoint；奇数画面尺寸会自动"
            "补齐到偶数（PowerPoint 的要求）")
        self.btn_avi.clicked.connect(lambda: self._export_video("AVI"))
        self.spin_fps = QDoubleSpinBox()
        self.spin_fps.setRange(1.0, 200.0)
        self.spin_fps.setDecimals(1)
        self.spin_fps.setSuffix(" fps")
        self.spin_fps.setValue(1000.0 / _EXPORT_MS)
        self.spin_fps.setToolTip(
            "导出 GIF/AVI 的播放速度：AVI 的帧率与 GIF 的帧间隔都由它决定"
            f"（默认 {1000.0 / _EXPORT_MS:g} fps）")
        exp_grid.add_row("速度", self.spin_fps)
        exp_card.add(exp_grid)
        exp_card.add(self.chk_native)
        row.setSpacing(S["sm"])
        row.addWidget(self.btn_gif)
        row.addWidget(self.btn_avi)
        row.addStretch(1)
        exp_card.add(row)

        # 关闭 belongs to the dialog, not to the export group: it sat inside
        # the same strip as 导出 GIF/AVI, which read as a third export option.
        self._side.addStretch(1)
        foot = QHBoxLayout()
        foot.addStretch(1)
        self.btn_close = QPushButton("关闭")
        self.btn_close.clicked.connect(self.accept)
        foot.addWidget(self.btn_close)
        self._side.addLayout(foot)

        # keyboard shortcuts
        self.btn_prev.setShortcut("Left")
        self.btn_next.setShortcut("Right")
        # ten frames at a time (D-063, review 5.6)
        from .. import shortcuts
        shortcuts.add(self, "Shift+Left", lambda: self._jump(-10))
        shortcuts.add(self, "Shift+Right", lambda: self._jump(10))
        self._fit_to_screen()

    def _remember_export_span(self, _value=None):
        """Keep the export span the operator chose, for later dialogs too.

        Only *their* edits are recorded. A clamp into a shorter movie also
        moves the spin boxes, and recording that would shrink the kept span
        for good: set 1000-1099, look at a 600-frame movie once, and every
        later sample would come back as 1000-599.
        """
        if getattr(self, "_clamping", False):
            return
        DetectionPreviewDialog._export_span = (
            self.spin_lo.value(), self.spin_hi.value(), self.spin_step.value())

    def _apply_export_span(self, first, last):
        """Fit the kept span into ``[first, last]`` without forgetting it.

        Clamps from the span the operator chose (the class-level record), not
        from whatever the boxes show now -- those may already be the clamped
        values from the previous, shorter movie.
        """
        saved = DetectionPreviewDialog._export_span
        if saved is None:
            lo, hi, step = (self.spin_lo.value(), self.spin_hi.value(),
                            self.spin_step.value())
        else:
            lo, hi, step = saved
        self._clamping = True
        try:
            self.spin_lo.setRange(first, last)
            self.spin_hi.setRange(first, last)
            self.spin_lo.setValue(min(max(lo, first), last))
            self.spin_hi.setValue(min(max(hi, self.spin_lo.value()), last))
            self.spin_step.setValue(max(1, int(step)))
        finally:
            self._clamping = False

    def _fit_to_screen(self):
        """Open at a size that fits the screen, image as large as it allows.

        Without this the dialog opens at its natural size -- which the side
        column alone pushes past 1100 px -- and the bottom edge, navigation
        bar included, lands off-screen.
        """
        screen = QApplication.primaryScreen()
        if screen is None:
            return
        area = screen.availableGeometry()
        width = min(1360, max(960, area.width() - 120))
        height = min(920, max(600, area.height() - 120))
        # the preferred size may still exceed a small screen, so clamp last
        width, height = min(width, area.width()), min(height, area.height())
        self.resize(width, height)
        self.setMinimumSize(min(880, width), min(560, height))

    # --------------------------------------------------- display range
    def _slider_to_value(self, pos):
        lo, hi = self._domain
        return lo + (hi - lo) * (int(pos) / _BC_STEPS)

    def _value_to_slider(self, value):
        lo, hi = self._domain
        if hi <= lo:
            return 0
        return int(round((float(value) - lo) / (hi - lo) * _BC_STEPS))

    def _set_range(self, vmin, vmax):
        """Adopt a display range and move the sliders to match."""
        if vmax <= vmin:
            vmax = vmin + 1e-9
        self.vmin, self.vmax = float(vmin), float(vmax)
        if getattr(self, "chk_lock", None) is not None and \
                self.chk_lock.isChecked():
            DetectionPreviewDialog._shared_range = (self.vmin, self.vmax)
        for slider, value in ((self.slider_min, self.vmin),
                              (self.slider_max, self.vmax)):
            slider.blockSignals(True)
            slider.setValue(max(0, min(_BC_STEPS,
                                       self._value_to_slider(value))))
            slider.blockSignals(False)
        self.range_label.setText(f"{self.vmin:.4g} – {self.vmax:.4g}")
        for edit, value in ((getattr(self, "edit_vmin", None), self.vmin),
                            (getattr(self, "edit_vmax", None), self.vmax)):
            if edit is not None:
                edit.blockSignals(True)
                edit.setText(f"{value:.6g}")
                edit.blockSignals(False)

    def _on_range_edit(self):
        """A typed vmin/vmax: force the exact window (implies fixed range
        and cross-sample lock), shared by every sample and later previews."""
        try:
            lo = float(self.edit_vmin.text())
            hi = float(self.edit_vmax.text())
        except ValueError:
            return
        if hi <= lo:
            return
        self.chk_frame_auto.setChecked(False)
        self.chk_lock.setChecked(True)
        self._ensure_domain(self.current_frame_data
                            if self.current_frame_data is not None
                            else np.array([lo, hi]))
        self._set_range(lo, hi)
        self._redraw_current()

    def _on_lock_changed(self, _state):
        if self.chk_lock.isChecked():
            # locking means one fixed range; under 逐帧自动 there is none,
            # so leave it (which adopts this frame's range) before sharing
            if self._frame_auto():
                self.chk_frame_auto.setChecked(False)
            if self.vmin is not None:
                DetectionPreviewDialog._shared_range = (self.vmin, self.vmax)
        else:
            DetectionPreviewDialog._shared_range = None

    def _frame_auto(self):
        """逐帧自动 is checked: each frame gets its own percentile stretch."""
        return (hasattr(self, "chk_frame_auto")
                and self.chk_frame_auto.isChecked())

    def _markers_on(self):
        """The 标记 checkbox: off means the clean, unmarked original frame
        in preview AND export (native-pixel and figure paths alike)."""
        return (not hasattr(self, "chk_markers")
                or self.chk_markers.isChecked())

    def _on_frame_auto_changed(self):
        """Toggling 逐帧自动. Switching it off adopts the current frame's
        percentiles as the fixed range, so the picture does not jump."""
        if not self._frame_auto() and self.current_frame_data is not None:
            frame = self.current_frame_data
            self._ensure_domain(frame)
            self._set_range(float(np.percentile(frame, _AUTO_LO)),
                            float(np.percentile(frame, _AUTO_HI)))
        elif self._frame_auto() and self.chk_lock.isChecked():
            # per-frame stretch and a forced shared range exclude each other
            self.chk_lock.setChecked(False)
        self._redraw_current()

    def _drop_frame_auto(self):
        """A manual range action wins over per-frame auto."""
        if self._frame_auto():
            self.chk_frame_auto.blockSignals(True)
            self.chk_frame_auto.setChecked(False)
            self.chk_frame_auto.blockSignals(False)

    def _effective_range(self, frame):
        """(vmin, vmax) this frame renders with.

        Per-frame percentiles when 逐帧自动 is checked; otherwise the
        operator's held range, falling back to the frame's own percentiles
        when no range has been adopted yet.
        """
        if self._frame_auto():
            return (float(np.percentile(frame, _AUTO_LO)),
                    float(np.percentile(frame, _AUTO_HI)))
        vmin, vmax = self.vmin, self.vmax
        if vmin is None or vmax is None or vmax <= vmin:
            return (float(np.percentile(frame, _AUTO_LO)),
                    float(np.percentile(frame, _AUTO_HI)))
        return vmin, vmax

    def _on_range_slider(self):
        if self._domain is None:
            return
        self._drop_frame_auto()
        # Only the slider that moved changes its bound. Re-reading both
        # snapped the untouched one to a slider step -- or, for a typed bound
        # outside the slider span, to the span's edge (a typed 400 became
        # 473) -- while the boxes still showed the typed numbers, so the
        # export used a range the operator never saw. _set_range also keeps
        # the boxes and the cross-sample lock in step with the sliders.
        moved = self.sender()
        held = self.vmin is not None and self.vmax is not None
        lo, hi = self.vmin, self.vmax
        if not held or moved is not self.slider_max:
            lo = self._slider_to_value(self.slider_min.value())
        if not held or moved is not self.slider_min:
            hi = self._slider_to_value(self.slider_max.value())
        if hi <= lo:                      # keep the two from crossing
            hi = lo + (self._domain[1] - self._domain[0]) / _BC_STEPS
        self._set_range(lo, hi)
        self._redraw_current()

    def auto_range(self):
        """The 1%/99.5% percentiles of the current frame -- ImageJ's Auto."""
        frame = self.current_frame_data
        if frame is None:
            return
        self._drop_frame_auto()
        self._ensure_domain(frame)
        self._set_range(float(np.percentile(frame, _AUTO_LO)),
                        float(np.percentile(frame, _AUTO_HI)))
        self._redraw_current()

    def full_range(self):
        """The frame's own min/max -- ImageJ's Reset."""
        frame = self.current_frame_data
        if frame is None:
            return
        self._drop_frame_auto()
        self._ensure_domain(frame)
        self._set_range(float(frame.min()), float(frame.max()))
        self._redraw_current()

    def _ensure_domain(self, frame):
        """Fix the span the sliders address, widened if a frame exceeds it."""
        lo, hi = float(frame.min()), float(frame.max())
        if self._domain is None:
            self._domain = (lo, hi if hi > lo else lo + 1.0)
        else:
            d_lo, d_hi = self._domain
            self._domain = (min(d_lo, lo), max(d_hi, hi))

    def _redraw_current(self):
        if self.current_frame_data is None:
            return
        cached = self.cache.get(self.frame_idx)
        if cached:
            cand, fit, props = cached
        else:
            cand, fit, props = ([], []), ([], []), []
        self._draw(self.current_frame_data, self.frame_idx, cand, fit,
                   mask=self._filter_mask(props))
        self.canvas.draw_idle()

    # ---------------------------- brightness / contrast / gamma (D-060)
    def _tone_row(self, grid, key, text, spin, tip):
        """One ``slider | box`` row; both edit ``self.tone[key]``."""
        slider = QSlider(Qt.Horizontal)
        slider.setRange(-_TONE_STEPS, _TONE_STEPS)
        slider.setToolTip(tip)
        spin.setToolTip(tip)
        # only Enter or leaving the box applies a typed number, so typing
        # "0.5" does not redraw at "0" and "0." on the way
        spin.setKeyboardTracking(False)
        spin.setFixedWidth(84)
        spin.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        cell = QWidget()
        inner = QHBoxLayout(cell)
        inner.setContentsMargins(0, 0, 0, 0)
        inner.setSpacing(S["sm"])
        inner.addWidget(slider, stretch=1)
        inner.addWidget(spin)
        grid.add_row(text, cell, wide=True)
        slider.valueChanged.connect(
            lambda pos, k=key: self._on_tone_slider(k, pos))
        spin.valueChanged.connect(
            lambda value, k=key: self._on_tone_spin(k, value))
        self._tone_sliders[key] = slider
        self._tone_spins[key] = spin
        return slider, spin

    @staticmethod
    def _spin_value(key, value):
        """A tone value as its box shows it: brightness in %, others as is."""
        return int(round(value * _TONE_STEPS)) if key == "brightness" else value

    def _on_tone_slider(self, key, pos):
        value = _pos_to_tone(key, pos)
        spin = self._tone_spins[key]
        spin.blockSignals(True)
        spin.setValue(self._spin_value(key, value))
        spin.blockSignals(False)
        self._set_tone(key, value)

    def _on_tone_spin(self, key, value):
        value = (float(value) / _TONE_STEPS if key == "brightness"
                 else float(value))
        slider = self._tone_sliders[key]
        slider.blockSignals(True)
        slider.setValue(_tone_to_pos(key, value))
        slider.blockSignals(False)
        self._set_tone(key, value)

    def _on_lut_changed(self, _index=None):
        self._set_tone("lut", self.combo_lut.currentData())

    def _on_invert_changed(self, checked):
        self._set_tone("invert", bool(checked))

    def _set_tone(self, key, value):
        """Adopt one setting, keep it for this session, redraw from the
        cached detections (nothing is re-detected)."""
        self.tone = frame_tone.clean({**self.tone, key: value})
        DetectionPreviewDialog._tone = (
            None if frame_tone.is_neutral(self.tone) else dict(self.tone))
        self._redraw_current()

    def _show_tone(self):
        """Put ``self.tone`` into the controls without triggering them."""
        for key in ("brightness", "contrast", "gamma"):
            value = self.tone[key]
            for widget, shown in (
                    (self._tone_sliders[key], _tone_to_pos(key, value)),
                    (self._tone_spins[key], self._spin_value(key, value))):
                widget.blockSignals(True)
                widget.setValue(shown)
                widget.blockSignals(False)
        index = self.combo_lut.findData(self.tone["lut"])
        self.combo_lut.blockSignals(True)
        self.combo_lut.setCurrentIndex(max(index, 0))
        self.combo_lut.blockSignals(False)
        self.chk_invert.blockSignals(True)
        self.chk_invert.setChecked(bool(self.tone["invert"]))
        self.chk_invert.blockSignals(False)

    def reset_tone(self):
        """Brightness, contrast, gamma, colour table and invert back to the
        defaults; the display range is left as it is."""
        self.tone = dict(frame_tone.NEUTRAL)
        DetectionPreviewDialog._tone = None
        self._show_tone()
        self._redraw_current()

    def _show_tone_readout(self, vmin, vmax):
        """The counts actually shown as black and white, and what else is
        bent; hidden at the defaults."""
        label = getattr(self, "tone_label", None)
        if label is None:
            return
        tone = self.tone
        if frame_tone.is_neutral(tone):
            label.setText("")
            label.setVisible(False)
            return
        black, white = frame_tone.window(vmin, vmax, tone)
        parts = [f"实际显示范围 {black:.4g} – {white:.4g}"]
        if tone["gamma"] != 1.0:
            parts.append(f"伽马 {tone['gamma']:.2f}")
        if tone["invert"]:
            parts.append("反色")
        label.setText(" · ".join(parts))
        label.setVisible(True)

    # ------------------------------------------------------ event filter
    def _parse_bound(self, edit, default):
        text = str(edit.text()).strip().lower()
        try:
            return float(text)
        except ValueError:
            edit.setText(str(default))
            return float(default)

    def _active_filters(self):
        """(sigma (lo, hi) | None, intensity (lo, hi) | None, ok)."""
        ok = True
        sigma = intensity = None
        if self.chk_sigma.isChecked():
            lo = self._parse_bound(self.edit_sgm_lo, 0)
            hi = self._parse_bound(self.edit_sgm_hi, "inf")
            if not lo <= hi:
                ok = False
            sigma = (lo, hi)
        if self.chk_int.isChecked():
            lo = self._parse_bound(self.edit_int_lo, 0)
            hi = self._parse_bound(self.edit_int_hi, "inf")
            if not lo <= hi:
                ok = False
            intensity = (lo, hi)
        return sigma, intensity, ok

    def _filter_mask(self, props):
        """Per-fit pass/fail for the active criteria; NaN fails its criterion.

        Interval open/closed boundaries mirror safi_detect.apply_filter: the
        plain windows use >=/<=, the product / union / SM criteria use strict
        inequalities, exactly as the MATLAB FIL row does.
        """
        sigma, intensity, _ok = self._active_filters()

        def pair(box, lo_edit, hi_edit, dlo, dhi):
            if not (box.isChecked() and box.isEnabled()):
                return None
            return (self._parse_bound(lo_edit, dlo),
                    self._parse_bound(hi_edit, dhi))

        err = pair(self.chk_err, self.edit_err_lo, self.edit_err_hi, 0, "inf")
        sgmxy = pair(self.chk_sgmxy, self.edit_sgmxy_lo, self.edit_sgmxy_hi,
                     0, "inf")
        union = pair(self.chk_union, self.edit_union_sgm, self.edit_union_int,
                     100, 900)
        ellip = None
        if self.chk_ellip.isChecked():
            ellip = self._parse_bound(self.edit_ellip, 0.8)
        r2 = None
        if self.chk_r2.isChecked() and self.chk_r2.isEnabled():
            r2 = self._parse_bound(self.edit_r2, "-inf")
        sm = None
        if self.chk_sm.isChecked():
            sm = self._parse_bound(self.edit_sm, 400)

        def finite(value):
            return value is not None and np.isfinite(value)

        mask = []
        for p in props:
            sx, sy = p.get("sigma_x_nm"), p.get("sigma_y_nm")
            it = p.get("intensity")
            keep = True
            if union is not None:
                # FIL(1,10): σ and intensity become a union, not two ANDs
                xlo, xhi = sigma if sigma else (-np.inf, np.inf)
                ilo, ihi = intensity if intensity else (-np.inf, np.inf)
                s_min, i_min = union
                shape = (finite(sx) and finite(sy) and finite(it)
                         and xlo < sx < xhi and xlo < sy < xhi
                         and i_min < it < ihi)
                bright = (finite(sx) and finite(sy) and finite(it)
                          and ilo < it < ihi
                          and s_min < sx < xhi and s_min < sy < xhi)
                keep &= bool(shape or bright)
            else:
                if sigma is not None:
                    keep &= (finite(sx) and finite(sy)
                             and sigma[0] <= sx <= sigma[1]
                             and sigma[0] <= sy <= sigma[1])
                if intensity is not None:
                    keep &= finite(it) and intensity[0] <= it <= intensity[1]
            if err is not None:
                ex, ey = p.get("err_x_nm"), p.get("err_y_nm")
                keep &= (finite(ex) and finite(ey)
                         and err[0] <= ex <= err[1]
                         and err[0] <= ey <= err[1])
            if sgmxy is not None and finite(sx) and finite(sy):
                keep &= sgmxy[0] < sx * sy < sgmxy[1]
            elif sgmxy is not None:
                keep &= False
            if ellip is not None:
                el = p.get("ellipticity")
                keep &= finite(el) and el <= ellip
            if sm is not None:
                keep &= finite(sx) and finite(sy) and sx < sm and sy < sm
            if r2 is not None:
                rr = p.get("r2")
                keep &= finite(rr) and rr >= r2
            mask.append(bool(keep))
        return mask

    def _refresh_criteria_availability(self):
        """err / r2 exist only where the fit produced them (matlab engine)."""
        matlab = self.engine == "matlab"
        for box in (self.chk_err, self.chk_r2):
            box.setEnabled(matlab)
            box.setToolTip(
                "可用" if matlab else
                "仅 matlab 引擎有此列（TS 拟合无 Thompson 误差 / r²）")

    # --------------------------------------------- first-layer parameters
    _FILTER_PARAM_KEYS = {
        "compound_wavelet": ("ts_wavelet_order", "ts_wavelet_scale"),
        "gaussian": ("ts_gauss_sigma",),
        "lowered_gaussian": ("ts_gauss_sigma",),
        "difference_of_gaussians": ("ts_dog_sigma1", "ts_dog_sigma2"),
        "difference_of_box": ("ts_dob_size1", "ts_dob_size2"),
        "box": ("ts_box_size",),
        "median": ("ts_median_size", "ts_median_pattern"),
        "empty": (),
    }

    def _refresh_detect_param_visibility(self):
        """Show the parameter set the selected engine/mode actually reads."""
        matlab = self.engine == "matlab"
        self.matlab_det_row.setVisible(matlab)
        self.ts_det_row.setVisible(not matlab)
        self.det_th_abs.setEnabled(
            self.det_th_mode.currentData() == "abs")
        active = self._FILTER_PARAM_KEYS.get(
            self.det_ts_filter.currentData() or "compound_wavelet", ())
        for key, widgets in self._ts_filter_params.items():
            visible = key in active
            for widget in widgets:
                if widget is not None:
                    widget.setVisible(visible)

    def _on_detect_param_changed(self):
        """A detection parameter moved: the candidate set itself changes, so
        every cached detection is stale. Re-detect the current frame only;
        other frames re-detect as they are navigated to."""
        self.cache = {}
        self._load_frame(self.frame_idx)

    def _on_th_mode_changed(self):
        self._refresh_detect_param_visibility()
        self._on_detect_param_changed()

    def _on_ts_filter_changed(self):
        self._refresh_detect_param_visibility()
        self._on_detect_param_changed()

    def _on_filter_changed(self):
        _sigma, _intensity, ok = self._active_filters()
        self.filter_note.setText("" if ok else "⚠ 筛选下限须 ≤ 上限")
        self._redraw_current()

    def _jump(self, frames):
        target = min(max(self.frame_idx + frames, self.lo_ok), self.hi_ok - 1)
        if target != self.frame_idx:
            self._load_frame(target)

    def _prev_frame(self):
        if self.frame_idx > self.lo_ok:
            self._load_frame(self.frame_idx - 1)

    def _next_frame(self):
        if self.frame_idx < self.hi_ok - 1:
            self._load_frame(self.frame_idx + 1)

    # ------------------------------------------------------- auto-play
    def _on_play_toggled(self, playing):
        if playing:
            self.btn_play.setText("⏸ 暂停")
            self._play_last = None
            self._play_dt = None
            self._on_play_speed()
            self._play_timer.start()
        else:
            self._play_timer.stop()
            self.btn_play.setText("▶ 播放")
            self.play_rate.setText("")

    def _on_play_speed(self, _value=None):
        self._play_timer.setInterval(
            max(1, int(round(1000.0 / self.spin_play_fps.value()))))

    def _stop_play(self):
        if self.btn_play.isChecked():
            self.btn_play.setChecked(False)

    def _play_tick(self):
        """Advance by the play step, wrapping to the first analysable frame."""
        import time
        nxt = self.frame_idx + self.spin_play_step.value()
        if nxt > self.hi_ok - 1:
            nxt = self.lo_ok
        self._load_frame(nxt)
        now = time.perf_counter()
        if self._play_last is not None:
            dt = now - self._play_last
            self._play_dt = (dt if self._play_dt is None
                             else 0.8 * self._play_dt + 0.2 * dt)
            achieved = 1.0 / max(self._play_dt, 1e-6)
            target = self.spin_play_fps.value()
            self.play_rate.setText(
                f"实际 {achieved:.1f} fps（受逐帧检测限制，关「标记」可提速）"
                if achieved < 0.9 * target and self._markers_on()
                else f"实际 {achieved:.1f} fps")
        self._play_last = now

    def _on_markers_changed(self, _state=None):
        # markers off skips detection, so a frame shown without them may not
        # be in the cache; turning them back on has to detect it
        if self._markers_on() and self.frame_idx not in self.cache:
            self._load_frame(self.frame_idx)
        else:
            self._redraw_current()

    def done(self, result):
        self._stop_play()
        super().done(result)

    def _on_slider(self, value):
        self._load_frame(value)

    def _on_frame_spin(self, value):
        """The typeable frame number: same navigation path as the slider."""
        self._load_frame(value)

    # ------------------------------------------------------- frame supply
    def _raw_window(self, lo, hi):
        """Frames ``[lo, hi)``, served from a cached read with a margin.

        Refuses a range the movie does not contain instead of slicing to it.
        A negative ``lo`` would index the cached stack from the end and hand
        back a short or empty array, which the caller then treats as frames --
        the same silent mis-indexing this dialog used to do at its own edges.
        """
        if lo < 0 or hi > len(self.src) or hi <= lo:
            raise ValueError(
                f"要求的帧范围 [{lo}, {hi}) 超出影片的 0–{len(self.src) - 1}")
        if (self._win is None or lo < self._win[0] or hi > self._win[1]):
            margin = _WINDOW_MARGIN
            wlo = max(0, lo - margin)
            whi = min(len(self.src), hi + margin)
            self._win_stack = self.src.read_range(wlo, whi)
            self._win = (wlo, whi)
        wlo, _whi = self._win
        out = self._win_stack[lo - wlo:hi - wlo]
        if len(out) != hi - lo:                  # cache maths went wrong
            raise RuntimeError(
                f"帧窗口切片长度 {len(out)}，应为 {hi - lo}")
        return out

    def _corrected_frame(self, frame_idx):
        """The image step 2a would detect on, for one frame.

        The background window is exactly the one safi_run._worker uses, so what
        the preview shows is what 2a will find -- that is the whole point of a
        preview, and it is why the frame range is restricted rather than
        clamped silently.
        """
        import safi_io as sio
        if not (self.lo_ok <= frame_idx < self.hi_ok):
            raise ValueError(
                f"帧 {frame_idx} 不在可分析区间 [{self.lo_ok}, {self.hi_ok}) 内")
        if not self.insitu:
            return self._raw_window(frame_idx, frame_idx + 1)[0].astype(float)
        lo = frame_idx - self.bkg_back
        hi = frame_idx + self.bkg_fwd + 1
        stack = self._raw_window(lo, hi)
        return sio.insitu_background_frame(stack, self.bkg_back, self.bkg_fwd)

    def _pixel_nm(self):
        """The pixel size of the dataset on screen (D-068): its own when it
        differs from the panel's, which 1a uses for it too."""
        import safi_config as scfg
        try:
            return scfg.pixel_for(self.dataset, self.cfg)
        except ValueError:
            return float(self.cfg.get("pixel_nm", 160.0))

    def _detect(self, frame_idx):
        """Run the selected engine on one frame; returns (cand, fit) coords.

        ``cand`` are the detector's pre-fit peaks and ``fit`` the fitted
        sub-pixel centres -- the two overlays ThunderSTORM's own Run Analysis
        Preview draws. They are genuinely different point sets for both
        engines, so both are returned rather than one aliased to the other.
        """
        if self.engine == "thunderstorm":
            from safi_thunderstorm import pipeline as tsp
            from ..app import _ts_pipeline_args
            ts_cfg = {k: self.cfg.get(k) for k in self.cfg
                      if k.startswith("ts_")}
            # the per-tile extension reads the same seg keys the run does
            for key in ("use_seg", "seg_row", "seg_col"):
                ts_cfg[key] = self.cfg.get(key)
            # first-layer overrides from the preview's own parameter row
            ts_cfg["ts_filter"] = (self.det_ts_filter.currentData()
                                   or "compound_wavelet")
            active = self._FILTER_PARAM_KEYS.get(ts_cfg["ts_filter"], ())
            for key, _widgets in self._ts_filter_params.items():
                if key in active:
                    widgets = self._ts_filter_params[key]
                    if isinstance(widgets[1], QComboBox):
                        ts_cfg[key] = widgets[1].currentData()
                    else:
                        text = str(widgets[1].text()).strip()
                        if text:
                            ts_cfg[key] = self._parse_bound(widgets[1], 0)
            threshold = str(self.det_ts_threshold.text()).strip()
            if threshold:
                ts_cfg["ts_threshold"] = threshold
            ts_cfg["ts_sigma"] = self._parse_bound(self.det_ts_sigma, 1.6)
            ts_cfg["ts_fitting_radius"] = int(
                self._parse_bound(self.det_ts_radius, 3))
            frame = self._corrected_frame(frame_idx)
            clipped = np.maximum(frame, 0.0)
            molecules, stages = tsp.run_analysis(
                clipped, frame_index=frame_idx, return_stages=True,
                **_ts_pipeline_args(ts_cfg))
            # detect_molecule_candidates yields (row, col, value)
            peaks = np.asarray(stages["candidates"], float).reshape(-1, 3)
            cand = (peaks[:, 1], peaks[:, 0])
            fit = ([m.get("x", 0.0) for m in molecules],
                   [m.get("y", 0.0) for m in molecules])
            pixel_nm = self._pixel_nm()
            props = []
            for m in molecules:
                s = m.get("sigma", np.nan)
                s1, s2 = m.get("sigma1"), m.get("sigma2")
                if s1 is not None and s2 is not None and (s1 + s2) > 0:
                    ellipticity = 2.0 * abs(s1 - s2) / (s1 + s2)
                else:
                    ellipticity = np.nan
                props.append({
                    "sigma_x_nm": s * pixel_nm, "sigma_y_nm": s * pixel_nm,
                    "intensity": m.get("intensity", np.nan),
                    "ellipticity": ellipticity})
            return cand, fit, props

        import safi_detect as sd
        frame_sub = self._corrected_frame(frame_idx)
        k = self._parse_bound(self.det_k, 7.0)
        th_mode = self.det_th_mode.currentData() or "kstd"
        th_abs = (self._parse_bound(self.det_th_abs, 500.0)
                  if th_mode == "abs" else 0.0)
        rows, _n_raw, _stats = sd.detect_frame(
            frame_sub, k, int(self._parse_bound(self.det_mask, 13)),
            self._pixel_nm(),
            mode=self.det_mode.currentData() or "b-c",
            th_mode=th_mode,
            th_abs=th_abs,
            fit_method=self.cfg.get("fit_method", "matlab"),
            seg_sz=((int(self.cfg.get("seg_row", 10)),
                     int(self.cfg.get("seg_col", 50))))
            if self.cfg.get("use_seg") else None)
        rows = rows or []
        cand = ([r["peak_col"] for r in rows], [r["peak_row"] for r in rows])
        fit = ([r["col"] for r in rows], [r["row"] for r in rows])
        props = []
        for r in rows:
            # the same Thompson call the events table uses, so the preview's
            # err window means exactly what 2c's will
            err_x = sd.localisation_error(
                r.get("sigma_x_nm", np.nan), r.get("intensity", np.nan),
                r.get("std_b", np.nan), pixel_nm=self._pixel_nm())
            err_y = sd.localisation_error(
                r.get("sigma_y_nm", np.nan), r.get("intensity", np.nan),
                r.get("std_b", np.nan), pixel_nm=self._pixel_nm())
            props.append({
                "sigma_x_nm": r.get("sigma_x_nm", np.nan),
                "sigma_y_nm": r.get("sigma_y_nm", np.nan),
                "intensity": r.get("intensity", np.nan),
                "err_x_nm": float(err_x), "err_y_nm": float(err_y),
                "ellipticity": r.get("ellipticity", np.nan),
                "r2": r.get("r2", np.nan)})
        return cand, fit, props

    def _draw(self, frame, fidx, cand, fit, compact=False, mask=None):
        """Draw one frame; fitted points split into passing / filtered-out."""
        ax = self.ax
        ax.clear()
        # the held display range, or this frame's own percentiles under
        # 逐帧自动 (the label follows so the operator sees what was used)
        vmin, vmax = self._effective_range(frame)
        if frame_tone.is_neutral(self.tone):
            # the defaults draw exactly as before D-060
            ax.imshow(frame, cmap="gray", origin="upper", vmin=vmin, vmax=vmax)
        else:
            # brightness / contrast / gamma / colour table: the same greys
            # the native-pixel export writes (safi_frame_tone)
            ax.imshow(frame_tone.grey(frame, vmin, vmax, self.tone),
                      cmap=frame_tone.colormap(self.tone["lut"]),
                      origin="upper", vmin=0.0, vmax=1.0)
        if not compact and self._frame_auto():
            self.range_label.setText(f"{vmin:.4g} – {vmax:.4g}（逐帧）")
        if not compact:
            self._show_tone_readout(vmin, vmax)
        cand_x, cand_y = cand
        fit_x, fit_y = fit
        n_cand = len(cand_x) if isinstance(cand_x, (list, np.ndarray)) else 0
        n_fit = len(fit_x) if isinstance(fit_x, (list, np.ndarray)) else 0
        # markers off = the unmarked original frame, in preview and export
        show_markers = self._markers_on()
        if show_markers and n_cand:
            ax.plot(cand_x, cand_y, "+", color="red", ms=7, mew=1.0,
                    linestyle="none", label=f"检测点 ({n_cand})")
        if show_markers and n_fit:
            if mask is not None and len(mask) == n_fit:
                keep_x = [x for x, m in zip(fit_x, mask) if m]
                keep_y = [y for y, m in zip(fit_y, mask) if m]
                drop_x = [x for x, m in zip(fit_x, mask) if not m]
                drop_y = [y for y, m in zip(fit_y, mask) if not m]
            else:
                keep_x, keep_y = list(fit_x), list(fit_y)
                drop_x, drop_y = [], []
            if keep_x:
                ax.plot(keep_x, keep_y, "o", color="cyan", ms=7, mfc="none",
                        mew=1.2, linestyle="none", label=f"过筛 ({len(keep_x)})")
            if drop_x:
                ax.plot(drop_x, drop_y, "o", color="gray", ms=4, mfc="none",
                        mew=0.8, linestyle="none", alpha=0.6,
                        label=f"被筛除 ({len(drop_x)})")
        ax.set_title(f"{self.dataset}  帧 {fidx}  {self.engine}", fontsize=10)
        if compact:
            ax.axis("off")
            self.fig.tight_layout()
        else:
            ax.legend(loc="upper right", fontsize=7)

    def _load_frame(self, frame_idx):
        """Load, detect, and render one frame."""
        self.frame_idx = frame_idx
        self.slider.setValue(frame_idx)
        spin = getattr(self, "spin_frame", None)
        if spin is not None and spin.value() != frame_idx:
            spin.blockSignals(True)
            spin.setValue(frame_idx)
            spin.blockSignals(False)
        self.frame_label.setText(f"/ {self.hi_ok - 1}")
        frame = self._raw_window(frame_idx, frame_idx + 1)[0].astype(float)
        self.current_frame_data = frame
        # first frame decides the slider span and the starting range; after
        # that the range is the operator's and is left alone
        if self.vmin is None:
            self._ensure_domain(frame)
            # a locked range from this session wins over the first frame's
            # percentiles: every preview opens on the same window
            shared = DetectionPreviewDialog._shared_range
            if shared is not None:
                self._set_range(*shared)
            else:
                self._set_range(float(np.percentile(frame, _AUTO_LO)),
                                float(np.percentile(frame, _AUTO_HI)))

        # detect (or load from cache). A detection failure must not escape into
        # the Qt event loop -- this runs from the constructor and from a slider
        # signal, neither of which has anywhere to report an exception.
        error = None
        if frame_idx in self.cache:
            cand, fit, props = self.cache[frame_idx]
        elif not self._markers_on():
            # nothing to overlay, so no detection -- as the export does; this
            # is what lets playback run at the movie's speed
            cand, fit, props = ([], []), ([], []), []
        else:
            QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                cand, fit, props = self._detect(frame_idx)
                self.cache[frame_idx] = (cand, fit, props)
            except Exception as exc:                  # noqa: BLE001
                cand, fit, props = ([], []), ([], []), []
                error = f"{type(exc).__name__}: {exc}"
            finally:
                QApplication.restoreOverrideCursor()

        self._draw(frame, frame_idx, cand, fit,
                   mask=self._filter_mask(props))
        self.canvas.draw_idle()

        if error:
            self.info_label.setText(f"检测失败 — {error}")
            return
        if frame_idx not in self.cache:
            self.info_label.setText(
                f"标记已关闭，本帧未检测"
                f"　（←/→ 翻帧；可预览范围 {self.lo_ok}–{self.hi_ok - 1}）")
            return
        n_cand = len(cand[0])
        n_fit = len(fit[0])
        n_pass = sum(m for m in self._filter_mask(props)) if props else 0
        self.info_label.setText(
            f"检测点 {n_cand} · 拟合 {n_fit}（过筛 {n_pass}）"
            f" · 已缓存 {len(self.cache)} 帧"
            f"　（←/→ 翻帧；可预览范围 {self.lo_ok}–{self.hi_ok - 1}）")

    # ---------------------------------------------------------- export
    def _data_folder(self):
        """The current dataset's movie folder: the export dialog's default
        directory, so exported previews land next to the data by default."""
        paths = getattr(self.src, "paths", None)
        if paths:
            return os.path.dirname(str(paths[0]))
        name = getattr(getattr(self.src, "mm", None), "filename", None)
        if name:
            return os.path.dirname(str(name))
        return ""

    def _default_export_path(self, lo, hi, step, ext):
        return os.path.join(self._data_folder(),
                            f"detection_preview_{lo}-{hi}_step{step}.{ext}")

    def _export_video(self, fmt="GIF"):
        """Render the selected frame range/step to an animated GIF or AVI."""
        lo = self.spin_lo.value()
        hi = self.spin_hi.value()
        step = self.spin_step.value()
        if hi < lo:
            lo, hi = hi, lo
        # the spin boxes already span the analysable range, but clamp anyway:
        # a frame outside it has no background window and cannot be rendered
        lo = max(lo, self.lo_ok)
        hi = min(hi, self.hi_ok - 1)
        idxs = [i for i in range(lo, hi + 1, step)
                if self.lo_ok <= i < self.hi_ok]
        if not idxs:
            QMessageBox.information(
                self, "没有可导出的帧",
                f"所选范围与可预览区间 {self.lo_ok}–{self.hi_ok - 1} 不重叠。")
            return
        if len(idxs) > _EXPORT_MAX:
            ret = QMessageBox.question(
                self, "导出帧数较多",
                f"将渲染 {len(idxs)} 帧（范围 {lo}–{hi}，步长 {step}），"
                f"可能耗时较长且占用内存。继续吗？")
            if ret != QMessageBox.Yes:
                return

        fmt = "AVI" if str(fmt).upper() == "AVI" else "GIF"
        ext = "gif" if fmt == "GIF" else "avi"
        path, _filter = QFileDialog.getSaveFileName(
            self, "导出预览视频",
            self._default_export_path(lo, hi, step, ext),
            f"{'GIF 动画' if fmt == 'GIF' else 'AVI 视频'} (*.{ext})")
        if not path:
            return
        if not path.lower().endswith(f".{ext}"):
            path += f".{ext}"

        self._render_and_write(idxs, path, fmt)

    def _render_and_write(self, idxs, path, fmt, raise_errors=False, restore=True,
                          should_stop=None):
        """Write ``idxs`` to ``path``. The batch export (D-068) passes
        ``raise_errors`` (no message box), ``restore=False`` (the window is
        never shown) and ``should_stop`` (checked between frames). Returns
        the frames written."""
        from PIL import Image
        # the export pumps the event loop for its progress bar; a play tick
        # landing in there would move the frame and redraw the shared figure
        self._stop_play()
        # caller-supplied indices are honoured only inside the analysable
        # range; outside it there is no background window, and rendering it
        # anyway used to reach _raw_window with a negative start
        idxs = [i for i in idxs if self.lo_ok <= i < self.hi_ok]
        if not idxs:
            raise ValueError(
                f"没有落在可预览区间 [{self.lo_ok}, {self.hi_ok}) 内的帧")
        progress = QProgressBar(self)
        progress.setRange(0, len(idxs))
        layout = self.layout()
        layout.insertWidget(layout.count() - 1, progress)
        QApplication.processEvents()

        writer = None
        gif_frames = []
        written = 0
        native = self.chk_native.isChecked()
        old_dpi = self.fig.get_dpi()
        if not native:
            self.fig.set_dpi(_EXPORT_DPI)
        # playback speed: the operator's fps drives both the AVI frame
        # rate and the GIF frame period
        fps = (float(self.spin_fps.value()) if hasattr(self, "spin_fps")
               else 1000.0 / _EXPORT_MS)
        fps = min(max(fps, 1.0), 200.0)
        gif_ms = max(10, int(round(1000.0 / fps)))
        try:
            for i, fidx in enumerate(idxs):
                if should_stop is not None and should_stop():
                    raise InterruptedError("已停止")
                # markers hidden: the export is the clean movie and the
                # per-frame detection (whose only use here is the marker
                # overlay) is skipped entirely
                if self._markers_on() and fidx not in self.cache:
                    cand, fit, props = self._detect(fidx)
                    self.cache[fidx] = (cand, fit, props)
                if native:
                    img = self._native_frame(fidx)
                else:
                    frame = self._raw_window(fidx, fidx + 1)[0].astype(float)
                    cand, fit, props = (self.cache.get(fidx)
                                        or (([], []), ([], []), []))
                    self._draw(frame, fidx, cand, fit, compact=True,
                               mask=self._filter_mask(props))
                    self.fig.canvas.draw()
                    rgba = np.asarray(self.fig.canvas.buffer_rgba())
                    img = Image.fromarray(rgba[:, :, :3])
                if fmt == "AVI":
                    # safi_video, not cv2: OpenCV is 112 MB, was this file's
                    # only use of it anywhere, and is not in the PyInstaller
                    # spec -- so in the packaged app this line used to raise
                    # ImportError while GIF worked fine.
                    import safi_video
                    if writer is None:
                        arr = np.asarray(img)
                        writer = safi_video.AviWriter(
                            path, arr.shape[1], arr.shape[0], fps=fps)
                    writer.write(np.asarray(img))
                else:
                    gif_frames.append(img.convert(
                        "P", palette=Image.ADAPTIVE, colors=256))
                written = i + 1
                progress.setValue(i + 1)
                QApplication.processEvents()
            if fmt == "AVI":
                if writer is not None:
                    writer.close()      # patches the frame counts and index
                    writer = None
            elif gif_frames:
                gif_frames[0].save(path, save_all=True,
                                   append_images=gif_frames[1:],
                                   duration=gif_ms, loop=0)
                gif_frames = []
            self.info_label.setText(
                f"已导出 {len(idxs)} 帧 → {path}")
        except Exception as exc:
            if raise_errors:
                raise
            QMessageBox.critical(self, "导出失败", str(exc))
        finally:
            if writer is not None:
                writer.close()
            self.fig.set_dpi(old_dpi)
            layout.removeWidget(progress)
            progress.deleteLater()
            if restore:
                self._load_frame(self.frame_idx)  # restore the interactive view
        return written

    def _native_frame(self, fidx):
        """The movie frame itself at native resolution, markers drawn on
        pixels -- no figure chrome, one video pixel per camera pixel."""
        from PIL import Image, ImageDraw
        frame = self._raw_window(fidx, fidx + 1)[0].astype(float)
        vmin, vmax = self._effective_range(frame)
        if frame_tone.is_neutral(self.tone):
            # the defaults write exactly what they did before D-060
            scaled = np.clip((frame - vmin) / max(vmax - vmin, 1e-9), 0, 1)
            img = Image.fromarray((scaled * 255).astype(np.uint8)).convert("RGB")
        else:
            img = Image.fromarray(frame_tone.rgb8(frame, vmin, vmax, self.tone))
        cached = self.cache.get(fidx)
        if cached and self._markers_on():
            cand, fit, props = cached
            mask = self._filter_mask(props)
            draw = ImageDraw.Draw(img)
            for x, y in zip(cand[0], cand[1]):
                draw.line((x - 3, y, x + 3, y), fill=(255, 70, 70))
                draw.line((x, y - 3, x, y + 3), fill=(255, 70, 70))
            for i, (x, y) in enumerate(zip(fit[0], fit[1])):
                keep = mask[i] if i < len(mask) else True
                r = 4 if keep else 3
                color = (0, 225, 225) if keep else (130, 130, 130)
                draw.ellipse((x - r, y - r, x + r, y + r), outline=color)
        return img

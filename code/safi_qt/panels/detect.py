"""The detection page: thresholding, fitting, frame range, background.

Drift correction moved to its own page and step (1b); what is left here all
feeds the detector directly. The frame readout still depends on both cards,
because the background window eats frames off both ends of the range. The
analysis-region card and the survey's frame stride moved out in 2026-11
(D-049): 1a always detects the whole field and the ROIs apply from 1c, and
the stride is only read by run-page step 2.
"""
from __future__ import annotations

from PySide6.QtCore import Signal


from .. import model as M
from ..binding import bind_check, bind_combo, bind_text
from ..widgets import (
    Card, FieldGrid, Page, Pair, button, checkbox, column, combo, label,
    number_edit, responsive_columns, text_edit,
)

TONE_ROLE = {"ok": "NoteOk", "warn": "NoteWarn", "err": "NoteErr", "dim": "FieldHint"}


class DetectPage(Page):
    preview_engine = Signal()

    def __init__(self, mdl: M.Model, parent=None):
        super().__init__("检测", "引擎、阈值、拟合、分析帧范围与背景扣除（1a）；"
                                 "分析区域（ROI）从 1c 起生效，在「事件筛选」页",
                         parent)
        self.model = mdl
        v = mdl.vars

        self.engine_card = self._engine_card(v)
        left = column(self.engine_card, self._detection_card(v))
        left.addStretch(1)
        right = column(self._background_card(v))
        right.addStretch(1)

        self.add(responsive_columns(left, right))
        self.finish()
        # hidden in the basic mode while at their defaults (D-063): the
        # engine choice, and the fit internals / MATLAB compatibility rows
        self.expert_items = [("card", self.engine_card)] + [
            ("row", self.detection_grid, control) for control in (
                self.mode_combo, self.fit_combo, self.compat_combo, self.kernel_combo,
                self.fit_sigma_step, self.fit_max_iter, self.fit_tol,
                self.fit_sigma_range)]

        self._wire(v)
        self.refresh()

    # ------------------------------------------------------------- engine
    def _engine_card(self, v):
        # 29 ThunderSTORM rows would dominate the page while the default
        # engine never uses them, so the card starts folded and refresh()
        # opens it when the engine is switched to thunderstorm.
        ts_on = self.model.get("engine") == "thunderstorm"
        card = Card("定位引擎",
                    "matlab（MATLAB 兼容）或 thunderstorm（v1.3 移植）"
                    "　—　点标题可折叠",
                    collapsible=True, collapsed=not ts_on)
        self.engine_card = card
        self._ts_seen = ts_on
        grid = FieldGrid(160)

        self.engine_combo = combo(280)
        bind_combo(v["engine"], self.engine_combo, M.ENGINE_CHOICES)
        grid.add_row("引擎", self.engine_combo,
                     "matlab = 原有 MATLAB 兼容管线（默认，数值不变）")

        # had no field: only a parameter file could set it (D-050)
        self.ts_input_combo = combo(280)
        bind_combo(v["ts_input"], self.ts_input_combo, M.TS_INPUT_CHOICES)
        grid.add_row("输入图像", self.ts_input_combo,
                     "ts_input：raw 时插件自己的小波滤波就是去背景，再扣一次会把候选点"
                     "多出约五倍；insitu 先用检测页的背景扣除")

        # -- module selectors --
        self.ts_filter_combo = combo(280)
        bind_combo(v["ts_filter"], self.ts_filter_combo, M.TS_FILTER_CHOICES)
        grid.add_row("滤波器", self.ts_filter_combo)

        self.ts_detector_combo = combo(280)
        bind_combo(v["ts_detector"], self.ts_detector_combo,
                   M.TS_DETECTOR_CHOICES)
        grid.add_row("检测器", self.ts_detector_combo)

        self.ts_estimator_combo = combo(280)
        bind_combo(v["ts_estimator"], self.ts_estimator_combo,
                   M.TS_ESTIMATOR_CHOICES)
        grid.add_row("估计器", self.ts_estimator_combo)

        self.ts_method_combo = combo(280)
        bind_combo(v["ts_method"], self.ts_method_combo, M.TS_METHOD_CHOICES)
        grid.add_row("拟合方法", self.ts_method_combo)

        self.ts_sigma_entry = bind_text(v["ts_sigma"], number_edit())
        grid.add_row("PSF σ", self.ts_sigma_entry,
                     "初始 σ（px），拟合中自由优化", unit="px")

        self.ts_radius_entry = bind_text(v["ts_fitting_radius"],
                                         number_edit())
        grid.add_row("拟合半径", self.ts_radius_entry,
                     "以候选点为中心的窗口半径", unit="px")

        self.ts_full_image_check = bind_check(
            v["ts_full_image_fitting"], checkbox("整幅图像拟合"))
        grid.add_row("", self.ts_full_image_check,
                     "full_image_fitting（插件默认关）。本移植只实现了逐窗口"
                     "拟合，此项尚无对应实现，故置灰以免误以为生效")
        # defaults.py records the plugin's value for completeness, but nothing
        # in safi_thunderstorm implements whole-image fitting. Showing an
        # operable checkbox for it would be a lie, so it is visible, correct
        # and permanently disabled -- refresh() never re-enables it.
        self.ts_full_image_check.setEnabled(False)

        self.ts_threshold_entry = bind_text(v["ts_threshold"], text_edit(200))
        grid.add_row("阈值公式", self.ts_threshold_entry)

        # -- filter parameters --
        self.ts_wavelet_order_entry = bind_text(v["ts_wavelet_order"],
                                                number_edit())
        grid.add_row("小波阶数", self.ts_wavelet_order_entry,
                     "Compound wavelet 的 B-spline 阶数")

        self.ts_wavelet_scale_entry = bind_text(v["ts_wavelet_scale"],
                                                number_edit())
        grid.add_row("小波尺度", self.ts_wavelet_scale_entry,
                     "Compound wavelet 的尺度因子")

        self.ts_gauss_sigma_entry = bind_text(v["ts_gauss_sigma"],
                                              number_edit())
        grid.add_row("高斯 σ", self.ts_gauss_sigma_entry,
                     "Gaussian / Lowered Gaussian 滤波器的 σ", unit="px")

        # One Pair per parameter pair, bound once. The previous version also
        # built two loose number_edits for the DoG sigmas and bound the same
        # two Vars to them; those widgets were never added to the grid, while
        # the Pair that *was* shown stayed out of ts_widgets and so never
        # greyed out when the engine went back to matlab.
        self.ts_dog_pair = Pair(96, "/")
        bind_text(v["ts_dog_sigma1"], self.ts_dog_pair.left)
        bind_text(v["ts_dog_sigma2"], self.ts_dog_pair.right)
        grid.add_row("DoG σ₁/σ₂", self.ts_dog_pair,
                     "Difference of Gaussians 的两个 σ", unit="px")

        self.ts_dob_pair = Pair(96, "/")
        bind_text(v["ts_dob_size1"], self.ts_dob_pair.left)
        bind_text(v["ts_dob_size2"], self.ts_dob_pair.right)
        grid.add_row("DoB 尺寸₁/₂", self.ts_dob_pair,
                     "Difference of Box 的两个尺寸", unit="px")

        self.ts_box_size_entry = bind_text(v["ts_box_size"], number_edit())
        grid.add_row("方框尺寸", self.ts_box_size_entry,
                     "Box filter 的窗口边长", unit="px")

        self.ts_median_size_entry = bind_text(v["ts_median_size"],
                                              number_edit())
        grid.add_row("中值尺寸", self.ts_median_size_entry,
                     "Median 滤波器的窗口尺寸", unit="px")

        self.ts_median_pattern = combo(120)
        bind_combo(v["ts_median_pattern"], self.ts_median_pattern,
                   (("box", "box · 方形"), ("cross", "cross · 十字")))
        grid.add_row("中值形状", self.ts_median_pattern)

        # -- detector parameters --
        self.ts_connectivity = combo(120)
        bind_combo(v["ts_connectivity"], self.ts_connectivity,
                   (("8", "8 · 八连通"), ("4", "4 · 四连通")))
        grid.add_row("连通性", self.ts_connectivity,
                     "Local maximum 检测器的连通性")

        self.ts_nms_radius_entry = bind_text(v["ts_nms_radius"],
                                             number_edit())
        grid.add_row("NMS 半径", self.ts_nms_radius_entry,
                     "Non-max suppression 的抑制半径", unit="px")

        self.ts_watershed_check = bind_check(v["ts_watershed"],
                                             checkbox("分水岭分割"))
        grid.add_row("", self.ts_watershed_check,
                     "Centroid of connected components 的 watershed（插件默认关）。"
                     "对应 ImageJ findMaxima SEGMENTED，本移植尚未实现，故置灰")
        # detectors.py raises NotImplementedError for this option, so an
        # operable checkbox would not merely mislead -- it would abort the run
        self.ts_watershed_check.setEnabled(False)

        # -- MFA (crowded field) --
        self.ts_mfa_check = bind_check(v["ts_mfa_enabled"],
                                       checkbox("启用多分子拟合"))
        grid.add_row("", self.ts_mfa_check,
                     "Crowded field: 一个窗口里拟合多个分子")

        # This field existed and was bound, but was never added to the grid --
        # the hint beside the checkbox described a control that was not on
        # screen. It gets its own row now.
        self.ts_mfa_max_entry = bind_text(v["ts_mfa_max"], number_edit(96))
        grid.add_row("MFA 上限", self.ts_mfa_max_entry,
                     "每个窗口最多拟合几个分子")

        self.ts_mfa_pvalue_entry = bind_text(v["ts_mfa_pvalue"],
                                             number_edit(96))
        grid.add_row("MFA p 值", self.ts_mfa_pvalue_entry,
                     "F 检验/LR 检验的显著性阈值（越小越保守）")

        self.ts_mfa_same_check = bind_check(
            v["ts_mfa_same_intensity"], checkbox("同窗口强度一致"))
        grid.add_row("", self.ts_mfa_same_check,
                     "keep_same_intensity：同一窗口内各分子共用一个强度"
                     "（插件默认开）")

        self.ts_mfa_fixed_check = bind_check(
            v["ts_mfa_fixed_intensity"], checkbox("固定强度区间"))
        grid.add_row("", self.ts_mfa_fixed_check,
                     "fixed_intensity：把分子强度限制在下面的区间内")

        self.ts_mfa_range_entry = bind_text(v["ts_mfa_intensity_range"],
                                            text_edit(120))
        grid.add_row("期望强度", self.ts_mfa_range_entry,
                     "expected_intensity，写作 下限:上限（插件默认 500:2500），"
                     "仅在勾选固定强度时生效")

        # -- Camera Setup --
        self.ts_camera_offset_entry = bind_text(v["ts_camera_offset"],
                                                number_edit())
        grid.add_row("相机偏置", self.ts_camera_offset_entry,
                     "ThunderSTORM Camera Setup 的 offset", unit="ADU")

        self.ts_camera_p2a_entry = bind_text(v["ts_camera_photons_2_adu"],
                                             number_edit())
        grid.add_row("光子/ADU", self.ts_camera_p2a_entry,
                     "ThunderSTORM Camera Setup 的转换比")

        self.ts_camera_pixel_entry = bind_text(v["ts_camera_pixel_size"],
                                               number_edit())
        grid.add_row("相机像元（工厂值）", self.ts_camera_pixel_entry,
                     "ThunderSTORM Camera Setup 的工厂默认 80 nm，只读、不参与计算。"
                     "实际生效的是数据页「采集标定」的像元尺寸（默认跟随影片记录："
                     "Ti2 变倍 1.0× 为 160 nm，1.5× 为 106.7 nm），Python、MATLAB 导出、"
                     "TS 导出与 ImageJ 宏统一用它——两个像元若各自生效，纳米坐标会差"
                     "「像元 ÷ 80」倍（106.7 nm 时 1.33 倍，160 nm 时 2 倍）", unit="nm")
        # Read-only: the point of the fix is that there is exactly one
        # effective calibration. Leaving this editable recreates the two
        # competing values -- the panel said 80 while the chain used 106.4.
        self.ts_camera_pixel_entry.setReadOnly(True)

        self.ts_em_gain_check = bind_check(v["ts_camera_em_gain"],
                                           checkbox("EM 增益相机"))
        grid.add_row("", self.ts_em_gain_check,
                     "Camera Setup 的 isEmGain：勾选后按 EMCCD 的噪声模型换算")

        self.ts_em_gain_entry = bind_text(v["ts_camera_em_gain_value"],
                                          number_edit())
        grid.add_row("EM 增益", self.ts_em_gain_entry,
                     "Camera Setup 的 gainEM，仅在勾选 EM 增益时生效")

        card.add(grid)
        self.ts_grid = grid

        # Which module each parameter belongs to. A ThunderSTORM parameter is
        # read by exactly one builder arm (pipeline.build_filter's _cfg_map,
        # build_detector's per-name branches, build_estimator's model choice),
        # so a field whose arm is not selected changes nothing about the run.
        # Leaving all of them live made the card read as 29 equally relevant
        # settings; it is really one module's worth at a time.
        self.ts_filter_rows = {
            "compound_wavelet": (self.ts_wavelet_order_entry,
                                 self.ts_wavelet_scale_entry),
            "gaussian": (self.ts_gauss_sigma_entry,),
            "lowered_gaussian": (self.ts_gauss_sigma_entry,),
            "difference_of_gaussians": (self.ts_dog_pair,),
            "difference_of_box": (self.ts_dob_pair,),
            "box": (self.ts_box_size_entry,),
            "median": (self.ts_median_size_entry, self.ts_median_pattern),
            "empty": (),
        }
        self.ts_detector_rows = {
            "local_maximum": (self.ts_connectivity,),
            "non_max_suppression": (self.ts_nms_radius_entry,),
            "centroid_connected_components": (self.ts_watershed_check,),
        }
        # Center of mass and radial symmetry are not fitted models: their
        # build_estimator arms return CentroidFitter()/RadialSymmetryFitter()
        # and never look at the method, the PSF sigma or the crowded-field
        # settings. The fitting radius still applies -- it is the window every
        # estimator is handed.
        self.ts_psf_estimators = {"symmetric_gaussian",
                                  "integrated_symmetric_gaussian",
                                  "elliptic_gaussian"}
        # all TS widgets, greyed out when engine = matlab
        # Every widget that is actually in the grid. Disabling a Pair disables
        # its two fields with it, so the pairs go in as containers.
        self.ts_widgets = [
            self.ts_input_combo, self.ts_filter_combo, self.ts_detector_combo,
            self.ts_estimator_combo, self.ts_method_combo,
            self.ts_sigma_entry, self.ts_radius_entry,
            self.ts_threshold_entry,
            self.ts_wavelet_order_entry, self.ts_wavelet_scale_entry,
            self.ts_gauss_sigma_entry,
            self.ts_dog_pair, self.ts_dob_pair, self.ts_box_size_entry,
            self.ts_median_size_entry, self.ts_median_pattern,
            self.ts_connectivity, self.ts_nms_radius_entry,
            self.ts_mfa_check, self.ts_mfa_max_entry,
            self.ts_mfa_pvalue_entry, self.ts_mfa_same_check,
            self.ts_mfa_fixed_check, self.ts_mfa_range_entry,
            self.ts_camera_offset_entry, self.ts_camera_p2a_entry,
            self.ts_camera_pixel_entry, self.ts_em_gain_check,
            self.ts_em_gain_entry,
        ]
        return card

    # ------------------------------------------------------------- detection
    def _detection_card(self, v):
        card = Card("检测", "决定哪些像素算候选斑点，以及怎么拟合它们")
        grid = FieldGrid()
        self.detection_grid = grid

        self.th_combo = combo(230)
        bind_combo(v["th_mode"], self.th_combo, M.TH_CHOICES)
        grid.add_row("阈值方式", self.th_combo,
                     "固定计数不随噪声起伏，便于横向比较")

        self.k_entry = bind_text(v["k"], number_edit())
        grid.add_row("阈值 k", self.k_entry,
                     "每帧候选点 30 个左右算正常；产物名 th<k> 与 1b 自动选亮物质的阈值"
                     "也取它", unit="× 标准差")

        self.thresholds_entry = bind_text(v["detect_thresholds"], text_edit(160))
        grid.add_row("阈值集合", self.thresholds_entry,
                     "逗号分隔（如 5,6,7）：1a 单遍全部检测；留空只用工作阈值 k",
                     unit="th_all")

        self.abs_entry = bind_text(v["th_abs"], number_edit())
        grid.add_row("固定计数", self.abs_entry, "原版默认 500", unit="th_std")

        self.mask_entry = bind_text(v["mask_sz"], number_edit())
        grid.add_row("拟合窗口", self.mask_entry,
                     "必须是奇数；1b 的标记 / 亮物质窗口和步骤 3 的轨迹框也用它",
                     unit="mask_sz")

        self.mode_combo = combo(200)
        bind_combo(v["mode"], self.mode_combo, M.MODE_CHOICES)
        grid.add_row("带通模式", self.mode_combo)

        self.fit_combo = combo(200)
        bind_combo(v["fit_method"], self.fit_combo, M.FIT_CHOICES)
        grid.add_row("Gaussian 拟合", self.fit_combo)

        self.compat_combo = combo(200)
        bind_combo(v["detect_compat"], self.compat_combo,
                   M.DETECT_COMPAT_CHOICES)
        grid.add_row("候选选取", self.compat_combo,
                     "matlab 复现 s1 的两处 off-by-one（见 D-017）")

        self.kernel_combo = combo(200)
        bind_combo(v["fit_kernel"], self.kernel_combo, M.FIT_KERNEL_CHOICES)
        grid.add_row("拟合初值核", self.kernel_combo,
                     "两者实测同结果，matlab 仅供严格对拍")

        # -- iQ_autoGaussianSurfML's own constants, surfaced verbatim.
        # Defaults equal the MATLAB source's values, so shipping numbers are
        # unchanged; these exist so the fit is not a black box.
        self.fit_sigma_step = bind_text(v["fit_sigma_step"], number_edit())
        grid.add_row("σ 扫描步长", self.fit_sigma_step,
                     "初值网格的对数步长（matlab 源码 0.3）；越小初值越准越慢",
                     unit="fit_sigma_step")
        self.fit_max_iter = bind_text(v["fit_max_iter"], number_edit())
        grid.add_row("精修迭代上限", self.fit_max_iter,
                     "lsqcurvefit MaxIter（matlab 源码 100）",
                     unit="fit_max_iter")
        self.fit_tol = bind_text(v["fit_tol"], number_edit())
        grid.add_row("精修容差", self.fit_tol,
                     "收敛判据（默认 1e-7）", unit="fit_tol")
        self.fit_sigma_range = bind_text(v["fit_sigma_range"], number_edit())
        grid.add_row("σ 范围缩放", self.fit_sigma_range,
                     "对 matlab σ 上下限的倍率（1 = 源码原值；"
                     "宽大光斑可试 >1）", unit="fit_sigma_range")

        self.frames = Pair(96, "→")
        bind_text(v["start"], self.frames.left)
        bind_text(v["stop"], self.frames.right)
        grid.add_row("分析帧范围", self.frames,
                     "stop 填 -1 = 一直分析到最后一帧；1b 也在这个范围测漂移，"
                     "1c 要求漂移表覆盖它")

        self.seg_check = bind_check(v["use_seg"], checkbox("分块算局部阈值"))
        self.seg = Pair(80, "×")
        bind_text(v["seg_row"], self.seg.left)
        bind_text(v["seg_col"], self.seg.right)
        grid.add_row("", self.seg, "行 / 列 像素数；两种阈值方式都适用；"
                     "TS 引擎同样生效（阈值公式按块计算，SAFI 扩展）",
                     lead=self.seg_check)

        # Preview lives here, not in the TS engine card: it works for both
        # engines, and inside the TS card it was buried in a card that starts
        # folded whenever the engine is matlab.
        self.preview_button = button("预览检测结果…",
                                     on_click=self.preview_engine.emit)
        grid.add_row("", self.preview_button,
                     "读取一帧并叠加检测/拟合结果（两种引擎、可切换样品），调参用")

        card.add(grid)
        self.frame_note = label("", "NoteOk", wrap=True)
        card.add(self.frame_note)
        card.add_stretch()
        return card

    # ------------------------------------------------------------ background
    def _background_card(self, v):
        card = Card("背景扣除", "bkg_subtraction")
        grid = FieldGrid()

        self.bkg_combo = combo(230)
        bind_combo(v["bkg_mode"], self.bkg_combo, M.BKG_CHOICES)
        grid.add_row("方式", self.bkg_combo)

        self.bkg_window = Pair(80, "/")
        bind_text(v["bkg_back"], self.bkg_window.left)
        bind_text(v["bkg_fwd"], self.bkg_window.right)
        grid.add_row("滑动窗口", self.bkg_window,
                     "前 / 后帧数，insitu 扣背景用；1b 的测量范围、步骤 3 的轨迹质控和"
                     "支线 A 也用它")

        self.bkg_ref = bind_text(v["bkg_ref_n"], number_edit())
        grid.add_row("参考帧数", self.bkg_ref, "仅 first / last 使用", unit="帧")

        card.add(grid)
        self.bkg_note = label("", "FieldHint", wrap=True)
        card.add(self.bkg_note)
        card.add_stretch()
        return card

    # ----------------------------------------------------------------- wiring
    def _wire(self, v):
        # the three module selectors and the two switches decide which of the
        # ThunderSTORM parameters are read at all, so each of them has to
        # re-run the greying -- picking Median and still seeing live wavelet
        # fields is what made the card look like 29 equal settings
        for key in ("th_mode", "use_seg", "bkg_mode", "engine", "fit_method",
                    "ts_input", "ts_filter", "ts_detector", "ts_estimator",
                    "ts_mfa_enabled", "ts_mfa_fixed_intensity",
                    "ts_camera_em_gain"):
            v[key].changed.connect(lambda _value: self.refresh())
        for key in ("start", "stop", "exp_time", "bkg_back", "bkg_fwd",
                    "bkg_ref_n", "bkg_mode"):
            v[key].changed.connect(lambda _value: self._refresh_frame_note())

    @staticmethod
    def _grey(widget, off, why=""):
        """Disable ``widget`` when ``off``; the tooltip says why."""
        widget.setEnabled(not off)
        widget.setToolTip(why if off else "")

    def refresh(self):
        """Grey out whatever the current modes put out of play."""
        mdl = self.model
        ts_on = mdl.get("engine") == "thunderstorm"
        abs_mode = mdl.get("th_mode") == "abs"
        # under ThunderSTORM k still names the products and sets 1b's automatic
        # pick threshold, so it stays live; the MATLAB detector's own settings
        # are read by nothing (safi_run._ts_worker), nor the fit's knobs by the
        # fast fitter (safi_fit.fit_batch_method) -- D-050
        self.k_entry.setEnabled(ts_on or not abs_mode)
        self._grey(self.abs_entry, ts_on or not abs_mode,
                   "ThunderSTORM 引擎不读它" if ts_on else "")
        for widget in (self.th_combo, self.mode_combo, self.fit_combo,
                       self.compat_combo):
            self._grey(widget, ts_on, "ThunderSTORM 引擎不读它，用上面 TS 卡的设置")
        fast = mdl.get("fit_method") == "fast"
        for widget in (self.kernel_combo, self.fit_sigma_step, self.fit_max_iter,
                       self.fit_tol, self.fit_sigma_range):
            self._grey(widget, ts_on or fast,
                       "ThunderSTORM 引擎不读它" if ts_on else "fast 拟合不读它")
        self.bkg_note.setText(
            "ThunderSTORM 引擎、输入为 raw：1a 不扣背景；滑动窗口仍决定 1b 的测量范围，"
            "步骤 3 与支线 A 也用它" if ts_on and mdl.get("ts_input") == "raw" else "")

        seg_on = mdl.flag("use_seg")
        self.seg.left.setEnabled(seg_on)
        self.seg.right.setEnabled(seg_on)

        mode = mdl.get("bkg_mode")
        rolling = mode == "insitu"
        self.bkg_window.left.setEnabled(rolling)
        self.bkg_window.right.setEnabled(rolling)
        self.bkg_ref.setEnabled(mode in ("first", "last"))

        # TS controls only active when the engine is thunderstorm
        for widget in self.ts_widgets:
            widget.setEnabled(ts_on)
        self._refresh_ts_applicability(ts_on)
        # neither of these has an implementation behind it; never enable them
        self.ts_full_image_check.setEnabled(False)
        self.ts_watershed_check.setEnabled(False)
        # open the card the moment the engine is switched over, but leave it
        # alone afterwards -- an operator who folds it by hand keeps it folded
        if ts_on and not self._ts_seen:
            self.engine_card.set_collapsed(False)
        self._ts_seen = ts_on

        self._refresh_frame_note()

    def _refresh_ts_applicability(self, ts_on):
        """Grey out the parameters the selected modules do not read.

        Off rather than hidden: a field that vanishes takes its value with it
        and the operator cannot see what the other algorithm would need. A
        greyed row keeps the value visible, keeps the card's height steady
        while the combo is being tried, and says in its tooltip which
        algorithm it belongs to.
        """
        mdl = self.model
        grid = self.ts_grid

        def apply(mapping, selected, kind, choices):
            # One control can belong to several algorithms -- ts_gauss_sigma is
            # read by both Gaussian and Lowered Gaussian -- so ownership is
            # collected first and each row decided once. Enabling per entry in
            # a loop let a later entry switch a row back off, which greyed the
            # Gaussian sigma field while Gaussian was the selected filter.
            owners, live = {}, set()
            for key, controls in mapping.items():
                for control in controls:
                    owners.setdefault(id(control), []).append(
                        dict(choices).get(key, key))
                    if key == selected:
                        live.add(id(control))
            for controls in mapping.values():
                for control in controls:
                    names = "或".join(f"「{n}」" for n in owners[id(control)])
                    grid.set_row_enabled(control,
                                         ts_on and id(control) in live,
                                         f"仅在{kind}为{names}时生效")

        apply(self.ts_filter_rows, mdl.get("ts_filter"), "滤波器",
              M.TS_FILTER_CHOICES)
        apply(self.ts_detector_rows, mdl.get("ts_detector"), "检测器",
              M.TS_DETECTOR_CHOICES)

        # the PSF-model parameters, plus the whole crowded-field group
        fitted = mdl.get("ts_estimator") in self.ts_psf_estimators
        reason = "Center of mass / Radial symmetry 不拟合 PSF 模型，不读这一项"
        for control in (self.ts_method_combo, self.ts_sigma_entry,
                        self.ts_mfa_check):
            grid.set_row_enabled(control, ts_on and fitted, reason)

        # EM gain and the crowded-field sub-options mean nothing unless their
        # own switch is on, the way ThunderSTORM's dialog greys them out.
        # flag(), not bool(get()): the vars hold the config format's "1"/"0"
        # strings, and bool("0") is True.
        grid.set_row_enabled(self.ts_em_gain_entry,
                             ts_on and mdl.flag("ts_camera_em_gain"),
                             "仅在勾选「EM 增益相机」时生效")
        mfa_on = ts_on and fitted and mdl.flag("ts_mfa_enabled")
        for control in (self.ts_mfa_max_entry, self.ts_mfa_pvalue_entry,
                        self.ts_mfa_same_check, self.ts_mfa_fixed_check):
            grid.set_row_enabled(control, mfa_on,
                                 "仅在勾选「启用多分子拟合」时生效"
                                 if fitted else reason)
        # CrowdedFieldEstimatorUI.java:97 -- the expected-intensity field is
        # live only when both the crowded-field box and fixed intensity are on
        grid.set_row_enabled(
            self.ts_mfa_range_entry,
            mfa_on and mdl.flag("ts_mfa_fixed_intensity"),
            "仅在同时勾选「启用多分子拟合」与「固定强度区间」时生效")

    def _refresh_frame_note(self):
        text, tone = self.model.frame_note()
        self.frame_note.setText(("→ " + text) if text else "")
        self.frame_note.setObjectName(TONE_ROLE.get(tone, "FieldHint"))
        self.frame_note.style().unpolish(self.frame_note)
        self.frame_note.style().polish(self.frame_note)

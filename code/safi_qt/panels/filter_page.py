"""The event filter page: ten criteria applied to the fitted spots.

Each criterion is one row whose tick box doubles as its label, so what is on
and what its bounds are read together. The tkinter version put the ticks in the
label column of a shared grid and the bounds in the next cell, which worked but
gave no sense of how many criteria were actually live -- hence the running
"n/10 条生效" note, kept here.
"""
from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QWidget

from .. import model as M
from ..binding import bind_check, bind_combo, bind_text
from ..widgets import (
    Card, FieldGrid, Page, Pair, button, checkbox, combo, label, number_edit,
    row, text_edit,
)

TONE_ROLE = {"ok": "NoteOk", "warn": "NoteWarn", "err": "NoteErr", "dim": "FieldHint"}

# (flag, caption, keys, hint) -- one tuple per FIL column, in the original order
CRITERIA = (
    ("use_sigma", "sigma 下 / 上", ("sigma_min", "sigma_max"), "nm"),
    ("use_err", "定位误差 下 / 上", ("err_min", "err_max"),
     "nm · ★ 下限 25 nm 是故意的"),
    ("use_int", "强度 下 / 上", ("int_min", "int_max"),
     "counts · 上限填 inf 表示不限"),
    ("use_ellip", "椭率上限", ("ellip_max",), "0 是完美圆斑"),
    ("use_ring", "邻域比值下限", ("ring_min",),
     "★ 噪声尖峰约 0.05，真实 PSF 约 0.55"),
    ("use_r2", "r2 下限", ("r2_min",), "PSF 太窄，这条没有区分力"),
    ("use_sgmxy", "σx·σy 乘积 下 / 上", ("sgmxy_min", "sgmxy_max"),
     "FIL 第 9 列，原版开着但边界是 0~inf"),
    ("use_sm", "单分子 σ 上限 SM_flt", ("sm_flt",),
     "勾选时叠加在 σ 窗口之上；不勾也决定 flt_new 去掉偏暗的弥散 burst"),
    ("use_sgm_or_int", "σ | 强度 并集  σ下限 / 强度下限",
     ("sgmint_sgm", "sgmint_int"),
     "FIL 第 10 列；开启后 σ、强度两条的勾选不起作用，两个窗口改由并集使用"),
)
#: criteria whose bounds are read even with their own tick off (D-049):
#: SM_flt by flt_new's diffuse-burst rule, sigma and intensity by the union
ALWAYS_READ = {"use_sm"}
UNION_READS = ("use_sigma", "use_int")


class FilterPage(Page):
    preview_requested = Signal()
    compare_requested = Signal()
    inspect_requested = Signal()
    mask_tone_requested = Signal()
    pick_rois = Signal()
    clear_rois = Signal()
    save_rois = Signal()
    load_rois = Signal()
    map_rois = Signal()

    def __init__(self, mdl: M.Model, parent=None):
        super().__init__("事件筛选",
                         "勾选 = 该条生效，对应 FIL 第一行；1c 的参数都在这一页，"
                         "只改这里不必重跑 1a、1b，从 1c 起重跑",
                         parent)
        self.model = mdl
        self.flags = [flag for flag, *_ in CRITERIA]
        self.entries: dict[str, list[QWidget]] = {}

        self.add_actions(
            button("预览筛选结果…", "Primary", self.preview_requested.emit,
                   tip="打开图像分析工作台：复用 1a 定位，事件叠在参考图上，参数旁有分布，"
                       "改参数后自动重算；不写任何文件。原来的图 1 / 图 2 预览窗口在工作台"
                       "「参数对比与敏感性」里"),
            button("参数对比 / 敏感性…", on_click=self.compare_requested.emit,
                   tip="两组参数 A/B 对比，或一个参数取一串值看结果怎么变；用已有的 1a 结果，"
                       "和 1c 同一套代码，不写文件"),
            button("单事件检查…", on_click=self.inspect_requested.emit,
                   tip="列出 flt_new 或被否决的定位，点一条看原始像素、拟合、残差、前后帧和未通过的条件"),
            button("全部生效", on_click=lambda: self._set_all(True),
                   tip="勾上 9 条筛选；帧号区间另有开关"),
            button("全部关闭", on_click=lambda: self._set_all(False),
                   tip="取消 9 条筛选的勾选。SM_flt 的数值不受勾选影响，flt_new 仍按它"
                       "去掉偏暗的弥散 burst；帧号区间另有开关"),
            button("恢复默认组合", on_click=self._restore_defaults),
        )

        card = Card("筛选条件", "勾选的条目参与筛选。例外：SM_flt 不勾也决定 flt_new 去弥散 burst；"
                                "「σ | 强度 并集」开启时 σ 与强度窗口由并集使用")
        grid = FieldGrid(210)
        self.criteria_grid = grid
        self.row_controls = {}
        self.ticks = {}
        for flag, caption, keys, hint in CRITERIA:
            tick = bind_check(mdl.vars[flag], checkbox(caption))
            self.ticks[flag] = tick
            if len(keys) == 2:
                control = Pair(96, "/")
                bind_text(mdl.vars[keys[0]], control.left)
                bind_text(mdl.vars[keys[1]], control.right)
                self.entries[flag] = [control.left, control.right]
            else:
                control = bind_text(mdl.vars[keys[0]], number_edit(96))
                self.entries[flag] = [control]
            self.row_controls[flag] = control
            if flag == "use_sm":
                # a hint of its own: it says what the value still does with
                # the box off (review p.5)
                grid.add_row("", control, "", lead=tick)
                self.sm_hint = label("", "FieldHint", wrap=True)
                grid.grid.addWidget(self.sm_hint, grid._rows[id(control)], 2)
            else:
                grid.add_row("", control, hint, lead=tick)
        card.add(grid)

        self.note = label("", "FieldHint")
        card.add(self.note)
        self.add(card)
        self.add(self._region_card(mdl.vars))
        self.add(self._sample_card(mdl.vars))

        self.scan_card = scan = Card("多行筛选与出图（s3 的 sgm_flt / FIL_N / fit_max）",
                    "sgm_flt 每行重跑一遍筛选，最后一行另存规范名供下游步骤")
        sgrid = FieldGrid(210)
        self.sgm_entry = bind_text(mdl.vars["sgm_flt"], text_edit(210))
        sgrid.add_row("sgm_flt 行", self.sgm_entry,
                      "格式 σx下限,σy下限，行间分号；默认 0,0;100,100，"
                      "清空则单遍用上面的 σ 窗口")
        self.frame_n_check = bind_check(mdl.vars["use_frame_n"],
                                        checkbox("帧号区间"))
        self.frame_n = Pair(96, "/")
        bind_text(mdl.vars["frame_n_min"], self.frame_n.left)
        bind_text(mdl.vars["frame_n_max"], self.frame_n.right)
        sgrid.add_row("", self.frame_n,
                      "FIL_N：只保留帧号在区间内的事件；原版默认关",
                      lead=self.frame_n_check)
        self.fit_max_entry = bind_text(mdl.vars["fit_max"], number_edit(96))
        sgrid.add_row("σx 拟合上限", self.fit_max_entry,
                      "fit_max：σx 直方图高斯拟合的红线范围，只影响图",
                      unit="nm")
        self.fig2_dot_entry = bind_text(mdl.vars["fig2_marker_size"],
                                        number_edit(96))
        sgrid.add_row("图 2 点大小", self.fig2_dot_entry,
                      "MATLAB 的 MarkerSize，点径为它的三分之一 pt（最小 0.78）；"
                      "MATLAB 默认 6，点会连成片、盖住聚集，默认 3；只影响图",
                      unit="MarkerSize")
        self.fig2_mask_entry = bind_text(mdl.vars["fig2_mask_brightness"],
                                         number_edit(96))
        sgrid.add_row("图 2 底图亮度", self.fig2_mask_entry,
                      "点图与密度版里 mask 的亮度倍数：1 = 按 mask 自身最亮处定白点"
                      "（比 MATLAB 按 16 位满量程亮），越大越亮；只影响图",
                      unit="倍")
        self.fig2_contrast_entry = bind_text(mdl.vars["fig2_mask_contrast"],
                                             number_edit(96))
        sgrid.add_row("图 2 底图对比度", self.fig2_contrast_entry,
                      "1 = 默认；越大，棒与周围的明暗差越大；只影响图", unit="倍")
        sgrid.add_layout(row(
            button("mask 亮度 / 对比度…", on_click=self.mask_tone_requested.emit,
                   tip="看着 mask 调图 2 底图的亮度和对比度，可导出调整后的图"),
            None))
        self.auto_fig_check = bind_check(mdl.vars["auto_matlab_fig"],
                                         checkbox("自动重建 MATLAB .fig"))
        sgrid.add_row("", None, lead=self.auto_fig_check)
        self.auto_fig_note = label("", "FieldHint", wrap=True)
        sgrid.add_widget(self.auto_fig_note)
        scan.add(sgrid)
        self.add(scan)
        self.add(self._output_card(mdl.vars))
        self.finish()
        # hidden in the basic mode while at their defaults (D-063): r2 has no
        # discriminating power here, the other two are MATLAB columns
        self.expert_items = [("card", self.scan_card)] + [
            ("row", self.criteria_grid, self.row_controls[flag])
            for flag in ("use_r2", "use_sgmxy", "use_sgm_or_int")]

        for key in (*self.flags, "recon_mode", "sample_mode"):
            mdl.vars[key].changed.connect(lambda _value: self.refresh())
        mdl.vars["analysis_rois_by_dataset"].changed.connect(
            lambda _value: self.refresh_mask_readout())
        mdl.vars["mask_whole_im"].changed.connect(
            lambda _value: self.refresh_mask_readout())
        self.refresh()

    # ------------------------------------------------------------ analysis
    def _region_card(self, v):
        """s1's create_mask group. 1a always detects the whole field (the
        runner forces mask_whole_im for it); each ROI is cut out and analysed
        on its own from 1c on -- so the card is here, not on 检测 (D-049)."""
        card = Card("分析区域（ROI，从 1c 起生效）",
                    "1a 始终按全图检测；1c 起每个 ROI 单独分析，结果存进 ROI-<名称> 文件夹"
                    "。每次启动默认全图；载入 ROI 可复用原位置、大小及角度")
        grid = FieldGrid(112)
        self.whole_check = bind_check(v["mask_whole_im"],
                                      checkbox("整幅图像分析（mask_whole_im=1）"))
        grid.add_row("", self.whole_check)
        self.mask_dataset = combo(180)
        self.mask_dataset.currentTextChanged.connect(
            lambda _name: self.refresh_mask_readout())
        grid.add_row("数据集", self.mask_dataset)
        self.mask_rois = grid.add_prose("ROI", "—", "FieldHint")
        self.save_rois_button = button("保存 ROI…", on_click=self.save_rois.emit)
        self.load_rois_button = button(
            "载入 ROI…", on_click=self.load_rois.emit,
            tip="支持保存的 ROI、旧结果文件夹的 rois.json 和参数 JSON；载入后启用 ROI")
        self.mask_buttons = row(
            button("画 ROI…", on_click=self.pick_rois.emit),
            button("清除", on_click=self.clear_rois.emit),
            self.save_rois_button, self.load_rois_button,
            button("用到其他数据集…", on_click=self.map_rois.emit,
                   tip="把这个数据集的 ROI 用到其他数据集：沿用像素坐标，或按两幅图的平移"
                       "（相位相关）移过去；先看叠加图再应用"),
            None,
        )
        grid.add_layout(self.mask_buttons)
        self.nn_entry = bind_text(v["nn_frames"], number_edit(96))
        grid.add_row("预览平均帧数", self.nn_entry,
                     "NN：画 ROI 的预览取背景窗口之后的 N 帧均值，只影响预览", unit="帧")
        self.par_entry = bind_text(v["par_frame_select"], text_edit(96))
        grid.add_row("ROI 区间", self.par_entry,
                     "Par_frame_select：起,止（1 起）；0,0 = 全部 ROI")
        card.add(grid)
        return card

    def _sample_card(self, v):
        """The events near the sample in the mask (D-058/D-059): told apart
        on Fig.2, or the only ones kept. On this page, where 1c first uses
        it, as the analysis ROIs are."""
        card = Card("样品附近（按 mask，从 1c 起生效，默认不区分）",
                    "在 mask（图 2 底下的光学图）里找样品——棒、颗粒、团块，比背景明显暗或亮的都算；"
                    "MATLAB 没有这一步")
        grid = FieldGrid(112)
        self.sample_box = combo(230)
        bind_combo(v["sample_mode"], self.sample_box, M.SAMPLE_CHOICES)
        grid.add_row("样品附近的事件", self.sample_box,
                     "突出显示：只改图 2，样品附近的点画红色、其余变淡，结果不变；"
                     "只保留：筛掉样品外的事件，结果写进 near-sample-<距离>nm 子文件夹，"
                     "不覆盖其它结果")
        self.sample_near_entry = bind_text(v["sample_near_nm"], number_edit(96))
        grid.add_row("距样品", self.sample_near_entry,
                     "离样品（mask 里的样品像素）多远以内算「附近」；默认 300 nm，"
                     "160 nm/px 时约 2 px", unit="nm")
        self.sample_k_entry = bind_text(v["sample_k_mad"], number_edit(96))
        grid.add_row("找样品阈值", self.sample_k_entry,
                     "比背景暗或亮过几倍噪声算样品，越大找到的越少；默认 4",
                     unit="倍噪声")
        card.add(grid)
        card.add(label("先在「预览筛选结果…」里看：图 2 上青色线围起来的是「样品附近」，"
                       "数字里有样品附近与样品外的密度比和对齐检查。OM 照片与影片可能有"
                       "漂移，没对齐时「附近」圈错了地方", "FieldHint", wrap=True))
        return card

    def refresh_mask_readout(self):
        import json
        dataset = self.mask_dataset.currentText()
        text = "—"
        if dataset:
            raw = self.model.get("analysis_rois_by_dataset")
            try:
                import safi_config
                mapping = json.loads(raw or "{}")
                if not isinstance(mapping, dict):
                    mapping = {}
                own = mapping.get(dataset, [])
                batch = mapping.get(safi_config.BATCH_ROI_KEY, [])
                text = (f"{len(own)} 个 ROI（单独设置）" if own else
                        f"{len(batch)} 个 ROI（本批默认）" if batch else "未画")
            except ValueError:
                text = "坐标 JSON 无效"
        if self.model.flag("mask_whole_im"):
            text = f"全图模式；{text}（未启用）"
        self.mask_rois.setText(text)

    def set_mask_datasets(self, names):
        names = list(names)
        previous = self.mask_dataset.currentText()
        self.mask_dataset.blockSignals(True)
        self.mask_dataset.clear()
        self.mask_dataset.addItems(names)
        if previous in names:
            self.mask_dataset.setCurrentText(previous)
        elif names:
            self.mask_dataset.setCurrentText(names[0])
        self.mask_dataset.blockSignals(False)
        self.refresh_mask_readout()

    def _output_card(self, v):
        """What else 1c's output depends on. They sat on 动力学与统计 until
        2026-11-05, though 1c draws with them first; MATLAB s3 sets them too
        (operator's request, D-047)."""
        card = Card("出图分箱、burst 连接与超分辨重建（s3 的 step_size1 / step_pixel_size / Delta）",
                    "Delta 另影响阶段 4；渲染像元与宽度另用于支线 B（区域超分辨）")
        grid = FieldGrid(210)
        self.step1_entry = bind_text(v["step_size1"], number_edit(96))
        grid.add_row("定位图分箱", self.step1_entry,
                     "图 1 左上与图 3 二维直方图的格子大小，即标题里的 pixel size，"
                     "不是像元；只影响图", unit="nm")
        self.step_px_entry = bind_text(v["step_pixel_size"], number_edit(96))
        grid.add_row("σ 分箱", self.step_px_entry,
                     "图 1 的 σx–σy 二维直方图和强度–σx 图的 σ 轴格子大小（σx 直方图固定 "
                     "50 格、误差直方图固定 100 格）；只影响图", unit="nm")
        self.delta_entry = bind_text(v["delta_nm"], number_edit(96))
        grid.add_row("Delta", self.delta_entry,
                     "相邻帧 x、y 都在 Delta 内算同一分子（burst）：决定 flt_new 与图 1–4，"
                     "阶段 4 连接 burst 也用它；1a 写给 MATLAB s3 的 XYZ_count / repeat 表"
                     "也按它拆分，用 MATLAB s3 时改了要重跑 1a", unit="nm")
        self.recon_check = bind_check(v["use_recon"], checkbox("出超分辨重建图"))
        grid.add_row("", None, "原版 iQ_ReconImage；分辨率由定位精度而非分箱决定",
                     lead=self.recon_check)
        # not greyed with the tick: 支线 B renders with these either way
        self.recon_px = bind_text(v["recon_px_nm"], number_edit(96))
        grid.add_row("渲染像元", self.recon_px,
                     "取定位精度的一半以下；不出 1c 的重建图时支线 B 也用", unit="nm")
        self.recon_combo = combo(230)
        bind_combo(v["recon_mode"], self.recon_combo, M.RECON_CHOICES)
        grid.add_row("渲染宽度", self.recon_combo,
                     "matlab 为固定 11×11、σ=1 渲染像元 Gaussian；支线 B 也用")
        self.recon_sigma = bind_text(v["recon_fixed_sigma_nm"], number_edit(96))
        grid.add_row("固定宽度", self.recon_sigma, "仅 fixed 模式用", unit="nm")
        card.add(grid)
        return card

    def refresh(self):
        union = self.model.flag("use_sgm_or_int")
        for flag, entries in self.entries.items():
            on = (self.model.flag(flag) or flag in ALWAYS_READ
                  or (union and flag in UNION_READS))
            for entry in entries:
                entry.setEnabled(on)
        for flag in UNION_READS:
            # in the union these two ticks change nothing
            self.ticks[flag].setEnabled(not union)
        self.sm_hint.setText(
            "勾选：σx、σy 都要小于它（叠加在 σ 窗口之上）；flt_new 也按它去掉偏暗的弥散 burst"
            if self.model.flag("use_sm") else
            "未勾选：不卡单分子 σ，但数值仍在用——flt_new 按它去掉偏暗的弥散 burst")
        text, tone = self.model.flag_note(self.flags)
        self.note.setText(text)
        self.note.setObjectName(TONE_ROLE.get(tone, "FieldHint"))
        self.note.style().unpolish(self.note)
        self.note.style().polish(self.note)
        self.recon_sigma.setEnabled(self.model.get("recon_mode") == "fixed")
        # read only while the events near the sample are told apart (D-059)
        for entry in (self.sample_near_entry, self.sample_k_entry):
            entry.setEnabled(self.model.get("sample_mode") != "off")
        self.auto_fig_note.setText(
            "1c 结束时调用本机 MATLAB 批量重建，每张图旁生成同名 .fig"
            "（原生句柄可编辑）。未装 MATLAB 或无许可证时自动降级为"
            "只写数据包，不影响运行。")

    def _set_all(self, value):
        for flag in self.flags:
            self.model.set(flag, "1" if value else "0")
        self.refresh()

    def _restore_defaults(self):
        import safi_config as scfg
        for flag in self.flags:
            self.model.set(flag, "1" if scfg.DEFAULTS[flag] else "0")
        self.refresh()

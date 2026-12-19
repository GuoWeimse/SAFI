"""The data page: which movies to analyse, and how they were acquired.

The dataset table is the single editor for the legacy list-shaped config keys
(``datasets``, ``concentrations``, ``fluorophores`` ...). Those keys stay in the
config so every step script keeps working unchanged; nothing here writes them
directly, the table does, through ``Model.sync_dataset_config``.
"""
from __future__ import annotations

import os

from PySide6.QtCore import QItemSelectionModel, Qt, Signal
from PySide6.QtWidgets import QAbstractItemView, QHeaderView, QTreeWidget, \
    QTreeWidgetItem

from .. import model as M
from ..binding import bind_check, bind_combo, bind_text
from ..widgets import (
    Card, FieldGrid, Page, PathField, button, checkbox, combo,
    label, number_edit, responsive_columns, row,
)

COLUMNS = (("启用", 56), ("名称", 120), ("相对路径", 210), ("荧光分子", 90),
           ("波长", 64), ("浓度 (nM)", 96), ("阈值 k", 86), ("TS 阈值", 150),
           ("TS 小波 阶/尺度", 110), ("角色", 72),
           ("参考", 60), ("帧数", 80), ("曝光", 72), ("像元", 72), ("mask", 120),
           ("状态", 130))
#: each dataset's own pixel size and where it comes from (D-068)
PIXEL_COLUMN = 13
MASK_COLUMN = 14
ALL_DYES = "全部"
#: path and the algorithm-specific columns: shown on 「显示全部列」, and in the
#: name's tooltip always (review p.4: the table scrolled sideways)
DETAIL_COLUMNS = (2, 4, 7, 8)
#: widths while those are hidden, so the rest fits the narrowest viewport
COMPACT_WIDTHS = {0: 48, 1: 120, 3: 76, 5: 84, 6: 64, 9: 52, 10: 48, 11: 64,
                  12: 64, 13: 70, 14: 110}


class DataPage(Page):
    scan_requested = Signal()
    edit_requested = Signal()
    remove_requested = Signal()
    reference_requested = Signal()
    matlab_import_requested = Signal()
    toggle_requested = Signal(bool)
    toggle_all_requested = Signal(bool)
    recent_selected = Signal(int)
    fluorophore_selected = Signal(str)
    browse_src = Signal()
    browse_out = Signal()
    pixel_follow_requested = Signal()
    pixel_adopt_requested = Signal()
    global_mask_requested = Signal()
    global_mask_cleared = Signal()
    mask_tone_requested = Signal()

    def __init__(self, mdl: M.Model, parent=None):
        super().__init__("数据", "实验目录、参与分析的数据集，以及采集标定", parent)
        self.model = mdl
        v = mdl.vars

        self.add(self._project_card(v))
        self.add(self._datasets_card(v))
        self.camera_card = self._camera_card(v)
        self.survey_card = self._survey_card(v)
        self.add(responsive_columns(self._acquisition_card(v), self.camera_card))
        self.add(self.survey_card)
        self.finish()
        # hidden in the basic mode while at their defaults (D-063)
        self.expert_items = [("card", self.camera_card), ("card", self.survey_card)]

        for key in ("pixel_auto", "pixel_base", "magnification", "pixel_nm",
                    "pixel_from_movie", "global_mask", "exp_time", "src", "out"):
            v[key].changed.connect(lambda _value: self.refresh())
        self.refresh()

    # --------------------------------------------------------------- project
    def _project_card(self, v):
        card = Card("项目")
        # what this run will use, and where each value comes from (D-063)
        self.summary = label("", "FieldHint", wrap=True)
        card.add(self.summary)
        grid = FieldGrid(112)

        self.recent = combo()
        self.recent.activated.connect(self.recent_selected.emit)
        grid.add_row("最近实验", self.recent, wide=True)

        self.structure = combo(220)
        bind_combo(v["dataset_structure"], self.structure, M.STRUCTURE_CHOICES)
        grid.add_row("数据结构", self.structure)

        self.control_state = combo(220)
        bind_combo(v["control_state"], self.control_state, M.CONTROL_CHOICES)
        self.mode_note = label("", "NoteOk", wrap=True)
        grid.add_row("对照状态", self.control_state)
        grid.add_widget(self.mode_note)

        self.src = PathField("实验根目录")
        bind_text(v["src"], self.src.edit)
        self.src.browse_requested.connect(self.browse_src.emit)
        grid.add_row("实验根目录", self.src, wide=True)

        self.out = PathField("留空 = 实验根目录本身")
        bind_text(v["out"], self.out.edit)
        # typed by hand: a scan no longer points it at the scanned folder
        self.out.edit.textEdited.connect(lambda _text: self.model.note_output_edit())
        self.out.browse_requested.connect(self.browse_out.emit)
        grid.add_row("输出目录", self.out, wide=True)

        card.add(grid)
        return card

    # -------------------------------------------------------------- datasets
    def _datasets_card(self, v):
        card = Card("数据集", "只有「启用」为是的数据参与运行；「当前荧光分子」选一种会只勾选它的数据集，"
                              "之后仍可逐行改；双击一行可编辑（含手动选择 mask），"
                              "「一键选择 mask」给所有数据集用同一张")

        # a pick here rewrites 启用 and is done (D-051); the box then shows what
        # 启用 adds up to. textActivated: only a hand pick, also of the same item
        self.fluorophore = combo(130)
        self.fluorophore.setToolTip("选一种分子：只勾选它的数据集，其他的取消「启用」；"
                                    "选「全部」：全部勾选。之后仍可逐行改「启用」。\n"
                                    "显示的是已启用数据集的分子，有多种时显示「全部」")
        self.fluorophore.textActivated.connect(
            lambda text: self.fluorophore_selected.emit("" if text == ALL_DYES else text))
        self.enabled_count = label("", "FieldHint")
        self.all_columns = checkbox("全部列")
        self.all_columns.setToolTip("默认只显示常用列；相对路径、波长、TS 阈值与小波在"
                                    "名称的悬停提示里，双击一行可编辑全部")
        self.all_columns.toggled.connect(lambda _on: self._apply_columns())
        card.add(row(
            button("扫描实验目录", "Primary", self.scan_requested.emit),
            button("编辑所选", on_click=self.edit_requested.emit),
            button("删除所选", "Danger", self.remove_requested.emit),
            button("设为配准参考", on_click=self.reference_requested.emit),
            None,
            self.all_columns, 12,
            label("当前荧光分子", "FieldLabel"), self.fluorophore,
        ))

        self.table = QTreeWidget()
        self.table.setRootIsDecorated(False)
        self.table.setAlternatingRowColors(False)
        # several rows at once (Ctrl / Shift): 启用所选 / 停用所选 act on all
        self.table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.table.setUniformRowHeights(True)
        self.table.setMinimumHeight(150)
        self.table.setHeaderLabels([name for name, _ in COLUMNS])
        header = self.table.header()
        for index, (_name, width) in enumerate(COLUMNS):
            self.table.setColumnWidth(index, width)
            # the old table hard-coded every width, so "浓度 (nM)" and "状态"
            # were both clipped to "浓度 (n" and "状?"
            header.setSectionResizeMode(
                index, QHeaderView.Stretch if _name in ("相对路径", "状态")
                else QHeaderView.Interactive)
        self.table.itemDoubleClicked.connect(
            lambda *_: self.edit_requested.emit())
        self._apply_columns()
        card.add(self.table)

        # "所选" acts on the highlighted rows (Ctrl / Shift picks several);
        # "全部" acts on every row, which is
        # what you want when switching between a full multi-concentration run
        # and a single dataset -- clicking eight rows one at a time was the
        # only way to do that before.
        card.add(row(
            button("启用所选", on_click=lambda: self.toggle_requested.emit(True),
                   tip="启用选中的数据集；按住 Ctrl 或 Shift 点表格可选多个"),
            button("停用所选", on_click=lambda: self.toggle_requested.emit(False),
                   tip="停用选中的数据集；按住 Ctrl 或 Shift 点表格可选多个"),
            16,
            button("全部启用", on_click=lambda: self.toggle_all_requested.emit(True)),
            button("全部停用", on_click=lambda: self.toggle_all_requested.emit(False)),
            16,
            # not in the row above: a fifth button there pushes the card to
            # 986 px, past the 850 px the narrowest viewport gives it
            button("导入 MATLAB 产物", on_click=self.matlab_import_requested.emit,
                   tip="读取所选数据集的 MATLAB s1/s2 输出，转成 Python 产物"),
            None,
            self.enabled_count,
        ))

        # one mask for every dataset (D-044): an experiment's movies share a
        # field of view, and choosing it row by row was the only way before
        # wraps, so a long path never widens the card past the narrowest viewport
        self.global_mask_note = label("", "FieldHint", wrap=True)
        self.global_mask_clear = button("清除全局 mask",
                                        on_click=self.global_mask_cleared.emit)
        masks = row(
            button("一键选择 mask…", on_click=self.global_mask_requested.emit,
                   tip="选一张光学参考图作为全局 mask：所有数据集的图 2 都叠在它上面，"
                       "优先于各自选的和影片文件夹里的 mask"),
            self.global_mask_clear,
            # the picture only: the mask file is never changed (D-046)
            button("mask 亮度 / 对比度…", on_click=self.mask_tone_requested.emit,
                   tip="看着 mask 调图 2 底图的亮度和对比度；只改显示，不改 mask 文件"),
            12,
            self.global_mask_note,
        )
        masks.setStretchFactor(self.global_mask_note, 1)
        card.add(masks)
        return card

    def _apply_columns(self):
        """Compact (default) or every column; 启用 and 名称 stay first."""
        full = self.all_columns.isChecked()
        header = self.table.header()
        for index, (name, width) in enumerate(COLUMNS):
            self.table.setColumnHidden(index, index in DETAIL_COLUMNS and not full)
            if header.sectionResizeMode(index) != QHeaderView.Stretch:
                self.table.setColumnWidth(
                    index, width if full else COMPACT_WIDTHS.get(index, width))

    # ----------------------------------------------------------- acquisition
    def _acquisition_card(self, v):
        card = Card("采集标定")
        grid = FieldGrid(126)

        # each movie's own record wins; this is for movies that record none
        # (D-052)
        self.exposure = bind_text(v["exp_time"], number_edit())
        self.exposure_note = label("", "NoteOk", wrap=True)
        grid.add_row("曝光时间", self.exposure,
                     "影片记录了曝光时各数据集按自己的；这里只给没有记录的用", unit="秒")
        grid.add_widget(self.exposure_note)

        self.pixel_base = bind_text(v["pixel_base"], number_edit())
        grid.add_row("基准像元", self.pixel_base,
                     "★ 无额外放大时的值，要用标尺片实测", unit="nm")

        self.magnification = bind_text(v["magnification"], number_edit())
        grid.add_row("放大倍数", self.magnification, "物镜之外的额外放大")

        self.pixel_auto = bind_check(v["pixel_auto"],
                                     checkbox("由倍数换算像元（基准 / 倍数）"))
        grid.add_row("", None, lead=self.pixel_auto)

        self.pixel_nm = bind_text(v["pixel_nm"], number_edit())
        self.pixel_note = label("", "NoteOk", wrap=True)
        grid.add_row("像元尺寸", self.pixel_nm, unit="nm")
        grid.add_widget(self.pixel_note)
        self.pixel_adopt = button("用影片的像元",
                                  on_click=self.pixel_adopt_requested.emit)
        grid.add_layout(row(self.pixel_adopt, None))

        self.pixel_follow = bind_check(
            v["pixel_from_movie"],
            checkbox("像元跟随影片记录（扫描时自动填入；手动改像元即取消）"))
        grid.add_widget(self.pixel_follow)
        # user clicks only: bind_* block these signals when the model writes
        self.pixel_follow.toggled.connect(
            lambda on: on and self.pixel_follow_requested.emit())
        for edit in (self.pixel_nm, self.pixel_base, self.magnification):
            edit.textEdited.connect(lambda _text: self.model.note_pixel_edit())
        self.pixel_auto.toggled.connect(lambda _on: self.model.note_pixel_edit())

        card.add(grid)
        card.add_stretch()
        return card

    # ---------------------------------------------------------------- camera
    def _camera_card(self, v):
        card = Card("相机与荧光", "CAM_set / EM_wave_FP · 喂给 Thompson 定位误差")
        grid = FieldGrid(126)
        self.gain = bind_text(v["cam_gain"], number_edit())
        grid.add_row("EM 增益", self.gain, unit="CCD_gain")
        self.sens = bind_text(v["cam_sens"], number_edit())
        grid.add_row("灵敏度", self.sens, "e- per count", unit="CCD_sens")
        self.qe = bind_text(v["cam_qe"], number_edit())
        grid.add_row("量子效率", self.qe, "0 ~ 1", unit="CCD_QE")
        self.em_wave = bind_text(v["em_wave_nm"], number_edit())
        grid.add_row("发射波长", self.em_wave, "试卤灵 580 nm", unit="nm")
        card.add(grid)
        card.add_stretch()
        return card

    # ---------------------------------------------------------------- survey
    def _survey_card(self, v):
        """Run-page step 2 has no page of its own and one setting; it sat on
        检测 though 1a never reads it (D-049)."""
        card = Card("概览投影（运行页 2，可选）", "均值 / 标准差 / 最大 / 最小投影与激光光斑")
        grid = FieldGrid(126)
        self.stride_entry = bind_text(v["survey_stride"], number_edit())
        grid.add_row("概览抽帧间隔", self.stride_entry,
                     "只有步骤 2 用；步骤 4 开了光照归一化时才需要先跑 2", unit="帧")
        card.add(grid)
        return card

    # ---------------------------------------------------------------- refresh
    def refresh(self):
        for note, (text, tone) in ((self.pixel_note, self.model.pixel_note()),
                                   (self.exposure_note, self.model.exposure_note())):
            note.setText(text)
            note.setObjectName(
                {"ok": "NoteOk", "warn": "NoteWarn", "err": "NoteErr"}.get(
                    tone, "FieldHint"))
            note.style().unpolish(note)
            note.style().polish(note)
            note.setVisible(bool(text))
        text, tone, tip = self.model.calibration_summary()
        self.summary.setText(text)
        self.summary.setToolTip(tip)
        self.summary.setObjectName(
            {"warn": "NoteWarn", "err": "NoteErr"}.get(tone, "FieldHint"))
        self.summary.style().unpolish(self.summary)
        self.summary.style().polish(self.summary)
        self.pixel_nm.setReadOnly(self.model.flag("pixel_auto"))
        check = self.model.pixel_check()
        self.pixel_adopt.setVisible(check["status"] == "differs")
        if check["status"] == "differs":
            (movie,) = check["groups"]
            self.pixel_adopt.setText(f"用影片的 {movie:g} nm")
        mask = self.model.get("global_mask").strip()
        self.global_mask_clear.setVisible(bool(mask))
        # the folder and the name: a whole path can widen the card past the
        # narrowest viewport; the tooltip has it all
        short = os.path.join(os.path.basename(os.path.dirname(mask)),
                             os.path.basename(mask))
        self.global_mask_note.setText(
            f"全局 mask：{short}（所有数据集的图 2 都用它）" if mask
            else "未设全局 mask：各数据集用自己选的或影片文件夹里的 mask")
        self.global_mask_note.setToolTip(mask)

    def set_rows(self, rows, masks=None, pixels=None):
        """Redraw the table from the model's dataset rows.

        ``masks`` is one ``(text, tone, tooltip)`` per row (Model.mask_status):
        which image 2c will draw Fig.2 over, or why it will not run.
        ``pixels``: ``{name: (nm, source)}`` (Model.dataset_pixels). The rows
        selected stay selected.
        """
        keep = self.selected_indexes()
        current = self.selected_index()
        live = sum(1 for r in rows if r.get("enabled", True))
        self.enabled_count.setText(
            f"{live}/{len(rows)} 个参与运行" if rows else "没有数据集")
        self.table.clear()
        for number, r in enumerate(rows):
            concentration = r.get("concentration_nm")
            wave = ("" if not (r.get("ts_wavelet_order") or r.get("ts_wavelet_scale"))
                    else "{} / {}".format(r.get("ts_wavelet_order") or "-",
                                          r.get("ts_wavelet_scale") or "-"))
            item = QTreeWidgetItem([
                "是" if r.get("enabled", True) else "否",
                r.get("name", ""),
                r.get("path", ""),
                r.get("fluorophore", ""),
                "" if r.get("wavelength_nm") is None
                else f"{int(r['wavelength_nm'])}",
                "" if concentration is None else M.fmt(concentration),
                "" if r.get("threshold_k") is None else M.fmt(r["threshold_k"]),
                str(r.get("ts_threshold") or ""),
                wave,
                "样品" if r.get("role") == "sample" else "对照",
                "是" if r.get("reference") else "",
                str(r.get("frames") or ""),
                # the movie's own record (D-052); none: the panel's 曝光时间
                "按面板" if (seconds := M.safi_projects.recorded_exposure(r)) is None
                else f"{seconds * 1000:g} ms",
                "",
                "",
                r.get("status", ""),
            ])
            for index in (0, 4, 5, 6, 7, 8, 10, 11, 12, 13):
                item.setTextAlignment(index, Qt.AlignCenter)
            nm, source = (pixels or {}).get(r.get("name", ""), (None, ""))
            if nm:
                item.setText(PIXEL_COLUMN, f"{nm:.4g} nm")
                item.setToolTip(PIXEL_COLUMN, f"像元 {nm:g} nm · {source}\n双击这一行可给它单独设定")
            if seconds is None:
                item.setToolTip(12, "影片里没有曝光记录，按「采集标定」里的曝光时间换算")
            # the hidden columns, readable without widening the table
            item.setToolTip(1, "\n".join(f"{COLUMNS[i][0]}：{item.text(i) or '—'}"
                                         for i in (1, *DETAIL_COLUMNS)))
            if masks is not None:
                text, _tone, tip = masks[number]
                item.setText(MASK_COLUMN, text)
                item.setToolTip(MASK_COLUMN, tip)
            self.table.addTopLevelItem(item)
        for index in keep:
            if index < self.table.topLevelItemCount():
                self.table.topLevelItem(index).setSelected(True)
        if 0 <= current < self.table.topLevelItemCount():
            self.table.setCurrentItem(self.table.topLevelItem(current),
                                     0, QItemSelectionModel.NoUpdate)

    def selected_indexes(self):
        """Every highlighted row, in table order."""
        return sorted(self.table.indexOfTopLevelItem(item)
                      for item in self.table.selectedItems())

    def selected_index(self):
        item = self.table.currentItem()
        return self.table.indexOfTopLevelItem(item) if item is not None else -1

    def set_recents(self, labels):
        """Labels only; the caller keeps the items and resolves by index."""
        self.recent.blockSignals(True)
        self.recent.clear()
        self.recent.addItems(list(labels))
        self.recent.setCurrentIndex(-1)
        self.recent.blockSignals(False)

    def set_fluorophores(self, names, current=""):
        """全部 first, then each label the table carries; ``current`` "" is 全部.
        Signals stay blocked, and a pick only acts through textActivated, so
        redrawing never re-ticks a row (D-051)."""
        self.fluorophore.blockSignals(True)
        self.fluorophore.clear()
        self.fluorophore.addItems([ALL_DYES, *names])
        self.fluorophore.setCurrentText(current if current in names else ALL_DYES)
        self.fluorophore.blockSignals(False)

    def set_mode_note(self, text, tone="ok"):
        self.mode_note.setText(text)
        self.mode_note.setObjectName(
            {"ok": "NoteOk", "warn": "NoteWarn", "err": "NoteErr"}.get(
                tone, "FieldHint"))
        self.mode_note.style().unpolish(self.mode_note)
        self.mode_note.style().polish(self.mode_note)

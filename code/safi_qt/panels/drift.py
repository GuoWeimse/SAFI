"""The drift-correction page: step 2b, measure once and store the table.

The controls that decide how drift is measured live here, next to the step
that runs them. Applying the table is 2c's job, so nothing on this page can
invalidate a 2a product.
"""
from __future__ import annotations

from PySide6.QtCore import Signal

from .. import model as M
from ..binding import bind_check, bind_combo, bind_text
from ..widgets import (
    Card, FieldGrid, Page, button, checkbox, combo, label, number_edit, row,
)

TONE_ROLE = {"ok": "NoteOk", "warn": "NoteWarn", "err": "NoteErr", "dim": "FieldHint"}


class DriftPage(Page):
    pick_markers = Signal()
    clear_markers = Signal()
    pick_rois = Signal()
    clear_rois = Signal()
    pick_objects = Signal()
    clear_objects = Signal()

    def __init__(self, mdl: M.Model, parent=None):
        super().__init__("漂移校正", "1b：测一次漂移并存表，1c 载入时施加，所以改这里要从 1b 起重跑。"
                                     "1b 按检测页的分析帧范围测，标记 / 亮物质的窗口用检测页的"
                                     "拟合窗口，自动阈值取检测页的 k",
                         parent)
        self.model = mdl
        v = mdl.vars

        self.add(self._drift_card(v))
        self.finish()
        # hidden in the basic mode while at their defaults (D-063)
        self.expert_items = [("row", self.drift_grid, self.seg_entry),
                             ("row", self.drift_grid, self.threshold_entry)] + [
            ("row", self.xcorr_grid, control) for control in (
                self.block_entry, self.roi_size_entry, self.consensus_entry)]

        for key in ("use_drift", "drift_method"):
            v[key].changed.connect(lambda _value: self.refresh())
        for key in ("drift_coords", "drift_coords_by_dataset",
                    "drift_xcorr_rois_by_dataset", "drift_xcorr_roi_size_px"):
            v[key].changed.connect(
                lambda _value: self.refresh_drift_readout())
        v["drift_objects_by_dataset"].changed.connect(
            lambda _value: self.refresh_objects_readout())
        self.refresh()

    # ----------------------------------------------------------------- drift
    def _drift_card(self, v):
        card = Card("漂移校正", "drift_corr · 关闭时 1b 跳过，下列参数全部不参与计算")
        head = FieldGrid()
        self.drift_grid = head
        self.drift_check = bind_check(v["use_drift"], checkbox("启用漂移校正"))
        self.drift_combo = combo(230)
        bind_combo(v["drift_method"], self.drift_combo, M.DRIFT_CHOICES)
        head.add_row("", self.drift_combo, lead=self.drift_check)
        # these four and the three in the xcorr card had no field at all;
        # only a parameter file could set them (D-050)
        self.stride_entry = bind_text(v["drift_stride"], number_edit(96))
        head.add_row("采样间隔", self.stride_entry, "每隔这么多帧测一次漂移；三种方法都用",
                     unit="帧")
        self.seg_entry = bind_text(v["dft_seg_num"], number_edit(96))
        head.add_row("分段长度", self.seg_entry,
                     "长影片分段测量，再按 MATLAB s2 的方式首尾链接；三种方法都用", unit="帧")
        self.threshold_entry = bind_text(v["threshold_dftcorr"], number_edit(96))
        head.add_row("寻峰阈值", self.threshold_entry,
                     "marker / 亮物质自动选点用：均值 + 这么多个 σ；0 = 自动取 round(0.7 × k)",
                     unit="σ")
        card.add(head)

        xcorr = Card("相位相关 xcorr", "在参考 ROI 内做相位相关，无需人工标点")
        xgrid = FieldGrid(112)
        self.xcorr_grid = xgrid
        self.block_entry = bind_text(v["drift_block"], number_edit(96))
        xgrid.add_row("每次平均", self.block_entry,
                      "每次测量平均这么多帧；实测 20 帧噪声底约 1 px，100 帧约 0.08 px，"
                      "建议 ≥ 100", unit="帧")
        self.roi_size_entry = bind_text(v["drift_xcorr_roi_size_px"], number_edit(96))
        xgrid.add_row("ROI 边长", self.roi_size_entry, "三个参考区域各自的方框边长",
                      unit="px")
        self.consensus_entry = bind_text(v["drift_xcorr_consistency_px"], number_edit(96))
        xgrid.add_row("三区一致容差", self.consensus_entry,
                      "三个区域测得的漂移相差超过它就判为不一致", unit="px")
        self.xcorr_coords = xgrid.add_prose("三区域坐标", "—", "FieldHint")
        self.xcorr_status = label("", "FieldHint", wrap=True)
        xgrid.add_widget(self.xcorr_status)
        self.xcorr_buttons = row(
            button("选择 ROI…", on_click=self.pick_rois.emit),
            button("清除", on_click=self.clear_rois.emit),
            None,
        )
        xgrid.add_layout(self.xcorr_buttons)
        xcorr.add(xgrid)
        self.xcorr_card = xcorr

        marker = Card("位置标记 marker", "原版做法：每个数据集手动标 2 个点")
        mgrid = FieldGrid(112)
        self.marker_dataset = combo(180)
        self.marker_dataset.currentTextChanged.connect(
            lambda _name: self.refresh_drift_readout())
        mgrid.add_row("数据集", self.marker_dataset)
        self.marker_coords = mgrid.add_prose("坐标", "—", "FieldHint")
        self.marker_status = label("", "FieldHint", wrap=True)
        mgrid.add_widget(self.marker_status)
        self.marker_buttons = row(
            button("手动标点…", on_click=self.pick_markers.emit),
            button("清除", on_click=self.clear_markers.emit),
            None,
        )
        mgrid.add_layout(self.marker_buttons)
        marker.add(mgrid)
        self.marker_card = marker

        card.add(xcorr)
        card.add(marker)

        objects = Card("亮物质 objects", "加权质心（dftcorr_weighted_center）")
        ogrid = FieldGrid(112)
        self.obj_count = bind_text(v["num_obj"], number_edit(96))
        ogrid.add_row("物体数", self.obj_count, "num_obj", unit="个")
        self.obj_status = label("", "FieldHint", wrap=True)
        ogrid.add_widget(self.obj_status)
        self.obj_buttons = row(
            button("手动选点…", on_click=self.pick_objects.emit),
            button("清除", on_click=self.clear_objects.emit),
            None,
        )
        ogrid.add_layout(self.obj_buttons)
        objects.add(ogrid)
        self.objects_card = objects

        card.add(objects)
        return card

    # ------------------------------------------------------------- refreshing
    def refresh(self):
        """Grey out whatever the current mode puts out of play."""
        drift_on = self.model.flag("use_drift")
        method = self.model.get("drift_method")
        self.drift_combo.setEnabled(drift_on)
        self.stride_entry.setEnabled(drift_on)
        self.seg_entry.setEnabled(drift_on)
        self.threshold_entry.setEnabled(drift_on and method in ("marker", "objects"))
        self.xcorr_card.setEnabled(drift_on and method == "xcorr")
        self.marker_card.setEnabled(drift_on and method == "marker")
        self.objects_card.setEnabled(drift_on and method == "objects")
        self.refresh_drift_readout()
        self.refresh_objects_readout()

    def refresh_drift_readout(self):
        """Show each dataset's stored markers / ROIs and whether they hold up."""
        from .. import drift_flow
        dataset = self.marker_dataset.currentText()
        if not dataset:
            for widget in (self.marker_coords, self.marker_status,
                           self.xcorr_coords, self.xcorr_status):
                widget.setText("")
            return
        for coords_label, status_label, reader in (
                (self.marker_coords, self.marker_status,
                 drift_flow.marker_status),
                (self.xcorr_coords, self.xcorr_status,
                 drift_flow.xcorr_status)):
            coords, note, tone = reader(self.model, dataset)
            coords_label.setText(coords or "—")
            status_label.setText(note)
            status_label.setObjectName(TONE_ROLE.get(tone, "FieldHint"))
            status_label.style().unpolish(status_label)
            status_label.style().polish(status_label)

    def refresh_objects_readout(self):
        import json
        dataset = self.marker_dataset.currentText()
        text = ""
        if dataset:
            raw = self.model.get("drift_objects_by_dataset")
            try:
                mapping = json.loads(raw or "{}")
                pts = mapping.get(dataset, []) if isinstance(mapping, dict) else []
                text = (f"手动 {len(pts)} 个物体" if pts
                        else "未手动指定，自动按阈值选点")
            except ValueError:
                text = "坐标 JSON 无效"
        self.obj_status.setText(text)

    def set_marker_datasets(self, names):
        names = list(names)
        previous = self.marker_dataset.currentText()
        self.marker_dataset.blockSignals(True)
        self.marker_dataset.clear()
        self.marker_dataset.addItems(names)
        if previous in names:
            self.marker_dataset.setCurrentText(previous)
        elif names:
            # the sample group is the one whose drift matters most, so prefer it
            preferred = self.model.get("signal")
            self.marker_dataset.setCurrentText(
                preferred if preferred in names else names[0])
        self.marker_dataset.blockSignals(False)
        self.refresh_drift_readout()
        self.refresh_objects_readout()

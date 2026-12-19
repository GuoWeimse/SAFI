"""Edit one dataset row.

The tkinter panel asked for the five fields through five consecutive
``simpledialog.askstring`` prompts, so changing a concentration meant clicking
through name, role, fluorophore and threshold as well, with no way to see the
row while editing it and no way to go back. One form, validated on accept.
"""
from __future__ import annotations

import os
import sys

from PySide6.QtWidgets import (
    QDialog, QFileDialog, QHBoxLayout, QMessageBox, QVBoxLayout, QWidget,
)

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import safi_step3_sweep  # noqa: E402
import safi_store  # noqa: E402

from ..model import fmt  # noqa: E402
from ..widgets import (  # noqa: E402
    Card, FieldGrid, Pair, S, button, combo, number_edit, row, text_edit,
)

ROLES = (("sample", "样品 sample"), ("control", "对照 control"))


class DatasetEditor(QDialog):
    def __init__(self, dataset_row, parent=None, folder="", global_mask=""):
        super().__init__(parent)
        self.setWindowTitle("编辑数据集")
        self.setModal(True)
        self.setMinimumWidth(560)
        self.source = dataset_row
        self.folder = folder            # the movie folder, absolute
        self.result = None

        card = Card("数据集属性", dataset_row.get("path", ""))
        grid = FieldGrid(126)

        self.name = text_edit()
        self.name.setText(str(dataset_row.get("name", "")))
        grid.add_row("名称", self.name, wide=True)

        self.concentration = number_edit(140)
        value = dataset_row.get("concentration_nm")
        self.concentration.setText("" if value is None else fmt(value))
        grid.add_row("浓度", self.concentration, "对照组填 0", unit="nM")

        self.role = combo(200)
        for key, caption in ROLES:
            self.role.addItem(caption, userData=key)
        index = self.role.findData(dataset_row.get("role", "sample"))
        self.role.setCurrentIndex(max(index, 0))
        grid.add_row("角色", self.role)

        self.fluorophore = text_edit(200)
        self.fluorophore.setText(str(dataset_row.get("fluorophore", "")))
        grid.add_row("荧光分子", self.fluorophore,
                     "例如 RZ、Cy5、AlexaFluor647；不限种类")

        # its own pixel size (D-068): blank follows the movie's record
        self.pixel = number_edit(140)
        manual = dataset_row.get("pixel_manual")
        self.pixel.setText("" if not manual else fmt(manual))
        recorded = dataset_row.get("pixel_nm")
        self.pixel.setPlaceholderText(f"影片记录 {float(recorded):.4g}" if recorded
                                      else "影片没有记录")
        self.pixel.setToolTip("留空 = 用影片记录的像元（没有记录时用「采集标定」的）；"
                              "填了只给这个数据集用，运行时按它单独跑一遍")
        grid.add_row("像元", self.pixel, "留空 = 用影片记录的", unit="nm")

        self.threshold = text_edit(200)
        threshold = dataset_row.get("threshold_k")
        self.threshold.setText("" if threshold is None else fmt(threshold))
        grid.add_row("阈值 k", self.threshold,
                     "留空 = 继承全局 k；填多个值（如 5, 6, 7）= 逐轮扫描")

        self.ts_threshold = text_edit(200)
        self.ts_threshold.setText(
            str(dataset_row.get("ts_threshold") or ""))
        grid.add_row("TS 阈值公式", self.ts_threshold,
                     "仅 thunderstorm 引擎生效；留空 = 继承检测页的全局公式"
                     "（如 2*std(Wave.F1)；不能含分号或等号）")

        self.ts_wave_pair = Pair(64, "阶 / 尺度")
        self.ts_wave_pair.left.setText(
            str(dataset_row.get("ts_wavelet_order") or ""))
        self.ts_wave_pair.right.setText(
            str(dataset_row.get("ts_wavelet_scale") or ""))
        grid.add_row("TS 小波（按样品）", self.ts_wave_pair,
                     "仅 Compound wavelet 滤波器生效；留空 = 继承全局"
                     "（阶 1–5 整数，尺度 1–3 可含 0.5）")

        self.mask = text_edit()
        self.mask.setReadOnly(True)
        self.mask.setPlaceholderText("未手动选择 = 用影片文件夹里的 mask.tif / .tiff / .png")
        self.mask.setText(str(dataset_row.get("mask") or ""))
        holder = QWidget()
        line = QHBoxLayout(holder)
        line.setContentsMargins(0, 0, 0, 0)
        line.setSpacing(S["sm"])
        line.addWidget(self.mask, 1)
        line.addWidget(button("选择…", on_click=self._choose_mask))
        line.addWidget(button("清除", on_click=self.mask.clear))
        hint = ("1c 的图 2 叠在这张光学图上，尺寸须与影片相同；都没有时运行 1c 前会询问，"
                "不会自己生成")
        if global_mask:                 # it comes first (D-044)
            hint = (f"⚠ 已设全局 mask（{os.path.basename(global_mask)}），所有数据集都用它；"
                    "这里的选择要在数据页清除全局 mask 后才生效。" + hint)
        grid.add_row("mask（图 2 底图）", holder, hint, wide=True, below=True)

        card.add(grid)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(S["lg"], S["lg"], S["lg"], S["lg"])
        outer.setSpacing(S["md"])
        outer.addWidget(card)
        outer.addLayout(row(None, button("取消", on_click=self.reject),
                            button("确定", "Primary", self._accept)))

    def validate(self):
        """``(row, error)``: the edited row, or the reason it is not valid.

        Pure, so the rules can be asserted without a message box -- and a
        message box in a headless test blocks forever waiting to be dismissed.
        """
        name = self.name.text().strip()
        if not name:
            return None, ("名称不能为空", "数据集必须有名称。")
        try:
            concentration = float(self.concentration.text())
        except ValueError:
            return None, ("浓度有误", "浓度必须是数字，单位为 nM。")

        raw = self.pixel.text().strip()
        pixel = None
        if raw:
            try:
                pixel = float(raw)
            except ValueError:
                pixel = float("nan")
            if not (0 < pixel < 100000):
                return None, ("像元有误", "像元留空，或填一个大于 0 的数（nm）。")

        raw = self.threshold.text().strip()
        try:
            values = (() if not raw else safi_step3_sweep.parse_values(
                f"数据集 {name} k", raw))
        except ValueError as exc:
            return None, ("阈值有误", str(exc))
        threshold = (None if not values else values[0] if len(values) == 1
                     else ",".join(fmt(v) for v in values))

        ts_formula = self.ts_threshold.text().strip()
        if any(ch in ts_formula for ch in ";="):
            return None, ("TS 阈值公式有误",
                          "公式不能包含分号或等号（它们是按样品映射的分隔符）。")

        def _num(edit, cast, lo, hi):
            """(error, value): error None + value None = left blank."""
            raw = edit.text().strip()
            if not raw:
                return None, None
            try:
                value = cast(raw)
            except ValueError:
                return "bad", None
            if not (lo <= value <= hi):
                return "range", None
            return None, value
        bad = _num(self.ts_wave_pair.left, int, 1, 5)
        if bad[0] == "bad":
            return None, ("小波阶有误", "留空或 1–5 的整数。")
        if bad[0] == "range":
            return None, ("小波阶超出范围", "插件语义范围是 1–5。")
        wave_order = bad[1]
        bad = _num(self.ts_wave_pair.right, float, 1.0, 3.0)
        if bad[0] == "bad":
            return None, ("小波尺度有误", "留空或 1–3 的数字（可含 0.5 步长）。")
        if bad[0] == "range":
            return None, ("小波尺度超出范围", "插件语义范围是 1–3。")
        wave_scale = bad[1]

        mask = self.mask.text().strip()
        if mask:
            # the rules 2c applies: the file exists, is not read as a frame,
            # and is the movie's size
            problem = ""
            for paths in ((f"{name}={self.folder}" if self.folder else ""), ""):
                try:
                    # this row's own choice, whatever the global mask is
                    problem = safi_store.reference_image_problem(
                        name, {"src": "", "dataset_paths": paths,
                               "dataset_masks": {name: mask}, "global_mask": ""},
                        self.source.get("shape"))
                    break
                except ValueError:          # a name the path mapping cannot hold
                    continue
            if problem:
                return None, ("mask 不能用", problem)

        return dict(
            name=name,
            concentration_nm=concentration,
            role=self.role.currentData(),
            fluorophore=self.fluorophore.text().strip(),
            threshold_k=threshold,
            ts_threshold=(ts_formula or None),
            ts_wavelet_order=(None if wave_order is None else f"{wave_order:g}"),
            ts_wavelet_scale=(None if wave_scale is None else f"{wave_scale:g}"),
            mask=mask,
            pixel_manual=pixel,
            status="已确认",
        ), None

    def _choose_mask(self):
        current = self.mask.text().strip()
        start = os.path.dirname(current) if current else self.folder
        path, _ = QFileDialog.getOpenFileName(
            self, "选择光学参考图（mask）", start or "",
            "图像 (*.tif *.tiff *.png);;所有文件 (*.*)")
        if path:
            self.mask.setText(os.path.normpath(path))

    def _accept(self):
        row, error = self.validate()
        if error is not None:
            QMessageBox.critical(self, error[0], error[1])
            return
        self.result = row
        self.accept()

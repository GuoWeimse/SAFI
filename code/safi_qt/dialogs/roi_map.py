"""Carry the analysis ROIs of one dataset to others (D-063, review 5.5).

Each target dataset is registered to the source by phase correlation of the
images the ROI editor shows; the window draws, over the target's image, the
ROIs at the same pixel coordinates (dashed) and moved by that translation
(solid), says how well the translation explains the images and what does
not match (image size, recorded pixel size, ROIs off the image), and writes
the chosen version as each target's own ROIs on 「应用」.
"""
from __future__ import annotations

import io

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QButtonGroup, QDialog, QHBoxLayout, QTableWidget, QTableWidgetItem,
    QVBoxLayout,
)

from ..widgets import S, button, label, radio, row
from .compare import FitImage

import safi_regional  # noqa: E402
import safi_roi_map  # noqa: E402

#: below this correlation peak the translation explains little of the images
WEAK_PEAK = 0.05


def overlay_png(image, same, shifted, title):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.figure import Figure
    import numpy as np
    fig = Figure(figsize=(6.4, 6.0))
    ax = fig.subplots()
    lo, hi = np.percentile(image, [1, 99.7])
    ax.imshow(image, cmap="gray", vmin=lo, vmax=hi if hi > lo else lo + 1)
    for rois, style, colour, name in ((same, "--", "#f59e0b", "same pixels"),
                                      (shifted, "-", "#22d3ee", "moved by registration")):
        for number, roi in enumerate(rois or []):
            corners = safi_regional.roi_polygon(roi)
            closed = np.vstack([corners, corners[:1]])
            ax.plot(closed[:, 1], closed[:, 0], style, color=colour, lw=1.4,
                    label=name if number == 0 else None)
    ax.set_title(title, fontsize=9)
    ax.legend(fontsize=7, loc="lower right")
    ax.tick_params(labelsize=7)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100)
    return buf.getvalue()


class RoiMapDialog(QDialog):
    """``images``: {dataset: 2-D array}; ``pixels``: {dataset: recorded nm}."""

    def __init__(self, source, rois, images, pixels, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"把 {source} 的分析 ROI 用到其他数据集")
        self.source = source
        self.rois = list(rois)
        self.images = images
        self.result = None
        self.targets = [name for name in images if name != source]
        self.shifts = {}
        self.checks = {}
        for name in self.targets:
            try:
                d_row, d_col, peak = safi_roi_map.phase_shift(images[source], images[name])
                moved = safi_roi_map.moved(self.rois, d_row, d_col)
                error = ""
            except ValueError as exc:
                d_row = d_col = peak = None
                moved, error = None, str(exc)
            notes = safi_roi_map.consistency(
                {"name": source, "shape": images[source].shape,
                 "pixel_nm": pixels.get(source)},
                {"name": name, "shape": images[name].shape, "pixel_nm": pixels.get(name)})
            if error:
                notes.append(error)
            if peak is not None and peak < WEAK_PEAK:
                notes.append(f"相关峰只有 {peak:.3f}：两幅图不太像，平移量不可靠，请看叠加图")
            off_same = safi_roi_map.outside(self.rois, images[name].shape)
            off_moved = safi_roi_map.outside(moved, images[name].shape) if moved else []
            self.shifts[name] = {"d_row": d_row, "d_col": d_col, "peak": peak,
                                 "moved": moved, "notes": notes,
                                 "off_same": off_same, "off_moved": off_moved}
        self._build()
        self.resize(1150, 720)

    def _build(self):
        outer = QVBoxLayout(self)
        outer.setContentsMargins(S["lg"], S["lg"], S["lg"], S["md"])
        outer.addWidget(label(
            f"来源：{self.source} 的 {len(self.rois)} 个 ROI。相同的像素坐标不一定是同一个位置——"
            "影片之间样品台可能移动过。下表是各数据集相对来源的平移（相位相关，按画 ROI 时的预览图）；"
            "点一行看叠加：虚线 = 沿用像素坐标，实线 = 按平移移过去。", "FieldHint", wrap=True))
        split = QHBoxLayout()
        self.table = QTableWidget(len(self.targets), 5)
        self.table.setHorizontalHeaderLabels(["用", "数据集", "平移 行 / 列（px）", "相关峰", "检查"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.horizontalHeader().setStretchLastSection(True)
        for r, name in enumerate(self.targets):
            info = self.shifts[name]
            tick = QTableWidgetItem()
            tick.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            tick.setCheckState(Qt.Checked if info["moved"] is not None else Qt.Unchecked)
            self.table.setItem(r, 0, tick)
            self.table.setItem(r, 1, QTableWidgetItem(name))
            self.table.setItem(r, 2, QTableWidgetItem(
                "—" if info["d_row"] is None else f"{info['d_row']:+.2f} / {info['d_col']:+.2f}"))
            self.table.setItem(r, 3, QTableWidgetItem(
                "—" if info["peak"] is None else f"{info['peak']:.3f}"))
            problems = list(info["notes"])
            if info["off_moved"]:
                problems.append("平移后超出图像：" + "、".join(info["off_moved"]))
            check = QTableWidgetItem("⚠ " + "；".join(problems) if problems else "一致")
            check.setToolTip("\n".join(problems))
            self.table.setItem(r, 4, check)
        self.table.resizeColumnsToContents()
        self.table.setMinimumWidth(520)
        self.table.itemSelectionChanged.connect(self._show)
        split.addWidget(self.table, 0)
        self.image = FitImage()
        self.image.setMinimumWidth(420)
        split.addWidget(self.image, 1)
        outer.addLayout(split, 1)
        self.same_radio = radio("沿用像素坐标（不移动）")
        self.moved_radio = radio("按平移移过去（推荐：影片之间样品台可能动过）")
        self.moved_radio.setChecked(True)
        group = QButtonGroup(self)
        group.addButton(self.same_radio)
        group.addButton(self.moved_radio)
        outer.addLayout(row(self.moved_radio, 16, self.same_radio, None))
        outer.addLayout(row(label("应用后，勾选的数据集各自得到一组单独设置的 ROI（覆盖本批默认）",
                                  "FieldHint"), None,
                            button("应用", "Primary", self._apply),
                            button("取消", on_click=self.reject)))
        if self.targets:
            self.table.selectRow(0)

    def _show(self):
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            return
        name = self.targets[rows[0].row()]
        info = self.shifts[name]
        title = (f"{name}: shift {info['d_row']:+.2f} / {info['d_col']:+.2f} px, "
                 f"peak {info['peak']:.3f}" if info["d_row"] is not None else name)
        self.image.set_png(overlay_png(self.images[name], self.rois, info["moved"], title))

    def chosen(self):
        """{target: ROIs} as 「应用」 would write them."""
        out = {}
        for r, name in enumerate(self.targets):
            if self.table.item(r, 0).checkState() != Qt.Checked:
                continue
            info = self.shifts[name]
            if self.moved_radio.isChecked():
                if info["moved"] is None:
                    continue
                out[name] = info["moved"]
            else:
                out[name] = [safi_regional.validate_roi(roi) for roi in self.rois]
        return out

    def _apply(self):
        self.result = {"rois": self.chosen(),
                       "method": "moved" if self.moved_radio.isChecked() else "same",
                       "shifts": {name: (info["d_row"], info["d_col"], info["peak"])
                                  for name, info in self.shifts.items()}}
        self.accept()

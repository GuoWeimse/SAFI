"""Import a MATLAB s1/s2/s3 product directory, asking for what it does not record.

The importers refuse rather than invent (D-022): frame count, exposure, pixel
size and threshold k must come from the files themselves or from the caller.
This dialog is the third level of that resolution order -- "ask the user and
save an import record". Without it, a directory whose ``BKinfo_combo.mat`` is
missing could only be imported from a Python prompt, so the refusal read as
"this product cannot be used" instead of "tell me the two numbers".

Nothing is pre-filled with a plausible-looking stand-in: a field the files do
not answer starts empty, and 导入 stays disabled until it is filled.
"""
from __future__ import annotations

import os
import sys

from PySide6.QtWidgets import QDialog, QFileDialog, QMessageBox, QVBoxLayout

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from safi_thunderstorm import matlab_import as mi  # noqa: E402

from ..model import fmt  # noqa: E402
from ..widgets import (  # noqa: E402
    Card, FieldGrid, PathField, S, button, checkbox, label, number_edit, row,
    text_edit,
)


def _number(field, minimum=None):
    """``(value, error)`` for one numeric field; empty means "not given"."""
    raw = field.text().strip()
    if not raw:
        return None, None
    try:
        value = float(raw)
    except ValueError:
        return None, f"{raw} 不是数字"
    if minimum is not None and value <= minimum:
        return None, f"{fmt(value)} 必须大于 {fmt(minimum)}"
    return value, None


class MatlabImportDialog(QDialog):
    """Pick a MATLAB product directory, see what it records, supply the rest."""

    def __init__(self, dataset, start, pixel_nm, exp_time, parent=None):
        super().__init__(parent)
        self.setWindowTitle("导入 MATLAB 产物")
        self.setModal(True)
        self.setMinimumWidth(620)
        self.dataset = str(dataset)
        self.result = None
        self.probe = None

        self.card = Card(
            f"数据集 {self.dataset}",
            "读取 MATLAB s1/s2 的输出，转成 Python 产物；"
            "文件里没记录的采集信息必须填，不会用默认值代替")
        grid = FieldGrid(132)

        self.path = PathField("MATLAB 保存 XYZ_all_combo.mat 的目录")
        self.folder = self.path.edit
        self.path.browse_requested.connect(self._browse)
        grid.add_row("产物目录", self.path, wide=True)

        self.found = label("尚未选择目录", "FieldHint")
        self.found.setWordWrap(True)
        grid.add_row("文件记录", self.found, wide=True)

        self.frames = number_edit(140)
        grid.add_row("分析帧数", self.frames,
                     "留空 = 用 BKinfo 记录的帧数；BKinfo 缺失时必须填",
                     unit="帧")

        self.start = number_edit(140)
        self.start.setText(fmt(int(start)))
        grid.add_row("起始帧", self.start, "与影片里第一分析帧对应的全局帧号")

        self.exp_time = number_edit(140)
        self.exp_time.setText(fmt(exp_time))
        grid.add_row("曝光时间", self.exp_time,
                     "s1/s2 的输出不记录曝光，来自当前实验标定", unit="s")

        self.pixel_nm = number_edit(140)
        self.pixel_nm.setText(fmt(pixel_nm))
        grid.add_row("像元尺寸", self.pixel_nm,
                     "实验有效像元，与 Python/TS/ImageJ 各分支同一个值",
                     unit="nm/px")

        self.thresholds = text_edit()
        grid.add_row("阈值 k", self.thresholds,
                     "留空 = 用文件记录的 k；填多个用逗号分隔，"
                     "顺序须与 XYZ_all_combo 的阈值列一致", wide=True)

        self.with_drift = checkbox("同时导入 s2 漂移表（若存在）")
        self.with_drift.setChecked(True)
        grid.add_row("漂移", self.with_drift, wide=True)

        self.card.add(grid)

        self.verdict = label("", "FieldHint")
        self.verdict.setWordWrap(True)
        self.card.add(self.verdict)

        self.ok = button("导入", "Primary", self._accept)
        self.ok.setEnabled(False)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(S["lg"], S["lg"], S["lg"], S["lg"])
        outer.setSpacing(S["md"])
        outer.addWidget(self.card)
        outer.addLayout(row(None, button("取消", on_click=self.reject), self.ok))

        self.folder.textChanged.connect(self._rescan)
        # every field the verdict depends on, including 阈值 -- left out, the
        # banner kept showing "阈值 k 没有填写" after it had been filled in,
        # and 导入 stayed disabled
        for field in (self.frames, self.start, self.exp_time, self.pixel_nm,
                      self.thresholds):
            field.textChanged.connect(self._refresh_verdict)

    # ------------------------------------------------------------- scanning
    def _browse(self):
        folder = QFileDialog.getExistingDirectory(
            self, "选择 MATLAB 产物目录", self.folder.text().strip() or "")
        if folder:
            self.folder.setText(os.path.normpath(folder))

    def _rescan(self):
        folder = self.folder.text().strip()
        self.probe = None
        if not folder or not os.path.isdir(folder):
            self.found.setText("尚未选择目录" if not folder else "目录不存在")
            self._refresh_verdict()
            return
        try:
            self.probe = mi.probe_matlab_dir(folder)
        except (OSError, ValueError) as exc:          # unreadable .mat, ...
            self.found.setText(f"读取失败：{exc}")
            self._refresh_verdict()
            return
        self.found.setText(self._describe(self.probe))
        self._refresh_verdict()

    @staticmethod
    def _describe(probe):
        parts = []
        for name, info in probe["files"].items():
            parts.append(f"{'✓' if info['exists'] else '✗'} {name}")
        lines = ["　".join(parts)]
        if probe["frames"]:
            lines.append(f"分析帧数 {probe['frames']}"
                         f"（来源：{probe['frames_source']}）")
        else:
            lines.append("分析帧数：文件里没有记录，需要填写")
        if probe["thresholds"]:
            ks = "、".join(f"{k:g}" for k in probe["thresholds"])
            lines.append(f"阈值 k = {ks}（来源：{probe['thresholds_source']}）")
        else:
            lines.append("阈值 k：文件里没有记录，需要填写")
        if probe["threshold_columns"]:
            lines.append(f"XYZ_all_combo 有 {probe['threshold_columns']} 个阈值列")
        return "　|　".join(lines[:1]) + "\n" + "；".join(lines[1:])

    # ------------------------------------------------------------ validation
    def validate(self):
        """``(arguments, error)`` -- pure, so the rules are testable."""
        folder = self.folder.text().strip()
        if not folder:
            return None, "请选择 MATLAB 产物目录"
        if not os.path.isdir(folder):
            return None, f"目录不存在：{folder}"
        probe = self.probe or mi.probe_matlab_dir(folder)
        if not probe["has_s1"]:
            return None, "目录里没有 XYZ_all_combo.mat，MATLAB s1 是否已运行？"

        frames, error = _number(self.frames, 0)
        if error:
            return None, f"分析帧数：{error}"
        if not frames and not probe["frames"]:
            return None, ("分析帧数既没有记录在 BKinfo_combo.mat 里，也没有填写。"
                          "不会用「最后一个有事件的帧」代替——影片末尾通常还有"
                          "无事件帧，那样算出的速率会偏高")
        start, error = _number(self.start)
        if error:
            return None, f"起始帧：{error}"
        exp_time, error = _number(self.exp_time, 0)
        if error:
            return None, f"曝光时间：{error}"
        pixel_nm, error = _number(self.pixel_nm, 0)
        if error:
            return None, f"像元尺寸：{error}"

        raw = self.thresholds.text().strip()
        thresholds = None
        if raw:
            try:
                thresholds = [float(piece) for piece in
                              raw.replace("，", ",").split(",") if piece.strip()]
            except ValueError:
                return None, f"阈值 k：{raw} 里有不是数字的项"
            columns = probe["threshold_columns"]
            if columns and len(thresholds) != columns:
                return None, (f"阈值 k 填了 {len(thresholds)} 个，"
                              f"XYZ_all_combo 有 {columns} 个阈值列")
        elif not probe["thresholds"]:
            return None, ("阈值 k 既没有记录在产物里，也没有填写。"
                          "k 决定产物名，猜错会把一个阈值的事件挂到另一个名下")

        return {"matlab_dir": folder, "dataset": self.dataset,
                "start": int(start or 0), "frames": frames,
                "exp_time": exp_time, "pixel_nm": pixel_nm,
                "thresholds": thresholds,
                "import_drift": bool(self.with_drift.isChecked()
                                     and probe["has_s2"])}, None

    def capability_text(self):
        """What the import will be usable for, in the dialog's own words."""
        args, error = self.validate()
        if error:
            return f"⚠ {error}", False
        frames = int(args["frames"] or (self.probe or {}).get("frames") or 0)
        exp = float(args["exp_time"] or 0)
        caps = mi.import_capabilities({"frames": frames, "exp_time": exp})
        if caps["kinetics"]:
            return (f"✓ 可导入：观察窗口 {frames} 帧 × {fmt(exp)} s = "
                    f"{fmt(round(frames * exp, 2))} s，定位与动力学均可用"), True
        return (f"✓ 可导入：定位图可用；动力学不可用 — {caps['reason']}"), True

    def _refresh_verdict(self):
        text, ok = self.capability_text()
        self.verdict.setText(text)
        self.ok.setEnabled(ok)

    def _accept(self):
        args, error = self.validate()
        if error:
            QMessageBox.warning(self, "还不能导入", error)
            return
        self.result = args
        self.accept()

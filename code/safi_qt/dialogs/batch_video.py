"""Preview videos of several movies at once (D-068).

Each movie is rendered by the detection preview itself -- a preview window
built for that dataset and never shown -- so a file here is the file its
「导出 AVI… / GIF…」 writes with the same settings: the same frames, the
brightness / contrast / colour table set in the preview this session, the
same markers when asked for, and the dataset's own pixel size. One movie at
a time; a failure is reported and the next one goes on. Nothing but the
videos is written.
"""
from __future__ import annotations

import os

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QButtonGroup, QCheckBox, QComboBox, QDialog,
    QDoubleSpinBox, QFileDialog, QHBoxLayout, QListWidget, QListWidgetItem,
    QPlainTextEdit, QProgressBar, QRadioButton, QSpinBox, QVBoxLayout, QWidget,
)

from ..widgets import Card, FieldGrid, S, button, label, row

FPS = 10.0


def video_name(dataset, lo, hi, step, ext):
    return f"{dataset}_preview_{lo}-{hi}_step{step}.{ext}"


def free_path(path):
    """``path``, or ``name (2).ext`` ... when it is taken: a batch never
    overwrites a video silently."""
    if not os.path.exists(path):
        return path
    stem, ext = os.path.splitext(path)
    n = 2
    while os.path.exists(f"{stem} ({n}){ext}"):
        n += 1
    return f"{stem} ({n}){ext}"


class BatchVideoDialog(QDialog):
    def __init__(self, names, enabled, make_preview, start=0, chosen=None, parent=None):
        """``make_preview(name, frame)``: a detection preview window for that
        dataset, opened at ``frame`` (raises when the movie cannot be read);
        ``chosen``: the names ticked at first (default: the enabled ones)."""
        super().__init__(parent)
        self.setWindowTitle("导出多组影片的预览视频")
        self.setModal(True)
        self.setMinimumWidth(640)
        self.make_preview = make_preview
        self.stopping = False
        self.running = False
        self.results = []               # (name, path or None, note)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(S["lg"], S["lg"], S["lg"], S["lg"])
        outer.setSpacing(S["md"])

        pick = Card("数据集", "勾选要导出的影片；每个影片一个文件")
        self.list = QListWidget()
        self.list.setSelectionMode(QAbstractItemView.NoSelection)
        chosen = set(enabled if chosen is None else chosen)
        for name in names:
            item = QListWidgetItem(name + ("" if name in enabled else "（未启用）"))
            item.setData(Qt.UserRole, name)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked if name in chosen else Qt.Unchecked)
            self.list.addItem(item)
        self.list.setMinimumHeight(140)
        pick.add(self.list)
        pick.add(row(button("全选", on_click=lambda: self._tick(lambda _n: True)),
                     button("只选启用的", on_click=lambda: self._tick(lambda n: n in enabled)),
                     button("全不选", on_click=lambda: self._tick(lambda _n: False)), None))
        outer.addWidget(pick)

        settings = Card("画面", "与检测预览的导出相同；亮度 / 对比度 / 色表沿用检测预览里本次的设置")
        grid = FieldGrid(96)
        self.lo = QSpinBox()
        self.lo.setRange(0, 10_000_000)
        self.lo.setValue(max(0, int(start)))
        self.hi = QSpinBox()
        self.hi.setRange(0, 10_000_000)
        self.hi.setValue(int(start) + 99)
        self.hi.setSpecialValueText("到最后")
        span = QWidget()
        span_row = QHBoxLayout(span)
        span_row.setContentsMargins(0, 0, 0, 0)
        span_row.setSpacing(S["xs"])
        for widget in (self.lo, label("–"), self.hi):
            span_row.addWidget(widget)
        span_row.addStretch(1)
        grid.add_row("帧范围", span, "超出影片可预览的帧时按它夹紧")
        self.step = QSpinBox()
        self.step.setRange(1, 1000)
        self.step.setValue(1)
        grid.add_row("步长", self.step, "每 N 帧取一帧", unit="帧")
        self.fps = QDoubleSpinBox()
        self.fps.setRange(1.0, 200.0)
        self.fps.setDecimals(1)
        self.fps.setSuffix(" fps")
        self.fps.setValue(FPS)
        grid.add_row("速度", self.fps, "AVI 的帧率与 GIF 的帧间隔")
        self.format = QComboBox()
        self.format.addItem("AVI（MJPG，可插入 PowerPoint）", "AVI")
        self.format.addItem("GIF 动画", "GIF")
        grid.add_row("格式", self.format)
        settings.add(grid)
        self.native = QCheckBox("原始像素（影片一像素对视频一像素，不带坐标轴）")
        self.native.setChecked(True)
        self.markers = QCheckBox("标出检测与拟合（每帧都要检测，慢）")
        self.markers.setChecked(False)
        settings.add(self.native)
        settings.add(self.markers)
        outer.addWidget(settings)

        where = Card("保存到")
        self.own = QRadioButton("各影片自己的文件夹（与单个导出的默认位置相同）")
        self.one = QRadioButton("统一放到：")
        self.own.setChecked(True)
        group = QButtonGroup(self)
        group.addButton(self.own)
        group.addButton(self.one)
        self.folder = QPlainTextEdit()
        self.folder.setMaximumHeight(32)
        self.folder.setPlaceholderText("选一个文件夹")
        self.folder.setLineWrapMode(QPlainTextEdit.NoWrap)
        where.add(self.own)
        where.add(row(self.one, self.folder, button("选择…", on_click=self._choose)))
        where.add(label("文件名：<数据集>_preview_<起>-<止>_step<步长>.avi；同名文件已在时加 (2)、(3)，"
                        "不覆盖", "FieldHint", wrap=True))
        outer.addWidget(where)

        self.progress = QProgressBar()
        self.progress.hide()
        outer.addWidget(self.progress)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumHeight(120)
        self.log.hide()
        outer.addWidget(self.log)
        self.go = button("导出", "Primary", self.export)
        self.stop = button("停止", on_click=self._stop)
        self.stop.hide()
        self.close_button = button("关闭", on_click=self.reject)
        outer.addLayout(row(None, self.stop, self.close_button, self.go))

    # ------------------------------------------------------------ choices
    def _tick(self, rule):
        for i in range(self.list.count()):
            item = self.list.item(i)
            item.setCheckState(Qt.Checked if rule(item.data(Qt.UserRole)) else Qt.Unchecked)

    def ticked(self):
        return [self.list.item(i).data(Qt.UserRole) for i in range(self.list.count())
                if self.list.item(i).checkState() == Qt.Checked]

    def _choose(self):
        path = QFileDialog.getExistingDirectory(self, "视频统一放到", self.folder.toPlainText())
        if path:
            self.folder.setPlainText(os.path.normpath(path))
            self.one.setChecked(True)

    def _stop(self):
        self.stopping = True
        self._note("停止：当前影片写完这一帧后停下，已写的部分删除")

    def _note(self, text):
        self.log.show()
        self.log.appendPlainText(text)

    def reject(self):
        if self.running:
            self._stop()
            return
        super().reject()

    # ------------------------------------------------------------- export
    def export(self):
        """Every ticked movie, one after the other. Returns the results:
        [(name, path or None, note)]."""
        names = self.ticked()
        if not names:
            self._note("没有勾选数据集")
            return []
        folder = self.folder.toPlainText().strip()
        if self.one.isChecked() and not os.path.isdir(folder):
            self._note("「统一放到」的文件夹不存在：" + (folder or "（没有选）"))
            return []
        fmt = self.format.currentData()
        ext = "avi" if fmt == "AVI" else "gif"
        lo, hi, step = self.lo.value(), self.hi.value(), self.step.value()
        self.running, self.stopping = True, False
        self.results = []
        self.go.setEnabled(False)
        self.stop.show()
        self.progress.show()
        self.progress.setRange(0, len(names))
        self.progress.setValue(0)
        try:
            for number, name in enumerate(names):
                if self.stopping:
                    self.results.append((name, None, "未开始（已停止）"))
                    continue
                self._note(f"{name}：读取影片与背景窗口…")
                QApplication.processEvents()
                self.results.append(self._one(name, lo, hi, step, fmt, ext,
                                           folder if self.one.isChecked() else ""))
                path, note = self.results[-1][1:]
                self._note(f"{'✓' if path else '✗'} {name}：{note}")
                self.progress.setValue(number + 1)
                QApplication.processEvents()
        finally:
            self.running = False
            self.go.setEnabled(True)
            self.stop.hide()
        good = sum(1 for _n, path, _note in self.results if path)
        self._note(f"完成：{good} / {len(names)} 个影片已导出")
        return self.results

    def _one(self, name, lo, hi, step, fmt, ext, folder):
        try:
            preview = self.make_preview(name, lo)
        except Exception as exc:                          # noqa: BLE001
            return name, None, f"打不开：{type(exc).__name__}: {exc}"
        path = ""
        try:
            first, last = preview.lo_ok, preview.hi_ok - 1
            a = min(max(lo, first), last)
            b = last if hi == 0 else min(max(hi, first), last)
            if b < a:
                a, b = b, a
            idxs = list(range(a, b + 1, step))
            if not idxs:
                return name, None, f"可导出的帧是 {first}–{last}，与所选范围不重叠"
            preview.chk_native.setChecked(self.native.isChecked())
            if hasattr(preview, "chk_markers"):
                preview.chk_markers.setChecked(self.markers.isChecked())
            preview.spin_fps.setValue(self.fps.value())
            where = folder or preview._data_folder() or os.getcwd()
            path = free_path(os.path.join(where, video_name(name, a, b, step, ext)))
            written = preview._render_and_write(idxs, path, fmt, raise_errors=True,
                                                restore=False,
                                                should_stop=lambda: self.stopping)
            note = f"{written} 帧（{a}–{b}，步长 {step}）→ {path}"
            if a != lo or (hi and b != hi):
                note += f"（按可预览区间 {first}–{last} 夹紧）"
            return name, path, note
        except Exception as exc:                          # noqa: BLE001
            if path and os.path.exists(path):
                try:
                    os.remove(path)
                except OSError:
                    pass
            return name, None, f"{type(exc).__name__}: {exc}"
        finally:
            preview.deleteLater()

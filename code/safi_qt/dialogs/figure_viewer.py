"""One window that accumulates the figures each step writes.

Deliberately not modal and not one window per step: a six-step run would
otherwise bury the panel under six popups, and you could not compare the
diagnostic from stage 2 against the kinetics from stage 4.

Since D-055 a figure is shown as the figure itself when its zoomable copy
exists -- the .pyzw beside the PNG, or this session's cache -- and zooms,
pans and gives data tips like a MATLAB figure (safi_live_viewer). Without
one (older results, or a figure that could not be kept) the PNG is shown,
shrunk to fit, as before. 「打开图…」 opens any saved .pyzw.
"""
from __future__ import annotations

import os

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import QFileDialog, QVBoxLayout, QWidget

from ..widgets import S, button, label, row

import safi_live_figure  # noqa: E402  (model put code/ on sys.path)

NO_LIVE_NOTE = ("这张图没有可缩放的版本（较早的结果，或这次没能存下来），显示的是 PNG；"
                "重跑这一步即可缩放")


class FigureViewer(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent, Qt.Window)
        self.setWindowTitle("出图")
        self.resize(1080, 820)
        self.paths: list[str] = []
        self.index = 0
        self.view = None              # made on the first figure: matplotlib's Qt canvas

        self.caption = label("", "SectionTitle")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(S["lg"], S["md"], S["lg"], S["md"])
        outer.setSpacing(S["sm"])
        outer.addLayout(row(
            button("◀ 上一张", on_click=lambda: self.step(-1)),
            button("下一张 ▶", on_click=lambda: self.step(1)),
            self.caption, None,
            button("打开图…", on_click=self._open_file,
                   tip="打开存下来的可缩放图（.pyzw）"),
            button("打开所在目录", on_click=self._open_dir),
        ))
        self.holder = QVBoxLayout()
        outer.addLayout(self.holder, 1)

        for keys, delta in (("Left", -1), ("Right", 1)):
            shortcut = QShortcut(QKeySequence(keys), self)
            shortcut.activated.connect(lambda d=delta: self.step(d))
        close = QShortcut(QKeySequence("Escape"), self)
        close.activated.connect(self.hide)

    def add(self, paths):
        """Append figures, skipping ones already listed, and jump to the first."""
        first_new = None
        for path in paths:
            if path not in self.paths:
                self.paths.append(path)
                if first_new is None:
                    first_new = len(self.paths) - 1
        if not self.paths:
            return
        if first_new is not None:
            self.index = first_new
        self.show()
        self.raise_()
        self._render()

    def step(self, delta):
        if self.paths:
            self.index = (self.index + delta) % len(self.paths)
            self._render()

    def _figure_view(self):
        if self.view is None:
            from safi_live_viewer import LiveFigure
            self.view = LiveFigure(self)
            self.holder.addWidget(self.view)
        return self.view

    def _render(self):
        if not self.paths:
            return
        path = self.paths[self.index]
        view = self._figure_view()
        name = os.path.basename(path)
        if path.lower().endswith(safi_live_figure.SUFFIX):
            try:
                view.show_figure(*safi_live_figure.read_pyzw(path))
            except Exception as exc:                 # noqa: BLE001
                view.show_text(f"打不开 {name}：{exc}")
        else:
            found = safi_live_figure.recall(path)
            if found is not None:
                view.show_figure(*found)
            elif os.path.isfile(path):
                view.show_png(path, note=NO_LIVE_NOTE)
            else:
                view.show_text(f"找不到 {name}")
        self.caption.setText(f"{self.index + 1}/{len(self.paths)}　{name}")

    def _open_file(self):
        start = (os.path.dirname(self.paths[self.index]) if self.paths
                 else os.path.expanduser("~"))
        path, _ = QFileDialog.getOpenFileName(
            self, "打开可缩放的图", start, "可缩放的图 (*.pyzw);;所有文件 (*.*)")
        if path:
            self.add([path])

    def _open_dir(self):
        if self.paths:
            os.startfile(os.path.dirname(self.paths[self.index]))  # noqa: S606

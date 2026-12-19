"""Particle explorer (D-063, review 6.2): pick one particle -- in the table or
by clicking the map -- and see, across every dataset step 4 ran on, where
its bursts land, when they happen, how long it waits between them and how
its rate goes with concentration.

D-064 (second review, Bug 04): by default it shows step 4's own result --
saved counts and rates, bursts given to particles with the radius, pixel and
exposure step 4 ran with -- and says so; 「参数探索」 recomputes at another
radius and is labelled a preview. One id is followed across datasets only
when their products name the same particle master.

Reads step 4's (and 1c's density) products only; 「导出该颗粒…」 writes a CSV
of the particle's bursts.
"""
from __future__ import annotations

import csv
import os

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication, QDialog, QFileDialog, QMessageBox, QSplitter,
    QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from ..context import ExperimentContext
from ..widgets import S, button, checkbox, combo, label, number_edit, row

import safi_particle_view as PV  # noqa: E402

COLOURS = ("#2563eb", "#d62728", "#16a34a", "#9333ea", "#f59e0b", "#0891b2",
           "#be185d", "#4b5563")


def _canvas(size):
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
    from matplotlib.figure import Figure
    figure = Figure(figsize=size)
    canvas = FigureCanvasQTAgg(figure)
    return figure, canvas


class ParticleDialog(QDialog):
    def __init__(self, model, cfg, parent=None, datasets=None):
        super().__init__(parent)
        self.setWindowTitle("颗粒浏览：一个颗粒在各数据集里的事件")
        self.model = model
        self.cfg = dict(cfg)
        rows = {r.get("name", ""): r for r in model.dataset_rows}
        self.info = {name: rows.get(name, {}) for name in cfg.get("datasets") or []}
        self.missing = []
        if datasets is None:
            datasets = []
            QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                for name in cfg.get("datasets") or []:
                    try:
                        datasets.append(PV.load_dataset(name, self.cfg, model.out_path()))
                    except Exception as exc:              # noqa: BLE001
                        self.missing.append(f"{name}（{type(exc).__name__}）")
            finally:
                QApplication.restoreOverrideCursor()
        self.formal = datasets
        self.datasets = datasets
        self.selected = None
        self.opened = ExperimentContext.from_model(model)
        self.link_state, self.link_text = PV.link_status(self.formal)
        self._build()
        from PySide6.QtCore import QTimer
        self._ctx_timer = QTimer(self)
        self._ctx_timer.setSingleShot(True)
        self._ctx_timer.setInterval(300)
        self._ctx_timer.timeout.connect(self._context_changed)
        self._watching = []
        for key in ("src", "out"):
            slot = (lambda _value: self._ctx_timer.start())
            model.vars[key].changed.connect(slot)
            self._watching.append((model.vars[key], slot))
        self.resize(1320, 860)
        if self.table.rowCount():
            self.table.selectRow(0)

    # -------------------------------------------------------------- layout
    def _build(self):
        outer = QVBoxLayout(self)
        outer.setContentsMargins(S["lg"], S["lg"], S["lg"], S["md"])
        note = ("在表里选一行，或在左图上点一个颗粒。burst 按步骤 4 的规则归到颗粒"
                "（离中心 particle_nm 以内最近的那个），数字与步骤 4 一致。机制解释仍要对照实验和统计检验。")
        if self.missing:
            note += "　没有步骤 4 结果、未列出：" + "、".join(self.missing)
        outer.addWidget(label(note, "FieldHint", wrap=True))
        # formal (step 4's numbers) or a recomputed preview (D-064, Bug 04)
        self.mode_box = combo(260)
        self.mode_box.addItem("正式结果（步骤 4 保存的数）", PV.FORMAL)
        self.mode_box.addItem("参数探索（重新计算的预览）", PV.EXPLORE)
        self.radius = number_edit(80)
        self.radius.setText(f"{self.formal[0]['radius_nm']:g}" if self.formal else "300")
        self.radius.setToolTip("只在参数探索里用：临时的颗粒归属半径，不改面板、不改步骤 4 的结果")
        self.mode_box.currentIndexChanged.connect(lambda _i: self._apply_mode())
        self.recompute = button("重算预览", on_click=self._apply_mode)
        self.link_check = checkbox("按编号跨数据集对应（主表未核验）")
        self.link_check.setToolTip("只有旧产物（没记下主表）时可选：自己确认各数据集用的是同一张主表再勾")
        self.link_check.setVisible(self.link_state == "unverified")
        self.link_check.toggled.connect(lambda _on: self._relink())
        outer.addLayout(row(label("显示", "FieldLabel"), self.mode_box, 12,
                            label("归属半径", "FieldLabel"), self.radius, label("nm", "FieldUnit"),
                            self.recompute, 16, self.link_check, None))
        self.mode_note = label("", "FieldHint", wrap=True)
        outer.addWidget(self.mode_note)
        self.banner = label("", "NoteErr", wrap=True)
        self.banner.hide()
        outer.addWidget(self.banner)
        split = QSplitter(Qt.Horizontal)

        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        self.map_box = combo(200)
        for d in self.datasets:
            self.map_box.addItem(d["dataset"])
        self.map_box.currentIndexChanged.connect(
            lambda _i: self._relink() if not self.linked() else self._draw_map())
        left_layout.addLayout(row(label("底图", "FieldLabel"), self.map_box, None))
        self.map_figure, self.map_canvas = _canvas((5.2, 5.0))
        self.map_canvas.mpl_connect("button_press_event", self._clicked)
        left_layout.addWidget(self.map_canvas, 1)
        self.table = QTableWidget(0, 1)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setSelectionMode(QTableWidget.SingleSelection)
        self.table.itemSelectionChanged.connect(self._table_selected)
        left_layout.addWidget(self.table, 1)
        split.addWidget(left)

        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        self.summary = label("", "FieldHint", wrap=True)
        self.summary.setTextInteractionFlags(Qt.TextSelectableByMouse)
        right_layout.addWidget(self.summary)
        self.detail_figure, self.detail_canvas = _canvas((7.4, 6.2))
        right_layout.addWidget(self.detail_canvas, 1)
        right_layout.addLayout(row(None, button("导出该颗粒…", on_click=self._export),
                                   button("关闭", on_click=self.reject)))
        split.addWidget(right)
        split.setStretchFactor(0, 2)
        split.setStretchFactor(1, 3)
        outer.addWidget(split, 1)
        self._apply_mode()

    def _context_changed(self):
        """Step 4's products do not follow panel edits; a switch of experiment
        is said, and what is shown stays the opened experiment's (D-064)."""
        moved = self.opened.differences(ExperimentContext.from_model(self.model))
        self.banner.setText("⚠ 实验已切换：" + "；".join(moved)
                            + "。这里仍是打开时那个实验的步骤 4 结果；看新实验请关闭后重新打开。")
        self.banner.setVisible(bool(moved))

    def refresh_context(self):
        """For a caller that changed the rows without touching src/out."""
        self._context_changed()

    def done(self, result):
        for var, slot in self._watching:
            try:
                var.changed.disconnect(slot)
            except (RuntimeError, TypeError):
                pass
        self._watching = []
        self._ctx_timer.stop()
        super().done(result)

    # ------------------------------------------------------------- modes
    def linked(self):
        """Whether one id is followed across datasets."""
        return self.link_state == "verified" or (
            self.link_state == "unverified" and self.link_check.isChecked())

    def _shown(self):
        """The datasets the table and panels b-d use: all when linked, else
        the map's own."""
        if self.linked() or not self.datasets:
            return self.datasets
        return [self.datasets[max(self.map_box.currentIndex(), 0)]]

    def _apply_mode(self):
        mode = self.mode_box.currentData()
        self.radius.setEnabled(mode == PV.EXPLORE)
        self.recompute.setEnabled(mode == PV.EXPLORE)
        if mode == PV.EXPLORE:
            try:
                radius = float(self.radius.text())
                if radius <= 0:
                    raise ValueError
            except ValueError:
                QMessageBox.warning(self, "半径有误", "归属半径要是正数（nm）。")
                return
            self.datasets = [PV.explore(d, radius) for d in self.formal]
            self.mode_note.setText(
                f"⚠ 参数探索：按 {radius:g} nm 重新归属 burst 后的预览，不是步骤 4 的结果；"
                "要正式结果请改面板参数后重跑步骤 4。")
            self.mode_note.setObjectName("NoteWarn")
        else:
            self.datasets = self.formal
            lines = []
            for d in self.formal:
                params = d.get("params") or {}
                used = "、".join(f"{name} {value:g}（{where}）" for name, (value, where) in (
                    ("颗粒半径 nm", params.get("particle_nm", (d["radius_nm"], "?"))),
                    ("像元 nm", params.get("pixel_nm", (d["pixel_nm"], "?"))),
                    ("曝光 s", params.get("exp_time", (d["exp_time"], "?")))))
                check = ("与保存的计数一致" if d.get("mismatch") == 0 else
                         f"⚠ {d['mismatch']} 个颗粒与保存的计数不一致" if d.get("mismatch")
                         else "无法核对计数")
                lines.append(f"{d['dataset']}：{used}；{check}")
            self.mode_note.setText("正式结果：burst 数与速率是步骤 4 保存的；归属按步骤 4 的参数——"
                                   + "　".join(lines))
            self.mode_note.setObjectName("FieldHint")
        self.mode_note.style().unpolish(self.mode_note)
        self.mode_note.style().polish(self.mode_note)
        self._relink()

    def _relink(self):
        shown = self._shown()
        names = [d["dataset"] for d in shown]
        self.table.setColumnCount(1 + 2 * len(names))
        self.table.setHorizontalHeaderLabels(
            ["颗粒"] + [f"{n} burst 数" for n in names] + [f"{n} 速率（/s）" for n in names])
        self.link_note = ("" if self.linked() or len(self.datasets) < 2 else
                          "（只列底图数据集的颗粒：" + self.link_text + "）")
        self._fill_table()
        self._draw_map()
        if self.selected is not None:
            self._draw_detail()

    def _fill_table(self):
        shown = self._shown()
        rows = PV.table(shown)
        n = len(shown)
        self.table.setSortingEnabled(False)
        self.table.setRowCount(len(rows))
        for r, values in enumerate(rows):
            for c, value in enumerate(values):
                item = QTableWidgetItem()
                if value is None:
                    item.setData(Qt.DisplayRole, "—")
                elif c > n:
                    item.setData(Qt.DisplayRole, round(float(value), 4))
                else:
                    item.setData(Qt.DisplayRole, int(value))
                item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                self.table.setItem(r, c, item)
        self.table.setSortingEnabled(True)
        self.table.sortByColumn(0, Qt.AscendingOrder)
        self.table.resizeColumnsToContents()

    # ------------------------------------------------------------ selection
    def _table_selected(self):
        items = self.table.selectedItems()
        if items:
            self.select(int(self.table.item(items[0].row(), 0).data(Qt.DisplayRole)))

    def _clicked(self, event):
        if event.inaxes is None or event.xdata is None or not self.datasets:
            return
        data = self.datasets[self.map_box.currentIndex()]
        pid = PV.nearest(data, event.ydata, event.xdata,
                         limit_px=3 * data["radius_nm"] / data["pixel_nm"])
        if pid is None:
            return
        for r in range(self.table.rowCount()):
            if int(self.table.item(r, 0).data(Qt.DisplayRole)) == pid:
                self.table.selectRow(r)
                self.table.scrollToItem(self.table.item(r, 0))
                return

    def select(self, pid):
        self.selected = pid
        self._draw_map()
        self._draw_detail()

    # --------------------------------------------------------------- drawing
    def _draw_map(self):
        fig = self.map_figure
        fig.clear()
        if not self.datasets:
            fig.text(0.5, 0.5, "No step 4 results", ha="center", va="center")
            self.map_canvas.draw_idle()
            return
        data = self.datasets[self.map_box.currentIndex()]
        ax = fig.add_subplot()
        if data["density"] is not None:
            ax.imshow(np.log1p(data["density"]), cmap="magma")
        centres = data["centres"]
        if len(centres):
            ax.scatter(centres[:, 1], centres[:, 0], s=18, facecolors="none",
                       edgecolors="#22d3ee", linewidths=0.8)
        if self.selected is not None:
            one = PV.particle(data, self.selected)
            if one is not None:
                r, c = one["centre"]
                ax.scatter([c], [r], s=120, facecolors="none", edgecolors="white",
                           linewidths=1.8)
        ax.set_title(f"{data['dataset']}: {len(centres)} particles (click one)", fontsize=9)
        ax.tick_params(labelsize=7)
        if data["density"] is None:
            ax.invert_yaxis()
            ax.set_aspect("equal")
        fig.tight_layout()
        self.map_canvas.draw_idle()

    def _draw_detail(self):
        fig = self.detail_figure
        fig.clear()
        pid = self.selected
        axes = fig.subplots(2, 2)
        ones = [(d, PV.particle(d, pid)) for d in self._shown()]
        ones = [(d, one) for d, one in ones if one is not None]
        lines = [f"颗粒 {pid}" + (getattr(self, "link_note", "") or
                                  ("（" + self.link_text + "）" if len(self.datasets) > 1 else ""))]
        ax = axes[0, 0]
        data = self.datasets[self.map_box.currentIndex()]
        here = PV.particle(data, pid)
        if here is not None:
            r, c = here["centre"]
            half = max(6.0, 3 * data["radius_nm"] / data["pixel_nm"])
            if data["density"] is not None:
                ax.imshow(np.log1p(data["density"]), cmap="gray")
            b = here["bursts"]
            if len(b):
                shown = ax.scatter(b[:, 2] / data["pixel_nm"], b[:, 3] / data["pixel_nm"],
                                   c=b[:, 0] * data["exp_time"], cmap="viridis", s=14)
                bar = fig.colorbar(shown, ax=ax, fraction=0.046, pad=0.03)
                bar.set_label("Time (s)", fontsize=7)
                bar.ax.tick_params(labelsize=6)
            radius = data["radius_nm"] / data["pixel_nm"]
            ax.add_patch(__import__("matplotlib.patches", fromlist=["Circle"]).Circle(
                (c, r), radius, fill=False, color="#22d3ee", lw=1))
            ax.set_xlim(c - half, c + half)
            ax.set_ylim(r + half, r - half)
        ax.set_title(f"a  Bursts around particle {pid} ({data['dataset']})", fontsize=8, loc="left")
        ax = axes[0, 1]
        for n, (d, one) in enumerate(ones):
            ax.vlines(one["start_s"], n - 0.35, n + 0.35, color=COLOURS[n % len(COLOURS)], lw=0.8)
        ax.set_yticks(range(len(ones)))
        ax.set_yticklabels([d["dataset"] for d, _ in ones], fontsize=7)
        ax.set_xlabel("Time (s)", fontsize=8)
        ax.set_title("b  Burst starts", fontsize=8, loc="left")
        ax = axes[1, 0]
        for n, (d, one) in enumerate(ones):
            if len(one["tau_off"]):
                ax.hist(one["tau_off"], bins=20, histtype="step", lw=1.2,
                        color=COLOURS[n % len(COLOURS)], label=d["dataset"])
        ax.set_xlabel("Waiting time τ_off (s)", fontsize=8)
        ax.set_title("c  Waiting times", fontsize=8, loc="left")
        if any(len(one["tau_off"]) for _d, one in ones):
            ax.legend(fontsize=6)
        ax = axes[1, 1]
        points = []
        for d, one in ones:
            conc = self.info.get(d["dataset"], {}).get("concentration_nm")
            role = self.info.get(d["dataset"], {}).get("role", "sample")
            if one["rate"] is not None and conc is not None:
                points.append((float(conc), one["rate"], role, d["dataset"]))
        for conc, rate, role, name in sorted(points):
            ax.plot(conc, rate, "o" if role == "sample" else "s",
                    color="#2563eb" if role == "sample" else "#6b7280", ms=6)
            ax.annotate(name, (conc, rate), fontsize=6, xytext=(3, 3),
                        textcoords="offset points")
        samples = sorted((p for p in points if p[2] == "sample"))
        if len(samples) > 1:
            ax.plot([p[0] for p in samples], [p[1] for p in samples], "-", color="#2563eb",
                    lw=0.8)
        ax.set_xlabel("Concentration (nM)", fontsize=8)
        ax.set_ylabel("Burst rate (s$^{-1}$)", fontsize=8)
        ax.set_title("d  Rate vs concentration (square = control)", fontsize=8, loc="left")
        for a in axes.ravel():
            a.tick_params(labelsize=7)
        fig.tight_layout()
        self.detail_canvas.draw_idle()
        for d, one in ones:
            mean_on = f"{one['tau_on'].mean() * 1000:.0f} ms" if len(one["tau_on"]) else "—"
            mean_off = f"{one['tau_off'].mean():.2f} s" if len(one["tau_off"]) else "—"
            rate = "—" if one["rate"] is None else f"{one['rate']:.4f} /s"
            how = "步骤 4 保存的" if one["formal"] else "重新计算的"
            lines.append(f"{d['dataset']}：{one['n']} 个 burst（{how}），速率 {rate}，<τ_on> {mean_on}，"
                         f"<τ_off> {mean_off}" + ("（少于 3 个 burst，步骤 4 不列入每颗粒统计）"
                                                 if one["n"] < 3 else ""))
        self.summary.setText("\n".join(lines))

    # ---------------------------------------------------------------- export
    def _export(self):
        if self.selected is None:
            return
        folder = os.path.join(self.model.out_path() or ".", "safi_particles")
        path, _ = QFileDialog.getSaveFileName(
            self, "导出该颗粒的 burst", os.path.join(folder, f"particle_{self.selected}.csv"),
            "表格 (*.csv)")
        if not path:
            return
        try:
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            mode = ("步骤 4 正式结果" if self.mode_box.currentData() == PV.FORMAL else
                    f"参数探索（半径 {self.radius.text()} nm，重新计算的预览）")
            write_particle_csv(path, self.selected, self._shown(), mode, self.link_text)
        except OSError as exc:
            QMessageBox.critical(self, "导出失败", str(exc))


def write_particle_csv(path, pid, datasets, mode="步骤 4 正式结果", link=""):
    with open(path, "w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        # what the rows are (D-064): step 4's own or a recomputed preview
        writer.writerow([f"# {mode}；{link}"])
        writer.writerow(["particle", "dataset", "frame_start", "n_frames", "start_s",
                         "x_nm", "y_nm", "intensity"])
        for d in datasets:
            one = PV.particle(d, pid)
            if one is None:
                continue
            for b, start in zip(one["bursts"], one["start_s"]):
                writer.writerow([pid, d["dataset"], int(b[0]), int(b[1]), f"{start:.4f}",
                                 f"{b[2]:.1f}", f"{b[3]:.1f}", f"{b[4]:.1f}"])

"""Window assembly: pages, menus, theme switching and the run orchestration.

The pre-flight sequence before a run is the tkinter panel's, in its order --
step 3 sweep expansion, then validation, then save, then launch -- because the
order matters: the sweep can itself fail validation, and the settings file is
written before the run so a crash leaves the parameters recoverable.
"""
from __future__ import annotations

import math
import os
import sys
import time

from PySide6.QtCore import QSettings, Qt, QTimer
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QDialog, QDockWidget, QFileDialog, QMainWindow, QMessageBox,
    QWidget,
)

from . import drift_flow, model as M, particle_flow, regional_flow
from . import run_guard
from . import steps as ST
from . import theme, widgets
from .binding import name_fields
from .dialogs.dataset_editor import DatasetEditor
from .dialogs.figure_viewer import FigureViewer
from .dialogs.marker_picker import MarkerPicker
from .dialogs.particle_editor import ParticleEditor
from .dialogs.roi_editor import RotatedROIEditor
from .drift_flow import FlowError
from .panels.analysis import AnalysisPage
from .panels.data import DataPage
from .panels.detect import DetectPage
from .panels.drift import DriftPage
from .panels.filter_page import FilterPage
from .panels.particles import ParticlesPage
from .panels.regional import RegionalPage
from .panels.run import RunPage
from .runner import Runner
from .shell import Shell
from .workbench.experiment import ExperimentPage
from .workbench.results import ResultsPage
from .workbench.view import Workbench

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import safi_config  # noqa: E402
import safi_store  # noqa: E402
import safi_progress  # noqa: E402
import safi_projects  # noqa: E402
from safi_thunderstorm import matlab_import  # noqa: E402
from safi_version import DISPLAY_VERSION  # noqa: E402



def scfg_pixel(cfg):
    """The run's own pixel size (pixel_nm, or base / magnification)."""
    try:
        return safi_config.pixel_for("", dict(cfg, dataset_pixel_nm=""))
    except ValueError:
        return None


def _pixel_passes(script, configs):
    """M.pixel_passes for the record and the launch check; a step that cannot
    take two sizes keeps its configs (it is refused only when launched)."""
    try:
        return M.pixel_passes(script, configs)
    except ValueError:
        return configs


def _pass_differences(configs):
    """Comma-separated 1a/1c values run as several passes: what each pass
    set, for the run record (D-063)."""
    if len(configs) < 2:
        return []
    keys = sorted(k for k in configs[0]
                  if any(c.get(k) != configs[0].get(k) for c in configs[1:]))
    return [{k: c.get(k) for k in keys} for c in configs]


def _dataset_record(model):
    """The datasets taking part, as the run record lists them (D-063)."""
    out = []
    for row in model.dataset_rows:
        if not row.get("enabled", True):
            continue
        out.append({"name": row.get("name", ""), "path": row.get("path", ""),
                    "role": row.get("role", "sample"),
                    "concentration_nm": row.get("concentration_nm"),
                    "exposure_s_recorded": M.safi_projects.recorded_exposure(row),
                    "pixel_nm_recorded": row.get("pixel_nm")})
    return out



class ToolDock(QDockWidget):
    """A dialog docked in the main window (D-063). Closing the dock closes
    the dialog properly (its worker stops); the dialog finishing closes the
    dock."""

    def __init__(self, title, dialog, parent):
        super().__init__(title, parent)
        self.setObjectName("dock_" + title)
        self.setAttribute(Qt.WA_DeleteOnClose)
        self.setFeatures(QDockWidget.DockWidgetClosable | QDockWidget.DockWidgetMovable
                         | QDockWidget.DockWidgetFloatable)
        self.dialog = dialog
        self._released = False
        dialog.setWindowFlags(Qt.Widget)
        self.setWidget(dialog)
        # Esc would reject the dialog and take the dock with it: docked, a
        # stray Esc (leaving a field, say) should not close the preview
        dialog.installEventFilter(self)

    def eventFilter(self, watched, event):
        from PySide6.QtCore import QEvent
        if (watched is self.dialog and event.type() == QEvent.KeyPress
                and event.key() == Qt.Key_Escape):
            return True
        return super().eventFilter(watched, event)

    def release(self):
        """The dialog is done: close the dock (once)."""
        if not self._released:
            self._released = True
            self.close()

    def closeEvent(self, event):
        if not self._released and self.dialog is not None:
            self._released = True
            self.dialog.done(QDialog.Rejected)
        super().closeEvent(event)


class MainWindow(QMainWindow):
    #: where the workbench keeps its column widths (D-065); None: the
    #: operator's own QSettings("SAFI", "panel"). Tests give a file instead
    UI_SETTINGS = None

    def __init__(self, mode="light"):
        super().__init__()
        self.setWindowTitle(f"SAFI 分析面板   {DISPLAY_VERSION}")
        self.mode = mode
        self.model = M.Model()
        self.runner = Runner(self)
        self.recent_items = []
        #: what the run in progress was launched with (D-062): its signature,
        #: experiment root, config file and run markers
        self._run = None

        self.shell = Shell(version=f"{DISPLAY_VERSION}")
        self.setCentralWidget(self.shell)

        self.data = DataPage(self.model)
        self.detect = DetectPage(self.model)
        self.drift = DriftPage(self.model)
        self.filters = FilterPage(self.model)
        self.particles = ParticlesPage(self.model)
        self.analysis = AnalysisPage(self.model)
        self.regional = RegionalPage(self.model)
        self.run_page = RunPage(self.model)
        self.resolver = regional_flow.ContextLoader(self.model, self)
        self.figure_viewer = None

        self.page_index = {
            "data": self.shell.add_page(self.data, group="实验"),
            "detect": self.shell.add_page(self.detect, group="分析参数"),
            "drift": self.shell.add_page(self.drift),
            "filters": self.shell.add_page(self.filters),
            "particles": self.shell.add_page(self.particles),
            "analysis": self.shell.add_page(self.analysis),
            "regional": self.shell.add_page(self.regional),
            "run": self.shell.add_page(self.run_page, group="执行"),
        }
        # the image analysis workbench (D-065): a second view over the same
        # model and the same run console
        ui_settings = (self.UI_SETTINGS if self.UI_SETTINGS is not None
                       else QSettings("SAFI", "panel"))
        self.workbench = Workbench(self.model, settings=ui_settings,
                                   menu=self.shell.console.menu)
        self.shell.add_view(self.workbench)
        # the data import home page (D-066): the 实验 workspace
        self.experiment = ExperimentPage(self.model, settings=ui_settings,
                                         menu=self.shell.console.menu)
        self.shell.add_view(self.experiment)
        # the particle kinetics results page (D-067): the 结果 workspace
        self.results = ResultsPage(self.model, settings=ui_settings,
                                   menu=self.shell.console.menu)
        self.shell.add_view(self.results)
        self._rail_icons()
        # a field collect() cannot read is then named as the page shows it
        for page in (self.data, self.detect, self.drift, self.filters,
                     self.particles, self.analysis, self.regional,
                     self.run_page):
            name_fields(page, self.model.vars)

        self._build_menu()
        self._connect()
        self._load_startup_settings()
        self._report_unfinished_runs()
        self._fit_screen()
        # the three workspaces are done: start in 实验, the data import home
        # page (operator's call 2026-12-19); the classic pages stay on the rail
        self.open_experiment()

    # ----------------------------------------------------------------- layout
    def _fit_screen(self):
        screen = QApplication.primaryScreen().availableGeometry()
        width = min(1440, screen.width() - 80)
        height = min(940, screen.height() - 80)
        self.resize(width, height)
        self.setMinimumSize(min(width, 1120), min(height, 680))
        self.move(screen.x() + (screen.width() - width) // 2,
                  screen.y() + max(0, (screen.height() - height) // 2 - 20))

    # ------------------------------------------------------------------ menus
    def _build_menu(self):
        """Everything the old bottom bar crammed into eight equal buttons."""
        menu = self.shell.console.menu

        def action(text, slot, shortcut=""):
            item = QAction(text, self)
            item.triggered.connect(slot)
            if shortcut:
                item.setShortcut(QKeySequence(shortcut))
                self.addAction(item)
            menu.addAction(item)
            return item

        # previews inside the window, beside the page (D-063, review 4.1 / 5.2)
        self.dock_previews = str(QSettings("SAFI", "panel").value(
            "dock_previews", "true")).lower() in ("true", "1")
        self._docks = {}
        docking = QAction("检测预览停靠在主窗口", self)
        docking.setCheckable(True)
        docking.setChecked(self.dock_previews)
        docking.toggled.connect(self._set_docking)
        menu.addAction(docking)
        menu.addSeparator()
        # basic / expert (D-063, review 5.1): one set of parameters, two views
        from .widgets import checkbox
        self.basic_check = checkbox("基础模式")
        self.basic_check.setToolTip(
            "隐藏标准分析用不到的高级设置（拟合内部参数、MATLAB 兼容项、相机常数、多行筛选、"
            "计算资源）。只隐藏仍是默认值的；改过的照常显示。两种模式共用同一组参数，切换不改任何值")
        self.basic_check.setChecked(str(QSettings("SAFI", "panel").value(
            "ui_mode", "expert")) == "basic")
        self.basic_check.toggled.connect(self._set_ui_mode)
        self.shell.rail.foot.addWidget(self.basic_check)
        self.workbench.set_quick(self.basic_check.isChecked())
        self.experiment.set_quick(self.basic_check.isChecked())
        self.results.set_quick(self.basic_check.isChecked())
        action("快捷键…", lambda: QMessageBox.information(
            self, "快捷键", __import__("safi_qt.shortcuts", fromlist=["help_text"]).help_text()))
        action("保存参数", self.save_settings, "Ctrl+S")
        action("另存为…", self.save_settings_as, "Ctrl+Shift+S")
        action("载入…", self.load_settings, "Ctrl+O")
        menu.addSeparator()
        action("恢复默认参数", self.reset_settings)
        menu.addSeparator()
        action("打开输出目录", self.open_output)
        action("导出多组预览视频…", lambda: self.export_preview_videos())
        action("查看 MAT…", self.open_mat)
        menu.addSeparator()
        action("清空日志", self.shell.console.clear)
        self.theme_action = action(
            "切换深色模式" if self.mode == "light" else "切换浅色模式",
            self.toggle_theme, "Ctrl+Shift+D")
        menu.addSeparator()
        action("快速上手…", self.show_guide, "F1")
        action("说明（步骤编号）", self.show_help)

    # --------------------------------------------------------------- wiring
    def _connect(self):
        console = self.shell.console
        console.run_requested.connect(self.run_selected)
        console.stop_requested.connect(self.runner.stop)

        self.run_page.run_single.connect(lambda script: self.run([script]))
        self.run_page.qc_requested.connect(self.quality_summary)

        self.data.scan_requested.connect(self.scan_experiment)
        self.data.browse_src.connect(lambda: self._browse("src"))
        self.data.browse_out.connect(lambda: self._browse("out"))
        self.data.toggle_requested.connect(self.set_dataset_enabled)
        self.data.toggle_all_requested.connect(self.set_all_datasets_enabled)
        self.data.remove_requested.connect(self.remove_dataset)
        self.data.reference_requested.connect(self.set_reference)
        self.data.recent_selected.connect(self.load_recent)
        self.data.edit_requested.connect(self.edit_dataset)
        self.data.matlab_import_requested.connect(
            self.import_matlab_product)
        self.data.fluorophore_selected.connect(self.select_fluorophore)
        self.data.pixel_follow_requested.connect(self.follow_movie_pixel)
        self.data.pixel_adopt_requested.connect(self.adopt_movie_pixel)
        self.data.global_mask_requested.connect(self.choose_global_mask)
        self.data.global_mask_cleared.connect(self.clear_global_mask)
        self.data.mask_tone_requested.connect(self.edit_mask_tone)

        self.drift.pick_markers.connect(self.pick_markers)
        self.drift.clear_markers.connect(self.clear_markers)
        self.drift.pick_rois.connect(lambda: self.pick_xcorr_rois())
        self.drift.clear_rois.connect(self.clear_xcorr_rois)
        self.drift.pick_objects.connect(self.pick_objects)
        self.drift.clear_objects.connect(self.clear_objects)

        self.filters.pick_rois.connect(self.edit_analysis_rois)
        self.filters.clear_rois.connect(self.clear_analysis_rois)
        self.filters.save_rois.connect(self.save_analysis_rois)
        self.filters.load_rois.connect(self.load_analysis_rois)
        self.filters.map_rois.connect(self.map_analysis_rois)
        self.analysis.explore_particles.connect(self.explore_particles)
        self.detect.preview_engine.connect(self.preview_detection)
        # 「预览筛选结果…」 opens the workbench (D-065); the old window stays
        # one click away there (「1c 原图（图 1 九宫格 / 图 2）…」)
        self.filters.preview_requested.connect(self.open_workbench)
        wb = self.workbench
        self.shell.rail.workbench_requested.connect(self.open_workbench)
        self.shell.views.currentChanged.connect(self._view_changed)
        wb.workspace_requested.connect(self._workspace)
        ex = self.experiment
        self.shell.rail.experiment_requested.connect(self.open_experiment)
        ex.workspace_requested.connect(self._workspace)
        ex.mode_changed.connect(self.basic_check.setChecked)
        ex.open_requested.connect(self.open_experiment_folder)
        ex.recent_chosen.connect(self.load_recent)
        ex.rescan_requested.connect(self.scan_experiment)
        ex.guide_requested.connect(self.show_guide)
        ex.all_enabled.connect(self.set_all_datasets_enabled)
        ex.dataset_enabled.connect(lambda index, on: self.set_dataset_enabled(on, index))
        ex.datasets_enabled.connect(lambda indexes, on: self.set_dataset_enabled(on, list(indexes)))
        ex.videos_requested.connect(lambda names: self.export_preview_videos(names or None))
        ex.reference_requested.connect(
            lambda index: self.set_reference_name(self.model.dataset_rows[index].get("name", "")))
        ex.edit_requested.connect(self.edit_dataset)
        ex.global_mask_requested.connect(self.choose_global_mask)
        ex.adopt_pixel_requested.connect(self.adopt_movie_pixel)
        ex.disable_requested.connect(self.disable_datasets)
        ex.classic_requested.connect(lambda: self.shell.go(self.page_index["data"]))
        ex.next_requested.connect(self.open_workbench)
        rs = self.results
        self.shell.rail.results_requested.connect(self.open_results)
        rs.workspace_requested.connect(self._workspace)
        rs.mode_changed.connect(self.basic_check.setChecked)
        rs.qc_requested.connect(self.quality_summary)
        rs.runs_requested.connect(lambda: self.shell.go(self.page_index["run"]))
        rs.page_requested.connect(lambda key: self.shell.go(self.page_index[key]))
        rs.figures_requested.connect(self.show_figures)
        rs.show_in_image.connect(self.show_in_image)
        rs.output_requested.connect(self.open_output)
        rs.classic_browser_requested.connect(self.particle_window)
        wb.page_requested.connect(lambda key: self.shell.go(self.page_index[key]))
        wb.mode_changed.connect(self.basic_check.setChecked)
        wb.qc_requested.connect(self.quality_summary)
        wb.events_requested.connect(self.inspect_events)
        wb.compare_requested.connect(self.compare_parameters)
        wb.classic_preview_requested.connect(lambda: self.preview_filter(standalone=True))
        wb.edit_rois_requested.connect(self.edit_analysis_rois)
        wb.applied.connect(self._workbench_applied)
        from PySide6.QtGui import QShortcut
        QShortcut(QKeySequence("Ctrl+0"), self).activated.connect(self.open_workbench)
        self.filters.compare_requested.connect(self.compare_parameters)
        self.filters.inspect_requested.connect(self.inspect_events)
        self.filters.mask_tone_requested.connect(self.edit_mask_tone)

        self.particles.edit_master.connect(self.edit_particle_master)
        self.particles.pick_master.connect(self.pick_particle_master)
        self.particles.reference_changed.connect(self.set_reference_name)

        self.regional.edit_reference.connect(self.edit_regional_reference)
        self.regional.map_all.connect(self.map_regional_rois)
        self.regional.adjust.connect(self.adjust_regional_rois)
        self.regional.move_up.connect(
            lambda roi_id: self.move_regional_roi(roi_id, -1))
        self.regional.move_down.connect(
            lambda roi_id: self.move_regional_roi(roi_id, 1))
        self.regional.accept_all.connect(self.accept_all_regional_auto)
        self.regional.generate.connect(
            lambda: self.run(["step6_regional_recon.py"]))

        runner = self.runner
        runner.logged.connect(console.append)
        runner.figures_ready.connect(self.show_figures)
        runner.step_started.connect(self._on_step_started)
        runner.step_finished.connect(self._on_step_finished)
        runner.progressed.connect(self._on_progress)
        runner.finished.connect(self._on_finished)
        runner.elapsed_tick.connect(
            lambda elapsed, eta: (console.set_metric("elapsed", elapsed),
                                  console.set_metric("eta", eta)))

        for key in ("dataset_structure", "control_state"):
            self.model.vars[key].changed.connect(
                lambda _value: self.refresh_datasets())

        # the run page's states follow edits, a moment after typing stops
        self._status_timer = QTimer(self)
        self._status_timer.setSingleShot(True)
        self._status_timer.setInterval(600)
        self._status_timer.timeout.connect(self.refresh_step_status)
        self._status_timer.timeout.connect(self.refresh_run_scope)
        self._status_timer.timeout.connect(self._check_docks)
        for var in self.model.vars.values():
            var.changed.connect(lambda _value: self._status_timer.start())

    # ------------------------------------------------------------- settings
    def _load_startup_settings(self):
        try:
            self.model.load(M.SETTINGS)
        except FileNotFoundError:
            pass
        except Exception as exc:
            self.shell.console.append(f"载入参数失败: {exc}")
        # Keep saved geometry available, but never restrict a fresh session.
        self.model.set("mask_whole_im", "1")
        self.model.set("analysis_roi_index", "0")
        self.refresh_datasets()
        self.refresh_all()
        self.refresh_regional()
        self.refresh_step_status()

    def refresh_step_status(self, keep=()):
        """Each step's state against the current parameters (D-062). Since
        D-064 (second review Bug 05) the chip always says that; where a run
        stands is on the line below it, so a step run at k = 4 with the panel
        since moved to 6 reads 「参数已变化」 over 「上次：✓ 完成 · 10 秒」.
        ``keep`` is accepted for old callers and ignored."""
        states = self.model.step_states()
        for script, (text, tone, tip) in states.items():
            self.run_page.set_status(script, text, tone, tip)
        run = self._run or {}
        if (self.runner.busy and run and not run.get("edit_noted")
                and not any(t == "参数有误" for t, _o, _p in states.values())
                and self.model.run_signature() != run.get("signature")):
            run["edit_noted"] = True
            self.log("面板参数已改动：正在运行的步骤仍按启动时的参数计算和记录，"
                     "改动从下一次运行起生效")

    def refresh_run_scope(self):
        """The bar beside 运行 says what a run would analyse (review p.5);
        left alone while a run goes on (the run logged its own at launch)."""
        if self.runner.busy:
            return
        self.shell.console.set_scope(*self.model.run_scope())

    def refresh_all(self):
        for page in (self.data, self.detect, self.filters, self.analysis):
            page.refresh()
        self.run_page.refresh_resources()
        self.apply_ui_mode()

    # ------------------------------------------------- basic / expert (D-063)
    def _mode_pages(self):
        return (self.data, self.detect, self.drift, self.filters, self.run_page)

    def apply_ui_mode(self):
        """Hide the expert items left at their defaults (basic), or show all."""
        if not hasattr(self, "basic_check"):
            return
        from . import modes
        mode = modes.BASIC if self.basic_check.isChecked() else modes.EXPERT
        for page in self._mode_pages():
            modes.apply(page, self.model, mode)

    def _set_ui_mode(self, basic):
        QSettings("SAFI", "panel").setValue("ui_mode", "basic" if basic else "expert")
        self.apply_ui_mode()
        self.workbench.set_quick(basic)
        self.experiment.set_quick(basic)
        self.results.set_quick(basic)
        self.log("切换到" + ("基础模式：隐藏默认值的高级设置（值照常生效）" if basic
                            else "专家模式：显示全部设置"))

    def refresh_datasets(self, preserve_aliases=False):
        """Redraw everything that follows from the dataset table.

        ``preserve_aliases`` must be set after parameter inheritance. The
        resolver adopts an upstream product's ``signal``/``control``/
        ``reference_dataset`` and protects them with the same flag; re-deriving
        them from the table here would silently undo exactly what was just
        inherited, and the run would then read that product with the wrong
        group assignment.
        """
        self.model.sync_dataset_config(preserve_aliases=preserve_aliases)
        rows = self.model.dataset_rows
        names = [r.get("name", "") for r in rows if r.get("enabled", True)]
        self.data.set_rows(rows, [self.model.mask_status(r) for r in rows],
                           self.model.dataset_pixels(every=True))
        self.data.set_fluorophores(
            sorted({r.get("fluorophore", "") for r in rows if r.get("fluorophore")}),
            self.model.get("active_fluorophore"))
        self.data.set_mode_note(*self._mode_note())
        self.drift.set_marker_datasets(names)
        self.filters.set_mask_datasets(names)
        self.particles.set_datasets(names, self.model.get("reference_dataset"))
        self._refresh_recents()
        self.data.refresh()             # the pixel note compares these rows
        self.refresh_run_scope()
        self.experiment.refresh()

    def _mode_note(self):
        structure = self.model.get("dataset_structure")
        control = self.model.get("control_state")
        if control == "without_control":
            return "无对照：只报告绝对动力学；单浓度不做 Langmuir 拟合", "warn"
        if structure == "single":
            return "单浓度有对照：可做配对质控，但不能拟合 Langmuir", "warn"
        return "多浓度同视野且有对照：完整流程可用", "ok"

    def save_settings(self):
        try:
            path = self.model.save()
        except Exception as exc:
            QMessageBox.critical(self, "保存失败", str(exc))
            return
        self.refresh_step_status()
        self.shell.console.set_status("参数已保存", "ok")
        self.shell.console.append(f"参数已保存到 {path}")

    def save_settings_as(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "参数另存为", os.path.join(os.path.dirname(M.SETTINGS),
                                          "safi_params.json"),
            "参数文件 (*.json);;所有文件 (*.*)")
        if not path:
            return
        try:
            self.model.save(path)
        except Exception as exc:
            QMessageBox.critical(self, "保存失败", str(exc))
            return
        self.shell.console.append(f"参数已保存到 {path}")

    def load_settings(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "载入参数", os.path.dirname(M.SETTINGS),
            "参数文件 (*.json);;所有文件 (*.*)")
        if not path:
            return
        self._load_from(path)

    def _refresh_recents(self):
        self.recent_items = safi_projects.load_recent(M.RECENTS)
        self.data.set_recents([
            f"{item.get('src', '')}   ["
            f"{item.get('dataset_structure', 'multi')}, "
            f"{item.get('control_state', 'with_control')}]"
            for item in self.recent_items])
        if hasattr(self, "experiment"):
            self.experiment.set_recents(self.recent_items)

    def load_recent(self, index):
        """A recent entry is a whole saved document, applied like a load."""
        if not 0 <= index < len(self.recent_items):
            return
        item = self.recent_items[index]
        self.model.apply(item)
        self.refresh_datasets()
        self.refresh_all()
        self.shell.console.append(
            f"已恢复最近实验：{item.get('src', '')}")

    def _load_from(self, path):
        console = self.shell.console
        try:
            changed = self.model.load(path)
        except Exception as exc:
            console.append(f"载入失败: {exc}")
            console.set_status("载入失败", "err")
            return
        self.refresh_datasets()
        self.refresh_all()
        self.refresh_regional()
        self.refresh_step_status()
        console.append(f"已载入 {path}")
        if changed:
            shown = ", ".join(f"{k}={v}" for k, v in list(changed.items())[:6])
            more = f" 等 {len(changed)} 项" if len(changed) > 6 else ""
            console.append(f"   {len(changed)} 项发生变化: {shown}{more}")
            console.set_status(f"已载入（{len(changed)} 项变化）", "ok")
        else:
            # say so explicitly -- silence here is what read as a dead button
            console.append("   与当前参数完全相同，没有变化")
            console.set_status("已载入（无变化）", "warn")

    def reset_settings(self):
        if QMessageBox.question(
                self, "恢复默认", "把所有参数恢复为默认值？数据集列表也会重置。"
        ) != QMessageBox.Yes:
            return
        self.model.reset()
        self.refresh_datasets()
        self.refresh_all()
        self.shell.console.set_status("已恢复默认", "ok")

    # ------------------------------------------------------------- datasets
    def _browse(self, key):
        # nothing open yet (a colleague's first start): their own folder, not
        # the program's (D-074)
        start = self.model.get(key) or self.model.get("src") or os.path.expanduser("~")
        path = QFileDialog.getExistingDirectory(self, "选择目录", start)
        if path:
            self.model.set(key, path)
            if key == "out":
                self.model.note_output_edit()

    def scan_experiment(self):
        root = self.model.get("src").strip()
        if not os.path.isdir(root):
            QMessageBox.warning(self, "目录不存在", root or "实验根目录是空的")
            return
        rows = safi_projects.scan_datasets(root)
        if not rows:
            QMessageBox.information(self, "没有找到数据集",
                                    f"{root} 下没有可识别的影片目录")
            return
        # a mask chosen by hand survives a rescan of the same folder, and so
        # does a pixel size set for one dataset (D-068)
        chosen = {r.get("path"): r.get("mask") for r in self.model.dataset_rows
                  if r.get("mask")}
        pixels = {r.get("path"): r.get("pixel_manual") for r in self.model.dataset_rows
                  if r.get("pixel_manual")}
        for row in rows:
            row["mask"] = chosen.get(row["path"], "")
            if row["path"] in pixels:
                row["pixel_manual"] = pixels[row["path"]]
        self.model.dataset_rows = rows
        self.model.reference_confirmed = False
        # a mask belongs to one field of view: one chosen for another experiment
        # would put these events over the wrong rods
        dropped = self.model.keep_global_mask(root)
        self.refresh_datasets()
        self.shell.console.append(f"扫描到 {len(rows)} 个数据集")
        for row in rows:
            resaved = safi_projects.resaved_wavelength(row.get("path", ""))
            if resaved:
                self.shell.console.append(
                    f"  {row['name']}：名字里的 {resaved[0]} 按激光 {resaved[1]} nm 处理"
                    "（重拍时采集软件把重名加了 1）；不对的话双击这一行改")
        if dropped:
            self.shell.console.append(f"全局 mask 已清除：{dropped} 不在扫描的实验目录里；"
                                      "要用的话请重新「一键选择 mask」")
        # the output had stayed on 10-14 through scans of 10-24 and 10-28
        if self.model.follow_root(root):
            self.shell.console.append(f"输出目录：{root}（跟随扫描的实验目录；"
                                      "手动改过输出目录时扫描不再改它）")
        else:
            self.shell.console.append(f"输出目录保持手动设置：{self.model.get('out')}")
        self._follow_movie_pixel(report=True)
        statuses = {row["name"]: self.model.mask_status(row) for row in rows}
        missing = [name for name, (_t, tone, _tip) in statuses.items() if tone == "err"]
        doubtful = [name for name, (_t, tone, _tip) in statuses.items() if tone == "warn"]
        common = self.model.get("global_mask").strip()
        if common:
            self.shell.console.append(f"光学参考图（mask）：全部用全局 mask {common}")
        else:
            # the experiment folder's optical images, given to the movies under
            # it by size and zoom (D-070)
            given = {}
            for row in rows:
                path, how = safi_store.reference_image(row["name"], self.model._mask_probe(row))
                if how == "parent":
                    given.setdefault(os.path.basename(path), []).append(row["name"])
            for image, names in given.items():
                self.shell.console.append(f"光学参考图（mask）：实验目录的 {image} → {'、'.join(names)}")
            own = len(rows) - len(missing) - sum(len(n) for n in given.values())
            if own > 0:
                self.shell.console.append(f"光学参考图（mask）：{own} 个数据集用自己文件夹里的或手动选的")
        if doubtful:
            self.shell.console.append(
                f"⚠ 需核对：{'、'.join(doubtful)}——实验目录里有几张同样尺寸与像元的光学图，按名字选了一张；"
                "运行 1c 前会列出来请你核对，也可在数据页双击另选")
        if missing:
            self.shell.console.append(
                f"⚠ 缺少或有问题：{'、'.join(missing)}——运行 1c 时会提示，可选择不用 mask；要用的话请放入 "
                "mask.tif 后重新扫描、双击该行手动选择，或「一键选择 mask」给全部数据集选一张")

    def choose_global_mask(self):
        """One optical reference image for every dataset's Fig.2 (D-044)."""
        import safi_store
        current = self.model.get("global_mask").strip()
        root = self.model.get("src").strip()
        # the experiment's own mask.tif, where the operator keeps it, preselected
        start = current or next(
            (path for path in (os.path.join(root, name) for name in safi_store.MASK_NAMES)
             if root and os.path.isfile(path)), root)
        path, _ = QFileDialog.getOpenFileName(
            self, "一键选择 mask（所有数据集的图 2 都叠在它上面）", start or "",
            "图像 (*.tif *.tiff *.png);;所有文件 (*.*)")
        if not path:
            return
        path = os.path.normpath(path)
        problems = self.model.global_mask_problems(path)
        if problems:
            QMessageBox.warning(self, "这张 mask 不能用",
                                "\n".join(problems) + "\n\n全局 mask 没有改。")
            return
        self.model.set("global_mask", path)
        self.refresh_datasets()
        live = sum(1 for row in self.model.dataset_rows if row.get("enabled", True))
        self.shell.console.append(f"全局 mask：{path}——{live} 个参与运行的数据集的图 2 "
                                  "都叠在它上面（优先于各自选的和影片文件夹里的 mask）")

    def clear_global_mask(self):
        if not self.model.get("global_mask").strip():
            return
        self.model.set("global_mask", "")
        self.refresh_datasets()
        self.shell.console.append("已清除全局 mask：各数据集回到自己选的或影片文件夹里的 mask")

    def edit_mask_tone(self):
        """Fig.2's mask brightness and contrast, set with the mask on screen
        (D-046). Display settings only: the mask file is never changed."""
        from .dialogs.mask_tone import MaskToneDialog
        tone = []
        for key in ("fig2_mask_brightness", "fig2_mask_contrast"):
            try:
                value = float(self.model.get(key))
            except ValueError:
                value = float("nan")
            tone.append(value if math.isfinite(value) and value > 0 else 1.0)
        dialog = MaskToneDialog(self.model.mask_choices(), *tone, parent=self,
                                out_dir=self.model.get("out").strip(),
                                movie_dirs=self.model.movie_folders())
        dialog.exec()
        for path in dialog.exported:            # saved even if then cancelled
            self.shell.console.append(f"导出调整后的 mask：{path}")
        if dialog.values is None:
            return
        brightness, contrast = dialog.values
        self.model.set("fig2_mask_brightness", M.fmt(brightness))
        self.model.set("fig2_mask_contrast", M.fmt(contrast))
        self.shell.console.append(
            f"图 2 底图：亮度 {brightness:g}，对比度 {contrast:g}（只改显示，mask 文件不变）；"
            "1c 出图与 1c 预览按它画，已有的图要重跑 1c 才会变")

    def set_dataset_enabled(self, enabled, index=None):
        """The selected rows of the data page's table (several with Ctrl /
        Shift), or row ``index`` / the rows in list ``index`` (the home
        page's cards)."""
        if index is None:
            indexes = self.data.selected_indexes()
        elif isinstance(index, (list, tuple)):
            indexes = list(index)
        else:
            indexes = [index]
        indexes = [i for i in indexes if 0 <= i < len(self.model.dataset_rows)]
        if not indexes:
            return
        for i in indexes:
            self.model.dataset_rows[i]["enabled"] = bool(enabled)
        self.refresh_datasets()
        self._follow_movie_pixel()
        self.refresh_step_status()

    def set_all_datasets_enabled(self, enabled):
        """Flip every row at once, then let the table re-derive the groups.

        Disabling everything is allowed here rather than blocked: validate()
        already refuses an empty dataset list before a run, so the panel does
        not need a second opinion, and refusing the click would make "全部停用
        then enable the one I want" impossible.
        """
        for row in self.model.dataset_rows:
            row["enabled"] = bool(enabled)
        self.refresh_datasets()
        self._follow_movie_pixel()
        self.refresh_step_status()

    def remove_dataset(self):
        indexes = self.data.selected_indexes()
        if not indexes:
            return
        names = [self.model.dataset_rows[i].get("name", "") for i in indexes]
        if QMessageBox.question(self, "删除数据集",
                                f"把 {'、'.join(names)} 从列表中移除？") != QMessageBox.Yes:
            return
        for index in reversed(indexes):
            del self.model.dataset_rows[index]
        self.refresh_datasets()
        self._follow_movie_pixel()

    def set_reference(self):
        index = self.data.selected_index()
        if index < 0:
            return
        self.set_reference_name(self.model.dataset_rows[index].get("name", ""))

    def set_reference_name(self, chosen):
        """The registration reference, from the data page's 「设为配准参考」 or
        the 颗粒与配准 page's picker. It is the table's 参考 flag: setting only
        reference_dataset was undone by the next collect() (D-049)."""
        if not chosen:
            return
        for row in self.model.dataset_rows:
            row["reference"] = bool(row.get("enabled", True)
                                    and row.get("name") == chosen)
        self.model.reference_confirmed = True
        self.refresh_datasets()

    # ------------------------------------------------------------------- run
    def run_selected(self):
        self.run(self.run_page.selected_scripts())

    def run(self, scripts):
        console = self.shell.console
        if not scripts:
            QMessageBox.information(self, "没有选中步骤", "先勾选要运行的步骤。")
            return
        if self.runner.busy:
            QMessageBox.information(self, "正在运行", "先等当前步骤结束或点中断。")
            return
        blocked = [(s, self.model.step_unavailable(s)) for s in scripts
                   if self.model.step_unavailable(s)]
        if blocked:
            QMessageBox.critical(self, "所选步骤不能运行", "\n".join(
                f"{ST.BY_SCRIPT[s].order} {ST.BY_SCRIPT[s].name}：{why}"
                for s, why in blocked))
            return

        try:
            cfg = self.model.collect()
        except ValueError as exc:
            QMessageBox.critical(self, "参数有问题，未启动", str(exc))
            return
        if not self._confirm_pixel():
            return

        # Products are no longer fingerprinted, so there is no upstream to
        # resolve or inherit from: a consumer step reads whatever product
        # carries the matching name and fails on its own if it is absent.
        if not self._ensure_xcorr_rois(scripts):
            return
        cfg = self.model.collect()

        if "step6_regional_recon.py" in scripts:
            if not self._prepare_regional_run(scripts):
                return
            cfg = self.model.collect()

        # validate knows what is being launched, so the dataset-composition
        # rules (one fluorophore, sample/control counts, concentrations, the
        # registration reference) are enforced only for the steps that read
        # them. A stage 1 or 2 run processes one movie at a time. See D-026.
        problems = self.model.validate(cfg, scripts)
        if problems:
            QMessageBox.critical(self, "参数有问题，未启动", "\n".join(problems))
            return

        try:
            step3_configs = (self.model.step3_configs(scripts)
                             if ST.STEP3_SCRIPTS.intersection(scripts)
                             else [cfg])
        except ValueError as exc:
            QMessageBox.critical(self, "参数有问题，未启动", str(exc))
            return
        cfg = step3_configs[-1]
        # each analysis ROI is its own pass; samples with different ROI counts
        # cannot be paired up pass by pass, so that stops here, before launch
        try:
            for script in scripts:
                M.roi_passes(script, step3_configs
                             if script in ST.STEP3_SCRIPTS else [cfg])
        except ValueError as exc:
            QMessageBox.critical(self, "分析 ROI 有问题，未启动", str(exc))
            return
        # and each pixel size (D-068): a step that puts the movies on one
        # grid cannot take two sizes
        try:
            for script in scripts:
                M.pixel_passes(script, step3_configs
                               if script in ST.STEP3_SCRIPTS else [cfg])
        except ValueError as exc:
            QMessageBox.critical(self, "像元不同，未启动", str(exc))
            return
        # which mask each dataset's Fig.2 goes over, checked by the operator
        # before 1c (D-070); then the ones without any (D-039)
        if not self._confirm_masks(cfg, scripts):
            return
        # 2c without an optical reference image: asked, not refused (D-039)
        no_mask = self.model.datasets_without_mask(cfg, scripts)
        if no_mask and not self._confirm_no_mask(no_mask):
            return
        for config in (*step3_configs, cfg):
            config["no_mask_datasets"] = no_mask

        # what each step reads should be what these parameters made (D-062)
        passes = {script: _pixel_passes(script, step3_configs if script in ST.STEP3_SCRIPTS
                                        else [cfg])
                  for script in ST.SCRIPTS}
        issues = self.model.upstream_issues(scripts, passes)
        if issues and not self._confirm_upstream(issues):
            return
        # another SAFI window writing into the same folders (review 2.4)
        folders = run_guard.marker_dirs(self.model.out_path(),
                                        self.model.get("src"))
        running, unfinished = run_guard.scan(folders)
        if unfinished:
            self._clear_unfinished(unfinished)
        if running and not self._confirm_concurrent(running):
            return

        self.model.save()
        run_id = M.new_run_id()
        config_path = M.run_config_path(run_id)
        M.write_run_config(cfg, config_path)

        rows = [dict(row) for row in self.model.dataset_rows]
        estimates = {script: safi_progress.estimate(
            M.TIMING_HISTORY, script, cfg, rows) for script in scripts}
        labels = [ST.BY_SCRIPT[s].order for s in scripts]
        self._run = {
            "id": run_id, "scripts": list(scripts), "config": config_path,
            # frozen here: the panel may be edited while the run goes on
            "signature": self.model.run_signature(),
            "root": self.model._status_root(),
            "inputs": {s: [self.model.step_inputs(s, c) for c in passes[s]]
                       for s in scripts},
            "markers": run_guard.claim(run_id, folders, scripts=list(scripts),
                                       labels=labels),
            # for the record left in the output folder (D-063)
            "started": time.strftime("%Y-%m-%d %H:%M:%S"),
            "src": self.model.get("src"), "out": self.model.out_path(),
            "parameters": cfg, "steps_done": [],
            "step3_passes": _pass_differences(step3_configs),
            "scope": self.model.run_scope()[0],
            "datasets": _dataset_record(self.model),
        }
        watch = self.model.movie_folders(enabled_only=True)

        console.clear()
        console.show_log()
        console.set_running(True)
        console.set_status("运行中", "warn")
        console.append(self.model.run_scope()[0].replace("范围：", "分析范围（1c 起）："))
        sizes = M.pixel_groups(cfg)
        if len(sizes) > 1:
            console.append(f"像元按数据集（{M.pixel_text(sizes, cfg)}）：逐影片的步骤按像元分 "
                           f"{len(sizes)} 遍跑，每遍用这组自己的像元")
        for script in scripts:
            self.run_page.set_last_run(script, "waiting")
        self.runner.start(scripts, self.model.out_path(),
                          self.model.flag("show_figs"), cfg, rows, estimates,
                          step3_configs, config_path, watch)

    def _confirm_upstream(self, issues):
        """Whether to run although a step it reads is not what the current
        parameters made (D-062). Asked, not refused: reading an older
        result on purpose stays possible (D-013)."""
        ask = QMessageBox(self)
        ask.setIcon(QMessageBox.Warning)
        ask.setWindowTitle("要读的上游结果不是当前参数的")
        ask.setText("\n\n".join(issues))
        ask.setInformativeText(
            "下游步骤按文件名读上游产物，不核对参数。要得到当前参数的结果，请把上游步骤一起勾上运行；"
            "确定要用现有结果，就选「仍然运行」。")
        go = ask.addButton("仍然运行", QMessageBox.DestructiveRole)
        ask.setDefaultButton(ask.addButton("取消", QMessageBox.RejectRole))
        ask.exec()
        return ask.clickedButton() is go

    def _confirm_concurrent(self, running):
        """Whether to start while another window runs into these folders."""
        ask = QMessageBox(self)
        ask.setIcon(QMessageBox.Warning)
        ask.setWindowTitle("另一个 SAFI 正在写这个目录")
        ask.setText("这个实验目录或输出目录里有正在进行的运行：\n"
                    + "\n".join("　" + run_guard.describe(r) for r in running))
        ask.setInformativeText(
            "两边同时写同名产物会互相覆盖，结果和状态记录都会对不上。建议等它结束，"
            "或换一个输出目录。")
        go = ask.addButton("仍然运行", QMessageBox.DestructiveRole)
        ask.setDefaultButton(ask.addButton("取消", QMessageBox.RejectRole))
        ask.exec()
        return ask.clickedButton() is go

    def _write_run_record(self, run, status):
        """Leave the run's record in its output folder (D-063)."""
        if not run or not run.get("out"):
            return
        try:
            path = M.write_run_manifest(M.build_run_manifest(run, status))
        except (OSError, TypeError, ValueError) as exc:
            self.log(f"运行记录未能写入输出目录: {exc}")
            return
        self.log(f"运行记录：{path}")

    def _end_run(self):
        """Release what the run held: its markers and its config file."""
        run, self._run = self._run, None
        if not run:
            return
        run_guard.release(run.get("markers") or [])
        M.remove_run_config(run.get("config"))

    def _report_unfinished_runs(self):
        """Runs whose window went away mid-run left their markers (D-062):
        say what was cut short, then clear the markers."""
        folders = run_guard.marker_dirs(self.model.out_path(),
                                        self.model.get("src"))
        _running, unfinished = run_guard.scan(folders)
        self._clear_unfinished(unfinished)
        # configs of runs whose window is gone
        try:
            names = os.listdir(M.RUNS_DIR)
        except OSError:
            names = []
        for name in names:
            parts = name.split("_")
            if (name.endswith(".json") and len(parts) >= 4
                    and parts[2].isdigit() and int(parts[2]) != os.getpid()
                    and not run_guard.process_alive(int(parts[2]))):
                M.remove_run_config(os.path.join(M.RUNS_DIR, name))

    def _clear_unfinished(self, unfinished):
        """Report runs that ended without removing their markers, then remove
        them. This window's own (it is idle when asked) are only removed."""
        reported = False
        for record in unfinished:
            if not run_guard.is_own(record):
                reported = True
                self.log("⚠ 上次运行没有正常结束：" + run_guard.describe(record)
                         + "。正在跑的那一步产物可能不完整，请重跑它（1a 用相同参数重跑会从"
                         "已完成的分块继续）；之前已完成的步骤不受影响。")
            run_guard.release(record.get("_paths") or [])
        if reported:
            self.shell.console.set_status("上次运行未正常结束", "warn")

    def _confirm_no_mask(self, names):
        """Whether 2c may draw these datasets' Fig.2 without a mask (D-039)."""
        ask = QMessageBox(self)
        ask.setIcon(QMessageBox.Warning)
        ask.setWindowTitle("没有选择 mask")
        ask.setText("以下数据集没有光学参考图（mask）：\n" + "\n".join(names))
        ask.setInformativeText(
            "可以不用 mask 运行 1c：筛选和数据都不受影响，只是图 2（点图和密度版）"
            "没有底图，文件名标 nomask。\n"
            "要用 mask，请取消，在数据页双击该数据集选择一张、用「一键选择 mask」"
            "给全部数据集选一张，或把 mask.tif 放进影片文件夹后重新扫描。")
        go = ask.addButton("不用 mask 运行", QMessageBox.AcceptRole)
        ask.addButton("取消", QMessageBox.RejectRole)
        ask.setDefaultButton(go)
        ask.exec()
        return ask.clickedButton() is go

    # ------------------------------------------------------------ pixel size
    def _follow_movie_pixel(self, report=False):
        """Let the pixel size follow the movies taking part (D-043)."""
        change = self.model.follow_movie_pixel()
        if change or report:
            self.log("像元：" + (change or self.model.pixel_report()[0]))
        self.data.refresh()

    def follow_movie_pixel(self):
        self._follow_movie_pixel(report=True)

    def adopt_movie_pixel(self):
        check = self.model.pixel_check()
        if check["status"] != "differs":
            return
        (movie,) = check["groups"]
        self.model.use_movie_pixel(movie)
        self.log(f"像元：改用影片记录的 {movie:g} nm")
        self.data.refresh()
        # absent on the stand-in windows the tests drive this with
        if getattr(self, "experiment", None) is not None:
            self.experiment.refresh()

    def _confirm_pixel(self) -> bool:
        """Ask before a run whose pixel size the movies contradict (D-043).

        The size enters 1a's detection and every nm value, so a wrong one is
        only found out after hours of fitting. False cancels the run. Since
        D-068 each dataset runs at its own size, so movies that disagree
        among themselves are not asked about (the steps that need one size
        refuse at launch); a panel value that every movie contradicts still
        is: run at the movies' size, or keep this one for those datasets.
        """
        check = self.model.pixel_check(read=True)
        if check["status"] != "differs":
            return True
        groups, current = check["groups"], check["current"]
        shown = f"{current:g} nm" if current is not None else "（填写有误）"
        (movie,) = groups
        ask = QMessageBox(self)
        ask.setIcon(QMessageBox.Warning)
        ask.setWindowTitle("像元与影片记录不一致")
        ask.setText(f"影片记录的像元是 {movie:g} nm（{'、'.join(groups[movie])}），"
                    f"这里填的是 {shown}。")
        ask.setInformativeText("像元进入 1a 的检测和所有 nm 换算，改了要从 1a 重跑。"
                               f"选「仍用 {shown}」会把它记为这些数据集自己的像元，以后不再问。")
        use = ask.addButton(f"改用影片的 {movie:g} nm", QMessageBox.AcceptRole)
        keep = ask.addButton(f"仍用 {shown}", QMessageBox.DestructiveRole)
        ask.addButton("取消", QMessageBox.RejectRole)
        ask.setDefaultButton(use)
        ask.exec()
        if ask.clickedButton() is use:
            self.adopt_movie_pixel()
            return True
        if ask.clickedButton() is keep and current is not None:
            names = set(groups[movie])
            for row in self.model.dataset_rows:
                if row.get("name") in names:
                    row["pixel_manual"] = float(current)
            self.refresh_datasets()
            self.log(f"像元：{'、'.join(sorted(names))} 记为 {shown}（本数据集设定，不跟影片记录）")
            return True
        return False

    def _confirm_masks(self, cfg, scripts) -> bool:
        """Before 1c: which optical image (mask) each dataset's Fig.2 is drawn
        over and where it comes from, for the operator to check by hand
        (operator's request 2026-12-19, D-070). Not asked again for the same
        files once 「不变就不再提醒」 was ticked. False cancels the run."""
        if not {"step3c_filter.py", "step3_events.py"}.intersection(scripts):
            return True
        report = self.model.mask_report(cfg)
        if not any(entry["how"] for entry in report):
            return True                 # none at all: _confirm_no_mask asks
        key = self.model.mask_key(report)
        if key == self.model.mask_checked:
            self.log("光学参考图（mask）与上次核对过的相同，不再提醒")
            return True
        src = self.model.get("src").strip()

        def shown(path):
            try:
                rel = os.path.relpath(path, src) if src else path
            except ValueError:
                rel = path
            return rel if not rel.startswith("..") else path
        lines, doubtful = [], 0
        for entry in report:
            how, path = entry["how"], entry["path"]
            where = {"global": "全局 mask", "manual": "手动选的",
                     "auto": "影片文件夹里的", "parent": "实验目录的光学图（按尺寸与像元配的）"
                     }.get(how, "")
            if not how:
                lines.append(f"⚠ {entry['name']}：没有（运行时会问是否不用 mask）")
                doubtful += 1
            elif entry["problem"]:
                lines.append(f"⚠ {entry['name']}：{shown(path)}（{where}）——{entry['problem']}")
                doubtful += 1
            elif entry["others"]:
                lines.append(f"⚠ {entry['name']} ← {shown(path)}（{where}；同样合适的还有 "
                             f"{'、'.join(entry['others'])}，按名字选的）")
                doubtful += 1
            else:
                lines.append(f"　{entry['name']} ← {shown(path)}（{where}）")
        ask = QMessageBox(self)
        ask.setIcon(QMessageBox.Warning if doubtful else QMessageBox.Question)
        ask.setWindowTitle("运行前核对光学参考图（mask）")
        ask.setText("事件筛选（1c）的图 2 会叠在下面这些光学图上，请核对每个数据集的 mask 对不对"
                    + (f"（{doubtful} 个要特别看一下）：" if doubtful else "：") + "\n\n"
                    + "\n".join(lines))
        ask.setInformativeText("不对就选「去改 mask」：在数据页双击那一行另选，或「一键选择 mask」。"
                               "mask 只用于叠加显示（和「样品附近」），不改事件数据。")
        remember = QCheckBox("这组 mask 不变就不再提醒")
        ask.setCheckBox(remember)
        go = ask.addButton("核对过了，运行", QMessageBox.AcceptRole)
        fix = ask.addButton("去改 mask", QMessageBox.RejectRole)
        ask.addButton("取消", QMessageBox.RejectRole)
        ask.setDefaultButton(go)
        ask.exec()
        if ask.clickedButton() is go:
            if remember.isChecked():
                self.model.mask_checked = key
            self.log("光学参考图（mask）已核对：" + "；".join(
                f"{e['name']}←{os.path.basename(e['path']) or '无'}" for e in report))
            return True
        if ask.clickedButton() is fix:
            self.shell.go(self.page_index["data"])
        return False

    def _ensure_xcorr_rois(self, scripts):
        """Confirm three phase-correlation ROIs for every selected dataset."""
        if not {"step3_events.py", "step3b_drift.py"}.intersection(scripts):
            return True
        try:
            pending = drift_flow.datasets_needing_xcorr_rois(self.model)
        except FlowError as exc:
            QMessageBox.critical(self, exc.title, exc.message)
            return False
        for dataset in pending:
            if not self.pick_xcorr_rois(dataset):
                return False
        return True

    def _prepare_regional_run(self, scripts):
        """Load 6B's Step 1/3/5 closure and check the saved ROI state.

        The ROI check stays: a mapped ROI set describes one particular upstream
        and pixel size, and running 6B against a different one would render
        regions that are not where the operator put them. That is about the
        saved ROI state, not about product fingerprints.
        """
        import safi_regional
        resolved = self.resolver.resolve_regional(self.model.collect())
        if resolved is None:
            return False
        self.refresh_regional()
        cfg = self.model.collect()
        _resolved_cfg, context = resolved
        try:
            safi_regional.validate_state(cfg["regional_roi_state"], cfg,
                                         context["source"])
        except (KeyError, ValueError) as exc:
            QMessageBox.critical(self, "区域重建尚未就绪", str(exc))
            return False
        return True

    # ------------------------------------------------------- runner feedback
    def _on_step_started(self, script, estimate):
        step = ST.BY_SCRIPT.get(script)
        self.shell.console.set_step(f"{step.order}  {step.name}" if step
                                    else script)
        self.run_page.set_last_run(script, "running")
        run = self._run or {}
        run["current"] = script
        run_guard.update(run.get("markers") or [], current=script,
                         current_label=step.order if step else script)

    def _on_step_finished(self, script, seconds, products=None):
        # recorded under the launch's parameters, not the panel's now (2.2)
        run = self._run or {}
        try:
            self.model.record_step_success(
                script, signature=run.get("signature"), root=run.get("root"),
                products=products if run else None,
                inputs=(run.get("inputs") or {}).get(script))
        except OSError as exc:
            self.log(f"步骤状态未能写入: {exc}")
        count = len(products or {})
        if run:
            run.setdefault("steps_done", []).append(
                {"script": script, "seconds": seconds, "products": dict(products or {})})
        # the outcome beside, not instead of, the state under the current
        # parameters (D-064, second review Bug 05)
        self.run_page.set_last_run(
            script, "done", seconds,
            f"本次运行完成于 {time.strftime('%H:%M')}，写下 {count} 个文件；"
            "上面的状态按现在的参数判断")
        if run:
            run.setdefault("lifecycle", {})[script] = "done"
        self.refresh_step_status()

    def _on_progress(self, percent, caption):
        console = self.shell.console
        console.set_progress(None if percent < 0 else percent)
        console.set_metric("amount", caption if percent < 0
                           else f"{percent:.1f}%  {caption}")

    def _on_finished(self, ok):
        console = self.shell.console
        console.set_running(False)
        run = self._run or {}
        # every step of the run ends in one word (D-064, second review Bug 06):
        # the one in progress 已中断 / 失败, those not reached 已取消
        outcome = "done" if ok else "stopped" if self.runner.stopping else "failed"
        lifecycle = dict(run.get("lifecycle") or {})
        for script in run.get("scripts", ()):
            if lifecycle.get(script) == "done":
                continue
            lifecycle[script] = (outcome if script == run.get("current") and outcome != "done"
                                 else "cancelled" if outcome != "done" else "done")
            self.run_page.set_last_run(script, lifecycle[script])
        if run:
            run["lifecycle"] = lifecycle
        self._write_run_record(run, ST.LIFECYCLE[outcome][0])
        self._end_run()
        self.refresh_run_scope()
        try:
            edited = bool(run) and self.model.run_signature() != run.get("signature")
        except ValueError:          # a field mid-edit: certainly not the launch's
            edited = bool(run)
        # every chip by the current parameters; the outcome is on its own line
        self.refresh_step_status()
        if run.get("edit_noted") or edited:
            console.append("运行期间改过面板参数：这次各步骤按启动时的参数计算并记录；"
                           "运行页的状态按现在的参数显示")
        if ok:
            console.set_status("完成", "ok")
            console.append("\n完成。")
        elif self.runner.stopping:
            console.set_status("已中断", "warn")
        else:
            console.set_status("出错，见日志", "err")

    # --------------------------------------------------- Prompter protocol
    # ContextLoader reports through these, so the loading flow can also be
    # driven headlessly from a test.
    def error(self, title, message):
        QMessageBox.critical(self, title, message)

    def confirm(self, title, message):
        return QMessageBox.question(self, title, message) == QMessageBox.Yes

    def log(self, text):
        self.shell.console.append(text)

    # ------------------------------------------------------- drift editors
    def _drift_dataset(self):
        name = self.drift.marker_dataset.currentText()
        return name or drift_flow.default_dataset(self.model)

    def pick_markers(self):
        dataset = self._drift_dataset()
        try:
            projection, current = drift_flow.marker_projection(
                self.model, dataset)
        except FlowError as exc:
            QMessageBox.critical(self, exc.title, exc.message)
            return
        count = int(float(self.model.get("drift_markers") or 2))
        dialog = MarkerPicker(projection, current, count, parent=self)
        dialog.exec()
        if dialog.result is None:
            return
        drift_flow.store_markers(self.model, dataset, dialog.result)
        self.drift.refresh()
        self.log(f"{dataset} 已选定 {len(dialog.result)} 个位置标记点: "
                 f"{dialog.result}")

    def clear_markers(self):
        drift_flow.clear_markers(self.model, self._drift_dataset())
        self.drift.refresh()

    def pick_xcorr_rois(self, dataset=None):
        dataset = dataset or self._drift_dataset()
        self.shell.console.set_status("正在读取 xcorr 区域…", "warn")
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            projection, recommended, size, shape = (
                drift_flow.xcorr_recommendation(self.model, dataset))
        except FlowError as exc:
            QMessageBox.critical(self, exc.title, exc.message)
            return False
        finally:
            QApplication.restoreOverrideCursor()
            self.shell.console.set_status("就绪", "")

        dialog = MarkerPicker(projection, initial=recommended, box_size=size,
                              required_count=3, auto_candidates=recommended,
                              title=f"{dataset}: 选择 3 个 xcorr 区域",
                              parent=self)
        dialog.exec()
        if dialog.result is None:
            return False
        try:
            stored = drift_flow.store_xcorr_rois(self.model, dataset,
                                                 dialog.result, shape, size)
        except FlowError as exc:
            QMessageBox.critical(self, exc.title, exc.message)
            return False
        self.drift.refresh()
        self.log(f"{dataset} 已确认 3 个 xcorr 区域: {stored}")
        return True

    def clear_xcorr_rois(self):
        drift_flow.clear_xcorr_rois(self.model, self._drift_dataset())
        self.drift.refresh()

    def pick_objects(self):
        dataset = self._drift_dataset()
        try:
            projection, current = drift_flow.marker_projection(
                self.model, dataset)
        except FlowError as exc:
            QMessageBox.critical(self, exc.title, exc.message)
            return
        count = max(1, int(float(self.model.get("num_obj") or 1)))
        dialog = MarkerPicker(projection, current, count,
                              title=f"{dataset}: 选择 {count} 个亮物体",
                              parent=self)
        dialog.exec()
        if dialog.result is None:
            return
        import json
        mapping = json.loads(self.model.get("drift_objects_by_dataset")
                             or "{}")
        mapping[dataset] = [list(point) for point in dialog.result]
        self.model.set("drift_objects_by_dataset",
                       json.dumps(mapping, ensure_ascii=False))
        self.drift.refresh_objects_readout()
        self.log(f"{dataset} 已选定 {len(dialog.result)} 个亮物体: "
                 f"{dialog.result}")

    def clear_objects(self):
        import json
        dataset = self._drift_dataset()
        mapping = json.loads(self.model.get("drift_objects_by_dataset")
                             or "{}")
        mapping.pop(dataset, None)
        self.model.set("drift_objects_by_dataset",
                       json.dumps(mapping, ensure_ascii=False))
        self.drift.refresh_objects_readout()

    # ------------------------------------------------------ analysis ROI editor
    def save_analysis_rois(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "保存分析 ROI", os.path.join(self.model.out_path(),
                                               "analysis_rois.json"),
            "ROI 文件 (*.json)")
        if not path:
            return
        try:
            self.model.save_analysis_rois(path)
        except (OSError, ValueError, TypeError) as exc:
            QMessageBox.critical(self, "保存 ROI 失败", str(exc))
            return
        self.log(f"分析 ROI 已保存：{path}")

    def load_analysis_rois(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "载入分析 ROI（支持旧结果的 rois.json 或参数文件）",
            self.model.out_path(), "ROI / 参数文件 (*.json)")
        if not path:
            return
        try:
            self.model.load_analysis_rois(path, dataset=self._mask_dataset())
        except (OSError, ValueError, TypeError) as exc:
            QMessageBox.critical(self, "载入 ROI 失败", str(exc))
            return
        self.refresh_all()
        self.refresh_step_status()
        self.log(f"已载入分析 ROI 并启用区域分析：{path}；"
                 "沿用原像素位置，请在「画 ROI…」中核对同一视野")

    def _mask_dataset(self):
        name = self.filters.mask_dataset.currentText()
        return name or drift_flow.default_dataset(self.model)

    def _analysis_preview(self, dataset):
        """Mean of frames bkg_back+1..bkg_back+NN -- s1's create_mask image."""
        import numpy as np
        import safi_io as sio
        cfg = self.model.collect()
        import safi_store as store
        src = sio.open_source(store.dataset_path(dataset, cfg))
        back = int(cfg.get("bkg_back"))
        nn = max(1, int(cfg.get("nn_frames")))
        lo = min(back + 1, max(0, len(src) - 1))
        hi = min(lo + nn, len(src))
        return np.asarray(src.read_range(lo, hi), float).mean(axis=0)

    def map_analysis_rois(self):
        """Carry this dataset's analysis ROIs to the others, as they are or
        moved by the translation between the images (D-063, review 5.5)."""
        import json
        import safi_config
        dataset = self._mask_dataset()
        mapping = json.loads(self.model.get("analysis_rois_by_dataset") or "{}")
        rois = list(mapping.get(dataset) or mapping.get(safi_config.BATCH_ROI_KEY) or [])
        if not rois:
            QMessageBox.information(self, "没有 ROI", f"{dataset} 还没有分析 ROI：先「画 ROI…」或「载入 ROI…」。")
            return
        names = [r.get("name", "") for r in self.model.dataset_rows if r.get("enabled", True)]
        if len([n for n in names if n != dataset]) == 0:
            QMessageBox.information(self, "没有其他数据集", "只启用了这一个数据集。")
            return
        images = {}
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            for name in [dataset] + [n for n in names if n != dataset]:
                try:
                    images[name] = self._analysis_preview(name)
                except Exception as exc:            # noqa: BLE001
                    self.log(f"{name}：读不出预览图，跳过（{exc}）")
        finally:
            QApplication.restoreOverrideCursor()
        if dataset not in images or len(images) < 2:
            QMessageBox.critical(self, "无法配准", "来源或目标数据集的预览图读不出来，见日志。")
            return
        pixels = {r.get("name", ""): r.get("pixel_nm") for r in self.model.dataset_rows}
        from .dialogs.roi_map import RoiMapDialog
        dialog = RoiMapDialog(dataset, rois, images, pixels, parent=self)
        dialog.exec()
        if not dialog.result or not dialog.result["rois"]:
            return
        for name, mapped in dialog.result["rois"].items():
            mapping[name] = mapped
        self.model.set("analysis_rois_by_dataset", json.dumps(mapping, ensure_ascii=False))
        self.model.set("mask_whole_im", "0")
        self.filters.refresh_mask_readout()
        how = "按平移移过去" if dialog.result["method"] == "moved" else "沿用像素坐标"
        self.log(f"已把 {dataset} 的 {len(rois)} 个 ROI {how}，用到：" + "、".join(
            f"{name}（平移 {s[0]:+.2f} / {s[1]:+.2f} px）" if dialog.result["method"] == "moved"
            and s[0] is not None else name
            for name, s in ((n, dialog.result["shifts"].get(n, (None, None, None)))
                            for n in dialog.result["rois"])))

    def edit_analysis_rois(self):
        import json
        dataset = self._mask_dataset()
        try:
            preview = self._analysis_preview(dataset)
        except Exception as exc:                    # noqa: BLE001
            QMessageBox.critical(self, "无法生成预览", str(exc))
            return
        import safi_config
        batch = safi_config.BATCH_ROI_KEY
        mapping = json.loads(self.model.get("analysis_rois_by_dataset")
                             or "{}")
        own = list(mapping.get(dataset, []))
        # the ROIs this sample uses now: its own, else the batch default
        rois = own or list(mapping.get(batch, []))
        initial = {"rois": rois,
                   "next_roi_id": max([r.get("id", 0) for r in rois] + [0]) + 1}
        dialog = RotatedROIEditor(
            preview, initial=initial,
            pixel_nm=float(self.model.pixel_of(dataset) or safi_config.DEFAULTS["pixel_nm"]),
            title=f"{dataset}: 画分析区域（1a 仍按全图检测；"
                  "1c 起每个 ROI 单独提取和分析）",
            parent=self)
        dialog.exec()
        if dialog.result is None:
            return
        drawn = dialog.result["rois"]
        # one batch of samples usually shares one field of view: by default
        # the ROIs cover every sample, unless this one is set on its own
        ask = QMessageBox(self)
        ask.setWindowTitle("ROI 用于哪些样品")
        ask.setText(f"刚画的 {len(drawn)} 个 ROI 用于：")
        ask.setInformativeText(
            "「本批全部样品」：没有单独设置 ROI 的样品都用这组。\n"
            "「只用于此样品」：只给当前样品单独设置，覆盖本批默认。")
        all_button = ask.addButton("本批全部样品", QMessageBox.AcceptRole)
        own_button = ask.addButton(f"只用于 {dataset}", QMessageBox.AcceptRole)
        ask.addButton("取消", QMessageBox.RejectRole)
        ask.setDefaultButton(own_button if own else all_button)
        ask.exec()
        if ask.clickedButton() is all_button:
            mapping[batch] = drawn
            mapping.pop(dataset, None)      # this sample follows the default
            scope = "本批默认"
        elif ask.clickedButton() is own_button:
            mapping[dataset] = drawn
            scope = f"{dataset} 单独设置"
        else:
            return
        self.model.set("analysis_rois_by_dataset",
                       json.dumps(mapping, ensure_ascii=False))
        self.model.set("mask_whole_im", "0")   # drawing ROIs means using them
        self.filters.refresh_mask_readout()
        self.log(f"已画 {len(drawn)} 个分析 ROI（{scope}）；每个 ROI 单独分析，"
                 "各存一个 ROI-<名称> 文件夹，不覆盖全图结果")

    def clear_analysis_rois(self):
        import json
        dataset = self._mask_dataset()
        import safi_config
        batch = safi_config.BATCH_ROI_KEY
        mapping = json.loads(self.model.get("analysis_rois_by_dataset")
                             or "{}")
        # this sample's own ROIs first (it then follows the batch default);
        # a sample with none clears the batch default itself
        if mapping.pop(dataset, None) is not None:
            note = f"已清除 {dataset} 单独设置的 ROI，改用本批默认"
        elif mapping.pop(batch, None) is not None:
            note = "已清除本批默认 ROI"
        else:
            note = ""
        self.model.set("analysis_rois_by_dataset",
                       json.dumps(mapping, ensure_ascii=False))
        self.filters.refresh_mask_readout()
        if note:
            self.log(note)

    # --------------------------------------------------- detection preview
    def preview_detection(self):
        """ThunderSTORM's Run Analysis Preview equivalent: frame navigator with
        detection results overlaid, slider + arrow keys to browse the movie,
        and a GIF export for the visited range."""
        try:
            cfg = self.model.collect()
        except ValueError as exc:
            QMessageBox.critical(self, "参数有问题", str(exc))
            return
        datasets = cfg.get("datasets", [])
        if not datasets:
            QMessageBox.information(self, "没有数据集", "先在数据页扫描并启用数据集。")
            return
        dataset = datasets[0]
        engine = cfg.get("engine", "matlab")
        frame_idx = max(0, int(cfg.get("start", 0)))

        try:
            import safi_io as sio
            import safi_store as store
            path = store.dataset_path(dataset, cfg)
            src = sio.open_source(path)
            if frame_idx >= len(src):
                frame_idx = len(src) // 2
        except Exception as exc:
            QMessageBox.critical(self, "无法读取影片", str(exc))
            return

        from .dialogs.detection_preview import DetectionPreviewDialog
        # The first frame needs the whole in-situ window read before anything
        # can be drawn -- about half a minute at the default 1000/1000 -- and
        # the dialog does that in its constructor, so say so before blocking.
        if engine != "thunderstorm" and cfg.get("bkg_mode") == "insitu":
            # the dialog starts no earlier than the end of the back window
            shown = max(frame_idx, int(cfg.get("bkg_back", 1000)))
            self.log(f"检测预览: 正在读取帧 {shown} 的背景窗口"
                     f"（前 {int(cfg.get('bkg_back', 1000))} / "
                     f"后 {int(cfg.get('bkg_fwd', 1000))} 帧），首帧较慢")
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            dialog = DetectionPreviewDialog(self, src, frame_idx, engine, cfg,
                                            dataset,
                                            datasets=[d for d in datasets
                                                      if str(d).strip()])
        except Exception as exc:                      # noqa: BLE001
            # the dialog detects its first frame in __init__, so a movie too
            # short for the background window fails here rather than on screen
            QMessageBox.critical(self, "无法打开预览", str(exc))
            return
        finally:
            QApplication.restoreOverrideCursor()
        self._present(dialog, "检测预览")

    def export_preview_videos(self, names=None):
        """Preview videos of several movies at once (D-068): ``names`` ticked
        at first (default: the enabled ones)."""
        try:
            cfg = self.model.collect()
        except ValueError as exc:
            QMessageBox.critical(self, "参数有问题", str(exc))
            return None
        rows = [r for r in self.model.dataset_rows if str(r.get("name", "")).strip()]
        if not rows:
            QMessageBox.information(self, "没有数据集", "先打开实验目录并扫描。")
            return None
        everyone = [str(r["name"]) for r in rows]
        enabled = [str(r["name"]) for r in rows if r.get("enabled", True)]
        # a disabled dataset is not in cfg's mapping: give it its own paths
        # and pixel size the way a run would if it were enabled
        paths = ";".join(f"{r['name']}={r.get('path', '')}" for r in rows)
        pixels = self.model.dataset_pixels(every=True)
        overrides = ";".join(f"{name}={nm:.10g}" for name, (nm, _s) in pixels.items()
                             if nm and abs(nm - (scfg_pixel(cfg) or nm)) > 1e-9)
        engine = cfg.get("engine", "matlab")
        video_cfg = dict(cfg, dataset_paths=paths, dataset_pixel_nm=overrides)

        def make(name, frame):
            import safi_io as sio
            import safi_store as store
            from .dialogs.detection_preview import DetectionPreviewDialog
            src = sio.open_source(store.dataset_path(name, video_cfg))
            frame = min(max(0, int(frame)), max(0, len(src) - 1))
            return DetectionPreviewDialog(self, src, frame, engine, video_cfg, name,
                                          datasets=[name])

        from .dialogs.batch_video import BatchVideoDialog
        dialog = BatchVideoDialog(everyone, enabled, make,
                                  start=max(0, int(cfg.get("start", 0))),
                                  chosen=names, parent=self)
        dialog.exec()
        return dialog

    # ------------------------------------------- image workbench (D-065)
    def open_workbench(self):
        self.shell.show_view(self.workbench)

    def open_experiment(self):
        self.shell.show_view(self.experiment)

    def _view_changed(self, _index):
        view = self.shell.current_view()
        for page in (self.workbench, self.experiment, self.results):
            if view is page:
                page.activate()
            else:
                page.deactivate()

    def open_results(self, section=None):
        if section:
            self.results.show_section(section)
        self.shell.show_view(self.results)

    def show_in_image(self, dataset, col, row):
        """The results page's 「在图像中查看」: the workbench on that
        dataset, the particle's place ringed (D-067)."""
        self.open_workbench()
        self.workbench.show_position(dataset, col, row)

    def _rail_icons(self):
        from .workbench import icons as wb_icons
        rail, accent = self.shell.rail, widgets.PALETTE["accent"]
        rail.workbench_button.setIcon(wb_icons.icon("canvas", accent))
        rail.experiment_button.setIcon(wb_icons.icon("folder", accent))
        rail.results_button.setIcon(wb_icons.icon("chart", accent))

    def _workspace(self, name):
        """The headers' 实验 / 分析 / 结果 (D-065 / D-066 / D-067)."""
        if name == "实验":
            self.open_experiment()
        elif name == "分析":
            self.open_workbench()
        else:
            self.open_results()

    def open_experiment_folder(self):
        """The home page's 打开实验目录…: pick the folder, then scan it."""
        before = self.model.get("src")
        self._browse("src")
        if self.model.get("src") != before or not self.model.dataset_rows:
            if self.model.get("src").strip():
                self.scan_experiment()

    def disable_datasets(self, names):
        """The home page's fix for mixed pixel sizes: these datasets sit out."""
        names = set(names)
        for row in self.model.dataset_rows:
            if row.get("name") in names:
                row["enabled"] = False
        self.refresh_datasets()
        self._follow_movie_pixel()
        self.refresh_step_status()
        self.log("已停用：" + "、".join(sorted(names)) + "（影片像元与其余数据集不同）")

    def _workbench_applied(self, keys):
        from .workbench.view import KEY_NAMES
        self.filters.refresh()
        self.log("已把工作台里的筛选参数应用到面板（下次运行事件筛选（1c）用它们）："
                 + "、".join(KEY_NAMES.get(k, k) for k in keys))

    # ------------------------------------------------------ 2c filter preview
    def preview_filter(self, standalone=False):
        """One 2c pass redrawn as its filter is edited (Fig.1 and Fig.2).

        The window works on a copy of the parameters and a worker process of
        its own; only 「应用到面板」 writes them back. From the workbench
        (``standalone``) it opens as a window of its own, beside it.
        """
        try:
            cfg = self.model.collect()
        except ValueError as exc:
            QMessageBox.critical(self, "参数有问题", str(exc))
            return
        if not cfg.get("datasets"):
            QMessageBox.information(self, "没有数据集", "先在数据页扫描并启用数据集。")
            return
        from .dialogs.filter_preview import FilterPreviewDialog
        dialog = FilterPreviewDialog(self.model, cfg, parent=self)
        if standalone:
            dialog.setAttribute(Qt.WA_DeleteOnClose)
            dialog.setModal(False)
            dialog.finished.connect(lambda _r, d=dialog: self._filter_preview_done(d))
            dialog.show()
            return dialog
        if self.dock_previews:
            dialog.follow_panel(True)
        self._present(dialog, "1c 筛选预览", self._filter_preview_done)

    def _filter_preview_done(self, dialog):
        if dialog.applied and dialog.changed:
            self.filters.refresh()
            self.log("已把 1c 预览里的参数应用到面板："
                     + "、".join(dialog.changed))

    # ------------------------------------------------- image workbench (D-063)
    def _set_docking(self, on):
        self.dock_previews = bool(on)
        QSettings("SAFI", "panel").setValue("dock_previews", "true" if on else "false")
        self.log("预览" + ("停靠在主窗口右侧（标题栏可拖出成独立窗口）" if on
                          else "改回独立窗口") + "，下次打开预览时生效")

    def _check_docks(self):
        """A docked preview shows the experiment it was opened on; when the
        panel moves to another, say so on the dock and stop the 1c preview
        following the panel (D-064, second review 07)."""
        from .context import ExperimentContext
        now = ExperimentContext.from_model(self.model)
        for dock in list(self._docks.values()):
            moved = dock.opened.differences(now)
            if not moved or getattr(dock, "stale", False):
                continue
            dock.stale = True
            dock.setWindowTitle(f"{dock.title}（⚠ 实验已切换：仍是打开时的实验，请关闭后重开）")
            follow = getattr(dock.dialog, "follow", None)
            if follow is not None:
                follow.setChecked(False)
                follow.setEnabled(False)
            self.log(f"{dock.title}：" + "；".join(moved) + "，预览仍是打开时的实验，已停止跟随面板")

    def dock_width_needed(self, dialog):
        """The window width at which the current page and ``dialog`` both fit
        side by side without cutting controls off."""
        page = self.shell.stack.currentWidget()
        page_min = page.minimumSizeHint().width() if page is not None else 600
        return (self.shell.rail.width() + max(page_min, 560)
                + dialog.minimumSizeHint().width() + 48)

    def _present(self, dialog, title, on_finish=None):
        """A preview window: docked beside the page, or on its own (modal)
        as before. A docked one keeps working while the page is edited."""
        if not self.dock_previews:
            dialog.exec()
            if on_finish is not None:
                on_finish(dialog)
            return None
        old = self._docks.pop(title, None)
        if old is not None:
            old.close()
        dock = ToolDock(title, dialog, self)
        from .context import ExperimentContext
        dock.opened = ExperimentContext.from_model(self.model)
        dock.title = title
        self._docks[title] = dock
        self.addDockWidget(Qt.RightDockWidgetArea, dock)
        need = self.dock_width_needed(dialog)
        if self.width() < need:
            # interim until the workbench is redesigned (D-064, second review
            # Bug 07): squeezed side by side, both the page and the preview
            # lose half their controls -- float the preview instead
            dock.setFloating(True)
            hint = dialog.sizeHint()
            dock.resize(max(hint.width(), 900), max(hint.height(), 640))
            self.log(f"{title}：主窗口宽 {self.width()} px，放不下页面和预览（约需 {need} px），"
                     "预览改为浮动窗口；把主窗口拉宽后可把它拖回右侧")
        else:
            self.resizeDocks([dock], [max(520, int(self.width() * 0.45))], Qt.Horizontal)
        dialog.show()
        dock.show()

        def finished(_result, dock=dock):
            if on_finish is not None:
                on_finish(dialog)
            if self._docks.get(title) is dock:
                self._docks.pop(title, None)
            dock.release()

        dialog.finished.connect(finished)
        return dock

    def quality_summary(self):
        """QC numbers and figures of the datasets taking part (D-063)."""
        self._open_tool("_qc_dialog", "qc", "QCDialog")

    def _open_tool(self, attribute, module, name):
        """A non-modal tool window, one at a time, on the current parameters."""
        try:
            cfg = self.model.collect()
        except ValueError as exc:
            QMessageBox.critical(self, "参数有问题", str(exc))
            return
        if not cfg.get("datasets"):
            QMessageBox.information(self, "没有数据集", "先在数据页扫描并启用数据集。")
            return
        dialog = getattr(self, attribute, None)
        if dialog is not None and dialog.isVisible():
            dialog.raise_()
            dialog.activateWindow()
            return dialog
        import importlib
        cls = getattr(importlib.import_module(f".dialogs.{module}", __package__), name)
        dialog = cls(self.model, cfg, parent=self)
        dialog.setAttribute(Qt.WA_DeleteOnClose)
        dialog.destroyed.connect(lambda *_: setattr(self, attribute, None))
        setattr(self, attribute, dialog)
        dialog.show()
        return dialog

    def compare_parameters(self):
        """A/B comparison and sensitivity sweep of 1c's settings (D-063).
        Not modal: scheme B is taken after editing the page."""
        return self._open_tool("_compare_dialog", "compare", "CompareDialog")

    def explore_particles(self):
        """One particle across the datasets step 4 ran on (D-063, review 6.2):
        the results page's 颗粒浏览 since D-067."""
        self.open_results("particles")

    def particle_window(self):
        """The D-063 / D-064 颗粒浏览 window (matplotlib), still one click
        away on the results page's 「更多」."""
        return self._open_tool("_particle_dialog", "particles", "ParticleDialog")

    def inspect_events(self):
        """The same window, on its single-event page (D-063, review 5.4)."""
        dialog = self.compare_parameters()
        if dialog is not None:
            dialog.tabs.setCurrentIndex(2)

    # ----------------------------------------------------- particle editor
    def edit_particle_master(self):
        try:
            prepared = particle_flow.prepare(self.model, log=self.log)
        except FlowError as exc:
            QMessageBox.critical(self, exc.title, exc.message)
            return
        dialog = ParticleEditor(
            prepared.pop("density"), prepared.pop("centres"),
            prepared.pop("source"), prepared.pop("pixel_nm"),
            registration=prepared.pop("registration"),
            on_freeze=lambda path: self.model.set("particle_master", path),
            log=self.log, out=prepared.pop("out"), parent=self, **prepared)
        dialog.exec()

    def pick_particle_master(self):
        import safi_store
        start = safi_store.result_dir("step5", self.model.out_path())
        if not os.path.isdir(start):
            start = self.model.out_path()
        path, _ = QFileDialog.getOpenFileName(
            self, "选择颗粒主表", start,
            "颗粒主表 (particle_master_*.npz *.mat);;"
            "MATLAB 挑的颗粒 (Pick_par.mat pick_par.mat);;"
            "NPZ (*.npz);;所有文件 (*.*)")
        if not path:
            return
        # A MATLAB-picked particle set is a legitimate master: both ends run
        # the particle kinetics, so s1_Pick_par's output has to be usable here
        # the same way Python's Pick_par export is usable there.
        if os.path.basename(path).lower().startswith("pick_par"):
            try:
                import safi_matlab_export as mex
                import safi_store
                # the particles live in the reference movie's pixels (D-068)
                reference = particle_flow.reference_dataset(self.model.collect())
                centres = mex.import_pick_par(
                    path, pixel_nm=float(self.model.pixel_of(reference)
                                         or self.model.get("pixel_nm")))
            except Exception as exc:                  # noqa: BLE001
                QMessageBox.critical(self, "无法读取 MATLAB 颗粒表", str(exc))
                return
            frozen = safi_store.save_particle_draft(
                centres, f"matlab:{os.path.basename(path)}",
                out=self.model.out_path())
            self.log(f"从 MATLAB 读入 {len(centres)} 个颗粒 → "
                     f"{os.path.basename(frozen)}")
            path = frozen
        self.model.set("particle_master", path)

    # ------------------------------------------------------ dataset editor
    def edit_dataset(self, index=None):
        index = self.data.selected_index() if index is None or index is False else index
        if not 0 <= index < len(self.model.dataset_rows):
            return
        row = self.model.dataset_rows[index]
        try:
            import safi_store
            folder = safi_store.dataset_path(
                row.get("name", ""), {"src": self.model.get("src"),
                                      "dataset_paths": f"{row.get('name', '')}="
                                                       f"{row.get('path', '')}"})
        except ValueError:
            folder = self.model.get("src")
        dialog = DatasetEditor(row, self, folder=folder,
                               global_mask=self.model.get("global_mask").strip())
        dialog.exec()
        if dialog.result is None:
            return
        self.model.dataset_rows[index].update(dialog.result)
        self.refresh_datasets()

    def import_matlab_product(self):
        """Import the selected dataset's MATLAB s1/s2 output into Python products.

        The importer refuses to invent frame count, exposure, pixel size or
        threshold k (D-022), so the dialog is where the third level of that
        resolution order happens: it shows what the files record and asks for
        the rest. Nothing here supplies a stand-in on the user's behalf.
        """
        index = self.data.selected_index()
        if index < 0:
            QMessageBox.information(self, "先选一个数据集",
                                    "在数据集表里选中要导入的那一行")
            return
        row = self.model.dataset_rows[index]
        dataset = str(row.get("name", "")).strip()
        if not dataset:
            QMessageBox.warning(self, "数据集没有名称", "产物名要用数据集名")
            return

        from .dialogs.matlab_import import MatlabImportDialog
        # this movie's own exposure when it records one (D-052)
        recorded = safi_projects.recorded_exposure(row)
        dialog = MatlabImportDialog(
            dataset, self.model.get("start"),
            M.fmt(self.model.pixel_of(dataset) or self.model.get("pixel_nm")),
            self.model.get("exp_time") if recorded is None else recorded, self)
        source = os.path.join(self.model.get("src").strip(),
                              str(row.get("path", "")).strip())
        if os.path.isdir(source):
            dialog.folder.setText(os.path.normpath(source))
        dialog.exec()
        if dialog.result is None:
            return

        args = dialog.result
        out_dir = self.model.out_path()
        console = self.shell.console
        console.append(f"导入 MATLAB 产物：{args['matlab_dir']}")
        try:
            saved = matlab_import.import_s1_events(
                args["matlab_dir"], dataset, out_dir, start=args["start"],
                pixel_nm=args["pixel_nm"], frames=args["frames"],
                exp_time=args["exp_time"], thresholds=args["thresholds"])
            for path in saved:
                console.append(f"  → {os.path.basename(path)}")
            if args["import_drift"]:
                drift = matlab_import.import_s2_drift(
                    args["matlab_dir"], dataset, out_dir,
                    start=args["start"], pixel_nm=args["pixel_nm"])
                console.append(f"  → {os.path.basename(drift)}")
        except matlab_import.MissingAcquisitionInfo as exc:
            console.append(f"  拒绝导入：{exc}")
            QMessageBox.warning(self, "采集信息不全", str(exc))
            return
        except (FileNotFoundError, ValueError) as exc:
            console.append(f"  导入失败：{exc}")
            QMessageBox.warning(self, "导入失败", str(exc))
            return
        QMessageBox.information(
            self, "导入完成",
            f"{dataset}：已写入 {len(saved)} 个拟合产物。\n"
            f"导入记录保存在 matlab_import_{dataset}.json，"
            f"里面写明帧数来源与可用范围。")

    def select_fluorophore(self, name):
        """「当前荧光分子」, picked by hand (D-051): a dye ticks 启用 on its own
        rows and unticks the others, 全部 ("") ticks every row -- like
        「全部启用」 then 「停用所选」 on each other dye. 启用 stays the only
        thing the run reads, so any row can still be changed by hand after."""
        if not self.model.dataset_rows:
            return
        live = safi_projects.pick_fluorophore(self.model.dataset_rows, name)
        self.refresh_datasets()
        self._follow_movie_pixel()
        self.refresh_step_status()
        total = len(self.model.dataset_rows)
        self.shell.console.append(
            (f"当前荧光分子：{name}——只勾选它的 {live} 个数据集，其他 {total - live} 个取消启用"
             if name else f"当前荧光分子：全部——{total} 个数据集全部启用")
            + "；仍可在表格里逐行改「启用」")

    # ---------------------------------------------------------- regional 6B
    def refresh_regional(self):
        self.regional.set_rows(
            regional_flow.rows(self.model),
            regional_flow.state(self.model).get("reference_dataset", ""),
            regional_flow.note(self.model))

    def _regional_guard(self, action):
        """Run one regional step, turning a FlowError into a message box."""
        try:
            action()
        except FlowError as exc:
            QMessageBox.information(self, exc.title, exc.message)
        self.refresh_regional()

    def edit_regional_reference(self):
        try:
            request = regional_flow.reference_request(self.model, self.resolver)
        except FlowError as exc:
            QMessageBox.information(self, exc.title, exc.message)
            return
        if request is None:
            return
        dialog = RotatedROIEditor(
            request["density"], initial=request["initial"],
            title=f"{request['reference']}：选择可旋转重建区域",
            pixel_nm=request["pixel_nm"], parent=self)
        dialog.exec()
        if dialog.result is None:
            return
        regional_flow.store_reference(self.model, request, dialog.result)
        self.refresh_regional()

    def map_regional_rois(self):
        self._regional_guard(
            lambda: regional_flow.map_to_all(self.model, self.resolver))

    def adjust_regional_rois(self, dataset=""):
        try:
            request = regional_flow.adjust_request(self.model, self.resolver,
                                                   dataset or None)
        except FlowError as exc:
            QMessageBox.information(self, exc.title, exc.message)
            self.refresh_regional()
            return
        if request is None:
            return
        dialog = RotatedROIEditor(
            request["density"], initial=request["initial"],
            ghost=request["ghost"], geometry_only=True,
            pixel_nm=request["pixel_nm"],
            title=f"{request['dataset']}：检查并微调 ROI", parent=self)
        dialog.exec()
        if dialog.result is None:
            return
        try:
            regional_flow.store_adjustment(self.model, request, dialog.result)
        except FlowError as exc:
            QMessageBox.critical(self, exc.title, exc.message)
        self.refresh_regional()

    def move_regional_roi(self, roi_id, direction):
        try:
            regional_flow.move_roi(self.model, roi_id, direction)
        except FlowError as exc:
            QMessageBox.critical(self, exc.title, exc.message)
        self.refresh_regional()
        self.regional.reselect(roi_id)

    def accept_all_regional_auto(self):
        self._regional_guard(
            lambda: regional_flow.accept_all_auto(self.model, self.resolver))

    # ------------------------------------------------------- figure viewer
    def show_figures(self, paths):
        if self.figure_viewer is None:
            self.figure_viewer = FigureViewer(self)
        self.figure_viewer.add(paths)

    # --------------------------------------------------------------- helpers
    def open_output(self):
        out = self.model.out_path()
        if not out:
            QMessageBox.information(self, "还没有打开实验",
                                    "先在「实验」首页点「打开实验目录…」；结果默认写在实验目录里。")
        elif os.path.isdir(out):
            os.startfile(out)  # noqa: S606 - Windows only, intentional
        else:
            QMessageBox.information(self, "目录不存在", out)

    def open_mat(self):
        out = self.model.out_path()
        start = out if out and os.path.isdir(out) else os.path.expanduser("~")
        path, _ = QFileDialog.getOpenFileName(
            self, "查看 MAT", start,
            "MAT 数据 (*.mat);;历史 NPZ (*.npz);;所有文件 (*.*)")
        if not path:
            return
        # safi_data_viewer is a tkinter window. Rather than block the Qt event
        # loop with a second toolkit, it runs as its own short-lived process --
        # it only reads the file, so there is no state to share.
        import subprocess
        subprocess.Popen(
            [sys.executable, "-c",
             "import sys, tkinter as tk, safi_data_viewer as v; "
             "r = tk.Tk(); r.withdraw(); "
             "v.open_viewer(r, sys.argv[1]); r.mainloop()",
             path],
            cwd=HERE)

    #: where the quick-start guide keeps 「启动时不再显示」; None: the operator's
    #: own QSettings("SAFI", "panel"). Tests give a file instead
    GUIDE_SETTINGS = None

    def show_guide(self):
        """快速上手 (D-073): the steps from opening an experiment to the
        results, each with a button to its page; stays open beside the panel."""
        from .dialogs.guide import GuideDialog
        if getattr(self, "guide", None) is None:
            self.guide = GuideDialog(self, settings=self.GUIDE_SETTINGS)
            self.guide.go.connect(self._guide_go)
        self.guide.show()
        self.guide.raise_()
        self.guide.activateWindow()

    def _guide_go(self, where):
        if where == "experiment":
            self.open_experiment()
        elif where == "workbench":
            self.open_workbench()
        elif where == "results":
            self.open_results()
        else:
            self.shell.go(self.page_index[where])

    def show_help(self):
        rows = "\n".join(
            f"  {s.order:<8s}{s.name:<12s}（原 {s.legacy}）" for s in ST.STEPS)
        QMessageBox.information(
            self, "说明",
            "SAFI 分析面板\n\n"
            "面板只负责写参数、启动步骤脚本、显示日志。算法在 safi_*.py 里，"
            "步骤脚本本身可以脱离面板单独运行。\n\n"
            "编号按执行顺序重排，文档与日志都用新编号；括号内是原编号，"
            "脚本文件名（step*_*.py）仍用它：\n\n" + rows)

    def toggle_theme(self):
        self.mode = "dark" if self.mode == "light" else "light"
        apply_theme(QApplication.instance(), self.mode)
        self.theme_action.setText(
            "切换深色模式" if self.mode == "light" else "切换浅色模式")
        QSettings("SAFI", "panel").setValue("theme", self.mode)
        self.workbench.set_theme(self.mode)
        self.experiment.set_theme(self.mode)
        self.results.set_theme(self.mode)
        self._rail_icons()
        # the self-drawn controls read the palette at paint time
        for widget in self.findChildren(QWidget):
            widget.update()

    def closeEvent(self, event):
        if self.runner.busy:
            if not self._confirm_close_while_running():
                event.ignore()
                return
            # a step process would otherwise outlive the window (review 2.4)
            self.runner.stop()
            run = self._run or {}
            for script in run.get("scripts", ()):
                run.setdefault("lifecycle", {}).setdefault(
                    script, "stopped" if script == run.get("current") else "cancelled")
            self._write_run_record(self._run, "已中断")
            self._end_run()
        self.workbench.shutdown()
        self.experiment.shutdown()
        self.results.shutdown()
        try:
            self.model.save()
        except Exception:
            pass
        super().closeEvent(event)

    def _confirm_close_while_running(self):
        step = ST.BY_SCRIPT.get((self._run or {}).get("current") or "")
        ask = QMessageBox(self)
        ask.setIcon(QMessageBox.Warning)
        ask.setWindowTitle("正在运行")
        ask.setText("还有步骤在运行。关闭窗口会中断它" +
                    (f"（{step.order} {step.name}）" if step else "") + "。")
        ask.setInformativeText("已完成的步骤保留；被中断的那一步要重跑（1a 用相同参数重跑会从已完成的"
                               "分块继续）。")
        go = ask.addButton("中断并关闭", QMessageBox.DestructiveRole)
        ask.setDefaultButton(ask.addButton("继续运行", QMessageBox.RejectRole))
        ask.exec()
        return ask.clickedButton() is go


def apply_theme(app, mode):
    app.setStyleSheet(theme.stylesheet(mode))
    widgets.set_palette(mode)


def _ts_pipeline_args(ts_cfg):
    """The pipeline.run_analysis kwargs for a flat ts_* config dict.

    This used to re-implement the key→parameter mapping by hand, one branch
    per module, and the hand-written version was a strict subset: ts_box_size,
    ts_watershed and every crowded-field key had no branch at all, so those
    GUI fields changed nothing. build_filter / build_detector / build_estimator
    already own the complete mapping, so hand them the config and let them do
    it -- a new ts_* key now only has to be added in one place.
    """
    from safi_thunderstorm.camera import Camera
    args = {"config": dict(ts_cfg)}
    # ThunderSTORM converts each sub-image to photons before fitting -- that
    # is why its exported intensity column is labelled [photon]. The port has
    # had the Camera class and SubImage.units all along without ever
    # connecting them, so the four Camera Setup fields were inert and the
    # intensities came out in ADU.
    camera = Camera.from_ts_config(ts_cfg)
    if camera is not None:
        # SAFI's in-situ background subtraction already removes the camera
        # offset with the rest of the baseline, so subtracting the ImageJ
        # offset again would drive a baseline-zero frame to ≈ -offset/gain
        # photons: negative WLSQ weights, NaN fits. Raw input keeps the full
        # ADU→photon conversion the plugin applies.
        if str(ts_cfg.get("ts_input", "insitu")) != "raw":
            camera.offset = 0.0
        args["camera"] = camera
    return args


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setApplicationName("SAFI")
    mode = QSettings("SAFI", "panel").value("theme", "light")
    mode = mode if mode in ("light", "dark") else "light"
    apply_theme(app, mode)
    window = MainWindow(mode)
    window.show()
    # 快速上手 opens by itself until the operator ticks 「启动时不再显示」 (D-073)
    from .dialogs import guide
    if not guide.seen():
        QTimer.singleShot(0, window.show_guide)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())

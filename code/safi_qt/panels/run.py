"""The run page: pick steps, see their state, launch them.

The old version put six groups of steps into two columns of label frames whose
heights did not match, so the right column's buttons ran off the edge and both
scrollbars appeared. Here each stage is one full-width card and every step is a
single aligned row, so the sequence reads top to bottom in the order it runs.

Compute resources (processes, chunk, memory budget) moved here from their own
tab: they govern how a run executes, not what the analysis means.
"""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QWidget

from .. import model as M
from .. import steps as ST
from ..binding import bind_check, bind_text
from ..widgets import (
    Card, Chip, FieldGrid, Page, button, checkbox, column, combo, hline, label,
    number_edit, row,
)

TONE_ROLE = {"ok": "NoteOk", "warn": "NoteWarn", "err": "NoteErr", "dim": "FieldHint"}

BADGE_WIDTH = 52
STATUS_WIDTH = 96
ACTION_WIDTH = 84
#: the last run line under the state chip: 「上次：✓ 完成 · 1分05秒」 (D-064)
LAST_WIDTH = 150


class RunPage(Page):
    run_steps = Signal(list)       # scripts to run, in pipeline order
    run_single = Signal(str)
    qc_requested = Signal()

    def __init__(self, mdl: M.Model, parent=None):
        super().__init__("运行", "勾选要运行的步骤；编号即执行顺序", parent)
        self.model = mdl
        self.checks: dict[str, QWidget] = {}
        self.status_chips: dict[str, Chip] = {}
        self.single_buttons: dict[str, QWidget] = {}
        self.name_labels: dict[str, QWidget] = {}
        self.last_labels: dict[str, QWidget] = {}

        self.presets = combo(250)
        self.presets.addItem("常用流程…")
        for title, _scripts in ST.PRESETS:
            self.presets.addItem(title)
        self.presets.setToolTip("按常用流程勾选步骤（替换当前勾选）；"
                                "当前实验不能运行的步骤不勾")
        self.presets.activated.connect(self._apply_preset)
        self.add_actions(
            self.presets,
            button("全选可用", on_click=lambda: self._select_all(True),
                   tip="勾选当前实验能运行的全部步骤；置灰的步骤不勾（鼠标停在上面看原因）"),
            button("全不选", on_click=lambda: self._select_all(False)),
            button("质量摘要…", on_click=self.qc_requested.emit,
                   tip="按已有的 1a（及步骤 4）结果汇总检测、背景、漂移、筛选的数字和图；"
                       "只供核查，不判定通过与否，不写文件（除非保存报告）"),
        )

        self.add(self._pipeline_card())
        for phase in ST.PHASES:
            self.add(self._phase_card(phase))
        self.resources_card = self._resources_card(mdl.vars)
        self.add(self.resources_card)
        self.expert_items = [("card", self.resources_card)]     # D-063
        self.add(self._figures_card(mdl.vars))
        self.finish()
        mdl.vars["dataset_structure"].changed.connect(
            lambda _value: self.refresh_availability())
        self.refresh_availability()

    # -------------------------------------------------------------- overview
    def _pipeline_card(self):
        card = Card("流程", "主线按编号顺序执行；5a/5b/5c 互不依赖，支线可随时单跑")
        mainline = " → ".join(
            f"{s.order} {s.name}" for s in ST.STEPS if not s.parallel)
        stats = " ／ ".join(
            f"{s.order} {s.name}" for s in ST.STEPS
            if s.parallel and not s.order.startswith("支线"))
        branch = " ／ ".join(
            f"{s.order.replace('支线 ', '')} {s.name}" for s in ST.STEPS
            if s.order.startswith("支线"))

        grid = FieldGrid(74)
        grid.add_prose("主线", mainline)
        grid.add_prose("统计", stats, "FieldHint")
        grid.add_prose("支线", branch, "FieldHint")
        card.add(grid)
        card.add(hline())
        # No upstream version picker: products are not fingerprinted, so a
        # consumer reads whatever product carries the matching name. What the
        # panel does instead is say whether those products are still the ones
        # the current parameters made (D-062).
        card.add(label(
            "下游步骤直接读取同名产物。状态按当前参数判断：「已完成」= 用这组参数跑过、"
            "写下的文件也没有被之后的运行改写；「参数已变化」「产物已改写」「产物缺失」"
            "「上游已更新」都说明下游读到的可能不是这组参数的结果，鼠标停在状态上看原因。"
            "启动时若要读的上游产物不是按当前参数生成的，会先提示。"
            "状态下面的小字是这一步上次运行的结果（完成 / 已中断 / 已取消 / 失败），与参数是否变化分开看。",
            "FieldHint", wrap=True))
        return card

    # ----------------------------------------------------------------- phase
    def _phase_card(self, phase: ST.Phase):
        card = Card(phase.title, phase.note)
        for index, step in enumerate(phase.steps):
            if index:
                card.add(hline())
            card.add(self._step_row(step))
        return card

    def _step_row(self, step: ST.Step):
        check = checkbox()
        # nothing ticked at start: every step ticked meant one click on 运行
        # launched the whole pipeline (operator's request 2026-11-05, D-050)
        check.setChecked(self.model.step_selection.get(step.script, False))
        check.toggled.connect(
            lambda on, s=step.script: self.model.step_selection.__setitem__(s, on))
        self.checks[step.script] = check

        badge = label(step.order, "FieldLabel")
        badge.setFixedWidth(BADGE_WIDTH)
        badge.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)

        name = label(step.name, "FieldLabel")
        name.setFixedWidth(118)
        self.name_labels[step.script] = name
        # Every phase card is full width, so capping the blurb keeps the
        # status and action columns aligned down the page. A cap, not a fixed
        # width: fixed made the page's floor 954 px, wider than the narrowest
        # viewport, and the horizontal scrollbar is off by design.
        blurb = label(step.blurb, "FieldHint", wrap=True)
        blurb.setMaximumWidth(430)
        blurb.setMinimumWidth(150)

        legacy = label(step.legacy, "FieldHint")
        legacy.setFixedWidth(60)
        legacy.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        legacy.setToolTip("原编号；脚本文件名（step*_*.py）仍用它，文档与日志用新编号")

        status = Chip("未运行", "")
        status.setFixedWidth(STATUS_WIDTH)
        self.status_chips[step.script] = status
        # the last run's outcome, apart from the state under the current
        # parameters above it (D-064, second review Bug 05)
        last = label("", "FieldHint")
        last.setFixedWidth(LAST_WIDTH)
        last.setAlignment(Qt.AlignCenter)
        last.hide()
        self.last_labels[step.script] = last
        stack = column(spacing=1)
        stack.addWidget(status, 0, Qt.AlignHCenter)
        stack.addWidget(last, 0, Qt.AlignHCenter)
        cell = QWidget()
        cell.setLayout(stack)

        single = button("单独运行", "Ghost",
                        lambda _=False, s=step.script: self.run_single.emit(s))
        single.setFixedWidth(ACTION_WIDTH)
        self.single_buttons[step.script] = single

        strip = row(check, badge, name, blurb, None, legacy, cell, single)
        holder = QWidget()
        holder.setLayout(strip)
        return holder

    # --------------------------------------------------------------- figures
    def _figures_card(self, v):
        """Whether every figure also gets its zoomable .pyzw (D-055)."""
        card = Card("出图", "只多存文件，不改变分析结果")
        grid = FieldGrid(112)
        self.live_check = bind_check(v["save_live_figures"],
                                     checkbox("每张图旁边存一个可缩放的 .pyzw"))
        self.live_check.setToolTip(
            "与 PNG 同名的 .pyzw 装着这张图本身：双击用 Python 打开，"
            "像 MATLAB 的图一样滚轮缩放、拖动平移、看数据提示")
        grid.add_row("", None, lead=self.live_check)
        card.add(grid)
        card.add(label(
            "双击 .pyzw 要用装有 matplotlib 和 PySide6 的 Python；要用存图时同一版的 matplotlib 才打得开。"
            "大小与 MATLAB 的 .fig 相当：sgm0 那一遍的图 1 可达几十 MB。"
            "不勾时，SAFI 的出图窗口里照样能缩放，只是不留文件。", "FieldHint", wrap=True))
        return card

    # ------------------------------------------------------------- resources
    def _resources_card(self, v):
        card = Card("计算资源", "只影响怎么跑，不改变分析结果")
        grid = FieldGrid(112)

        self.workers = bind_text(v["workers"], number_edit())
        grid.add_row("并行进程", self.workers, unit="个")

        self.auto_check = bind_check(v["chunk_auto"], checkbox("按内存上限自动分块"))
        self.budget = bind_text(v["mem_budget_mb"], number_edit())
        grid.add_row("", self.budget, unit="MB 总上限", lead=self.auto_check)

        self.chunk = bind_text(v["chunk"], number_edit())
        grid.add_row("分块帧数", self.chunk, unit="mv_seg_num")

        card.add(grid)
        self.chunk_note = label("", "NoteOk", wrap=True)
        card.add(self.chunk_note)

        for key in ("chunk_auto", "workers", "mem_budget_mb", "chunk",
                    "bkg_back", "bkg_fwd"):
            v[key].changed.connect(lambda _value: self.refresh_resources())
        self.refresh_resources()
        return card

    def refresh_resources(self):
        auto = self.model.flag("chunk_auto")
        self.budget.setEnabled(auto)
        self.chunk.setEnabled(not auto)
        text, tone = self.model.chunk_note()
        self.chunk_note.setText(("→ " + text) if text else "")
        self.chunk_note.setObjectName(TONE_ROLE.get(tone, "FieldHint"))
        self.chunk_note.style().unpolish(self.chunk_note)
        self.chunk_note.style().polish(self.chunk_note)

    # ---------------------------------------------------------------- actions
    def refresh_availability(self):
        """Grey out what this experiment cannot run, saying why (review 2.3):
        「全选」 used to tick 5a with one concentration, and the launch then
        refused the whole selection."""
        for step in ST.STEPS:
            reason = self.model.step_unavailable(step.script)
            check = self.checks[step.script]
            if reason:
                check.setChecked(False)
            check.setEnabled(not reason)
            self.single_buttons[step.script].setEnabled(not reason)
            for widget in (check, self.single_buttons[step.script],
                           self.name_labels[step.script]):
                widget.setToolTip(reason)

    def _select_all(self, value):
        for script, check in self.checks.items():
            check.setChecked(bool(value)
                             and not self.model.step_unavailable(script))

    def _apply_preset(self, index):
        if index > 0:
            chosen = set(ST.PRESETS[index - 1][1])
            for script, check in self.checks.items():
                check.setChecked(script in chosen
                                 and not self.model.step_unavailable(script))
        self.presets.setCurrentIndex(0)

    def selected_scripts(self):
        """Checked steps, in pipeline order -- the order is the contract."""
        return [s.script for s in ST.STEPS
                if self.checks[s.script].isChecked()]

    def set_last_run(self, script, state, seconds=None, tip=""):
        """The last run's outcome of ``script``: one of steps.LIFECYCLE."""
        text, tone = ST.LIFECYCLE[state]
        mark = {"done": "✓", "failed": "✕", "stopped": "■", "cancelled": "–",
                "running": "▶", "waiting": "…"}.get(state, "")
        shown = f"上次：{mark} {text}" if state not in ("running", "waiting") else f"本次：{mark} {text}"
        if seconds is not None:
            shown += f" · {M.fmt_dur(seconds)}"
        widget = self.last_labels.get(script)
        if widget is None:
            return
        widget.setText(shown)
        widget.setToolTip(tip)
        widget.setObjectName({"ok": "NoteOk", "warn": "NoteWarn", "err": "NoteErr"}.get(
            tone, "FieldHint"))
        widget.style().unpolish(widget)
        widget.style().polish(widget)
        widget.setVisible(state != "never")

    def last_run(self, script):
        widget = self.last_labels.get(script)
        return widget.text() if widget is not None else ""

    def set_status(self, script, text, tone="", tip=""):
        chip = self.status_chips.get(script)
        if chip is not None:
            chip.setText(text)
            chip.set_tone(tone)
            chip.setToolTip(tip)

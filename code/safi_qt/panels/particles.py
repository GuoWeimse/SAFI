"""The particles page: how particles get picked, and what step 3 does with them.

These settings used to sit in the config with no control at all, while three
call sites each hard-coded their own values. Products are found by name and
not checked against the settings that made them (no fingerprints since
2026-10), so the page says what to re-run after changing them.
"""
from __future__ import annotations

from PySide6.QtCore import Signal

from .. import model as M
from ..binding import bind_text
from ..widgets import (
    Card, FieldGrid, Page, button, combo, label, number_edit, row, text_edit,
)


class ParticlesPage(Page):
    edit_master = Signal()
    pick_master = Signal()
    reference_changed = Signal(str)

    def __init__(self, mdl: M.Model, parent=None):
        super().__init__("颗粒与配准",
                         "颗粒怎么挑、以哪个影片为基准，以及配准的质量下限",
                         parent)
        self.model = mdl
        v = mdl.vars

        pick = Card("颗粒挑选", "步骤 4 / 3 与主表编辑器共用")
        grid = FieldGrid(126)
        self.percentile = bind_text(v["particle_pick_percentile"], number_edit())
        grid.add_row("密度百分位", self.percentile,
                     "取事件密度图上前 5% 的亮点作候选")
        self.min_sep = bind_text(v["particle_min_sep_px"], number_edit())
        grid.add_row("最小间距", self.min_sep,
                     "两个中心至少隔这么远，防止一颗被拆成两颗", unit="px")
        self.min_count = bind_text(v["particle_min_count"], number_edit())
        grid.add_row("最少事件数", self.min_count,
                     "百分位算出的阈值再低也不低于这个数")
        pick.add(grid)
        pick.add(label(
            "★ 改这三个会改变逐颗粒统计。产物按名称读取、重跑会覆盖，下游不会发现参数"
            "变了：改完请从步骤 3（配准与固定颗粒）起重跑 3、4 及 5a–5c",
            "NoteWarn", wrap=True))

        master = Card("颗粒主表",
                      "留空 = 步骤 4 用步骤 3 的共用颗粒（没有时各数据集自己挑点）；"
                      "5b 交叉相关需要在这里「编辑…」冻结主表")
        mgrid = FieldGrid(126)
        self.master_entry = bind_text(v["particle_master"], text_edit())
        mgrid.add_row("主表文件", self.master_entry, wide=True)
        mgrid.add_layout(row(
            button("编辑…", on_click=self.edit_master.emit),
            button("选择…", on_click=self.pick_master.emit),
            None,
        ), column=1, span=2)
        master.add(mgrid)

        paired = Card("配对比较", "步骤 3（原 step 5）")
        pgrid = FieldGrid(126)
        # Deliberately not defaulted: which movie defines the particles changes
        # the whole particle set, so the choice has to be on the record. Step 5
        # refuses to run when this is empty.
        self.reference = combo(220)
        self.reference.currentTextChanged.connect(self.reference_changed.emit)
        pgrid.add_row("参考数据集", self.reference,
                      "★ 颗粒在它的密度图上挑，其他影片配准到它；与数据页「设为配准参考」"
                      "是同一个设置；没有参考则拒绝运行")
        self.trace_scale = bind_text(v["trace_threshold_scale"], number_edit())
        pgrid.add_row("轨迹阈值倍数", self.trace_scale,
                      "阈值 = 本颗粒噪声稳健标准差（1.4826 × MAD）的这么多倍；仅有对照时生效")
        self.trace_min_on = bind_text(v["trace_min_on"], number_edit())
        pgrid.add_row("最短 on 帧数", self.trace_min_on,
                      "短于此的 on 段不计，1 = 单帧也算；仅有对照时生效", unit="帧")
        self.min_corr = bind_text(v["registration_min_corr"], number_edit())
        pgrid.add_row("配准相关下限", self.min_corr,
                      "低于此值停止运行，避免把不同视场保存为配对结果")
        paired.add(pgrid)

        self.add(pick)
        self.add(master)
        self.add(paired)
        self.finish()

    def set_datasets(self, names, current=""):
        """Refresh the reference picker without firing a spurious change."""
        self.reference.blockSignals(True)
        self.reference.clear()
        self.reference.addItems(list(names))
        # blank, not the first name, when none is set: showing one there
        # claimed a reference that the run would not use
        self.reference.setCurrentIndex(self.reference.findText(current) if current else -1)
        self.reference.blockSignals(False)

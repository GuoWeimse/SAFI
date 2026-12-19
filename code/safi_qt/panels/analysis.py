"""The analysis page: kinetics and correlations.

Two tkinter tabs merged. Everything downstream of the particle baseline lives
here, in the order the pipeline reaches it: kinetics (stage 4), then the three
statistics steps (stage 5a/5b/5c). 1c's figure bins, Delta and the
super-resolution rendering moved to the 事件筛选 page in 2026-11 (D-047): 1c
uses them first; Delta is shown here, read-only.
"""
from __future__ import annotations

from PySide6.QtCore import Signal

from .. import model as M
from ..binding import bind_check, bind_text
from ..widgets import (
    Card, FieldGrid, Page, button, checkbox, column, label, number_edit,
    responsive_columns,
)


class AnalysisPage(Page):
    explore_particles = Signal()

    def __init__(self, mdl: M.Model, parent=None):
        super().__init__("动力学与统计",
                         "颗粒基准之后：速率与相关分析（1c 的出图分箱、Delta、超分辨重建"
                         "在「事件筛选」页）",
                         parent)
        self.model = mdl
        v = mdl.vars
        self.add_actions(button(
            "颗粒浏览…", on_click=self.explore_particles.emit,
            tip="打开颗粒动力学结果页的「颗粒浏览」：选一个颗粒（表里或图上点），看它在各数据集里的"
                "burst 位置、时间、等待时间和速率随浓度的变化；读步骤 4 的结果，不写文件"))

        left = column(self._kinetics_card(v))
        left.addStretch(1)
        right = column(self._autocorr_card(v), self._crosscorr_card(v))
        right.addStretch(1)

        self.add(responsive_columns(left, right))
        self.finish()

        for key in ("use_illum_norm", "delta_nm"):
            v[key].changed.connect(lambda _value: self.refresh())
        self.refresh()

    # -------------------------------------------------------------- kinetics
    def _kinetics_card(self, v):
        card = Card("动力学", "阶段 4 · 帧间连接成 burst")
        grid = FieldGrid(126)

        # set on the 事件筛选 page with 1c, whose flt_new it decides first
        self.delta = label("", "FieldHint", wrap=True)
        grid.add_row("Delta", self.delta)
        self.particle_nm = bind_text(v["particle_nm"], number_edit())
        grid.add_row("颗粒半径", self.particle_nm,
                     "事件归属半径；阶段 4、5b、5c 共用", unit="nm")
        self.n_particles = bind_text(v["n_particles"], number_edit())
        grid.add_row("颗粒数上限", self.n_particles,
                     "只在没有冻结主表、也没有步骤 3 结果时用（步骤 4 或主表编辑器自己挑点）；"
                     "步骤 3 另有自己的 250")

        self.illum_check = bind_check(v["use_illum_norm"],
                                      checkbox("按激光光斑归一化每颗粒速率"))
        grid.add_row("", None, "需先跑阶段 2（概览投影）；边缘颗粒受光少，不归一没法横向比",
                     lead=self.illum_check)
        self.illum_min = bind_text(v["illum_min_rel"], number_edit())
        grid.add_row("最低相对光强", self.illum_min,
                     "低于此值的颗粒直接剔除，避免放大噪声")

        self.enrich_draws = bind_text(v["enrich_draws"], number_edit())
        grid.add_row("富集随机对照", self.enrich_draws,
                     "事件相对随机位置富集多少倍；次数决定区间宽度", unit="次")
        self.enrich_seed = bind_text(v["enrich_seed"], number_edit())
        grid.add_row("富集随机种子", self.enrich_seed,
                     "固定它，同一份数据每次给同一个区间")
        card.add(grid)
        return card

    # -------------------------------------------------------------- autocorr
    def _autocorr_card(self, v):
        card = Card("等待时间自相关", "阶段 5c · 原 step 7")
        grid = FieldGrid(150)
        for key, caption, hint, unit in (
            ("autocorr_min_events", "每颗粒最少事件",
             "序列太短算不出相关，该颗粒跳过", ""),
            ("autocorr_min_particles", "最少颗粒数",
             "★ 逐颗粒算再平均，颗粒不够就拒绝出图而不是硬画", ""),
            ("autocorr_max_lag", "最大延迟", "横轴画到第几个间隔", "lag"),
            ("exp_fit_min_events", "指数拟合最少事件",
             "做驻留时间统计和等待时间单指数检验所需的最少样本量", ""),
        ):
            grid.add_row(caption, bind_text(v[key], number_edit()), hint,
                         unit=unit)
        card.add(grid)
        return card

    # ------------------------------------------------------------- crosscorr
    def _crosscorr_card(self, v):
        card = Card("颗粒间交叉相关", "阶段 5b · 原 step 9")
        grid = FieldGrid(150)
        for key, caption, hint, unit in (
            ("corr_min_events", "每颗粒最少等待时间",
             "少于此数不画曲线，而是保存还需帧数", ""),
            ("corr_time_bin_s", "时间分箱", "两个颗粒 burst 的时间差分箱宽度", "s"),
            ("corr_max_dt_s", "最大时间差",
             "只配对这个时间窗口内随后发生的 burst", "s"),
            ("corr_distance_bin_um", "距离分箱", "冻结主表参考坐标的欧氏距离", "µm"),
            ("corr_shuffles", "颗粒内打乱次数",
             "保留每颗粒事件数与等待时间分布的零假设", "次"),
            ("corr_bootstrap", "颗粒对 bootstrap",
             "95% 区间按颗粒对重抽，不把事件当独立重复", "次"),
            ("corr_random_seed", "随机种子",
             "相同输入和种子得到相同打乱/置信区间", ""),
        ):
            grid.add_row(caption, bind_text(v[key], number_edit()), hint,
                         unit=unit)
        card.add(grid)
        return card

    def refresh(self):
        self.illum_min.setEnabled(self.model.flag("use_illum_norm"))
        self.delta.setText(f"{self.model.get('delta_nm')} nm（在「事件筛选」页设置：1c 的 "
                           "flt_new 与这里连接 burst 共用同一个 Delta）")

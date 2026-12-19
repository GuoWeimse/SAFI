"""Stage 6B: pick a rotated region on the reference, map it to every concentration.

The order of the buttons is the order of the workflow, and each one refuses
until its predecessor is confirmed -- the old page put seven equal buttons in a
row that overflowed the window, with the sequence explained only in prose
underneath.
"""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QAbstractItemView, QHeaderView, QTreeWidget, \
    QTreeWidgetItem

from .. import model as M
from ..widgets import Card, Chip, Page, button, hline, label, row

COLUMNS = (("数据集 : ID", 150), ("名称", 150), ("尺寸 (px)", 140),
           ("角度", 90), ("确认", 90))


class RegionalPage(Page):
    edit_reference = Signal()
    map_all = Signal()
    adjust = Signal(str)          # the dataset whose row is selected
    move_up = Signal(int)
    move_down = Signal(int)
    accept_all = Signal()
    generate = Signal()

    def __init__(self, mdl: M.Model, parent=None):
        super().__init__("区域超分辨",
                         "支线 B · 手动选区，映射同视野各浓度并生成四列重建图",
                         parent)
        self.model = mdl

        montage = Card("斑点核验", "支线 A · 斑点拼图核验在「运行」页启动，本页不改它的参数")
        montage.add(label("在通过 1c 筛选的最亮 192 个事件里随机取 48 个小图，配 48 个同帧随机"
                          "位置的对照，拼图并画径向轮廓，看检出像不像真实 PSF。用检测页背景的"
                          "前 / 后窗，始终按 insitu 扣背景。",
                          "FieldHint", wrap=True))
        self.add(montage)

        card = Card("区域选取", "按顺序操作；每一步都会校验上游产物与像元是否一致")
        self.reference_chip = Chip("参考数据集：—", "accent")
        card.add(row(self.reference_chip, None))
        card.add(row(
            button("① 选择 / 编辑参考 ROI", "Primary", self.edit_reference.emit),
            button("② 映射到所有浓度", on_click=self.map_all.emit),
            button("③ 逐浓度检查与微调", on_click=self._adjust_selected),
            None,
        ))
        card.add(row(
            button("接受全部自动结果", on_click=self.accept_all.emit),
            button("▲ 上移", on_click=lambda: self._move(-1)),
            button("▼ 下移", on_click=lambda: self._move(1)),
            None,
            button("生成全部重建图", on_click=self.generate.emit),
        ))
        card.add(label("重建图的渲染像元与渲染宽度用「事件筛选」页「出图分箱、burst 连接与超分辨重建」"
                       "卡里的设置（与 1c 共用）。",
                       "FieldHint", wrap=True))
        card.add(hline())

        self.table = QTreeWidget()
        self.table.setRootIsDecorated(False)
        self.table.setUniformRowHeights(True)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setMinimumHeight(220)
        self.table.setHeaderLabels([name for name, _ in COLUMNS])
        header = self.table.header()
        for index, (name, width) in enumerate(COLUMNS):
            self.table.setColumnWidth(index, width)
            header.setSectionResizeMode(
                index, QHeaderView.Stretch if name == "名称"
                else QHeaderView.Interactive)
        self.table.itemDoubleClicked.connect(lambda *_: self._adjust_selected())
        card.add(self.table)

        self.note = label("", "FieldHint", wrap=True)
        card.add(self.note)
        self.add(card)
        self.finish()

    # ---------------------------------------------------------------- render
    def set_rows(self, triples, reference, note_text):
        self.reference_chip.setText(f"参考数据集：{reference or '—'}")
        self.table.clear()
        for dataset, roi, confirmed in triples:
            item = QTreeWidgetItem([
                f"{dataset} : {roi['id']}",
                roi.get("name", ""),
                f"{roi['width_px']:g} × {roi['height_px']:g}",
                f"{roi['angle_deg']:g}°",
                "已确认" if confirmed else "需确认",
            ])
            item.setData(0, Qt.UserRole, (dataset, roi["id"]))
            for column in (2, 3, 4):
                item.setTextAlignment(column, Qt.AlignCenter)
            self.table.addTopLevelItem(item)
        self.note.setText(note_text)

    def selection(self):
        item = self.table.currentItem()
        return item.data(0, Qt.UserRole) if item is not None else (None, None)

    def reselect(self, roi_id):
        for index in range(self.table.topLevelItemCount()):
            item = self.table.topLevelItem(index)
            data = item.data(0, Qt.UserRole)
            if data and data[1] == roi_id:
                self.table.setCurrentItem(item)
                return

    # --------------------------------------------------------------- actions
    def _adjust_selected(self):
        dataset, _roi_id = self.selection()
        self.adjust.emit(dataset or "")

    def _move(self, direction):
        _dataset, roi_id = self.selection()
        if roi_id is None:
            return
        (self.move_up if direction < 0 else self.move_down).emit(roi_id)

"""Basic and expert modes (D-063, review 5.1).

The expert mode is the panel as it always was. The basic mode hides the
settings a standard analysis leaves alone -- fit internals and MATLAB
compatibility switches, the camera constants, the multi-row filter, the
compute resources -- so a new member sees the ones that matter. Both modes
share one set of parameters, and switching never changes a value.

One rule keeps the basic mode honest: an item is hidden only while every
setting in it is at its default. A changed one stays on screen, and each
page says how many items it hides. So nothing that differs from the shipped
analysis is ever out of sight.
"""
from __future__ import annotations

from PySide6.QtWidgets import QWidget

import safi_config as scfg

from .binding import VAR_KEY
from .widgets import label

BASIC, EXPERT = "basic", "expert"


def item_widgets(item):
    kind = item[0]
    if kind == "card":
        return [item[1]]
    _kind, grid, control = item
    return grid.row_widgets(control)


def item_keys(item):
    keys = []
    for widget in item_widgets(item):
        for w in (widget, *widget.findChildren(QWidget)):
            key = w.property(VAR_KEY)
            if key and key not in keys:
                keys.append(str(key))
    return keys


def is_default(model, key):
    """The panel's text for ``key`` means the shipped default."""
    if key not in scfg.DEFAULTS or key not in model.vars:
        return True
    text = model.get(key).strip()
    default = scfg.DEFAULTS[key]
    if isinstance(default, bool):
        return (text == "1") == default
    if isinstance(default, (int, float)):
        try:
            return float(text) == float(default)
        except ValueError:
            return False
    from .model import fmt
    return text == fmt(default).strip()


def apply(page, model, mode):
    """Show or hide ``page.expert_items`` for ``mode``; returns how many are
    hidden and the keys that kept an item on screen in the basic mode."""
    items = getattr(page, "expert_items", [])
    hidden, kept = 0, []
    for item in items:
        changed = [key for key in item_keys(item) if not is_default(model, key)]
        hide = mode == BASIC and not changed
        for widget in item_widgets(item):
            widget.setVisible(not hide)
        if hide:
            hidden += 1
        elif mode == BASIC:
            kept.extend(changed)
    note = getattr(page, "mode_note", None)
    if note is None and items:
        note = label("", "FieldHint", wrap=True)
        page.head.addWidget(note)
        page.mode_note = note
    if note is not None:
        if mode == BASIC and (hidden or kept):
            text = f"基础模式：隐藏了 {hidden} 项高级设置（都是默认值，照常生效）"
            if kept:
                text += f"；{len(kept)} 项改过默认值，仍然显示"
            note.setText(text + "。左下角可切换到专家模式。")
            note.show()
        else:
            note.hide()
    return hidden, kept

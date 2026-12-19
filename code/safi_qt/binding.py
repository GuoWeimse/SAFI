"""Two-way binding between config keys and Qt widgets.

The ported pipeline logic reads every setting through ``vars[key].get()`` and
writes it through ``.set()``, exactly as the tkinter panel did, so `Var` keeps
that contract. Keeping it means ``collect()`` and ``validate()`` moved across
unchanged, and the JSON handed to the step scripts is byte-for-byte what the
old panel produced.
"""
from __future__ import annotations

from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QCheckBox, QComboBox, QLineEdit

from .widgets import FieldGrid

#: dynamic property a bound line edit carries: the config key it edits
FIELD_KEY = "safiKey"
#: the config key behind any bound widget (text, tick, combo, radio): what the
#: basic mode reads to tell a default setting from a changed one (D-063)
VAR_KEY = "safiVar"


class Var(QObject):
    """A tkinter-StringVar-compatible value holder.

    Only the three methods the pipeline logic actually calls are provided:
    ``get``, ``set`` and ``trace_add``. Values are strings throughout;
    ``collect()`` is what coerces them against ``safi_config.DEFAULTS``.
    """

    changed = Signal(str)

    def __init__(self, value="", name="", parent=None):
        super().__init__(parent)
        self._value = "" if value is None else str(value)
        self._watchers = []
        self._notifying = False
        self.name = name
        #: 「页 · 字段」 as the panel shows it, set by name_fields once the
        #: pages exist; empty for a key no page lays out
        self.label = ""

    def get(self) -> str:
        return self._value

    def set(self, value) -> None:
        value = "" if value is None else str(value)
        if value == self._value:
            return
        self._value = value
        self._notify()

    def trace_add(self, _mode, callback):
        """Accepts tkinter's signature; only write traces exist here."""
        self._watchers.append(callback)
        return callback

    def _notify(self):
        # A sync callback may legitimately set another var, but a callback that
        # writes back to its own var would recurse forever. Tk has the same
        # hazard and no guard; one is cheap here.
        if self._notifying:
            return
        self._notifying = True
        try:
            for callback in list(self._watchers):
                callback(self.name, "", "w")
            self.changed.emit(self._value)
        finally:
            self._notifying = False


def bind_text(var: Var, widget: QLineEdit) -> QLineEdit:
    """Line edit <-> var, in both directions, without feedback loops."""
    widget.setText(var.get())
    widget.setProperty(FIELD_KEY, var.name)
    widget.setProperty(VAR_KEY, var.name)

    def to_var(text):
        var.set(text)

    def to_widget(value):
        if widget.text() != value:
            at = widget.cursorPosition()
            widget.setText(value)
            widget.setCursorPosition(min(at, len(value)))

    widget.textEdited.connect(to_var)
    var.changed.connect(to_widget)
    return widget


def name_fields(page, variables) -> None:
    """Give each var bound on ``page`` the name its row shows: 「页 · 字段」.

    The names exist only where a page lays out its rows, so they are read back
    from the built page rather than kept in a second table that could drift
    from it. The first page to show a var names it. ``collect()`` uses the name
    to say which field it cannot read (D-042).
    """
    for grid in page.findChildren(FieldGrid):
        for text, control in grid.fields:
            for edit in (control, *control.findChildren(QLineEdit)):
                var = variables.get(edit.property(FIELD_KEY))
                if var is not None and not var.label:
                    var.label = (f"{page.title_text} · {text}" if text
                                 else page.title_text)


def bind_check(var: Var, widget: QCheckBox) -> QCheckBox:
    """Checkbox <-> var, using the "1"/"0" strings the config format uses."""
    widget.setProperty(VAR_KEY, var.name)
    widget.setChecked(var.get() == "1")

    def to_var(state):
        var.set("1" if state else "0")

    def to_widget(value):
        want = value == "1"
        if widget.isChecked() != want:
            widget.blockSignals(True)
            widget.setChecked(want)
            widget.blockSignals(False)

    widget.toggled.connect(to_var)
    var.changed.connect(to_widget)
    return widget


def bind_combo(var: Var, widget: QComboBox, choices) -> QComboBox:
    """Combo <-> var over ``choices`` of ``(config_value, display_label)``.

    The stored value and the shown label are deliberately separate. The tkinter
    panel bound both to one variable for the threshold and background pickers,
    which let a sync overwrite the label with the bare key -- the box then read
    "last" instead of "last  末 N 帧平均".
    """
    widget.setProperty(VAR_KEY, var.name)
    widget.clear()
    for value, label in choices:
        widget.addItem(label, userData=value)

    def to_var(index):
        if index >= 0:
            var.set(widget.itemData(index))

    def to_widget(value):
        index = widget.findData(value)
        if index >= 0 and index != widget.currentIndex():
            widget.blockSignals(True)
            widget.setCurrentIndex(index)
            widget.blockSignals(False)

    to_widget(var.get())
    widget.currentIndexChanged.connect(to_var)
    var.changed.connect(to_widget)
    return widget


def bind_radios(var: Var, buttons: dict) -> dict:
    """Radio group <-> var over a ``{config_value: QRadioButton}`` mapping."""
    for value, button in buttons.items():
        button.setProperty(VAR_KEY, var.name)
        button.setChecked(var.get() == value)

        def to_var(checked, _value=value):
            if checked:
                var.set(_value)

        button.toggled.connect(to_var)

    def to_widget(value):
        button = buttons.get(value)
        if button is not None and not button.isChecked():
            button.blockSignals(True)
            button.setChecked(True)
            button.blockSignals(False)

    var.changed.connect(to_widget)
    return buttons


def mark_invalid(widget, invalid: bool) -> None:
    """Flag a field red without touching its layout."""
    widget.setProperty("invalid", "true" if invalid else "false")
    widget.style().unpolish(widget)
    widget.style().polish(widget)
